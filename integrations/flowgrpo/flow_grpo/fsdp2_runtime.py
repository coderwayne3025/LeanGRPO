import contextvars
import functools
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext

import torch
import torch.nn as nn
from diffusers.models.normalization import RMSNorm
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.fsdp import MixedPrecisionPolicy as FSDP2MixedPrecisionPolicy
from torch.distributed.fsdp import fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
from torch.distributed.tensor import DTensor

try:
    from peft.tuners.lora.layer import LoraLayer
except Exception:
    LoraLayer = ()


_GRAD_SAMPLE_CHECKPOINT_RECOMPUTE = contextvars.ContextVar(
    "grad_sample_checkpoint_recompute",
    default=False,
)


@contextmanager
def _grad_sample_checkpoint_phase(recomputing):
    token = _GRAD_SAMPLE_CHECKPOINT_RECOMPUTE.set(bool(recomputing))
    try:
        yield
    finally:
        _GRAD_SAMPLE_CHECKPOINT_RECOMPUTE.reset(token)


def grad_sample_checkpoint_context_fn():
    """Mark original and recompute executions of non-reentrant checkpoints."""
    return (
        _grad_sample_checkpoint_phase(False),
        _grad_sample_checkpoint_phase(True),
    )


def local_tensor(tensor):
    return tensor._local_tensor if hasattr(tensor, "_local_tensor") else tensor


def iter_fsdp2_grad_sources(transformer):
    seen_fsdp_params = set()
    for module in transformer.modules():
        if not hasattr(module, "_get_fsdp_state"):
            continue
        state = module._get_fsdp_state()
        fsdp_param_group = getattr(state, "_fsdp_param_group", None)
        if fsdp_param_group is None:
            continue
        for fsdp_param in fsdp_param_group.fsdp_params:
            if id(fsdp_param) in seen_fsdp_params:
                continue
            seen_fsdp_params.add(id(fsdp_param))
            grad = None
            if fsdp_param.unsharded_accumulated_grad is not None:
                grad = fsdp_param.unsharded_accumulated_grad_data
            elif (
                hasattr(fsdp_param, "_unsharded_param")
                and fsdp_param.unsharded_param.grad is not None
            ):
                grad = fsdp_param.unsharded_grad_data
            elif fsdp_param.sharded_param.grad is not None:
                grad = local_tensor(fsdp_param.sharded_param.grad)
            yield fsdp_param.sharded_param, fsdp_param, grad


def clear_grads(transformer):
    with torch.no_grad():
        for param in transformer.parameters():
            param.grad = None
        for _, fsdp_param, _ in iter_fsdp2_grad_sources(transformer):
            if hasattr(fsdp_param, "_unsharded_param"):
                fsdp_param._unsharded_param.grad = None
            fsdp_param.unsharded_accumulated_grad = None
            fsdp_param.sharded_param.grad = None


def grad_stats(transformer):
    tensors = 0
    elements = 0
    dtensors = 0
    seen_params = set()
    for param in transformer.parameters():
        if param.grad is None:
            continue
        grad = local_tensor(param.grad)
        seen_params.add(id(param))
        tensors += 1
        dtensors += int(hasattr(param.grad, "_local_tensor"))
        elements += grad.numel()
    for owner_param, _, grad in iter_fsdp2_grad_sources(transformer):
        if grad is None or id(owner_param) in seen_params:
            continue
        tensors += 1
        elements += grad.numel()
    return tensors, elements, dtensors


def scale_current_grads(transformer, scale):
    tensors = 0
    elements = 0
    with torch.no_grad():
        for _, _, grad in iter_fsdp2_grad_sources(transformer):
            if grad is None:
                continue
            grad.mul_(float(scale))
            tensors += 1
            elements += grad.numel()
    return tensors, elements


class FSDP2NoSync:
    def __init__(self, module):
        self.module = module

    def __enter__(self):
        self.module.set_requires_gradient_sync(False)
        return self

    def __exit__(self, exc_type, exc, tb):
        self.module.set_requires_gradient_sync(True)
        return False


def fsdp2_no_sync_context(transformer, enabled=True):
    if not enabled:
        return nullcontext()
    return FSDP2NoSync(transformer)


def apply_fsdp2_checkpointing(
    model,
    no_split_modules,
    p=1.0,
    checkpoint_context_fn=None,
):
    def check_fn(submodule):
        if not isinstance(submodule, no_split_modules):
            return False
        if p >= 1.0:
            return True
        return (hash(submodule) % 1000) / 1000.0 < p

    wrapper_fn = functools.partial(
        checkpoint_wrapper,
        checkpoint_impl=CheckpointImpl.NO_REENTRANT,
    )
    if checkpoint_context_fn is not None:
        wrapper_fn = functools.partial(
            checkpoint_wrapper,
            checkpoint_impl=CheckpointImpl.NO_REENTRANT,
            context_fn=checkpoint_context_fn,
        )
    apply_activation_checkpointing(
        model,
        checkpoint_wrapper_fn=wrapper_fn,
        check_fn=check_fn,
    )


def wrap_with_fsdp2(
    transformer,
    no_split_modules,
    master_weight_type="bf16",
    shard_frozen_params=False,
    keep_unsharded_after_forward=False,
    param_dtype=None,
    reduce_dtype=None,
):
    weight_type = torch.float32 if master_weight_type == "fp32" else torch.bfloat16
    param_dtype = weight_type if param_dtype is None else param_dtype
    reduce_dtype = weight_type if reduce_dtype is None else reduce_dtype
    mp_policy = FSDP2MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        output_dtype=None,
        cast_forward_inputs=False,
    )
    frozen_params = set()
    if not shard_frozen_params:
        frozen_params = {param for param in transformer.parameters() if not param.requires_grad}
    if frozen_params:
        transformer.to(torch.cuda.current_device())

    wrapped_module_ignored_params = {}
    modules_to_wrap = [
        module for module in list(transformer.modules()) if isinstance(module, no_split_modules)
    ]
    for module in modules_to_wrap + [transformer]:
        if not frozen_params:
            continue
        module_ignored_params = {param for param in module.parameters() if param in frozen_params}
        if module_ignored_params:
            wrapped_module_ignored_params[module] = module_ignored_params

    transformer._fsdp2_ignored_param_count = len(frozen_params)
    transformer._fsdp2_ignored_param_numel = sum(param.numel() for param in frozen_params)

    wrapped_blocks = 0
    for module in modules_to_wrap:
        fully_shard(
            module,
            mp_policy=mp_policy,
            reshard_after_forward=not keep_unsharded_after_forward,
            ignored_params=wrapped_module_ignored_params.get(module),
        )
        wrapped_blocks += 1
    fully_shard(
        transformer,
        mp_policy=mp_policy,
        reshard_after_forward=not keep_unsharded_after_forward,
        ignored_params=wrapped_module_ignored_params.get(transformer),
    )
    return transformer, wrapped_blocks


def iter_fsdp2_param_groups(transformer):
    seen = set()
    for module in transformer.modules():
        if not hasattr(module, "_get_fsdp_state"):
            continue
        state = module._get_fsdp_state()
        fsdp_param_group = getattr(state, "_fsdp_param_group", None)
        if fsdp_param_group is None or id(fsdp_param_group) in seen:
            continue
        seen.add(id(fsdp_param_group))
        yield state, fsdp_param_group


def flush_fsdp2_gradient_sync_manual(transformer):
    states_and_groups = list(iter_fsdp2_param_groups(transformer))
    for _, fsdp_param_group in states_and_groups:
        fsdp_param_group.post_backward()
    for state, fsdp_param_group in states_and_groups:
        state._training_state = TrainingState.IDLE
        fsdp_param_group._training_state = TrainingState.IDLE
        fsdp_param_group.finalize_backward()
    if states_and_groups:
        comm_ctx = states_and_groups[0][0]._comm_ctx
        if comm_ctx.reduce_scatter_state is not None:
            torch.cuda.current_stream().wait_event(comm_ctx.reduce_scatter_state.event)
            comm_ctx.reduce_scatter_state = None


def wait_fsdp2_pending_reduce_scatter(transformer):
    states_and_groups = list(iter_fsdp2_param_groups(transformer))
    if not states_and_groups:
        return False
    comm_ctx = states_and_groups[0][0]._comm_ctx
    reduce_scatter_state = comm_ctx.reduce_scatter_state
    if reduce_scatter_state is None:
        return False
    torch.cuda.current_stream().wait_event(reduce_scatter_state.event)
    comm_ctx.reduce_scatter_state = None
    return True


class CPUShardedGradAccumulator(list):
    def __init__(self, size):
        super().__init__([None for _ in range(size)])
        self.pending_futures = deque()
        self.pending_headroom_events = deque()
        self.copy_stream = None
        self.verification_grads = None


_CPU_ACCUMULATOR_EXECUTOR = None


def cpu_accumulator_executor():
    global _CPU_ACCUMULATOR_EXECUTOR
    if _CPU_ACCUMULATOR_EXECUTOR is None:
        _CPU_ACCUMULATOR_EXECUTOR = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="sharded-grad-accumulator",
        )
    return _CPU_ACCUMULATOR_EXECUTOR


def add_cpu_grad_pairs(pairs):
    start = time.perf_counter()
    with torch.no_grad():
        for destination, source in pairs:
            destination.add_(source)
    return {"cpu_add_seconds": time.perf_counter() - start}


def record_cpu_accumulator_result(result, timing_stats):
    if timing_stats is None:
        return
    for key, value in result.items():
        timing_stats[key] = timing_stats.get(key, 0.0) + float(value)


def collect_cpu_accumulator_futures(
    accumulated_grads,
    timing_stats=None,
    wait_for_all=False,
):
    futures = getattr(accumulated_grads, "pending_futures", None)
    if not futures:
        return
    wait_start = time.perf_counter()
    collected = 0
    while futures and (wait_for_all or futures[0].done()):
        record_cpu_accumulator_result(futures.popleft().result(), timing_stats)
        collected += 1
    wait_seconds = time.perf_counter() - wait_start
    if timing_stats is not None and collected:
        timing_stats["cpu_wait_seconds"] = timing_stats.get("cpu_wait_seconds", 0.0) + wait_seconds


def offload_and_accumulate_grad_pairs(
    pairs,
    device,
    copy_stream,
    headroom_event,
    headroom_fraction,
):
    torch.cuda.set_device(device)
    worker_start = time.perf_counter()
    pair_queue = deque(pairs)
    # Future keeps its argument list alive until the worker returns. Empty that
    # list now so each GPU source can be released immediately after its D2H copy.
    pairs.clear()
    max_elements_by_dtype = defaultdict(int)
    for _, source, _ in pair_queue:
        max_elements_by_dtype[source.dtype] = max(
            max_elements_by_dtype[source.dtype],
            source.numel(),
        )
    staging_start = time.perf_counter()
    staging_by_dtype = {
        dtype: torch.empty(
            elements,
            device="cpu",
            dtype=dtype,
            pin_memory=True,
        )
        for dtype, elements in max_elements_by_dtype.items()
    }
    staging_allocation_seconds = time.perf_counter() - staging_start

    d2h_seconds = 0.0
    cpu_store_seconds = 0.0
    cpu_add_seconds = 0.0
    total_bytes = sum(source.numel() * source.element_size() for _, source, _ in pair_queue)
    headroom_bytes = int(total_bytes * float(headroom_fraction))
    copied_bytes = 0
    try:
        with torch.no_grad():
            while pair_queue:
                destination, source, accumulate = pair_queue.popleft()
                if not source.is_contiguous():
                    raise RuntimeError(
                        "Async CPU accumulator requires contiguous sharded gradients"
                    )
                source_flat = source.view(-1)
                destination_flat = destination.view(-1)
                source_bytes = source.numel() * source.element_size()
                staging = staging_by_dtype[source.dtype][: source.numel()]
                copy_start = time.perf_counter()
                event = torch.cuda.Event()
                with torch.cuda.stream(copy_stream):
                    staging.copy_(source_flat, non_blocking=True)
                    event.record(copy_stream)
                event.synchronize()
                d2h_seconds += time.perf_counter() - copy_start
                copied_bytes += source_bytes
                del source, source_flat
                if copied_bytes >= headroom_bytes and not headroom_event.is_set():
                    headroom_event.set()
                cpu_start = time.perf_counter()
                if accumulate:
                    destination_flat.add_(staging)
                    cpu_add_seconds += time.perf_counter() - cpu_start
                else:
                    destination_flat.copy_(staging)
                    cpu_store_seconds += time.perf_counter() - cpu_start
    finally:
        headroom_event.set()
    return {
        "d2h_seconds": d2h_seconds,
        "cpu_store_seconds": cpu_store_seconds,
        "cpu_add_seconds": cpu_add_seconds,
        "staging_allocation_seconds": staging_allocation_seconds,
        "offload_worker_seconds": time.perf_counter() - worker_start,
    }


def add_current_sharded_grads_to_accumulator(
    transformer,
    accumulated_grads,
    accumulator_device="gpu",
    timing_stats=None,
    overlap_cpu_offload=False,
    cpu_offload_headroom_fraction=0.5,
    copy_stream_priority=-1,
    verify_cpu_offload=False,
):
    if accumulator_device not in {"gpu", "cpu"}:
        raise ValueError(f"Unsupported gradient accumulator device: {accumulator_device}")
    grad_tensors = 0
    grad_elements = 0
    if accumulated_grads is None:
        if accumulator_device == "cpu":
            accumulated_grads = CPUShardedGradAccumulator(sum(1 for _ in transformer.parameters()))
        else:
            accumulated_grads = [None for _ in transformer.parameters()]
    with torch.no_grad():
        if accumulator_device == "cpu":
            if overlap_cpu_offload:
                collect_cpu_accumulator_futures(
                    accumulated_grads,
                    timing_stats,
                    wait_for_all=False,
                )
                offload_pairs = []
                if verify_cpu_offload and accumulated_grads.verification_grads is None:
                    accumulated_grads.verification_grads = [None for _ in transformer.parameters()]
                for idx, param in enumerate(transformer.parameters()):
                    grad = param.grad
                    if grad is None:
                        continue
                    grad_local = local_tensor(grad).detach()
                    grad_tensors += 1
                    grad_elements += grad_local.numel()
                    if verify_cpu_offload:
                        reference = grad_local.to(device="cpu")
                        if accumulated_grads.verification_grads[idx] is None:
                            accumulated_grads.verification_grads[idx] = reference
                        else:
                            accumulated_grads.verification_grads[idx].add_(reference)
                    metadata = {
                        "is_dtensor": hasattr(grad, "_local_tensor"),
                        "device_mesh": getattr(grad, "device_mesh", None),
                        "placements": getattr(grad, "placements", None),
                        "shape": tuple(grad.shape),
                        "stride": tuple(grad.stride()),
                    }
                    accumulate = accumulated_grads[idx] is not None
                    if not accumulate:
                        accumulated_grads[idx] = {
                            "local": torch.empty_like(grad_local, device="cpu"),
                            **metadata,
                        }
                    offload_pairs.append(
                        (
                            accumulated_grads[idx]["local"],
                            grad_local,
                            accumulate,
                        )
                    )
                    param.grad = None
                if accumulated_grads.copy_stream is None:
                    accumulated_grads.copy_stream = torch.cuda.Stream(
                        device=torch.cuda.current_device(),
                        priority=copy_stream_priority,
                    )
                headroom_event = threading.Event()
                accumulated_grads.pending_headroom_events.append(headroom_event)
                accumulated_grads.pending_futures.append(
                    cpu_accumulator_executor().submit(
                        offload_and_accumulate_grad_pairs,
                        offload_pairs,
                        torch.cuda.current_device(),
                        accumulated_grads.copy_stream,
                        headroom_event,
                        cpu_offload_headroom_fraction,
                    )
                )
                return accumulated_grads, grad_tensors, grad_elements

            copied_grads = []
            torch.cuda.synchronize()
            copy_start = time.perf_counter()
            for idx, param in enumerate(transformer.parameters()):
                grad = param.grad
                if grad is None:
                    continue
                grad_local = local_tensor(grad)
                grad_tensors += 1
                grad_elements += grad_local.numel()
                copied_grads.append(
                    (
                        idx,
                        grad_local.detach().to(device="cpu"),
                        {
                            "is_dtensor": hasattr(grad, "_local_tensor"),
                            "device_mesh": getattr(grad, "device_mesh", None),
                            "placements": getattr(grad, "placements", None),
                            "shape": tuple(grad.shape),
                            "stride": tuple(grad.stride()),
                        },
                    )
                )
                param.grad = None
            torch.cuda.synchronize()
            if timing_stats is not None:
                timing_stats["d2h_seconds"] = time.perf_counter() - copy_start

            collect_cpu_accumulator_futures(
                accumulated_grads,
                timing_stats,
                wait_for_all=True,
            )
            add_pairs = []
            for idx, cpu_local, metadata in copied_grads:
                if accumulated_grads[idx] is None:
                    accumulated_grads[idx] = {"local": cpu_local, **metadata}
                else:
                    add_pairs.append((accumulated_grads[idx]["local"], cpu_local))
            if add_pairs:
                accumulated_grads.pending_futures.append(
                    cpu_accumulator_executor().submit(
                        add_cpu_grad_pairs,
                        add_pairs,
                    )
                )
            return accumulated_grads, grad_tensors, grad_elements

        if timing_stats is not None:
            torch.cuda.synchronize()
            add_start = time.perf_counter()
        for idx, param in enumerate(transformer.parameters()):
            grad = param.grad
            if grad is None:
                continue
            grad_local = local_tensor(grad)
            grad_tensors += 1
            grad_elements += grad_local.numel()
            if accumulated_grads[idx] is None:
                accumulated_grads[idx] = grad.detach().clone()
            else:
                accumulated_grads[idx].add_(grad.detach())
            param.grad = None
        if timing_stats is not None:
            torch.cuda.synchronize()
            timing_stats["gpu_add_seconds"] = time.perf_counter() - add_start
    return accumulated_grads, grad_tensors, grad_elements


def wait_for_cpu_accumulator_headroom(accumulated_grads):
    events = getattr(accumulated_grads, "pending_headroom_events", None)
    if not events:
        return False
    events.popleft().wait()
    return True


def install_accumulated_grads(
    transformer,
    accumulated_grads,
    accumulator_device="gpu",
    timing_stats=None,
):
    if accumulator_device not in {"gpu", "cpu"}:
        raise ValueError(f"Unsupported gradient accumulator device: {accumulator_device}")
    grad_tensors = 0
    grad_elements = 0
    with torch.no_grad():
        if accumulator_device == "cpu":
            collect_cpu_accumulator_futures(
                accumulated_grads,
                timing_stats,
                wait_for_all=True,
            )
            verification_grads = getattr(
                accumulated_grads,
                "verification_grads",
                None,
            )
            if verification_grads is not None:
                mismatch_elements = 0
                compared_elements = 0
                max_abs = 0.0
                diff_sq = 0.0
                reference_sq = 0.0
                for grad, reference in zip(accumulated_grads, verification_grads):
                    if grad is None or reference is None:
                        continue
                    local = grad["local"]
                    mismatch_elements += int(torch.count_nonzero(local != reference))
                    compared_elements += local.numel()
                    difference = local.float() - reference.float()
                    max_abs = max(max_abs, float(difference.abs().max()))
                    diff_sq += float((difference.double() * difference.double()).sum())
                    reference_float = reference.float()
                    reference_sq += float(
                        (reference_float.double() * reference_float.double()).sum()
                    )
                if timing_stats is not None:
                    timing_stats.update(
                        {
                            "verification_mismatch_elements": mismatch_elements,
                            "verification_compared_elements": compared_elements,
                            "verification_max_abs": max_abs,
                            "verification_diff_sq": diff_sq,
                            "verification_reference_sq": reference_sq,
                        }
                    )
                accumulated_grads.verification_grads = None
            copied_grads = []
            torch.cuda.synchronize()
            copy_start = time.perf_counter()
            for param, grad in zip(transformer.parameters(), accumulated_grads):
                if grad is None:
                    copied_grads.append(None)
                    continue
                copied_grads.append(grad["local"].to(device=local_tensor(param).device))
            torch.cuda.synchronize()
            if timing_stats is not None:
                timing_stats["h2d_seconds"] = time.perf_counter() - copy_start

            wrap_start = time.perf_counter()
            for param, grad, local in zip(
                transformer.parameters(), accumulated_grads, copied_grads
            ):
                if grad is None:
                    param.grad = None
                    continue
                if grad["is_dtensor"]:
                    installed_grad = DTensor.from_local(
                        local,
                        device_mesh=grad["device_mesh"],
                        placements=grad["placements"],
                        run_check=False,
                        shape=torch.Size(grad["shape"]),
                        stride=grad["stride"],
                    )
                else:
                    installed_grad = local
                param.grad = installed_grad
                grad_tensors += 1
                grad_elements += local.numel()
            if timing_stats is not None:
                timing_stats["install_wrap_seconds"] = time.perf_counter() - wrap_start
            return grad_tensors, grad_elements

        for param, grad in zip(transformer.parameters(), accumulated_grads):
            param.grad = grad
            if grad is not None:
                grad_local = local_tensor(grad)
                grad_tensors += 1
                grad_elements += grad_local.numel()
    return grad_tensors, grad_elements


def active_lora_adapter_names(module):
    active_adapters = getattr(module, "active_adapters", None)
    if active_adapters is None:
        active_adapters = getattr(module, "active_adapter", "default")
    if isinstance(active_adapters, str):
        return [active_adapters]
    return list(active_adapters)


def is_lora_layer(module):
    return bool(LoraLayer) and isinstance(module, LoraLayer)


def iter_lora_trainable_modules(module):
    for adapter_name in active_lora_adapter_names(module):
        lora_a = module.lora_A[adapter_name] if adapter_name in module.lora_A else None
        lora_b = module.lora_B[adapter_name] if adapter_name in module.lora_B else None
        if lora_a is not None:
            yield lora_a
        if lora_b is not None:
            yield lora_b


def module_param_key(module, param_name):
    return (id(module), param_name)


def fsdp2_param_map(transformer):
    mapping = {}
    for module in transformer.modules():
        if not hasattr(module, "_get_fsdp_state"):
            continue
        state = module._get_fsdp_state()
        group = getattr(state, "_fsdp_param_group", None)
        if group is None:
            continue
        for fsdp_param in group.fsdp_params:
            info = fsdp_param._module_info
            mapping[module_param_key(info.module, info.param_name)] = fsdp_param
    return mapping


def tensor_nbytes(tensor):
    return tensor.numel() * tensor.element_size()


def release_completed_staging_buffers(in_flight):
    retained = deque()
    released_bytes = 0
    while in_flight:
        event, tensor, nbytes = in_flight.popleft()
        if event.query():
            released_bytes += nbytes
        else:
            retained.append((event, tensor, nbytes))
    in_flight.extend(retained)
    return released_bytes


def wait_for_staging_budget(in_flight, max_inflight_bytes):
    released_bytes = 0
    while in_flight and sum(item[2] for item in in_flight) > max_inflight_bytes:
        event, tensor, nbytes = in_flight.popleft()
        event.synchronize()
        del tensor
        released_bytes += nbytes
    return released_bytes


def weighted_sum_grad_sample_cpu_pinned(
    grad_sample,
    advantage_values,
    device,
    copy_stream,
    in_flight_staging,
    max_inflight_pinned_bytes,
):
    if grad_sample.device.type != "cpu":
        advantages = torch.tensor(advantage_values, device=device, dtype=torch.float32)
        acc = torch.zeros(grad_sample.shape[1:], device=device, dtype=grad_sample.dtype)
        for sample_index, advantage in enumerate(advantages):
            acc.add_(grad_sample[sample_index], alpha=float(advantage))
        return acc, {
            "cpu_synth_elements": 0,
            "h2d_elements": 0,
            "pinned_staging_elements": 0,
            "fallback_gpu_elements": int(grad_sample[0].numel()),
            "released_pinned_bytes": 0,
        }

    stats = {
        "cpu_synth_elements": int(grad_sample.numel()),
        "h2d_elements": int(grad_sample[0].numel()),
        "pinned_staging_elements": int(grad_sample[0].numel()),
        "fallback_gpu_elements": 0,
        "released_pinned_bytes": 0,
    }
    stats["released_pinned_bytes"] += release_completed_staging_buffers(in_flight_staging)
    stats["released_pinned_bytes"] += wait_for_staging_budget(
        in_flight_staging, max_inflight_pinned_bytes
    )

    acc_cpu = torch.empty(
        grad_sample.shape[1:],
        device="cpu",
        dtype=grad_sample.dtype,
        pin_memory=True,
    )
    acc_cpu.copy_(grad_sample[0], non_blocking=False)
    acc_cpu.mul_(advantage_values[0])
    for sample_index in range(1, len(advantage_values)):
        acc_cpu.add_(grad_sample[sample_index], alpha=advantage_values[sample_index])

    acc_gpu = torch.empty(acc_cpu.shape, device=device, dtype=acc_cpu.dtype)
    with torch.cuda.stream(copy_stream):
        acc_gpu.copy_(acc_cpu, non_blocking=True)
        event = torch.cuda.Event()
        event.record(copy_stream)
    in_flight_staging.append((event, acc_cpu, tensor_nbytes(acc_cpu)))
    return acc_gpu, stats


class LinearAndRMSNormGradSampleCollector:
    def __init__(
        self,
        model,
        batch_size,
        storage_mode,
        grad_sample_dtype,
        checkpointed_module_classes=(),
        clear_checkpointed_activations=True,
        skip_checkpointed_first_forward=False,
        accumulate_grad_samples=False,
        capture_mode="lora",
        batch_repeats=1,
    ):
        self.model = model
        self.batch_size = batch_size
        self.storage_mode = storage_mode
        self.grad_sample_dtype = grad_sample_dtype
        self.checkpointed_module_classes = checkpointed_module_classes
        self.clear_checkpointed_activations = clear_checkpointed_activations
        self.skip_checkpointed_first_forward = skip_checkpointed_first_forward
        self.accumulate_grad_samples = accumulate_grad_samples
        self.capture_mode = capture_mode
        self.batch_repeats = int(batch_repeats)
        if self.batch_repeats <= 0:
            raise ValueError("batch_repeats must be positive")
        self.handles = []
        self.module_names = {}
        self.lora_adapters = {}
        self.checkpointed_linear_ids = set()
        self.grad_samples = {}
        self.stats = defaultdict(int)
        self.enabled = True
        self._register()

    def _is_supported_module(self, module):
        if self.capture_mode == "lora":
            return is_lora_layer(module)
        return isinstance(module, nn.Linear) or isinstance(module, RMSNorm)

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)

    def _register(self):
        for module in self.model.modules():
            if isinstance(module, self.checkpointed_module_classes):
                for child in module.modules():
                    if self._is_supported_module(child):
                        self.checkpointed_linear_ids.add(id(child))

        for name, module in self.model.named_modules():
            if not self._is_supported_module(module):
                continue
            self.module_names[id(module)] = name
            module._hook_grad_sample_activations = []
            if self.capture_mode == "lora":
                adapters = []
                for adapter_name in active_lora_adapter_names(module):
                    lora_a = module.lora_A[adapter_name] if adapter_name in module.lora_A else None
                    lora_b = module.lora_B[adapter_name] if adapter_name in module.lora_B else None
                    adapters.append((adapter_name, lora_a, lora_b))
                self.lora_adapters[id(module)] = adapters
            if self.skip_checkpointed_first_forward and id(module) in self.checkpointed_linear_ids:
                self.handles.append(
                    module.register_forward_pre_hook(self._save_activation_pre_hook)
                )
            else:
                self.handles.append(module.register_forward_hook(self._save_activation))
            self.handles.append(module.register_full_backward_hook(self._capture_grad_sample))
            if isinstance(module, nn.Linear):
                self.stats["linear_modules"] += 1
            elif isinstance(module, RMSNorm):
                self.stats["rmsnorm_modules"] += 1
            else:
                self.stats["lora_modules"] += 1
            if self.capture_mode == "lora":
                for child in iter_lora_trainable_modules(module):
                    for _, param in child.named_parameters(recurse=False):
                        if param.requires_grad:
                            self.stats["covered_param_tensors"] += 1
                            self.stats["covered_param_elements"] += param.numel()
            else:
                for _, param in module.named_parameters(recurse=False):
                    self.stats["covered_param_tensors"] += 1
                    self.stats["covered_param_elements"] += param.numel()

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for module in self.model.modules():
            if hasattr(module, "_hook_grad_sample_activations"):
                delattr(module, "_hook_grad_sample_activations")

    def capture_health(self):
        error_keys = (
            "activation_bad_batch",
            "missing_grad_output",
            "missing_activation",
            "grad_bad_batch",
            "missing_cached_lora_adapters",
            "missing_lora_adapter",
        )
        errors = {key: int(self.stats[key]) for key in error_keys if self.stats[key]}
        pending_activations = sum(
            len(module._hook_grad_sample_activations)
            for module in self.model.modules()
            if hasattr(module, "_hook_grad_sample_activations")
        )
        return {
            "errors": errors,
            "pending_activations": int(pending_activations),
        }

    def assert_capture_complete(self):
        health = self.capture_health()
        if health["errors"] or health["pending_activations"]:
            raise RuntimeError(f"Incomplete grad-sample capture: {health}")

    def clear_checkpointed_forward_activations(self):
        if not self.clear_checkpointed_activations:
            return
        cleared = 0
        for module in self.model.modules():
            if (
                self._is_supported_module(module)
                and id(module) in self.checkpointed_linear_ids
                and hasattr(module, "_hook_grad_sample_activations")
            ):
                cleared += len(module._hook_grad_sample_activations)
                module._hook_grad_sample_activations.clear()
        self.stats["cleared_checkpointed_activations"] += cleared

    def _save_activation(self, module, inputs, output):
        self._save_activation_inputs(module, inputs)

    def _save_activation_pre_hook(self, module, inputs):
        self._save_activation_inputs(module, inputs)

    def _save_activation_inputs(self, module, inputs):
        if not self.enabled:
            return
        if len(inputs) == 0 or not torch.is_tensor(inputs[0]):
            return
        activation = inputs[0]
        expected_batch = self.batch_size * self.batch_repeats
        if activation.shape[0] != expected_batch:
            self.stats["activation_bad_batch"] += 1
            return
        is_checkpointed = id(module) in self.checkpointed_linear_ids
        is_recompute = _GRAD_SAMPLE_CHECKPOINT_RECOMPUTE.get()
        if self.skip_checkpointed_first_forward and is_checkpointed and not is_recompute:
            self.stats["skipped_checkpointed_first_forward_activations"] += 1
            return
        module._hook_grad_sample_activations.append(activation.detach())
        self.stats["saved_activations"] += 1
        if is_checkpointed and is_recompute:
            self.stats["saved_checkpointed_recompute_activations"] += 1

    def _capture_grad_sample(self, module, grad_input, grad_output):
        if not self.enabled:
            return
        if len(grad_output) == 0 or grad_output[0] is None:
            self.stats["missing_grad_output"] += 1
            return
        if not getattr(module, "_hook_grad_sample_activations", None):
            self.stats["missing_activation"] += 1
            return
        activation = module._hook_grad_sample_activations.pop()
        backprops = grad_output[0].detach()
        physical_batch = self.batch_size * self.batch_repeats
        if activation.shape[0] != physical_batch or backprops.shape[0] != physical_batch:
            self.stats["grad_bad_batch"] += 1
            return

        dtype = self.grad_sample_dtype or backprops.dtype
        grad_outputs_to_store = []
        with torch.no_grad():
            if self.capture_mode == "lora":
                activation = activation.reshape(physical_batch, -1, activation.shape[-1]).to(dtype)
                backprops = backprops.reshape(physical_batch, -1, backprops.shape[-1]).to(dtype)
                lora_adapters = self.lora_adapters.get(id(module), [])
                if not lora_adapters:
                    self.stats["missing_cached_lora_adapters"] += 1
                for adapter_name, lora_a, lora_b in lora_adapters:
                    if lora_a is None or lora_b is None:
                        self.stats["missing_lora_adapter"] += 1
                        continue
                    dropout = (
                        module.lora_dropout[adapter_name]
                        if adapter_name in module.lora_dropout
                        else None
                    )
                    if dropout is not None and hasattr(dropout, "p") and float(dropout.p) != 0.0:
                        raise NotImplementedError("LoRA grad-sample hook requires lora_dropout=0.0")
                    scale = float(module.scaling[adapter_name])
                    lora_mid = torch.matmul(activation, lora_a.weight.detach().to(dtype).t())
                    grad_mid = torch.matmul(backprops, lora_b.weight.detach().to(dtype))
                    grad_b = torch.einsum("bno,bnr->bor", backprops, lora_mid) * scale
                    grad_mid = grad_mid * scale
                    grad_a = torch.einsum("bnr,bni->bri", grad_mid, activation)
                    grad_outputs_to_store.append((lora_a, "weight", grad_a))
                    grad_outputs_to_store.append((lora_b, "weight", grad_b))
            elif isinstance(module, nn.Linear):
                activation = activation.reshape(physical_batch, -1, activation.shape[-1]).to(dtype)
                backprops = backprops.reshape(physical_batch, -1, backprops.shape[-1]).to(dtype)
                grad_outputs_to_store.append(
                    (module, "weight", torch.einsum("bno,bni->boi", backprops, activation))
                )
                if module.bias is not None:
                    grad_outputs_to_store.append((module, "bias", backprops.sum(dim=1)))
            else:
                normalized = activation * torch.rsqrt(
                    activation.to(torch.float32).pow(2).mean(-1, keepdim=True) + module.eps
                )
                if module.weight is not None and module.weight.dtype in (
                    torch.float16,
                    torch.bfloat16,
                ):
                    normalized = normalized.to(module.weight.dtype)
                normalized = normalized.to(dtype)
                backprops = backprops.to(dtype)
                param_ndim = module.weight.ndim if module.weight is not None else module.bias.ndim
                reduce_dims = tuple(range(1, normalized.ndim - param_ndim))
                if module.weight is not None:
                    weight_gs = backprops * normalized
                    if reduce_dims:
                        weight_gs = weight_gs.sum(dim=reduce_dims)
                    grad_outputs_to_store.append((module, "weight", weight_gs))
                if module.bias is not None:
                    bias_gs = backprops
                    if reduce_dims:
                        bias_gs = bias_gs.sum(dim=reduce_dims)
                    grad_outputs_to_store.append((module, "bias", bias_gs))
            self.stats["captured_modules"] += 1
            if self.batch_repeats > 1:
                grad_outputs_to_store = [
                    (
                        target_module,
                        param_name,
                        grad_sample.reshape(
                            self.batch_repeats,
                            self.batch_size,
                            *grad_sample.shape[1:],
                        ).sum(dim=0),
                    )
                    for target_module, param_name, grad_sample in grad_outputs_to_store
                ]
                self.stats["folded_physical_batches"] += 1
        for target_module, param_name, grad_sample in grad_outputs_to_store:
            self._store(target_module, param_name, grad_sample)

    def _store(self, module, param_name, grad_sample):
        key = module_param_key(module, param_name)
        if self.storage_mode == "cpu":
            grad_sample = grad_sample.cpu()
        elif self.storage_mode == "none":
            self.stats["grad_sample_elements_observed"] += grad_sample.numel()
            return
        if self.accumulate_grad_samples and key in self.grad_samples:
            self.grad_samples[key].add_(grad_sample)
            self.stats["grad_sample_accumulated_tensors"] += 1
            self.stats["grad_sample_accumulated_elements"] += grad_sample.numel()
            return
        self.grad_samples[key] = grad_sample
        self.stats["grad_sample_tensors"] += 1
        self.stats["grad_sample_elements"] += grad_sample.numel()
        if grad_sample.device.type == "cpu":
            self.stats["grad_sample_cpu_elements"] += grad_sample.numel()
        else:
            self.stats["grad_sample_device_elements"] += grad_sample.numel()

    def synthesize_weighted_grad_into_fsdp(
        self,
        transformer,
        advantages,
        device,
        drop_grad_sample=False,
        synthesis_mode="cpu_pinned",
        max_inflight_pinned_bytes=4 * 1024**3,
        grad_samples=None,
        accumulate_into_existing=False,
    ):
        fsdp_map = fsdp2_param_map(transformer)
        tensors = 0
        elements = 0
        missing_fsdp_params = 0
        cpu_synth_elements = 0
        h2d_elements = 0
        pinned_staging_elements = 0
        fallback_gpu_elements = 0
        released_pinned_bytes = 0
        advantage_values = [float(value) for value in advantages.detach().cpu()]
        in_flight_staging = deque()
        copy_stream = torch.cuda.Stream(device=device)
        with torch.no_grad():
            source_grad_samples = self.grad_samples if grad_samples is None else grad_samples
            for key in list(source_grad_samples.keys()):
                grad_sample = source_grad_samples[key]
                fsdp_param = fsdp_map.get(key)
                if fsdp_param is None:
                    missing_fsdp_params += 1
                    if drop_grad_sample and grad_samples is None:
                        del self.grad_samples[key]
                    continue
                acc, synth_stats = weighted_sum_grad_sample_cpu_pinned(
                    grad_sample,
                    advantage_values,
                    device,
                    copy_stream,
                    in_flight_staging,
                    max_inflight_pinned_bytes,
                )
                cpu_synth_elements += synth_stats["cpu_synth_elements"]
                h2d_elements += synth_stats["h2d_elements"]
                pinned_staging_elements += synth_stats["pinned_staging_elements"]
                fallback_gpu_elements += synth_stats["fallback_gpu_elements"]
                released_pinned_bytes += synth_stats["released_pinned_bytes"]
                if accumulate_into_existing and fsdp_param.unsharded_accumulated_grad is not None:
                    fsdp_param.unsharded_accumulated_grad_data.add_(acc)
                elif (
                    accumulate_into_existing
                    and hasattr(fsdp_param, "_unsharded_param")
                    and fsdp_param._unsharded_param.grad is not None
                ):
                    fsdp_param.unsharded_grad_data.add_(acc)
                else:
                    if hasattr(fsdp_param, "_unsharded_param"):
                        fsdp_param._unsharded_param.grad = None
                    fsdp_param.sharded_param.grad = None
                    fsdp_param.unsharded_accumulated_grad = acc
                tensors += 1
                elements += acc.numel()
                if drop_grad_sample and grad_samples is None:
                    del self.grad_samples[key]
            copy_stream.synchronize()
            in_flight_staging.clear()
            if drop_grad_sample:
                self.grad_samples.clear()
        return {
            "synthesized_tensors": int(tensors),
            "synthesized_elements": int(elements),
            "missing_fsdp_params": int(missing_fsdp_params),
            "synthesis_mode": synthesis_mode,
            "cpu_synth_elements": int(cpu_synth_elements),
            "h2d_elements": int(h2d_elements),
            "pinned_staging_elements": int(pinned_staging_elements),
            "fallback_gpu_elements": int(fallback_gpu_elements),
            "released_pinned_bytes": int(released_pinned_bytes),
        }

    def uncovered_stats(self):
        covered_ids = set()
        for module in self.model.modules():
            if self._is_supported_module(module):
                if self.capture_mode == "lora":
                    for child in iter_lora_trainable_modules(module):
                        for _, param in child.named_parameters(recurse=False):
                            if param.requires_grad:
                                covered_ids.add(id(param))
                else:
                    for _, param in module.named_parameters(recurse=False):
                        covered_ids.add(id(param))
        total_tensors = 0
        total_elements = 0
        uncovered_tensors = 0
        uncovered_elements = 0
        for param in self.model.parameters():
            if self.capture_mode == "lora" and not param.requires_grad:
                continue
            total_tensors += 1
            total_elements += param.numel()
            if id(param) not in covered_ids:
                uncovered_tensors += 1
                uncovered_elements += param.numel()
        return {
            "total_param_tensors": total_tensors,
            "total_param_elements": total_elements,
            "uncovered_param_tensors": uncovered_tensors,
            "uncovered_param_elements": uncovered_elements,
        }


def dtype_from_arg(value):
    if value == "bf16":
        return torch.bfloat16
    if value == "fp32":
        return torch.float32
    if value == "fp16":
        return torch.float16
    if value == "auto":
        return None
    raise ValueError(value)
