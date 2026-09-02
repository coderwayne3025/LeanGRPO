# Copyright (c) [2026]
# SPDX-License-Identifier: Apache-2.0
#
# Per-sample gradient runtime for LeanGRPO-Reweight.
#
# This registers Opacus-style hooks on nn.Linear and RMSNorm modules:
#   forward hook saves the per-sample activation
#   backward hook receives per-sample backprops and materializes
#       weight.grad_sample: [batch, out_features, in_features]
#       bias.grad_sample:   [batch, out_features]
#       rms.weight.grad_sample: [batch, *weight.shape]
#
# The collector covers Linear and RMSNorm parameters with explicit per-sample
# formulas and supports LoRA adapters, activation checkpointing, and CFG folding.

import contextvars
from collections import defaultdict, deque
from contextlib import contextmanager

import torch
import torch.distributed as dist
import torch.nn as nn
from diffusers.models.normalization import RMSNorm
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointWrapper,
)

try:
    from peft.tuners.lora.layer import LoraLayer
except Exception:
    LoraLayer = ()

_GRAD_SAMPLE_CHECKPOINT_RECOMPUTE = contextvars.ContextVar(
    "grad_sample_checkpoint_recompute",
    default=False,
)


def _rank0_print(rank, payload):
    if rank == 0:
        print(payload, flush=True)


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


def _as_float_tensor(value, device):
    return torch.tensor(float(value), device=device, dtype=torch.float64)


def _module_param_key(module, param_name):
    return (id(module), param_name)


def _active_lora_adapter_names(module):
    active_adapters = getattr(module, "active_adapters", None)
    if active_adapters is None:
        active_adapters = getattr(module, "active_adapter", "default")
    if isinstance(active_adapters, str):
        return [active_adapters]
    return list(active_adapters)


def _is_lora_layer(module):
    return bool(LoraLayer) and isinstance(module, LoraLayer)


def _iter_lora_trainable_modules(module):
    for adapter_name in _active_lora_adapter_names(module):
        lora_a = module.lora_A[adapter_name] if adapter_name in module.lora_A else None
        lora_b = module.lora_B[adapter_name] if adapter_name in module.lora_B else None
        if lora_a is not None:
            yield lora_a
        if lora_b is not None:
            yield lora_b


def _fsdp2_param_map(transformer):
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
            mapping[_module_param_key(info.module, info.param_name)] = fsdp_param
    return mapping


def _make_fake_advantages(args, device):
    if args.advantage_pattern == "ones":
        return torch.ones(args.prompt_batch_size, device=device, dtype=torch.float32)
    advantages = torch.linspace(
        -1.0,
        1.0,
        args.prompt_batch_size,
        device=device,
        dtype=torch.float32,
    )
    if args.prompt_batch_size == 1:
        advantages.fill_(1.0)
    return advantages


def _weighted_sum_grad_sample(grad_sample, advantages, device):
    acc = torch.zeros(
        grad_sample.shape[1:],
        device=device,
        dtype=grad_sample.dtype,
    )
    for sample_index, advantage in enumerate(advantages):
        sample_grad = grad_sample[sample_index]
        if sample_grad.device.type == "cpu":
            sample_grad = sample_grad.to(device, non_blocking=False)
        acc.add_(sample_grad, alpha=float(advantage))
    return acc


def _tensor_nbytes(tensor):
    return tensor.numel() * tensor.element_size()


def _release_completed_staging_buffers(in_flight):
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


def _wait_for_staging_budget(in_flight, max_inflight_bytes):
    released_bytes = 0
    while in_flight and sum(item[2] for item in in_flight) > max_inflight_bytes:
        event, tensor, nbytes = in_flight.popleft()
        event.synchronize()
        del tensor
        released_bytes += nbytes
    return released_bytes


def _weighted_sum_grad_sample_cpu_pinned(
    grad_sample,
    advantage_values,
    device,
    copy_stream,
    in_flight_staging,
    max_inflight_pinned_bytes,
):
    if grad_sample.device.type != "cpu":
        advantages = torch.tensor(
            advantage_values,
            device=device,
            dtype=torch.float32,
        )
        return _weighted_sum_grad_sample(grad_sample, advantages, device), {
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
    stats["released_pinned_bytes"] += _release_completed_staging_buffers(in_flight_staging)
    stats["released_pinned_bytes"] += _wait_for_staging_budget(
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
    in_flight_staging.append((event, acc_cpu, _tensor_nbytes(acc_cpu)))
    return acc_gpu, stats


def _flush_fsdp2_gradient_sync(
    args,
    transformer,
    z,
    encoder_hidden_states,
    pooled_prompt_embeds,
    text_ids,
    image_ids,
    sigma_schedule,
    device,
):
    batch_size = encoder_hidden_states.shape[0]
    timestep_value = int(sigma_schedule[args.step_index].item() * 1000)
    timesteps = torch.full([batch_size], timestep_value, device=device, dtype=torch.long)
    with torch.enable_grad():
        with torch.autocast("cuda", torch.bfloat16):
            pred = transformer(
                hidden_states=z,
                encoder_hidden_states=encoder_hidden_states,
                timestep=timesteps / 1000,
                guidance=torch.full([batch_size], 3.5, device=device, dtype=torch.bfloat16),
                txt_ids=text_ids.repeat(encoder_hidden_states.shape[1], 1),
                pooled_projections=pooled_prompt_embeds,
                img_ids=image_ids,
                joint_attention_kwargs=None,
                return_dict=False,
            )[0]
        (pred.float().sum() * 0.0).backward()


def _fold_grad_sample_batch(grad_sample, batch_size, batch_multiplier):
    if batch_multiplier == 1:
        return grad_sample
    expected = batch_size * batch_multiplier
    if grad_sample.shape[0] != expected:
        raise ValueError(
            "physical grad-sample batch mismatch: "
            f"actual={grad_sample.shape[0]}, expected={expected}"
        )
    return grad_sample.reshape(
        batch_multiplier,
        batch_size,
        *grad_sample.shape[1:],
    ).sum(dim=0)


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
        capture_mode="full",
        batch_multiplier=1,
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
        self.batch_multiplier = int(batch_multiplier)
        if self.batch_multiplier <= 0:
            raise ValueError("batch_multiplier must be positive")
        self.physical_batch_size = self.batch_size * self.batch_multiplier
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
            return _is_lora_layer(module)
        return isinstance(module, nn.Linear) or isinstance(module, RMSNorm)

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)

    def _register(self):
        checkpoint_wrappers = [
            module for module in self.model.modules() if isinstance(module, CheckpointWrapper)
        ]
        if checkpoint_wrappers:
            for wrapper in checkpoint_wrappers:
                for child in wrapper._checkpoint_wrapped_module.modules():
                    if self._is_supported_module(child):
                        self.checkpointed_linear_ids.add(id(child))
        else:
            # Some standalone probes construct the collector before wrapping.
            for module in self.model.modules():
                if isinstance(module, self.checkpointed_module_classes):
                    for child in module.modules():
                        if self._is_supported_module(child):
                            self.checkpointed_linear_ids.add(id(child))
        self.stats["checkpoint_wrappers"] = len(checkpoint_wrappers)
        self.stats["checkpointed_modules"] = len(self.checkpointed_linear_ids)

        for name, module in self.model.named_modules():
            if not self._is_supported_module(module):
                continue
            self.module_names[id(module)] = name
            module._hook_grad_sample_activations = []
            if self.capture_mode == "lora":
                adapters = []
                for adapter_name in _active_lora_adapter_names(module):
                    lora_a = module.lora_A[adapter_name] if adapter_name in module.lora_A else None
                    lora_b = module.lora_B[adapter_name] if adapter_name in module.lora_B else None
                    adapters.append((adapter_name, lora_a, lora_b))
                self.lora_adapters[id(module)] = adapters
            if self.skip_checkpointed_first_forward and id(module) in self.checkpointed_linear_ids:
                # Non-reentrant checkpoint recompute may stop before module.forward
                # returns once all required tensors have been restored. A pre-hook
                # still runs in that case, while a regular forward hook does not.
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
                for child in _iter_lora_trainable_modules(module):
                    for _, param in child.named_parameters(recurse=False):
                        if param.requires_grad:
                            self.stats["covered_param_tensors"] += 1
                            self.stats["covered_param_elements"] += param.numel()
            else:
                for param_name, param in module.named_parameters(recurse=False):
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
        if activation.shape[0] != self.physical_batch_size:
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
        elif is_checkpointed:
            self.stats["saved_checkpointed_first_forward_activations"] += 1
        else:
            self.stats["saved_noncheckpointed_activations"] += 1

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
        if (
            activation.shape[0] != self.physical_batch_size
            or backprops.shape[0] != self.physical_batch_size
        ):
            self.stats["grad_bad_batch"] += 1
            return

        dtype = self.grad_sample_dtype or backprops.dtype

        grad_outputs_to_store = []
        with torch.no_grad():
            if self.capture_mode == "lora":
                activation = activation.reshape(self.physical_batch_size, -1, activation.shape[-1])
                backprops = backprops.reshape(self.physical_batch_size, -1, backprops.shape[-1])
                activation = activation.to(dtype)
                backprops = backprops.to(dtype)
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
                    lora_input = activation
                    scale = float(module.scaling[adapter_name])
                    lora_mid = torch.matmul(lora_input, lora_a.weight.detach().to(dtype).t())
                    grad_mid = torch.matmul(backprops, lora_b.weight.detach().to(dtype))
                    grad_b = torch.einsum("bno,bnr->bor", backprops, lora_mid) * scale
                    grad_mid = grad_mid * scale
                    grad_a = torch.einsum("bnr,bni->bri", grad_mid, lora_input)
                    grad_outputs_to_store.append((lora_a, "weight", grad_a))
                    grad_outputs_to_store.append((lora_b, "weight", grad_b))
                    if lora_a.bias is not None:
                        grad_outputs_to_store.append((lora_a, "bias", grad_mid.sum(dim=1)))
                    if lora_b.bias is not None:
                        grad_outputs_to_store.append(
                            (lora_b, "bias", (backprops * scale).sum(dim=1))
                        )
            elif isinstance(module, nn.Linear):
                activation = activation.reshape(self.physical_batch_size, -1, activation.shape[-1])
                backprops = backprops.reshape(self.physical_batch_size, -1, backprops.shape[-1])
                activation = activation.to(dtype)
                backprops = backprops.to(dtype)
                weight_gs = torch.einsum("bno,bni->boi", backprops, activation)
                grad_outputs_to_store.append((module, "weight", weight_gs))
                if module.bias is not None:
                    bias_gs = backprops.sum(dim=1)
                    grad_outputs_to_store.append((module, "bias", bias_gs))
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
                param_ndim = 0
                if module.weight is not None:
                    param_ndim = module.weight.ndim
                elif module.bias is not None:
                    param_ndim = module.bias.ndim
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

        for target_module, param_name, grad_sample in grad_outputs_to_store:
            self._store(target_module, param_name, grad_sample)

    def _store(self, module, param_name, grad_sample):
        key = _module_param_key(module, param_name)
        grad_sample = _fold_grad_sample_batch(
            grad_sample,
            self.batch_size,
            self.batch_multiplier,
        )
        if self.storage_mode == "hook_grad_sample_cpu":
            grad_sample = grad_sample.cpu()
        elif self.storage_mode == "hook_grad_sample_none":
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

    def compare_sum_to_current_grad(self, transformer, device):
        advantages = torch.ones(self.batch_size, device=device, dtype=torch.float32)
        return self.compare_weighted_to_current_grad(transformer, advantages, device)

    def compare_weighted_to_current_grad(self, transformer, advantages, device):
        fsdp_map = _fsdp2_param_map(transformer)
        current = {}
        for key, fsdp_param in fsdp_map.items():
            grad = None
            if fsdp_param.unsharded_accumulated_grad is not None:
                grad = fsdp_param.unsharded_accumulated_grad_data
            elif (
                hasattr(fsdp_param, "_unsharded_param")
                and fsdp_param.unsharded_param.grad is not None
            ):
                grad = fsdp_param.unsharded_grad_data
            elif fsdp_param.sharded_param.grad is not None:
                grad = (
                    fsdp_param.sharded_param.grad._local_tensor
                    if hasattr(fsdp_param.sharded_param.grad, "_local_tensor")
                    else fsdp_param.sharded_param.grad
                )
            if grad is not None:
                current[key] = grad

        dot = torch.zeros((), device=device, dtype=torch.float64)
        actual_sq = torch.zeros((), device=device, dtype=torch.float64)
        expected_sq = torch.zeros((), device=device, dtype=torch.float64)
        diff_sq = torch.zeros((), device=device, dtype=torch.float64)
        max_abs = torch.zeros((), device=device, dtype=torch.float64)
        compared_tensors = 0
        compared_elements = 0
        missing_current = 0

        with torch.no_grad():
            for key, grad_sample in self.grad_samples.items():
                actual = current.get(key)
                if actual is None:
                    missing_current += 1
                    continue
                expected = _weighted_sum_grad_sample(grad_sample, advantages, device)
                expected = expected.to(torch.float32)
                actual = actual.to(device=device, dtype=torch.float32)
                diff = actual - expected
                dot += torch.sum(actual * expected, dtype=torch.float64)
                actual_sq += torch.sum(actual * actual, dtype=torch.float64)
                expected_sq += torch.sum(expected * expected, dtype=torch.float64)
                diff_sq += torch.sum(diff * diff, dtype=torch.float64)
                if diff.numel() > 0:
                    max_abs = torch.maximum(max_abs, diff.abs().max().to(torch.float64))
                compared_tensors += 1
                compared_elements += actual.numel()

        packed = torch.tensor(
            [
                dot.item(),
                actual_sq.item(),
                expected_sq.item(),
                diff_sq.item(),
                float(compared_tensors),
                float(compared_elements),
                float(missing_current),
            ],
            device=device,
            dtype=torch.float64,
        )
        if dist.is_initialized():
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
            dist.all_reduce(max_abs, op=dist.ReduceOp.MAX)
        dot, actual_sq, expected_sq, diff_sq = packed[:4]
        actual_norm = torch.sqrt(actual_sq).item()
        expected_norm = torch.sqrt(expected_sq).item()
        diff_norm = torch.sqrt(diff_sq).item()
        cosine = (dot / (torch.sqrt(actual_sq * expected_sq) + 1e-30)).item()
        return {
            "compared_tensors": int(packed[4].item()),
            "compared_elements": int(packed[5].item()),
            "missing_current_tensors": int(packed[6].item()),
            "actual_norm": float(actual_norm),
            "expected_norm": float(expected_norm),
            "diff_norm": float(diff_norm),
            "relative_l2": float(diff_norm / max(actual_norm, 1e-30)),
            "cosine": float(cosine),
            "max_abs_diff": float(max_abs.item()),
        }

    def synthesize_weighted_grad_into_fsdp(
        self,
        transformer,
        advantages,
        device,
        drop_grad_sample=False,
        synthesis_mode="cpu_pinned",
        max_inflight_pinned_bytes=4 * 1024**3,
        progress_rank=None,
        progress_interval=100,
    ):
        fsdp_map = _fsdp2_param_map(transformer)
        tensors = 0
        elements = 0
        missing_fsdp_params = 0
        cpu_synth_elements = 0
        h2d_elements = 0
        pinned_staging_elements = 0
        fallback_gpu_elements = 0
        reused_gpu_single_sample_elements = 0
        released_pinned_bytes = 0
        advantage_values = [float(value) for value in advantages.detach().cpu()]
        in_flight_staging = deque()
        copy_stream = torch.cuda.Stream(device=device)
        with torch.no_grad():
            for key in list(self.grad_samples.keys()):
                grad_sample = self.grad_samples[key]
                fsdp_param = fsdp_map.get(key)
                if fsdp_param is None:
                    missing_fsdp_params += 1
                    if drop_grad_sample:
                        del self.grad_samples[key]
                    continue
                if (
                    grad_sample.device.type != "cpu"
                    and len(advantage_values) == 1
                    and grad_sample.shape[0] == 1
                ):
                    acc = grad_sample[0]
                    acc.mul_(advantage_values[0])
                    reused_gpu_single_sample_elements += int(acc.numel())
                elif synthesis_mode == "cpu_pinned":
                    acc, synth_stats = _weighted_sum_grad_sample_cpu_pinned(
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
                else:
                    acc = _weighted_sum_grad_sample(grad_sample, advantages, device)
                    cpu_synth_elements += int(grad_sample.numel())
                    h2d_elements += int(grad_sample.numel())
                if hasattr(fsdp_param, "_unsharded_param"):
                    fsdp_param._unsharded_param.grad = None
                fsdp_param.sharded_param.grad = None
                fsdp_param.unsharded_accumulated_grad = acc
                tensors += 1
                elements += acc.numel()
                if drop_grad_sample:
                    del self.grad_samples[key]
                if (
                    progress_rank == 0
                    and progress_interval > 0
                    and tensors % progress_interval == 0
                ):
                    _rank0_print(
                        progress_rank,
                        {
                            "event": "synthesis_progress",
                            "tensors": int(tensors),
                            "elements": int(elements),
                            "h2d_elements": int(h2d_elements),
                            "cpu_synth_elements": int(cpu_synth_elements),
                        },
                    )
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
            "reused_gpu_single_sample_elements": int(reused_gpu_single_sample_elements),
            "released_pinned_bytes": int(released_pinned_bytes),
        }

    def uncovered_stats(self):
        covered_ids = set()
        for module in self.model.modules():
            if self._is_supported_module(module):
                if self.capture_mode == "lora":
                    for child in _iter_lora_trainable_modules(module):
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


def _dtype_from_arg(value):
    if value == "bf16":
        return torch.bfloat16
    if value == "fp32":
        return torch.float32
    if value == "fp16":
        return torch.float16
    if value == "auto":
        return None
    raise ValueError(value)
