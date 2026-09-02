"""Small FSDP2 runtime used by the DanceGRPO Wan integration."""

from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import (
    MixedPrecisionPolicy,
    fully_shard,
)


def _is_dtensor(tensor):
    return hasattr(tensor, "_local_tensor")


def _local_tensor(tensor):
    return tensor._local_tensor if _is_dtensor(tensor) else tensor


def _iter_fsdp2_grad_sources(transformer):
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
                grad = _local_tensor(fsdp_param.sharded_param.grad)
            yield fsdp_param.sharded_param, fsdp_param, grad


def _clear_grads(transformer):
    with torch.no_grad():
        for param in transformer.parameters():
            param.grad = None
        for _, fsdp_param, _ in _iter_fsdp2_grad_sources(transformer):
            if hasattr(fsdp_param, "_unsharded_param"):
                fsdp_param._unsharded_param.grad = None
            fsdp_param.unsharded_accumulated_grad = None
            fsdp_param.sharded_param.grad = None


def _grad_stats(transformer):
    tensors = 0
    elements = 0
    dtensors = 0
    seen_params = set()
    for param in transformer.parameters():
        if param.grad is None:
            continue
        grad = _local_tensor(param.grad)
        seen_params.add(id(param))
        tensors += 1
        dtensors += int(_is_dtensor(param.grad))
        elements += grad.numel()
    for owner_param, _, grad in _iter_fsdp2_grad_sources(transformer):
        if grad is None or id(owner_param) in seen_params:
            continue
        tensors += 1
        elements += grad.numel()
    return tensors, elements, dtensors


class _FSDP2NoSync:
    def __init__(self, module):
        self.module = module

    def __enter__(self):
        self.module.set_requires_gradient_sync(False)
        return self

    def __exit__(self, exc_type, exc, tb):
        self.module.set_requires_gradient_sync(True)
        return False


def _fsdp_no_sync_context(transformer, fsdp_impl, enabled):
    if not enabled:
        return nullcontext()
    if fsdp_impl == "fsdp2":
        return _FSDP2NoSync(transformer)
    return transformer.no_sync()


def _wrap_with_fsdp2(transformer, no_split_modules, args):
    dtype_by_name = {
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    weight_type = dtype_by_name[args.master_weight_type]
    param_dtype_name = getattr(args, "fsdp2_param_dtype", "auto")
    reduce_dtype_name = getattr(args, "fsdp2_reduce_dtype", "auto")
    param_dtype = (
        weight_type if param_dtype_name in (None, "auto") else dtype_by_name[param_dtype_name]
    )
    reduce_dtype = (
        weight_type if reduce_dtype_name in (None, "auto") else dtype_by_name[reduce_dtype_name]
    )
    cast_arg = getattr(args, "fsdp2_cast_forward_inputs", "auto")
    cast_forward_inputs = (
        param_dtype != weight_type if cast_arg in (None, "auto") else cast_arg == "true"
    )
    mp_policy = MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        output_dtype=None,
        cast_forward_inputs=cast_forward_inputs,
    )

    shard_group_size = int(getattr(args, "fsdp2_shard_group_size", 0) or 0)
    device_mesh = None
    if shard_group_size:
        world_size = dist.get_world_size()
        if shard_group_size <= 1 or shard_group_size >= world_size:
            raise ValueError("fsdp2_shard_group_size must be between 2 and world_size - 1")
        if world_size % shard_group_size:
            raise ValueError("world_size must be divisible by fsdp2_shard_group_size")
        device_mesh = init_device_mesh(
            "cuda",
            (world_size // shard_group_size, shard_group_size),
            mesh_dim_names=("replicate", "shard"),
        )

    shard_frozen = bool(getattr(args, "fsdp2_shard_frozen_params", False))
    frozen_params = (
        set() if shard_frozen else {p for p in transformer.parameters() if not p.requires_grad}
    )
    if frozen_params:
        transformer.to(torch.cuda.current_device())
    modules_to_wrap = [
        module for module in list(transformer.modules()) if isinstance(module, no_split_modules)
    ]
    ignored_by_module = {}
    for module in modules_to_wrap + [transformer]:
        ignored = {param for param in module.parameters() if param in frozen_params}
        if ignored:
            ignored_by_module[module] = ignored

    transformer._fsdp2_ignored_param_count = len(frozen_params)
    transformer._fsdp2_ignored_param_numel = sum(p.numel() for p in frozen_params)
    for module in modules_to_wrap:
        fully_shard(
            module,
            mesh=device_mesh,
            mp_policy=mp_policy,
            reshard_after_forward=not args.fsdp2_keep_unsharded_after_forward,
            ignored_params=ignored_by_module.get(module),
        )
    fully_shard(
        transformer,
        mesh=device_mesh,
        mp_policy=mp_policy,
        reshard_after_forward=not args.fsdp2_keep_unsharded_after_forward,
        ignored_params=ignored_by_module.get(transformer),
    )
    transformer._fsdp2_master_dtype = str(weight_type)
    transformer._fsdp2_param_dtype = str(param_dtype)
    transformer._fsdp2_reduce_dtype = str(reduce_dtype)
    transformer._fsdp2_cast_forward_inputs = bool(cast_forward_inputs)
    transformer._fsdp2_shard_group_size = int(shard_group_size or dist.get_world_size())
    return transformer, len(modules_to_wrap)
