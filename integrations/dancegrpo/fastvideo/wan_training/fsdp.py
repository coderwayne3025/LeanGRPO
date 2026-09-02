# Copyright (c) [2025] [FastVideo Team]
# Copyright (c) [2025] [ByteDance Ltd. and/or its affiliates.]
# SPDX-License-Identifier: [Apache License 2.0]
#
# This file has been modified by [ByteDance Ltd. and/or its affiliates.] in 2025.
#
# Original file was released under [Apache License 2.0], with the full license text
# available at [https://github.com/hao-ai-lab/FastVideo/blob/main/LICENSE].
#
# This modified file is released under the same license.


import gc

import torch
from diffusers import WanTransformer3DModel
from diffusers.models.transformers.transformer_wan import WanTransformerBlock
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    set_model_state_dict,
)
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState

from fastvideo.leangrpo_runtime.fsdp2 import (
    _clear_grads as _clear_fsdp2_grads,
)
from fastvideo.leangrpo_runtime.fsdp2 import (
    _iter_fsdp2_grad_sources,
    _wrap_with_fsdp2,
)
from fastvideo.utils.logging_ import main_print

from .checkpoint import _load_wan_model_only_checkpoint


def _has_fsdp2_state(transformer):
    return any(hasattr(module, "_get_fsdp_state") for module in transformer.modules())


def _clear_transformer_grads(transformer):
    if _has_fsdp2_state(transformer):
        _clear_fsdp2_grads(transformer)
        return
    with torch.no_grad():
        for param in transformer.parameters():
            param.grad = None


def _scale_wan_current_grads(transformer, scale, fsdp_impl="none"):
    grad_tensors = 0
    grad_elements = 0
    with torch.no_grad():
        if fsdp_impl == "fsdp2":
            for _, _, grad in _iter_fsdp2_grad_sources(transformer):
                if grad is None:
                    continue
                grad.mul_(scale.to(device=grad.device, dtype=grad.dtype))
                grad_tensors += 1
                grad_elements += grad.numel()
            return grad_tensors, grad_elements

        for param in transformer.parameters():
            grad = param.grad
            if grad is None:
                continue
            grad.mul_(scale.to(device=grad.device, dtype=grad.dtype))
            grad_tensors += 1
            grad_elements += grad.numel()
    return grad_tensors, grad_elements


def _iter_fsdp2_param_groups(transformer):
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


def _wait_fsdp2_pending_reduce_scatter_wan(transformer):
    states_and_groups = list(_iter_fsdp2_param_groups(transformer))
    if not states_and_groups:
        return False
    comm_ctx = states_and_groups[0][0]._comm_ctx
    reduce_scatter_state = comm_ctx.reduce_scatter_state
    if reduce_scatter_state is None:
        return False
    torch.cuda.current_stream().wait_event(reduce_scatter_state.event)
    comm_ctx.reduce_scatter_state = None
    return True


def _flush_fsdp2_gradient_sync_manual_wan(transformer, tag):
    states_and_groups = list(_iter_fsdp2_param_groups(transformer))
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


def _cast_wan_trainable_params_for_fsdp2(
    transformer,
    dtype,
    *,
    include_frozen=False,
):
    cast_tensors = 0
    cast_elements = 0
    with torch.no_grad():
        for param in transformer.parameters():
            if (not include_frozen and not param.requires_grad) or param.dtype == dtype:
                continue
            param.data = param.data.to(dtype=dtype)
            cast_tensors += 1
            cast_elements += param.numel()
    return cast_tensors, cast_elements


def _add_wan_lora_adapter(transformer, args):
    from peft import LoraConfig

    target_modules = list(args.lora_target_modules)
    if not target_modules:
        raise ValueError("--lora_target_modules must contain at least one module")

    transformer.requires_grad_(False)
    # Every rank must start from the same adapter even though rollout RNG is
    # intentionally rank-specific. fork_rng preserves that rollout RNG state.
    fork_devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(0 if args.seed is None else int(args.seed))
        transformer.add_adapter(
            LoraConfig(
                r=args.lora_rank,
                lora_alpha=args.lora_alpha,
                init_lora_weights=True,
                target_modules=target_modules,
            )
        )

    transformer.config.lora_rank = args.lora_rank
    transformer.config.lora_alpha = args.lora_alpha
    transformer.config.lora_target_modules = target_modules

    trainable_tensors = 0
    trainable_elements = 0
    for param in transformer.parameters():
        if param.requires_grad:
            trainable_tensors += 1
            trainable_elements += param.numel()
    if trainable_elements == 0:
        raise RuntimeError(
            f"Wan LoRA injection produced no trainable parameters for targets {target_modules}"
        )
    return target_modules, trainable_tensors, trainable_elements


def _materialize_wan_meta_constants(transformer):
    materialized = []
    rope = getattr(transformer, "rope", None)
    rope_tensor_names = ("freqs", "freqs_cos", "freqs_sin")
    meta_rope_tensors = [
        name
        for name in rope_tensor_names
        if torch.is_tensor(getattr(rope, name, None)) and getattr(rope, name).is_meta
    ]
    if meta_rope_tensors:
        transformer.rope = type(rope)(
            attention_head_dim=rope.attention_head_dim,
            patch_size=rope.patch_size,
            max_seq_len=rope.max_seq_len,
        )
        materialized.extend(f"rope.{name}" for name in meta_rope_tensors)
    return materialized


def _find_meta_tensor_attributes(module):
    meta_attributes = []
    for module_name, submodule in module.named_modules():
        for attribute_name, value in vars(submodule).items():
            if torch.is_tensor(value) and value.is_meta:
                prefix = f"{module_name}." if module_name else ""
                meta_attributes.append(f"{prefix}{attribute_name}")
    return meta_attributes


def _load_wan_transformer_meta_fsdp2(args, rank, resume_weight_path):
    """Materialize a full checkpoint directly into FSDP2 shards."""
    if args.wan_fsdp_impl != "fsdp2":
        raise ValueError("--wan_fsdp2_meta_init requires --wan_fsdp_impl fsdp2")
    if not args.fsdp2_shard_frozen_params:
        raise ValueError("--wan_fsdp2_meta_init requires --fsdp2_shard_frozen_params")

    from accelerate import init_empty_weights

    config = WanTransformer3DModel.load_config(
        args.pretrained_model_name_or_path,
        subfolder="transformer",
    )
    with init_empty_weights(include_buffers=True):
        transformer = WanTransformer3DModel.from_config(config)
    materialized_constants = _materialize_wan_meta_constants(transformer)
    main_print(f"--> FSDP2 meta constants materialized: {materialized_constants or 'none'}")

    lora_info = None
    if args.use_lora:
        lora_info = _add_wan_lora_adapter(transformer, args)

    target_dtype = torch.float32 if args.master_weight_type == "fp32" else torch.bfloat16
    cast_tensors, cast_elements = _cast_wan_trainable_params_for_fsdp2(
        transformer,
        target_dtype,
        include_frozen=True,
    )
    main_print(
        "--> FSDP2 meta initialization: "
        f"cast {cast_tensors} meta tensors ({cast_elements} elements) "
        f"to {target_dtype}"
    )
    transformer, wrapped_blocks = _wrap_with_fsdp2(
        transformer,
        (WanTransformerBlock,),
        args,
    )

    source_transformer = None
    full_state_dict = {}
    if rank == 0:
        source_transformer = WanTransformer3DModel.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="transformer",
            torch_dtype=target_dtype,
            low_cpu_mem_usage=True,
        )
        if resume_weight_path is not None:
            _load_wan_model_only_checkpoint(
                source_transformer,
                resume_weight_path,
                rank,
            )
        if args.use_lora:
            _add_wan_lora_adapter(source_transformer, args)
        full_state_dict = source_transformer.state_dict()

    incompatible = set_model_state_dict(
        transformer,
        full_state_dict,
        options=StateDictOptions(
            full_state_dict=True,
            broadcast_from_rank0=True,
            strict=True,
        ),
    )
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "FSDP2 meta checkpoint load mismatch: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )

    meta_params = [name for name, param in transformer.named_parameters() if param.is_meta]
    meta_buffers = [name for name, buffer in transformer.named_buffers() if buffer.is_meta]
    meta_attributes = _find_meta_tensor_attributes(transformer)
    if meta_params or meta_buffers or meta_attributes:
        raise RuntimeError(
            "FSDP2 meta checkpoint load left unmaterialized tensors: "
            f"params={meta_params[:8]}, buffers={meta_buffers[:8]}, "
            f"attributes={meta_attributes[:8]}"
        )

    del full_state_dict
    del source_transformer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    main_print(
        "--> FSDP2 meta checkpoint load complete: "
        f"wrapped_blocks={wrapped_blocks}, dtype={target_dtype}"
    )
    return transformer, wrapped_blocks, lora_info


def _add_current_grads_to_accumulator(transformer, accumulated_grads):
    grad_tensors = 0
    grad_elements = 0
    if accumulated_grads is None:
        accumulated_grads = [None for _ in transformer.parameters()]
    with torch.no_grad():
        for idx, param in enumerate(transformer.parameters()):
            grad = param.grad
            if grad is None:
                continue
            local_grad = grad._local_tensor if hasattr(grad, "_local_tensor") else grad
            grad_tensors += 1
            grad_elements += local_grad.numel()
            if accumulated_grads[idx] is None:
                accumulated_grads[idx] = grad.detach().clone()
            else:
                accumulated_grads[idx].add_(grad.detach())
            param.grad = None
    return accumulated_grads, grad_tensors, grad_elements


def _install_accumulated_grads(transformer, accumulated_grads):
    grad_tensors = 0
    grad_elements = 0
    if accumulated_grads is None:
        return grad_tensors, grad_elements
    with torch.no_grad():
        for param, grad in zip(transformer.parameters(), accumulated_grads):
            param.grad = grad
            if grad is not None:
                local_grad = grad._local_tensor if hasattr(grad, "_local_tensor") else grad
                grad_tensors += 1
                grad_elements += local_grad.numel()
    return grad_tensors, grad_elements
