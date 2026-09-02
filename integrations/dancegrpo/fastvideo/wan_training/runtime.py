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


from pathlib import Path

import torch
import torch.distributed as dist

from fastvideo.utils.generation_groups import (
    GenerationGroupRuntime,
    validate_wan_mode_batch,
)
from fastvideo.utils.logging_ import main_print

WAN_DISTRIBUTED_SERIAL_MODES = {
    "distributed_native_recompute",
    "distributed_serial_grad_scale",
    "distributed_deferred_backward",
}
WAN_DEFAULT_LORA_TARGET_MODULES = ("to_q", "to_k", "to_v", "to_out.0")
WAN_GENERATION_GROUP = None


def _is_wan_distributed_serial_mode(args):
    return args.wan_hook_mode in WAN_DISTRIBUTED_SERIAL_MODES


def _wan_generation_runtime() -> GenerationGroupRuntime:
    if WAN_GENERATION_GROUP is None:
        raise RuntimeError("Wan generation group has not been initialized")
    return WAN_GENERATION_GROUP


def _wan_generation_gather(tensor):
    return _wan_generation_runtime().gather(tensor)


def _wan_generation_broadcast(tensor):
    return _wan_generation_runtime().broadcast(tensor)


def _wan_global_group_mean(value, device):
    mean = torch.as_tensor(value, device=device, dtype=torch.float32).reshape(())
    dist.all_reduce(mean, op=dist.ReduceOp.AVG)
    return float(mean.item())


def _validate_wan_distributed_capabilities(args, topology):
    if args.generation_group_timeout_sec <= 0:
        raise ValueError("generation_group_timeout_sec must be positive")
    if args.wan_max_inflight_pinned_mib <= 0:
        raise ValueError("wan_max_inflight_pinned_mib must be positive")
    if not _is_wan_distributed_serial_mode(args):
        if args.generation_group_size not in (None, 0, topology.world_size):
            raise ValueError("--generation_group_size applies only to distributed Wan modes")
        return

    local_generations = int(args.wan_generations_per_rank)
    validate_wan_mode_batch(
        args.wan_hook_mode,
        bool(args.use_lora),
        local_generations,
    )
    expected_generations = topology.expected_num_generations(local_generations)
    if int(args.num_generations) != expected_generations:
        raise ValueError(
            "Wan distributed mode expects num_generations per prompt to equal "
            "generation_group_size * wan_generations_per_rank. Got "
            f"num_generations={args.num_generations}, "
            f"generation_group_size={topology.group_size}, "
            f"wan_generations_per_rank={local_generations}, "
            f"expected={expected_generations}."
        )
    if args.global_prompt_batch_size is not None:
        topology.local_prompt_batch_size(int(args.global_prompt_batch_size))


def apply_global_prompt_batch_size(args, world_size, rank):
    if args.global_prompt_batch_size is None:
        return
    if args.global_prompt_batch_size <= 0:
        raise ValueError("--global_prompt_batch_size must be positive")

    if _is_wan_distributed_serial_mode(args):
        topology = _wan_generation_runtime().topology
        local_prompt_batch_size = topology.local_prompt_batch_size(args.global_prompt_batch_size)
        semantics = (
            "one prompt shard per generation group; identical prompts within "
            f"each {topology.group_size}-rank group"
        )
    else:
        if args.global_prompt_batch_size % world_size != 0:
            raise ValueError(
                "--global_prompt_batch_size must be divisible by world_size for native "
                f"and non-distributed serial modes. Got {args.global_prompt_batch_size=} "
                f"and {world_size=}."
            )
        local_prompt_batch_size = args.global_prompt_batch_size // world_size
        semantics = "sharded prompt batch across ranks"

    args.train_batch_size = local_prompt_batch_size
    if rank == 0:
        main_print(
            "--> global_prompt_batch_size "
            f"{args.global_prompt_batch_size}: train_batch_size set to "
            f"{local_prompt_batch_size} ({semantics})"
        )


def _sync_runtime_max_train_steps(args, device, rank):
    path = args.max_train_steps_file
    if not path:
        return args.max_train_steps

    current_limit = -1 if args.max_train_steps is None else int(args.max_train_steps)
    next_limit = current_limit
    if rank == 0:
        try:
            value = Path(path).read_text().strip()
            if value:
                next_limit = int(value)
                if next_limit < 1:
                    raise ValueError("the limit must be at least 1")
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as error:
            main_print(f"--> ignoring invalid max-train-steps control file {path}: {error}")
            next_limit = current_limit

    limit_tensor = torch.tensor(
        [next_limit],
        dtype=torch.int64,
        device=f"cuda:{device}",
    )
    if dist.is_initialized():
        dist.broadcast(limit_tensor, src=0)
    next_limit = int(limit_tensor.item())
    next_limit_value = None if next_limit < 0 else next_limit
    if next_limit_value != args.max_train_steps:
        args.max_train_steps = next_limit_value
        if rank == 0:
            main_print(f"--> runtime max_train_steps updated to {args.max_train_steps} from {path}")
    return args.max_train_steps
