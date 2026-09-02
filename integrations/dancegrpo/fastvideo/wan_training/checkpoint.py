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
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_state_dict,
    set_state_dict,
)

from fastvideo.utils.logging_ import main_print

from . import runtime
from .runtime import _is_wan_distributed_serial_mode, _wan_generation_runtime

WAN_FULL_CHECKPOINT_FORMAT = "wan_fsdp2_full_state_v1"


def save_wan_model_weights(transformer, args, rank, completed_steps):
    main_print(f"--> gathering Wan model weights at optimizer step {completed_steps}")
    if args.wan_fsdp_impl == "fsdp2":
        options = StateDictOptions(full_state_dict=True, cpu_offload=True)
        model_state = get_model_state_dict(transformer, options=options)
    elif rank == 0:
        model_state = {
            name: tensor.detach().to(device="cpu")
            for name, tensor in transformer.state_dict().items()
        }
    else:
        model_state = {}

    if rank == 0:
        save_dir = os.path.join(args.output_dir, f"checkpoint-{completed_steps}")
        os.makedirs(save_dir, exist_ok=True)
        weight_path = os.path.join(save_dir, "diffusion_pytorch_model.safetensors")
        temporary_weight_path = f"{weight_path}.tmp"
        contiguous_state = {
            name: tensor.detach().contiguous() for name, tensor in model_state.items()
        }
        save_file(contiguous_state, temporary_weight_path)
        os.replace(temporary_weight_path, weight_path)

        config_dict = dict(transformer.config)
        config_dict.pop("dtype", None)
        config_path = os.path.join(save_dir, "config.json")
        temporary_config_path = f"{config_path}.tmp"
        with open(temporary_config_path, "w") as config_file:
            json.dump(config_dict, config_file, indent=4)
        os.replace(temporary_config_path, config_path)

        state_path = os.path.join(save_dir, "training_state.json")
        temporary_state_path = f"{state_path}.tmp"
        with open(temporary_state_path, "w") as state_file:
            json.dump({"completed_steps": completed_steps}, state_file, indent=4)
        os.replace(temporary_state_path, state_path)
        main_print(f"--> Wan model weights saved at {save_dir}")

    del model_state
    if rank == 0:
        del contiguous_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if dist.is_initialized():
        dist.barrier()


def _capture_wan_rng_state(device):
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_wan_rng_state(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state(state["torch_cuda"], device=device)


def _wan_checkpoint_config(args):
    return {
        "wan_hook_mode": args.wan_hook_mode,
        "wan_fsdp_impl": args.wan_fsdp_impl,
        "world_size": dist.get_world_size() if dist.is_initialized() else 1,
        "global_prompt_batch_size": args.global_prompt_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "num_generations": args.num_generations,
        "wan_generations_per_rank": args.wan_generations_per_rank,
        "generation_group_size": (
            _wan_generation_runtime().topology.group_size
            if _is_wan_distributed_serial_mode(args) and runtime.WAN_GENERATION_GROUP is not None
            else args.generation_group_size
        ),
        "sampling_steps": args.sampling_steps,
        "timestep_fraction": args.timestep_fraction,
        "master_weight_type": args.master_weight_type,
        "mixed_precision": args.mixed_precision,
        "height": args.h,
        "width": args.w,
        "frames": args.t,
    }


def _remove_old_wan_checkpoints(output_dir, keep):
    if keep is None:
        return
    if keep < 1:
        raise ValueError("--checkpoints_total_limit must be at least 1")
    checkpoints = []
    for path in Path(output_dir).glob("checkpoint-*"):
        if not path.is_dir():
            continue
        try:
            step = int(path.name.rsplit("-", 1)[1])
        except (IndexError, ValueError):
            continue
        checkpoints.append((step, path))
    checkpoints.sort(reverse=True)
    for _, path in checkpoints[keep:]:
        shutil.rmtree(path)


def save_wan_full_training_state(
    transformer,
    optimizer,
    lr_scheduler,
    args,
    rank,
    completed_steps,
    epoch,
    next_dataloader_step,
    device,
):
    if args.wan_fsdp_impl != "fsdp2":
        raise ValueError("Full Wan training-state checkpoints require --wan_fsdp_impl fsdp2")
    if not dist.is_initialized():
        raise ValueError("Full Wan training-state checkpoints require torch.distributed")

    output_dir = Path(args.output_dir)
    temporary_dir = output_dir / f".checkpoint-{completed_steps}.incomplete"
    final_dir = output_dir / f"checkpoint-{completed_steps}"
    distributed_state_dir = temporary_dir / "distributed_state"
    rng_state = _capture_wan_rng_state(device)

    if rank == 0:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        temporary_dir.mkdir(parents=True, exist_ok=False)
    dist.barrier()

    main_print(f"--> saving full Wan training state at optimizer step {completed_steps}")
    options = StateDictOptions(full_state_dict=False, cpu_offload=False)
    model_state, optimizer_state = get_state_dict(
        transformer,
        optimizer,
        options=options,
    )
    dcp.save(
        {
            "model": model_state,
            "optimizer": optimizer_state,
        },
        checkpoint_id=str(distributed_state_dir),
    )
    del model_state, optimizer_state

    rank_state = {
        "checkpoint_format": WAN_FULL_CHECKPOINT_FORMAT,
        "completed_steps": int(completed_steps),
        "epoch": int(epoch),
        "next_dataloader_step": int(next_dataloader_step),
        "lr_scheduler": lr_scheduler.state_dict(),
        "rng_state": rng_state,
    }
    rank_state_path = temporary_dir / f"rank-{rank:05d}-state.pt"
    temporary_rank_state_path = Path(f"{rank_state_path}.tmp")
    torch.save(rank_state, temporary_rank_state_path)
    os.replace(temporary_rank_state_path, rank_state_path)
    del rank_state
    dist.barrier()

    if rank == 0:
        manifest = {
            "checkpoint_format": WAN_FULL_CHECKPOINT_FORMAT,
            "completed_steps": int(completed_steps),
            "epoch": int(epoch),
            "next_dataloader_step": int(next_dataloader_step),
            "config": _wan_checkpoint_config(args),
        }
        manifest_path = temporary_dir / "training_state.json"
        temporary_manifest_path = Path(f"{manifest_path}.tmp")
        with temporary_manifest_path.open("w") as state_file:
            json.dump(manifest, state_file, indent=2, sort_keys=True)
        os.replace(temporary_manifest_path, manifest_path)

        if final_dir.exists():
            shutil.rmtree(final_dir)
        os.replace(temporary_dir, final_dir)
        _remove_old_wan_checkpoints(args.output_dir, args.checkpoints_total_limit)
        main_print(f"--> full Wan training state saved at {final_dir}")
    dist.barrier()

    # Checkpointing must not perturb the random stream used by the next rollout.
    _restore_wan_rng_state(rng_state, device)
    del rng_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_wan_resume_checkpoint(output_dir, resume_from_checkpoint):
    if resume_from_checkpoint != "latest":
        checkpoint_dir = Path(resume_from_checkpoint).expanduser().resolve()
    else:
        if not output_dir:
            raise ValueError("--output_dir is required with --resume_from_checkpoint latest.")
        candidates = []
        for path in Path(output_dir).glob("checkpoint-*"):
            try:
                step = int(path.name.rsplit("-", 1)[1])
            except (IndexError, ValueError):
                continue
            candidates.append((step, path))
        if not candidates:
            raise FileNotFoundError(f"No checkpoint-* directories found under {output_dir}.")
        checkpoint_dir = max(candidates, key=lambda item: item[0])[1].resolve()

    state_path = checkpoint_dir / "training_state.json"
    if not state_path.is_file():
        raise FileNotFoundError(
            f"Wan resume checkpoint must contain training_state.json: {checkpoint_dir}"
        )
    with state_path.open() as state_file:
        manifest = json.load(state_file)
    completed_steps = int(manifest["completed_steps"])
    is_full_state = manifest.get("checkpoint_format") == WAN_FULL_CHECKPOINT_FORMAT
    if is_full_state:
        distributed_state_dir = checkpoint_dir / "distributed_state"
        if not distributed_state_dir.is_dir():
            raise FileNotFoundError(
                f"Full Wan checkpoint is missing distributed_state: {checkpoint_dir}"
            )
        weight_path = None
    else:
        weight_path = checkpoint_dir / "diffusion_pytorch_model.safetensors"
        if not weight_path.is_file():
            raise FileNotFoundError(
                "Model-only Wan checkpoint must contain "
                f"diffusion_pytorch_model.safetensors: {checkpoint_dir}"
            )
    return checkpoint_dir, weight_path, completed_steps, is_full_state, manifest


def _validate_wan_full_checkpoint_config(args, manifest):
    saved = manifest.get("config", {})
    current = _wan_checkpoint_config(args)
    mismatches = []
    for key, saved_value in saved.items():
        if key in current and current[key] != saved_value:
            mismatches.append(f"{key}: checkpoint={saved_value!r}, current={current[key]!r}")
    if mismatches:
        raise ValueError(
            "Full Wan checkpoint configuration does not match this run: " + "; ".join(mismatches)
        )


def _load_wan_full_training_state(
    transformer,
    optimizer,
    lr_scheduler,
    checkpoint_dir,
    completed_steps,
    rank,
):
    options = StateDictOptions(full_state_dict=False, cpu_offload=False)
    model_state, optimizer_state = get_state_dict(
        transformer,
        optimizer,
        options=options,
    )
    state = {
        "model": model_state,
        "optimizer": optimizer_state,
    }
    dcp.load(
        state,
        checkpoint_id=str(checkpoint_dir / "distributed_state"),
    )
    set_state_dict(
        transformer,
        optimizer,
        model_state_dict=state["model"],
        optim_state_dict=state["optimizer"],
        options=options,
    )
    del state, model_state, optimizer_state

    rank_state_path = checkpoint_dir / f"rank-{rank:05d}-state.pt"
    if not rank_state_path.is_file():
        raise FileNotFoundError(f"Missing per-rank Wan state: {rank_state_path}")
    rank_state = torch.load(rank_state_path, map_location="cpu", weights_only=False)
    if rank_state.get("checkpoint_format") != WAN_FULL_CHECKPOINT_FORMAT:
        raise ValueError(f"Unsupported Wan checkpoint format in {rank_state_path}")
    if int(rank_state["completed_steps"]) != int(completed_steps):
        raise ValueError(
            f"Wan checkpoint step mismatch: manifest={completed_steps}, "
            f"rank_state={rank_state['completed_steps']}"
        )
    lr_scheduler.load_state_dict(rank_state["lr_scheduler"])
    return rank_state


class _SkipSampler(torch.utils.data.Sampler):
    def __init__(self, sampler, skip_samples):
        self.sampler = sampler
        self.skip_samples = int(skip_samples)
        if self.skip_samples < 0:
            raise ValueError("skip_samples must be non-negative")

    def __iter__(self):
        iterator = iter(self.sampler)
        for _ in range(self.skip_samples):
            try:
                next(iterator)
            except StopIteration:
                return
        yield from iterator

    def __len__(self):
        return max(0, len(self.sampler) - self.skip_samples)

    def set_epoch(self, epoch):
        if hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(epoch)


def _load_wan_model_only_checkpoint(transformer, weight_path, rank):
    if rank == 0:
        main_print(f"--> loading Wan model-only checkpoint from {weight_path}")
    model_state = load_file(str(weight_path), device="cpu")
    load_result = transformer.load_state_dict(model_state, strict=True)
    del model_state
    if rank == 0:
        main_print(
            "--> model-only checkpoint loaded; optimizer state is reset "
            f"(missing={len(load_result.missing_keys)}, "
            f"unexpected={len(load_result.unexpected_keys)})"
        )
