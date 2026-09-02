# SPDX-License-Identifier: MIT
# Derived from FlowGRPO; see integrations/flowgrpo/LICENSE.

import datetime
import json
import os
import random
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_state_dict,
)

from flow_grpo.fsdp2_runtime import (
    clear_grads,
    local_tensor,
)

from .data import rank0_print


def _checkpoint_state_options():
    return StateDictOptions(
        cpu_offload=True,
        ignore_frozen_params=True,
        strict=False,
    )


def _capture_rng_state(device):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device),
    }


def _restore_rng_state(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state(state["torch_cuda"], device)


def _capture_ema_local_state(ema):
    if ema is None:
        return None
    return {
        "decay": float(ema.decay),
        "update_step_interval": int(ema.update_step_interval),
        "ema_parameters": [
            local_tensor(parameter).detach().to(device="cpu").contiguous()
            for parameter in ema.ema_parameters
        ],
    }


def _restore_ema_local_state(ema, state):
    if ema is None and state is None:
        return
    if ema is None or state is None:
        raise RuntimeError("EMA checkpoint state does not match the current configuration")
    saved_parameters = state["ema_parameters"]
    if len(saved_parameters) != len(ema.ema_parameters):
        raise RuntimeError(
            "EMA parameter count mismatch: "
            f"checkpoint={len(saved_parameters)} current={len(ema.ema_parameters)}"
        )
    ema.decay = float(state["decay"])
    ema.update_step_interval = int(state["update_step_interval"])
    with torch.no_grad():
        for current, saved in zip(
            ema.ema_parameters,
            saved_parameters,
            strict=True,
        ):
            current_local = local_tensor(current)
            if tuple(current_local.shape) != tuple(saved.shape):
                raise RuntimeError(
                    "EMA shard shape mismatch: "
                    f"checkpoint={tuple(saved.shape)} current={tuple(current_local.shape)}"
                )
            current_local.copy_(saved.to(device=current_local.device, dtype=current_local.dtype))


def _checkpoint_path(checkpoint_dir, step):
    return os.path.join(checkpoint_dir, f"checkpoint-{int(step):08d}")


def save_training_checkpoint(
    checkpoint_dir,
    transformer,
    optimizer,
    ema,
    config,
    args,
    global_step,
    next_epoch,
    device,
):
    if not checkpoint_dir:
        return
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    checkpoint_dir = os.path.abspath(checkpoint_dir)
    final_path = _checkpoint_path(checkpoint_dir, global_step)
    incomplete_path = final_path + ".incomplete"
    if rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        shutil.rmtree(incomplete_path, ignore_errors=True)
        os.makedirs(incomplete_path)
    dist.barrier()

    started = time.perf_counter()
    options = _checkpoint_state_options()
    model_state, optimizer_state = get_state_dict(
        transformer,
        optimizer,
        options=options,
    )
    torch.save(
        model_state,
        os.path.join(incomplete_path, f"model_rank{rank:05d}.pt"),
    )
    torch.save(
        optimizer_state,
        os.path.join(incomplete_path, f"optimizer_rank{rank:05d}.pt"),
    )
    torch.save(
        {
            "rank": rank,
            "world_size": world_size,
            "rng": _capture_rng_state(device),
            "ema": _capture_ema_local_state(ema),
        },
        os.path.join(incomplete_path, f"extra_rank{rank:05d}.pt"),
    )
    del model_state, optimizer_state
    dist.barrier()

    if rank == 0:
        config_snapshot = config.to_dict() if hasattr(config, "to_dict") else {}
        trainer_state = {
            "format_version": 1,
            "global_step": int(global_step),
            "next_epoch": int(next_epoch),
            "world_size": int(world_size),
            "mode": str(args.mode),
            "config": config_snapshot,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        with open(
            os.path.join(incomplete_path, "trainer_state.json"),
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(trainer_state, handle, indent=2, sort_keys=True)
            handle.write("\n")
        with open(
            os.path.join(incomplete_path, "COMPLETED"),
            "w",
            encoding="utf-8",
        ) as handle:
            handle.write(f"step={int(global_step)}\n")

        stale_path = final_path + ".stale"
        shutil.rmtree(stale_path, ignore_errors=True)
        if os.path.exists(final_path):
            os.replace(final_path, stale_path)
        os.replace(incomplete_path, final_path)
        latest_tmp = os.path.join(checkpoint_dir, ".latest.tmp")
        if os.path.lexists(latest_tmp):
            os.unlink(latest_tmp)
        os.symlink(os.path.basename(final_path), latest_tmp)
        os.replace(latest_tmp, os.path.join(checkpoint_dir, "latest"))

        if not args.keep_all_checkpoints:
            for entry in os.listdir(checkpoint_dir):
                path = os.path.join(checkpoint_dir, entry)
                if entry.startswith("checkpoint-") and path != final_path:
                    if os.path.isdir(path) and not os.path.islink(path):
                        shutil.rmtree(path, ignore_errors=True)
        shutil.rmtree(stale_path, ignore_errors=True)
    dist.barrier()
    rank0_print(
        json.dumps(
            {
                "event": "checkpoint_saved",
                "global_step": int(global_step),
                "next_epoch": int(next_epoch),
                "path": final_path,
                "seconds": float(time.perf_counter() - started),
            },
            sort_keys=True,
        )
    )


def resolve_resume_checkpoint(checkpoint_dir, resume_from_checkpoint):
    if not resume_from_checkpoint:
        return None
    candidate = os.path.expanduser(resume_from_checkpoint)
    if candidate == "latest":
        if not checkpoint_dir:
            raise ValueError("--resume_from_checkpoint latest requires --checkpoint_dir")
        candidate = os.path.join(checkpoint_dir, "latest")
    elif os.path.isdir(candidate) and not os.path.isfile(
        os.path.join(candidate, "trainer_state.json")
    ):
        nested_latest = os.path.join(candidate, "latest")
        if os.path.exists(nested_latest):
            candidate = nested_latest
    candidate = os.path.realpath(os.path.abspath(candidate))
    if not os.path.isfile(os.path.join(candidate, "COMPLETED")):
        raise FileNotFoundError(f"Checkpoint is missing COMPLETED marker: {candidate}")
    return candidate


def load_training_checkpoint(
    checkpoint_path,
    transformer,
    optimizer,
    ema,
    device,
):
    if checkpoint_path is None:
        return 0, 0
    rank = dist.get_rank()
    with open(
        os.path.join(checkpoint_path, "trainer_state.json"),
        encoding="utf-8",
    ) as handle:
        trainer_state = json.load(handle)
    expected_world_size = int(trainer_state["world_size"])
    if expected_world_size != dist.get_world_size():
        raise RuntimeError(
            "Checkpoint world size mismatch: "
            f"checkpoint={expected_world_size} current={dist.get_world_size()}"
        )

    started = time.perf_counter()
    model_state = torch.load(
        os.path.join(checkpoint_path, f"model_rank{rank:05d}.pt"),
        map_location="cpu",
        weights_only=False,
    )
    optimizer_state = torch.load(
        os.path.join(checkpoint_path, f"optimizer_rank{rank:05d}.pt"),
        map_location="cpu",
        weights_only=False,
    )
    incompatible = set_state_dict(
        model=transformer,
        optimizers=optimizer,
        model_state_dict=model_state,
        optim_state_dict=optimizer_state,
        options=_checkpoint_state_options(),
    )
    current_model_state, _ = get_state_dict(
        transformer,
        optimizer,
        options=_checkpoint_state_options(),
    )
    model_diff_sq = 0.0
    model_saved_sq = 0.0
    model_max_abs = 0.0
    for name, saved in model_state.items():
        if name not in current_model_state:
            continue
        saved_local = local_tensor(saved).detach().double().reshape(-1)
        current_local = local_tensor(current_model_state[name]).detach().double().reshape(-1)
        delta = saved_local - current_local
        model_diff_sq += float(torch.dot(delta, delta))
        model_saved_sq += float(torch.dot(saved_local, saved_local))
        if delta.numel():
            model_max_abs = max(model_max_abs, float(delta.abs().max()))
    verify = torch.tensor(
        [model_diff_sq, model_saved_sq, model_max_abs],
        device=device,
        dtype=torch.float64,
    )
    dist.all_reduce(verify[:2], op=dist.ReduceOp.SUM)
    dist.all_reduce(verify[2:], op=dist.ReduceOp.MAX)
    model_load_relative_l2 = float(verify[0].sqrt().item() / max(verify[1].sqrt().item(), 1e-30))
    model_load_max_abs = float(verify[2].item())
    del current_model_state
    del model_state, optimizer_state
    extra = torch.load(
        os.path.join(checkpoint_path, f"extra_rank{rank:05d}.pt"),
        map_location="cpu",
        weights_only=False,
    )
    if int(extra["rank"]) != rank:
        raise RuntimeError(
            f"RNG checkpoint rank mismatch: checkpoint={extra['rank']} current={rank}"
        )
    _restore_ema_local_state(ema, extra["ema"])
    _restore_rng_state(extra["rng"], device)
    clear_grads(transformer)
    dist.barrier()
    global_step = int(trainer_state["global_step"])
    next_epoch = int(trainer_state["next_epoch"])
    rank0_print(
        json.dumps(
            {
                "event": "checkpoint_loaded",
                "global_step": global_step,
                "next_epoch": next_epoch,
                "path": checkpoint_path,
                "optimizer_state_entries": int(len(optimizer.state)),
                "missing_model_keys": int(len(incompatible.missing_keys)),
                "unexpected_model_keys": int(len(incompatible.unexpected_keys)),
                "model_load_relative_l2": model_load_relative_l2,
                "model_load_max_abs": model_load_max_abs,
                "seconds": float(time.perf_counter() - started),
            },
            sort_keys=True,
        )
    )
    return global_step, next_epoch


def write_step_metrics(metrics_file, mode, epoch, global_step, rewards):
    if not metrics_file or (dist.is_initialized() and dist.get_rank() != 0):
        return
    rewards = np.asarray(rewards, dtype=np.float64)
    payload = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "mode": str(mode),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "reward_count": int(rewards.size),
        "reward_mean": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "reward_min": float(np.min(rewards)),
        "reward_max": float(np.max(rewards)),
    }
    metrics_file = os.path.abspath(metrics_file)
    os.makedirs(os.path.dirname(metrics_file), exist_ok=True)
    with open(metrics_file, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    rank0_print(json.dumps({"event": "step_metrics", **payload}, sort_keys=True))
