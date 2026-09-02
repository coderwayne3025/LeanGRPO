# SPDX-License-Identifier: MIT
# Derived from FlowGRPO; see integrations/flowgrpo/LICENSE.

import argparse
import datetime
import json
import os
import random

import numpy as np
import torch
import torch.distributed as dist
from transformers.integrations.deepspeed import unset_hf_deepspeed_config

import flow_grpo.rewards
from flow_grpo.distributed_sampling import (
    resolve_flow_sampling_layout,
    validate_flow_mode_batch,
)

from .checkpoint import (
    load_training_checkpoint,
    resolve_resume_checkpoint,
    save_training_checkpoint,
)
from .data import load_config, make_dataloader, rank0_print
from .modeling import make_optimizer, prepare_models
from .modes import run_native_epoch, run_retain_epoch, run_reweight_epoch


def _apply_config_overrides(config, args):
    if args.use_lora is not None:
        config.use_lora = args.use_lora
        if not args.use_lora:
            config.train.lora_path = None
    if args.ema is not None:
        config.train.ema = args.ema
    if args.allow_tf32 is not None:
        config.allow_tf32 = args.allow_tf32
    if args.global_std is not None:
        config.sample.global_std = args.global_std
    if args.same_latent is not None:
        config.sample.same_latent = args.same_latent

    config.fsdp_optimizer_offload = args.optimizer_state_offload_cpu
    scalar_overrides = (
        (args.seed, config, "seed"),
        (args.mixed_precision, config, "mixed_precision"),
        (args.pretrained_model, config.pretrained, "model"),
        (args.num_generations, config.sample, "num_image_per_prompt"),
        (args.resolution, config, "resolution"),
        (args.sampling_steps, config.sample, "num_steps"),
        (args.guidance_scale, config.sample, "guidance_scale"),
        (args.noise_level, config.sample, "noise_level"),
        (args.sde_type, config.sample, "sde_type"),
        (args.clip_range, config.train, "clip_range"),
        (args.timestep_fraction, config.train, "timestep_fraction"),
        (args.learning_rate, config.train, "learning_rate"),
        (args.adam_beta1, config.train, "adam_beta1"),
        (args.adam_beta2, config.train, "adam_beta2"),
        (args.adam_weight_decay, config.train, "adam_weight_decay"),
        (args.adam_epsilon, config.train, "adam_epsilon"),
        (args.max_grad_norm, config.train, "max_grad_norm"),
        (args.adv_clip_max, config.train, "adv_clip_max"),
        (args.beta, config.train, "beta"),
        (args.num_batches_per_epoch, config.sample, "num_batches_per_epoch"),
        (args.gradient_accumulation_steps, config.train, "gradient_accumulation_steps"),
    )
    for value, section, field in scalar_overrides:
        if value is not None:
            setattr(section, field, value)

    if args.train_batch_size is not None:
        config.sample.train_batch_size = args.train_batch_size
    if args.dataset is not None:
        config.dataset = args.dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/leangrpo_flux.py:pickscore_flux")
    parser.add_argument(
        "--mode",
        choices=["native", "retain", "reweight"],
        default="native",
    )
    parser.add_argument("--max_epochs", type=int, default=1)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--checkpoint_interval", type=int, default=0)
    parser.add_argument(
        "--keep_all_checkpoints",
        action="store_true",
        help="Retain every completed periodic checkpoint instead of only latest.",
    )
    parser.add_argument("--resume_from_checkpoint", default=None)
    parser.add_argument("--metrics_file", default=None)
    parser.add_argument("--dataloader_num_workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--mixed_precision", choices=["bf16", "fp16"], default=None)
    parser.add_argument("--load_bf16", action="store_true")
    parser.add_argument("--master_weight_type", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--componentwise_flux_load", action="store_true")
    parser.add_argument("--vae_dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--offload_text_encoders_after_encode", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--selective_checkpointing", type=float, default=1.0)
    parser.add_argument("--fsdp2_shard_frozen_params", action="store_true")
    parser.add_argument("--fsdp2_keep_unsharded_after_forward", action="store_true")
    parser.add_argument("--lora_rank", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument(
        "--lora_target_preset",
        choices=["flowgrpo_full", "dance_attention"],
        default="flowgrpo_full",
    )
    parser.add_argument("--use_lora", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--ema", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--allow_tf32", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--global_std", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--same_latent", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--optimizer_state_offload_cpu", action="store_true")
    parser.add_argument("--train_batch_size", type=int, default=None)
    parser.add_argument("--num_generations", type=int, default=None)
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--sampling_steps", type=int, default=None)
    parser.add_argument("--guidance_scale", type=float, default=None)
    parser.add_argument("--noise_level", type=float, default=None)
    parser.add_argument("--sde_type", choices=["sde", "cps"], default=None)
    parser.add_argument("--clip_range", type=float, default=None)
    parser.add_argument("--timestep_fraction", type=float, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--adam_beta1", type=float, default=None)
    parser.add_argument("--adam_beta2", type=float, default=None)
    parser.add_argument("--adam_weight_decay", type=float, default=None)
    parser.add_argument("--adam_epsilon", type=float, default=None)
    parser.add_argument("--max_grad_norm", type=float, default=None)
    parser.add_argument("--adv_clip_max", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--num_batches_per_epoch", type=int, default=None)
    parser.add_argument(
        "--strict_single_update_global_std",
        action="store_true",
        help=(
            "Accumulate prompt-centered gradients and apply the reward standard "
            "deviation over the complete one-update rollout at the step boundary."
        ),
    )
    parser.add_argument(
        "--reweight_storage",
        choices=["gpu", "cpu"],
        default="gpu",
    )
    parser.add_argument(
        "--grad_sample_dtype", choices=["auto", "bf16", "fp16", "fp32"], default="bf16"
    )
    parser.add_argument("--max_inflight_pinned_mib", type=int, default=4096)
    parser.add_argument("--pretrained_model", default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument(
        "--deterministic_algorithms",
        action="store_true",
        help=(
            "Enable deterministic PyTorch kernels for reproducible training. "
            "Set CUBLAS_WORKSPACE_CONFIG in the launcher as well."
        ),
    )
    parser.add_argument(
        "--deterministic_autograd",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Disable CPU autograd multithreaded scheduling so FSDP2 hooks "
            "are emitted in a rank-consistent order. CUDA and NCCL work "
            "remain asynchronous."
        ),
    )
    args = parser.parse_args()

    if args.max_train_steps is not None and args.max_train_steps <= 0:
        raise ValueError("--max_train_steps must be positive")
    if args.checkpoint_interval < 0:
        raise ValueError("--checkpoint_interval must be non-negative")
    if args.checkpoint_interval and not args.checkpoint_dir:
        raise ValueError("--checkpoint_interval requires --checkpoint_dir")
    if args.dataloader_num_workers < 0:
        raise ValueError("--dataloader_num_workers must be non-negative")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    if args.deterministic_algorithms:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    dist_timeout_seconds = int(os.environ.get("FLOWGRPO_DIST_TIMEOUT_SEC", "600"))
    dist.init_process_group(
        "nccl",
        timeout=datetime.timedelta(seconds=dist_timeout_seconds),
    )
    device = torch.cuda.current_device()
    config = load_config(args.config)
    _apply_config_overrides(config, args)
    torch.manual_seed(int(config.seed) + rank)
    random.seed(int(config.seed) + rank)
    np.random.seed(int(config.seed) + rank)
    if args.strict_single_update_global_std:
        if config.train.gradient_accumulation_steps != config.sample.num_batches_per_epoch:
            raise ValueError(
                "--strict_single_update_global_std requires exactly one optimizer "
                "step: gradient_accumulation_steps must equal num_batches_per_epoch"
            )
        if not config.sample.global_std:
            raise ValueError(
                "--strict_single_update_global_std requires config.sample.global_std=True"
            )
    sampling_layout = resolve_flow_sampling_layout(
        world_size,
        int(config.sample.train_batch_size),
        int(config.sample.num_image_per_prompt),
    )
    validate_flow_mode_batch(
        args.mode,
        bool(config.use_lora),
        int(config.sample.train_batch_size),
    )
    rank0_print(
        json.dumps(
            {
                "event": "distributed_sampling_layout",
                "world_size": sampling_layout.world_size,
                "batch_size_per_rank": sampling_layout.batch_size_per_rank,
                "generations_per_prompt": sampling_layout.generations_per_prompt,
                "samples_per_wave": sampling_layout.samples_per_wave,
                "prompt_groups_per_wave": sampling_layout.prompt_groups_per_wave,
                "mode": args.mode,
                "use_lora": bool(config.use_lora),
                "multinode": world_size > int(os.environ.get("LOCAL_WORLD_SIZE", world_size)),
            },
            sort_keys=True,
        )
    )
    rank0_print("[flowgrpo-fsdp2] config", config)
    unset_hf_deepspeed_config()
    pipeline, transformer, no_split_modules, text_encoders, tokenizers, ema, trainable_params = (
        prepare_models(
            config,
            args,
            device,
        )
    )
    optimizer = make_optimizer(config, transformer)
    reward_fn = getattr(flow_grpo.rewards, "multi_score")(
        device,
        config.reward_fn,
    )
    train_sampler, train_iter = make_dataloader(config, args)

    checkpoint_path = resolve_resume_checkpoint(
        args.checkpoint_dir,
        args.resume_from_checkpoint,
    )
    global_step, start_epoch = load_training_checkpoint(
        checkpoint_path,
        transformer,
        optimizer,
        ema,
        device,
    )
    for epoch in range(start_epoch, args.max_epochs):
        if args.max_train_steps is not None and global_step >= args.max_train_steps:
            break
        if args.mode == "native":
            global_step = run_native_epoch(
                config,
                args,
                pipeline,
                transformer,
                text_encoders,
                tokenizers,
                train_sampler,
                train_iter,
                reward_fn,
                optimizer,
                ema,
                trainable_params,
                epoch,
                global_step,
            )
        elif args.mode == "retain":
            global_step = run_retain_epoch(
                config,
                args,
                pipeline,
                transformer,
                text_encoders,
                tokenizers,
                train_sampler,
                train_iter,
                reward_fn,
                optimizer,
                ema,
                trainable_params,
                epoch,
                global_step,
            )
        else:
            global_step = run_reweight_epoch(
                config,
                args,
                pipeline,
                transformer,
                no_split_modules,
                text_encoders,
                tokenizers,
                train_sampler,
                train_iter,
                reward_fn,
                optimizer,
                ema,
                trainable_params,
                epoch,
                global_step,
            )
        dist.barrier()
        periodic_checkpoint = bool(
            args.checkpoint_interval
            and global_step > 0
            and global_step % args.checkpoint_interval == 0
        )
        if periodic_checkpoint:
            save_training_checkpoint(
                args.checkpoint_dir,
                transformer,
                optimizer,
                ema,
                config,
                args,
                global_step,
                epoch + 1,
                device,
            )
        if args.max_train_steps is not None and global_step >= args.max_train_steps:
            break
    dist.destroy_process_group()
