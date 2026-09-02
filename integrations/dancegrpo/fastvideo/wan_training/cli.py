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


import argparse

from .constants import WAN_DEFAULT_LORA_TARGET_MODULES


def run():
    parser = argparse.ArgumentParser()
    # dataset & dataloader
    parser.add_argument("--data_json_path", type=str, required=True)
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=10,
        help="Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process.",
    )
    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=16,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument(
        "--global_prompt_batch_size",
        type=int,
        default=None,
        help=(
            "Global number of prompt groups per step. Legacy native mode shards this "
            "across ranks; distributed modes shard it across generation groups while "
            "all ranks inside one group consume identical prompts."
        ),
    )
    parser.add_argument(
        "--num_latent_t",
        type=int,
        default=1,
        help="number of latent frames",
    )
    # text encoder & vae & diffusion model
    parser.add_argument("--pretrained_model_name_or_path", type=str)
    parser.add_argument(
        "--wan_model_family",
        type=str,
        choices=["wan2.1", "wan2.2"],
        default="wan2.1",
        help="Bookkeeping flag for Wan family-specific launch configs.",
    )
    parser.add_argument(
        "--max_sequence_length",
        type=int,
        default=256,
        help="Prompt embedding sequence length used by preprocessing and unconditional CFG fallback.",
    )
    # diffusion setting
    parser.add_argument("--cfg", type=float, default=0.0)

    # validation & logs
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help=(
            "Save a checkpoint of the training state every X updates. These checkpoints can be used both as final"
            " checkpoints in case they are better than the last checkpoint, and are also suitable for resuming"
            " training using `--resume_from_checkpoint`."
        ),
    )
    parser.add_argument(
        "--checkpoint_full_state",
        action="store_true",
        help=(
            "Save FSDP2 model and optimizer shards plus scheduler, per-rank RNG, "
            "and dataloader position for exact interruption recovery."
        ),
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help="Keep only the newest N successfully published checkpoint directories.",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument(
        "--allow_optimizer_reset_on_resume",
        action="store_true",
        help=(
            "Allow resuming a legacy model-only Wan checkpoint while resetting "
            "AdamW state. This is not needed for --checkpoint_full_state checkpoints."
        ),
    )
    # optimizer & scheduler & Training
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--max_train_steps_file",
        type=str,
        default=None,
        help=(
            "Optional shared control file containing an absolute max step. Rank 0 "
            "reads it between steps and broadcasts changes to every rank."
        ),
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--lr_warmup_steps",
        type=int,
        default=10,
        help="Number of steps for the warmup in the lr scheduler.",
    )
    parser.add_argument("--max_grad_norm", default=2.0, type=float, help="Max gradient norm.")
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument("--selective_checkpointing", type=float, default=1.0)
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--allow_tf32",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable TF32 matrix multiplication on supported NVIDIA GPUs.",
    )
    parser.add_argument("--sp_size", type=int, default=1, help="For sequence parallel")
    # lr_scheduler
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant_with_warmup",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_num_cycles",
        type=int,
        default=1,
        help="Number of cycles in the learning rate scheduler.",
    )
    parser.add_argument(
        "--lr_power",
        type=float,
        default=1.0,
        help="Power factor of the polynomial scheduler.",
    )
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay to apply.")
    parser.add_argument(
        "--master_weight_type",
        type=str,
        default="fp32",
        help="Weight type to use - fp32 or bf16.",
    )

    # GRPO training
    parser.add_argument(
        "--h",
        type=int,
        default=None,
        help="video height",
    )
    parser.add_argument(
        "--w",
        type=int,
        default=None,
        help="video width",
    )
    parser.add_argument(
        "--t",
        type=int,
        default=None,
        help="video length",
    )
    parser.add_argument(
        "--sampling_steps",
        type=int,
        default=None,
        help="sampling steps",
    )
    parser.add_argument(
        "--eta",
        type=float,
        default=None,
        help="noise eta",
    )
    parser.add_argument(
        "--noise_level",
        type=float,
        default=None,
        help="Alias used by VeRL-Omni Wan2.2 configs. Defaults to --eta when unset.",
    )
    parser.add_argument(
        "--sde_window_size",
        type=int,
        default=None,
        help="If set, only this many consecutive timesteps run stochastic SDE/logprob; other steps run deterministic ODE.",
    )
    parser.add_argument(
        "--sde_window_range",
        type=str,
        default=None,
        help='Valid start range for SDE window, e.g. "[0,5]" following VeRL-Omni Wan2.2.',
    )
    parser.add_argument(
        "--sde_window_start",
        type=int,
        default=None,
        help="Optional fixed SDE window start for deterministic debugging.",
    )
    parser.add_argument(
        "--sampler_seed",
        type=int,
        default=None,
        help="seed of sampler",
    )
    parser.add_argument(
        "--use_group",
        action="store_true",
        default=False,
        help="whether compute advantages for each prompt",
    )
    parser.add_argument(
        "--num_generations",
        type=int,
        default=16,
        help="num_generations per prompt",
    )
    parser.add_argument(
        "--wan_generations_per_rank",
        type=int,
        default=1,
        help=(
            "Number of generations batched into each rank-local transformer forward "
            "for distributed Native/Retain and LoRA Reweight."
        ),
    )
    parser.add_argument(
        "--generation_group_size",
        type=int,
        default=0,
        help=(
            "Ranks contributing generations to one prompt. Zero uses the full "
            "world; world_size must be divisible by this value."
        ),
    )
    parser.add_argument(
        "--generation_group_timeout_sec",
        type=int,
        default=600,
        help="Timeout used while creating generation subgroups.",
    )
    parser.add_argument("--hpsv2_openclip_path", type=str, required=True)
    parser.add_argument("--hpsv2_checkpoint_path", type=str, required=True)
    parser.add_argument(
        "--init_same_noise",
        action="store_true",
        default=False,
        help="whether use the same noise within each prompt",
    )
    parser.add_argument(
        "--shift",
        type=float,
        default=1.0,
        help="shift for timestep scheduler",
    )
    parser.add_argument(
        "--timestep_fraction",
        type=float,
        default=1.0,
        help="timestep downsample ratio",
    )
    parser.add_argument(
        "--clip_range",
        type=float,
        default=1e-4,
        help="clip range for grpo",
    )
    parser.add_argument(
        "--adv_clip_max",
        type=float,
        default=5.0,
        help="clipping advantage",
    )
    parser.add_argument(
        "--cfg_infer",
        type=float,
        default=5.0,
        help="cfg for training",
    )
    parser.add_argument(
        "--wan_hook_mode",
        type=str,
        choices=[
            "native_recompute",
            "distributed_native_recompute",
            "distributed_serial_grad_scale",
            "distributed_deferred_backward",
        ],
        default="native_recompute",
        help=(
            "native_recompute keeps the original Wan GRPO update. "
            "distributed_native_recompute uses the same cross-rank prompt group as "
            "the optimized modes but recomputes selected transitions after reward. "
            "distributed_serial_grad_scale makes ranks within each generation group consume "
            "the same prompts; group advantages are computed from subgroup rewards. "
            "Physical B>1 is supported for LoRA Reweight. "
            "distributed_deferred_backward retains selected rollout log-probability graphs "
            "until rewards are available, then directly backpropagates the PPO loss."
        ),
    )
    parser.add_argument(
        "--wan_deferred_backward_order",
        type=str,
        choices=["reverse", "selected"],
        default="reverse",
        help="Order used to consume retained Wan timestep graphs.",
    )
    parser.add_argument(
        "--wan_deferred_fsdp_multi_backward",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Mark all but the final retained-graph backward as non-final so "
            "FSDP2 preserves backward-prefetch state across the graph sequence."
        ),
    )
    parser.add_argument(
        "--wan_deferred_fsdp_boundary_wait",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Wait for pending reduce-scatter work between retained Wan graphs "
            "while preserving FSDP2 backward-prefetch state."
        ),
    )
    parser.add_argument(
        "--wan_hook_storage_mode",
        choices=["hook_grad_sample_gpu", "hook_grad_sample_cpu"],
        default="hook_grad_sample_gpu",
        help="Storage used by LoRA per-sample gradients when Reweight runs with B>1.",
    )
    parser.add_argument(
        "--wan_grad_sample_dtype",
        choices=["auto", "bf16", "fp16", "fp32"],
        default="bf16",
    )
    parser.add_argument(
        "--wan_max_inflight_pinned_mib",
        type=float,
        default=4096.0,
        help="Pinned-memory staging limit for CPU grad-sample synthesis.",
    )
    parser.add_argument(
        "--wan_fsdp_impl",
        type=str,
        choices=["none", "fsdp2"],
        default="none",
        help="FSDP backend for Wan. Hook mode auto-enables fsdp2 when unset.",
    )
    parser.add_argument("--fsdp2_keep_unsharded_after_forward", action="store_true")
    parser.add_argument("--fsdp2_shard_frozen_params", action="store_true")
    parser.add_argument(
        "--wan_fsdp2_meta_init",
        action="store_true",
        help=(
            "Construct Wan on meta, wrap with FSDP2, and broadcast the full "
            "checkpoint from rank0 directly into local shards."
        ),
    )
    parser.add_argument(
        "--use_lora",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable LoRA adapters instead of full fine-tuning.",
    )
    parser.add_argument("--lora_alpha", type=int, default=256)
    parser.add_argument("--lora_rank", type=int, default=128)
    parser.add_argument(
        "--lora_target_modules",
        nargs="+",
        default=list(WAN_DEFAULT_LORA_TARGET_MODULES),
        help="Wan modules receiving LoRA adapters.",
    )

    args = parser.parse_args()
    if args.eta is None and args.noise_level is None:
        parser.error("One of --eta or --noise_level must be provided.")
    if args.eta is None:
        args.eta = args.noise_level

    from diffusers.utils import check_min_version

    check_min_version("0.31.0")

    from .trainer import main

    main(args)
