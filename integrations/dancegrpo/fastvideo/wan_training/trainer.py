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


import os
import time
from collections import deque

import torch
import torch.distributed as dist
import wandb
from accelerate.utils import set_seed
from diffusers import AutoencoderKLWan, WanTransformer3DModel
from diffusers.models.transformers.transformer_wan import WanTransformerBlock
from diffusers.optimization import get_scheduler
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm

from fastvideo.dataset.latent_wan_2_1_rl_datasets import (
    LatentDataset,
    latent_collate_function,
)
from fastvideo.leangrpo_runtime.checkpointing import apply_fsdp_checkpointing
from fastvideo.leangrpo_runtime.fsdp2 import (
    _wrap_with_fsdp2,
)
from fastvideo.leangrpo_runtime.grad_sample import (
    grad_sample_checkpoint_context_fn,
)
from fastvideo.utils.generation_groups import (
    initialize_generation_group,
    resolve_generation_group_topology,
)
from fastvideo.utils.logging_ import main_print
from fastvideo.utils.parallel_states import (
    destroy_sequence_parallel_group,
    get_sequence_parallel_state,
    initialize_sequence_parallel_state,
)

from . import runtime
from .checkpoint import (
    _load_wan_full_training_state,
    _load_wan_model_only_checkpoint,
    _resolve_wan_resume_checkpoint,
    _restore_wan_rng_state,
    _SkipSampler,
    _validate_wan_full_checkpoint_config,
    save_wan_full_training_state,
    save_wan_model_weights,
)
from .fsdp import (
    _add_wan_lora_adapter,
    _cast_wan_trainable_params_for_fsdp2,
    _load_wan_transformer_meta_fsdp2,
)
from .modes import (
    train_one_step_wan_deferred_backward,
    train_one_step_wan_native_distributed,
    train_one_step_wan_reweight,
)
from .runtime import (
    _is_wan_distributed_serial_mode,
    _sync_runtime_max_train_steps,
    _validate_wan_distributed_capabilities,
    _wan_generation_runtime,
    apply_global_prompt_batch_size,
)
from .sampling import _wan_latent_spec, gather_tensor, grpo_one_step, sample_reference_model


def train_one_step(
    args,
    device,
    transformer,
    vae,
    reward_model,
    tokenizer,
    optimizer,
    lr_scheduler,
    encoder_hidden_states,
    negative_prompt_embeds,
    caption,
    noise_scheduler,
    max_grad_norm,
    preprocess_val,
):
    if args.wan_hook_mode == "distributed_native_recompute":
        return train_one_step_wan_native_distributed(
            args,
            device,
            transformer,
            vae,
            reward_model,
            tokenizer,
            optimizer,
            lr_scheduler,
            encoder_hidden_states,
            negative_prompt_embeds,
            caption,
            max_grad_norm,
            preprocess_val,
        )
    if args.wan_hook_mode == "distributed_deferred_backward":
        return train_one_step_wan_deferred_backward(
            args,
            device,
            transformer,
            vae,
            reward_model,
            tokenizer,
            optimizer,
            lr_scheduler,
            encoder_hidden_states,
            negative_prompt_embeds,
            caption,
            max_grad_norm,
            preprocess_val,
        )
    if _is_wan_distributed_serial_mode(args):
        return train_one_step_wan_reweight(
            args,
            device,
            transformer,
            vae,
            reward_model,
            tokenizer,
            optimizer,
            lr_scheduler,
            encoder_hidden_states,
            negative_prompt_embeds,
            caption,
            max_grad_norm,
            preprocess_val,
        )
    total_loss = 0.0
    optimizer.zero_grad()
    # device = latents.device
    if args.use_group:

        def repeat_tensor(tensor):
            if tensor is None:
                return None
            return torch.repeat_interleave(tensor, args.num_generations, dim=0)

        encoder_hidden_states = repeat_tensor(encoder_hidden_states)
        negative_prompt_embeds = repeat_tensor(negative_prompt_embeds)

        if isinstance(caption, str):
            caption = [caption] * args.num_generations
        elif isinstance(caption, list):
            caption = [item for item in caption for _ in range(args.num_generations)]
        else:
            raise ValueError(f"Unsupported caption type: {type(caption)}")

    reward, all_latents, all_log_probs, sigma_schedule = sample_reference_model(
        args,
        device,
        transformer,
        vae,
        encoder_hidden_states,
        negative_prompt_embeds,
        reward_model,
        tokenizer,
        caption,
        preprocess_val,
    )
    batch_size = all_latents.shape[0]
    timestep_value = [int(sigma * 1000) for sigma in sigma_schedule][: args.sampling_steps]
    timestep_values = [timestep_value[:] for _ in range(batch_size)]
    device = all_latents.device
    timesteps = torch.tensor(timestep_values, device=all_latents.device, dtype=torch.long)

    samples = {
        "timesteps": timesteps.detach().clone()[:, :-1],
        "latents": all_latents[:, :-1][:, :-1],  # each entry is the latent before timestep t
        "next_latents": all_latents[:, 1:][:, :-1],  # each entry is the latent after timestep t
        "log_probs": all_log_probs[:, :-1],
        "rewards": reward.to(torch.float32),
        "encoder_hidden_states": encoder_hidden_states,
        "negative_prompt_embeds": negative_prompt_embeds,
    }
    gathered_reward = gather_tensor(samples["rewards"])
    if dist.get_rank() == 0:
        print("gathered_reward", gathered_reward)
        reward_log_path = os.path.join(args.output_dir, "reward.txt")
        reward_step_log_path = os.path.join(args.output_dir, "reward_step.txt")
        if gathered_reward.numel() % args.num_generations != 0:
            raise ValueError(
                "Gathered native rewards cannot be partitioned into prompt groups: "
                f"{gathered_reward.numel()} rewards for "
                f"num_generations={args.num_generations}."
            )
        prompt_group_means = gathered_reward.reshape(
            -1,
            args.num_generations,
        ).mean(dim=1)
        with open(reward_log_path, "a") as f:
            for group_mean in prompt_group_means:
                f.write(f"{group_mean.item()}\n")
        with open(reward_step_log_path, "a") as f:
            f.write(f"{prompt_group_means.mean().item()}\n")

    # Compute group-normalized advantages.
    if args.use_group:
        n = len(samples["rewards"]) // (args.num_generations)
        advantages = torch.zeros_like(samples["rewards"])

        for i in range(n):
            start_idx = i * args.num_generations
            end_idx = (i + 1) * args.num_generations
            group_rewards = samples["rewards"][start_idx:end_idx]
            group_mean = group_rewards.mean()
            group_std = group_rewards.std() + 1e-8
            advantages[start_idx:end_idx] = (group_rewards - group_mean) / group_std

        samples["advantages"] = advantages
    else:
        advantages = (samples["rewards"] - gathered_reward.mean()) / (gathered_reward.std() + 1e-8)
        samples["advantages"] = advantages

    perms = torch.stack(
        [torch.randperm(len(samples["timesteps"][0])) for _ in range(batch_size)]
    ).to(device)
    for key in ["timesteps", "latents", "next_latents", "log_probs"]:
        samples[key] = samples[key][
            torch.arange(batch_size).to(device)[:, None],
            perms,
        ]
    samples_batched = {k: v.unsqueeze(1) for k, v in samples.items()}
    # dict of lists -> list of dicts for easier iteration
    samples_batched_list = [dict(zip(samples_batched, x)) for x in zip(*samples_batched.values())]
    train_timesteps = int(len(samples["timesteps"][0]) * args.timestep_fraction)
    for i, sample in list(enumerate(samples_batched_list)):
        for _ in range(train_timesteps):
            clip_range = args.clip_range
            adv_clip_max = args.adv_clip_max
            new_log_probs = grpo_one_step(
                args,
                sample["latents"][:, _],
                sample["next_latents"][:, _],
                sample["encoder_hidden_states"],
                sample["negative_prompt_embeds"],
                transformer,
                sample["timesteps"][:, _],
                perms[i][_],
                sigma_schedule,
            )

            advantages = torch.clamp(
                sample["advantages"],
                -adv_clip_max,
                adv_clip_max,
            )

            ratio = torch.exp(new_log_probs - sample["log_probs"][:, _])

            unclipped_loss = -advantages * ratio
            clipped_loss = -advantages * torch.clamp(
                ratio,
                1.0 - clip_range,
                1.0 + clip_range,
            )
            loss = torch.mean(torch.maximum(unclipped_loss, clipped_loss)) / (
                args.gradient_accumulation_steps * train_timesteps
            )

            loss.backward()
            avg_loss = loss.detach().clone()
            dist.all_reduce(avg_loss, op=dist.ReduceOp.AVG)
            total_loss += avg_loss.item()
        if (i + 1) % args.gradient_accumulation_steps == 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                transformer.parameters(), max_norm=max_grad_norm
            )
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
        if dist.get_rank() % 8 == 0:
            print("reward", sample["rewards"].item())
            print("ratio", ratio)
            print("advantage", sample["advantages"].item())
            print("final loss", loss.item())
        dist.barrier()
    return total_loss, grad_norm.item()


def main(args):
    torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        "nccl",
        device_id=torch.device("cuda", local_rank),
    )
    device = torch.cuda.current_device()
    generation_topology = resolve_generation_group_topology(
        world_size,
        rank,
        args.generation_group_size,
    )
    _validate_wan_distributed_capabilities(args, generation_topology)
    if _is_wan_distributed_serial_mode(args):
        runtime.WAN_GENERATION_GROUP = initialize_generation_group(
            generation_topology,
            device,
            timeout_seconds=args.generation_group_timeout_sec,
        )
        if rank == 0:
            main_print(
                "--> Wan generation groups: "
                f"size={generation_topology.group_size}, "
                f"count={generation_topology.group_count}, "
                f"generations_per_rank={args.wan_generations_per_rank}, "
                f"num_generations={args.num_generations}"
            )
    if _is_wan_distributed_serial_mode(args) and args.wan_fsdp_impl == "none":
        args.wan_fsdp_impl = "fsdp2"
        if rank == 0:
            main_print(f"--> wan_hook_mode {args.wan_hook_mode}: enabling FSDP2")
    apply_global_prompt_batch_size(args, world_size, rank)
    initialize_sequence_parallel_state(args.sp_size)

    # Use rank-specific seeds so generations within a prompt group receive distinct noise.
    if args.seed is not None:
        set_seed(args.seed + rank)

    # Handle the repository creation
    if rank <= 0 and args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    resume_checkpoint_dir = None
    resume_weight_path = None
    resume_is_full_state = False
    resume_manifest = None
    resume_rank_state = None
    resume_epoch = 0
    resume_dataloader_step = 0
    init_steps = 0
    if args.resume_from_checkpoint:
        (
            resume_checkpoint_dir,
            resume_weight_path,
            init_steps,
            resume_is_full_state,
            resume_manifest,
        ) = _resolve_wan_resume_checkpoint(
            args.output_dir,
            args.resume_from_checkpoint,
        )
        if resume_is_full_state:
            _validate_wan_full_checkpoint_config(args, resume_manifest)
            resume_epoch = int(resume_manifest.get("epoch", 0))
            resume_dataloader_step = int(resume_manifest.get("next_dataloader_step", init_steps))
        elif not args.allow_optimizer_reset_on_resume:
            raise ValueError(
                "This Wan checkpoint contains model weights only. Pass "
                "--allow_optimizer_reset_on_resume to acknowledge that AdamW "
                "moments cannot be restored."
            )
        if args.max_train_steps is not None and init_steps >= args.max_train_steps:
            raise ValueError(
                f"Checkpoint step {init_steps} is not below max_train_steps {args.max_train_steps}."
            )
        if rank == 0:
            if resume_is_full_state:
                main_print(
                    "--> resuming full model/optimizer/scheduler/RNG/data state "
                    f"from {resume_checkpoint_dir}"
                )
            else:
                main_print(
                    f"--> resuming model weights and absolute step count from "
                    f"{resume_checkpoint_dir}; optimizer state will reset"
                )

    # For mixed precision training we cast all non-trainable weigths to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required
    preprocess_val = None
    processor = None
    from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer

    reward_model, _, preprocess_val = create_model_and_transforms(
        "ViT-H-14",
        args.hpsv2_openclip_path,
        precision="amp",
        device=device,
        jit=False,
        force_quick_gelu=False,
        force_custom_text=False,
        force_patch_dropout=False,
        force_image_size=None,
        pretrained_image=False,
        image_mean=None,
        image_std=None,
        light_augmentation=True,
        aug_cfg={},
        output_dict=True,
        with_score_predictor=False,
        with_region_predictor=False,
    )
    checkpoint = torch.load(args.hpsv2_checkpoint_path, map_location=f"cuda:{device}")
    reward_model.load_state_dict(checkpoint["state_dict"])
    processor = get_tokenizer("ViT-H-14")
    reward_model = reward_model.to(device).eval()

    main_print(f"--> loading model from {args.pretrained_model_name_or_path}")
    # keep the master weight to float32

    if args.wan_fsdp2_meta_init:
        transformer, wrapped_blocks, lora_info = _load_wan_transformer_meta_fsdp2(
            args,
            rank,
            resume_weight_path,
        )
        if lora_info is not None:
            (
                lora_target_modules,
                lora_trainable_tensors,
                lora_trainable_elements,
            ) = lora_info
            main_print(
                "--> Wan LoRA enabled: "
                f"rank={args.lora_rank}, alpha={args.lora_alpha}, "
                f"targets={lora_target_modules}, "
                f"trainable_tensors={lora_trainable_tensors}, "
                f"trainable_elements={lora_trainable_elements}"
            )
    else:
        transformer = WanTransformer3DModel.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="transformer",
            torch_dtype=(torch.bfloat16 if args.master_weight_type == "bf16" else torch.float32),
        )
        if resume_weight_path is not None:
            _load_wan_model_only_checkpoint(transformer, resume_weight_path, rank)
        if args.use_lora:
            (
                lora_target_modules,
                lora_trainable_tensors,
                lora_trainable_elements,
            ) = _add_wan_lora_adapter(transformer, args)
            main_print(
                "--> Wan LoRA enabled: "
                f"rank={args.lora_rank}, alpha={args.lora_alpha}, "
                f"targets={lora_target_modules}, "
                f"trainable_tensors={lora_trainable_tensors}, "
                f"trainable_elements={lora_trainable_elements}"
            )
        transformer = transformer.to(device)

        if args.wan_fsdp_impl == "fsdp2":
            fsdp2_param_dtype = (
                torch.float32 if args.master_weight_type == "fp32" else torch.bfloat16
            )
            cast_tensors, cast_elements = _cast_wan_trainable_params_for_fsdp2(
                transformer,
                fsdp2_param_dtype,
                include_frozen=bool(args.fsdp2_shard_frozen_params),
            )
            main_print(
                f"--> FSDP2 dtype normalization: cast {cast_tensors} tensors "
                f"({cast_elements} elements) to {fsdp2_param_dtype}; "
                f"include_frozen={bool(args.fsdp2_shard_frozen_params)}"
            )
            transformer, wrapped_blocks = _wrap_with_fsdp2(
                transformer,
                (WanTransformerBlock,),
                args,
            )
            main_print(
                f"--> FSDP2 wrapped Wan transformer blocks: {wrapped_blocks}; "
                "ignored frozen params: "
                f"{getattr(transformer, '_fsdp2_ignored_param_count', 0)}"
            )
        elif args.wan_fsdp_impl != "none":
            raise ValueError(f"Unsupported --wan_fsdp_impl: {args.wan_fsdp_impl}")

    if args.gradient_checkpointing:
        checkpoint_context_fn = None
        if (
            args.wan_hook_mode
            in {
                "distributed_serial_grad_scale",
            }
            and args.use_lora
            and int(args.wan_generations_per_rank) > 1
        ):
            checkpoint_context_fn = grad_sample_checkpoint_context_fn
        apply_fsdp_checkpointing(
            transformer,
            (WanTransformerBlock),
            args.selective_checkpointing,
            checkpoint_context_fn=checkpoint_context_fn,
        )

    vae_dtype = torch.float32 if args.wan_model_family == "wan2.2" else torch.bfloat16
    vae = AutoencoderKLWan.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="vae",
        torch_dtype=vae_dtype,
    ).to(device)
    latent_spec = _wan_latent_spec(args, transformer, vae)
    args.num_latent_t = latent_spec.latent_t
    main_print(
        "--> Wan latent spec: "
        f"channels={latent_spec.in_channels}, "
        f"spatial_downsample={latent_spec.spatial_downsample}, "
        f"temporal_downsample={latent_spec.temporal_downsample}, "
        f"shape=({latent_spec.in_channels}, {latent_spec.latent_t}, "
        f"{latent_spec.latent_h}, {latent_spec.latent_w}), "
        f"vae_dtype={vae_dtype}"
    )

    # Load the reference model
    main_print("--> model loaded")

    # Set model as trainable.
    transformer.train()

    noise_scheduler = None

    params_to_optimize = transformer.parameters()
    params_to_optimize = list(filter(lambda p: p.requires_grad, params_to_optimize))

    optimizer = torch.optim.AdamW(
        params_to_optimize,
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=args.weight_decay,
        eps=1e-8,
    )

    main_print(f"optimizer: {optimizer}")

    if init_steps and not resume_is_full_state:
        for param_group in optimizer.param_groups:
            param_group.setdefault("initial_lr", args.learning_rate)
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=1000000,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
        last_epoch=-1 if resume_is_full_state else init_steps - 1,
    )
    if resume_is_full_state:
        resume_rank_state = _load_wan_full_training_state(
            transformer,
            optimizer,
            lr_scheduler,
            resume_checkpoint_dir,
            init_steps,
            rank,
        )
        if int(resume_rank_state.get("epoch", resume_epoch)) != resume_epoch:
            raise ValueError("Wan checkpoint epoch differs between manifest and rank state")
        if (
            int(resume_rank_state.get("next_dataloader_step", resume_dataloader_step))
            != resume_dataloader_step
        ):
            raise ValueError("Wan checkpoint data position differs between manifest and rank state")
        if rank == 0:
            main_print(f"--> full Wan training state restored at step {init_steps}")
    train_dataset = LatentDataset(
        args.data_json_path,
        args.num_latent_t,
        args.cfg,
        max_sequence_length=args.max_sequence_length,
    )
    if _is_wan_distributed_serial_mode(args):
        generation_topology = _wan_generation_runtime().topology
        sampler = DistributedSampler(
            train_dataset,
            rank=generation_topology.group_id,
            num_replicas=generation_topology.group_count,
            shuffle=True,
            seed=args.sampler_seed,
        )
    else:
        sampler = DistributedSampler(
            train_dataset, rank=rank, num_replicas=world_size, shuffle=True, seed=args.sampler_seed
        )

    if resume_is_full_state and resume_dataloader_step:
        skip_samples = resume_dataloader_step * args.train_batch_size
        if skip_samples >= len(sampler):
            raise ValueError(
                "Wan resume data position is outside the current sampler: "
                f"skip_samples={skip_samples}, sampler_length={len(sampler)}"
            )
        sampler = _SkipSampler(sampler, skip_samples)

    dataloader_generator = torch.Generator()
    dataloader_generator.manual_seed((0 if args.seed is None else int(args.seed)) + 104729)
    train_dataloader = DataLoader(
        train_dataset,
        sampler=sampler,
        collate_fn=latent_collate_function,
        pin_memory=True,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
        drop_last=True,
        generator=dataloader_generator,
    )

    # vae.enable_tiling()

    if rank <= 0:
        project = "wan_2_1"
        wandb.init(project=project, config=args)

    # Train!
    if _is_wan_distributed_serial_mode(args):
        generation_group_count = _wan_generation_runtime().topology.group_count
        total_batch_size = (
            args.num_generations * args.gradient_accumulation_steps * generation_group_count
        )
    else:
        total_batch_size = world_size * args.gradient_accumulation_steps / args.sp_size
    main_print("***** Running training *****")
    main_print(f"  Num examples = {len(train_dataset)}")
    main_print(f"  Dataloader size = {len(train_dataloader)}")
    main_print(f"  Resume training from step {init_steps}")
    main_print(f"  Instantaneous batch size per device = {args.train_batch_size}")
    main_print(
        f"  Total train batch size (w. data & sequence parallel, accumulation) = {total_batch_size}"
    )
    main_print(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    main_print(f"  Total optimization steps per epoch = {args.max_train_steps}")
    main_print(
        f"  Total training parameters per FSDP shard = {sum(p.numel() for p in transformer.parameters() if p.requires_grad) / 1e9} B"
    )
    # print dtype
    main_print(f"  Master weight dtype: {transformer.parameters().__next__().dtype}")

    progress_bar = tqdm(
        range(0, 100000),
        initial=init_steps,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=local_rank > 0,
    )

    step_times = deque(maxlen=100)
    stop_training = False
    completed_steps = init_steps
    if resume_rank_state is not None:
        _restore_wan_rng_state(resume_rank_state["rng_state"], device)
        del resume_rank_state
        main_print(f"--> restored per-rank Wan RNG state at step {completed_steps}")

    # The number of epochs 1 is a random value; you can also set the number of epochs to be two.
    for epoch in range(resume_epoch, 1):
        if isinstance(sampler, DistributedSampler):
            sampler.set_epoch(epoch)  # Crucial for distributed shuffling per epoch
        elif hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        for relative_step, (prompt_embeds, negative_prompt_embeds, caption) in enumerate(
            train_dataloader
        ):
            if resume_is_full_state and epoch == resume_epoch:
                step = resume_dataloader_step + relative_step
            else:
                step = relative_step
            if not resume_is_full_state and step < init_steps:
                continue
            runtime_max_train_steps = _sync_runtime_max_train_steps(
                args,
                device,
                rank,
            )
            if runtime_max_train_steps is not None and completed_steps >= runtime_max_train_steps:
                stop_training = True
                break
            prompt_embeds = prompt_embeds.to(device)
            negative_prompt_embeds = negative_prompt_embeds.to(device)
            start_time = time.time()
            loss, grad_norm = train_one_step(
                args,
                device,
                transformer,
                vae,
                reward_model,
                processor,
                optimizer,
                lr_scheduler,
                prompt_embeds,
                negative_prompt_embeds,
                caption,
                noise_scheduler,
                args.max_grad_norm,
                preprocess_val,
            )
            completed_steps += 1
            step_time = time.time() - start_time
            step_times.append(step_time)
            avg_step_time = sum(step_times) / len(step_times)
            progress_bar.set_postfix(
                {
                    "loss": f"{loss:.4f}",
                    "step_time": f"{step_time:.2f}s",
                    "grad_norm": grad_norm,
                }
            )
            progress_bar.update(1)
            if rank <= 0:
                wandb.log(
                    {
                        "train_loss": loss,
                        "learning_rate": lr_scheduler.get_last_lr()[0],
                        "step_time": step_time,
                        "avg_step_time": avg_step_time,
                        "grad_norm": grad_norm,
                    },
                    step=completed_steps,
                )
            if args.checkpointing_steps > 0 and completed_steps % args.checkpointing_steps == 0:
                if args.checkpoint_full_state:
                    save_wan_full_training_state(
                        transformer,
                        optimizer,
                        lr_scheduler,
                        args,
                        rank,
                        completed_steps,
                        epoch,
                        step + 1,
                        device,
                    )
                else:
                    save_wan_model_weights(
                        transformer,
                        args,
                        rank,
                        completed_steps,
                    )
        if stop_training:
            break

    if get_sequence_parallel_state():
        destroy_sequence_parallel_group()
    if runtime.WAN_GENERATION_GROUP is not None:
        runtime.WAN_GENERATION_GROUP.close()
        runtime.WAN_GENERATION_GROUP = None
    if dist.is_initialized():
        dist.destroy_process_group()
