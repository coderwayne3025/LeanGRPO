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
import os

import torch
import torch.distributed as dist
from diffusers.models.transformers.transformer_wan import WanTransformerBlock

from fastvideo.leangrpo_runtime.grad_sample import (
    LinearAndRMSNormGradSampleCollector,
    _dtype_from_arg,
)

from ..fsdp import (
    _add_current_grads_to_accumulator,
    _clear_transformer_grads,
    _flush_fsdp2_gradient_sync_manual_wan,
    _install_accumulated_grads,
    _scale_wan_current_grads,
)
from ..runtime import (
    _wan_generation_broadcast,
    _wan_generation_gather,
    _wan_generation_runtime,
    _wan_global_group_mean,
)
from ..sampling import (
    _compute_wan_distributed_prompt_advantage,
    _rollout_wan_hook_sample,
    _wan_latent_spec,
)


def train_one_step_wan_reweight(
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
):
    if not dist.is_initialized():
        raise ValueError(f"{args.wan_hook_mode} requires torch.distributed")
    rank = dist.get_rank()
    generation_topology = _wan_generation_runtime().topology
    local_generation_batch = int(args.wan_generations_per_rank)
    expected_num_generations = generation_topology.expected_num_generations(local_generation_batch)
    if args.num_generations != expected_num_generations:
        raise ValueError(
            "Wan distributed prompt-group mode expects --num_generations to equal "
            "generation_group_size * wan_generations_per_rank. Got "
            f"num_generations={args.num_generations}, "
            f"generation_group_size={generation_topology.group_size}, "
            f"wan_generations_per_rank={local_generation_batch}."
        )
    collector = None
    if local_generation_batch > 1:
        if not args.use_lora:
            raise NotImplementedError("Physical B>1 Reweight is supported only for LoRA training")
        collector = LinearAndRMSNormGradSampleCollector(
            transformer,
            local_generation_batch,
            args.wan_hook_storage_mode,
            _dtype_from_arg(args.wan_grad_sample_dtype),
            checkpointed_module_classes=(WanTransformerBlock,),
            clear_checkpointed_activations=bool(args.gradient_checkpointing),
            skip_checkpointed_first_forward=bool(args.gradient_checkpointing),
            accumulate_grad_samples=True,
            capture_mode="lora",
            batch_multiplier=2 if args.cfg_infer > 1 else 1,
        )
        uncovered = collector.uncovered_stats()
        if uncovered["uncovered_param_tensors"]:
            collector.close()
            raise RuntimeError(f"Wan LoRA B>1 grad-sample coverage is incomplete: {uncovered}")

    if isinstance(caption, str):
        caption = [caption]
    elif isinstance(caption, tuple):
        caption = list(caption)
    elif not isinstance(caption, list):
        raise ValueError(f"Unsupported caption type: {type(caption)}")

    prompt_groups = int(encoder_hidden_states.shape[0])
    if prompt_groups != len(caption):
        raise ValueError(
            f"prompt/caption batch mismatch: {prompt_groups} prompt embeddings vs {len(caption)} captions"
        )

    total_loss = 0.0
    grad_norm = torch.tensor(0.0, device=device)
    optimizer.zero_grad()
    _clear_transformer_grads(transformer)

    latent_spec = _wan_latent_spec(args, transformer, vae)

    accumulated_grads = None
    pending_accumulation_prompts = 0
    accumulation_target = 0
    prompt_reward_means = []
    shared_initial_latents = None
    if args.init_same_noise:
        shared_initial_latents = torch.randn(
            (
                1,
                latent_spec.in_channels,
                latent_spec.latent_t,
                latent_spec.latent_h,
                latent_spec.latent_w,
            ),
            device=device,
            dtype=torch.bfloat16,
        )
        _wan_generation_broadcast(shared_initial_latents)
    for prompt_index in range(prompt_groups):
        if pending_accumulation_prompts == 0:
            accumulation_target = min(
                int(args.gradient_accumulation_steps),
                prompt_groups - prompt_index,
            )
        if dist.get_rank() == 0:
            print(
                f"wan_hook_dist prompt {prompt_index + 1}/{prompt_groups} "
                f"num_generations={args.num_generations} "
                f"generations_per_rank={local_generation_batch}"
            )
        if shared_initial_latents is None:
            initial_latents = torch.randn(
                (
                    local_generation_batch,
                    latent_spec.in_channels,
                    latent_spec.latent_t,
                    latent_spec.latent_h,
                    latent_spec.latent_w,
                ),
                device=device,
                dtype=torch.bfloat16,
            )
        else:
            initial_latents = shared_initial_latents.expand(
                local_generation_batch, -1, -1, -1, -1
            ).clone()
        rollout = _rollout_wan_hook_sample(
            args,
            device,
            transformer,
            vae,
            reward_model,
            tokenizer,
            preprocess_val,
            encoder_hidden_states[prompt_index : prompt_index + 1].expand(
                local_generation_batch, -1, -1
            ),
            negative_prompt_embeds[prompt_index : prompt_index + 1].expand(
                local_generation_batch, -1, -1
            ),
            [caption[prompt_index]] * local_generation_batch,
            initial_latents,
            prompt_index,
            gradient_accumulation_target=accumulation_target,
            collector=collector,
        )
        if collector is not None:
            collector.assert_capture_complete()
        local_reward = rollout["reward"].to(torch.float32)
        gathered_reward = _wan_generation_gather(local_reward.detach())
        prompt_reward_mean = _wan_global_group_mean(gathered_reward.mean(), device)
        if dist.get_rank() == 0:
            print("wan_hook_dist gathered_reward", gathered_reward)
            prompt_reward_means.append(prompt_reward_mean)
            reward_log_path = os.path.join(args.output_dir, "reward.txt")
            with open(reward_log_path, "a") as f:
                f.write(f"{prompt_reward_mean}\n")

        advantages = _compute_wan_distributed_prompt_advantage(local_reward, gathered_reward)
        advantages = torch.clamp(
            advantages,
            -args.adv_clip_max,
            args.adv_clip_max,
        )

        if collector is None:
            _scale_wan_current_grads(
                transformer,
                advantages.detach().mean(),
                fsdp_impl=args.wan_fsdp_impl,
            )
        else:
            synth_stats = collector.synthesize_weighted_grad_into_fsdp(
                transformer,
                advantages.detach(),
                device,
                drop_grad_sample=True,
                synthesis_mode=(
                    "cpu_pinned" if args.wan_hook_storage_mode == "hook_grad_sample_cpu" else "gpu"
                ),
                max_inflight_pinned_bytes=int(args.wan_max_inflight_pinned_mib * 1024**2),
                progress_rank=rank,
                progress_interval=0,
            )
            if synth_stats["missing_fsdp_params"]:
                raise RuntimeError(
                    f"Wan LoRA grad-sample synthesis missed FSDP parameters: {synth_stats}"
                )

        _flush_fsdp2_gradient_sync_manual_wan(transformer, "wan_hook_dist")

        accumulated_grads, _, _ = _add_current_grads_to_accumulator(transformer, accumulated_grads)

        total_loss += float((rollout["dummy_loss"] * advantages.detach().mean()).detach())
        pending_accumulation_prompts += 1
        rollout.clear()
        torch.cuda.empty_cache()
        gc.collect()

        should_step = (
            pending_accumulation_prompts >= accumulation_target or prompt_index == prompt_groups - 1
        )
        if should_step:
            _install_accumulated_grads(
                transformer,
                accumulated_grads,
            )
            if hasattr(transformer, "clip_grad_norm_"):
                grad_norm = transformer.clip_grad_norm_(max_grad_norm)
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    transformer.parameters(), max_norm=max_grad_norm
                )
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            _clear_transformer_grads(transformer)
            if dist.is_initialized():
                dist.barrier()
            accumulated_grads = None
            pending_accumulation_prompts = 0
            accumulation_target = 0

    if rank == 0 and prompt_reward_means:
        reward_step_log_path = os.path.join(args.output_dir, "reward_step.txt")
        with open(reward_step_log_path, "a") as f:
            f.write(f"{sum(prompt_reward_means) / len(prompt_reward_means)}\n")

    if collector is not None:
        collector.close()
    return total_loss, float(grad_norm)
