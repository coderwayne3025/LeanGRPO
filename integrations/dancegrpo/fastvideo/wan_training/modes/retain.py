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

from ..fsdp import (
    _clear_transformer_grads,
    _wait_fsdp2_pending_reduce_scatter_wan,
)
from ..runtime import (
    _wan_generation_broadcast,
    _wan_generation_gather,
    _wan_generation_runtime,
    _wan_global_group_mean,
)
from ..sampling import (
    _compute_wan_distributed_prompt_advantage,
    _rollout_wan_deferred_sample,
    _wan_latent_spec,
)
from .common import _wan_deferred_ppo_loss


def train_one_step_wan_deferred_backward(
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
        raise ValueError("distributed_deferred_backward requires torch.distributed")
    rank = dist.get_rank()
    generation_topology = _wan_generation_runtime().topology
    if args.wan_fsdp_impl != "fsdp2":
        raise ValueError("distributed_deferred_backward requires --wan_fsdp_impl fsdp2")
    local_generation_batch = int(args.wan_generations_per_rank)
    expected_num_generations = generation_topology.expected_num_generations(local_generation_batch)
    if args.num_generations != expected_num_generations:
        raise ValueError(
            "Wan distributed deferred mode expects --num_generations to equal "
            "generation_group_size * wan_generations_per_rank. Got "
            f"num_generations={args.num_generations}, "
            f"generation_group_size={generation_topology.group_size}, "
            f"wan_generations_per_rank={local_generation_batch}."
        )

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
    pending_accumulation_prompts = 0
    accumulation_target = 0
    optimizer.zero_grad(set_to_none=True)
    _clear_transformer_grads(transformer)

    latent_spec = _wan_latent_spec(args, transformer, vae)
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
    prompt_reward_means = []

    for prompt_index in range(prompt_groups):
        if pending_accumulation_prompts == 0:
            accumulation_target = min(
                int(args.gradient_accumulation_steps),
                prompt_groups - prompt_index,
            )
        if rank == 0:
            print(
                f"wan_deferred prompt {prompt_index + 1}/{prompt_groups} "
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
        rollout = _rollout_wan_deferred_sample(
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
        )

        local_reward = rollout["reward"].to(torch.float32)
        gathered_reward = _wan_generation_gather(local_reward.detach())
        prompt_reward_mean = _wan_global_group_mean(gathered_reward.mean(), device)
        if rank == 0:
            print("wan_deferred gathered_reward", gathered_reward)
            prompt_reward_means.append(prompt_reward_mean)
            reward_log_path = os.path.join(args.output_dir, "reward.txt")
            with open(reward_log_path, "a") as f:
                f.write(f"{prompt_reward_mean}\n")
        advantage = _compute_wan_distributed_prompt_advantage(local_reward, gathered_reward)
        advantage = torch.clamp(
            advantage,
            -args.adv_clip_max,
            args.adv_clip_max,
        ).detach()

        retained_log_probs = rollout["retained_log_probs"]
        old_log_probs = rollout["old_log_probs"]
        train_timesteps = len(rollout["selected_order"])
        if args.wan_deferred_backward_order == "reverse":
            backward_order = sorted(retained_log_probs, reverse=True)
        else:
            backward_order = list(rollout["selected_order"])
        use_fsdp_multi_backward = (
            args.wan_deferred_fsdp_multi_backward
            and hasattr(transformer, "set_is_last_backward")
            and local_generation_batch == 1
        )
        if use_fsdp_multi_backward and args.wan_deferred_backward_order != "reverse":
            raise ValueError(
                "Wan FSDP2 multi-backward requires "
                "--wan_deferred_backward_order reverse so backward prefetch "
                "follows the retained forward graph order"
            )
        normalization = accumulation_target * train_timesteps

        for backward_index, step_index in enumerate(backward_order):
            is_last_backward = backward_index == len(backward_order) - 1
            if use_fsdp_multi_backward:
                transformer.set_is_last_backward(is_last_backward)
            elif hasattr(transformer, "set_is_last_backward"):
                # A batched retained graph is finalized as a complete
                # FSDP2 transaction before the next graph starts.
                transformer.set_is_last_backward(True)
            live_log_prob = retained_log_probs.pop(int(step_index))
            old_log_prob = old_log_probs.pop(int(step_index))
            loss, log_ratio, ratio = _wan_deferred_ppo_loss(
                live_log_prob,
                old_log_prob,
                advantage,
                args.clip_range,
                normalization,
            )
            if local_generation_batch > 1:
                with torch.autograd.set_multithreading_enabled(False):
                    loss.backward()
            else:
                loss.backward()
            if (
                use_fsdp_multi_backward
                and args.wan_deferred_fsdp_boundary_wait
                and not is_last_backward
            ):
                _wait_fsdp2_pending_reduce_scatter_wan(transformer)
            avg_loss = loss.detach().clone()
            dist.all_reduce(avg_loss, op=dist.ReduceOp.AVG)
            total_loss += avg_loss.item()
            del (
                loss,
                avg_loss,
                log_ratio,
                ratio,
                live_log_prob,
                old_log_prob,
            )
        if use_fsdp_multi_backward:
            transformer.set_is_last_backward(True)

        if retained_log_probs or old_log_probs:
            raise RuntimeError("Wan deferred backward did not consume every graph")
        pending_accumulation_prompts += 1
        del rollout, advantage, local_reward, gathered_reward
        gc.collect()

        should_step = (
            pending_accumulation_prompts >= accumulation_target or prompt_index == prompt_groups - 1
        )
        if should_step:
            if hasattr(transformer, "clip_grad_norm_"):
                grad_norm = transformer.clip_grad_norm_(max_grad_norm)
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    transformer.parameters(), max_norm=max_grad_norm
                )
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            _clear_transformer_grads(transformer)
            dist.barrier()
            pending_accumulation_prompts = 0
            accumulation_target = 0

    if rank == 0 and prompt_reward_means:
        reward_step_log_path = os.path.join(args.output_dir, "reward_step.txt")
        with open(reward_step_log_path, "a") as f:
            f.write(f"{sum(prompt_reward_means) / len(prompt_reward_means)}\n")

    grad_norm_value = grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm
    return total_loss, float(grad_norm_value)
