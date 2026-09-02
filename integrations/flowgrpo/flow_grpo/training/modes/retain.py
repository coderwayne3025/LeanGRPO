# SPDX-License-Identifier: MIT
# Derived from FlowGRPO; see integrations/flowgrpo/LICENSE.

import json

import numpy as np
import torch

from flow_grpo.fsdp2_runtime import (
    clear_grads,
    wait_fsdp2_pending_reduce_scatter,
)

from ..checkpoint import write_step_metrics
from ..data import compute_text_embeddings, rank0_print
from ..modeling import (
    optimizer_step,
)
from ..policy import (
    apply_deferred_global_std,
    compute_group_advantages,
    num_train_timesteps_for_run,
)
from ..rollouts import rollout_defer_batch
from ..utils import backward_with_autograd_policy


def run_retain_epoch(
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
):
    if float(config.train.beta) != 0:
        raise NotImplementedError("Defer mode currently supports beta=0")

    device = torch.cuda.current_device()
    num_train_timesteps = num_train_timesteps_for_run(config)
    accum_micro_steps = config.train.gradient_accumulation_steps * num_train_timesteps
    defer_global_std = bool(args.strict_single_update_global_std and config.sample.global_std)
    reward_chunks = []
    metric_reward_chunks = []
    max_abs_centered_reward = 0.0
    accum_batches = 0
    clear_grads(transformer)

    for batch_index in range(config.sample.num_batches_per_epoch):
        train_sampler.set_epoch(epoch * config.sample.num_batches_per_epoch + batch_index)
        prompts, prompt_metadata = next(train_iter)
        prompt_embeds, pooled_prompt_embeds = compute_text_embeddings(
            prompts,
            text_encoders,
            tokenizers,
            max_sequence_length=128,
            device=device,
            offload_text_encoders=args.offload_text_encoders_after_encode,
        )
        prompt_ids = tokenizers[0](
            prompts,
            padding="max_length",
            max_length=256,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(device)

        rollout = rollout_defer_batch(
            config,
            args,
            pipeline,
            transformer,
            prompt_embeds,
            pooled_prompt_embeds,
            prompts,
            prompt_metadata,
            reward_fn,
            batch_index=batch_index,
        )
        retained_log_probs = rollout["retained_log_probs"]
        old_log_probs = rollout["old_log_probs"]
        if len(retained_log_probs) != num_train_timesteps:
            raise RuntimeError(
                "Defer rollout retained "
                f"{len(retained_log_probs)} graphs, expected "
                f"{num_train_timesteps}"
            )

        rewards = rollout["rewards"]
        advantages, reward_stats, gathered_rewards = compute_group_advantages(
            prompt_ids,
            rewards["avg"],
            pipeline.tokenizer,
            num_train_timesteps,
            bool(config.sample.global_std),
            float(config.train.adv_clip_max),
            defer_global_std=defer_global_std,
        )
        metric_reward_chunks.append(gathered_rewards)
        if defer_global_std:
            reward_chunks.append(gathered_rewards)
            max_abs_centered_reward = max(
                max_abs_centered_reward,
                float(reward_stats["max_abs_centered_reward"]),
            )
        rank0_print(
            json.dumps(
                {
                    "event": "defer_reward_stats",
                    "batch_index": batch_index,
                    **reward_stats,
                },
                sort_keys=True,
            )
        )

        use_fsdp_multi_backward = (
            hasattr(transformer, "set_is_last_backward")
            and int(config.sample.train_batch_size) == 1
        )
        try:
            while retained_log_probs:
                timestep_position = num_train_timesteps - len(retained_log_probs)
                live_log_prob = retained_log_probs.pop(0)
                old_log_prob = old_log_probs.pop(0)
                is_last_backward = not retained_log_probs
                if use_fsdp_multi_backward:
                    transformer.set_is_last_backward(is_last_backward)
                elif hasattr(transformer, "set_is_last_backward"):
                    # Batched retained graphs are finalized as independent FSDP2
                    # backward transactions. CUDA and NCCL work remain asynchronous.
                    transformer.set_is_last_backward(True)

                if defer_global_std:
                    advantage = advantages[:, timestep_position]
                else:
                    advantage = torch.clamp(
                        advantages[:, timestep_position],
                        -config.train.adv_clip_max,
                        config.train.adv_clip_max,
                    )
                ratio = torch.exp(live_log_prob - old_log_prob)
                unclipped_loss = -advantage * ratio
                clipped_loss = -advantage * torch.clamp(
                    ratio,
                    1.0 - config.train.clip_range,
                    1.0 + config.train.clip_range,
                )
                policy_loss = torch.mean(torch.maximum(unclipped_loss, clipped_loss))
                loss = policy_loss / accum_micro_steps
                backward_with_autograd_policy(
                    loss,
                    args,
                    force_single_thread=(int(config.sample.train_batch_size) > 1),
                )
                if use_fsdp_multi_backward and not is_last_backward:
                    wait_fsdp2_pending_reduce_scatter(transformer)
                del (
                    advantage,
                    clipped_loss,
                    live_log_prob,
                    loss,
                    old_log_prob,
                    policy_loss,
                    ratio,
                    unclipped_loss,
                )
        finally:
            if use_fsdp_multi_backward:
                transformer.set_is_last_backward(True)

        del advantages, old_log_probs, prompt_ids, rewards, rollout
        accum_batches += 1
        if accum_batches == config.train.gradient_accumulation_steps:
            if defer_global_std:
                apply_deferred_global_std(
                    transformer,
                    reward_chunks,
                    max_abs_centered_reward,
                    config.train.adv_clip_max,
                )
                reward_chunks = []
                max_abs_centered_reward = 0.0
            optimizer_step(
                transformer,
                optimizer,
                ema,
                trainable_params,
                global_step,
                config,
            )
            global_step += 1
            write_step_metrics(
                args.metrics_file,
                args.mode,
                epoch,
                global_step,
                np.concatenate(metric_reward_chunks),
            )
            metric_reward_chunks = []
            accum_batches = 0
    if accum_batches:
        if defer_global_std:
            apply_deferred_global_std(
                transformer,
                reward_chunks,
                max_abs_centered_reward,
                config.train.adv_clip_max,
            )
        optimizer_step(
            transformer,
            optimizer,
            ema,
            trainable_params,
            global_step,
            config,
        )
        global_step += 1
        write_step_metrics(
            args.metrics_file,
            args.mode,
            epoch,
            global_step,
            np.concatenate(metric_reward_chunks),
        )
        metric_reward_chunks = []
    return global_step
