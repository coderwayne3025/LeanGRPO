# SPDX-License-Identifier: MIT
# Derived from FlowGRPO; see integrations/flowgrpo/LICENSE.

import json
from concurrent import futures

import numpy as np
import torch

from flow_grpo.fsdp2_runtime import clear_grads

from ..checkpoint import write_step_metrics
from ..data import rank0_print
from ..modeling import (
    compute_log_prob_fsdp2,
    optimizer_step,
)
from ..policy import (
    apply_deferred_global_std,
    compute_group_advantages,
    num_train_timesteps_for_run,
)
from ..sampling import sample_one_batch
from ..utils import backward_with_autograd_policy


def run_native_epoch(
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
    device = torch.cuda.current_device()
    executor = futures.ThreadPoolExecutor(max_workers=8)
    num_train_timesteps = num_train_timesteps_for_run(config)
    accum_micro_steps = config.train.gradient_accumulation_steps * num_train_timesteps
    defer_global_std = bool(args.strict_single_update_global_std and config.sample.global_std)
    reward_chunks = []
    metric_reward_chunks = []
    max_abs_centered_reward = 0.0
    accum_batches = 0
    try:
        clear_grads(transformer)
        for batch_index in range(config.sample.num_batches_per_epoch):
            train_sampler.set_epoch(epoch * config.sample.num_batches_per_epoch + batch_index)
            prompts, prompt_metadata = next(train_iter)
            sample = sample_one_batch(
                config,
                pipeline,
                text_encoders,
                tokenizers,
                prompts,
                prompt_metadata,
                batch_index,
                device,
                reward_fn,
                executor,
            )
            rewards, _ = sample["rewards"].result()
            sample["rewards"] = {
                key: torch.as_tensor(value, device=device).float() for key, value in rewards.items()
            }
            advantages, reward_stats, gathered_rewards = compute_group_advantages(
                sample["prompt_ids"],
                sample["rewards"]["avg"],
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
            sample["advantages"] = advantages
            rank0_print(
                json.dumps(
                    {"event": "reward_stats", "batch_index": batch_index, **reward_stats},
                    sort_keys=True,
                )
            )
            del sample["rewards"]
            del sample["prompt_ids"]

            for j in range(num_train_timesteps):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    log_prob = compute_log_prob_fsdp2(
                        transformer,
                        pipeline,
                        sample,
                        j,
                        config,
                    )
                if float(config.train.beta) != 0:
                    raise NotImplementedError("FSDP2 native path currently supports beta=0")
                if defer_global_std:
                    advantages = sample["advantages"][:, j]
                else:
                    advantages = torch.clamp(
                        sample["advantages"][:, j],
                        -config.train.adv_clip_max,
                        config.train.adv_clip_max,
                    )
                ratio = torch.exp(log_prob - sample["log_probs"][:, j])
                unclipped_loss = -advantages * ratio
                clipped_loss = -advantages * torch.clamp(
                    ratio,
                    1.0 - config.train.clip_range,
                    1.0 + config.train.clip_range,
                )
                policy_loss = torch.mean(torch.maximum(unclipped_loss, clipped_loss))
                loss = policy_loss / accum_micro_steps
                backward_with_autograd_policy(loss, args)
            accum_batches += 1
            del sample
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
    finally:
        executor.shutdown(wait=True)
    return global_step
