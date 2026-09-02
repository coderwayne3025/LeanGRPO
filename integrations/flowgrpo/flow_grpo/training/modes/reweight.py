# SPDX-License-Identifier: MIT
# Derived from FlowGRPO; see integrations/flowgrpo/LICENSE.

import json

import numpy as np
import torch

from flow_grpo.fsdp2_runtime import (
    LinearAndRMSNormGradSampleCollector,
    add_current_sharded_grads_to_accumulator,
    clear_grads,
    dtype_from_arg,
    flush_fsdp2_gradient_sync_manual,
    install_accumulated_grads,
    scale_current_grads,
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
from ..rollouts import rollout_hook_batch, rollout_hook_batch_grad_scale


def run_reweight_epoch(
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
):
    if float(config.train.beta) != 0:
        raise NotImplementedError("Reweight currently supports beta=0")
    device = torch.cuda.current_device()
    num_train_timesteps = num_train_timesteps_for_run(config)
    defer_global_std = bool(args.strict_single_update_global_std and config.sample.global_std)
    if not config.use_lora and config.sample.train_batch_size != 1:
        raise NotImplementedError("Full-parameter Reweight requires train_batch_size=1")
    collector = None
    if config.use_lora:
        collector = LinearAndRMSNormGradSampleCollector(
            transformer,
            config.sample.train_batch_size,
            args.reweight_storage,
            dtype_from_arg(args.grad_sample_dtype),
            checkpointed_module_classes=no_split_modules,
            clear_checkpointed_activations=bool(args.gradient_checkpointing),
            skip_checkpointed_first_forward=bool(args.gradient_checkpointing),
            accumulate_grad_samples=True,
            capture_mode="lora",
        )
        rank0_print(
            json.dumps(
                {
                    "event": "reweight_collector_registered",
                    "capture_mode": "lora",
                    "exact_hook_ppo": False,
                    **collector.uncovered_stats(),
                    **collector.stats,
                },
                sort_keys=True,
            )
        )
    else:
        rank0_print(
            json.dumps(
                {
                    "event": "reweight_collector_registered",
                    "capture_mode": "full_grad_scale",
                    "train_batch_size": config.sample.train_batch_size,
                },
                sort_keys=True,
            )
        )
    accumulated_grads = None
    accum_batches = 0
    reward_chunks = []
    metric_reward_chunks = []
    max_abs_centered_reward = 0.0
    accum_micro_steps = config.train.gradient_accumulation_steps * num_train_timesteps
    try:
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
            if collector is not None:
                rewards = rollout_hook_batch(
                    config,
                    args,
                    pipeline,
                    transformer,
                    collector,
                    prompt_embeds,
                    pooled_prompt_embeds,
                    prompts,
                    prompt_metadata,
                    reward_fn,
                    batch_index=batch_index,
                )
            else:
                rewards = rollout_hook_batch_grad_scale(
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
            if collector is not None:
                collector.assert_capture_complete()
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
                    {"event": "hook_reward_stats", "batch_index": batch_index, **reward_stats},
                    sort_keys=True,
                )
            )
            advantage_scale = advantages[:, 0] / (
                config.sample.train_batch_size * accum_micro_steps
            )
            if collector is not None:
                synth_stats = collector.synthesize_weighted_grad_into_fsdp(
                    transformer,
                    advantage_scale,
                    device,
                    drop_grad_sample=True,
                    synthesis_mode="cpu_pinned",
                    max_inflight_pinned_bytes=int(args.max_inflight_pinned_mib * 1024**2),
                )
                rank0_print(
                    json.dumps(
                        {"event": "hook_synthesis", "batch_index": batch_index, **synth_stats},
                        sort_keys=True,
                    )
                )
            else:
                grad_tensors, grad_elements = scale_current_grads(
                    transformer, float(advantage_scale[0].item())
                )
                rank0_print(
                    json.dumps(
                        {
                            "event": "hook_grad_scale",
                            "batch_index": batch_index,
                            "grad_tensors": grad_tensors,
                            "grad_elements": grad_elements,
                            "scale": float(advantage_scale[0].item()),
                        },
                        sort_keys=True,
                    )
                )
            flush_fsdp2_gradient_sync_manual(transformer)
            accumulated_grads, grad_tensors, grad_elements = (
                add_current_sharded_grads_to_accumulator(
                    transformer,
                    accumulated_grads,
                )
            )
            rank0_print(
                json.dumps(
                    {
                        "event": "hook_accumulator",
                        "batch_index": batch_index,
                        "grad_tensors": grad_tensors,
                        "grad_elements": grad_elements,
                    },
                    sort_keys=True,
                )
            )
            accum_batches += 1
            if accum_batches == config.train.gradient_accumulation_steps:
                install_accumulated_grads(transformer, accumulated_grads)
                accumulated_grads = None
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
            install_accumulated_grads(transformer, accumulated_grads)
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
        if collector is not None:
            collector.close()
    return global_step
