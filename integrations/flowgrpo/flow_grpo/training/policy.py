# SPDX-License-Identifier: MIT
# Derived from FlowGRPO; see integrations/flowgrpo/LICENSE.

import json

import numpy as np
import torch
import torch.distributed as dist

from flow_grpo.fsdp2_runtime import (
    scale_current_grads,
)

from .data import gather_tensor, rank0_print


def compute_group_advantages(
    prompt_ids,
    local_rewards,
    tokenizer,
    num_train_timesteps,
    global_std,
    adv_clip_max,
    defer_global_std=False,
):
    gathered_prompt_ids = gather_tensor(prompt_ids)
    gathered_rewards = gather_tensor(local_rewards.float())
    prompts = tokenizer.batch_decode(gathered_prompt_ids.cpu().numpy(), skip_special_tokens=True)
    rewards_np = gathered_rewards.detach().cpu().numpy().astype(np.float64)
    advantages_np = np.zeros_like(rewards_np)
    if global_std and not defer_global_std:
        global_denom = np.std(rewards_np) + 1e-4
    max_abs_centered = 0.0
    for prompt in np.unique(np.array(prompts)):
        mask = np.array(prompts) == prompt
        prompt_rewards = rewards_np[mask]
        mean = np.mean(prompt_rewards)
        centered = prompt_rewards - mean
        max_abs_centered = max(
            max_abs_centered,
            float(np.max(np.abs(centered))) if centered.size else 0.0,
        )
        if global_std and defer_global_std:
            advantages_np[mask] = centered
        else:
            std = global_denom if global_std else np.std(prompt_rewards) + 1e-4
            advantages_np[mask] = centered / std
    advantages = torch.as_tensor(advantages_np, device=local_rewards.device, dtype=torch.float32)
    local_count = local_rewards.shape[0]
    local_adv = advantages.reshape(dist.get_world_size(), local_count)[dist.get_rank()]
    if not defer_global_std:
        local_adv = torch.clamp(local_adv, -adv_clip_max, adv_clip_max)
    return (
        local_adv.unsqueeze(1).repeat(1, num_train_timesteps),
        {
            "reward_mean": float(rewards_np.mean()),
            "reward_std": float(rewards_np.std()),
            "unique_prompts": int(len(set(prompts))),
            "max_abs_centered_reward": max_abs_centered,
        },
        rewards_np,
    )


def num_train_timesteps_for_run(config):
    count = int(config.sample.num_steps * config.train.timestep_fraction)
    if count <= 0 or count > config.sample.num_steps:
        raise ValueError(
            f"Invalid train timestep count {count} for {config.sample.num_steps} rollout steps"
        )
    return int(count)


def apply_deferred_global_std(
    transformer,
    reward_chunks,
    max_abs_centered_reward,
    adv_clip_max,
):
    if not reward_chunks:
        raise RuntimeError("No rewards were collected for deferred global-std scaling")
    rewards = np.concatenate(reward_chunks).astype(np.float64, copy=False)
    denominator = float(np.std(rewards) + 1e-4)
    max_normalized_advantage = float(max_abs_centered_reward / denominator)
    if max_normalized_advantage > float(adv_clip_max) + 1e-6:
        raise RuntimeError(
            "Deferred global-std scaling cannot apply per-sample advantage clipping "
            f"retroactively: max |advantage|={max_normalized_advantage:.6f}, "
            f"clip={float(adv_clip_max):.6f}"
        )
    grad_tensors, grad_elements = scale_current_grads(
        transformer,
        1.0 / denominator,
    )
    rank0_print(
        json.dumps(
            {
                "event": "deferred_global_std_applied",
                "reward_count": int(rewards.size),
                "reward_std": float(np.std(rewards)),
                "denominator": denominator,
                "max_normalized_advantage": max_normalized_advantage,
                "grad_tensors": grad_tensors,
                "grad_elements": grad_elements,
            },
            sort_keys=True,
        )
    )
