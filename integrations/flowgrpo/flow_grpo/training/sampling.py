# SPDX-License-Identifier: MIT
# Derived from FlowGRPO; see integrations/flowgrpo/LICENSE.

import json
import time

import torch

from flow_grpo.diffusers_patch.flux_pipeline_with_logprob_fast import (
    pipeline_with_logprob,
)

from .data import compute_text_embeddings, make_rollout_generator, rank0_print
from .policy import num_train_timesteps_for_run


def sample_one_batch(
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
):
    prompt_embeds, pooled_prompt_embeds = compute_text_embeddings(
        prompts,
        text_encoders,
        tokenizers,
        max_sequence_length=128,
        device=device,
    )
    prompt_ids = tokenizers[0](
        prompts,
        padding="max_length",
        max_length=256,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(device)
    generator = make_rollout_generator(
        config,
        prompts,
        device,
    )
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sde_start, sde_end, _, _ = choose_flowgrpo_windows(
                config.sample.num_steps,
                config,
                event_name="native_sde_window",
                batch_index=batch_index,
            )
            sde_window = (sde_start, sde_end)
            images, latents, image_ids, text_ids, log_probs, timesteps = pipeline_with_logprob(
                pipeline,
                prompt_embeds=prompt_embeds,
                pooled_prompt_embeds=pooled_prompt_embeds,
                num_inference_steps=config.sample.num_steps,
                guidance_scale=config.sample.guidance_scale,
                output_type="pt",
                height=config.resolution,
                width=config.resolution,
                noise_level=config.sample.noise_level,
                generator=generator,
                sde_window=sde_window,
                sde_type=config.sample.sde_type,
                sde_generator=generator,
            )
    latents = torch.stack(latents, dim=1)
    log_probs = torch.stack(log_probs, dim=1)
    timesteps = torch.stack(timesteps).unsqueeze(0).repeat(config.sample.train_batch_size, 1)
    reward_future = executor.submit(reward_fn, images, prompts, prompt_metadata, only_strict=True)
    time.sleep(0)
    return {
        "prompt_ids": prompt_ids,
        "prompt_embeds": prompt_embeds,
        "pooled_prompt_embeds": pooled_prompt_embeds,
        "image_ids": image_ids.unsqueeze(0).repeat(len(prompt_ids), 1, 1),
        "timesteps": timesteps,
        "latents": latents[:, :-1],
        "next_latents": latents[:, 1:],
        "log_probs": log_probs,
        "rewards": reward_future,
    }


def choose_flowgrpo_windows(
    num_timesteps,
    config,
    event_name=None,
    batch_index=None,
):
    sde_start, sde_end = 0, int(num_timesteps)
    train_start = 0
    train_end = num_train_timesteps_for_run(config)
    if event_name is not None:
        payload = {
            "event": event_name,
            "sde_start": sde_start,
            "sde_end": sde_end,
            "train_start": train_start,
            "train_end": train_end,
        }
        if batch_index is not None:
            payload["batch_index"] = int(batch_index)
        rank0_print(json.dumps(payload, sort_keys=True))
    return sde_start, sde_end, train_start, train_end
