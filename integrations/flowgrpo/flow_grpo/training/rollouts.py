# SPDX-License-Identifier: MIT
# Derived from FlowGRPO; see integrations/flowgrpo/LICENSE.

import numpy as np
import torch
from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import (
    retrieve_timesteps,
)

from flow_grpo.diffusers_patch.flow_sde_with_logprob import sde_step_with_logprob
from flow_grpo.diffusers_patch.flux_pipeline_with_logprob_fast import (
    calculate_shift,
)
from flow_grpo.fsdp2_runtime import (
    clear_grads,
    fsdp2_no_sync_context,
)

from .data import make_rollout_generator
from .sampling import choose_flowgrpo_windows
from .utils import backward_with_autograd_policy, unwrap_config


def rollout_hook_batch(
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
    batch_index=None,
):
    device = torch.cuda.current_device()
    latent_device = torch.device("cuda", device)
    batch_size = prompt_embeds.shape[0]
    height = config.resolution
    width = config.resolution
    num_channels_latents = unwrap_config(transformer).in_channels // 4
    generator = make_rollout_generator(
        config,
        prompts,
        latent_device,
    )
    latents, latent_image_ids = pipeline.prepare_latents(
        batch_size,
        num_channels_latents,
        height,
        width,
        prompt_embeds.dtype,
        latent_device,
        generator,
        None,
    )
    sigmas = np.linspace(1.0, 1 / config.sample.num_steps, config.sample.num_steps)
    if (
        hasattr(pipeline.scheduler.config, "use_flow_sigmas")
        and pipeline.scheduler.config.use_flow_sigmas
    ):
        sigmas = None
    image_seq_len = latents.shape[1]
    mu = calculate_shift(
        image_seq_len,
        pipeline.scheduler.config.get("base_image_seq_len", 256),
        pipeline.scheduler.config.get("max_image_seq_len", 4096),
        pipeline.scheduler.config.get("base_shift", 0.5),
        pipeline.scheduler.config.get("max_shift", 1.15),
    )
    timesteps, _ = retrieve_timesteps(
        pipeline.scheduler,
        config.sample.num_steps,
        device,
        sigmas=sigmas,
        mu=mu,
    )
    pipeline.scheduler.sigmas = pipeline.scheduler.sigmas.to(device=device)
    sde_start, sde_end, train_start, train_end = choose_flowgrpo_windows(
        len(timesteps),
        config,
        event_name="hook_sde_window",
        batch_index=batch_index,
    )
    if unwrap_config(transformer).guidance_embeds:
        guidance = torch.full([1], config.sample.guidance_scale, device=device, dtype=torch.float32)
        guidance = guidance.expand(batch_size)
    else:
        guidance = None
    text_ids = torch.zeros(prompt_embeds.shape[1], 3, device=device, dtype=prompt_embeds.dtype)
    collector.grad_samples.clear()
    collector.set_enabled(False)
    pipeline.scheduler.set_begin_index(0)
    with fsdp2_no_sync_context(transformer, enabled=True):
        for i, t in enumerate(timesteps):
            selected = i >= train_start and i < train_end
            stochastic = i >= sde_start and i < sde_end
            cur_noise_level = config.sample.noise_level if stochastic else 0
            collector.set_enabled(selected)
            context = torch.enable_grad() if selected else torch.no_grad()
            with context:
                latents_in = latents.detach().requires_grad_(True) if selected else latents
                timestep = t.expand(batch_size).to(latents.dtype)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    noise_pred = transformer(
                        hidden_states=latents_in,
                        timestep=timestep / 1000,
                        guidance=guidance,
                        pooled_projections=pooled_prompt_embeds,
                        encoder_hidden_states=prompt_embeds,
                        txt_ids=text_ids,
                        img_ids=latent_image_ids,
                        return_dict=False,
                    )[0]
                if selected:
                    collector.clear_checkpointed_forward_activations()
                latents_next, log_prob, _, _ = sde_step_with_logprob(
                    pipeline.scheduler,
                    noise_pred.float(),
                    t.unsqueeze(0).repeat(batch_size),
                    latents_in.float(),
                    noise_level=cur_noise_level,
                    sde_type=config.sample.sde_type,
                    generator=generator,
                )
                quantized_next_latents = latents_next.detach().to(
                    device=prompt_embeds.device,
                    dtype=prompt_embeds.dtype,
                )
                if selected:
                    # Native recompute differentiates the fixed action after
                    # rollout stores it in the model input dtype.
                    _, live_log_prob, _, _ = sde_step_with_logprob(
                        pipeline.scheduler,
                        noise_pred.float(),
                        t.unsqueeze(0).repeat(batch_size),
                        latents_in.float(),
                        prev_sample=quantized_next_latents.float(),
                        noise_level=cur_noise_level,
                        sde_type=config.sample.sde_type,
                    )
                    backward_with_autograd_policy(
                        -live_log_prob.sum(),
                        args,
                    )
                    clear_grads(transformer)
            latents = quantized_next_latents
    collector.set_enabled(False)
    with torch.no_grad():
        latents = pipeline._unpack_latents(latents, height, width, pipeline.vae_scale_factor)
        latents = (latents / pipeline.vae.config.scaling_factor) + pipeline.vae.config.shift_factor
        latents = latents.to(dtype=pipeline.vae.dtype)
        image = pipeline.vae.decode(latents, return_dict=False)[0]
        images = pipeline.image_processor.postprocess(image, output_type="pt")
    rewards, _ = reward_fn(images, prompts, prompt_metadata, only_strict=True)
    rewards = {key: torch.as_tensor(value, device=device).float() for key, value in rewards.items()}
    return rewards


def rollout_hook_batch_grad_scale(
    config,
    args,
    pipeline,
    transformer,
    prompt_embeds,
    pooled_prompt_embeds,
    prompts,
    prompt_metadata,
    reward_fn,
    batch_index=None,
):
    device = torch.cuda.current_device()
    latent_device = torch.device("cuda", device)
    batch_size = prompt_embeds.shape[0]
    height = config.resolution
    width = config.resolution
    num_channels_latents = unwrap_config(transformer).in_channels // 4
    generator = make_rollout_generator(
        config,
        prompts,
        latent_device,
    )
    latents, latent_image_ids = pipeline.prepare_latents(
        batch_size,
        num_channels_latents,
        height,
        width,
        prompt_embeds.dtype,
        latent_device,
        generator,
        None,
    )
    sigmas = np.linspace(1.0, 1 / config.sample.num_steps, config.sample.num_steps)
    if (
        hasattr(pipeline.scheduler.config, "use_flow_sigmas")
        and pipeline.scheduler.config.use_flow_sigmas
    ):
        sigmas = None
    image_seq_len = latents.shape[1]
    mu = calculate_shift(
        image_seq_len,
        pipeline.scheduler.config.get("base_image_seq_len", 256),
        pipeline.scheduler.config.get("max_image_seq_len", 4096),
        pipeline.scheduler.config.get("base_shift", 0.5),
        pipeline.scheduler.config.get("max_shift", 1.15),
    )
    timesteps, _ = retrieve_timesteps(
        pipeline.scheduler,
        config.sample.num_steps,
        device,
        sigmas=sigmas,
        mu=mu,
    )
    pipeline.scheduler.sigmas = pipeline.scheduler.sigmas.to(device=device)
    sde_start, sde_end, train_start, train_end = choose_flowgrpo_windows(
        len(timesteps),
        config,
        event_name="hook_sde_window",
        batch_index=batch_index,
    )
    if unwrap_config(transformer).guidance_embeds:
        guidance = torch.full([1], config.sample.guidance_scale, device=device, dtype=torch.float32)
        guidance = guidance.expand(batch_size)
    else:
        guidance = None
    text_ids = torch.zeros(prompt_embeds.shape[1], 3, device=device, dtype=prompt_embeds.dtype)
    pipeline.scheduler.set_begin_index(0)
    with fsdp2_no_sync_context(transformer, enabled=True):
        for i, t in enumerate(timesteps):
            selected = i >= train_start and i < train_end
            stochastic = i >= sde_start and i < sde_end
            cur_noise_level = config.sample.noise_level if stochastic else 0
            context = torch.enable_grad() if selected else torch.no_grad()
            with context:
                latents_in = latents.detach().requires_grad_(True) if selected else latents
                timestep = t.expand(batch_size).to(latents.dtype)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    noise_pred = transformer(
                        hidden_states=latents_in,
                        timestep=timestep / 1000,
                        guidance=guidance,
                        pooled_projections=pooled_prompt_embeds,
                        encoder_hidden_states=prompt_embeds,
                        txt_ids=text_ids,
                        img_ids=latent_image_ids,
                        return_dict=False,
                    )[0]
                latents_next, log_prob, _, _ = sde_step_with_logprob(
                    pipeline.scheduler,
                    noise_pred.float(),
                    t.unsqueeze(0).repeat(batch_size),
                    latents_in.float(),
                    noise_level=cur_noise_level,
                    sde_type=config.sample.sde_type,
                    generator=generator,
                )
                quantized_next_latents = latents_next.detach().to(
                    device=prompt_embeds.device,
                    dtype=prompt_embeds.dtype,
                )
                if selected:
                    _, live_log_prob, _, _ = sde_step_with_logprob(
                        pipeline.scheduler,
                        noise_pred.float(),
                        t.unsqueeze(0).repeat(batch_size),
                        latents_in.float(),
                        prev_sample=quantized_next_latents.float(),
                        noise_level=cur_noise_level,
                        sde_type=config.sample.sde_type,
                    )
                    backward_with_autograd_policy(
                        -live_log_prob.sum(),
                        args,
                    )
            latents = quantized_next_latents
    with torch.no_grad():
        latents = pipeline._unpack_latents(latents, height, width, pipeline.vae_scale_factor)
        latents = (latents / pipeline.vae.config.scaling_factor) + pipeline.vae.config.shift_factor
        latents = latents.to(dtype=pipeline.vae.dtype)
        image = pipeline.vae.decode(latents, return_dict=False)[0]
        images = pipeline.image_processor.postprocess(image, output_type="pt")
    rewards, _ = reward_fn(images, prompts, prompt_metadata, only_strict=True)
    rewards = {key: torch.as_tensor(value, device=device).float() for key, value in rewards.items()}
    return rewards


def rollout_defer_batch(
    config,
    args,
    pipeline,
    transformer,
    prompt_embeds,
    pooled_prompt_embeds,
    prompts,
    prompt_metadata,
    reward_fn,
    batch_index=None,
):
    device = torch.cuda.current_device()
    latent_device = torch.device("cuda", device)
    batch_size = prompt_embeds.shape[0]
    height = config.resolution
    width = config.resolution
    num_channels_latents = unwrap_config(transformer).in_channels // 4
    generator = make_rollout_generator(
        config,
        prompts,
        latent_device,
    )
    latents, latent_image_ids = pipeline.prepare_latents(
        batch_size,
        num_channels_latents,
        height,
        width,
        prompt_embeds.dtype,
        latent_device,
        generator,
        None,
    )
    sigmas = np.linspace(1.0, 1 / config.sample.num_steps, config.sample.num_steps)
    if (
        hasattr(pipeline.scheduler.config, "use_flow_sigmas")
        and pipeline.scheduler.config.use_flow_sigmas
    ):
        sigmas = None
    image_seq_len = latents.shape[1]
    mu = calculate_shift(
        image_seq_len,
        pipeline.scheduler.config.get("base_image_seq_len", 256),
        pipeline.scheduler.config.get("max_image_seq_len", 4096),
        pipeline.scheduler.config.get("base_shift", 0.5),
        pipeline.scheduler.config.get("max_shift", 1.15),
    )
    timesteps, _ = retrieve_timesteps(
        pipeline.scheduler,
        config.sample.num_steps,
        device,
        sigmas=sigmas,
        mu=mu,
    )
    pipeline.scheduler.sigmas = pipeline.scheduler.sigmas.to(device=device)
    sde_start, sde_end, train_start, train_end = choose_flowgrpo_windows(
        len(timesteps),
        config,
        event_name="defer_sde_window",
        batch_index=batch_index,
    )
    if unwrap_config(transformer).guidance_embeds:
        guidance = torch.full(
            [1],
            config.sample.guidance_scale,
            device=device,
            dtype=torch.float32,
        ).expand(batch_size)
    else:
        guidance = None
    text_ids = torch.zeros(
        prompt_embeds.shape[1],
        3,
        device=device,
        dtype=prompt_embeds.dtype,
    )
    retained_log_probs = []
    old_log_probs = []
    pipeline.scheduler.set_begin_index(0)

    for i, t in enumerate(timesteps):
        selected = i >= train_start and i < train_end
        stochastic = i >= sde_start and i < sde_end
        cur_noise_level = config.sample.noise_level if stochastic else 0
        grad_context = torch.enable_grad() if selected else torch.no_grad()
        with grad_context:
            latent_input = latents.detach()
            timestep = t.expand(batch_size).to(latents.dtype)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                noise_pred = transformer(
                    hidden_states=latent_input,
                    timestep=timestep / 1000,
                    guidance=guidance,
                    pooled_projections=pooled_prompt_embeds,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=latent_image_ids,
                    return_dict=False,
                )[0]
            latents_next, sampled_log_prob, _, _ = sde_step_with_logprob(
                pipeline.scheduler,
                noise_pred.float(),
                t.unsqueeze(0).repeat(batch_size),
                latent_input.float(),
                noise_level=cur_noise_level,
                sde_type=config.sample.sde_type,
                generator=generator,
            )
            quantized_next_latents = latents_next.detach().to(
                device=prompt_embeds.device,
                dtype=prompt_embeds.dtype,
            )
            if selected:
                # Native recompute evaluates the sampled action after the
                # rollout stores it in the model input dtype. Re-evaluate
                # that fixed action while the transformer graph is live.
                _, live_log_prob, _, _ = sde_step_with_logprob(
                    pipeline.scheduler,
                    noise_pred.float(),
                    t.unsqueeze(0).repeat(batch_size),
                    latent_input.float(),
                    prev_sample=quantized_next_latents.float(),
                    noise_level=cur_noise_level,
                    sde_type=config.sample.sde_type,
                )
                retained_log_probs.append(live_log_prob)
                old_log_probs.append(sampled_log_prob.detach())
        latents = quantized_next_latents
        del noise_pred, latents_next, sampled_log_prob

    with torch.no_grad():
        decode_latents = pipeline._unpack_latents(
            latents,
            height,
            width,
            pipeline.vae_scale_factor,
        )
        decode_latents = (
            decode_latents / pipeline.vae.config.scaling_factor
        ) + pipeline.vae.config.shift_factor
        decode_latents = decode_latents.to(dtype=pipeline.vae.dtype)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            image = pipeline.vae.decode(
                decode_latents,
                return_dict=False,
            )[0]
        images = pipeline.image_processor.postprocess(image, output_type="pt")
    rewards, _ = reward_fn(
        images,
        prompts,
        prompt_metadata,
        only_strict=True,
    )
    rewards = {key: torch.as_tensor(value, device=device).float() for key, value in rewards.items()}
    return {
        "rewards": rewards,
        "retained_log_probs": retained_log_probs,
        "old_log_probs": old_log_probs,
    }
