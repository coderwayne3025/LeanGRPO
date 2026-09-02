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


import ast
import math
import os
import time
from contextlib import nullcontext
from types import SimpleNamespace

import torch
import torch.distributed as dist
from diffusers.utils import export_to_video
from diffusers.video_processor import VideoProcessor
from tqdm.auto import tqdm

from fastvideo.leangrpo_runtime.fsdp2 import (
    _fsdp_no_sync_context,
)

from .rewards import video_first_frame_to_pil


def _parse_sde_window_range(value):
    if value is None:
        return None
    if isinstance(value, list | tuple):
        values = value
    else:
        text = str(value).strip()
        if not text or text.lower() == "none":
            return None
        values = ast.literal_eval(text)
    if len(values) != 2:
        raise ValueError(f"--sde_window_range expects two integers, got {value!r}")
    start, end = int(values[0]), int(values[1])
    if start < 0 or end <= start:
        raise ValueError(f"Invalid --sde_window_range {value!r}")
    return start, end


def _wan_noise_level(args):
    return args.noise_level if args.noise_level is not None else args.eta


def _wan_latent_spec(args, transformer, vae):
    z_dim = int(vae.config.z_dim)
    in_channels = z_dim if transformer is None else int(transformer.config.in_channels)
    if transformer is not None and in_channels != z_dim:
        raise ValueError(
            "Wan transformer/VAE latent channel mismatch: "
            f"transformer.in_channels={in_channels}, vae.z_dim={z_dim}"
        )

    spatial_downsample = int(getattr(vae.config, "scale_factor_spatial", 8))
    temporal_downsample = int(getattr(vae.config, "scale_factor_temporal", 4))
    if args.h % spatial_downsample or args.w % spatial_downsample:
        raise ValueError(
            "Wan output dimensions must be divisible by the VAE spatial scale: "
            f"h={args.h}, w={args.w}, scale={spatial_downsample}"
        )

    latent_t = ((args.t - 1) // temporal_downsample) + 1
    return SimpleNamespace(
        in_channels=in_channels,
        spatial_downsample=spatial_downsample,
        temporal_downsample=temporal_downsample,
        latent_t=latent_t,
        latent_h=args.h // spatial_downsample,
        latent_w=args.w // spatial_downsample,
    )


def sd3_time_shift(shift, t):
    return (shift * t) / (1 + (shift - 1) * t)


def flux_step(
    model_output: torch.Tensor,
    latents: torch.Tensor,
    eta: float,
    sigmas: torch.Tensor,
    index: int,
    prev_sample: torch.Tensor,
    grpo: bool,
    sde_solver: bool,
    generator=None,
):
    sigma = sigmas[index]
    dsigma = sigmas[index + 1] - sigma
    prev_sample_mean = latents + dsigma * model_output

    pred_original_sample = latents - sigma * model_output

    delta_t = sigma - sigmas[index + 1]
    std_dev_t = eta * math.sqrt(delta_t)

    if sde_solver:
        score_estimate = -(latents - pred_original_sample * (1 - sigma)) / sigma**2
        log_term = -0.5 * eta**2 * score_estimate
        prev_sample_mean = prev_sample_mean + log_term * dsigma

    if grpo and prev_sample is None:
        if generator is None:
            noise = torch.randn_like(prev_sample_mean)
        else:
            noise = torch.randn(
                prev_sample_mean.shape,
                device=prev_sample_mean.device,
                dtype=prev_sample_mean.dtype,
                generator=generator,
            )
        prev_sample = prev_sample_mean + noise * std_dev_t

    if grpo:
        # log prob of prev_sample given prev_sample_mean and std_dev_t
        log_prob = (
            (
                -(
                    (prev_sample.detach().to(torch.float32) - prev_sample_mean.to(torch.float32))
                    ** 2
                )
                / (2 * (std_dev_t**2))
            )
            - math.log(std_dev_t)
            - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
        )

        # mean along all but batch dimension
        log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
        return prev_sample, pred_original_sample, log_prob
    else:
        return prev_sample_mean, pred_original_sample


def assert_eq(x, y, msg=None):
    assert x == y, f"{msg or 'Assertion failed'}: {x} != {y}"


def prepare_latent_image_ids(batch_size, height, width, device, dtype):
    latent_image_ids = torch.zeros(height, width, 3)
    latent_image_ids[..., 1] = latent_image_ids[..., 1] + torch.arange(height)[:, None]
    latent_image_ids[..., 2] = latent_image_ids[..., 2] + torch.arange(width)[None, :]

    latent_image_id_height, latent_image_id_width, latent_image_id_channels = latent_image_ids.shape

    latent_image_ids = latent_image_ids.reshape(
        latent_image_id_height * latent_image_id_width, latent_image_id_channels
    )

    return latent_image_ids.to(device=device, dtype=dtype)


def pack_latents(latents, batch_size, num_channels_latents, height, width):
    latents = latents.view(batch_size, num_channels_latents, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    latents = latents.reshape(batch_size, (height // 2) * (width // 2), num_channels_latents * 4)

    return latents


def unpack_latents(latents, height, width, vae_scale_factor):
    batch_size, num_patches, channels = latents.shape

    # VAE applies 8x compression on images but we must also account for packing which requires
    # latent height and width to be divisible by 2.
    height = 2 * (int(height) // (vae_scale_factor * 2))
    width = 2 * (int(width) // (vae_scale_factor * 2))

    latents = latents.view(batch_size, height // 2, width // 2, channels // 4, 2, 2)
    latents = latents.permute(0, 3, 1, 4, 2, 5)

    latents = latents.reshape(batch_size, channels // (2 * 2), height, width)

    return latents


def run_sample_step(
    args,
    z,
    progress_bar,
    sigma_schedule,
    transformer,
    encoder_hidden_states,
    negative_prompt_embeds,
    grpo_sample,
):
    if grpo_sample:
        all_latents = [z]
        all_log_probs = []
        for i in progress_bar:  # Add progress bar
            sigma = sigma_schedule[i]
            timestep_value = int(sigma * 1000)
            timesteps = torch.full(
                [encoder_hidden_states.shape[0]], timestep_value, device=z.device, dtype=torch.long
            )
            transformer.eval()
            if args.cfg_infer > 1:
                with torch.autocast("cuda", torch.bfloat16):
                    pred = transformer(
                        hidden_states=torch.cat([z, z], dim=0),
                        timestep=torch.cat([timesteps, timesteps], dim=0),
                        encoder_hidden_states=torch.cat(
                            [encoder_hidden_states, negative_prompt_embeds], dim=0
                        ),
                        attention_kwargs=None,
                        return_dict=False,
                    )[0]
                    model_pred, uncond_pred = pred.chunk(2)
                    pred = uncond_pred.to(torch.float32) + args.cfg_infer * (
                        model_pred.to(torch.float32) - uncond_pred.to(torch.float32)
                    )
            else:
                with torch.autocast("cuda", torch.bfloat16):
                    pred = transformer(
                        hidden_states=z,
                        timestep=timesteps,
                        encoder_hidden_states=encoder_hidden_states,
                        attention_kwargs=None,
                        return_dict=False,
                    )[0]
            z, pred_original, log_prob = flux_step(
                pred,
                z.to(torch.float32),
                _wan_noise_level(args),
                sigmas=sigma_schedule,
                index=i,
                prev_sample=None,
                grpo=True,
                sde_solver=True,
            )
            z.to(torch.bfloat16)
            all_latents.append(z)
            all_log_probs.append(log_prob)
        latents = pred_original
        all_latents = torch.stack(all_latents, dim=1)  # (batch_size, num_steps + 1, 4, 64, 64)
        all_log_probs = torch.stack(all_log_probs, dim=1)  # (batch_size, num_steps, 1)
        return z, latents, all_latents, all_log_probs


def grpo_one_step(
    args,
    latents,
    pre_latents,
    encoder_hidden_states,
    negative_prompt_embeds,
    transformer,
    timesteps,
    i,
    sigma_schedule,
):
    if os.environ.get("WAN_HOOK_ROLLOUT_EVAL", "0").lower() in {"1", "true", "yes"}:
        transformer.eval()
    else:
        transformer.train()
    if args.cfg_infer > 1:
        with torch.autocast("cuda", torch.bfloat16):
            pred = transformer(
                hidden_states=torch.cat([latents, latents], dim=0),
                timestep=torch.cat([timesteps, timesteps], dim=0),
                encoder_hidden_states=torch.cat(
                    [encoder_hidden_states, negative_prompt_embeds], dim=0
                ),
                attention_kwargs=None,
                return_dict=False,
            )[0]
            model_pred, uncond_pred = pred.chunk(2)
            pred = uncond_pred.to(torch.float32) + args.cfg_infer * (
                model_pred.to(torch.float32) - uncond_pred.to(torch.float32)
            )
    else:
        with torch.autocast("cuda", torch.bfloat16):
            pred = transformer(
                hidden_states=latents,
                timestep=timesteps,
                encoder_hidden_states=encoder_hidden_states,
                attention_kwargs=None,
                return_dict=False,
            )[0]
    z, pred_original, log_prob = flux_step(
        pred,
        latents.to(torch.float32),
        _wan_noise_level(args),
        sigma_schedule,
        i,
        prev_sample=pre_latents.to(torch.float32),
        grpo=True,
        sde_solver=True,
    )
    return log_prob


def sample_reference_model(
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
):
    sample_steps = args.sampling_steps
    sigma_schedule = torch.linspace(1, 0, args.sampling_steps + 1)

    sigma_schedule = sd3_time_shift(args.shift, sigma_schedule)

    assert_eq(
        len(sigma_schedule),
        sample_steps + 1,
        "sigma_schedule must have length sample_steps + 1",
    )

    B = encoder_hidden_states.shape[0]
    latent_spec = _wan_latent_spec(args, transformer, vae)
    latent_t = latent_spec.latent_t
    latent_w = latent_spec.latent_w
    latent_h = latent_spec.latent_h

    batch_size = 1
    batch_indices = torch.chunk(torch.arange(B), B // batch_size)

    all_latents = []
    all_log_probs = []
    all_rewards = []
    if args.init_same_noise:
        input_latents = torch.randn(
            (
                1,
                latent_spec.in_channels,
                latent_t,
                latent_h,
                latent_w,
            ),
            device=device,
            dtype=torch.bfloat16,
        )
        if dist.is_initialized():
            dist.broadcast(input_latents, src=0)

    for index, batch_idx in enumerate(batch_indices):
        batch_encoder_hidden_states = encoder_hidden_states[batch_idx]
        batch_negative_prompt_embeds = negative_prompt_embeds[batch_idx]
        batch_caption = [caption[i] for i in batch_idx]
        if not args.init_same_noise:
            input_latents = torch.randn(
                (
                    1,
                    latent_spec.in_channels,
                    latent_t,
                    latent_h,
                    latent_w,
                ),
                device=device,
                dtype=torch.bfloat16,
            )
        grpo_sample = True
        progress_bar = tqdm(range(0, sample_steps), desc="Sampling Progress")
        with torch.no_grad():
            z, latents, batch_latents, batch_log_probs = run_sample_step(
                args,
                input_latents.clone(),
                progress_bar,
                sigma_schedule,
                transformer,
                batch_encoder_hidden_states,
                batch_negative_prompt_embeds,
                grpo_sample,
            )
        all_latents.append(batch_latents)
        all_log_probs.append(batch_log_probs)
        vae.enable_tiling()

        video_processor = VideoProcessor(vae_scale_factor=latent_spec.spatial_downsample)
        rank = int(os.environ["RANK"])

        with torch.inference_mode():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                latents_mean = (
                    torch.tensor(vae.config.latents_mean)
                    .view(1, vae.config.z_dim, 1, 1, 1)
                    .to(latents.device, latents.dtype)
                )
                latents_std = 1.0 / torch.tensor(vae.config.latents_std).view(
                    1, vae.config.z_dim, 1, 1, 1
                ).to(latents.device, latents.dtype)
                latents = latents / latents_std + latents_mean
                video = vae.decode(latents, return_dict=False)[0]
                decoded_video = video_processor.postprocess_video(video)
        export_to_video(decoded_video[0], f"./videos/wan_2_1_{rank}_{index}.mp4", fps=24)

        with torch.no_grad():
            image_path = video_first_frame_to_pil(f"./videos/wan_2_1_{rank}_{index}.mp4")
            image = preprocess_val(image_path).unsqueeze(0).to(device=device, non_blocking=True)
            text = tokenizer([batch_caption[0]]).to(device=device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                outputs = reward_model(image, text)
                image_features = outputs["image_features"]
                text_features = outputs["text_features"]
                logits_per_image = image_features @ text_features.T
                hps_score = torch.diagonal(logits_per_image)
            all_rewards.append(hps_score)

    all_latents = torch.cat(all_latents, dim=0)
    all_log_probs = torch.cat(all_log_probs, dim=0)
    all_rewards = torch.cat(all_rewards, dim=0)

    return all_rewards, all_latents, all_log_probs, sigma_schedule


def gather_tensor(tensor):
    if not dist.is_initialized():
        return tensor
    world_size = dist.get_world_size()
    gathered_tensors = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered_tensors, tensor)
    return torch.cat(gathered_tensors, dim=0)


def _compute_wan_advantages(args, rewards, gathered_reward):
    rewards = rewards.to(torch.float32)
    if args.use_group:
        n = len(rewards) // args.num_generations
        advantages = torch.zeros_like(rewards)
        for group_index in range(n):
            start_idx = group_index * args.num_generations
            end_idx = (group_index + 1) * args.num_generations
            group_rewards = rewards[start_idx:end_idx]
            group_mean = group_rewards.mean()
            group_std = group_rewards.std() + 1e-8
            advantages[start_idx:end_idx] = (group_rewards - group_mean) / group_std
        return advantages
    return (rewards - gathered_reward.mean()) / (gathered_reward.std() + 1e-8)


def _compute_wan_distributed_prompt_advantage(local_reward, gathered_reward):
    local_reward = local_reward.to(torch.float32)
    gathered_reward = gathered_reward.to(torch.float32)
    return (local_reward - gathered_reward.mean()) / (gathered_reward.std() + 1e-8)


def _select_wan_hook_timesteps(args, sample_steps, device):
    trainable_steps = sample_steps - 1
    if args.sde_window_size is not None:
        window_size = int(args.sde_window_size)
        if window_size <= 0 or window_size > trainable_steps:
            raise ValueError(
                f"--sde_window_size must be in [1, {trainable_steps}], got {window_size}"
            )
        window_range = _parse_sde_window_range(args.sde_window_range)
        if window_range is None:
            window_range = (0, trainable_steps)
        range_start, range_end = window_range
        max_start = min(range_end - window_size, trainable_steps - window_size)
        min_start = range_start
        if max_start < min_start:
            raise ValueError(
                "--sde_window_range and --sde_window_size leave no valid start: "
                f"range={window_range}, size={window_size}, trainable_steps={trainable_steps}"
            )
        if args.sde_window_start is not None:
            start = int(args.sde_window_start)
            if start < min_start or start > max_start:
                raise ValueError(
                    f"--sde_window_start={start} outside valid range [{min_start}, {max_start}]"
                )
            start_tensor = torch.tensor([start], device=device, dtype=torch.long)
        elif dist.is_initialized():
            if dist.get_rank() == 0:
                start_tensor = torch.randint(
                    min_start,
                    max_start + 1,
                    (1,),
                    device=device,
                    dtype=torch.long,
                )
            else:
                start_tensor = torch.empty(1, device=device, dtype=torch.long)
            dist.broadcast(start_tensor, src=0)
        else:
            start_tensor = torch.randint(
                min_start,
                max_start + 1,
                (1,),
                device=device,
                dtype=torch.long,
            )
        start = int(start_tensor.item())
        selected_order = torch.arange(
            start,
            start + window_size,
            device=device,
            dtype=torch.long,
        )
        selected_set = {int(step.item()) for step in selected_order}
        return selected_order, selected_set, window_size

    train_timesteps = max(1, int(trainable_steps * args.timestep_fraction))
    if dist.is_initialized():
        if dist.get_rank() == 0:
            perms = torch.randperm(
                trainable_steps,
                device=device,
            )
        else:
            perms = torch.empty(trainable_steps, device=device, dtype=torch.long)
        dist.broadcast(perms, src=0)
    else:
        perms = torch.randperm(
            trainable_steps,
            device=device,
        )
    selected_order = perms[:train_timesteps]
    selected_set = {int(step.item()) for step in selected_order}
    return selected_order, selected_set, train_timesteps


def _wan_transformer_forward(
    args,
    transformer,
    z,
    timesteps,
    encoder_hidden_states,
    negative_prompt_embeds,
):
    if args.cfg_infer > 1:
        with torch.autocast("cuda", torch.bfloat16):
            pred = transformer(
                hidden_states=torch.cat([z, z], dim=0),
                timestep=torch.cat([timesteps, timesteps], dim=0),
                encoder_hidden_states=torch.cat(
                    [encoder_hidden_states, negative_prompt_embeds], dim=0
                ),
                attention_kwargs=None,
                return_dict=False,
            )[0]
            model_pred, uncond_pred = pred.chunk(2)
            pred = uncond_pred.to(torch.float32) + args.cfg_infer * (
                model_pred.to(torch.float32) - uncond_pred.to(torch.float32)
            )
    else:
        with torch.autocast("cuda", torch.bfloat16):
            pred = transformer(
                hidden_states=z,
                timestep=timesteps,
                encoder_hidden_states=encoder_hidden_states,
                attention_kwargs=None,
                return_dict=False,
            )[0]
    return pred


def _score_wan_hook_video(
    args,
    device,
    vae,
    latents,
    reward_model,
    tokenizer,
    caption,
    preprocess_val,
    sample_index,
):
    batch_size = int(latents.shape[0])
    if isinstance(caption, str):
        captions = [caption] * batch_size
    elif isinstance(caption, list | tuple):
        captions = list(caption)
        if len(captions) == 1 and batch_size > 1:
            captions = captions * batch_size
    else:
        raise ValueError(f"Unsupported Wan reward caption type: {type(caption)}")
    if len(captions) != batch_size:
        raise ValueError(
            f"Wan reward batch mismatch: {batch_size} videos vs {len(captions)} captions"
        )

    vae.enable_tiling()
    latent_spec = _wan_latent_spec(args, transformer=None, vae=vae)
    video_processor = VideoProcessor(vae_scale_factor=latent_spec.spatial_downsample)
    rank = int(os.environ["RANK"])

    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            latents_mean = (
                torch.tensor(vae.config.latents_mean)
                .view(1, vae.config.z_dim, 1, 1, 1)
                .to(latents.device, latents.dtype)
            )
            latents_std = 1.0 / torch.tensor(vae.config.latents_std).view(
                1, vae.config.z_dim, 1, 1, 1
            ).to(latents.device, latents.dtype)
            decode_latents = latents / latents_std + latents_mean
            video = vae.decode(decode_latents, return_dict=False)[0]
            decoded_video = video_processor.postprocess_video(video)

    os.makedirs("videos", exist_ok=True)
    video_paths = []
    first_frames = []
    for generation_index in range(batch_size):
        first_frame = None
        video_path = None
        for attempt in range(3):
            unique_suffix = (
                f"{rank}_{sample_index}_{generation_index}_{os.getpid()}_{time.time_ns()}_{attempt}"
            )
            candidate_path = f"./videos/wan_hook_{unique_suffix}.mp4"
            export_to_video(
                decoded_video[generation_index],
                candidate_path,
                fps=24,
            )
            first_frame = video_first_frame_to_pil(candidate_path)
            if first_frame is not None:
                video_path = candidate_path
                break
            try:
                os.remove(candidate_path)
            except FileNotFoundError:
                pass
        if video_path is None:
            raise RuntimeError(
                "Wan reward video remained unreadable after 3 export attempts: "
                f"rank={rank}, sample_index={sample_index}, "
                f"generation_index={generation_index}"
            )
        video_paths.append(video_path)
        first_frames.append(first_frame)

    with torch.no_grad():
        images = torch.stack(
            [preprocess_val(first_frame) for first_frame in first_frames],
            dim=0,
        ).to(device=device, non_blocking=True)
        text = tokenizer(captions).to(device=device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            outputs = reward_model(images, text)
            image_features = outputs["image_features"]
            text_features = outputs["text_features"]
            logits_per_image = image_features @ text_features.T
            reward = torch.diagonal(logits_per_image).to(torch.float32)
    for video_path in video_paths:
        try:
            os.remove(video_path)
        except FileNotFoundError:
            pass
    return reward


def _rollout_wan_hook_sample(
    args,
    device,
    transformer,
    vae,
    reward_model,
    tokenizer,
    preprocess_val,
    encoder_hidden_states,
    negative_prompt_embeds,
    caption,
    initial_latents,
    sample_index,
    gradient_accumulation_target=None,
    collector=None,
):
    sample_steps = args.sampling_steps
    sigma_schedule = torch.linspace(1, 0, sample_steps + 1, device=device)
    sigma_schedule = sd3_time_shift(args.shift, sigma_schedule)
    selected_order, selected_set, train_timesteps = _select_wan_hook_timesteps(
        args, sample_steps, device
    )

    z = initial_latents.clone()
    final_latents = None
    dummy_loss_total = torch.zeros([], device=device, dtype=torch.float32)
    use_sde_window = args.sde_window_size is not None
    noise_level = _wan_noise_level(args)
    transformer.train()
    accumulation_target = (
        int(args.gradient_accumulation_steps)
        if gradient_accumulation_target is None
        else int(gradient_accumulation_target)
    )

    no_sync_context = (
        _fsdp_no_sync_context(transformer, "fsdp2", True)
        if args.wan_fsdp_impl == "fsdp2"
        else nullcontext()
    )
    if collector is not None:
        collector.grad_samples.clear()
        collector.set_enabled(False)
    with no_sync_context:
        for step_index in range(sample_steps):
            timestep_value = int(sigma_schedule[step_index].item() * 1000)
            timesteps = torch.full(
                [encoder_hidden_states.shape[0]],
                timestep_value,
                device=device,
                dtype=torch.long,
            )
            is_selected = step_index in selected_set
            stochastic_step = is_selected if use_sde_window else True
            if collector is not None:
                collector.set_enabled(is_selected)
            context = torch.enable_grad() if is_selected else torch.no_grad()
            with context:
                pred = _wan_transformer_forward(
                    args,
                    transformer,
                    z,
                    timesteps,
                    encoder_hidden_states,
                    negative_prompt_embeds,
                )
                if stochastic_step:
                    z_next, pred_original, log_prob = flux_step(
                        pred,
                        z.to(torch.float32),
                        noise_level,
                        sigmas=sigma_schedule,
                        index=step_index,
                        prev_sample=None,
                        grpo=True,
                        sde_solver=True,
                    )
                else:
                    z_next, pred_original = flux_step(
                        pred,
                        z.to(torch.float32),
                        0.0,
                        sigmas=sigma_schedule,
                        index=step_index,
                        prev_sample=None,
                        grpo=False,
                        sde_solver=False,
                    )
                    log_prob = None
                if is_selected:
                    if log_prob is None:
                        raise RuntimeError(
                            "Selected Wan hook timestep did not produce a log probability"
                        )
                    dummy_loss = -log_prob.sum() / (
                        initial_latents.shape[0] * accumulation_target * train_timesteps
                    )
                    dummy_loss_total = dummy_loss_total + dummy_loss.detach()
                    dummy_loss.backward()
            # Match native rollout: flux_step promotes the trajectory state to FP32.
            z = z_next.detach()
            final_latents = pred_original.detach()

    if collector is not None:
        collector.set_enabled(False)

    reward = _score_wan_hook_video(
        args,
        device,
        vae,
        final_latents,
        reward_model,
        tokenizer,
        caption,
        preprocess_val,
        sample_index,
    )
    return {
        "reward": reward,
        "dummy_loss": dummy_loss_total,
        "selected_order": selected_order,
    }


def _rollout_wan_native_sample(
    args,
    device,
    transformer,
    vae,
    reward_model,
    tokenizer,
    preprocess_val,
    encoder_hidden_states,
    negative_prompt_embeds,
    caption,
    initial_latents,
    sample_index,
):
    sample_steps = args.sampling_steps
    sigma_schedule = torch.linspace(1, 0, sample_steps + 1, device=device)
    sigma_schedule = sd3_time_shift(args.shift, sigma_schedule)
    selected_order, selected_set, train_timesteps = _select_wan_hook_timesteps(
        args, sample_steps, device
    )

    z = initial_latents.clone()
    final_latents = None
    transitions = {}
    use_sde_window = args.sde_window_size is not None
    noise_level = _wan_noise_level(args)
    transformer.train()

    with torch.no_grad():
        for step_index in range(sample_steps):
            timestep_value = int(sigma_schedule[step_index].item() * 1000)
            timesteps = torch.full(
                [encoder_hidden_states.shape[0]],
                timestep_value,
                device=device,
                dtype=torch.long,
            )
            is_selected = step_index in selected_set
            stochastic_step = is_selected if use_sde_window else True
            pred = _wan_transformer_forward(
                args,
                transformer,
                z,
                timesteps,
                encoder_hidden_states,
                negative_prompt_embeds,
            )
            if stochastic_step:
                z_next, pred_original, log_prob = flux_step(
                    pred,
                    z.to(torch.float32),
                    noise_level,
                    sigmas=sigma_schedule,
                    index=step_index,
                    prev_sample=None,
                    grpo=True,
                    sde_solver=True,
                )
            else:
                z_next, pred_original = flux_step(
                    pred,
                    z.to(torch.float32),
                    0.0,
                    sigmas=sigma_schedule,
                    index=step_index,
                    prev_sample=None,
                    grpo=False,
                    sde_solver=False,
                )
                log_prob = None

            if is_selected:
                if log_prob is None:
                    raise RuntimeError(
                        "Selected Wan native timestep did not produce a log probability"
                    )
                transitions[int(step_index)] = {
                    "latents": z.detach(),
                    "next_latents": z_next.detach(),
                    "old_log_prob": log_prob.detach().to(torch.float32),
                    "timesteps": timesteps.detach(),
                }

            z = z_next.detach()
            final_latents = pred_original.detach()
            del pred, z_next, pred_original, log_prob

    reward = _score_wan_hook_video(
        args,
        device,
        vae,
        final_latents,
        reward_model,
        tokenizer,
        caption,
        preprocess_val,
        sample_index,
    )
    return {
        "reward": reward,
        "selected_order": [int(step) for step in selected_order],
        "transitions": transitions,
        "sigma_schedule": sigma_schedule,
    }


def _rollout_wan_deferred_sample(
    args,
    device,
    transformer,
    vae,
    reward_model,
    tokenizer,
    preprocess_val,
    encoder_hidden_states,
    negative_prompt_embeds,
    caption,
    initial_latents,
    sample_index,
):
    sample_steps = args.sampling_steps
    sigma_schedule = torch.linspace(1, 0, sample_steps + 1, device=device)
    sigma_schedule = sd3_time_shift(args.shift, sigma_schedule)
    selected_order, selected_set, train_timesteps = _select_wan_hook_timesteps(
        args, sample_steps, device
    )

    z = initial_latents.clone()
    final_latents = None
    retained_log_probs = {}
    old_log_probs = {}
    use_sde_window = args.sde_window_size is not None
    noise_level = _wan_noise_level(args)
    transformer.train()

    for step_index in range(sample_steps):
        timestep_value = int(sigma_schedule[step_index].item() * 1000)
        timesteps = torch.full(
            [encoder_hidden_states.shape[0]],
            timestep_value,
            device=device,
            dtype=torch.long,
        )
        is_selected = step_index in selected_set
        stochastic_step = is_selected if use_sde_window else True
        grad_context = torch.enable_grad() if is_selected else torch.no_grad()
        with grad_context:
            pred = _wan_transformer_forward(
                args,
                transformer,
                z,
                timesteps,
                encoder_hidden_states,
                negative_prompt_embeds,
            )
            if stochastic_step:
                z_next, pred_original, log_prob = flux_step(
                    pred,
                    z.to(torch.float32),
                    noise_level,
                    sigmas=sigma_schedule,
                    index=step_index,
                    prev_sample=None,
                    grpo=True,
                    sde_solver=True,
                )
            else:
                z_next, pred_original = flux_step(
                    pred,
                    z.to(torch.float32),
                    0.0,
                    sigmas=sigma_schedule,
                    index=step_index,
                    prev_sample=None,
                    grpo=False,
                    sde_solver=False,
                )
                log_prob = None

        if is_selected:
            if log_prob is None:
                raise RuntimeError(
                    "Selected Wan deferred timestep did not produce a log probability"
                )
            # flux_step detaches the sampled action inside its log-probability.
            # Retaining this tensor therefore keeps only the policy graph for
            # this timestep, while old_log_prob is the exact on-policy baseline.
            retained_log_probs[int(step_index)] = log_prob
            old_log_probs[int(step_index)] = log_prob.detach().to(torch.float32)
        # Match native rollout: flux_step promotes the trajectory state to FP32.
        z = z_next.detach()
        final_latents = pred_original.detach()
        del pred, z_next, pred_original, log_prob

    reward = _score_wan_hook_video(
        args,
        device,
        vae,
        final_latents,
        reward_model,
        tokenizer,
        caption,
        preprocess_val,
        sample_index,
    )
    return {
        "reward": reward,
        "selected_order": [int(step) for step in selected_order],
        "retained_log_probs": retained_log_probs,
        "old_log_probs": old_log_probs,
    }
