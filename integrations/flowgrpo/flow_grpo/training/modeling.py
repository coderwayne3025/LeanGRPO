# SPDX-License-Identifier: MIT
# Derived from FlowGRPO; see integrations/flowgrpo/LICENSE.

import gc
import json

import torch
import torch.distributed as dist
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxPipeline
from diffusers.models.transformers.transformer_flux import (
    FluxSingleTransformerBlock,
    FluxTransformer2DModel,
    FluxTransformerBlock,
)
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast

from flow_grpo.diffusers_patch.flow_sde_with_logprob import sde_step_with_logprob
from flow_grpo.ema import EMAModuleWrapper
from flow_grpo.fsdp2_runtime import (
    apply_fsdp2_checkpointing,
    clear_grads,
    grad_sample_checkpoint_context_fn,
    wrap_with_fsdp2,
)

from .data import _move_text_encoders, rank0_print
from .utils import unwrap_config


def compute_log_prob_fsdp2(
    transformer,
    pipeline,
    sample,
    j,
    config,
):
    packed_noisy_model_input = sample["latents"][:, j]
    device = packed_noisy_model_input.device
    dtype = packed_noisy_model_input.dtype
    pipeline.scheduler.sigmas = pipeline.scheduler.sigmas.to(device=device)
    if unwrap_config(transformer).guidance_embeds:
        guidance = torch.tensor([config.sample.guidance_scale], device=device)
        guidance = guidance.expand(packed_noisy_model_input.shape[0])
    else:
        guidance = None
    timestep_input = sample["timesteps"][:, j].to(dtype=dtype)
    model_pred = transformer(
        hidden_states=packed_noisy_model_input,
        timestep=timestep_input / 1000,
        guidance=guidance,
        pooled_projections=sample["pooled_prompt_embeds"],
        encoder_hidden_states=sample["prompt_embeds"],
        txt_ids=torch.zeros(sample["prompt_embeds"].shape[1], 3, device=device, dtype=dtype),
        img_ids=sample["image_ids"][0],
        return_dict=False,
    )[0]
    _, log_prob, _, _ = sde_step_with_logprob(
        pipeline.scheduler,
        model_pred.float(),
        sample["timesteps"][:, j],
        sample["latents"][:, j].float(),
        prev_sample=sample["next_latents"][:, j].float(),
        noise_level=config.sample.noise_level,
        sde_type=config.sample.sde_type,
    )
    return log_prob


def make_optimizer(config, transformer):
    params = [param for param in transformer.parameters() if param.requires_grad]
    rank0_print("trainable_parameters", int(sum(param.numel() for param in params)))
    return torch.optim.AdamW(
        params,
        lr=config.train.learning_rate,
        betas=(config.train.adam_beta1, config.train.adam_beta2),
        weight_decay=config.train.adam_weight_decay,
        eps=config.train.adam_epsilon,
    )


def clip_grad_norm(transformer, max_grad_norm):
    if hasattr(transformer, "clip_grad_norm_"):
        return transformer.clip_grad_norm_(max_grad_norm)
    return torch.nn.utils.clip_grad_norm_(transformer.parameters(), max_grad_norm)


def move_optimizer_state(optimizer, device):
    if isinstance(device, int):
        target_device = torch.device("cuda", device)
    else:
        target_device = torch.device(device)
    tensors = 0
    elements = 0
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                if value.device != target_device:
                    state[key] = value.to(device=target_device, non_blocking=True)
                tensors += 1
                elements += state[key].numel()
    return tensors, elements


def lora_target_modules_from_preset(preset):
    if preset == "dance_attention":
        return [
            "attn.to_k",
            "attn.to_q",
            "attn.to_v",
            "attn.to_out.0",
        ]
    return [
        "attn.to_k",
        "attn.to_q",
        "attn.to_v",
        "attn.to_out.0",
        "attn.add_k_proj",
        "attn.add_q_proj",
        "attn.add_v_proj",
        "attn.to_add_out",
        "ff.net.0.proj",
        "ff.net.2",
        "ff_context.net.0.proj",
        "ff_context.net.2",
    ]


def load_flux_transformer_and_light_components(model_path, transformer_dtype):
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(model_path, subfolder="scheduler")
    tokenizer = CLIPTokenizer.from_pretrained(model_path, subfolder="tokenizer")
    tokenizer_2 = T5TokenizerFast.from_pretrained(model_path, subfolder="tokenizer_2")
    transformer = FluxTransformer2DModel.from_pretrained(
        model_path,
        subfolder="transformer",
        torch_dtype=transformer_dtype,
        low_cpu_mem_usage=True,
    )
    return scheduler, tokenizer, tokenizer_2, transformer


def load_flux_aux_components(model_path, inference_dtype, vae_dtype=torch.float32):
    vae = AutoencoderKL.from_pretrained(
        model_path,
        subfolder="vae",
        torch_dtype=vae_dtype,
        low_cpu_mem_usage=True,
    )
    text_encoder = CLIPTextModel.from_pretrained(
        model_path,
        subfolder="text_encoder",
        torch_dtype=inference_dtype,
        low_cpu_mem_usage=True,
    )
    text_encoder_2 = T5EncoderModel.from_pretrained(
        model_path,
        subfolder="text_encoder_2",
        torch_dtype=inference_dtype,
        low_cpu_mem_usage=True,
    )
    return vae, text_encoder, text_encoder_2


def optimizer_step(
    transformer,
    optimizer,
    ema,
    trainable_params,
    global_step,
    config,
):
    grad_norm = clip_grad_norm(transformer, config.train.max_grad_norm)
    if bool(getattr(config, "fsdp_optimizer_offload", False)):
        tensors, elements = move_optimizer_state(optimizer, torch.cuda.current_device())
        rank0_print(
            json.dumps(
                {"event": "optimizer_state_h2d", "tensors": tensors, "elements": elements},
                sort_keys=True,
            )
        )
    optimizer.step()
    if bool(getattr(config, "fsdp_optimizer_offload", False)):
        tensors, elements = move_optimizer_state(optimizer, "cpu")
        rank0_print(
            json.dumps(
                {"event": "optimizer_state_d2h", "tensors": tensors, "elements": elements},
                sort_keys=True,
            )
        )
        torch.cuda.empty_cache()
    if config.train.ema and ema is not None:
        ema.step(trainable_params, global_step)
    optimizer.zero_grad(set_to_none=True)
    clear_grads(transformer)
    return grad_norm


def prepare_models(config, args, device):
    inference_dtype = torch.bfloat16 if config.mixed_precision == "bf16" else torch.float16
    vae_dtype = torch.bfloat16 if args.vae_dtype == "bf16" else torch.float32
    defer_transformer_to_fsdp = (
        bool(config.use_lora)
        and bool(args.fsdp2_shard_frozen_params)
        and args.master_weight_type == "fp32"
    )
    componentwise_low_cpu_peak = bool(args.componentwise_flux_load) or defer_transformer_to_fsdp
    if componentwise_low_cpu_peak:
        transformer_dtype = torch.bfloat16 if args.load_bf16 else torch.float32
        rank0_print(
            json.dumps(
                {
                    "event": "componentwise_flux_load",
                    "model": config.pretrained.model,
                    "transformer_dtype": str(transformer_dtype),
                    "text_dtype": str(inference_dtype),
                },
                sort_keys=True,
            )
        )
        scheduler, tokenizer, tokenizer_2, transformer = load_flux_transformer_and_light_components(
            config.pretrained.model,
            transformer_dtype,
        )
        pipeline = None
    else:
        load_kwargs = {"low_cpu_mem_usage": False}
        if args.load_bf16:
            load_kwargs["torch_dtype"] = torch.bfloat16
        pipeline = FluxPipeline.from_pretrained(config.pretrained.model, **load_kwargs)
        transformer = pipeline.transformer
        pipeline.vae.requires_grad_(False)
        pipeline.text_encoder.requires_grad_(False)
        pipeline.text_encoder_2.requires_grad_(False)

    transformer.requires_grad_(not config.use_lora)

    if not componentwise_low_cpu_peak and not defer_transformer_to_fsdp:
        pipeline.vae.to(device, dtype=vae_dtype)
        pipeline.text_encoder.to(device, dtype=inference_dtype)
        pipeline.text_encoder_2.to(device, dtype=inference_dtype)
        pipeline.transformer.to(device)

    if config.use_lora:
        target_modules = lora_target_modules_from_preset(args.lora_target_preset)
        lora_config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            init_lora_weights="gaussian",
            target_modules=target_modules,
        )
        if config.train.lora_path:
            transformer = PeftModel.from_pretrained(transformer, config.train.lora_path)
            transformer.set_adapter("default")
        else:
            transformer = get_peft_model(transformer, lora_config)
        if args.load_bf16:
            transformer.to(device=device, dtype=torch.bfloat16)
    no_split_modules = (FluxTransformerBlock, FluxSingleTransformerBlock)
    transformer, wrapped_blocks = wrap_with_fsdp2(
        transformer,
        no_split_modules,
        master_weight_type=args.master_weight_type,
        shard_frozen_params=args.fsdp2_shard_frozen_params,
        keep_unsharded_after_forward=args.fsdp2_keep_unsharded_after_forward,
    )
    if args.gradient_checkpointing:
        checkpoint_context_fn = None
        if args.mode == "reweight" and config.use_lora:
            checkpoint_context_fn = grad_sample_checkpoint_context_fn
        apply_fsdp2_checkpointing(
            transformer,
            no_split_modules,
            args.selective_checkpointing,
            checkpoint_context_fn=checkpoint_context_fn,
        )

    if componentwise_low_cpu_peak:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        vae, text_encoder, text_encoder_2 = load_flux_aux_components(
            config.pretrained.model, inference_dtype, vae_dtype=vae_dtype
        )
        vae.requires_grad_(False)
        text_encoder.requires_grad_(False)
        text_encoder_2.requires_grad_(False)
        pipeline = FluxPipeline(
            scheduler=scheduler,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            text_encoder_2=text_encoder_2,
            tokenizer_2=tokenizer_2,
            transformer=transformer,
            image_encoder=None,
            feature_extractor=None,
        )
        text_encoders = [pipeline.text_encoder, pipeline.text_encoder_2]
        tokenizers = [pipeline.tokenizer, pipeline.tokenizer_2]
        pipeline.vae.to(device, dtype=vae_dtype)
        pipeline.text_encoder.to(device, dtype=inference_dtype)
        pipeline.text_encoder_2.to(device, dtype=inference_dtype)
    else:
        pipeline.transformer = transformer
        text_encoders = [pipeline.text_encoder, pipeline.text_encoder_2]
        tokenizers = [pipeline.tokenizer, pipeline.tokenizer_2]
        if defer_transformer_to_fsdp:
            pipeline.vae.to(device, dtype=vae_dtype)
            pipeline.text_encoder.to(device, dtype=inference_dtype)
            pipeline.text_encoder_2.to(device, dtype=inference_dtype)

    if args.offload_text_encoders_after_encode:
        _move_text_encoders(text_encoders, "cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pipeline.safety_checker = None
    pipeline.set_progress_bar_config(
        position=1,
        disable=dist.get_rank() != 0,
        leave=False,
        desc="Timestep",
        dynamic_ncols=True,
    )
    transformer.train()
    trainable_params = [param for param in transformer.parameters() if param.requires_grad]
    ema = None
    if config.train.ema:
        ema = EMAModuleWrapper(
            trainable_params,
            decay=0.9,
            update_step_interval=8,
            device=device,
        )
    if config.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
    rank0_print(
        json.dumps(
            {
                "event": "fsdp2_wrapped",
                "wrapped_blocks": wrapped_blocks,
                "ignored_param_count": int(getattr(transformer, "_fsdp2_ignored_param_count", 0)),
                "ignored_param_numel": int(getattr(transformer, "_fsdp2_ignored_param_numel", 0)),
                "use_lora": bool(config.use_lora),
                "lora_target_preset": args.lora_target_preset if config.use_lora else None,
                "componentwise_low_cpu_peak": bool(componentwise_low_cpu_peak),
                "offload_text_encoders_after_encode": bool(args.offload_text_encoders_after_encode),
                "vae_dtype": str(vae_dtype),
                "gradient_checkpointing": bool(args.gradient_checkpointing),
            },
            sort_keys=True,
        )
    )
    return pipeline, transformer, no_split_modules, text_encoders, tokenizers, ema, trainable_params
