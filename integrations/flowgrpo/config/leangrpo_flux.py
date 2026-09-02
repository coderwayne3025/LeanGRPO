from pathlib import Path

import ml_collections


def pickscore_flux():
    config = ml_collections.ConfigDict()
    config.seed = 42
    config.mixed_precision = "bf16"
    config.allow_tf32 = True
    config.use_lora = True
    config.dataset = str(Path.cwd() / "dataset" / "pickscore")
    config.resolution = 512
    config.fsdp_optimizer_offload = False

    config.pretrained = pretrained = ml_collections.ConfigDict()
    pretrained.model = "black-forest-labs/FLUX.1-dev"

    config.sample = sample = ml_collections.ConfigDict()
    sample.num_steps = 6
    sample.guidance_scale = 3.5
    sample.train_batch_size = 1
    sample.num_image_per_prompt = 8
    sample.num_batches_per_epoch = 24
    sample.global_std = True
    sample.same_latent = False
    sample.noise_level = 0.9
    sample.sde_type = "sde"

    config.train = train = ml_collections.ConfigDict()
    train.learning_rate = 3e-4
    train.adam_beta1 = 0.9
    train.adam_beta2 = 0.999
    train.adam_weight_decay = 1e-4
    train.adam_epsilon = 1e-8
    train.gradient_accumulation_steps = 24
    train.max_grad_norm = 1.0
    train.adv_clip_max = 5
    train.clip_range = 1e-4
    train.timestep_fraction = 0.99
    train.beta = 0.0
    train.lora_path = None
    train.ema = True

    config.reward_fn = {"pickscore": 1.0}
    config.prompt_fn = "general_ocr"
    return config
