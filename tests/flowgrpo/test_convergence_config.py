import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_flux_config_matches_the_public_reward_convergence_run():
    path = ROOT / "integrations" / "flowgrpo" / "config" / "leangrpo_flux.py"
    spec = importlib.util.spec_from_file_location("leangrpo_flux_config", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.pickscore_flux()

    assert config.pretrained.model == "black-forest-labs/FLUX.1-dev"
    assert config.reward_fn.to_dict() == {"pickscore": 1.0}
    assert config.mixed_precision == "bf16"
    assert config.use_lora is True
    assert config.resolution == 512
    assert config.sample.num_steps == 6
    assert config.sample.num_image_per_prompt == 8
    assert config.sample.num_batches_per_epoch == 24
    assert int(config.sample.num_steps * config.train.timestep_fraction) == 5
    assert config.train.gradient_accumulation_steps == 24
