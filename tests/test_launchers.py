import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_shell_launchers_parse():
    subprocess.run(
        [
            "bash",
            "-n",
            str(ROOT / "scripts" / "train_wan13b.sh"),
            str(ROOT / "scripts" / "train_flux.sh"),
        ],
        check=True,
    )


def test_flux_launcher_keeps_the_public_configuration_inline():
    source = (ROOT / "scripts" / "train_flux.sh").read_text()
    for argument in (
        "--mode reweight",
        "--train_batch_size 1",
        "--num_generations 8",
        "--num_batches_per_epoch 24",
        "--gradient_accumulation_steps 24",
        "--resolution 512",
        "--sampling_steps 6",
        "--timestep_fraction 0.99",
        "--guidance_scale 3.5",
        "--noise_level 0.9",
        "--learning_rate 3e-4",
        "--mixed_precision bf16",
        "--master_weight_type bf16",
        "--use_lora",
        "--lora_rank 64",
        "--lora_alpha 128",
    ):
        assert argument in source


def test_wan_launcher_keeps_the_public_configuration_inline():
    source = (ROOT / "scripts" / "train_wan13b.sh").read_text()
    for argument in (
        "--mode reweight",
        "--global_prompt_batch_size 8",
        "--num_generations 8",
        "--wan_generations_per_rank 1",
        "--gradient_accumulation_steps 8",
        "--h 512",
        "--w 512",
        "--t 1",
        "--sampling_steps 20",
        "--timestep_fraction 0.6",
        "--learning_rate 2e-6",
        "--mixed_precision bf16",
        "--master_weight_type fp32",
        "--no-use_lora",
    ):
        assert argument in source


def test_wan_wrapper_does_not_treat_height_as_help():
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "train_wan.py"),
            "--mode",
            "native",
            "--h",
            "512",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "--data_json_path" in result.stderr
