import ast
import py_compile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _parser_destinations(cli_path):
    destinations = set()
    for node in ast.walk(ast.parse(cli_path.read_text(encoding="utf-8"))):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
        ):
            continue
        options = [
            arg.value
            for arg in node.args
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
        ]
        if not options:
            continue
        explicit_dest = next(
            (
                keyword.value.value
                for keyword in node.keywords
                if keyword.arg == "dest" and isinstance(keyword.value, ast.Constant)
            ),
            None,
        )
        long_options = [option for option in options if option.startswith("--")]
        option = long_options[-1] if long_options else options[-1]
        destinations.add(explicit_dest or option.lstrip("-").replace("-", "_"))
    return destinations


def _args_reads(source_root):
    reads = set()
    for source in source_root.rglob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "args"
                and isinstance(node.ctx, ast.Load)
            ):
                reads.add(node.attr)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "args"
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
            ):
                reads.add(node.args[1].value)
    return reads


def test_production_wan_sources_do_not_import_debug_modules():
    wan_root = ROOT / "integrations" / "dancegrpo" / "fastvideo"
    sources = [wan_root / "train_grpo_wan_2_1.py"]
    sources.extend((wan_root / "wan_training").glob("*.py"))
    source = "\n".join(path.read_text(encoding="utf-8") for path in sources)
    assert "fastvideo.debug_" not in source
    assert "fastvideo.probe_" not in source


def test_public_training_entrypoints_stay_thin():
    entrypoints = [
        ROOT / "integrations" / "dancegrpo" / "fastvideo" / "train_grpo_wan_2_1.py",
        ROOT / "integrations" / "flowgrpo" / "train" / "train_flux_fast_fsdp2.py",
    ]
    for entrypoint in entrypoints:
        assert len(entrypoint.read_text(encoding="utf-8").splitlines()) < 50


def test_public_training_paths_have_no_runtime_tracing():
    sources = [
        ROOT / "integrations" / "dancegrpo" / "fastvideo" / "wan_training",
        ROOT / "integrations" / "dancegrpo" / "fastvideo" / "leangrpo_runtime",
        ROOT / "integrations" / "flowgrpo" / "flow_grpo" / "training",
        ROOT / "integrations" / "flowgrpo" / "flow_grpo" / "fsdp2_runtime.py",
        ROOT / "scripts" / "train_wan13b.sh",
        ROOT / "scripts" / "train_flux.sh",
    ]
    forbidden = (
        "TraceRecorder",
        "DistTraceTimer",
        "trace_section",
        "ALLOCATOR_TIMELINE",
        "HOOK_TIMING",
        "--trace_dir",
        "--trace_per_batch",
        "mixgrpo",
        "dpm_post_compress",
        "hpsv3",
    )
    text = []
    for source in sources:
        if source.is_dir():
            text.extend(path.read_text(encoding="utf-8") for path in source.rglob("*.py"))
        else:
            text.append(source.read_text(encoding="utf-8"))
    combined = "\n".join(text)
    for token in forbidden:
        assert token not in combined


def test_public_training_clis_have_no_legacy_or_noop_options():
    sources = [
        ROOT / "integrations" / "dancegrpo" / "fastvideo" / "wan_training" / "cli.py",
        ROOT / "integrations" / "flowgrpo" / "flow_grpo" / "training" / "cli.py",
        ROOT / "scripts" / "train_wan13b.sh",
        ROOT / "scripts" / "train_flux.sh",
    ]
    combined = "\n".join(source.read_text(encoding="utf-8") for source in sources)
    forbidden = (
        "--vae_model_path",
        "--cache_dir",
        "--ignore_last",
        "--loss_coef",
        "--train_sp_batch_size",
        "--fsdp_sharding_startegy",
        "--fsdp_sharding_strategy",
        "--wan_hook_all_reduce_grads",
        "distributed_serial_cpu_offload",
        "--disable_hook_exact_ppo",
        "native_manual_flush",
        "--pretrained_model_override",
        "--train_batch_size_override",
        "--num_image_per_prompt_override",
        "--resolution_override",
        "--num_steps_override",
        "--sde_window_size_override",
        "--noise_level_override",
        "--clip_range_override",
        "--gradient_accumulation_steps_override",
        "--num_batches_per_epoch_override",
        "--diagnostic_",
        "--dump_update_state",
        "--grad_dump_dir",
        "ALIGNMENT_DUMP_DIR",
        "mixgrpo",
        'parser.add_argument("--sampler"',
        "--dpm_",
        "--hook_b1_autograd_grad_scale",
        "--defer_backward_order",
        "--defer_fsdp_multi_backward",
        "--defer_fsdp_boundary_wait",
        "--native_timestep_input_dtype",
        'choices=["native", "hook", "defer"]',
        "run_defer_epoch",
        "run_hook_epoch",
        "--hook_storage_mode",
    )
    for option in forbidden:
        assert option not in combined


def test_flowgrpo_cli_uses_public_reweight_names():
    source = (ROOT / "integrations" / "flowgrpo" / "flow_grpo" / "training" / "cli.py").read_text(
        encoding="utf-8"
    )
    for legacy_name in ("hook_grad_sample_cpu", "hook_grad_sample_gpu"):
        assert legacy_name not in source


def test_flowgrpo_has_no_legacy_branch_modules():
    flow_root = ROOT / "integrations" / "flowgrpo" / "flow_grpo"
    legacy_paths = (
        flow_root / "fsdp2_hook_utils.py",
        flow_root / "diffusers_patch" / "sd3_sde_with_logprob.py",
        flow_root / "diffusers_patch" / "train_dreambooth_lora_flux.py",
    )
    assert not any(path.exists() for path in legacy_paths)


def test_every_integration_argument_has_a_consumer():
    integrations = [
        (
            ROOT / "integrations" / "dancegrpo",
            ROOT / "integrations" / "dancegrpo" / "fastvideo" / "wan_training" / "cli.py",
        ),
        (
            ROOT / "integrations" / "flowgrpo",
            ROOT / "integrations" / "flowgrpo" / "flow_grpo" / "training" / "cli.py",
        ),
    ]
    for source_root, cli_path in integrations:
        unused = _parser_destinations(cli_path) - _args_reads(source_root)
        assert unused == set(), f"unused parser destinations in {cli_path}: {sorted(unused)}"


def test_training_modules_remain_bounded():
    module_roots = [
        ROOT / "integrations" / "dancegrpo" / "fastvideo" / "wan_training",
        ROOT / "integrations" / "flowgrpo" / "flow_grpo" / "training",
    ]
    for module_root in module_roots:
        for source in module_root.rglob("*.py"):
            assert len(source.read_text(encoding="utf-8").splitlines()) < 1300, source


def test_repository_contains_no_checkpoint_or_raw_gradient_tensor():
    forbidden = {".pt", ".pth", ".ckpt", ".safetensors"}
    offenders = [path for path in ROOT.rglob("*") if path.suffix in forbidden]
    assert offenders == []


def test_repository_contains_no_private_environment_artifacts():
    forbidden = (
        "/workspace/",
        "root@",
        "ssh -p",
        "BEGIN OPENSSH PRIVATE KEY",
        "./hps_ckpt/",
    )
    text_suffixes = {".py", ".sh", ".md", ".toml", ".cff", ".txt"}
    sources = [
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and path != Path(__file__)
        and ".git" not in path.parts
        and "__pycache__" not in path.parts
        and (path.suffix in text_suffixes or path.name in {"LICENSE", ".gitignore"})
    ]
    combined = "\n".join(path.read_text(encoding="utf-8") for path in sources)
    for token in forbidden:
        assert token not in combined


def test_every_python_source_compiles(tmp_path):
    for index, source in enumerate(ROOT.rglob("*.py")):
        if "__pycache__" in source.parts:
            continue
        py_compile.compile(
            str(source),
            cfile=str(tmp_path / f"{index}.pyc"),
            doraise=True,
        )
