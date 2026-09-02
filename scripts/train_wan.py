#!/usr/bin/env python3
from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch the DanceGRPO Wan integration through a stable LeanGRPO mode.",
        allow_abbrev=False,
    )
    parser.add_argument("--mode", required=True, choices=("native", "retain", "reweight"))
    parser.add_argument(
        "--reweight-storage",
        choices=("gpu", "cpu"),
        default="gpu",
        help="Where Reweight keeps isolated gradients before advantage synthesis.",
    )
    args, integration_args = parser.parse_known_args()
    if integration_args[:1] == ["--"]:
        integration_args = integration_args[1:]
    if "--wan_hook_mode" in integration_args:
        parser.error("--wan_hook_mode is owned by --mode")

    root = Path(__file__).resolve().parents[1]
    integration = root / "integrations" / "dancegrpo"
    sys.path[:0] = [str(root), str(integration)]

    from leangrpo.modes import integration_mode

    runtime_mode = integration_mode("dancegrpo", args.mode)
    if args.mode == "reweight" and args.reweight_storage == "cpu":
        integration_args.extend(("--wan_hook_storage_mode", "hook_grad_sample_cpu"))
    entrypoint = integration / "fastvideo" / "train_grpo_wan_2_1.py"
    sys.argv = [str(entrypoint), *integration_args, "--wan_hook_mode", runtime_mode]
    runpy.run_path(str(entrypoint), run_name="__main__")


if __name__ == "__main__":
    main()
