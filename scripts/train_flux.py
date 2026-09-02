#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch the FlowGRPO Fast FLUX integration through LeanGRPO."
    )
    parser.add_argument("--mode", required=True, choices=("native", "retain", "reweight"))
    args, integration_args = parser.parse_known_args()
    if integration_args[:1] == ["--"]:
        integration_args = integration_args[1:]
    if "--mode" in integration_args:
        parser.error("the integration --mode is owned by the public LeanGRPO --mode")

    root = Path(__file__).resolve().parents[1]
    integration = root / "integrations" / "flowgrpo"
    sys.path[:0] = [str(root), str(integration)]

    from leangrpo.modes import integration_mode

    entrypoint = integration / "train" / "train_flux_fast_fsdp2.py"
    sys.argv = [
        str(entrypoint),
        *integration_args,
        "--mode",
        integration_mode("flowgrpo", args.mode),
    ]
    os.chdir(integration)
    runpy.run_path(str(entrypoint), run_name="__main__")


if __name__ == "__main__":
    main()
