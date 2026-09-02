#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from leangrpo.topology import resolve_generation_layout
from leangrpo.validation import validate_run_capabilities


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a LeanGRPO generation layout.")
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--num-generations", type=int, required=True)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--generation-group-size", type=int)
    parser.add_argument("--global-prompt-groups", type=int)
    parser.add_argument(
        "--integration",
        choices=("dancegrpo", "flowgrpo"),
        default="dancegrpo",
    )
    parser.add_argument("--mode", choices=("native", "retain", "reweight"), default="native")
    parser.add_argument("--lora", action="store_true")
    args = parser.parse_args()

    layout = resolve_generation_layout(
        world_size=args.world_size,
        generations_per_prompt=args.num_generations,
        generations_per_rank=args.micro_batch_size,
        generation_group_size=args.generation_group_size,
    )
    capabilities = validate_run_capabilities(
        integration=args.integration,
        mode=args.mode,
        use_lora=args.lora,
        physical_batch_size=args.micro_batch_size,
        layout=layout,
    )
    payload = {**layout.__dict__, **capabilities.__dict__}
    payload["mode"] = capabilities.mode.value
    if args.global_prompt_groups is not None:
        payload["local_prompt_groups"] = layout.local_prompt_groups(args.global_prompt_groups)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
