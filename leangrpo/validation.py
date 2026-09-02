from __future__ import annotations

from dataclasses import dataclass

from .modes import LeanMode, parse_mode
from .topology import GenerationLayout


@dataclass(frozen=True)
class RunCapabilities:
    integration: str
    mode: LeanMode
    use_lora: bool
    physical_batch_size: int
    multi_node: bool


def validate_run_capabilities(
    *,
    integration: str,
    mode: str | LeanMode,
    use_lora: bool,
    physical_batch_size: int,
    layout: GenerationLayout,
) -> RunCapabilities:
    mode = parse_mode(mode)
    integration = integration.strip().lower()
    if integration not in {"dancegrpo", "flowgrpo"}:
        raise ValueError(f"unsupported integration: {integration}")
    if physical_batch_size <= 0:
        raise ValueError("physical_batch_size must be positive")
    if physical_batch_size != layout.generations_per_rank:
        raise ValueError(
            "physical_batch_size must equal generations_per_rank for the current "
            "shared-prompt execution layout"
        )
    if mode is LeanMode.REWEIGHT and not use_lora and physical_batch_size > 1:
        raise NotImplementedError(
            "full-parameter Reweight supports physical batch size 1 only; use LoRA "
            "or serialize generations"
        )
    return RunCapabilities(
        integration=integration,
        mode=mode,
        use_lora=bool(use_lora),
        physical_batch_size=physical_batch_size,
        multi_node=layout.world_size > 8,
    )
