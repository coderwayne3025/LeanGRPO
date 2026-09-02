"""Shared interfaces for LeanGRPO integrations."""

from .modes import LeanMode, integration_mode, parse_mode
from .topology import GenerationLayout, resolve_generation_layout

__all__ = [
    "GenerationLayout",
    "LeanMode",
    "integration_mode",
    "parse_mode",
    "resolve_generation_layout",
]

__version__ = "0.1.0"
