from __future__ import annotations

from enum import Enum


class LeanMode(str, Enum):
    """Public names for the three training execution paths."""

    NATIVE = "native"
    RETAIN = "retain"
    REWEIGHT = "reweight"


_INTEGRATION_MODES = {
    "dancegrpo": {
        LeanMode.NATIVE: "distributed_native_recompute",
        LeanMode.RETAIN: "distributed_deferred_backward",
        LeanMode.REWEIGHT: "distributed_serial_grad_scale",
    },
    "flowgrpo": {
        LeanMode.NATIVE: "native",
        LeanMode.RETAIN: "retain",
        LeanMode.REWEIGHT: "reweight",
    },
}


def parse_mode(value: str | LeanMode) -> LeanMode:
    if isinstance(value, LeanMode):
        return value
    try:
        return LeanMode(value.strip().lower())
    except ValueError as exc:
        choices = ", ".join(mode.value for mode in LeanMode)
        raise ValueError(f"unknown LeanGRPO mode {value!r}; choose one of: {choices}") from exc


def integration_mode(integration: str, mode: str | LeanMode) -> str:
    integration_key = integration.strip().lower()
    try:
        mapping = _INTEGRATION_MODES[integration_key]
    except KeyError as exc:
        choices = ", ".join(sorted(_INTEGRATION_MODES))
        raise ValueError(f"unknown integration {integration!r}; choose one of: {choices}") from exc
    return mapping[parse_mode(mode)]
