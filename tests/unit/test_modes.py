import pytest

from leangrpo.modes import LeanMode, integration_mode, parse_mode


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("native", LeanMode.NATIVE),
        ("retain", LeanMode.RETAIN),
        ("reweight", LeanMode.REWEIGHT),
    ],
)
def test_mode_aliases(alias, expected):
    assert parse_mode(alias) is expected


def test_integration_mode_mapping():
    assert integration_mode("dancegrpo", "retain") == "distributed_deferred_backward"
    assert integration_mode("flowgrpo", "reweight") == "reweight"


@pytest.mark.parametrize("legacy_name", ["recompute", "defer", "deferred", "hook"])
def test_legacy_mode_names_are_rejected(legacy_name):
    with pytest.raises(ValueError, match="unknown LeanGRPO mode"):
        parse_mode(legacy_name)


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="unknown LeanGRPO mode"):
        parse_mode("unknown")
