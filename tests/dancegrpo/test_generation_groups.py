import sys
from pathlib import Path

import pytest

INTEGRATION = Path(__file__).resolve().parents[2] / "integrations" / "dancegrpo"
sys.path.insert(0, str(INTEGRATION))

from fastvideo.utils.generation_groups import (  # noqa: E402
    resolve_generation_group_topology,
    validate_wan_mode_batch,
)


def test_multinode_group_partition():
    topology = resolve_generation_group_topology(32, 17, 8)
    assert topology.group_count == 4
    assert topology.group_id == 2
    assert topology.group_rank == 1
    assert topology.leader_rank == 16


def test_wan_full_reweight_batch_two_fails_fast():
    with pytest.raises(NotImplementedError):
        validate_wan_mode_batch("distributed_serial_grad_scale", False, 2)


def test_wan_lora_reweight_batch_two_is_supported():
    validate_wan_mode_batch("distributed_serial_grad_scale", True, 2)
