import pytest

from leangrpo.topology import resolve_generation_layout
from leangrpo.validation import validate_run_capabilities


def test_lora_reweight_supports_physical_batch_two():
    layout = resolve_generation_layout(
        world_size=8,
        generations_per_prompt=8,
        generations_per_rank=2,
    )
    result = validate_run_capabilities(
        integration="flowgrpo",
        mode="reweight",
        use_lora=True,
        physical_batch_size=2,
        layout=layout,
    )
    assert result.physical_batch_size == 2


def test_full_reweight_physical_batch_two_is_explicitly_unsupported():
    layout = resolve_generation_layout(
        world_size=8,
        generations_per_prompt=8,
        generations_per_rank=2,
    )
    with pytest.raises(NotImplementedError, match="full-parameter Reweight"):
        validate_run_capabilities(
            integration="dancegrpo",
            mode="reweight",
            use_lora=False,
            physical_batch_size=2,
            layout=layout,
        )
