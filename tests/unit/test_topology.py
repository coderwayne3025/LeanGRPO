import pytest

from leangrpo.topology import resolve_generation_layout


def test_eight_ranks_one_generation_each():
    layout = resolve_generation_layout(
        world_size=8,
        generations_per_prompt=8,
        generations_per_rank=1,
    )
    assert layout.generation_group_size == 8
    assert layout.generation_group_count == 1
    assert layout.samples_per_wave == 8
    assert layout.local_prompt_groups(16) == 16


def test_thirty_two_ranks_form_four_generation_groups():
    layout = resolve_generation_layout(
        world_size=32,
        generations_per_prompt=8,
        generations_per_rank=1,
    )
    assert layout.generation_group_size == 8
    assert layout.generation_group_count == 4
    assert layout.prompt_groups_per_wave == 4
    assert layout.local_prompt_groups(32) == 8


def test_physical_batch_two_uses_four_ranks_per_prompt():
    layout = resolve_generation_layout(
        world_size=8,
        generations_per_prompt=8,
        generations_per_rank=2,
    )
    assert layout.generation_group_size == 4
    assert layout.generation_group_count == 2


def test_invalid_layout_is_rejected():
    with pytest.raises(ValueError, match="divisible"):
        resolve_generation_layout(
            world_size=8,
            generations_per_prompt=8,
            generations_per_rank=3,
        )
