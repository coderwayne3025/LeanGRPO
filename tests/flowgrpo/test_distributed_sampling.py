import sys
from pathlib import Path

import pytest

INTEGRATION = Path(__file__).resolve().parents[2] / "integrations" / "flowgrpo"
sys.path.insert(0, str(INTEGRATION))

from flow_grpo.distributed_sampling import (  # noqa: E402
    DistributedKRepeatSampler,
    resolve_flow_sampling_layout,
    validate_flow_mode_batch,
)


def test_flow_layout_24_generations_on_eight_ranks():
    layout = resolve_flow_sampling_layout(8, 3, 24)
    assert layout.samples_per_wave == 24
    assert layout.prompt_groups_per_wave == 1


def test_sampler_assigns_each_prompt_exactly_k_times_globally():
    dataset = list(range(64))
    samplers = [DistributedKRepeatSampler(dataset, 1, 8, 8, rank, seed=9) for rank in range(8)]
    samples = [next(iter(sampler))[0] for sampler in samplers]
    assert len(set(samples)) == 1


def test_sampler_changes_prompt_between_sampling_batches_consistently():
    dataset = list(range(64))
    samplers = [DistributedKRepeatSampler(dataset, 1, 8, 8, rank, seed=9) for rank in range(8)]
    prompt_indices = []
    for batch_index in range(4):
        for sampler in samplers:
            sampler.set_epoch(batch_index)
        samples = [next(iter(sampler))[0] for sampler in samplers]
        assert len(set(samples)) == 1
        prompt_indices.append(samples[0])
    assert len(set(prompt_indices)) > 1


def test_full_reweight_batch_two_fails_fast():
    with pytest.raises(NotImplementedError):
        validate_flow_mode_batch("reweight", False, 2)
