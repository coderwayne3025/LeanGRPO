from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import Sampler


@dataclass(frozen=True)
class FlowSamplingLayout:
    world_size: int
    batch_size_per_rank: int
    generations_per_prompt: int
    samples_per_wave: int
    prompt_groups_per_wave: int


def resolve_flow_sampling_layout(
    world_size: int,
    batch_size_per_rank: int,
    generations_per_prompt: int,
) -> FlowSamplingLayout:
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if batch_size_per_rank <= 0:
        raise ValueError("batch_size_per_rank must be positive")
    if generations_per_prompt <= 1:
        raise ValueError("generations_per_prompt must be greater than one")
    samples_per_wave = world_size * batch_size_per_rank
    if samples_per_wave % generations_per_prompt != 0:
        raise ValueError(
            "world_size * batch_size_per_rank must be divisible by "
            "generations_per_prompt: "
            f"world_size={world_size}, batch_size_per_rank={batch_size_per_rank}, "
            f"generations_per_prompt={generations_per_prompt}"
        )
    return FlowSamplingLayout(
        world_size=world_size,
        batch_size_per_rank=batch_size_per_rank,
        generations_per_prompt=generations_per_prompt,
        samples_per_wave=samples_per_wave,
        prompt_groups_per_wave=samples_per_wave // generations_per_prompt,
    )


def validate_flow_mode_batch(mode: str, use_lora: bool, batch_size_per_rank: int) -> None:
    if mode == "reweight" and not use_lora and batch_size_per_rank != 1:
        raise NotImplementedError(
            "Full-parameter Reweight requires train_batch_size=1; LoRA Reweight, "
            "Native, and Retain support larger physical batches."
        )


class DistributedKRepeatSampler(Sampler):
    def __init__(self, dataset, batch_size, k, num_replicas, rank, seed=0):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.k = int(k)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        if self.rank < 0 or self.rank >= self.num_replicas:
            raise ValueError(f"rank must be in [0, {self.num_replicas}), got {self.rank}")
        self.layout = resolve_flow_sampling_layout(
            self.num_replicas,
            self.batch_size,
            self.k,
        )
        self.m = self.layout.prompt_groups_per_wave
        self.epoch = 0

    def __iter__(self):
        while True:
            if len(self.dataset) < self.m:
                raise ValueError(
                    "dataset must contain at least one unique prompt per group in a "
                    f"sampling wave: dataset={len(self.dataset)}, required={self.m}"
                )
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.dataset), generator=generator)[: self.m].tolist()
            repeated_indices = [index for index in indices for _ in range(self.k)]
            permutation = torch.randperm(len(repeated_indices), generator=generator).tolist()
            shuffled_samples = [repeated_indices[index] for index in permutation]
            start = self.rank * self.batch_size
            end = start + self.batch_size
            yield shuffled_samples[start:end]

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
