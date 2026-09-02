from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GenerationLayout:
    """How prompt groups and generations are distributed across ranks."""

    world_size: int
    generation_group_size: int
    generations_per_rank: int
    generations_per_prompt: int
    generation_group_count: int

    @property
    def samples_per_wave(self) -> int:
        return self.world_size * self.generations_per_rank

    @property
    def prompt_groups_per_wave(self) -> int:
        return self.generation_group_count

    def local_prompt_groups(self, global_prompt_groups: int) -> int:
        if global_prompt_groups <= 0:
            raise ValueError("global_prompt_groups must be positive")
        if global_prompt_groups % self.generation_group_count:
            raise ValueError(
                "global_prompt_groups must be divisible by generation_group_count: "
                f"{global_prompt_groups} % {self.generation_group_count} != 0"
            )
        return global_prompt_groups // self.generation_group_count


def resolve_generation_layout(
    *,
    world_size: int,
    generations_per_prompt: int,
    generations_per_rank: int = 1,
    generation_group_size: int | None = None,
) -> GenerationLayout:
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if generations_per_prompt <= 1:
        raise ValueError("generations_per_prompt must be greater than one")
    if generations_per_rank <= 0:
        raise ValueError("generations_per_rank must be positive")

    inferred_group_size, remainder = divmod(generations_per_prompt, generations_per_rank)
    if remainder:
        raise ValueError("generations_per_prompt must be divisible by generations_per_rank")
    group_size = int(generation_group_size or inferred_group_size)
    if group_size * generations_per_rank != generations_per_prompt:
        raise ValueError(
            "generation_group_size * generations_per_rank must equal generations_per_prompt"
        )
    if world_size % group_size:
        raise ValueError("world_size must be divisible by generation_group_size")

    return GenerationLayout(
        world_size=world_size,
        generation_group_size=group_size,
        generations_per_rank=generations_per_rank,
        generations_per_prompt=generations_per_prompt,
        generation_group_count=world_size // group_size,
    )
