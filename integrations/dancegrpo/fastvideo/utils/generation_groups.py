from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class GenerationGroupTopology:
    world_size: int
    rank: int
    group_size: int
    group_count: int
    group_id: int
    group_rank: int

    @property
    def leader_rank(self) -> int:
        return self.group_id * self.group_size

    def expected_num_generations(self, generations_per_rank: int) -> int:
        if generations_per_rank <= 0:
            raise ValueError("generations_per_rank must be positive")
        return self.group_size * generations_per_rank

    def local_prompt_batch_size(self, global_prompt_batch_size: int) -> int:
        if global_prompt_batch_size <= 0:
            raise ValueError("global_prompt_batch_size must be positive")
        if global_prompt_batch_size % self.group_count != 0:
            raise ValueError(
                "global_prompt_batch_size must be divisible by generation group count: "
                f"global_prompt_batch_size={global_prompt_batch_size}, "
                f"group_count={self.group_count}"
            )
        return global_prompt_batch_size // self.group_count


@dataclass
class GenerationGroupRuntime:
    topology: GenerationGroupTopology
    process_group: object
    created_process_group: bool

    def gather(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.topology.group_size == 1:
            return tensor
        gathered = [torch.zeros_like(tensor) for _ in range(self.topology.group_size)]
        dist.all_gather(gathered, tensor, group=self.process_group)
        return torch.cat(gathered, dim=0)

    def broadcast(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.topology.group_size > 1:
            dist.broadcast(
                tensor,
                src=self.topology.leader_rank,
                group=self.process_group,
            )
        return tensor

    def close(self) -> None:
        if self.created_process_group:
            dist.destroy_process_group(self.process_group)
            self.created_process_group = False


def resolve_generation_group_topology(
    world_size: int,
    rank: int,
    requested_group_size: int | None,
) -> GenerationGroupTopology:
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    group_size = int(requested_group_size or world_size)
    if group_size <= 0 or group_size > world_size:
        raise ValueError(
            "generation_group_size must be in [1, world_size]: "
            f"generation_group_size={group_size}, world_size={world_size}"
        )
    if world_size % group_size != 0:
        raise ValueError(
            "world_size must be divisible by generation_group_size: "
            f"world_size={world_size}, generation_group_size={group_size}"
        )
    return GenerationGroupTopology(
        world_size=world_size,
        rank=rank,
        group_size=group_size,
        group_count=world_size // group_size,
        group_id=rank // group_size,
        group_rank=rank % group_size,
    )


def validate_wan_mode_batch(
    mode: str,
    use_lora: bool,
    generations_per_rank: int,
) -> None:
    if generations_per_rank <= 0:
        raise ValueError("generations_per_rank must be positive")
    if mode == "distributed_serial_grad_scale" and generations_per_rank > 1 and not use_lora:
        raise NotImplementedError(
            "Physical B>1 Reweight requires LoRA; full-parameter Reweight is B=1 only"
        )


def initialize_generation_group(
    topology: GenerationGroupTopology,
    device: int | torch.device,
    timeout_seconds: int = 600,
) -> GenerationGroupRuntime:
    if not dist.is_initialized():
        raise RuntimeError("torch.distributed must be initialized first")
    if dist.get_world_size() != topology.world_size or dist.get_rank() != topology.rank:
        raise ValueError("generation topology does not match the active process group")

    if topology.group_count == 1:
        process_group = dist.group.WORLD
        created = False
    else:
        process_group = None
        for group_id in range(topology.group_count):
            dist.barrier()
            first_rank = group_id * topology.group_size
            ranks = list(range(first_rank, first_rank + topology.group_size))
            candidate = dist.new_group(
                ranks=ranks,
                backend="nccl",
                timeout=timedelta(seconds=timeout_seconds),
            )
            if group_id == topology.group_id:
                process_group = candidate
            dist.barrier()
        if process_group is None:
            raise RuntimeError(f"rank {topology.rank} did not join a generation group")
        created = True

    warmup = torch.ones(1, device=device)
    dist.all_reduce(warmup, group=process_group)
    torch.cuda.synchronize(device)
    return GenerationGroupRuntime(topology, process_group, created)
