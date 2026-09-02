from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AlignmentMetrics:
    cosine: float
    relative_l2: float
    max_abs: float


def tensor_alignment(
    reference: Iterable[torch.Tensor], candidate: Iterable[torch.Tensor]
) -> AlignmentMetrics:
    ref = torch.cat([tensor.detach().float().reshape(-1).cpu() for tensor in reference])
    cand = torch.cat([tensor.detach().float().reshape(-1).cpu() for tensor in candidate])
    if ref.shape != cand.shape:
        raise ValueError(f"shape mismatch: {ref.shape} != {cand.shape}")
    diff = cand - ref
    denominator = torch.linalg.vector_norm(ref).clamp_min(torch.finfo(ref.dtype).tiny)
    cosine = torch.nn.functional.cosine_similarity(ref, cand, dim=0)
    return AlignmentMetrics(
        cosine=float(cosine),
        relative_l2=float(torch.linalg.vector_norm(diff) / denominator),
        max_abs=float(diff.abs().max()) if diff.numel() else 0.0,
    )
