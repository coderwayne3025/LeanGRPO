"""Reward construction used by the public FLUX convergence configuration."""

from __future__ import annotations

import torch
from PIL import Image


def pickscore_score(
    device,
    offload=False,
    dtype=torch.float32,
    offload_strategy="cpu_shadow",
    empty_cache_before_load=True,
    empty_cache_after_offload=True,
):
    from flow_grpo.pickscore_scorer import PickScoreScorer

    scorer = PickScoreScorer(
        dtype=dtype,
        device=device,
        offload=offload,
        offload_strategy=offload_strategy,
        empty_cache_before_load=empty_cache_before_load,
        empty_cache_after_offload=empty_cache_after_offload,
    )

    def score(images, prompts, metadata):
        del metadata
        if isinstance(images, torch.Tensor):
            images = (images * 255).round().clamp(0, 255).to(torch.uint8)
            images = images.cpu().numpy().transpose(0, 2, 3, 1)
            images = [Image.fromarray(image) for image in images]
        return scorer(prompts, images), {}

    score.get_last_runtime_stats = scorer.get_last_runtime_stats
    score.scorer = scorer
    return score


def multi_score(device, score_dict, score_options=None):
    score_options = score_options or {}
    factories = {"pickscore": pickscore_score}
    unknown = set(score_dict) - set(factories)
    if unknown:
        raise ValueError(
            "The lean FLUX integration only bundles PickScore; unsupported rewards: "
            f"{sorted(unknown)}"
        )
    scorers = {name: factories[name](device, **score_options.get(name, {})) for name in score_dict}
    last_runtime_stats = {}

    def score(images, prompts, metadata, ref_images=None, only_strict=True):
        del ref_images, only_strict
        total_scores = None
        details = {}
        last_runtime_stats.clear()
        for name, weight in score_dict.items():
            values, _ = scorers[name](images, prompts, metadata)
            runtime_getter = getattr(scorers[name], "get_last_runtime_stats", None)
            if runtime_getter is not None:
                for key, value in runtime_getter().items():
                    if isinstance(value, bool):
                        last_runtime_stats[key] = last_runtime_stats.get(key, False) or value
                    elif isinstance(value, int | float):
                        last_runtime_stats[key] = last_runtime_stats.get(key, 0) + value
            details[name] = values
            weighted = [weight * value for value in values]
            total_scores = (
                weighted
                if total_scores is None
                else [left + right for left, right in zip(total_scores, weighted)]
            )
        details["avg"] = total_scores or []
        return details, {}

    score.get_last_runtime_stats = lambda: dict(last_runtime_stats)
    score.score_fns = scorers
    return score
