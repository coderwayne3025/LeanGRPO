# Copyright (c) [2025] [FastVideo Team]
# Copyright (c) [2025] [ByteDance Ltd. and/or its affiliates.]
# SPDX-License-Identifier: [Apache License 2.0]
#
# This file has been modified by [ByteDance Ltd. and/or its affiliates.] in 2025.
#
# Original file was released under [Apache License 2.0], with the full license text
# available at [https://github.com/hao-ai-lab/FastVideo/blob/main/LICENSE].
#
# This modified file is released under the same license.


import torch


def _wan_deferred_ppo_loss(
    live_log_prob,
    old_log_prob,
    advantage,
    clip_range,
    normalization,
):
    if normalization <= 0:
        raise ValueError(f"normalization must be positive, got {normalization}")
    log_ratio = live_log_prob - old_log_prob
    ratio = torch.exp(log_ratio)
    unclipped_loss = -advantage * ratio
    clipped_loss = -advantage * torch.clamp(
        ratio,
        1.0 - clip_range,
        1.0 + clip_range,
    )
    loss = torch.mean(torch.maximum(unclipped_loss, clipped_loss)) / normalization
    return loss, log_ratio, ratio
