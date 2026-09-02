"""Activation-checkpointing policy for the Wan transformer."""

from fractions import Fraction
from functools import partial

from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)


def apply_fsdp_checkpointing(
    model,
    no_split_modules,
    p=1,
    checkpoint_context_fn=None,
):
    """Checkpoint a deterministic fraction of transformer blocks in place."""
    probability = float(Fraction(p)) if isinstance(p, str) else float(p)
    if not 0 < probability <= 1:
        raise ValueError("checkpoint fraction must be in (0, 1]")
    block_index = 0
    cutoff = 0.5

    def should_checkpoint(submodule):
        nonlocal block_index, cutoff
        if not isinstance(submodule, no_split_modules):
            return False
        block_index += 1
        if block_index * probability < cutoff:
            return False
        cutoff += 1
        return True

    wrapper = partial(
        checkpoint_wrapper,
        checkpoint_impl=CheckpointImpl.NO_REENTRANT,
    )
    if checkpoint_context_fn is not None:
        wrapper = partial(
            checkpoint_wrapper,
            checkpoint_impl=CheckpointImpl.NO_REENTRANT,
            context_fn=checkpoint_context_fn,
        )
    apply_activation_checkpointing(
        model,
        checkpoint_wrapper_fn=wrapper,
        check_fn=should_checkpoint,
    )
