# Architecture

## Native recomputation

Native diffusion GRPO first samples a complete trajectory without retaining its autograd graph. After rewards and group advantages are known, every selected transition is recomputed under autograd and backpropagated.

## LeanGRPO-Retain

Retain records the graph of each selected rollout transition, detaches the latent passed to the next diffusion step, and defers backward until rewards are available. It removes update-time forward recomputation while preserving the ordinary policy loss. Its activation memory grows with the number and size of retained transitions.

Each retained graph is consumed as a complete FSDP backward transaction. Pending reduce-scatter work is resolved at graph boundaries while CUDA kernels and NCCL collectives remain asynchronous.

## LeanGRPO-Reweight

Reweight backpropagates a selected transition immediately, before its advantage is known. Layer hooks isolate per-sample gradients. Once rewards are gathered, the runtime synthesizes the advantage-weighted gradient, coalesces synchronization, and releases temporary gradient samples. Its graph memory is bounded across timesteps, but full-parameter per-sample gradients can be expensive; physical B>1 is therefore restricted to LoRA.

## Update ordering

All modes use the same semantic order:

1. Accumulate transition contributions for the current prompt groups.
2. Apply the known advantage correction.
3. Synchronize or install the final sharded gradient.
4. Finish gradient accumulation for the optimizer update.
5. Clip the synchronized gradient.
6. Run the scheduler and optimizer update, then clear gradients.

Gradient clipping is never applied to uncorrected or rank-local gradients. The optimizer never steps before correction and synchronization finish.

## Implementation map

Both integrations expose a small stable entrypoint and keep model-specific code
inside a training package. The `modes/` packages own the three execution paths;
sampling and rollout modules own trajectory construction; FSDP/modeling modules
own parameter and gradient storage. Checkpointing is isolated from the hot
training loops.

This separation is deliberately structural rather than an attempt to force all
three modes through one generic loop. Retain and Reweight have different graph
lifetimes and synchronization boundaries, so keeping their transactions explicit
is safer and easier to profile.
