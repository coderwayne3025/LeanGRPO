# Reproducibility and release gates

## Public convergence configurations

### Wan2.1 1.3B

- DanceGRPO integration, 8 prompt groups x 8 generations
- 20 sampling steps, fraction 0.6, 11 selected transitions
- 512 x 512 x 1, FP32 master weights, BF16 compute, full fine-tuning
- FSDP2, gradient checkpointing, HPSv2, one optimizer update per 64 samples

### FLUX.1-dev

- FlowGRPO Fast integration, 24 prompt groups x 8 generations
- 6 sampling steps, 5 selected transitions
- 512 x 512, BF16 LoRA r64/alpha128, PickScore
- FSDP2, gradient checkpointing, one optimizer update per 192 samples

## Release gates

The source tree passes CPU topology, mode-mapping, and import-contract tests. Before tagging a release, run the following on the target CUDA environment:

1. One deterministic Native/Retain/Reweight update for each integration.
2. Pre-clip gradient cosine, relative L2, and max-absolute-error comparison.
3. Post-step parameter-update and AdamW moment comparison.
4. Single-node B=1 and B=2 smoke tests.
5. Two-node and four-node generation-group tests with NCCL timeout handling.
6. Resume from a full-state checkpoint for all three modes.

Raw gradients, checkpoints, profiler traces, and downloaded reward weights are intentionally excluded from source control.
