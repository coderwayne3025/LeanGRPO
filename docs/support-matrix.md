# Support matrix

| Integration | Mode | Full B=1 | Full B>1 | LoRA B=1 | LoRA B>1 | Generation subgroups |
|---|---:|---:|---:|---:|---:|---:|
| DanceGRPO Wan | Native | yes | yes | yes | yes | yes |
| DanceGRPO Wan | Retain | yes | yes | yes | yes | yes |
| DanceGRPO Wan | Reweight | yes | no | yes | yes | yes |
| FlowGRPO FLUX | Native | yes | yes | yes | yes | sampler layout |
| FlowGRPO FLUX | Retain | yes | yes | yes | yes | sampler layout |
| FlowGRPO FLUX | Reweight | yes | no | yes | yes | sampler layout |

`B` is the physical transformer micro-batch per rank. Larger effective batches obtained by serial execution and gradient accumulation remain supported in every mode.

The source includes topology and fail-fast tests for B>1 and multi-node layouts. A release tag should additionally record single-node and multi-node GPU smoke results for the exact CUDA, PyTorch, Diffusers, and NCCL stack being published.
