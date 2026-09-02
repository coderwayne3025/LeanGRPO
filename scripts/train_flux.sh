#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Edit these paths before launching.
MODEL_PATH="/path/to/FLUX.1-dev"
PROMPT_DATA_DIR="/path/to/flux_prompts"
OUTPUT_DIR="$ROOT/outputs/flux_reweight"

mkdir -p "$OUTPUT_DIR/checkpoints"
export PYTHONPATH="$ROOT:$ROOT/integrations/flowgrpo:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

# FLUX.1-dev + PickScore convergence configuration.
# Change --mode to native, retain, or reweight.
torchrun --nnodes=1 --nproc_per_node=8 \
    --node_rank=0 \
    --master_addr=127.0.0.1 \
    --master_port=31940 \
    "$ROOT/scripts/train_flux.py" \
    --mode reweight \
    --config "$ROOT/integrations/flowgrpo/config/leangrpo_flux.py:pickscore_flux" \
    --pretrained_model "$MODEL_PATH" \
    --dataset "$PROMPT_DATA_DIR" \
    --seed 42 \
    --max_epochs 10000 \
    --max_train_steps 10000 \
    --train_batch_size 1 \
    --num_generations 8 \
    --num_batches_per_epoch 24 \
    --gradient_accumulation_steps 24 \
    --resolution 512 \
    --sampling_steps 6 \
    --timestep_fraction 0.99 \
    --guidance_scale 3.5 \
    --noise_level 0.9 \
    --sde_type sde \
    --global_std \
    --no-same_latent \
    --clip_range 1e-4 \
    --adv_clip_max 5.0 \
    --beta 0.0 \
    --learning_rate 3e-4 \
    --adam_beta1 0.9 \
    --adam_beta2 0.999 \
    --adam_weight_decay 1e-4 \
    --adam_epsilon 1e-8 \
    --max_grad_norm 1.0 \
    --mixed_precision bf16 \
    --master_weight_type bf16 \
    --vae_dtype fp32 \
    --use_lora \
    --lora_rank 64 \
    --lora_alpha 128 \
    --lora_target_preset flowgrpo_full \
    --ema \
    --allow_tf32 \
    --load_bf16 \
    --componentwise_flux_load \
    --fsdp2_shard_frozen_params \
    --gradient_checkpointing \
    --selective_checkpointing 1.0 \
    --reweight_storage gpu \
    --grad_sample_dtype bf16 \
    --max_inflight_pinned_mib 4096 \
    --strict_single_update_global_std \
    --checkpoint_dir "$OUTPUT_DIR/checkpoints" \
    --checkpoint_interval 10 \
    --metrics_file "$OUTPUT_DIR/metrics.jsonl" \
    --dataloader_num_workers 0 \
    2>&1 | tee -a "$OUTPUT_DIR/train.log"
