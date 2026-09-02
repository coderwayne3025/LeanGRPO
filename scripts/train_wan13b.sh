#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Edit these paths before launching.
MODEL_PATH="/path/to/Wan2.1-T2V-1.3B"
DATA_JSON_PATH="/path/to/wan_prompts/metadata.json"
HPSV2_OPENCLIP_PATH="/path/to/open_clip_pytorch_model.bin"
HPSV2_CHECKPOINT_PATH="/path/to/HPS_v2.1_compressed.pt"
OUTPUT_DIR="$ROOT/outputs/wan13b_reweight"

mkdir -p "$OUTPUT_DIR"
export PYTHONPATH="$ROOT:$ROOT/integrations/dancegrpo:${PYTHONPATH:-}"
export WANDB_DISABLED=true
export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Wan2.1-T2V-1.3B + HPSv2 convergence configuration.
# Change --mode to native, retain, or reweight.
torchrun --nnodes=1 --nproc_per_node=8 \
    --node_rank=0 \
    --master_addr=127.0.0.1 \
    --master_port=29838 \
    "$ROOT/scripts/train_wan.py" \
    --mode reweight \
    --reweight-storage gpu \
    --seed 42 \
    --sampler_seed 1223627 \
    --pretrained_model_name_or_path "$MODEL_PATH" \
    --data_json_path "$DATA_JSON_PATH" \
    --hpsv2_openclip_path "$HPSV2_OPENCLIP_PATH" \
    --hpsv2_checkpoint_path "$HPSV2_CHECKPOINT_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --global_prompt_batch_size 8 \
    --num_generations 8 \
    --wan_generations_per_rank 1 \
    --generation_group_size 8 \
    --generation_group_timeout_sec 600 \
    --gradient_accumulation_steps 8 \
    --sp_size 1 \
    --dataloader_num_workers 4 \
    --max_sequence_length 256 \
    --max_train_steps 2000 \
    --learning_rate 2e-6 \
    --weight_decay 0.0001 \
    --max_grad_norm 0.1 \
    --lr_scheduler constant_with_warmup \
    --lr_warmup_steps 0 \
    --lr_num_cycles 1 \
    --lr_power 1.0 \
    --mixed_precision bf16 \
    --master_weight_type fp32 \
    --h 512 \
    --w 512 \
    --t 1 \
    --sampling_steps 20 \
    --eta 0.3 \
    --shift 3 \
    --cfg 0.0 \
    --cfg_infer 5.0 \
    --timestep_fraction 0.6 \
    --clip_range 0.1 \
    --adv_clip_max 5.0 \
    --allow_tf32 \
    --no-use_lora \
    --gradient_checkpointing \
    --selective_checkpointing 1.0 \
    --use_group \
    --init_same_noise \
    --wan_grad_sample_dtype bf16 \
    --wan_max_inflight_pinned_mib 4096 \
    --checkpointing_steps 50 \
    --checkpoint_full_state \
    --checkpoints_total_limit 1 \
    2>&1 | tee "$OUTPUT_DIR/train.log"
