#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="${MODEL_ID:-AI-ModelScope/paligemma2-3b-pt-224}"
LORA_TRAIN_DATASET="${LORA_TRAIN_DATASET:-swift/OK-VQA_train#200}"
SPLIT_DATASET_RATIO="${SPLIT_DATASET_RATIO:-0.05}"
DATA_SEED="${DATA_SEED:-42}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
LORA_RANK="${LORA_RANK:-8}"
LORA_ALPHA="${LORA_ALPHA:-32}"
TARGET_MODULES="${TARGET_MODULES:-all-linear}"
FREEZE_VIT="${FREEZE_VIT:-true}"
FREEZE_ALIGNER="${FREEZE_ALIGNER:-true}"
FREEZE_LLM="${FREEZE_LLM:-false}"
EVAL_STEPS="${EVAL_STEPS:-20}"
SAVE_STEPS="${SAVE_STEPS:-20}"
LOGGING_STEPS="${LOGGING_STEPS:-5}"
LORA_OUTPUT_DIR="${LORA_OUTPUT_DIR:-outputs/paligemma2_okvqa_lora_smoke}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

mkdir -p "$LORA_OUTPUT_DIR"

swift sft \
  --model "$MODEL_ID" \
  --train_type lora \
  --dataset "$LORA_TRAIN_DATASET" \
  --split_dataset_ratio "$SPLIT_DATASET_RATIO" \
  --data_seed "$DATA_SEED" \
  --torch_dtype "$TORCH_DTYPE" \
  --num_train_epochs "$NUM_TRAIN_EPOCHS" \
  --per_device_train_batch_size "$PER_DEVICE_TRAIN_BATCH_SIZE" \
  --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" \
  --learning_rate "$LEARNING_RATE" \
  --lora_rank "$LORA_RANK" \
  --lora_alpha "$LORA_ALPHA" \
  --target_modules "$TARGET_MODULES" \
  --freeze_vit "$FREEZE_VIT" \
  --freeze_aligner "$FREEZE_ALIGNER" \
  --freeze_llm "$FREEZE_LLM" \
  --eval_steps "$EVAL_STEPS" \
  --save_steps "$SAVE_STEPS" \
  --logging_steps "$LOGGING_STEPS" \
  --output_dir "$LORA_OUTPUT_DIR"
