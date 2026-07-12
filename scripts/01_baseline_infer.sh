#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="${MODEL_ID:-AI-ModelScope/paligemma2-3b-pt-224}"
BASELINE_VAL_DATASET="${BASELINE_VAL_DATASET:-swift/OK-VQA_train#50}"
DATA_SEED="${DATA_SEED:-42}"
INFER_BACKEND="${INFER_BACKEND:-pt}"
TEMPERATURE="${TEMPERATURE:-0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
BASELINE_RESULT_PATH="${BASELINE_RESULT_PATH:-outputs/paligemma2_baseline_okvqa_50.jsonl}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

mkdir -p "$OUTPUT_DIR"

swift infer \
  --model "$MODEL_ID" \
  --val_dataset "$BASELINE_VAL_DATASET" \
  --data_seed "$DATA_SEED" \
  --infer_backend "$INFER_BACKEND" \
  --temperature "$TEMPERATURE" \
  --max_new_tokens "$MAX_NEW_TOKENS" \
  --max_batch_size "$MAX_BATCH_SIZE" \
  --result_path "$BASELINE_RESULT_PATH"
