#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

: "${MODELSCOPE_CACHE:?Load .env from the project root before running A4}"
: "${HF_HOME:?Load .env from the project root before running A4}"

PYTHON="$PROJECT_ROOT/.venv/bin/python"
SWIFT="$PROJECT_ROOT/.venv/bin/swift"
SOURCE="$PROJECT_ROOT/data/a2/train.jsonl"
MANIFEST="$PROJECT_ROOT/data/a2/manifest.json"
PREFLIGHT="$PROJECT_ROOT/outputs/a4/lora_target_preflight.json"
MODEL_SNAPSHOT="$MODELSCOPE_CACHE/models/AI-ModelScope--paligemma2-3b-pt-224/snapshots/master"
OUTPUT_DIR="$PROJECT_ROOT/outputs/a4/lora_smoke"
LOG="$PROJECT_ROOT/outputs/a4/lora_smoke_train.log"

for path in \
  "$PYTHON" \
  "$SWIFT" \
  "$SOURCE" \
  "$MANIFEST" \
  "$PREFLIGHT" \
  "$MODEL_SNAPSHOT/config.json" \
  "$MODEL_SNAPSHOT/model.safetensors.index.json" \
  "$MODEL_SNAPSHOT/model-00001-of-00002.safetensors" \
  "$MODEL_SNAPSHOT/model-00002-of-00002.safetensors"; do
  if [[ ! -e "$path" ]]; then
    echo "error: required path does not exist: $path" >&2
    exit 2
  fi
done

if [[ -e "$OUTPUT_DIR" || -e "$LOG" ]]; then
  echo "error: refusing to overwrite A4 smoke artifacts" >&2
  echo "output_dir: $OUTPUT_DIR" >&2
  echo "log: $LOG" >&2
  exit 2
fi

"$PYTHON" scripts/06_prepare_a2_data.py audit --manifest "$MANIFEST"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
COMMAND=(
  "$SWIFT" sft
  --model "$MODEL_SNAPSHOT"
  --template paligemma
  --dataset "$SOURCE"
  --split_dataset_ratio 0
  --dataset_shuffle true
  --data_seed 42
  --seed 42
  --torch_dtype bfloat16
  --train_type lora
  --tuner_backend peft
  --target_modules all-linear
  --freeze_vit true
  --freeze_aligner true
  --freeze_llm false
  --lora_rank 8
  --lora_alpha 32
  --lora_dropout 0.05
  --lora_bias none
  --lora_dtype float32
  --per_device_train_batch_size 1
  --gradient_accumulation_steps 8
  --max_steps 2
  --learning_rate 1e-4
  --optim adamw_torch
  --lr_scheduler_type constant
  --warmup_ratio 0
  --weight_decay 0
  --max_grad_norm 1
  --gradient_checkpointing false
  --max_length 8192
  --logging_strategy steps
  --logging_steps 1
  --logging_first_step true
  --eval_strategy no
  --save_strategy steps
  --save_steps 2
  --save_total_limit 1
  --save_only_model false
  --report_to none
  --dataloader_num_workers 0
  --dataset_num_proc 1
  --output_dir "$OUTPUT_DIR"
  --add_version false
)

mkdir -p "$PROJECT_ROOT/outputs/a4"
{
  echo "mode: a4_lora_smoke_train"
  echo "source: $SOURCE"
  echo "source_sha256: $(sha256sum "$SOURCE" | cut -d' ' -f1)"
  echo "preflight: $PREFLIGHT"
  echo "preflight_sha256: $(sha256sum "$PREFLIGHT" | cut -d' ' -f1)"
  echo "model_snapshot: $MODEL_SNAPSHOT"
  echo "model_config_sha256: $(sha256sum "$MODEL_SNAPSHOT/config.json" | cut -d' ' -f1)"
  echo "model_index_sha256: $(sha256sum "$MODEL_SNAPSHOT/model.safetensors.index.json" | cut -d' ' -f1)"
  echo "model_shard_1_sha256: $(sha256sum "$MODEL_SNAPSHOT/model-00001-of-00002.safetensors" | cut -d' ' -f1)"
  echo "model_shard_2_sha256: $(sha256sum "$MODEL_SNAPSHOT/model-00002-of-00002.safetensors" | cut -d' ' -f1)"
  echo "effective_batch_size: 1 * 8 * 1 = 8"
  echo "optimizer_steps: 2"
  echo "microbatches: 16"
  printf 'command:'
  printf ' %q' "${COMMAND[@]}"
  printf '\n'
} | tee "$LOG"

"${COMMAND[@]}" 2>&1 | tee -a "$LOG"

echo "A4 LoRA smoke training command completed" | tee -a "$LOG"
echo "output_dir: $OUTPUT_DIR" | tee -a "$LOG"
echo "log: $LOG" | tee -a "$LOG"
find "$OUTPUT_DIR" -maxdepth 2 -type f -printf 'artifact: %p\n' | sort | tee -a "$LOG"
