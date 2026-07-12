#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

: "${MODELSCOPE_CACHE:?Load .env from the project root before running A4}"
: "${HF_HOME:?Load .env from the project root before running A4}"

PYTHON="$PROJECT_ROOT/.venv/bin/python"
SWIFT="$PROJECT_ROOT/.venv/bin/swift"
MODEL_SNAPSHOT="$MODELSCOPE_CACHE/models/AI-ModelScope--paligemma2-3b-pt-224/snapshots/master"
ADAPTER="$PROJECT_ROOT/outputs/a4/lora_smoke/checkpoint-2"
SOURCE="$PROJECT_ROOT/data/a2/audit_samples.jsonl"
EVAL_CONFIG="$PROJECT_ROOT/data/a2/eval_config.json"
RAW="$PROJECT_ROOT/outputs/a4/lora_smoke_reload_raw.jsonl"
ENRICHED="$PROJECT_ROOT/outputs/a4/lora_smoke_reload_predictions.jsonl"
SUMMARY="$PROJECT_ROOT/outputs/a4/lora_smoke_reload_metrics.json"
LOG="$PROJECT_ROOT/outputs/a4/lora_smoke_reload.log"

for path in \
  "$PYTHON" \
  "$SWIFT" \
  "$MODEL_SNAPSHOT/config.json" \
  "$ADAPTER/adapter_config.json" \
  "$ADAPTER/adapter_model.safetensors" \
  "$SOURCE" \
  "$EVAL_CONFIG" \
  "$PROJECT_ROOT/scripts/05_evaluate_vqa.py"; do
  if [[ ! -e "$path" ]]; then
    echo "error: required path does not exist: $path" >&2
    exit 2
  fi
done

for output in "$RAW" "$ENRICHED" "$SUMMARY" "$LOG"; do
  if [[ -e "$output" ]]; then
    echo "error: refusing to overwrite smoke reload artifact: $output" >&2
    exit 2
  fi
done

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
COMMAND=(
  "$SWIFT" infer
  --model "$MODEL_SNAPSHOT"
  --adapters "$ADAPTER"
  --template paligemma
  --val_dataset "$SOURCE"
  --data_seed 42
  --infer_backend pt
  --torch_dtype bfloat16
  --temperature 0
  --max_new_tokens 32
  --max_batch_size 1
  --result_path "$RAW"
)

{
  echo "mode: a4_lora_smoke_reload"
  echo "source: $SOURCE"
  echo "source_sha256: $(sha256sum "$SOURCE" | cut -d' ' -f1)"
  echo "model_snapshot: $MODEL_SNAPSHOT"
  echo "adapter: $ADAPTER"
  echo "adapter_config_sha256: $(sha256sum "$ADAPTER/adapter_config.json" | cut -d' ' -f1)"
  echo "adapter_model_sha256: $(sha256sum "$ADAPTER/adapter_model.safetensors" | cut -d' ' -f1)"
  printf 'command:'
  printf ' %q' "${COMMAND[@]}"
  printf '\n'
} | tee "$LOG"

"${COMMAND[@]}" 2>&1 | tee -a "$LOG"

EVAL_COMMAND=(
  "$PYTHON" "$PROJECT_ROOT/scripts/05_evaluate_vqa.py" "$RAW"
  --source "$SOURCE"
  --eval-config "$EVAL_CONFIG"
  --enriched-output "$ENRICHED"
  --summary-output "$SUMMARY"
  --show-samples 5
)
printf 'evaluation_command:' | tee -a "$LOG"
printf ' %q' "${EVAL_COMMAND[@]}" | tee -a "$LOG"
printf '\n' | tee -a "$LOG"
"${EVAL_COMMAND[@]}" 2>&1 | tee -a "$LOG"

echo "A4 LoRA smoke reload: PASS" | tee -a "$LOG"
echo "raw_predictions: $RAW" | tee -a "$LOG"
echo "enriched_predictions: $ENRICHED" | tee -a "$LOG"
echo "metrics: $SUMMARY" | tee -a "$LOG"
echo "log: $LOG" | tee -a "$LOG"
