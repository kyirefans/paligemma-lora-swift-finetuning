#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

: "${MODELSCOPE_CACHE:?Load .env from the project root before running A5}"
: "${HF_HOME:?Load .env from the project root before running A5}"

PYTHON="$PROJECT_ROOT/.venv/bin/python"
SWIFT="$PROJECT_ROOT/.venv/bin/swift"
MODEL_SNAPSHOT="$MODELSCOPE_CACHE/models/AI-ModelScope--paligemma2-3b-pt-224/snapshots/master"
ADAPTER="$PROJECT_ROOT/outputs/a5/lora_formal_attention_only/checkpoint-125"
SOURCE="$PROJECT_ROOT/data/a2/dev.jsonl"
MANIFEST="$PROJECT_ROOT/data/a2/manifest.json"
EVAL_CONFIG="$PROJECT_ROOT/data/a2/eval_config.json"
METADATA="$PROJECT_ROOT/outputs/a5/formal_attention_only_dev_run_metadata.json"
RAW="$PROJECT_ROOT/outputs/a5/formal_attention_only_dev_raw.jsonl"
ENRICHED="$PROJECT_ROOT/outputs/a5/formal_attention_only_dev_predictions.jsonl"
SUMMARY="$PROJECT_ROOT/outputs/a5/formal_attention_only_dev_metrics.json"
LOG="$PROJECT_ROOT/outputs/a5/formal_attention_only_dev.log"

MODEL_FILES=(
  config.json
  preprocessor_config.json
  tokenizer.json
  model.safetensors.index.json
  model-00001-of-00002.safetensors
  model-00002-of-00002.safetensors
)

for path in \
  "$PYTHON" "$SWIFT" "$SOURCE" "$MANIFEST" "$EVAL_CONFIG" \
  "$ADAPTER/adapter_config.json" "$ADAPTER/adapter_model.safetensors" \
  "$ADAPTER/trainer_state.json" "$ADAPTER/args.json" \
  "$PROJECT_ROOT/scripts/05_evaluate_vqa.py" \
  "$PROJECT_ROOT/scripts/15_create_run_metadata.py"; do
  if [[ ! -e "$path" ]]; then
    echo "error: required path does not exist: $path" >&2
    exit 2
  fi
done
for model_file in "${MODEL_FILES[@]}"; do
  if [[ ! -f "$MODEL_SNAPSHOT/$model_file" ]]; then
    echo "error: frozen model file does not exist: $MODEL_SNAPSHOT/$model_file" >&2
    exit 2
  fi
done
for output in "$METADATA" "$RAW" "$ENRICHED" "$SUMMARY" "$LOG"; do
  if [[ -e "$output" ]]; then
    echo "error: refusing to overwrite formal attention-only dev artifact: $output" >&2
    exit 2
  fi
done

"$PYTHON" scripts/06_prepare_a2_data.py audit --manifest "$MANIFEST"
"$PYTHON" - "$ADAPTER/trainer_state.json" "$ADAPTER/adapter_config.json" <<'PY'
import json
import sys

state = json.load(open(sys.argv[1], encoding="utf-8"))
config = json.load(open(sys.argv[2], encoding="utf-8"))
assert state["global_step"] == 125, state["global_step"]
target = config["target_modules"]
assert isinstance(target, str), target
for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
    assert name in target, target
for name in ("gate_proj", "up_proj", "down_proj", "vision_tower"):
    assert name not in target, target
PY

"$PYTHON" scripts/15_create_run_metadata.py \
  --name formal_attention_only_checkpoint_125_dev \
  --role frozen_dev_generation \
  --base-model "$MODEL_SNAPSHOT" \
  --adapter "$ADAPTER" \
  --source "$SOURCE" \
  --eval-config "$EVAL_CONFIG" \
  --output "$METADATA"

MODEL_SHA256_BEFORE=()
for model_file in "${MODEL_FILES[@]}"; do
  MODEL_SHA256_BEFORE+=("$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["base_model"]["files"][sys.argv[2]]["sha256"])' "$METADATA" "$model_file")")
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
  echo "mode: a5_formal_attention_only_dev"
  echo "source: $SOURCE"
  echo "source_sha256: $(sha256sum "$SOURCE" | cut -d' ' -f1)"
  echo "adapter: $ADAPTER"
  echo "adapter_model_sha256: $(sha256sum "$ADAPTER/adapter_model.safetensors" | cut -d' ' -f1)"
  echo "run_metadata: $METADATA"
  echo "run_metadata_sha256: $(sha256sum "$METADATA" | cut -d' ' -f1)"
  printf 'command:'
  printf ' %q' "${COMMAND[@]}"
  printf '\n'
} | tee "$LOG"

"${COMMAND[@]}" 2>&1 | tee -a "$LOG"

for index in "${!MODEL_FILES[@]}"; do
  model_file="${MODEL_FILES[$index]}"
  sha256_after="$(sha256sum "$MODEL_SNAPSHOT/$model_file" | cut -d' ' -f1)"
  if [[ "$sha256_after" != "${MODEL_SHA256_BEFORE[$index]}" ]]; then
    echo "error: frozen base model changed during dev inference: $model_file" | tee -a "$LOG" >&2
    exit 2
  fi
done
echo "model_file_sha256_postcheck: PASS" | tee -a "$LOG"

EVAL_COMMAND=(
  "$PYTHON" "$PROJECT_ROOT/scripts/05_evaluate_vqa.py" "$RAW"
  --source "$SOURCE"
  --eval-config "$EVAL_CONFIG"
  --run-metadata "$METADATA"
  --enriched-output "$ENRICHED"
  --summary-output "$SUMMARY"
  --show-samples 20
)
printf 'evaluation_command:' | tee -a "$LOG"
printf ' %q' "${EVAL_COMMAND[@]}" | tee -a "$LOG"
printf '\n' | tee -a "$LOG"
"${EVAL_COMMAND[@]}" 2>&1 | tee -a "$LOG"

if [[ "$(wc -l < "$RAW")" -ne 200 || "$(wc -l < "$ENRICHED")" -ne 200 ]]; then
  echo "error: formal attention-only dev prediction row count is not 200" | tee -a "$LOG" >&2
  exit 2
fi

echo "A5 formal attention-only dev inference: PASS" | tee -a "$LOG"
echo "raw_predictions: $RAW" | tee -a "$LOG"
echo "enriched_predictions: $ENRICHED" | tee -a "$LOG"
echo "metrics: $SUMMARY" | tee -a "$LOG"
echo "log: $LOG" | tee -a "$LOG"
