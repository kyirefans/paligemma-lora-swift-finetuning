#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: bash scripts/07_a2_base_infer.sh {controlled|dev|test}" >&2
  exit 2
fi

MODE="$1"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON="$PROJECT_ROOT/.venv/bin/python"
SWIFT="$PROJECT_ROOT/.venv/bin/swift"
PREPARE_SCRIPT="$PROJECT_ROOT/scripts/06_prepare_a2_data.py"
EVALUATE_SCRIPT="$PROJECT_ROOT/scripts/05_evaluate_vqa.py"
EVAL_CONFIG="$PROJECT_ROOT/data/a2/eval_config.json"

for path in "$PYTHON" "$SWIFT" "$PREPARE_SCRIPT" "$EVALUATE_SCRIPT" "$EVAL_CONFIG"; do
  if [[ ! -e "$path" ]]; then
    echo "error: required path does not exist: $path" >&2
    exit 2
  fi
done

case "$MODE" in
  controlled)
    SOURCE="$PROJECT_ROOT/data/a2/audit_samples.jsonl"
    RAW="$PROJECT_ROOT/outputs/a2/base_controlled_raw.jsonl"
    ENRICHED="$PROJECT_ROOT/outputs/a2/base_controlled_predictions.jsonl"
    SUMMARY="$PROJECT_ROOT/outputs/a2/base_controlled_metrics.json"
    LOG="$PROJECT_ROOT/outputs/a2/base_controlled.log"
    SHOW_SAMPLES=5
    ;;
  dev)
    SOURCE="$PROJECT_ROOT/data/a2/dev.jsonl"
    RAW="$PROJECT_ROOT/outputs/a2/base_dev_raw.jsonl"
    ENRICHED="$PROJECT_ROOT/outputs/a2/base_dev_predictions.jsonl"
    SUMMARY="$PROJECT_ROOT/outputs/a2/base_dev_metrics.json"
    LOG="$PROJECT_ROOT/outputs/a2/base_dev.log"
    SHOW_SAMPLES=20
    ;;
  test)
    SOURCE="$PROJECT_ROOT/data/a2/test.jsonl"
    RAW="$PROJECT_ROOT/outputs/a2/base_test_raw.jsonl"
    ENRICHED="$PROJECT_ROOT/outputs/a2/base_test_predictions.jsonl"
    SUMMARY="$PROJECT_ROOT/outputs/a2/base_test_metrics.json"
    LOG="$PROJECT_ROOT/outputs/a2/base_test.log"
    SHOW_SAMPLES=0
    ;;
  *)
    echo "error: mode must be controlled, dev, or test" >&2
    exit 2
    ;;
esac

if [[ ! -f "$SOURCE" ]]; then
  echo "error: source split does not exist: $SOURCE" >&2
  exit 2
fi

for output in "$RAW" "$ENRICHED" "$SUMMARY" "$LOG"; do
  if [[ -e "$output" ]]; then
    echo "error: refusing to overwrite existing run artifact: $output" >&2
    exit 2
  fi
done

"$PYTHON" "$PREPARE_SCRIPT" audit --manifest "$PROJECT_ROOT/data/a2/manifest.json"

"$PYTHON" - "$EVAL_CONFIG" <<'PY'
import json
import sys

path = sys.argv[1]
with open(path, encoding="utf-8") as handle:
    config = json.load(handle)

expected = {
    "model_id": "AI-ModelScope/paligemma2-3b-pt-224",
    "model_revision": "master",
    "data_seed": 42,
    "infer_backend": "pt",
    "torch_dtype": "bfloat16",
    "temperature": 0.0,
    "max_new_tokens": 32,
    "max_batch_size": 1,
    "template": "paligemma",
}
actual = {
    "model_id": config.get("model_id"),
    "model_revision": config.get("model_revision"),
    **{key: config.get("inference", {}).get(key) for key in expected if key not in {"model_id", "model_revision"}},
}
if actual != expected:
    raise SystemExit(f"error: eval config is not the frozen A2 configuration\nexpected={expected}\nactual={actual}")
print(f"eval_config: {path}")
PY

mkdir -p "$PROJECT_ROOT/outputs/a2"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$PROJECT_ROOT/.cache/modelscope}"
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/.cache/huggingface}"

MODEL_SNAPSHOT="$MODELSCOPE_CACHE/models/AI-ModelScope--paligemma2-3b-pt-224/snapshots/master"
MODEL_FILES=(
  config.json
  preprocessor_config.json
  tokenizer.json
  model.safetensors.index.json
  model-00001-of-00002.safetensors
  model-00002-of-00002.safetensors
)
for model_file in "${MODEL_FILES[@]}"; do
  if [[ ! -f "$MODEL_SNAPSHOT/$model_file" ]]; then
    echo "error: frozen model file does not exist: $MODEL_SNAPSHOT/$model_file" >&2
    exit 2
  fi
done
MODEL_SHA256_BEFORE=()
for model_file in "${MODEL_FILES[@]}"; do
  MODEL_SHA256_BEFORE+=("$(sha256sum "$MODEL_SNAPSHOT/$model_file" | cut -d' ' -f1)")
done

COMMAND=(
  "$SWIFT" infer
  --model AI-ModelScope/paligemma2-3b-pt-224
  --model_revision master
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
  echo "mode: $MODE"
  echo "source: $SOURCE"
  echo "source_sha256: $(sha256sum "$SOURCE" | cut -d' ' -f1)"
  echo "eval_config_sha256: $(sha256sum "$EVAL_CONFIG" | cut -d' ' -f1)"
  echo "model_snapshot: $MODEL_SNAPSHOT"
  for index in "${!MODEL_FILES[@]}"; do
    echo "model_file_sha256: ${MODEL_SHA256_BEFORE[$index]}  ${MODEL_FILES[$index]}"
  done
  echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
  printf 'command:'
  printf ' %q' "${COMMAND[@]}"
  printf '\n'
} | tee "$LOG"

"${COMMAND[@]}" 2>&1 | tee -a "$LOG"

for index in "${!MODEL_FILES[@]}"; do
  model_file="${MODEL_FILES[$index]}"
  sha256_after="$(sha256sum "$MODEL_SNAPSHOT/$model_file" | cut -d' ' -f1)"
  if [[ "$sha256_after" != "${MODEL_SHA256_BEFORE[$index]}" ]]; then
    echo "error: frozen model file changed during inference: $model_file" | tee -a "$LOG" >&2
    exit 2
  fi
done
echo "model_file_sha256_postcheck: PASS" | tee -a "$LOG"

EVAL_COMMAND=(
  "$PYTHON" "$EVALUATE_SCRIPT" "$RAW"
  --source "$SOURCE"
  --eval-config "$EVAL_CONFIG"
  --enriched-output "$ENRICHED"
  --summary-output "$SUMMARY"
  --show-samples "$SHOW_SAMPLES"
)

printf 'evaluation_command:' | tee -a "$LOG"
printf ' %q' "${EVAL_COMMAND[@]}" | tee -a "$LOG"
printf '\n' | tee -a "$LOG"
"${EVAL_COMMAND[@]}" 2>&1 | tee -a "$LOG"

echo "run complete: $MODE"
echo "raw predictions: $RAW"
echo "enriched predictions: $ENRICHED"
echo "metrics: $SUMMARY"
echo "log: $LOG"
