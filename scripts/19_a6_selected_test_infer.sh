#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

: "${MODELSCOPE_CACHE:?Load .env from the project root before running A6}"
: "${HF_HOME:?Load .env from the project root before running A6}"

PYTHON="$PROJECT_ROOT/.venv/bin/python"
SWIFT="$PROJECT_ROOT/.venv/bin/swift"
MODEL_SNAPSHOT="$MODELSCOPE_CACHE/models/AI-ModelScope--paligemma2-3b-pt-224/snapshots/master"
ADAPTER="$PROJECT_ROOT/outputs/a4/lora_formal_all_linear/checkpoint-125"
SOURCE="$PROJECT_ROOT/data/a2/test.jsonl"
MANIFEST="$PROJECT_ROOT/data/a2/manifest.json"
EVAL_CONFIG="$PROJECT_ROOT/data/a2/eval_config.json"
ALL_DEV_METRICS="$PROJECT_ROOT/outputs/a4/formal_all_linear_dev_metrics.json"
ATTN_DEV_METRICS="$PROJECT_ROOT/outputs/a5/formal_attention_only_dev_metrics.json"
SELECTION="$PROJECT_ROOT/outputs/a6/model_selection_pretest.json"
METADATA="$PROJECT_ROOT/outputs/a6/formal_all_linear_test_run_metadata.json"
RAW="$PROJECT_ROOT/outputs/a6/formal_all_linear_test_raw.jsonl"
ENRICHED="$PROJECT_ROOT/outputs/a6/formal_all_linear_test_predictions.jsonl"
SUMMARY="$PROJECT_ROOT/outputs/a6/formal_all_linear_test_metrics.json"
LOG="$PROJECT_ROOT/outputs/a6/formal_all_linear_test.log"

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
  "$ALL_DEV_METRICS" "$ATTN_DEV_METRICS" \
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
    echo "error: refusing to overwrite formal selected-model test artifact: $output" >&2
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
assert isinstance(target, str) and "language_model" in target, target
for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
    assert name in target, target
PY

mkdir -p "$PROJECT_ROOT/outputs/a6"
"$PYTHON" - \
  "$SELECTION" "$ADAPTER" "$ALL_DEV_METRICS" "$ATTN_DEV_METRICS" \
  "$SOURCE" "$EVAL_CONFIG" <<'PY'
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

selection, adapter, all_metrics, attn_metrics, source, eval_config = map(Path, sys.argv[1:])

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

all_data = json.loads(all_metrics.read_text(encoding="utf-8"))
attn_data = json.loads(attn_metrics.read_text(encoding="utf-8"))
assert all_data["normalized_exact_match"]["value"] == 0.39
assert round(all_data["vqa_accuracy"]["value"], 3) == 0.513
assert attn_data["normalized_exact_match"]["value"] == 0.34
assert round(attn_data["vqa_accuracy"]["value"], 3) == 0.466

record = {
    "schema_version": 1,
    "status": "model_frozen_before_lora_test_generation",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "selection_rule": {
        "primary": "highest normalized exact match on frozen dev",
        "secondary": "official VQA accuracy on frozen dev",
        "efficiency": "reported as a tradeoff, not the primary selection objective",
    },
    "selected_model": {
        "name": "formal_all_linear_checkpoint_125",
        "adapter": str(adapter.resolve()),
        "adapter_model_sha256": digest(adapter / "adapter_model.safetensors"),
        "checkpoint_step": 125,
        "dev_normalized_exact_match": 0.39,
        "dev_vqa_accuracy": 0.513,
    },
    "ablation_not_selected": {
        "name": "formal_attention_only_checkpoint_125",
        "dev_normalized_exact_match": 0.34,
        "dev_vqa_accuracy": 0.466,
        "role": "dev-only efficiency ablation",
    },
    "evidence": {
        "all_linear_dev_metrics": {"path": str(all_metrics.resolve()), "sha256": digest(all_metrics)},
        "attention_only_dev_metrics": {"path": str(attn_metrics.resolve()), "sha256": digest(attn_metrics)},
        "frozen_test_source": {"path": str(source.resolve()), "sha256": digest(source)},
        "eval_config": {"path": str(eval_config.resolve()), "sha256": digest(eval_config)},
    },
    "test_policy": {
        "lora_test_metrics_used_for_selection": False,
        "attention_only_test_inference_planned": False,
        "selected_model_test_inference_planned": True,
    },
}

if selection.exists():
    existing = json.loads(selection.read_text(encoding="utf-8"))
    for key in ("status", "selection_rule", "selected_model", "ablation_not_selected", "evidence", "test_policy"):
        assert existing[key] == record[key], key
    print(f"pretest model selection manifest: REUSED {selection}")
else:
    selection.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"pretest model selection manifest: CREATED {selection}")
print(f"pretest model selection sha256: {digest(selection)}")
PY

"$PYTHON" scripts/15_create_run_metadata.py \
  --name formal_all_linear_checkpoint_125_test \
  --role frozen_test_generation_after_model_selection \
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
  echo "mode: a6_formal_selected_all_linear_test"
  echo "selection_manifest: $SELECTION"
  echo "selection_manifest_sha256: $(sha256sum "$SELECTION" | cut -d' ' -f1)"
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
    echo "error: frozen base model changed during test inference: $model_file" | tee -a "$LOG" >&2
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
)
printf 'evaluation_command:' | tee -a "$LOG"
printf ' %q' "${EVAL_COMMAND[@]}" | tee -a "$LOG"
printf '\n' | tee -a "$LOG"
"${EVAL_COMMAND[@]}" 2>&1 | tee -a "$LOG"

if [[ "$(wc -l < "$RAW")" -ne 300 || "$(wc -l < "$ENRICHED")" -ne 300 ]]; then
  echo "error: formal selected-model test prediction row count is not 300" | tee -a "$LOG" >&2
  exit 2
fi

echo "A6 formal selected all-linear test inference: PASS" | tee -a "$LOG"
echo "selection_manifest: $SELECTION" | tee -a "$LOG"
echo "raw_predictions: $RAW" | tee -a "$LOG"
echo "enriched_predictions: $ENRICHED" | tee -a "$LOG"
echo "metrics: $SUMMARY" | tee -a "$LOG"
echo "log: $LOG" | tee -a "$LOG"
