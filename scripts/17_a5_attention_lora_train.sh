#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

: "${MODELSCOPE_CACHE:?Load .env from the project root before running A5}"
: "${HF_HOME:?Load .env from the project root before running A5}"

PYTHON="$PROJECT_ROOT/.venv/bin/python"
SWIFT="$PROJECT_ROOT/.venv/bin/swift"
TRAIN="$PROJECT_ROOT/data/a2/train.jsonl"
DEV="$PROJECT_ROOT/data/a2/dev.jsonl"
MANIFEST="$PROJECT_ROOT/data/a2/manifest.json"
PREFLIGHT="$PROJECT_ROOT/outputs/a5/attention_only_target_preflight.json"
MODEL_SNAPSHOT="$MODELSCOPE_CACHE/models/AI-ModelScope--paligemma2-3b-pt-224/snapshots/master"
OUTPUT_DIR="$PROJECT_ROOT/outputs/a5/lora_formal_attention_only"
LOG="$PROJECT_ROOT/outputs/a5/lora_formal_attention_only_train.log"
GPU_LOG="$PROJECT_ROOT/outputs/a5/lora_formal_attention_only_gpu.csv"

MODEL_FILES=(
  config.json
  preprocessor_config.json
  tokenizer.json
  model.safetensors.index.json
  model-00001-of-00002.safetensors
  model-00002-of-00002.safetensors
)

for path in \
  "$PYTHON" \
  "$SWIFT" \
  "$TRAIN" \
  "$DEV" \
  "$MANIFEST" \
  "$PREFLIGHT"; do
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

if [[ -e "$OUTPUT_DIR" || -e "$LOG" || -e "$GPU_LOG" ]]; then
  echo "error: refusing to overwrite A5 attention-only artifacts" >&2
  echo "output_dir: $OUTPUT_DIR" >&2
  echo "log: $LOG" >&2
  echo "gpu_log: $GPU_LOG" >&2
  exit 2
fi
if ! command -v nvidia-smi >/dev/null; then
  echo "error: nvidia-smi is required for the formal GPU monitor" >&2
  exit 2
fi

"$PYTHON" scripts/06_prepare_a2_data.py audit --manifest "$MANIFEST"

TARGET_REGEX="$("$PYTHON" - "$PREFLIGHT" <<'PY'
import json
import sys

data = json.load(open(sys.argv[1], encoding="utf-8"))
expected = ["q_proj", "k_proj", "v_proj", "o_proj"]
assert data["config"]["target_modules"] == expected, data["config"]["target_modules"]
assert data["config"]["target_scope"] == "language_model"
assert data["parameters"]["trainable"] == 3_194_880
assert data["parameters"]["trainable_tensor_count"] == 208
assert data["parameters"]["decoder_layer_ids"] == list(range(26))
assert set(data["parameters"]["by_linear_type"]) == set(expected)
assert data["checks"]["only_lora_A_and_B_are_trainable"] is True
assert data["checks"]["vision_tower_is_frozen"] is True
assert data["checks"]["multimodal_projector_is_frozen"] is True
print(data["config"]["target_regex"])
PY
)"

MODEL_SHA256_BEFORE=()
for model_file in "${MODEL_FILES[@]}"; do
  MODEL_SHA256_BEFORE+=("$(sha256sum "$MODEL_SNAPSHOT/$model_file" | cut -d' ' -f1)")
done

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
COMMAND=(
  "$SWIFT" sft
  --model "$MODEL_SNAPSHOT"
  --template paligemma
  --dataset "$TRAIN"
  --val_dataset "$DEV"
  --split_dataset_ratio 0
  --dataset_shuffle true
  --val_dataset_shuffle false
  --data_seed 42
  --seed 42
  --strict true
  --load_from_cache_file false
  --torch_dtype bfloat16
  --train_type lora
  --tuner_backend peft
  --target_regex "$TARGET_REGEX"
  --freeze_vit true
  --freeze_aligner true
  --freeze_llm false
  --lora_rank 8
  --lora_alpha 32
  --lora_dropout 0.05
  --lora_bias none
  --lora_dtype float32
  --per_device_train_batch_size 1
  --per_device_eval_batch_size 1
  --gradient_accumulation_steps 8
  --max_steps 125
  --learning_rate 1e-4
  --optim adamw_torch
  --lr_scheduler_type linear
  --warmup_steps 5
  --weight_decay 0
  --max_grad_norm 1
  --gradient_checkpointing false
  --max_length 8192
  --logging_strategy steps
  --logging_steps 1
  --logging_first_step true
  --eval_strategy steps
  --eval_steps 25
  --prediction_loss_only true
  --save_strategy steps
  --save_steps 25
  --save_total_limit 5
  --save_only_model false
  --load_best_model_at_end false
  --report_to none
  --dataloader_num_workers 0
  --dataset_num_proc 1
  --output_dir "$OUTPUT_DIR"
  --add_version false
)

mkdir -p "$PROJECT_ROOT/outputs/a5"
{
  echo "mode: a5_lora_formal_attention_only"
  echo "controlled_variable: target modules only"
  echo "treatment: q_proj k_proj v_proj o_proj in language_model"
  echo "reference_run: $PROJECT_ROOT/outputs/a4/lora_formal_all_linear/checkpoint-125"
  echo "train: $TRAIN"
  echo "train_sha256: $(sha256sum "$TRAIN" | cut -d' ' -f1)"
  echo "dev: $DEV"
  echo "dev_sha256: $(sha256sum "$DEV" | cut -d' ' -f1)"
  echo "a2_manifest_sha256: $(sha256sum "$MANIFEST" | cut -d' ' -f1)"
  echo "preflight: $PREFLIGHT"
  echo "preflight_sha256: $(sha256sum "$PREFLIGHT" | cut -d' ' -f1)"
  echo "target_regex: $TARGET_REGEX"
  echo "model_snapshot: $MODEL_SNAPSHOT"
  for index in "${!MODEL_FILES[@]}"; do
    echo "model_file_sha256: ${MODEL_SHA256_BEFORE[$index]}  ${MODEL_FILES[$index]}"
  done
  echo "effective_batch_size: 1 * 8 * 1 = 8"
  echo "optimizer_steps: 125"
  echo "microbatches: 1000"
  echo "checkpoint_selection: fixed checkpoint-125"
  printf 'command:'
  printf ' %q' "${COMMAND[@]}"
  printf '\n'
} | tee "$LOG"

GPU_MONITOR_PID=""
stop_gpu_monitor() {
  if [[ -n "$GPU_MONITOR_PID" ]]; then
    kill "$GPU_MONITOR_PID" 2>/dev/null || true
    wait "$GPU_MONITOR_PID" 2>/dev/null || true
    GPU_MONITOR_PID=""
  fi
}
trap stop_gpu_monitor EXIT INT TERM

nvidia-smi \
  --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
  --format=csv \
  -l 1 >"$GPU_LOG" &
GPU_MONITOR_PID=$!
echo "gpu_monitor_pid: $GPU_MONITOR_PID" | tee -a "$LOG"
echo "gpu_monitor_log: $GPU_LOG" | tee -a "$LOG"

"${COMMAND[@]}" 2>&1 | tee -a "$LOG"

stop_gpu_monitor
trap - EXIT INT TERM
echo "gpu_monitor_sha256: $(sha256sum "$GPU_LOG" | cut -d' ' -f1)" | tee -a "$LOG"

for index in "${!MODEL_FILES[@]}"; do
  model_file="${MODEL_FILES[$index]}"
  sha256_after="$(sha256sum "$MODEL_SNAPSHOT/$model_file" | cut -d' ' -f1)"
  if [[ "$sha256_after" != "${MODEL_SHA256_BEFORE[$index]}" ]]; then
    echo "error: frozen base model changed during formal training: $model_file" | tee -a "$LOG" >&2
    exit 2
  fi
done
echo "model_file_sha256_postcheck: PASS" | tee -a "$LOG"

for step in 25 50 75 100 125; do
  checkpoint="$OUTPUT_DIR/checkpoint-$step"
  for artifact in adapter_config.json adapter_model.safetensors trainer_state.json optimizer.pt scheduler.pt; do
    if [[ ! -f "$checkpoint/$artifact" ]]; then
      echo "error: missing formal checkpoint artifact: $checkpoint/$artifact" | tee -a "$LOG" >&2
      exit 2
    fi
  done
  "$PYTHON" - "$checkpoint/adapter_config.json" "$TARGET_REGEX" <<'PY'
import json
import sys

config = json.load(open(sys.argv[1], encoding="utf-8"))
assert config["target_modules"] == sys.argv[2], config["target_modules"]
assert config["r"] == 8
assert config["lora_alpha"] == 32
assert config["lora_dropout"] == 0.05
assert config["bias"] == "none"
PY
  echo "checkpoint: $step" | tee -a "$LOG"
  echo "  adapter_config_sha256: $(sha256sum "$checkpoint/adapter_config.json" | cut -d' ' -f1)" | tee -a "$LOG"
  echo "  adapter_model_sha256: $(sha256sum "$checkpoint/adapter_model.safetensors" | cut -d' ' -f1)" | tee -a "$LOG"
  echo "  trainer_state_sha256: $(sha256sum "$checkpoint/trainer_state.json" | cut -d' ' -f1)" | tee -a "$LOG"
done

FINAL_STATE="$OUTPUT_DIR/checkpoint-125/trainer_state.json"
"$PYTHON" -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["global_step"] == 125, d["global_step"]; print("final_global_step: 125")' "$FINAL_STATE" | tee -a "$LOG"

echo "A5 formal attention-only training: PASS" | tee -a "$LOG"
echo "primary_checkpoint: $OUTPUT_DIR/checkpoint-125" | tee -a "$LOG"
echo "output_dir: $OUTPUT_DIR" | tee -a "$LOG"
echo "gpu_log: $GPU_LOG" | tee -a "$LOG"
echo "log: $LOG" | tee -a "$LOG"
