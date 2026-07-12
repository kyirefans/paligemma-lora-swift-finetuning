#!/usr/bin/env bash
set -euo pipefail

echo "== swift command =="
command -v swift

python - <<'PY'
import importlib.metadata as metadata

print(f'ms-swift {metadata.version("ms-swift")}')
PY

echo
echo "== pytorch and cuda =="
python - <<'PY'
import torch

print(f'PyTorch: {torch.__version__}')
print(f'PyTorch CUDA runtime: {torch.version.cuda}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'Device: {torch.cuda.get_device_name(0)}')
    print(f'bf16 supported: {torch.cuda.is_bf16_supported()}')
PY

echo
echo "== nvidia driver =="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "nvidia-smi not found"
fi

echo
echo "== key environment =="
printf 'MODEL_ID=%s\n' "${MODEL_ID:-AI-ModelScope/paligemma2-3b-pt-224}"
printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-0}"
printf 'MODELSCOPE_CACHE=%s\n' "${MODELSCOPE_CACHE:-}"
printf 'HF_HOME=%s\n' "${HF_HOME:-}"
