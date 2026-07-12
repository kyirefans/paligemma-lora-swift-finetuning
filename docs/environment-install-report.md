# Environment Installation Report

Date: 2026-07-10 (Asia/Shanghai)
Project: `/root/Desktop/paligemma-finetuning-swift`
Scope: Phase A1 environment setup only; no model weights, dataset samples, or training run were started.

## Result

The project environment is installed and validated in `.venv`. PyTorch can use the NVIDIA GPU and execute
bfloat16 matrix multiplication. SWIFT 3.12.6 contains registrations for the configured PaliGemma 2 model and
OK-VQA dataset, and all CLI fields used by the project scripts exist in the installed argument classes.

## Host

| Item | Value |
| --- | --- |
| OS | Ubuntu 22.04 |
| Kernel | 5.10.134-19.1.al8.x86_64 |
| glibc | 2.35 |
| GPU | NVIDIA RTX5880-Ada-48Q, 49152 MiB |
| NVIDIA driver | 570.172.18 |
| Driver CUDA capability | 12.8 |
| System `nvcc` | Not installed; not required because the PyTorch wheel provides its CUDA runtime |
| Free disk after installation | 68 GiB |
| `.venv` size | 7.6 GiB |

## Installed environment

| Package | Version |
| --- | --- |
| Python | 3.10.12 |
| PyTorch | 2.8.0+cu128 |
| torchvision | 0.23.0+cu128 |
| Triton | 3.4.0 |
| ms-swift | 3.12.6 |
| Transformers | 4.57.6 |
| ModelScope | 1.38.1 |
| Hugging Face Hub | 0.36.2 |
| Accelerate | 1.14.0 |
| PEFT | 0.18.1 |
| Datasets | 3.6.0 |
| TRL | 0.24.0 |
| NumPy | 2.2.6 |
| SciPy | 1.15.3 |
| PyArrow | 24.0.0 |
| Pillow | 11.3.0 |
| safetensors | 0.8.0 |
| sentencepiece | 0.2.1 |
| protobuf | 7.35.1 |

The CUDA 12.8 PyTorch wheel also installed its matching CUDA runtime, cuDNN, cuBLAS, NCCL, and related
libraries inside `.venv`.

## Project configuration changes

- Pinned the validated core stack in `requirements.txt`.
- Added a project-local `.env` and changed `.env.example` to use portable project-local model caches.
- Added `.cache/` to `.gitignore`.
- Updated the README with environment activation and rebuild commands.
- Replaced the invalid SWIFT 3.x inference backend name `transformers` with `pt`.
- Reworked `scripts/00_check_env.sh` because SWIFT 3.12.6 has no top-level `swift --version`; it now reports
  the package version plus PyTorch, CUDA, GPU, and bf16 status.

Configured caches:

```text
/root/Desktop/paligemma-finetuning-swift/.cache/modelscope
/root/Desktop/paligemma-finetuning-swift/.cache/huggingface
```

## Validation

| Check | Result |
| --- | --- |
| `python -m pip check` | PASS: no broken requirements |
| PyTorch CUDA detection | PASS: CUDA available on `cuda:0` |
| CUDA runtime | PASS: 12.8 |
| bf16 support | PASS |
| 512 x 512 bf16 CUDA matrix multiplication | PASS |
| `scripts/00_check_env.sh` | PASS |
| Shell script syntax (`bash -n`) | PASS |
| Python comparison script compilation | PASS |
| Training CLI fields used by smoke script | PASS: no missing fields |
| Inference CLI fields used by inference scripts | PASS: no missing fields |
| Configured inference backend | PASS: `pt` |
| PaliGemma 2 model registration | PASS: `AI-ModelScope/paligemma2-3b-pt-224` found in SWIFT registry |
| OK-VQA dataset registration | PASS: `swift/OK-VQA_train` found in SWIFT registry |
| Transformers PaliGemma model/processor imports | PASS |
| ModelScope SDK model metadata query | PASS |
| ModelScope SDK dataset metadata query | PASS |
| ModelScope model page | PASS: HTTP 200 |
| ModelScope dataset page | PASS: HTTP 200 |

## Revalidation and directory audit

An independent local revalidation was completed after the initial install:

- `.venv/bin/python` resolves to the project virtual environment and reports Python 3.10.12 with system site
  packages disabled.
- `python -m pip check`, all shell syntax checks, Python compilation/lint, CUDA detection, bf16 support, and a
  512 x 512 bf16 CUDA matrix multiplication passed.
- Every CLI field used by the training and inference scripts exists in the installed `TrainArguments` or
  `InferArguments` dataclass.
- The installed SWIFT source contains registrations for both
  `AI-ModelScope/paligemma2-3b-pt-224` and `swift/OK-VQA_train`.
- `.env` contains the same variable set as `.env.example`; its only functional differences are resolved absolute
  paths for the two project-local caches.
- The model cache is still empty and `outputs/` contains only `.gitkeep`, so no checkpoint, dataset, inference, or
  training work was started during A1.

The audit also corrected stale executable examples in `docs/course-design.md`, marked the custom JSONL image as
an explicit placeholder, completed the README layout, and advanced the phase status from “not started” to
“A1 in progress.”

Host tooling note: `user.max_user_namespaces=0` prevents Bubblewrap-based workspace sandboxes from starting and
causes the misleading error `No space left on device`. Disk space and inode availability are healthy, and direct
project commands are unaffected; this is not a Python, CUDA, or SWIFT dependency failure.

## Use

```bash
cd /root/Desktop/paligemma-finetuning-swift
source .venv/bin/activate
set -a
source .env
set +a
bash scripts/00_check_env.sh
```

This environment setup did not download the 3B checkpoint or launch inference or training. On 2026-07-10, the
user later chose to skip the A1 reading-card gate and explicitly advanced the project to A2; the subsequent smoke
baseline is documented separately in `docs/a2-baseline-report.md`.
