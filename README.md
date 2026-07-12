# paligemma-lora-swift-finetuning

A researcher-led, reproducible LoRA fine-tuning study of
`AI-ModelScope/paligemma2-3b-pt-224` on OK-VQA using MS-SWIFT and PEFT.

The repository covers the complete experimental chain:

```text
raw OK-VQA data
→ deterministic image-grouped train/dev/test split
→ frozen base evaluation
→ real batch and suffix-loss tracing
→ all-linear LoRA training
→ attention-only ablation
→ pre-test model selection
→ frozen test evaluation and paired error analysis
```

The project is designed for learning and experimental auditability. Read
[`AGENTS.md`](AGENTS.md) for the researcher/mentor collaboration rules and
[`summry.md`](summry.md) for the complete experiment report.

## Main result

The selected model was the all-linear LoRA adapter at checkpoint 125. It was
selected using the frozen dev split before any LoRA test inference.

| Frozen test metric | Base | All-linear LoRA | Absolute gain |
|---|---:|---:|---:|
| Raw exact match | 0.2367 | 0.4333 | +0.1967 |
| Normalized exact match | 0.2400 | **0.4467** | **+0.2067** |
| VQA accuracy | 0.3480 | **0.5673** | **+0.2193** |

The result is specific to one image-disjoint OK-VQA split, one seed, and 1000
training samples. It does not establish transfer to other VQA datasets or a
general increase in multimodal world knowledge.

## Data and artifact policy

This Git repository intentionally contains no:

- credentials or local `.env` values;
- downloaded datasets or images;
- ModelScope/Hugging Face caches;
- virtual environment;
- generated predictions or training logs;
- checkpoints, adapters, or base-model weights.

Only source code, tests, documentation, and the safe `.env.example` template
are versioned. The detailed report records artifact paths and checksums, but
the large local artifacts remain on the experiment host.

## Environment

The recorded environment used:

```text
Python 3.10.12
PyTorch 2.8.0+cu128
Transformers 4.57.6
MS-SWIFT 3.12.6
ModelScope 1.38.1
Datasets 3.6.0
```

Create the local environment:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.8.0 torchvision==0.23.0
python -m pip install -r requirements.txt
cp .env.example .env
```

Load the project environment once in each new terminal, from the project root:

```bash
source .venv/bin/activate
set -a
source .env
set +a
```

The checked-in `.env.example` uses `${PWD}` for local cache roots. Loading it
from another directory can create a second cache and cause repeated downloads.

## Repository layout

```text
.
├── AGENTS.md                 # researcher-led workflow and phase gates
├── docs/                     # course, environment, A2, and review notes
├── scripts/                  # data, evaluation, tracing, training, and inference tools
├── tests/                    # deterministic data/evaluation tests
├── .env.example              # safe local configuration template
├── requirements.txt
├── summry.md                 # complete A2–A6 experiment report
└── paligemma-finetuning-swift.md
```

## Experimental stages

### A2 — deterministic data and base evaluation

Prepare the image-grouped split:

```bash
python scripts/06_prepare_a2_data.py prepare \
  --dataset swift/OK-VQA_train \
  --revision master \
  --seed 42 \
  --train-size 1000 \
  --dev-size 200 \
  --test-size 300 \
  --audit-count 5 \
  --smoke-result outputs/a2_controlled_5.jsonl \
  --output-dir data/a2
```

Audit and reproduce it:

```bash
python scripts/06_prepare_a2_data.py audit --manifest data/a2/manifest.json

python scripts/06_prepare_a2_data.py prepare \
  --dataset swift/OK-VQA_train \
  --revision master \
  --seed 42 \
  --train-size 1000 \
  --dev-size 200 \
  --test-size 300 \
  --audit-count 5 \
  --smoke-result outputs/a2_controlled_5.jsonl \
  --output-dir data/a2 \
  --verify-existing
```

### A3 — batch and suffix-loss audit

```bash
python scripts/08_trace_a3_batch.py
python scripts/09_trace_a3_loss.py
```

These tools expose label masking, causal shift alignment, and the equality
between the model loss and manually computed shifted suffix cross-entropy.

### A4/A5 — LoRA training and ablation

The formal runs use rank 8, alpha 32, dropout 0.05, effective batch size 8,
125 optimizer steps, and a linear learning-rate schedule with five warmup
steps. The vision tower and multimodal projector remain frozen.

```bash
bash scripts/13_a4_lora_formal_train.sh
bash scripts/16_a4_formal_dev_infer.sh

python scripts/10_inspect_a4_lora_targets.py \
  --target-modules q_proj k_proj v_proj o_proj \
  --output outputs/a5/attention_only_target_preflight.json
bash scripts/17_a5_attention_lora_train.sh
bash scripts/18_a5_attention_dev_infer.sh
```

### A6 — selected-model frozen test

```bash
bash scripts/19_a6_selected_test_infer.sh
```

This wrapper writes a pre-test selection manifest before generating the final
300 test predictions. Formal wrappers refuse to overwrite existing artifacts;
use a new output location for an independent reproduction.

## Validation

Run the local test suite without downloading a model or dataset:

```bash
python -m unittest discover -s tests -v
```

Shell wrappers can be checked without running training:

```bash
bash -n scripts/*.sh
```

## Metric boundary

The primary metric is normalized exact match against `answers[0]`. The
secondary metric uses all ten annotator answers with official-style VQA
scoring. An exact-match failure may therefore be a pluralization, specificity,
or reference-coverage issue rather than a genuine semantic error. The final
report includes image- and annotator-aware review of the observed regressions.
