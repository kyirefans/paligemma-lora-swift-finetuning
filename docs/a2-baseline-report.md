# A2 Smoke Baseline Report

Date: 2026-07-10 (Asia/Shanghai)
Status: PASS — model, dataset, preprocessing, inference, and result serialization completed.

## Scope

This run validates the A2 baseline chain on 50 deterministically sampled rows from the built-in OK-VQA training
split. It is a smoke baseline, not a formal held-out result: these rows are not the frozen test split and the score
must not be used as benchmark evidence.

## Frozen run configuration

| Item | Value |
| --- | --- |
| Model | `AI-ModelScope/paligemma2-3b-pt-224` |
| Dataset | `swift/OK-VQA_train#50` |
| Data seed | `42` |
| Inference backend | `pt` |
| Temperature | `0` |
| Max new tokens | `32` |
| Max batch size | `1` |
| Torch dtype | `bfloat16` |
| SWIFT | `3.12.6` |
| Transformers | `4.57.6` |

Entry point:

```bash
bash scripts/01_baseline_infer.sh
```

## Result

| Item | Value |
| --- | ---: |
| Rows requested / produced | 50 / 50 |
| Unique sample identities | 50 |
| Unique image paths | 50 |
| Empty predictions / labels | 0 / 0 |
| Prompt tokens | 13,383 |
| Generated tokens | 109 |
| Inference runtime | 73.03 s |
| Throughput | 0.6847 samples/s |
| Raw exact match | 5/50 (0.1000) |
| Normalized exact match | 5/50 (0.1000) |

Result artifact:

```text
outputs/paligemma2_baseline_okvqa_50.jsonl
SHA-256: 8870ad5ab65f2c65e0eda7d1901e6008e1e3a81b791e4d8d64442d446ec2e7c7
Size: 14,634 bytes
```

Each row contains `images`, `messages`, `labels`, `response`, and `logprobs`. In this SWIFT output format,
`labels` is the reference answer and `response` is the base-model prediction. All 50 rows parse as JSON objects.

Evaluation entry point:

```bash
python scripts/05_evaluate_vqa.py \
  outputs/paligemma2_baseline_okvqa_50.jsonl
```

The frozen single-answer normalizer applies Unicode NFKC normalization, case folding, punctuation tokenization,
English article removal, and number-word mapping from zero through ten. It does not apply stemming, synonyms, or
semantic matching.

## Download and model validation

- Both safetensors shards loaded successfully: 4,993,319,560 bytes / 652 tensors and 1,071,263,816 bytes /
  75 tensors.
- The loaded model contains a 27-layer SigLIP vision encoder, a 1152-to-2304 multimodal projector, and a
  26-layer Gemma2 decoder.
- The OK-VQA training split was built from four Parquet shards and contains 9,009 rows before deterministic
  sampling.
- Project-local cache usage after the run is approximately 5.7 GiB for the model and 4.7 GiB for dataset
  downloads plus the generated Arrow cache.
- The interrupted single-stream download artifact was removed after the completed shards were opened and
  validated; no `.incomplete` files remain.

Non-blocking warnings observed: the checkpoint currently uses the saved slow image processor; Transformers
reported deprecation notices for `torch_dtype` and hybrid cache configuration; PyTorch noted that optional TF32
float32 matmul acceleration is not enabled. The run completed without CUDA, data, or serialization errors.

## A2 gate still open

Before formal base predictions, A2 still requires:

1. Exporting stable sample IDs and resolvable image files.
2. Creating train/dev/test splits grouped by image, with no cross-split image leakage.
3. Saving the split seed, actual counts, and a leakage audit.
4. Freezing the prompt, decoding configuration, and this evaluation entry point.
5. Running the base model once on the frozen test split.

LoRA training must not start until those items are complete.
