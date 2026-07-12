#!/usr/bin/env python3
"""Trace one real SWIFT PaliGemma training batch without loading model weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch
from swift.llm import get_model_tokenizer
from swift.llm.template import get_template


class TraceError(RuntimeError):
    pass


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl_row(path: Path, index: int) -> dict[str, Any]:
    if index < 0:
        raise TraceError("sample index must be non-negative")
    with path.open(encoding="utf-8") as handle:
        for current, line in enumerate(handle):
            if current == index:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise TraceError(f"{path}:{current + 1}: expected a JSON object")
                return row
    raise TraceError(f"sample index {index} is outside {path}")


def tensor_summary(value: torch.Tensor) -> dict[str, Any]:
    result: dict[str, Any] = {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "device": str(value.device),
    }
    if torch.is_floating_point(value):
        floats = value.float()
        result.update(
            {
                "min": floats.min().item(),
                "max": floats.max().item(),
                "mean": floats.mean().item(),
                "std": floats.std().item(),
            }
        )
    return result


def token_text(tokenizer: Any, token_id: int) -> str:
    token = tokenizer.convert_ids_to_tokens(token_id)
    return token if isinstance(token, str) else repr(token)


def build_trace(
    row: dict[str, Any], source_path: Path, source_index: int, model_dir: Path
) -> dict[str, Any]:
    _, processor = get_model_tokenizer(
        str(model_dir),
        torch_dtype=torch.bfloat16,
        load_model=False,
        download_model=False,
    )
    template = get_template(
        "paligemma",
        processor,
        max_length=8192,
        padding_side="right",
        loss_scale="default",
        template_backend="swift",
    )
    template.set_mode("train")
    encoded = template.encode(row)
    batch = template.data_collator([encoded])

    required = {
        "pixel_values",
        "input_ids",
        "attention_mask",
        "labels",
        "token_type_ids",
    }
    missing = sorted(required - batch.keys())
    if missing:
        raise TraceError(f"real collator output is missing tensors: {missing}")

    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    labels = batch["labels"]
    token_type_ids = batch["token_type_ids"]
    if input_ids.shape[0] != 1:
        raise TraceError(f"expected batch size 1, got {input_ids.shape[0]}")

    supervised = labels.ne(-100)
    if not supervised.any():
        raise TraceError("batch contains no supervised suffix tokens")
    if not torch.equal(labels[supervised], input_ids[supervised]):
        raise TraceError("supervised labels do not equal their input token IDs")
    suffix_attention = token_type_ids.eq(1)
    if (supervised & ~suffix_attention).any():
        raise TraceError("a supervised label lies outside the PaliGemma suffix")

    tokenizer = processor.tokenizer
    image_token_id = processor.image_token_id
    image_tokens = input_ids.eq(image_token_id)
    expected_image_tokens = processor.image_seq_length
    actual_image_tokens = int(image_tokens.sum().item())
    if actual_image_tokens != expected_image_tokens:
        raise TraceError(
            f"expected {expected_image_tokens} image tokens, got {actual_image_tokens}"
        )

    sequence = input_ids[0]
    sequence_labels = labels[0]
    sequence_types = token_type_ids[0]
    sequence_attention = attention_mask[0]
    supervised_positions = torch.nonzero(supervised[0], as_tuple=False).flatten()
    first_supervised = int(supervised_positions[0].item())

    text_prefix_mask = (
        sequence_labels.eq(-100)
        & sequence.ne(image_token_id)
        & sequence_attention.eq(1)
    )
    prompt_ids = sequence[text_prefix_mask].tolist()
    target_ids = sequence_labels[sequence_labels.ne(-100)].tolist()

    window_start = max(0, first_supervised - 6)
    window_end = min(sequence.numel(), first_supervised + len(target_ids) + 2)
    boundary = []
    for position in range(window_start, window_end):
        input_id = int(sequence[position].item())
        label_id = int(sequence_labels[position].item())
        boundary.append(
            {
                "position": position,
                "input_id": input_id,
                "input_token": token_text(tokenizer, input_id),
                "label_id": label_id,
                "label_token": (
                    "<IGNORED:-100>"
                    if label_id == -100
                    else token_text(tokenizer, label_id)
                ),
                "token_type_id": int(sequence_types[position].item()),
                "attention_mask": int(sequence_attention[position].item()),
            }
        )

    shift_pairs = []
    for target_position_tensor in supervised_positions:
        target_position = int(target_position_tensor.item())
        predictor_position = target_position - 1
        if predictor_position < 0:
            raise TraceError("a supervised token has no preceding predictor position")
        target_id = int(sequence_labels[target_position].item())
        shift_pairs.append(
            {
                "logits_position": predictor_position,
                "target_position": target_position,
                "target_id": target_id,
                "target_token": token_text(tokenizer, target_id),
            }
        )

    tensor_summaries = {
        key: tensor_summary(value)
        for key, value in batch.items()
        if isinstance(value, torch.Tensor)
    }
    trace = {
        "schema_version": 1,
        "source": {
            "path": str(source_path.resolve()),
            "sha256": sha256_file(source_path),
            "index": source_index,
            "sample_id": row.get("sample_id"),
            "question_id": row.get("question_id"),
            "image_id": row.get("image_id"),
            "image_path": row.get("image_path"),
            "question": row.get("question"),
            "reference_answer": row.get("reference_answer"),
        },
        "pipeline": {
            "model_dir": str(model_dir.resolve()),
            "processor_class": processor.__class__.__name__,
            "template_class": template.__class__.__name__,
            "template": "paligemma",
            "template_mode": template.mode,
            "torch_dtype": "bfloat16",
            "max_length": 8192,
            "model_weights_loaded": False,
        },
        "tensors": tensor_summaries,
        "counts": {
            "sequence_tokens": int(sequence.numel()),
            "image_tokens": actual_image_tokens,
            "masked_label_positions": int(sequence_labels.eq(-100).sum().item()),
            "supervised_suffix_tokens": int(supervised_positions.numel()),
            "suffix_attention_tokens": int(suffix_attention.sum().item()),
            "masked_suffix_boundary_tokens": int(
                (suffix_attention & labels.eq(-100)).sum().item()
            ),
            "attention_valid_tokens": int(sequence_attention.sum().item()),
        },
        "decoded": {
            "text_prefix": tokenizer.decode(prompt_ids, skip_special_tokens=False),
            "supervised_suffix": tokenizer.decode(target_ids, skip_special_tokens=False),
        },
        "boundary": boundary,
        "causal_shift_pairs": shift_pairs,
        "arrays": {
            "input_ids": sequence.tolist(),
            "attention_mask": sequence_attention.tolist(),
            "labels": sequence_labels.tolist(),
            "token_type_ids": sequence_types.tolist(),
        },
        "checks": {
            "labels_equal_input_ids_on_supervised_positions": True,
            "all_supervised_labels_are_inside_token_type_suffix": True,
            "image_token_count_matches_processor": True,
        },
    }
    return trace


def print_trace(trace: dict[str, Any], output_path: Path) -> None:
    source = trace["source"]
    print("A3 batch trace: PASS")
    print(
        f"sample: {source['sample_id']} question_id={source['question_id']} "
        f"image_id={source['image_id']}"
    )
    print(f"question: {source['question']!r}")
    print(f"reference_answer: {source['reference_answer']!r}")
    print(
        "pipeline: "
        f"{trace['pipeline']['processor_class']} -> "
        f"{trace['pipeline']['template_class']} -> data_collator"
    )
    for key in (
        "pixel_values",
        "input_ids",
        "attention_mask",
        "labels",
        "token_type_ids",
    ):
        value = trace["tensors"][key]
        print(
            f"{key}: shape={value['shape']} dtype={value['dtype']} "
            f"device={value['device']}"
        )
    counts = trace["counts"]
    print(
        "counts: "
        f"sequence={counts['sequence_tokens']}, image={counts['image_tokens']}, "
        f"masked_labels={counts['masked_label_positions']}, "
        f"supervised_suffix={counts['supervised_suffix_tokens']}, "
        f"suffix_attention={counts['suffix_attention_tokens']}, "
        f"masked_suffix_boundary={counts['masked_suffix_boundary_tokens']}"
    )
    print(f"decoded text prefix: {trace['decoded']['text_prefix']!r}")
    print(f"decoded supervised suffix: {trace['decoded']['supervised_suffix']!r}")
    print("boundary around the first supervised token:")
    for item in trace["boundary"]:
        print(
            f"  pos={item['position']:>3} input={item['input_token']!r:<20} "
            f"label={item['label_token']!r:<20} "
            f"type={item['token_type_id']} attn={item['attention_mask']}"
        )
    print("causal shift pairs (logits position -> supervised target):")
    for item in trace["causal_shift_pairs"]:
        print(
            f"  {item['logits_position']} -> {item['target_position']}: "
            f"{item['target_token']!r}"
        )
    print(f"trace_json: {output_path.resolve()}")


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    cache_root = Path(
        os.environ.get("MODELSCOPE_CACHE", project_root / ".cache" / "modelscope")
    )
    default_model = (
        cache_root
        / "models"
        / "AI-ModelScope--paligemma2-3b-pt-224"
        / "snapshots"
        / "master"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/a2/train.jsonl"))
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--model-dir", type=Path, default=default_model)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/a3/batch_trace_index0.json")
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = args.source.resolve()
    if source.name == "test.jsonl":
        raise TraceError("refusing to inspect the frozen A2 test split")
    model_dir = args.model_dir.resolve()
    if not source.is_file():
        raise TraceError(f"source does not exist: {source}")
    if not (model_dir / "config.json").is_file():
        raise TraceError(f"local frozen model snapshot is incomplete: {model_dir}")
    if args.output.exists():
        raise TraceError(f"refusing to overwrite existing trace: {args.output}")

    row = read_jsonl_row(source, args.index)
    trace = build_trace(row, source, args.index, model_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print_trace(trace, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
