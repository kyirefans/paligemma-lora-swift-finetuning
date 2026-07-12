#!/usr/bin/env python3
"""Run one frozen PaliGemma forward and verify shifted suffix loss by hand."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from swift.llm import get_model_tokenizer
from swift.llm.template import get_template
from swift.llm.utils import to_device


class LossTraceError(RuntimeError):
    pass


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl_row(path: Path, index: int) -> dict[str, Any]:
    if index < 0:
        raise LossTraceError("sample index must be non-negative")
    with path.open(encoding="utf-8") as handle:
        for current, line in enumerate(handle):
            if current == index:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise LossTraceError(
                        f"{path}:{current + 1}: expected a JSON object"
                    )
                return value
    raise LossTraceError(f"sample index {index} is outside {path}")


def selected_shifted_cross_entropy(
    logits: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return mean loss, per-token loss, predictor positions, and targets."""
    if logits.ndim != 3 or labels.ndim != 2:
        raise LossTraceError("expected logits [B,L,V] and labels [B,L]")
    if logits.shape[:2] != labels.shape:
        raise LossTraceError("logits and labels sequence shapes differ")

    shifted_targets = labels[:, 1:].contiguous()
    shifted_logits = logits[:, :-1, :].contiguous()
    selected = shifted_targets.ne(-100)
    if not selected.any():
        raise LossTraceError("no supervised shifted targets")

    per_token = F.cross_entropy(
        shifted_logits[selected].float(), shifted_targets[selected], reduction="none"
    )
    predictor_positions = torch.nonzero(selected, as_tuple=False)
    return per_token.mean(), per_token, predictor_positions, shifted_targets[selected]


def unshifted_diagnostic_loss(
    logits: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """A deliberately wrong same-position loss, printed only as a contrast."""
    selected = labels.ne(-100)
    return F.cross_entropy(logits[selected].float(), labels[selected], reduction="mean")


def token_text(tokenizer: Any, token_id: int) -> str:
    value = tokenizer.convert_ids_to_tokens(token_id)
    return value if isinstance(value, str) else repr(value)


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
        "--output", type=Path, default=Path("outputs/a3/loss_trace_index0.json")
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = args.source.resolve()
    model_dir = args.model_dir.resolve()
    output_path = args.output.resolve()
    if source.name == "test.jsonl":
        raise LossTraceError("refusing to inspect the frozen A2 test split")
    if not source.is_file():
        raise LossTraceError(f"source does not exist: {source}")
    if not (model_dir / "config.json").is_file():
        raise LossTraceError(f"local frozen model snapshot is incomplete: {model_dir}")
    if output_path.exists():
        raise LossTraceError(f"refusing to overwrite existing trace: {output_path}")
    if not torch.cuda.is_available():
        raise LossTraceError("CUDA is required for the frozen bfloat16 forward")

    row = read_jsonl_row(source, args.index)
    model, processor = get_model_tokenizer(
        str(model_dir),
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        load_model=True,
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
    batch = to_device(batch, model.device)

    model.eval()
    torch.cuda.reset_peak_memory_stats(model.device)
    with torch.inference_mode():
        outputs = model(**batch)
        manual_loss, per_token_loss, predictor_indices, targets = (
            selected_shifted_cross_entropy(outputs.logits, batch["labels"])
        )
        wrong_unshifted_loss = unshifted_diagnostic_loss(
            outputs.logits, batch["labels"]
        )

    model_loss = outputs.loss.float()
    difference = (model_loss - manual_loss).abs()
    if not torch.isfinite(model_loss) or not torch.isfinite(manual_loss):
        raise LossTraceError("model or manual loss is non-finite")
    if difference.item() > 1e-5:
        raise LossTraceError(
            f"manual shifted loss differs from model.loss by {difference.item()}"
        )

    tokenizer = processor.tokenizer
    selected_logits = outputs.logits[:, :-1, :][
        batch["labels"][:, 1:].ne(-100)
    ].float()
    probabilities = selected_logits.softmax(dim=-1)
    top_probabilities, top_ids = probabilities.max(dim=-1)
    target_probabilities = probabilities.gather(1, targets[:, None]).squeeze(1)

    token_rows = []
    for i in range(targets.numel()):
        batch_index = int(predictor_indices[i, 0].item())
        logits_position = int(predictor_indices[i, 1].item())
        target_position = logits_position + 1
        target_id = int(targets[i].item())
        top_id = int(top_ids[i].item())
        token_rows.append(
            {
                "batch_index": batch_index,
                "logits_position": logits_position,
                "target_position": target_position,
                "target_id": target_id,
                "target_token": token_text(tokenizer, target_id),
                "target_probability": target_probabilities[i].item(),
                "cross_entropy": per_token_loss[i].item(),
                "top1_id": top_id,
                "top1_token": token_text(tokenizer, top_id),
                "top1_probability": top_probabilities[i].item(),
            }
        )

    trace = {
        "schema_version": 1,
        "source": {
            "path": str(source),
            "sha256": sha256_file(source),
            "index": args.index,
            "sample_id": row.get("sample_id"),
            "question_id": row.get("question_id"),
            "image_id": row.get("image_id"),
            "question": row.get("question"),
            "reference_answer": row.get("reference_answer"),
        },
        "pipeline": {
            "model_dir": str(model_dir),
            "model_class": model.__class__.__name__,
            "processor_class": processor.__class__.__name__,
            "template_class": template.__class__.__name__,
            "model_mode": "eval",
            "gradient_tracking": False,
            "torch_dtype": str(model.dtype),
        },
        "tensors": {
            "logits": {
                "shape": list(outputs.logits.shape),
                "dtype": str(outputs.logits.dtype),
                "device": str(outputs.logits.device),
            },
            "labels": {
                "shape": list(batch["labels"].shape),
                "dtype": str(batch["labels"].dtype),
                "device": str(batch["labels"].device),
            },
        },
        "loss": {
            "reduction": "mean over shifted targets where labels != -100",
            "supervised_tokens": len(token_rows),
            "model_loss": model_loss.item(),
            "manual_shifted_loss": manual_loss.item(),
            "absolute_difference": difference.item(),
            "wrong_unshifted_diagnostic_loss": wrong_unshifted_loss.item(),
            "tokens": token_rows,
        },
        "runtime": {
            "cuda_peak_memory_bytes": torch.cuda.max_memory_allocated(model.device)
        },
        "checks": {
            "model_loss_is_finite": True,
            "manual_loss_is_finite": True,
            "manual_shifted_loss_matches_model_loss": True,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("A3 suffix loss trace: PASS")
    print(
        f"sample: {trace['source']['sample_id']} "
        f"question_id={trace['source']['question_id']}"
    )
    print(
        f"logits: shape={trace['tensors']['logits']['shape']} "
        f"dtype={trace['tensors']['logits']['dtype']} "
        f"device={trace['tensors']['logits']['device']}"
    )
    print(f"supervised_tokens: {len(token_rows)}")
    for item in token_rows:
        print(
            f"  logits[{item['logits_position']}] -> "
            f"labels[{item['target_position']}]={item['target_token']!r}: "
            f"p_target={item['target_probability']:.8f}, "
            f"ce={item['cross_entropy']:.8f}, "
            f"top1={item['top1_token']!r} "
            f"(p={item['top1_probability']:.8f})"
        )
    print(f"model_loss: {model_loss.item():.8f}")
    print(f"manual_shifted_loss: {manual_loss.item():.8f}")
    print(f"absolute_difference: {difference.item():.12f}")
    print(
        "wrong_unshifted_diagnostic_loss: "
        f"{wrong_unshifted_loss.item():.8f} (not the training objective)"
    )
    print(
        "cuda_peak_memory: "
        f"{trace['runtime']['cuda_peak_memory_bytes'] / 1024**3:.3f} GiB"
    )
    print(f"trace_json: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
