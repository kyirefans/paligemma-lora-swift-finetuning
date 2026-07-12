#!/usr/bin/env python3
"""Resolve and audit A4 LoRA trainable parameters without training."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from swift.llm import TrainArguments
from swift.llm.train.tuner import TunerMixin, get_target_modules


EXPECTED_LINEAR_TYPES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
FORBIDDEN_COMPONENTS = (
    "vision_tower",
    "vision_model",
    "multi_modal_projector",
    "aligner",
)


class PreflightError(RuntimeError):
    pass


def build_language_model_target_regex(model: Any, modules: tuple[str, ...]) -> str:
    """Scope explicit LoRA target names to the model's language-model branches."""
    language_model_paths = model.model_meta.model_arch.language_model
    if not language_model_paths:
        raise PreflightError("model architecture exposes no language_model path")
    module_pattern = "|".join(re.escape(module) for module in modules)
    branches = [
        rf"{re.escape(path)}(?=\.).*\.({module_pattern})"
        for path in language_model_paths
    ]
    return rf"^({'|'.join(branches)})$"


def parameter_kind(name: str) -> str:
    return next(
        (kind for kind in EXPECTED_LINEAR_TYPES if f".{kind}." in name), "other"
    )


def lora_matrix(name: str) -> str:
    if ".lora_A." in name:
        return "A"
    if ".lora_B." in name:
        return "B"
    return "other"


def summarize_trainable(
    trainable: list[dict[str, Any]], expected_linear_types: tuple[str, ...]
) -> tuple[dict[str, Any], list[str]]:
    grouped: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"tensor_count": 0, "parameter_count": 0, "A": 0, "B": 0}
    )
    layer_ids: set[int] = set()
    violations: list[str] = []
    for item in trainable:
        name = item["name"]
        kind = parameter_kind(name)
        matrix = lora_matrix(name)
        grouped[kind]["tensor_count"] += 1
        grouped[kind]["parameter_count"] += item["numel"]
        grouped[kind][matrix] = grouped[kind].get(matrix, 0) + 1
        match = re.search(r"\.layers\.(\d+)\.", name)
        if match:
            layer_ids.add(int(match.group(1)))
        if matrix == "other":
            violations.append(f"non-LoRA trainable parameter: {name}")
        if any(component in name for component in FORBIDDEN_COMPONENTS):
            violations.append(f"forbidden component is trainable: {name}")

    missing_types = [kind for kind in expected_linear_types if kind not in grouped]
    if missing_types:
        violations.append(f"expected LLM linear types absent: {missing_types}")
    unexpected_types = [
        kind
        for kind in grouped
        if kind != "other" and kind not in expected_linear_types
    ]
    if unexpected_types:
        violations.append(
            f"unexpected LLM linear types are trainable: {unexpected_types}"
        )
    if "other" in grouped:
        violations.append("unexpected trainable module type 'other' is present")
    summary = {
        "by_linear_type": dict(sorted(grouped.items())),
        "decoder_layer_ids": sorted(layer_ids),
        "decoder_layer_count": len(layer_ids),
    }
    return summary, violations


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
    parser.add_argument("--model-dir", type=Path, default=default_model)
    parser.add_argument("--dataset", type=Path, default=Path("data/a2/train.jsonl"))
    parser.add_argument(
        "--target-modules",
        nargs="+",
        default=["all-linear"],
        choices=("all-linear", *EXPECTED_LINEAR_TYPES),
        help="LoRA module names passed to SWIFT; all-linear preserves the A4 default",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/a4/lora_target_preflight.json")
    )
    return parser.parse_args()


def main() -> int:
    cli = parse_args()
    model_dir = cli.model_dir.resolve()
    dataset = cli.dataset.resolve()
    output_path = cli.output.resolve()
    expected_linear_types = (
        EXPECTED_LINEAR_TYPES
        if cli.target_modules == ["all-linear"]
        else tuple(cli.target_modules)
    )
    if dataset.name != "train.jsonl":
        raise PreflightError("A4 preflight must use the frozen train split")
    if not dataset.is_file():
        raise PreflightError(f"train split does not exist: {dataset}")
    if not (model_dir / "config.json").is_file():
        raise PreflightError(f"local frozen model snapshot is incomplete: {model_dir}")
    if output_path.exists():
        raise PreflightError(f"refusing to overwrite existing preflight: {output_path}")
    if not torch.cuda.is_available():
        raise PreflightError("CUDA is required for the bfloat16 LoRA preflight")

    config = {
        "model": str(model_dir),
        "template": "paligemma",
        "dataset": str(dataset),
        "split_dataset_ratio": 0.0,
        "data_seed": 42,
        "torch_dtype": "bfloat16",
        "train_type": "lora",
        "target_modules": cli.target_modules,
        "freeze_vit": True,
        "freeze_aligner": True,
        "freeze_llm": False,
        "lora_rank": 8,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "lora_bias": "none",
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "learning_rate": 1e-4,
        "max_steps": 2,
        "logging_steps": 1,
        "save_steps": 2,
    }
    train_args = TrainArguments(
        model=config["model"],
        template=config["template"],
        dataset=[config["dataset"]],
        split_dataset_ratio=config["split_dataset_ratio"],
        data_seed=config["data_seed"],
        torch_dtype=config["torch_dtype"],
        train_type=config["train_type"],
        target_modules=config["target_modules"],
        freeze_vit=config["freeze_vit"],
        freeze_aligner=config["freeze_aligner"],
        freeze_llm=config["freeze_llm"],
        lora_rank=config["lora_rank"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        lora_bias=config["lora_bias"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        max_steps=config["max_steps"],
        logging_steps=config["logging_steps"],
        save_steps=config["save_steps"],
        output_dir="outputs/a4/lora_smoke",
        add_version=False,
        report_to=[],
        device_map="cuda:0",
        gradient_checkpointing=False,
    )
    model, _ = train_args.get_model_processor(
        load_model=True, download_model=False
    )
    if cli.target_modules != ["all-linear"]:
        scoped_target_regex = build_language_model_target_regex(
            model, expected_linear_types
        )
        train_args.target_modules = scoped_target_regex
        config["target_scope"] = "language_model"
        config["target_regex"] = scoped_target_regex
    resolved_target_modules = get_target_modules(train_args, model)
    model = TunerMixin.prepare_model(train_args, model)

    trainable = []
    total_parameters = 0
    trainable_parameters = 0
    for name, parameter in model.named_parameters():
        count = parameter.numel()
        total_parameters += count
        if parameter.requires_grad:
            trainable_parameters += count
            trainable.append(
                {
                    "name": name,
                    "shape": list(parameter.shape),
                    "dtype": str(parameter.dtype),
                    "numel": count,
                }
            )
    if not trainable:
        raise PreflightError("LoRA preparation produced no trainable parameters")

    summary, violations = summarize_trainable(trainable, expected_linear_types)
    if violations:
        raise PreflightError("; ".join(violations[:10]))
    ratio = trainable_parameters / total_parameters
    result = {
        "schema_version": 1,
        "config": config,
        "resolved_target_modules": resolved_target_modules,
        "model_class": model.__class__.__name__,
        "parameters": {
            "total": total_parameters,
            "trainable": trainable_parameters,
            "trainable_ratio": ratio,
            "trainable_tensor_count": len(trainable),
            **summary,
            "full_trainable_list": trainable,
        },
        "checks": {
            "only_lora_A_and_B_are_trainable": True,
            "vision_tower_is_frozen": True,
            "multimodal_projector_is_frozen": True,
            "exact_expected_llm_linear_types_present": True,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("A4 LoRA target preflight: PASS")
    print(f"model_class: {result['model_class']}")
    print(f"resolved_target_modules: {resolved_target_modules}")
    print(f"decoder_layers: {summary['decoder_layer_ids']}")
    print(
        "parameters: "
        f"trainable={trainable_parameters:,} / total={total_parameters:,} "
        f"({ratio * 100:.6f}%)"
    )
    print(f"trainable_parameter_tensors: {len(trainable)}")
    print("trainable summary by LLM linear type:")
    for kind, item in summary["by_linear_type"].items():
        print(
            f"  {kind}: tensors={item['tensor_count']} "
            f"(A={item['A']}, B={item['B']}), params={item['parameter_count']:,}"
        )
    print("representative trainable parameter names:")
    for kind in expected_linear_types:
        examples = [item for item in trainable if parameter_kind(item["name"]) == kind]
        for item in examples[:2]:
            print(
                f"  {item['name']} shape={item['shape']} "
                f"dtype={item['dtype']}"
            )
    print("forbidden trainable names containing vision/projector/aligner: 0")
    print(f"preflight_json: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
