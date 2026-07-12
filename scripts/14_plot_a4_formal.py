#!/usr/bin/env python3
"""Plot and summarize A4 formal loss and GPU-monitor evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def parse_step(row: dict[str, Any]) -> int:
    value = row.get("global_step/max_steps")
    if not isinstance(value, str) or "/" not in value:
        raise ValueError(f"missing global step: {row}")
    return int(value.split("/", 1)[0])


def rolling_mean(values: list[float], window: int) -> list[float]:
    result = []
    for index in range(len(values)):
        start = max(0, index - window + 1)
        result.append(statistics.fmean(values[start : index + 1]))
    return result


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)
    return ordered[max(0, index)]


def numeric_cell(value: str) -> float:
    stripped = value.strip()
    if stripped == "[N/A]":
        return float("nan")
    return float(stripped.split()[0])


def read_training(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    train_rows = []
    eval_rows = []
    final_row: dict[str, Any] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if "loss" in row:
                row["step"] = parse_step(row)
                train_rows.append(row)
            elif "eval_loss" in row:
                row["step"] = parse_step(row)
                eval_rows.append(row)
            elif "train_runtime" in row:
                final_row = row
    if len(train_rows) != 125:
        raise ValueError(f"expected 125 train logs, found {len(train_rows)}")
    if [row["step"] for row in eval_rows] != [25, 50, 75, 100, 125]:
        raise ValueError(f"unexpected eval steps: {[row['step'] for row in eval_rows]}")
    return train_rows, eval_rows, final_row


def read_gpu(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        for raw_row in csv.DictReader(handle):
            row = {key.strip(): value for key, value in raw_row.items()}
            timestamp = datetime.strptime(row["timestamp"].strip(), "%Y/%m/%d %H:%M:%S.%f")
            rows.append(
                {
                    "timestamp": timestamp,
                    "gpu_util": numeric_cell(row["utilization.gpu [%]"]),
                    "memory_util": numeric_cell(row["utilization.memory [%]"]),
                    "memory_used_mib": numeric_cell(row["memory.used [MiB]"]),
                    "memory_total_mib": numeric_cell(row["memory.total [MiB]"]),
                }
            )
    if not rows:
        raise ValueError("GPU monitor contains no rows")
    start = rows[0]["timestamp"]
    for row in rows:
        row["elapsed_seconds"] = (row["timestamp"] - start).total_seconds()
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-log",
        type=Path,
        default=Path("outputs/a4/lora_formal_all_linear/logging.jsonl"),
    )
    parser.add_argument(
        "--gpu-log",
        type=Path,
        default=Path("outputs/a4/lora_formal_all_linear_gpu.csv"),
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("outputs/a4/lora_formal_all_linear_diagnostics.png"),
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("outputs/a4/lora_formal_all_linear_diagnostics.json"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for path in (args.training_log, args.gpu_log):
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in (args.plot, args.summary):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite: {path}")

    train_rows, eval_rows, final_row = read_training(args.training_log)
    gpu_rows = read_gpu(args.gpu_log)
    steps = [row["step"] for row in train_rows]
    losses = [float(row["loss"]) for row in train_rows]
    rolling = rolling_mean(losses, 10)
    grad_norms = [float(row["grad_norm"]) for row in train_rows]
    learning_rates = [float(row["learning_rate"]) for row in train_rows]
    eval_steps = [row["step"] for row in eval_rows]
    eval_losses = [float(row["eval_loss"]) for row in eval_rows]

    gpu_seconds = [row["elapsed_seconds"] for row in gpu_rows]
    gpu_util = [row["gpu_util"] for row in gpu_rows]
    memory_used_gib = [row["memory_used_mib"] / 1024 for row in gpu_rows]
    total_memory_gib = gpu_rows[0]["memory_total_mib"] / 1024
    active = [row for row in gpu_rows if row["memory_used_mib"] > 0]
    active_gpu_util = [row["gpu_util"] for row in active]

    fig, axes = plt.subplots(3, 1, figsize=(13, 12), constrained_layout=True)

    loss_ax = axes[0]
    loss_ax.plot(steps, losses, color="#4C78A8", alpha=0.28, linewidth=1, label="train loss (step)")
    loss_ax.plot(steps, rolling, color="#1F4E79", linewidth=2.2, label="train loss (10-step mean)")
    loss_ax.plot(eval_steps, eval_losses, color="#E45756", marker="o", linewidth=2.2, label="dev loss")
    loss_ax.set_title("A4 formal all-linear LoRA: suffix loss")
    loss_ax.set_xlabel("optimizer step")
    loss_ax.set_ylabel("cross-entropy")
    loss_ax.grid(alpha=0.25)
    loss_ax.legend()

    optim_ax = axes[1]
    optim_ax.plot(steps, grad_norms, color="#F58518", alpha=0.75, label="grad norm (before clipping)")
    optim_ax.set_xlabel("optimizer step")
    optim_ax.set_ylabel("gradient norm", color="#F58518")
    optim_ax.tick_params(axis="y", labelcolor="#F58518")
    optim_ax.grid(alpha=0.25)
    lr_ax = optim_ax.twinx()
    lr_ax.plot(steps, learning_rates, color="#54A24B", linewidth=2, label="learning rate")
    lr_ax.set_ylabel("learning rate", color="#54A24B")
    lr_ax.tick_params(axis="y", labelcolor="#54A24B")
    optim_ax.set_title("Optimization schedule and gradient norm")

    gpu_ax = axes[2]
    gpu_ax.plot(gpu_seconds, gpu_util, color="#B279A2", linewidth=1.5, label="GPU utilization")
    gpu_ax.set_xlabel("seconds since GPU monitor started")
    gpu_ax.set_ylabel("GPU utilization (%)", color="#B279A2")
    gpu_ax.set_ylim(0, 100)
    gpu_ax.tick_params(axis="y", labelcolor="#B279A2")
    gpu_ax.grid(alpha=0.25)
    memory_ax = gpu_ax.twinx()
    memory_ax.plot(gpu_seconds, memory_used_gib, color="#4C78A8", linewidth=1.5, label="VRAM used")
    memory_ax.set_ylabel("VRAM used (GiB)", color="#4C78A8")
    memory_ax.set_ylim(0, total_memory_gib)
    memory_ax.tick_params(axis="y", labelcolor="#4C78A8")
    gpu_ax.set_title("Device-level GPU utilization and VRAM occupancy (1 s sampling)")

    args.plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot, dpi=160)
    plt.close(fig)

    blocks = []
    for start in range(0, 125, 25):
        block = losses[start : start + 25]
        blocks.append(
            {
                "steps": [start + 1, start + 25],
                "mean_train_loss": statistics.fmean(block),
                "median_train_loss": statistics.median(block),
            }
        )
    best_eval_index = min(range(len(eval_losses)), key=eval_losses.__getitem__)
    summary = {
        "schema_version": 1,
        "inputs": {
            "training_log": str(args.training_log.resolve()),
            "training_log_sha256": sha256_file(args.training_log),
            "gpu_log": str(args.gpu_log.resolve()),
            "gpu_log_sha256": sha256_file(args.gpu_log),
        },
        "training": {
            "optimizer_steps": len(train_rows),
            "train_loss": {
                "mean": statistics.fmean(losses),
                "median": statistics.median(losses),
                "min": min(losses),
                "max": max(losses),
                "blocks": blocks,
            },
            "dev": [
                {
                    "step": row["step"],
                    "loss": row["eval_loss"],
                    "token_acc": row["eval_token_acc"],
                }
                for row in eval_rows
            ],
            "best_dev_loss_step": eval_steps[best_eval_index],
            "best_dev_loss": eval_losses[best_eval_index],
            "primary_checkpoint_step": 125,
            "final": final_row,
            "max_grad_norm_observed": max(grad_norms),
        },
        "gpu": {
            "samples": len(gpu_rows),
            "monitor_duration_seconds": gpu_seconds[-1],
            "total_memory_gib": total_memory_gib,
            "peak_memory_used_gib": max(memory_used_gib),
            "peak_memory_fraction": max(memory_used_gib) / total_memory_gib,
            "overall_gpu_util_mean": statistics.fmean(gpu_util),
            "active_samples": len(active),
            "active_gpu_util_mean": statistics.fmean(active_gpu_util),
            "active_gpu_util_median": statistics.median(active_gpu_util),
            "active_gpu_util_p90": percentile(active_gpu_util, 0.90),
            "active_gpu_util_max": max(active_gpu_util),
        },
        "plot": {
            "path": str(args.plot.resolve()),
            "sha256": sha256_file(args.plot),
        },
    }
    args.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("A4 formal diagnostics: PASS")
    print("dev_loss:", [(row["step"], row["eval_loss"]) for row in eval_rows])
    print("train_loss_blocks:", [(row["steps"], round(row["mean_train_loss"], 6)) for row in blocks])
    print(
        "gpu: "
        f"samples={len(gpu_rows)}, peak_vram={max(memory_used_gib):.3f}/{total_memory_gib:.0f} GiB, "
        f"active_util_mean={statistics.fmean(active_gpu_util):.2f}%, "
        f"p90={percentile(active_gpu_util, 0.90):.2f}%, max={max(active_gpu_util):.2f}%"
    )
    print(f"plot: {args.plot.resolve()}")
    print(f"summary: {args.summary.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
