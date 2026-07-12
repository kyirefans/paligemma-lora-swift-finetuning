#!/usr/bin/env python3
"""Print a compact side-by-side sample from two SWIFT JSONL result files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


TEXT_KEYS = (
    "query",
    "prompt",
    "question",
    "response",
    "predict",
    "prediction",
    "generated_text",
    "answer",
    "label",
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                rows.append({"value": obj})
    return rows


def compact(value: Any, max_len: int = 220) -> str:
    if isinstance(value, str):
        text = value.replace("\n", " ").strip()
    else:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def find_text(obj: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        if key in obj:
            return compact(obj[key])
    for key, value in obj.items():
        if isinstance(value, str) and value.strip():
            return compact(value)
        if key == "messages":
            return compact(value)
    return compact(obj)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    baseline_rows = load_jsonl(args.baseline)
    adapter_rows = load_jsonl(args.adapter)
    count = min(args.limit, len(baseline_rows), len(adapter_rows))

    for idx in range(count):
        base = baseline_rows[idx]
        tuned = adapter_rows[idx]
        print(f"\n## sample {idx + 1}")
        print(f"base:  {find_text(base, TEXT_KEYS)}")
        print(f"lora:  {find_text(tuned, TEXT_KEYS)}")

    if len(baseline_rows) != len(adapter_rows):
        print(
            f"\nwarning: row counts differ: baseline={len(baseline_rows)}, "
            f"adapter={len(adapter_rows)}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
