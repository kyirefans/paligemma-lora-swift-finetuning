#!/usr/bin/env python3
"""Create checksum-backed provenance for an adapter inference run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def artifact(path: Path) -> dict[str, object]:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--role", required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--eval-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite: {output}")
    base = args.base_model.resolve()
    adapter = args.adapter.resolve()
    base_files = (
        "config.json",
        "preprocessor_config.json",
        "tokenizer.json",
        "model.safetensors.index.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    )
    adapter_files = (
        "adapter_config.json",
        "adapter_model.safetensors",
        "trainer_state.json",
        "args.json",
    )
    trainer_state_path = adapter / "trainer_state.json"
    trainer_state = json.loads(trainer_state_path.read_text(encoding="utf-8"))
    metadata = {
        "schema_version": 1,
        "run": {"name": args.name, "role": args.role},
        "base_model": {
            "identity": "AI-ModelScope/paligemma2-3b-pt-224@master + local checksums",
            "directory": str(base),
            "files": {name: artifact(base / name) for name in base_files},
        },
        "adapter": {
            "directory": str(adapter),
            "global_step": trainer_state.get("global_step"),
            "files": {name: artifact(adapter / name) for name in adapter_files},
        },
        "source": artifact(args.source),
        "eval_config": artifact(args.eval_config),
        "inference": {
            "template": "paligemma",
            "infer_backend": "pt",
            "torch_dtype": "bfloat16",
            "temperature": 0.0,
            "max_new_tokens": 32,
            "max_batch_size": 1,
            "data_seed": 42,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )
    print(f"run_metadata: {output}")
    print(f"run_metadata_sha256: {sha256_file(output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
