#!/usr/bin/env python3
"""Prepare and audit deterministic, image-grouped OK-VQA A2 splits.

The source dataset contains ten annotator answers per question. SWIFT 3.12.6
uses the first answer as the assistant response, but this exporter retains all
answers and the original annotator records for traceable evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import os
import re
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image as PILImage


SCHEMA_VERSION = 1
SPLIT_ALGORITHM = "sha256(seed:image_id), greedy exact fill, train-dev-test"
COCO_IMAGE_PATTERN = re.compile(r"COCO_train2014_(\d{12})\.[^.]+$", re.IGNORECASE)
DEFAULT_EVAL_CONFIG = {
    "schema_version": SCHEMA_VERSION,
    "model_id": "AI-ModelScope/paligemma2-3b-pt-224",
    "model_revision": "master",
    "task": "image + question -> short answer",
    "inference": {
        "data_seed": 42,
        "infer_backend": "pt",
        "torch_dtype": "bfloat16",
        "temperature": 0.0,
        "max_new_tokens": 32,
        "max_batch_size": 1,
        "template": "paligemma",
        "image_preprocessing": "checkpoint-saved processor",
    },
    "metrics": {
        "primary": "a2_normalized_exact_match_v1_against_answers_0",
        "secondary": "official_vqa_accuracy_v1_ten_annotators",
    },
}


class A2DataError(RuntimeError):
    """Raised when an A2 data invariant is violated."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def write_json(path: Path, value: Any) -> None:
    path.write_bytes(canonical_json_bytes(value))


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("wb") as handle:
        for row in rows:
            handle.write(canonical_json_bytes(row))


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise A2DataError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise A2DataError(f"{path}: expected a JSON object")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise A2DataError(f"{path}:{line_no}: expected a JSON object")
                rows.append(value)
    except (OSError, json.JSONDecodeError) as exc:
        raise A2DataError(f"cannot read JSONL {path}: {exc}") from exc
    return rows


def package_versions() -> dict[str, str]:
    result: dict[str, str] = {}
    for package in ("ms-swift", "modelscope", "datasets", "transformers", "torch"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "not-installed"
    result["python"] = ".".join(str(part) for part in sys.version_info[:3])
    return result


def load_source_dataset(
    dataset_id: str,
    subset: str,
    split: str,
    revision: str,
) -> Any:
    from modelscope import MsDataset

    kwargs: dict[str, Any] = {
        "subset_name": subset,
        "split": split,
        "version": revision,
    }
    loaded = MsDataset.load(dataset_id, **kwargs)
    dataset = getattr(loaded, "_hf_ds", loaded)
    required = {
        "image",
        "answers",
        "answers_original",
        "id_image",
        "question_id",
        "question",
        "id",
        "question_type",
        "answer_type",
        "confidence",
    }
    columns = set(getattr(dataset, "column_names", []))
    missing = sorted(required - columns)
    if missing:
        raise A2DataError(f"source dataset is missing required columns: {missing}")
    if len(dataset) == 0:
        raise A2DataError("source dataset is empty")
    return dataset


def source_cache_records(dataset: Any) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in getattr(dataset, "cache_files", []):
        path = Path(item["filename"]).resolve()
        if not path.is_file():
            raise A2DataError(f"source cache file does not exist: {path}")
        records.append(
            {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    if not records:
        raise A2DataError("source dataset exposes no cache files to fingerprint")
    return sorted(records, key=lambda row: row["path"])


def normalize_source_rows(
    dataset: Any, quality_exclusions: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    columns = [
        "answers",
        "answers_original",
        "id_image",
        "question_id",
        "question",
        "id",
        "question_type",
        "answer_type",
        "confidence",
    ]
    metadata = dataset.select_columns(columns)
    rows: list[dict[str, Any]] = []
    sample_ids: set[str] = set()
    question_ids: set[int] = set()
    for source_index, raw in enumerate(metadata):
        question_id = raw["question_id"]
        image_id = raw["id_image"]
        answers = raw["answers"]
        original = raw["answers_original"]
        if not isinstance(question_id, int) or not isinstance(image_id, int):
            raise A2DataError(f"source row {source_index}: IDs must be integers")
        if question_id in question_ids:
            raise A2DataError(f"duplicate question_id: {question_id}")
        if not isinstance(answers, list) or len(answers) != 10:
            raise A2DataError(
                f"question_id {question_id}: expected exactly 10 answers, got {answers!r}"
            )
        if not all(isinstance(answer, str) for answer in answers):
            raise A2DataError(
                f"question_id {question_id}: answers must be strings"
            )
        if not answers[0].strip():
            if quality_exclusions is not None:
                quality_exclusions.append(
                    {
                        "question_id": question_id,
                        "image_id": image_id,
                        "reason": "empty_primary_reference_answer",
                    }
                )
            continue
        if not isinstance(original, list) or len(original) != 10:
            raise A2DataError(
                f"question_id {question_id}: expected 10 original annotator records"
            )
        question = raw["question"]
        if not isinstance(question, str) or not question.strip():
            raise A2DataError(f"question_id {question_id}: question must be non-empty")
        sample_id = f"okvqa:{question_id}"
        if sample_id in sample_ids:
            raise A2DataError(f"duplicate sample_id: {sample_id}")
        sample_ids.add(sample_id)
        question_ids.add(question_id)
        rows.append(
            {
                "source_index": source_index,
                "sample_id": sample_id,
                "source_id": raw["id"],
                "question_id": question_id,
                "image_id": image_id,
                "question": question.strip(),
                "reference_answer": answers[0].strip(),
                "answers": [answer.strip() for answer in answers],
                "answers_original": original,
                "question_type": raw["question_type"],
                "answer_type": raw["answer_type"],
                "confidence": raw["confidence"],
            }
        )
    return rows


def extract_smoke_key(row: dict[str, Any], line_no: int) -> tuple[int, str]:
    messages = row.get("messages")
    if not isinstance(messages, list):
        raise A2DataError(f"smoke row {line_no}: messages must be a list")
    question = next(
        (
            message.get("content")
            for message in messages
            if isinstance(message, dict) and message.get("role") == "user"
        ),
        None,
    )
    images = row.get("images")
    if not isinstance(images, list) or not images:
        raise A2DataError(f"smoke row {line_no}: images must be a non-empty list")
    first_image = images[0]
    if isinstance(first_image, dict):
        image_path = first_image.get("path")
    else:
        image_path = first_image
    if not isinstance(question, str) or not isinstance(image_path, str):
        raise A2DataError(f"smoke row {line_no}: cannot resolve question/image path")
    match = COCO_IMAGE_PATTERN.search(Path(image_path).name)
    if not match:
        raise A2DataError(
            f"smoke row {line_no}: cannot parse COCO image ID from {image_path!r}"
        )
    return int(match.group(1)), question.strip()


def select_audit_rows(
    source_rows: Sequence[dict[str, Any]], smoke_path: Path, count: int
) -> tuple[list[dict[str, Any]], set[int]]:
    if count <= 0:
        raise A2DataError("audit count must be positive")
    smoke_rows = read_jsonl(smoke_path)
    if len(smoke_rows) < count:
        raise A2DataError(f"{smoke_path}: need {count} rows, found {len(smoke_rows)}")
    by_key: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in source_rows:
        by_key[(row["image_id"], row["question"])].append(row)
    selected: list[dict[str, Any]] = []
    for line_no, smoke_row in enumerate(smoke_rows[:count], start=1):
        key = extract_smoke_key(smoke_row, line_no)
        matches = by_key.get(key, [])
        if len(matches) != 1:
            raise A2DataError(
                f"smoke row {line_no}: expected one source match for {key}, found {len(matches)}"
            )
        selected.append(matches[0])
    sample_ids = [row["sample_id"] for row in selected]
    if len(set(sample_ids)) != len(sample_ids):
        raise A2DataError("controlled-replay smoke rows contain duplicate samples")
    return selected, {row["image_id"] for row in selected}


def image_rank(seed: int, image_id: int) -> tuple[str, int]:
    value = hashlib.sha256(f"{seed}:{image_id}".encode("utf-8")).hexdigest()
    return value, image_id


def select_grouped_splits(
    source_rows: Sequence[dict[str, Any]],
    excluded_image_ids: set[int],
    seed: int,
    targets: Sequence[tuple[str, int]],
) -> tuple[dict[str, list[dict[str, Any]]], int]:
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in source_rows:
        if row["image_id"] not in excluded_image_ids:
            groups[row["image_id"]].append(row)
    available = sorted(groups, key=lambda image_id: image_rank(seed, image_id))
    selected: dict[str, list[dict[str, Any]]] = {}
    for split_name, target in targets:
        if target <= 0:
            raise A2DataError(f"{split_name} target must be positive")
        chosen: list[int] = []
        remaining = target
        for image_id in available:
            group_size = len(groups[image_id])
            if group_size <= remaining:
                chosen.append(image_id)
                remaining -= group_size
                if remaining == 0:
                    break
        if remaining:
            raise A2DataError(
                f"cannot fill {split_name} exactly; {remaining} samples remain after grouping"
            )
        chosen_set = set(chosen)
        available = [image_id for image_id in available if image_id not in chosen_set]
        rows: list[dict[str, Any]] = []
        for image_id in chosen:
            rows.extend(sorted(groups[image_id], key=lambda row: row["question_id"]))
        selected[split_name] = rows
    unused_rows = sum(len(groups[image_id]) for image_id in available)
    return selected, unused_rows


def get_image_bytes(
    raw_image: Any, source_cache_dirs: Sequence[Path]
) -> tuple[bytes, str]:
    if not isinstance(raw_image, dict):
        raise A2DataError(f"unexpected raw image value: {type(raw_image).__name__}")
    data = raw_image.get("bytes")
    source_path = raw_image.get("path") or ""
    if data is None:
        candidate = Path(source_path)
        candidates = [candidate]
        if not candidate.is_absolute():
            candidates.extend(directory / candidate for directory in source_cache_dirs)
        existing = next((path for path in candidates if path.is_file()), None)
        if existing is None:
            raise A2DataError(
                f"image has no bytes and path is unresolved: {source_path!r}"
            )
        data = existing.read_bytes()
    if not isinstance(data, bytes) or not data:
        raise A2DataError("image bytes must be non-empty")
    return data, str(source_path)


def export_images(
    dataset: Any,
    selected_rows: Sequence[dict[str, Any]],
    write_root: Path,
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    from datasets import Image as DatasetImage

    raw_dataset = dataset.cast_column("image", DatasetImage(decode=False))
    cache_dirs = [
        Path(item["filename"]).resolve().parent for item in dataset.cache_files
    ]
    image_dir = write_root / "images"
    image_dir.mkdir(parents=True)
    image_info: dict[int, dict[str, Any]] = {}
    for row in selected_rows:
        image_id = row["image_id"]
        raw_image = raw_dataset[row["source_index"]]["image"]
        data, source_path = get_image_bytes(raw_image, cache_dirs)
        digest = sha256_bytes(data)
        if image_id in image_info:
            if image_info[image_id]["sha256"] != digest:
                raise A2DataError(f"image_id {image_id}: inconsistent image bytes")
            continue
        try:
            with PILImage.open(io.BytesIO(data)) as image:
                image.verify()
            with PILImage.open(io.BytesIO(data)) as image:
                width, height = image.size
                image_format = (image.format or "unknown").upper()
        except Exception as exc:
            raise A2DataError(
                f"image_id {image_id}: cannot decode image: {exc}"
            ) from exc
        extension = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(
            image_format, ".img"
        )
        filename = f"COCO_train2014_{image_id:012d}{extension}"
        relative_path = Path("images") / filename
        (write_root / relative_path).write_bytes(data)
        image_info[image_id] = {
            "image_id": image_id,
            "path": relative_path.as_posix(),
            "source_path": source_path,
            "sha256": digest,
            "size_bytes": len(data),
            "width": width,
            "height": height,
            "format": image_format,
        }
    manifest_rows = [image_info[image_id] for image_id in sorted(image_info)]
    return image_info, manifest_rows


def make_export_row(
    source_row: dict[str, Any],
    image_info: dict[int, dict[str, Any]],
    logical_root: Path,
) -> dict[str, Any]:
    row = {key: value for key, value in source_row.items() if key != "source_index"}
    image_path = str((logical_root / image_info[row["image_id"]]["path"]).resolve())
    row["image_path"] = image_path
    row["messages"] = [
        {"role": "user", "content": row["question"]},
        {"role": "assistant", "content": row["reference_answer"]},
    ]
    row["images"] = [image_path]
    return row


def artifact_record(
    path: Path, root: Path, row_count: int | None = None
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": path.relative_to(root).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    if row_count is not None:
        result["rows"] = row_count
    return result


def generate_dataset(
    args: argparse.Namespace, write_root: Path, logical_root: Path
) -> dict[str, Any]:
    dataset = load_source_dataset(
        args.dataset, args.subset, args.source_split, args.revision
    )
    quality_exclusions: list[dict[str, Any]] = []
    source_rows = normalize_source_rows(dataset, quality_exclusions)
    quality_excluded_image_ids = {
        row["image_id"] for row in quality_exclusions
    }
    source_rows = [
        row
        for row in source_rows
        if row["image_id"] not in quality_excluded_image_ids
    ]
    audit_rows, excluded_image_ids = select_audit_rows(
        source_rows, args.smoke_result.resolve(), args.audit_count
    )
    targets = (
        ("train", args.train_size),
        ("dev", args.dev_size),
        ("test", args.test_size),
    )
    splits, unused_rows = select_grouped_splits(
        source_rows, excluded_image_ids, args.seed, targets
    )
    all_selected = list(audit_rows)
    for split_name, _ in targets:
        all_selected.extend(splits[split_name])
    image_info, image_manifest_rows = export_images(dataset, all_selected, write_root)

    exported_audit = [
        make_export_row(row, image_info, logical_root) for row in audit_rows
    ]
    exported_splits = {
        split_name: [make_export_row(row, image_info, logical_root) for row in rows]
        for split_name, rows in splits.items()
    }
    audit_path = write_root / "audit_samples.jsonl"
    image_manifest_path = write_root / "image_manifest.jsonl"
    eval_config_path = write_root / "eval_config.json"
    write_jsonl(audit_path, exported_audit)
    write_jsonl(image_manifest_path, image_manifest_rows)
    write_json(eval_config_path, DEFAULT_EVAL_CONFIG)
    for split_name, rows in exported_splits.items():
        write_jsonl(write_root / f"{split_name}.jsonl", rows)

    source_image_counts: dict[int, int] = defaultdict(int)
    for row in source_rows:
        source_image_counts[row["image_id"]] += 1
    split_summary: dict[str, Any] = {}
    for split_name, rows in exported_splits.items():
        path = write_root / f"{split_name}.jsonl"
        split_summary[split_name] = {
            **artifact_record(path, write_root, len(rows)),
            "unique_images": len({row["image_id"] for row in rows}),
        }
    cache_records = source_cache_records(dataset)
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source": {
            "dataset_id": args.dataset,
            "subset": args.subset,
            "split": args.source_split,
            "revision": args.revision,
            "fingerprint": getattr(dataset, "_fingerprint", None),
            "rows": len(dataset),
            "usable_rows": len(source_rows),
            "quality_exclusions": {
                "count": len(quality_exclusions),
                "excluded_source_rows": len(dataset) - len(source_rows),
                "excluded_image_ids": sorted(quality_excluded_image_ids),
                "rows": quality_exclusions,
            },
            "unique_images": len(source_image_counts),
            "questions_per_image": {
                str(size): sum(count == size for count in source_image_counts.values())
                for size in sorted(set(source_image_counts.values()))
            },
            "cache_files": cache_records,
        },
        "software": package_versions(),
        "selection": {
            "seed": args.seed,
            "algorithm": SPLIT_ALGORITHM,
            "targets": {name: size for name, size in targets},
            "audit_count": len(exported_audit),
            "audit_sample_ids": [row["sample_id"] for row in exported_audit],
            "excluded_image_ids": sorted(excluded_image_ids),
            "excluded_source_rows": sum(
                source_image_counts[value] for value in excluded_image_ids
            ),
            "unused_source_rows": unused_rows,
        },
        "splits": split_summary,
        "artifacts": {
            "audit_samples": artifact_record(
                audit_path, write_root, len(exported_audit)
            ),
            "image_manifest": artifact_record(
                image_manifest_path, write_root, len(image_manifest_rows)
            ),
            "eval_config": artifact_record(eval_config_path, write_root),
        },
        "images": {
            "count": len(image_manifest_rows),
            "total_size_bytes": sum(row["size_bytes"] for row in image_manifest_rows),
        },
    }
    write_json(write_root / "manifest.json", manifest)
    return manifest


def compare_trees(expected: Path, actual: Path) -> None:
    expected_files = sorted(
        path.relative_to(expected) for path in expected.rglob("*") if path.is_file()
    )
    actual_files = sorted(
        path.relative_to(actual) for path in actual.rglob("*") if path.is_file()
    )
    if expected_files != actual_files:
        raise A2DataError(
            f"generated file list differs\nexpected={expected_files}\nactual={actual_files}"
        )
    mismatches = [
        path.as_posix()
        for path in expected_files
        if sha256_file(expected / path) != sha256_file(actual / path)
    ]
    if mismatches:
        raise A2DataError(f"reproducibility checksum mismatch: {mismatches}")


def validate_export_row(row: dict[str, Any], context: str) -> None:
    required = {
        "sample_id",
        "source_id",
        "question_id",
        "image_id",
        "image_path",
        "question",
        "reference_answer",
        "answers",
        "answers_original",
        "messages",
        "images",
    }
    missing = sorted(required - row.keys())
    if missing:
        raise A2DataError(f"{context}: missing fields {missing}")
    if row["sample_id"] != f"okvqa:{row['question_id']}":
        raise A2DataError(f"{context}: sample_id/question_id mismatch")
    if not isinstance(row["answers"], list) or len(row["answers"]) != 10:
        raise A2DataError(f"{context}: expected exactly 10 answers")
    if row["reference_answer"] != row["answers"][0]:
        raise A2DataError(f"{context}: reference_answer must equal answers[0]")
    if row["images"] != [row["image_path"]]:
        raise A2DataError(f"{context}: images/image_path mismatch")
    expected_messages = [
        {"role": "user", "content": row["question"]},
        {"role": "assistant", "content": row["reference_answer"]},
    ]
    if row["messages"] != expected_messages:
        raise A2DataError(f"{context}: messages do not match question/reference")


def audit_output(output_dir: Path) -> None:
    output_dir = output_dir.resolve()
    manifest_path = output_dir / "manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise A2DataError(
            f"unsupported manifest schema: {manifest.get('schema_version')!r}"
        )

    artifact_entries: list[dict[str, Any]] = list(manifest["splits"].values())
    artifact_entries.extend(manifest["artifacts"].values())
    for artifact in artifact_entries:
        path = output_dir / artifact["path"]
        if not path.is_file():
            raise A2DataError(f"missing artifact: {path}")
        if path.stat().st_size != artifact["size_bytes"]:
            raise A2DataError(f"size mismatch: {path}")
        if sha256_file(path) != artifact["sha256"]:
            raise A2DataError(f"checksum mismatch: {path}")

    image_manifest = read_jsonl(
        output_dir / manifest["artifacts"]["image_manifest"]["path"]
    )
    if len(image_manifest) != manifest["images"]["count"]:
        raise A2DataError("image manifest count mismatch")
    image_by_id: dict[int, dict[str, Any]] = {}
    for line_no, row in enumerate(image_manifest, start=1):
        image_id = row.get("image_id")
        if not isinstance(image_id, int) or image_id in image_by_id:
            raise A2DataError(
                f"image manifest line {line_no}: invalid/duplicate image_id"
            )
        path = output_dir / row["path"]
        if not path.is_file() or sha256_file(path) != row["sha256"]:
            raise A2DataError(
                f"image_id {image_id}: missing image or checksum mismatch"
            )
        try:
            with PILImage.open(path) as image:
                image.verify()
            with PILImage.open(path) as image:
                if list(image.size) != [row["width"], row["height"]]:
                    raise A2DataError(f"image_id {image_id}: dimensions mismatch")
        except A2DataError:
            raise
        except Exception as exc:
            raise A2DataError(f"image_id {image_id}: cannot decode: {exc}") from exc
        image_by_id[image_id] = row

    split_rows: dict[str, list[dict[str, Any]]] = {}
    all_sample_ids: set[str] = set()
    all_question_ids: set[int] = set()
    split_image_ids: dict[str, set[int]] = {}
    for split_name in ("train", "dev", "test"):
        split_info = manifest["splits"][split_name]
        rows = read_jsonl(output_dir / split_info["path"])
        if len(rows) != split_info["rows"]:
            raise A2DataError(f"{split_name}: row count mismatch")
        for line_no, row in enumerate(rows, start=1):
            validate_export_row(row, f"{split_name}:{line_no}")
            if (
                row["sample_id"] in all_sample_ids
                or row["question_id"] in all_question_ids
            ):
                raise A2DataError(
                    f"{split_name}:{line_no}: duplicate sample/question ID"
                )
            all_sample_ids.add(row["sample_id"])
            all_question_ids.add(row["question_id"])
            if row["image_id"] not in image_by_id:
                raise A2DataError(f"{split_name}:{line_no}: image absent from manifest")
            expected_path = str(
                (output_dir / image_by_id[row["image_id"]]["path"]).resolve()
            )
            if row["image_path"] != expected_path:
                raise A2DataError(f"{split_name}:{line_no}: image path mismatch")
        image_ids = {row["image_id"] for row in rows}
        if len(image_ids) != split_info["unique_images"]:
            raise A2DataError(f"{split_name}: unique image count mismatch")
        split_rows[split_name] = rows
        split_image_ids[split_name] = image_ids

    for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
        overlap = split_image_ids[left] & split_image_ids[right]
        if overlap:
            raise A2DataError(
                f"image leakage between {left}/{right}: {sorted(overlap)[:10]}"
            )

    audit_rows = read_jsonl(output_dir / manifest["artifacts"]["audit_samples"]["path"])
    audit_image_ids: set[int] = set()
    for line_no, row in enumerate(audit_rows, start=1):
        validate_export_row(row, f"audit:{line_no}")
        audit_image_ids.add(row["image_id"])
    formal_images = set().union(*split_image_ids.values())
    quality_info = manifest["source"].get("quality_exclusions", {})
    quality_rows = quality_info.get("rows", [])
    quality_image_ids = set(quality_info.get("excluded_image_ids", []))
    if quality_info.get("count") != len(quality_rows):
        raise A2DataError("quality exclusion count does not match its records")
    if quality_image_ids & formal_images:
        raise A2DataError("data-quality excluded images leaked into formal splits")
    if audit_image_ids & formal_images:
        raise A2DataError("controlled-replay images leaked into formal splits")
    if sorted(audit_image_ids) != manifest["selection"]["excluded_image_ids"]:
        raise A2DataError("audit image IDs do not match the manifest exclusion list")

    print("A2 audit: PASS")
    print(
        "rows: "
        + ", ".join(f"{name}={len(rows)}" for name, rows in split_rows.items())
        + f", audit={len(audit_rows)}"
    )
    print(
        "unique images: "
        + ", ".join(f"{name}={len(values)}" for name, values in split_image_ids.items())
    )
    print("cross-split image intersections: train/dev=0, train/test=0, dev/test=0")
    print(
        "data-quality exclusions: "
        f"rows={quality_info.get('excluded_source_rows', 0)}, "
        f"images={len(quality_image_ids)}"
    )
    print(f"manifest_sha256: {sha256_file(manifest_path)}")


def run_prepare(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists() and not args.verify_existing:
        raise A2DataError(
            f"output already exists: {output_dir}; use --verify-existing to reproduce-check it"
        )
    if args.verify_existing and not output_dir.is_dir():
        raise A2DataError(f"cannot verify missing output directory: {output_dir}")

    temp_path: Path | None = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.prepare-", dir=output_dir.parent)
    )
    try:
        assert temp_path is not None
        manifest = generate_dataset(args, temp_path, output_dir)
        if args.verify_existing:
            compare_trees(temp_path, output_dir)
            print("A2 reproducibility check: PASS")
        else:
            os.replace(temp_path, output_dir)
            temp_path = None
            print(f"A2 data prepared: {output_dir}")
        print(
            "rows: "
            + ", ".join(
                f"{name}={info['rows']}" for name, info in manifest["splits"].items()
            )
            + f", audit={manifest['selection']['audit_count']}"
        )
        print(f"seed: {manifest['selection']['seed']}")
        print("next: run the audit subcommand and inspect audit_samples.jsonl")
    finally:
        if temp_path is not None and temp_path.exists():
            shutil.rmtree(temp_path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="export deterministic A2 data")
    prepare.add_argument("--dataset", default="swift/OK-VQA_train")
    prepare.add_argument("--subset", default="default")
    prepare.add_argument("--source-split", default="train")
    prepare.add_argument("--revision", default="master")
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--train-size", type=int, default=1000)
    prepare.add_argument("--dev-size", type=int, default=200)
    prepare.add_argument("--test-size", type=int, default=300)
    prepare.add_argument("--audit-count", type=int, default=5)
    prepare.add_argument(
        "--smoke-result",
        type=Path,
        default=Path("outputs/paligemma2_baseline_okvqa_50.jsonl"),
    )
    prepare.add_argument("--output-dir", type=Path, default=Path("data/a2"))
    prepare.add_argument(
        "--verify-existing",
        action="store_true",
        help="regenerate in a temporary directory and compare every checksum",
    )
    prepare.set_defaults(func=run_prepare)

    audit = subparsers.add_parser("audit", help="validate an existing A2 export")
    audit.add_argument("--manifest", type=Path, default=Path("data/a2/manifest.json"))
    audit.set_defaults(
        func=lambda args: (audit_output(args.manifest.resolve().parent), 0)[1]
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return args.func(args)
    except A2DataError as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
