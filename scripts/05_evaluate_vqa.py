#!/usr/bin/env python3
"""Evaluate SWIFT VQA results with traceable single- and ten-answer metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Sequence


ARTICLES = {"a", "an", "the"}
NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}
VQA_NUMBER_WORDS = {"none": "0", **NUMBER_WORDS}
TOKEN_PATTERN = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+(?:'[^\W\d_]+)*", re.UNICODE)

# The following tables and punctuation behavior reproduce the official VQA
# Python evaluator. They are intentionally separate from the project's EM
# normalizer above: the two metrics answer different questions.
VQA_CONTRACTIONS = {
    "aint": "ain't",
    "arent": "aren't",
    "cant": "can't",
    "couldve": "could've",
    "couldnt": "couldn't",
    "couldn'tve": "couldn't've",
    "couldnt've": "couldn't've",
    "didnt": "didn't",
    "doesnt": "doesn't",
    "dont": "don't",
    "hadnt": "hadn't",
    "hadnt've": "hadn't've",
    "hadn'tve": "hadn't've",
    "hasnt": "hasn't",
    "havent": "haven't",
    "hed": "he'd",
    "hed've": "he'd've",
    "he'dve": "he'd've",
    "hes": "he's",
    "howd": "how'd",
    "howll": "how'll",
    "hows": "how's",
    "Id've": "I'd've",
    "I'dve": "I'd've",
    "Im": "I'm",
    "Ive": "I've",
    "isnt": "isn't",
    "itd": "it'd",
    "itd've": "it'd've",
    "it'dve": "it'd've",
    "itll": "it'll",
    "let's": "let's",
    "maam": "ma'am",
    "mightnt": "mightn't",
    "mightnt've": "mightn't've",
    "mightn'tve": "mightn't've",
    "mightve": "might've",
    "mustnt": "mustn't",
    "mustve": "must've",
    "neednt": "needn't",
    "notve": "not've",
    "oclock": "o'clock",
    "oughtnt": "oughtn't",
    "ow's'at": "'ow's'at",
    "'ows'at": "'ow's'at",
    "'ow'sat": "'ow's'at",
    "shant": "shan't",
    "shed've": "she'd've",
    "she'dve": "she'd've",
    "she's": "she's",
    "shouldve": "should've",
    "shouldnt": "shouldn't",
    "shouldnt've": "shouldn't've",
    "shouldn'tve": "shouldn't've",
    "somebody'd": "somebodyd",
    "somebodyd've": "somebody'd've",
    "somebody'dve": "somebody'd've",
    "somebodyll": "somebody'll",
    "somebodys": "somebody's",
    "someoned": "someone'd",
    "someoned've": "someone'd've",
    "someone'dve": "someone'd've",
    "someonell": "someone'll",
    "someones": "someone's",
    "somethingd": "something'd",
    "somethingd've": "something'd've",
    "something'dve": "something'd've",
    "somethingll": "something'll",
    "thats": "that's",
    "thered": "there'd",
    "thered've": "there'd've",
    "there'dve": "there'd've",
    "therere": "there're",
    "theres": "there's",
    "theyd": "they'd",
    "theyd've": "they'd've",
    "they'dve": "they'd've",
    "theyll": "they'll",
    "theyre": "they're",
    "theyve": "they've",
    "twas": "'twas",
    "wasnt": "wasn't",
    "wed've": "we'd've",
    "we'dve": "we'd've",
    "weve": "we've",
    "werent": "weren't",
    "whatll": "what'll",
    "whatre": "what're",
    "whats": "what's",
    "whatve": "what've",
    "whens": "when's",
    "whered": "where'd",
    "wheres": "where's",
    "whereve": "where've",
    "whod": "who'd",
    "whod've": "who'd've",
    "who'dve": "who'd've",
    "wholl": "who'll",
    "whos": "who's",
    "whove": "who've",
    "whyll": "why'll",
    "whyre": "why're",
    "whys": "why's",
    "wont": "won't",
    "wouldve": "would've",
    "wouldnt": "wouldn't",
    "wouldnt've": "wouldn't've",
    "wouldn'tve": "wouldn't've",
    "yall": "y'all",
    "yall'll": "y'all'll",
    "y'allll": "y'all'll",
    "yall'd've": "y'all'd've",
    "y'alld've": "y'all'd've",
    "y'all'dve": "y'all'd've",
    "youd": "you'd",
    "youd've": "you'd've",
    "you'dve": "you'd've",
    "youll": "you'll",
    "youre": "you're",
    "youve": "you've",
}
VQA_PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
VQA_COMMA_STRIP = re.compile(r"(\d)(,)(\d)")
VQA_PUNCTUATION = [
    ";",
    "/",
    "[",
    "]",
    '"',
    "{",
    "}",
    "(",
    ")",
    "=",
    "+",
    "\\",
    "_",
    "-",
    ">",
    "<",
    "@",
    "`",
    ",",
    "?",
    "!",
]


class EvaluationError(RuntimeError):
    """Raised when result provenance or evaluation inputs are invalid."""


def normalize_answer(value: str) -> str:
    """Apply the project's frozen normalization for single-answer exact match."""
    text = unicodedata.normalize("NFKC", value).casefold()
    text = text.replace("’", "'").replace("‘", "'")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    tokens = TOKEN_PATTERN.findall(text)
    normalized = (NUMBER_WORDS.get(token, token) for token in tokens)
    return " ".join(token for token in normalized if token not in ARTICLES)


def normalize_vqa_answer(value: str) -> str:
    """Apply the punctuation, digit/article, and contraction rules from VQAEval."""
    text = value.replace("\n", " ").replace("\t", " ").strip()
    output = text
    for punctuation in VQA_PUNCTUATION:
        if (
            punctuation + " " in text
            or " " + punctuation in text
            or VQA_COMMA_STRIP.search(text) is not None
        ):
            output = output.replace(punctuation, "")
        else:
            output = output.replace(punctuation, " ")
    output = VQA_PERIOD_STRIP.sub("", output)
    words: list[str] = []
    for word in output.lower().split():
        word = VQA_NUMBER_WORDS.get(word, word)
        if word not in ARTICLES:
            words.append(VQA_CONTRACTIONS.get(word, word))
    return " ".join(words)


def official_vqa_score(
    prediction: str, answers: Sequence[str]
) -> tuple[float, str, list[str]]:
    """Return official leave-one-out VQA accuracy and the values actually compared."""
    if len(answers) != 10 or not all(isinstance(answer, str) for answer in answers):
        raise EvaluationError(
            "official VQA accuracy requires exactly ten string answers"
        )
    prediction = prediction.replace("\n", " ").replace("\t", " ").strip()
    cleaned_answers = [
        answer.replace("\n", " ").replace("\t", " ").strip() for answer in answers
    ]
    # The reference implementation only applies punctuation/digit normalization
    # when annotator answers are not all identical.
    if len(set(cleaned_answers)) > 1:
        compared_prediction = normalize_vqa_answer(prediction)
        compared_answers = [normalize_vqa_answer(answer) for answer in cleaned_answers]
    else:
        compared_prediction = prediction
        compared_answers = cleaned_answers
    per_annotator: list[float] = []
    for held_out_index in range(len(compared_answers)):
        matches = sum(
            answer == compared_prediction
            for index, answer in enumerate(compared_answers)
            if index != held_out_index
        )
        per_annotator.append(min(1.0, matches / 3.0))
    return (
        sum(per_annotator) / len(per_annotator),
        compared_prediction,
        compared_answers,
    )


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise EvaluationError(f"{path}: expected a JSON object")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise EvaluationError(f"{path}:{line_no}: expected a JSON object")
                rows.append(value)
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationError(f"cannot read JSONL {path}: {exc}") from exc
    return rows


def write_json(path: Path, value: Any) -> None:
    if path.exists():
        raise EvaluationError(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(value))


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    if path.exists():
        raise EvaluationError(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        for row in rows:
            handle.write(canonical_json_bytes(row))


def get_text(row: dict[str, Any], key: str, line_no: int) -> str:
    value = row.get(key)
    if not isinstance(value, str):
        raise EvaluationError(f"line {line_no}: {key!r} must be a string")
    return value.strip()


def result_question(row: dict[str, Any], line_no: int) -> str:
    messages = row.get("messages")
    if not isinstance(messages, list):
        raise EvaluationError(f"result line {line_no}: messages must be a list")
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content.strip()
    raise EvaluationError(f"result line {line_no}: no user question found")


def result_image_path(row: dict[str, Any], line_no: int) -> str:
    images = row.get("images")
    if not isinstance(images, list) or not images:
        raise EvaluationError(f"result line {line_no}: images must be non-empty")
    image = images[0]
    if isinstance(image, dict):
        image = image.get("path")
    if not isinstance(image, str):
        raise EvaluationError(f"result line {line_no}: invalid image path")
    return str(Path(image).resolve())


def evaluate_legacy(
    rows: Sequence[dict[str, Any]], prediction_key: str, label_key: str
) -> tuple[dict[str, Any], list[tuple[int, str, str, str, str]]]:
    raw_correct = 0
    normalized_correct = 0
    mismatches: list[tuple[int, str, str, str, str]] = []
    for line_no, row in enumerate(rows, start=1):
        prediction = get_text(row, prediction_key, line_no)
        label = get_text(row, label_key, line_no)
        normalized_prediction = normalize_answer(prediction)
        normalized_label = normalize_answer(label)
        raw_correct += prediction == label
        normalized_correct += normalized_prediction == normalized_label
        if normalized_prediction != normalized_label:
            mismatches.append(
                (line_no, prediction, label, normalized_prediction, normalized_label)
            )
    total = len(rows)
    return (
        {
            "rows": total,
            "raw_correct": raw_correct,
            "raw_exact_match": raw_correct / total,
            "normalized_correct": normalized_correct,
            "normalized_exact_match": normalized_correct / total,
        },
        mismatches,
    )


def evaluate_formal(
    source_rows: Sequence[dict[str, Any]],
    result_rows: Sequence[dict[str, Any]],
    prediction_key: str,
    label_key: str,
    eval_config: dict[str, Any] | None,
    eval_config_sha256: str | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if len(source_rows) != len(result_rows):
        raise EvaluationError(
            f"source/result row counts differ: {len(source_rows)} != {len(result_rows)}"
        )
    if not source_rows:
        raise EvaluationError("source/result files contain no rows")
    enriched: list[dict[str, Any]] = []
    sample_ids: set[str] = set()
    raw_correct = 0
    normalized_correct = 0
    vqa_total = 0.0
    for line_no, (source, result) in enumerate(zip(source_rows, result_rows), start=1):
        sample_id = source.get("sample_id")
        if not isinstance(sample_id, str) or sample_id in sample_ids:
            raise EvaluationError(f"source line {line_no}: missing/duplicate sample_id")
        sample_ids.add(sample_id)
        question = source.get("question")
        image_path = source.get("image_path")
        reference = source.get("reference_answer")
        answers = source.get("answers")
        if not all(
            isinstance(value, str) for value in (question, image_path, reference)
        ):
            raise EvaluationError(f"source line {line_no}: invalid traceability fields")
        if not isinstance(answers, list):
            raise EvaluationError(f"source line {line_no}: answers must be a list")
        prediction = get_text(result, prediction_key, line_no)
        result_label = get_text(result, label_key, line_no)
        if result_question(result, line_no) != question:
            raise EvaluationError(f"line {line_no}: source/result question mismatch")
        if result_image_path(result, line_no) != str(Path(image_path).resolve()):
            raise EvaluationError(f"line {line_no}: source/result image mismatch")
        if result_label != reference:
            raise EvaluationError(
                f"line {line_no}: SWIFT label does not equal source answers[0]"
            )
        normalized_prediction = normalize_answer(prediction)
        normalized_reference = normalize_answer(reference)
        raw_match = prediction == reference
        normalized_match = normalized_prediction == normalized_reference
        vqa_score, vqa_prediction, vqa_answers = official_vqa_score(prediction, answers)
        raw_correct += raw_match
        normalized_correct += normalized_match
        vqa_total += vqa_score
        enriched_row = dict(source)
        enriched_row.update(
            {
                "raw_prediction": prediction,
                "normalized_prediction": normalized_prediction,
                "normalized_reference": normalized_reference,
                "raw_exact_match": raw_match,
                "normalized_exact_match": normalized_match,
                "vqa_compared_prediction": vqa_prediction,
                "vqa_compared_answers": vqa_answers,
                "vqa_accuracy": vqa_score,
                "eval_config_sha256": eval_config_sha256,
            }
        )
        enriched.append(enriched_row)
    total = len(enriched)
    metrics: dict[str, Any] = {
        "schema_version": 1,
        "rows": total,
        "raw_exact_match": {
            "correct": raw_correct,
            "total": total,
            "value": raw_correct / total,
        },
        "normalized_exact_match": {
            "correct": normalized_correct,
            "total": total,
            "value": normalized_correct / total,
            "role": "primary",
            "reference": "answers[0]",
            "normalizer": "a2_normalized_exact_match_v1",
        },
        "vqa_accuracy": {
            "sum": vqa_total,
            "total": total,
            "value": vqa_total / total,
            "role": "secondary",
            "references": "ten annotator answers",
            "normalizer": "official_vqa_v1",
        },
        "eval_config_sha256": eval_config_sha256,
        "eval_config": eval_config,
    }
    return metrics, enriched


def print_metrics(metrics: dict[str, Any]) -> None:
    total = metrics["rows"]
    if isinstance(metrics["raw_exact_match"], dict):
        raw = metrics["raw_exact_match"]
        normalized = metrics["normalized_exact_match"]
        vqa = metrics["vqa_accuracy"]
        print(f"rows: {total}")
        print(f"raw_exact_match: {raw['correct']}/{total} ({raw['value']:.4f})")
        print(
            "normalized_exact_match: "
            f"{normalized['correct']}/{total} ({normalized['value']:.4f}) [primary]"
        )
        print(f"vqa_accuracy: {vqa['value']:.4f} [secondary]")
    else:
        print(f"rows: {total}")
        print(
            "raw_exact_match: "
            f"{metrics['raw_correct']}/{total} ({metrics['raw_exact_match']:.4f})"
        )
        print(
            "normalized_exact_match: "
            f"{metrics['normalized_correct']}/{total} "
            f"({metrics['normalized_exact_match']:.4f})"
        )


def show_formal_samples(rows: Sequence[dict[str, Any]], count: int) -> None:
    for index, row in enumerate(rows[: max(count, 0)], start=1):
        print(f"sample {index} ({row['sample_id']}):")
        print(f"  question:   {row['question']}")
        print(
            f"  prediction: {row['raw_prediction']!r} -> {row['normalized_prediction']!r}"
        )
        print(
            f"  reference:  {row['reference_answer']!r} -> {row['normalized_reference']!r}"
        )
        print(f"  normalized_exact_match: {int(row['normalized_exact_match'])}")
        print(f"  vqa_accuracy: {row['vqa_accuracy']:.4f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--prediction-key", default="response")
    parser.add_argument("--label-key", default="labels")
    parser.add_argument("--show-mismatches", type=int, default=0)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--eval-config", type=Path)
    parser.add_argument(
        "--run-metadata",
        type=Path,
        help="Optional provenance JSON embedded without affecting metrics",
    )
    parser.add_argument("--enriched-output", type=Path)
    parser.add_argument("--summary-output", type=Path)
    parser.add_argument("--show-samples", type=int, default=0)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        result_rows = load_jsonl(args.result)
        if not result_rows:
            raise EvaluationError(f"{args.result}: no rows")
        formal_only_args = (
            args.eval_config,
            args.run_metadata,
            args.enriched_output,
            args.summary_output,
            args.show_samples,
        )
        if args.source is None:
            if any(formal_only_args):
                raise EvaluationError(
                    "--eval-config/--enriched-output/--summary-output/--show-samples "
                    "require --source"
                )
            metrics, mismatches = evaluate_legacy(
                result_rows, args.prediction_key, args.label_key
            )
            print_metrics(metrics)
            for (
                line_no,
                prediction,
                label,
                normalized_prediction,
                normalized_label,
            ) in mismatches[: max(args.show_mismatches, 0)]:
                print(f"mismatch line {line_no}:")
                print(f"  prediction: {prediction!r} -> {normalized_prediction!r}")
                print(f"  label:      {label!r} -> {normalized_label!r}")
            return 0

        source_rows = load_jsonl(args.source)
        eval_config = load_json(args.eval_config) if args.eval_config else None
        eval_config_sha256 = sha256_file(args.eval_config) if args.eval_config else None
        metrics, enriched = evaluate_formal(
            source_rows,
            result_rows,
            args.prediction_key,
            args.label_key,
            eval_config,
            eval_config_sha256,
        )
        if args.run_metadata:
            run_metadata = load_json(args.run_metadata)
            run_metadata_sha256 = sha256_file(args.run_metadata)
            metrics["run_metadata"] = run_metadata
            metrics["run_metadata_sha256"] = run_metadata_sha256
            for row in enriched:
                row["run_metadata_sha256"] = run_metadata_sha256
        metrics["artifacts"] = {
            "source": {
                "path": str(args.source.resolve()),
                "sha256": sha256_file(args.source),
            },
            "raw_predictions": {
                "path": str(args.result.resolve()),
                "sha256": sha256_file(args.result),
            },
        }
        if args.run_metadata:
            metrics["artifacts"]["run_metadata"] = {
                "path": str(args.run_metadata.resolve()),
                "sha256": sha256_file(args.run_metadata),
            }
        if args.enriched_output:
            write_jsonl(args.enriched_output, enriched)
            metrics["artifacts"]["enriched_predictions"] = {
                "path": str(args.enriched_output.resolve()),
                "sha256": sha256_file(args.enriched_output),
            }
        if args.summary_output:
            write_json(args.summary_output, metrics)
        print_metrics(metrics)
        show_formal_samples(enriched, args.show_samples)
        if args.show_mismatches:
            mismatches = [row for row in enriched if not row["normalized_exact_match"]]
            show_formal_samples(mismatches, args.show_mismatches)
        if args.enriched_output:
            print(f"enriched_predictions: {args.enriched_output}")
        if args.summary_output:
            print(f"metrics_summary: {args.summary_output}")
            print(f"metrics_summary_sha256: {sha256_file(args.summary_output)}")
        return 0
    except EvaluationError as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
