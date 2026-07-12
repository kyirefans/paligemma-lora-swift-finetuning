from __future__ import annotations

import importlib.util
import io
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

from datasets import Dataset, Image as DatasetImage
from PIL import Image as PILImage


ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {relative_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


evaluate = load_script("a2_evaluate", "scripts/05_evaluate_vqa.py")
prepare = load_script("a2_prepare", "scripts/06_prepare_a2_data.py")


def source_row(question_id: int, image_id: int, answer: str = "two") -> dict:
    return {
        "source_index": question_id,
        "sample_id": f"okvqa:{question_id}",
        "source_id": question_id,
        "question_id": question_id,
        "image_id": image_id,
        "question": f"Question {question_id}?",
        "reference_answer": answer,
        "answers": [answer] * 10,
        "answers_original": [
            {
                "answer": answer,
                "raw_answer": answer,
                "answer_confidence": "yes",
                "answer_id": index,
            }
            for index in range(1, 11)
        ],
        "question_type": "test",
        "answer_type": "number",
        "confidence": 3,
    }


class NormalizationTests(unittest.TestCase):
    def test_primary_normalizer_is_frozen(self):
        self.assertEqual(evaluate.normalize_answer("The TWO, cats!"), "2 cats")
        self.assertEqual(evaluate.normalize_answer("Pony-tail"), "pony tail")

    def test_official_vqa_normalizer(self):
        self.assertEqual(evaluate.normalize_vqa_answer("The two, cats!"), "2 cats")
        self.assertEqual(evaluate.normalize_vqa_answer("isnt"), "isn't")
        self.assertEqual(evaluate.normalize_vqa_answer("none"), "0")

    def test_official_leave_one_out_consensus_scores(self):
        expected = {0: 0.0, 1: 0.3, 2: 0.6, 3: 0.9, 4: 1.0, 10: 1.0}
        for matches, score in expected.items():
            with self.subTest(matches=matches):
                answers = ["yes"] * matches + ["no"] * (10 - matches)
                actual, _, _ = evaluate.official_vqa_score("yes", answers)
                self.assertAlmostEqual(actual, score)

    def test_vqa_requires_ten_answers(self):
        with self.assertRaises(evaluate.EvaluationError):
            evaluate.official_vqa_score("yes", ["yes"] * 9)


class SplitTests(unittest.TestCase):
    def test_realistic_empty_non_primary_answer_is_retained(self):
        class Metadata:
            def __iter__(self):
                yield {
                    "answers": ["two"] + [""] + ["two"] * 8,
                    "answers_original": [{} for _ in range(10)],
                    "id_image": 7,
                    "question_id": 9,
                    "question": "How many?",
                    "id": 0,
                    "question_type": "number",
                    "answer_type": "number",
                    "confidence": 3,
                }

        class Dataset:
            def select_columns(self, _columns):
                return Metadata()

        rows = prepare.normalize_source_rows(Dataset())
        self.assertEqual(rows[0]["reference_answer"], "two")
        self.assertEqual(rows[0]["answers"][1], "")

    def test_empty_primary_answer_is_excluded_and_recorded(self):
        class Metadata:
            def __iter__(self):
                yield {
                    "answers": [""] + ["b"] * 9,
                    "answers_original": [{} for _ in range(10)],
                    "id_image": 178275,
                    "question_id": 1782755,
                    "question": "Type a or b?",
                    "id": 0,
                    "question_type": "other",
                    "answer_type": "other",
                    "confidence": 3,
                }

        class Dataset:
            def select_columns(self, _columns):
                return Metadata()

        exclusions = []
        rows = prepare.normalize_source_rows(Dataset(), exclusions)
        self.assertEqual(rows, [])
        self.assertEqual(
            exclusions,
            [
                {
                    "question_id": 1782755,
                    "image_id": 178275,
                    "reason": "empty_primary_reference_answer",
                }
            ],
        )

    def test_grouped_split_is_exact_disjoint_and_reproducible(self):
        rows = [source_row(index, index) for index in range(1, 31)]
        rows.extend([source_row(101, 100), source_row(102, 100)])
        targets = (("train", 10), ("dev", 5), ("test", 7))
        first, unused_first = prepare.select_grouped_splits(rows, {1}, 42, targets)
        second, unused_second = prepare.select_grouped_splits(rows, {1}, 42, targets)
        self.assertEqual(first, second)
        self.assertEqual(unused_first, unused_second)
        self.assertEqual(
            {name: len(values) for name, values in first.items()}, dict(targets)
        )
        images = {
            name: {row["image_id"] for row in values} for name, values in first.items()
        }
        self.assertFalse(images["train"] & images["dev"])
        self.assertFalse(images["train"] & images["test"])
        self.assertFalse(images["dev"] & images["test"])
        self.assertNotIn(1, set().union(*images.values()))
        for values in first.values():
            selected_ids = {row["question_id"] for row in values}
            self.assertEqual(101 in selected_ids, 102 in selected_ids)


class SyntheticExportTests(unittest.TestCase):
    @staticmethod
    def jpeg_bytes(color: int) -> bytes:
        buffer = io.BytesIO()
        PILImage.new("RGB", (4, 3), (color % 255, 20, 30)).save(buffer, format="JPEG")
        return buffer.getvalue()

    def make_dataset(self) -> Dataset:
        rows = []
        for index in range(1, 31):
            image_id = index
            rows.append((index, image_id, self.jpeg_bytes(image_id)))
        # Exercise the same-image/multiple-question invariant.
        rows.extend(
            [
                (101, 100, self.jpeg_bytes(100)),
                (102, 100, self.jpeg_bytes(100)),
            ]
        )
        data = {
            "image": [
                {
                    "bytes": image_bytes,
                    "path": f"COCO_train2014_{image_id:012d}.jpg",
                }
                for _, image_id, image_bytes in rows
            ],
            "question_type": ["synthetic"] * len(rows),
            "confidence": [3] * len(rows),
            "answers": [["two"] * 10 for _ in rows],
            "answers_original": [
                [
                    {
                        "answer": "two",
                        "raw_answer": "two",
                        "answer_confidence": "yes",
                        "answer_id": answer_id,
                    }
                    for answer_id in range(1, 11)
                ]
                for _ in rows
            ],
            "id_image": [image_id for _, image_id, _ in rows],
            "answer_type": ["number"] * len(rows),
            "question_id": [question_id for question_id, _, _ in rows],
            "question": [f"Question {question_id}?" for question_id, _, _ in rows],
            "id": list(range(len(rows))),
        }
        return Dataset.from_dict(data).cast_column("image", DatasetImage(decode=False))

    def test_generate_and_audit_synthetic_export(self):
        dataset = self.make_dataset()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            smoke_path = root / "smoke.jsonl"
            smoke_rows = [
                {
                    "messages": [
                        {"role": "user", "content": f"Question {question_id}?"},
                        {"role": "assistant", "content": "prediction"},
                    ],
                    "images": [
                        {
                            "bytes": "<<<bytes>>>",
                            "path": f"COCO_train2014_{image_id:012d}.jpg",
                        }
                    ],
                }
                for question_id, image_id in ((1, 1), (2, 2))
            ]
            prepare.write_jsonl(smoke_path, smoke_rows)
            output = root / "a2"
            output.mkdir()
            args = Namespace(
                dataset="synthetic/OK-VQA",
                subset="default",
                source_split="train",
                revision="test",
                smoke_result=smoke_path,
                audit_count=2,
                train_size=10,
                dev_size=5,
                test_size=7,
                seed=42,
            )
            fake_cache = [{"path": "synthetic", "size_bytes": 0, "sha256": "0"}]
            with (
                mock.patch.object(prepare, "load_source_dataset", return_value=dataset),
                mock.patch.object(
                    prepare, "source_cache_records", return_value=fake_cache
                ),
            ):
                manifest = prepare.generate_dataset(args, output, output)
            self.assertEqual(manifest["splits"]["train"]["rows"], 10)
            self.assertEqual(manifest["splits"]["dev"]["rows"], 5)
            self.assertEqual(manifest["splits"]["test"]["rows"], 7)
            self.assertEqual(manifest["source"]["quality_exclusions"]["count"], 0)
            prepare.audit_output(output)


class FormalEvaluationTests(unittest.TestCase):
    def make_pair(self, image_path: Path):
        source = source_row(7, 70)
        source.pop("source_index")
        source["image_path"] = str(image_path.resolve())
        source["images"] = [source["image_path"]]
        source["messages"] = [
            {"role": "user", "content": source["question"]},
            {"role": "assistant", "content": source["reference_answer"]},
        ]
        result = {
            "response": "2",
            "labels": "two",
            "messages": [
                {"role": "user", "content": source["question"]},
                {"role": "assistant", "content": "2"},
            ],
            "images": [{"bytes": None, "path": source["image_path"]}],
        }
        return source, result

    def test_formal_join_and_dual_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            source, result = self.make_pair(Path(directory) / "image.jpg")
            metrics, enriched = evaluate.evaluate_formal(
                [source], [result], "response", "labels", {"frozen": True}, "abc"
            )
        self.assertEqual(metrics["normalized_exact_match"]["value"], 1.0)
        # All ten official references are literally "two". The official evaluator
        # does not normalize unanimous references, so prediction "2" scores zero.
        self.assertEqual(metrics["vqa_accuracy"]["value"], 0.0)
        self.assertEqual(enriched[0]["sample_id"], "okvqa:7")
        self.assertEqual(enriched[0]["eval_config_sha256"], "abc")

    def test_formal_join_rejects_question_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            source, result = self.make_pair(Path(directory) / "image.jpg")
            result["messages"][0]["content"] = "Different question"
            with self.assertRaises(evaluate.EvaluationError):
                evaluate.evaluate_formal(
                    [source], [result], "response", "labels", None, None
                )

    def test_parser_accepts_optional_run_metadata(self):
        parser = evaluate.build_parser()
        args = parser.parse_args(
            ["result.jsonl", "--source", "source.jsonl", "--run-metadata", "run.json"]
        )
        self.assertEqual(args.run_metadata, Path("run.json"))


if __name__ == "__main__":
    unittest.main()
