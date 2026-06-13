import json
import tempfile
import unittest
from pathlib import Path

from scripts.data.create_lyric_mutation_tiny import write_tiny_subset
from scripts.data.split_lyric_mutation_data import split_dataset
from scripts.data.validate_lyric_mutation_dataset import ValidationReport, validate_raw, validate_sft
from scripts.eval.evaluate_lyric_mutation_outputs import evaluate_record


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sft_row(row_id: str = "example") -> dict:
    return {
        "id": row_id,
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "user"},
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "selected_spans": [{"start": 0, "end": 0, "reason": "test"}],
                        "mutation_plan": ["specificity_boost"],
                        "mutated_bars": ["bar one", "bar two"],
                    }
                ),
            },
        ],
        "source": "lyric_mutation",
    }


class TestLyricMutationTrainingPrep(unittest.TestCase):
    def test_validation_catches_invalid_raw_operator(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            raw_path = Path(tmp_dir) / "raw.jsonl"
            sft_path = Path(tmp_dir) / "sft.jsonl"
            write_jsonl(
                raw_path,
                [
                    {
                        "input_bars": ["seed"],
                        "mutated_bars": ["out"],
                        "output_bars": 1,
                        "operators": ["not_real"],
                        "selected_spans": [{"start": 0, "end": 0}],
                        "mutation_plan": ["specificity_boost"],
                        "operators_used": ["specificity_boost"],
                        "persona": "Blacklight",
                        "target_emotion": "reflective",
                        "rhyme_density": "medium",
                    }
                ],
            )
            write_jsonl(sft_path, [sft_row()])
            report = ValidationReport()
            validate_raw(raw_path, report)
            validate_sft(sft_path, report)
            self.assertGreater(report.invalid_operator_count, 0)
            self.assertTrue(report.failed)

    def test_split_preserves_total_count(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            input_path = Path(tmp_dir) / "sft.jsonl"
            train_path = Path(tmp_dir) / "train.jsonl"
            eval_path = Path(tmp_dir) / "eval.jsonl"
            rows = [sft_row(str(i)) for i in range(10)]
            write_jsonl(input_path, rows)
            train_count, eval_count = split_dataset(input_path, train_path, eval_path, eval_ratio=0.2, seed=42)
            self.assertEqual(train_count + eval_count, 10)
            self.assertEqual(len(train_path.read_text(encoding="utf-8").splitlines()), train_count)
            self.assertEqual(len(eval_path.read_text(encoding="utf-8").splitlines()), eval_count)

    def test_tiny_subset_writes_requested_number(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            input_path = Path(tmp_dir) / "train.jsonl"
            output_path = Path(tmp_dir) / "tiny.jsonl"
            write_jsonl(input_path, [sft_row(str(i)) for i in range(5)])
            count = write_tiny_subset(input_path, output_path, n=3)
            self.assertEqual(count, 3)
            self.assertEqual(len(output_path.read_text(encoding="utf-8").splitlines()), 3)

    def test_evaluator_catches_invalid_json_model_output(self):
        ok, failures = evaluate_record(
            {
                "input_bars": ["seed"],
                "controls": {"output_bars": 2, "operators": ["specificity_boost"]},
                "model_output": "{not json",
            }
        )
        self.assertFalse(ok)
        self.assertIn("invalid_json", failures)


if __name__ == "__main__":
    unittest.main()
