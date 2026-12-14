"""Public examples exercise the real baseline without downloading a model."""
import subprocess
import sys
import unittest
from pathlib import Path

from src.baseline import predict_baseline
from src.data_io import read_dialogues
from src.metrics import evaluate


ROOT = Path(__file__).resolve().parents[1]


class DemoTests(unittest.TestCase):
    def test_examples_are_runnable_offline(self):
        result = subprocess.run(
            [sys.executable, "-B", "-S", "-X", "utf8", "-m", "src.demo"],
            cwd=ROOT, capture_output=True, encoding="utf-8", timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("12,5к", result.stdout)
        self.assertIn("007", result.stdout)
        self.assertIn("NONE", result.stdout)

    def test_buyer_only_and_no_label_dependency(self):
        dialogue = {
            "chat_id": "007",
            "payload": [
                {"side": True, "text": "За 30 тысяч отдам"},
                {"side": False, "text": "За 12,5к заберу"},
            ],
        }
        self.assertEqual(predict_baseline(dialogue), "12,5к")
        labeled = dict(dialogue, target="30 тысяч")
        self.assertEqual(predict_baseline(labeled), "12,5к")
        self.assertEqual(predict_baseline({"payload": []}), "NONE")

    def test_known_failure_cases_are_visible(self):
        rows = read_dialogues(ROOT / "examples/dialogues.csv", labeled=True)
        predictions = [
            {"chat_id": row["chat_id"], "target_price": predict_baseline(row)}
            for row in rows
        ]
        self.assertEqual(len(rows), 8)
        self.assertEqual(len({row["chat_id"] for row in rows}), 8)
        errors = {
            row["chat_id"]: prediction["target_price"]
            for row, prediction in zip(rows, predictions, strict=True)
            if prediction["target_price"] != row["target"]
        }
        self.assertEqual(errors, {"010": "850 тысяч", "014": "800 ₽"})
        score = evaluate(rows, predictions)
        self.assertAlmostEqual(score["macro_f1"], (1 + 0.5 + 1 + 2 / 3) / 4)
