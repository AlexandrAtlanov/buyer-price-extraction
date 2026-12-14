"""Public CLI checks, including runs outside the repository."""
import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import predict
from src.data_io import write_answer


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ROWS = (
    '007,Goods,"[{""side"":false,""text"":""За 12,5к заберу""}]"\n'
    '008,Goods,"[{""side"":true,""text"":""900""}]"\n'
)


class PredictCliTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)

    def write_input(self, body=SAMPLE_ROWS):
        source = self.work / "input.csv"
        source.write_text(
            "chat_id,vertical,payload\n" + body, encoding="utf-8"
        )
        return source

    def run_python(self, *args):
        return subprocess.run(
            [sys.executable, "-B", "-S", "-X", "utf8", *args],
            cwd=self.work,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True,
            encoding="utf-8",
            timeout=15,
        )

    def test_help_outside_project(self):
        result = self.run_python("-m", "src.predict", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("M2", result.stdout)
        self.assertIn("--weights", result.stdout)

    def test_cli_import_does_not_load_experiments(self):
        result = self.run_python(
            "-c",
            "import sys, src.predict\n"
            "print([m for m in sys.modules "
            "if m.startswith(('experiments', 'src.experiment'))])",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "[]")

    def test_model_config_outside_project(self):
        result = self.run_python(
            "-c",
            "from src.experiment_kl_val import CONFIG\n"
            "print(CONFIG['model_type'])",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "modernbert")

    def test_invalid_input_fails_before_loading_models(self):
        for body, error in [
            ("", "empty"),
            ("007,Goods,[]\n007,Goods,[]\n", "007"),
            ("001,Goods,invalid\n", "JSON"),
        ]:
            with self.subTest(body=body):
                self.write_input(body)
                result = self.run_python(
                    "-m", "src.predict", "K", "input.csv", "output.csv"
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(error, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertFalse((self.work / "output.csv").exists())

    def test_no_weights_points_to_the_demo(self):
        self.write_input("007,Goods,[]\n")
        result = self.run_python(
            "-m", "src.predict", "K", "input.csv", "output.csv"
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("tokenizer.json", result.stderr)
        self.assertIn("python -m src.demo", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertFalse((self.work / "output.csv").exists())

    def test_csv_round_trip_with_stub_predictions(self):
        source = self.write_input()
        expected = [
            {"chat_id": "007", "target_price": "12,5к"},
            {"chat_id": "008", "target_price": "NONE"},
        ]
        for ensemble in ("K", "M2"):
            output = self.work / "results" / f"{ensemble}.csv"
            with self.subTest(ensemble=ensemble):
                with patch.object(
                    predict, "predict", return_value=expected
                ) as run:
                    predict.main([ensemble, str(source), str(output)])
                self.assertEqual(run.call_args.args[1], ensemble)
                with output.open(encoding="utf-8", newline="") as stream:
                    self.assertEqual(list(csv.DictReader(stream)), expected)

    def test_cpu_baseline_writes_exact_csv_without_weights(self):
        self.write_input()
        result = self.run_python(
            "-m", "src.predict", "baseline", "input.csv", "output.csv"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            (self.work / "output.csv").read_text(encoding="utf-8"),
            'chat_id,target_price\n007,"12,5к"\n008,NONE\n',
        )

    def test_conflicting_output_is_preserved(self):
        self.write_input("007,Goods,[]\n")
        existing = "chat_id,target_price\n007,900\n"
        output = self.work / "out.csv"
        output.write_text(existing, encoding="utf-8")
        result = self.run_python(
            "-m", "src.predict", "baseline", "input.csv", "out.csv"
        )
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("Traceback", result.stderr)
        self.assertIn("out.csv", result.stderr)
        self.assertEqual(output.read_text(encoding="utf-8"), existing)

    def test_rejects_price_from_seller_or_across_buyer_messages(self):
        source = self.write_input(
            '007,Goods,"[{""side"":true,""text"":""900""},'
            '{""side"":false,""text"":""12""},'
            '{""side"":false,""text"":""500""}]"\n'
        )
        output = self.work / "out.csv"
        rows = predict.load_input(source)
        for price in ("900", "12500"):
            with self.subTest(price=price):
                predictions = [{"chat_id": "007", "target_price": price}]
                with self.assertRaisesRegex(ValueError, "007"):
                    write_answer(output, rows, predictions)
                self.assertEqual(list(self.work.iterdir()), [source])

    def test_input_with_target_column_is_rejected(self):
        result = self.run_python(
            "-m", "src.predict", "baseline",
            str(ROOT / "examples/dialogues.csv"), "out.csv",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("chat_id, vertical, payload", result.stderr)
        self.assertFalse((self.work / "out.csv").exists())
