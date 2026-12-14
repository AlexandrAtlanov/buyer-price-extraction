"""Проверка ансамблей без PyTorch, GPU и обученных весов."""

import math
import subprocess
import sys
import tempfile
import unittest
from array import array
from pathlib import Path

from src import inference
from src.rubert_span_inputs import Position, Window


class InferenceTests(unittest.TestCase):
    def test_imports_without_research_code(self):
        result = subprocess.run(
            [
                sys.executable, "-B", "-S", "-c",
                "import sys, src.predict, src.inference\n"
                "print([m for m in sys.modules if m.startswith("
                "('experiments', 'src.experiment', 'src.make_', "
                "'torch', 'transformers'))])",
            ],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "[]")

    def test_rejects_wrong_tokenizer_before_loading_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tokenizer").mkdir()
            (root / "tokenizer/tokenizer.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "Unexpected tokenizer"):
                inference.predict_spans([], "K", root)

    def test_settings_match_original_ensembles(self):
        from experiments import experiment_m2 as ref

        self.assertEqual(inference.K, ref.cal.WEIGHTS)
        self.assertEqual(inference.C, ref.cal.MULTI.WEIGHTS)
        self.assertEqual(inference.CUTS["M2"], ref.CUTS["M2"])
        self.assertEqual(inference.CUTS["K"], ref.CUTS["K"])
        self.assertEqual(inference.BATCH_SIZE, ref.AVG.SPAN.rubert.BATCH_SIZE)
        self.assertEqual(
            inference.MAX_LENGTH, ref.AVG.SPAN.CONFIG["max_length"]
        )
        self.assertEqual(
            inference.TOKENIZER_SHA256, ref.AVG.SPAN.NEW_TOKENIZER_HASH
        )

    def test_fp32_averaging_matches_original_bytes(self):
        from src import experiment_m as ref

        def group(weights):
            new = array("f", [0, 0])
            old = array("f", [0, 0])
            for i, weight in enumerate(weights.values()):
                logits = array("f", [(-1) ** i / (i + 1), i + 0.1])
                inference.add_logits(new, logits, weight)
                ref.AVG.add_logits(old, logits, weight)
            self.assertEqual(new.tobytes(), old.tobytes())
            return new

        c, k = group(inference.C), group(inference.K)
        actual = inference.mean(c, k)
        self.assertEqual(actual.tobytes(), ref.mean(c, k).tobytes())

    def test_threshold_equality_ties_and_buyer_only(self):
        row = {
            "chat_id": "007",
            "payload": [{"side": False, "text": "12,5к или 10"}],
        }
        seller = {"chat_id": "008", "payload": [{"side": True, "text": "9"}]}
        windows = [
            (row, Window([1, 2], [None, Position(0, 0, 5)])),
            (row, Window([1, 3], [None, Position(0, 10, 12)])),
            (seller, Window([1, 4], [None, None])),
        ]
        scores = [([0, 0], [0, 0])] * 2 + [([0, 100], [0, 100])]
        answers = inference.decode(windows, scores, 0.5)
        self.assertEqual(answers, [
            {"chat_id": "007", "target_price": "12,5к"},
            {"chat_id": "008", "target_price": "NONE"},
        ])
        higher = math.nextafter(0.5, 1)
        self.assertEqual(
            inference.decode(windows, scores, higher)[0]["target_price"],
            "NONE",
        )

    def test_padding_is_ignored_but_invalid_scores_are_rejected(self):
        values = array("f", [0])
        inference.add_logits(values, [4.0, math.nan], 0.5)
        self.assertEqual(values[0], 2.0)
        for value in (math.inf, -math.inf, math.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                inference.add_logits(values, [value], 0.5)

    def test_unknown_ensemble_fails_before_reading_weights(self):
        with self.assertRaisesRegex(ValueError, "unknown"):
            inference.predict_spans([], "unknown", Path("weights"))
