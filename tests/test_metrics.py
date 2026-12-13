"""Регрессия для вертикали без положительных примеров в срезе."""

import unittest

from src.metrics import evaluate


class DiagnosticSliceTests(unittest.TestCase):
    def test_zero_denominator_is_undefined_and_keeps_slice_size(self):
        gold = [
            {"chat_id": "001", "vertical": "Goods", "target": "NONE"},
            {"chat_id": "002", "vertical": "Goods", "target": "NONE"},
            {"chat_id": "003", "vertical": "Transport", "target": "15к"},
            {"chat_id": "004", "vertical": "Realty", "target": "15к"},
            {"chat_id": "005", "vertical": "Services", "target": "15к"},
        ]
        predictions = [
            {"chat_id": "001", "target_price": "NONE"},
            {"chat_id": "002", "target_price": "NONE"},
            {"chat_id": "003", "target_price": "15к"},
            {"chat_id": "004", "target_price": "15к"},
            {"chat_id": "005", "target_price": "15к"},
        ]

        result = evaluate(gold, predictions)

        self.assertEqual(
            result["by_vertical"]["Goods"],
            {"P": 0, "T": 0, "C": 0, "size": 2, "f1": None},
        )
        self.assertIsNone(result["macro_f1"])
