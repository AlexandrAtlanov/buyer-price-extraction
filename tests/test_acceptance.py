"""Приёмочные примеры первой сессии. Эталонные числа вычислены вручную."""

import tempfile
import unittest
from pathlib import Path


VERTICALS = ("Goods", "Transport", "Realty", "Services")


def rows(cases):
    gold = []
    predictions = []
    for index, (vertical, target, guess) in enumerate(cases, start=1):
        chat_id = f"{index:03d}"
        gold.append({"chat_id": chat_id, "vertical": vertical, "target": target})
        predictions.append({"chat_id": chat_id, "target_price": guess})
    return gold, predictions


def score(gold, predictions):
    from src.metrics import evaluate

    return evaluate(gold, predictions)


def sample():
    return rows([(vertical, "15к", "15к") for vertical in VERTICALS])


class AcceptanceTests(unittest.TestCase):
    def test_stepik_example(self):
        cases = [
            ("Goods", "13 тысяч", "13 тысяч"),
            ("Goods", "NONE", "1 лям"),
            ("Goods", "8.5к", "8к"),
            ("Goods", "шесть сотен", "NONE"),
            ("Goods", "NONE", "NONE"),
            ("Transport", "1 млн", "1 млн"),
            ("Realty", "50к", "50к"),
            ("Realty", "55к", "54к"),
            ("Services", "900", "900"),
            ("Services", "700", "750"),
        ]
        result = score(*rows(cases))
        metrics = result["by_vertical"]
        goods = metrics["Goods"]
        self.assertEqual((goods["P"], goods["T"], goods["C"]), (3, 3, 1))
        for vertical, expected in zip(VERTICALS, (1 / 3, 1, 0.5, 0.5)):
            self.assertAlmostEqual(metrics[vertical]["f1"], expected)
        self.assertAlmostEqual(result["macro_f1"], 7 / 12)

    def test_verticals_have_equal_weight(self):
        cases = [("Goods", "10к", "10к")] * 10
        cases.extend((vertical, "10к", "NONE") for vertical in VERTICALS[1:])
        self.assertAlmostEqual(score(*rows(cases))["macro_f1"], 0.25)

    def test_price_is_exact_text(self):
        for target, guess in [
            ("12,5к", "12500"), ("12К", "12к"), ("12 500 ₽", "12500 ₽"),
        ]:
            with self.subTest(target=target, guess=guess):
                gold, pred = sample()
                gold[0]["target"] = target
                pred[0]["target_price"] = guess
                g = score(gold, pred)["by_vertical"]["Goods"]
                self.assertEqual((g["P"], g["T"], g["C"], g["f1"]), (1, 1, 0, 0))

    def test_none_none_does_not_change_score(self):
        gold, pred = sample()
        old = score(gold, pred)
        gold.append({"chat_id": "extra", "vertical": "Goods", "target": "NONE"})
        pred.append({"chat_id": "extra", "target_price": "NONE"})
        new = score(gold, pred)
        for key in ("P", "T", "C", "f1"):
            self.assertEqual(
                old["by_vertical"]["Goods"][key], new["by_vertical"]["Goods"][key]
            )
        self.assertEqual(old["macro_f1"], new["macro_f1"])

    def test_predictions_are_joined_by_id(self):
        gold, pred = rows([(v, str(i), str(i)) for i, v in enumerate(VERTICALS)])
        self.assertAlmostEqual(score(gold, list(reversed(pred)))["macro_f1"], 1.0)

    def test_missing_id_is_rejected(self):
        gold, pred = sample()
        with self.assertRaises(ValueError):
            score(gold, pred[:-1])

    def test_extra_id_is_rejected(self):
        gold, pred = sample()
        pred.append({"chat_id": "extra", "target_price": "NONE"})
        with self.assertRaises(ValueError):
            score(gold, pred)

    def test_duplicate_replacing_an_id_is_rejected(self):
        gold, pred = sample()
        pred[-1] = pred[0].copy()
        with self.assertRaises(ValueError):
            score(gold, pred)

    def test_duplicate_even_with_full_id_coverage_is_rejected(self):
        gold, pred = sample()
        with self.assertRaises(ValueError):
            score(gold, pred + [pred[0].copy()])

    def test_empty_prediction_is_rejected(self):
        gold, pred = sample()
        pred[0]["target_price"] = ""
        with self.assertRaises(ValueError):
            score(gold, pred)

    def test_csv_keeps_id_and_price(self):
        from src.data_io import read_predictions

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "answer.csv"
            path.write_text(
                'chat_id,target_price\n007,"12,5к"\n008,NONE\n', encoding="utf-8"
            )
            self.assertEqual(list(read_predictions(path)), [
                {"chat_id": "007", "target_price": "12,5к"},
                {"chat_id": "008", "target_price": "NONE"},
            ])

    def test_all_none_baseline_scores_zero(self):
        gold, pred = sample()
        for row in pred:
            row["target_price"] = "NONE"
        result = score(gold, pred)
        self.assertEqual(result["macro_f1"], 0)
        for vertical in VERTICALS:
            g = result["by_vertical"][vertical]
            self.assertEqual((g["P"], g["T"], g["C"], g["f1"]), (0, 1, 0, 0))
