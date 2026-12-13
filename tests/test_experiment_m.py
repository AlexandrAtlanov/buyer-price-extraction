import math
import unittest

from src import experiment_m as m
from src.rubert_span_inputs import Position, Window


class EnsembleTests(unittest.TestCase):
    def test_group_weights_and_mean(self):
        for name, weights, size in (("C", m.cal.MULTI.WEIGHTS, 3), ("K", m.cal.WEIGHTS, 5)):
            self.assertEqual(list(weights.values()), [1 / size] * size)
            self.assertAlmostEqual(sum(weights.values()) * m.WEIGHTS[name], 0.5)
        self.assertEqual(list(m.mean([1, 2], [1, 2])), [1, 2])
        self.assertEqual(list(m.mean([1, -3], [3, 5])), [2, 1])

    def test_centering(self):
        self.assertAlmostEqual(m.midpoint(0.5, 0.5), 0.5)
        self.assertAlmostEqual(m.midpoint(0.1, 0.9), 0.5)
        for a, b in ((-6, 2), (-2, 3), (0, 0)):
            centered = (a - math.log(3 / 97) + b - math.log(19)) / 2
            score = m.span_probability(("x", (a + b) / 2))[1]
            self.assertEqual(centered >= 0, score >= m.midpoint(0.03, 0.95))

    def test_diagnostic_uses_only_fold_thresholds(self):
        folds = [[{"chat_id": v + str(i), "vertical": v, "target": "1"}
                  for v in m.ref.VERTICALS] for i in range(5)]
        reports = {n: [{"threshold": t} for t in (0.1, 0.9, 0.1, 0.9, 0.1)] for n in "CK"}
        ranks = {r["chat_id"]: ("1", 0.5) for fold in folds for r in fold}
        _, stats = m.diagnostic(folds, reports, ranks)
        self.assertEqual([s["metrics"]["macro_f1"] for s in stats], [1, 0, 1, 0, 1])
        rows = sum(folds, [])
        before = m.AVG.oof_predictions(rows, ranks, folds=folds)[1]
        for r in folds[0]:
            r["target"] = "NONE"
        after = m.AVG.oof_predictions(rows, ranks, folds=folds)[1]
        self.assertEqual(before[0]["threshold"], after[0]["threshold"])

    def test_boundaries_and_none(self):
        row = {"chat_id": "01", "payload": [{"side": False, "text": "За 1  500 ₽?"}]}
        logits = m.mean([0, 2], [0, 4])
        for pos, expected in ((Position(0, 3, 11), "1  500 ₽"), (None, "NONE")):
            window = Window([1, 2], [None, pos])
            ranks = m.AVG.decode_window_scores([row], [(row, window)], [(logits, logits)])
            self.assertEqual(m.predictions_at(ranks, 0.5)[0]["target_price"], expected)
