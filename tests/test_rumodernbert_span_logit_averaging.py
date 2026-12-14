from array import array
from itertools import permutations
from math import nextafter
import unittest

from experiments import (
    experiment_rumodernbert_span_scheduler_ensemble as scheduler_ensemble,
)
from src import experiment_rumodernbert_span_logit_averaging as averaging
from src.data_io import signature
from src.rubert_span_inputs import Position, Window, span_probability


class LogitAveragingTests(unittest.TestCase):
    def test_equal_logits_with_fixed_weights(self):
        source = [2.0, -3.0, 0.25]
        result = array("f", [0.0] * len(source))
        for weight in averaging.WEIGHTS.values():
            averaging.add_logits(result, source, weight)
        self.assertEqual(list(result), source)

    def test_single_model_with_unit_weight(self):
        result = array("f", [0.0] * 2)
        averaging.add_logits(result, [20.0, 30.0], 0.0)
        averaging.add_logits(result, [8.0, -5.0], 1.0)
        self.assertEqual(list(result), [8.0, -5.0])

    def test_weighted_average_rounds_to_fp32(self):
        result = array("f", [0.0, 0.0])
        averaging.add_logits(result, [4.0, -8.0], 0.5)
        for _ in range(8):
            averaging.add_logits(result, [2.0, 4.0], 0.0625)
        self.assertEqual(list(result), [3.0, -2.0])
        rounded = array("f", [1.0])
        averaging.add_logits(rounded, [2**-24], 1.0)
        self.assertEqual(rounded[0], 1.0)

    def test_one_third_weight_is_stored_in_fp32_before_multiplication(self):
        result = array("f", [0.0])
        averaging.add_logits(result, [7.0], 1 / 3)
        self.assertEqual(result[0], 2.3333334922790527)

    def test_mismatched_weights_are_rejected_before_accessing_archives(self):
        with self.assertRaisesRegex(ValueError, "Веса"):
            averaging.average_archives([], None, {"seed_43": None}, {}, {}, {}, {},
                                       calibration=True, weights={"seed_43": 1})

    def test_padding_is_ignored_when_averaging(self):
        small = ({}, Window([1, 2], [None, None]))
        large = ({}, Window([1, 3, 2], [None, None, None]))
        batch = [small, large]
        self.assertEqual(averaging.padded_inputs(batch, 9), (
            [[1, 2, 9], [1, 3, 2]], [[1, 1, 0], [1, 1, 1]],
        ))
        self.assertEqual(averaging.padded_inputs([small], 9), ([[1, 2]], [[1, 1]]))
        data = [([[2.0, 4.0, float("nan")], [3.0, 5.0, 7.0]],
                 [[2.0, 4.0, float("nan")], [3.0, 5.0, 7.0]])]
        result = array("f", [0.0, 0.0])
        start, _ = next(averaging.logits_by_window(data, [batch]))
        averaging.add_logits(result, start, 1.0)
        self.assertEqual(list(result), [2.0, 4.0])

    def test_bad_padding_width_is_rejected(self):
        window = ({}, Window([1, 2], [None, None]))
        with self.assertRaisesRegex(ValueError, "padding"):
            list(averaging.logits_by_window([([[1.0]], [[2.0]])], [[window]]))

    def test_different_window_order_is_rejected(self):
        rows = [{"chat_id": key, "payload": []} for key in ("001", "002")]
        items = [{"chat_id": key, "input_ids": [1, 2], "positions": [None, None]}
                 for key in ("002", "001")]
        with self.assertRaisesRegex(ValueError, "порядок"):
            averaging.validated_windows(items, rows, cls_token_id=1, max_length=256)

    def test_tokenization_and_mask_mismatch_are_rejected(self):
        expected = ([[1, 2, 9]], [[1, 1, 0]])
        for ids, mask in (([[1, 3, 9]], [[1, 1, 0]]), ([[1, 2, 9]], [[1, 1, 1]])):
            with self.subTest(ids=ids, mask=mask), self.assertRaisesRegex(ValueError, "mask"):
                averaging.verify_input_batch(ids, mask, expected, "model")

    def test_none_position_is_checked(self):
        row = {"chat_id": "001", "payload": []}
        item = {"chat_id": "001", "input_ids": [8, 2], "positions": [None, None]}
        with self.assertRaisesRegex(ValueError, "NONE"):
            averaging.validated_windows([item], [row], cls_token_id=1, max_length=256)

    def test_no_allowed_span_gives_none(self):
        row = {"chat_id": "001", "payload": []}
        window = Window([1, 2], [None, None])
        best = {"001": None}
        averaging.update_best(best, row, window, [0.0, 123.0], [0.0, 123.0])
        self.assertEqual(span_probability(best["001"]), ("NONE", 0.0))

    def test_equal_margins_keep_original_first_span(self):
        row = {"chat_id": "001", "payload": [
            {"side": False, "text": "За 12,5к?"},
            {"side": False, "text": "За 1  500 ₽?"},
        ]}
        best = {"001": None}
        for position in (Position(0, 3, 8), Position(1, 3, 11)):
            window = Window([1, 3, 2], [None, position, None])
            averaging.update_best(best, row, window, [0.0, 4.0, 0.0], [0.0, 4.0, 0.0])
        self.assertEqual(best["001"], ("12,5к", 8.0))

    def test_preserves_double_space_currency_and_bounds(self):
        row = {"chat_id": "001", "payload": [{"side": False, "text": "За 1  500 ₽?"}]}
        window = Window([1, 3, 4, 5, 6, 2], [
            None, Position(0, 3, 4), Position(0, 6, 9), Position(0, 10, 11),
            Position(0, 11, 12), None,
        ])
        best = {"001": None}
        averaging.update_best(
            best, row, window, [0.0, 4.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 4.0, 100.0, 0.0],
        )
        self.assertEqual(best["001"], ("1  500 ₽", 8.0))

    def test_nan_in_real_position_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Неконечный"):
            averaging.add_logits(array("f", [0.0]), [float("nan")], 1.0)

    def test_scheduler_ensemble_uses_equal_fp32_weights_in_any_order(self):
        weights = scheduler_ensemble.WEIGHTS
        self.assertEqual(weights, dict.fromkeys(("seed_43", "seed_17", "seed_71", "linear"), 0.25))
        vectors = dict(zip(weights, ([4.12, -8.1], [1.01, 2.2], [-3.02, 7.3], [0.73, 5.4])))
        for order in permutations(weights):
            result = array("f", [0.0, 0.0])
            for name in order:
                averaging.add_logits(result, vectors[name], weights[name])
            for value, column in zip(result, zip(*vectors.values(), strict=True), strict=True):
                self.assertAlmostEqual(value, sum(column) / 4, delta=5e-7)

    def test_invalid_span_positions_are_rejected(self):
        row = {"chat_id": "001", "payload": [
            {"side": False, "text": "12"}, {"side": True, "text": "15"},
        ]}
        for position in ((0, 0, 3), (0, 1, 1), (1, 0, 2), (2, 0, 2)):
            item = {"chat_id": "001", "input_ids": [1, 2], "positions": [None, position]}
            with (self.subTest(position=position),
                  self.assertRaisesRegex(ValueError, "позиция|реплику")):
                averaging.validated_windows([item], [row], cls_token_id=1, max_length=256)

    def test_threshold_keeps_equal_score_and_rejects_nearest_lower_score(self):
        threshold = scheduler_ensemble.THRESHOLD
        answers = averaging.predictions_at({
            "001": ("12,5к", threshold), "002": ("12,5к", nextafter(threshold, 0.0)),
            "003": ("NONE", 0.0),
        }, threshold)
        self.assertEqual([row["target_price"] for row in answers], ["12,5к", "NONE", "NONE"])

    def test_calibration_folds_keep_duplicate_dialogues_together(self):
        rows = [{"chat_id": str(i), "vertical": "Goods", "target": "12",
                 "payload": [{"side": False, "text": str(i // 2)}]} for i in range(20)]
        folds = averaging.selector.calibration_folds(rows)
        seen_ids, seen_dialogues = set(), set()
        self.assertEqual(len(folds), 5)
        for fold in folds:
            ids = {row["chat_id"] for row in fold}
            signatures = {signature(row) for row in fold}
            self.assertTrue(ids.isdisjoint(seen_ids))
            self.assertTrue(signatures.isdisjoint(seen_dialogues))
            seen_ids.update(ids)
            seen_dialogues.update(signatures)
        self.assertEqual(seen_ids, {row["chat_id"] for row in rows})


if __name__ == "__main__":
    unittest.main()
