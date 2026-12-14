import unittest

from src.audit_fit_positions import Occurrence
from src.rubert_span_inputs import SpanEncoder, Position, Window, decode_window, training_positions


class RubertSpanInputsTests(unittest.TestCase):
    def test_strong_end_in_next_buyer_message_cannot_extend_span(self):
        row = {"payload": [{"side": False, "text": "3000"}, {"side": False, "text": "500"}]}
        window = Window([0, 1, 2], [None, Position(0, 0, 4), Position(1, 0, 3)])
        self.assertEqual(decode_window(row, window, [0, 100, -1], [0, 0, 90]), ("3000", 100))

    def test_exact_slice_preserves_comma_and_internal_spaces(self):
        for text, expected, offsets in (
            ("За 12,5к?", "12,5к", [(3, 5), (5, 6), (6, 8), (8, 9)]),
            ("За 1  500 ₽?", "1  500 ₽", [(3, 4), (6, 9), (10, 11), (11, 12)]),
        ):
            with self.subTest(text=text):
                row = {"payload": [{"side": False, "text": text}]}
                window = Window([0, 1, 2, 3, 4],
                                [None, *(Position(0, *offset) for offset in offsets)])
                best = decode_window(row, window, [0, 10, 0, 0, 0], [0, 0, 0, 10, 100])
                self.assertEqual(best, (expected, 20))

    def test_overlap_recovers_price_cut_by_window_boundary(self):
        class Tokenizer:
            is_fast = True
            cls_token_id, sep_token_id = 1, 2

            def __call__(self, text, **kwargs):
                offsets = [(0, 3), (3, 5), (5, 6), (6, 8), (8, 9)]
                if text != "За 12,5к?":
                    offsets = [(0, len(text))]
                return {
                    "input_ids": list(range(3, 3 + len(offsets))),
                    "offset_mapping": offsets,
                }

        row = {
            "vertical": "Goods",
            "payload": [{"side": False, "text": "За 12,5к?"}],
        }
        occurrence = Occurrence(0, 3, 8, False, False, False)
        separate = SpanEncoder(Tokenizer(), max_length=7, overlap=0)
        self.assertEqual(
            training_positions(separate.windows(row), occurrence),
            ([], "no_complete_window"),
        )
        encoder = SpanEncoder(Tokenizer(), max_length=7, overlap=2)
        windows = list(encoder.windows(row))
        matches, loss = training_positions(windows, occurrence)
        self.assertIsNone(loss)
        (ids, start, end), = matches
        self.assertEqual(ids, windows[1].ids)
        starts = [0.0] * len(ids)
        ends = starts.copy()
        starts[start] = ends[end] = 10.0
        best = decode_window(row, windows[1], starts, ends)
        self.assertEqual(best, ("12,5к", 20))

    def test_gold_end_inside_token_is_reported_as_loss(self):
        window = Window([0, 1, 2], [None, Position(0, 3, 7), Position(0, 8, 14)])
        occurrence = Occurrence(0, 3, 11, False, False, False)
        self.assertEqual(training_positions([window], occurrence), ([], "end_boundary"))

    def test_byte_level_edges_trim_and_internal_space_token_keeps_span(self):
        class ByteLevelOffsets:
            is_fast = True
            cls_token_id, sep_token_id = 1, 2

            def __call__(self, text, **kwargs):
                offsets = [(0, 2), (2, 4), (4, 6), (6, 9), (9, 12)] if text == "За 1  500 ₽ " else [(0, len(text))]
                return {"input_ids": [3] * len(offsets), "offset_mapping": offsets}

        row = {"vertical": "Goods", "payload": [{"side": False, "text": "За 1  500 ₽ "}]}
        window, = SpanEncoder(ByteLevelOffsets(), trim_offsets=True).windows(row)
        occurrence = Occurrence(0, 3, 11, False, False, False)
        matches, loss = training_positions([window], occurrence)
        self.assertIsNone(loss)
        (_, start, end), = matches
        starts = [0.0] * len(window.ids)
        ends = starts.copy()
        starts[start] = ends[end] = 10.0
        self.assertEqual(decode_window(row, window, starts, ends), ("1  500 ₽", 20.0))
