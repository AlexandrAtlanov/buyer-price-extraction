"""Regression tests for publishing a validated CSV without overwriting it."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data_io import read_predictions, verify_answer, write_answer


class AnswerPublicationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "prices.csv"
        self.rows = [
            {"chat_id": "007", "payload": [{"side": False, "text": "12,5к"}]}
        ]
        self.answers = [{"chat_id": "007", "target_price": "12,5к"}]

    def publish_during_validation(self, price):
        """Simulate a second writer arriving just before publication."""
        content = f"chat_id,target_price\n007,{price}\n".encode()

        def validate(path, rows, answers):
            stats = verify_answer(path, rows, answers)
            if path != self.path:
                self.path.write_bytes(content)
            return stats

        return patch("src.data_io.verify_answer", side_effect=validate)

    def test_concurrent_different_answer_survives(self):
        with self.publish_during_validation("NONE"):
            with self.assertRaises(ValueError):
                write_answer(self.path, self.rows, self.answers)
        expected = b"chat_id,target_price\n007,NONE\n"
        self.assertEqual(self.path.read_bytes(), expected)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_concurrent_matching_answer_is_reused_byte_for_byte(self):
        # The competing file uses LF. DictWriter would produce CRLF.
        with self.publish_during_validation('"12,5к"'):
            stats = write_answer(self.path, self.rows, self.answers)
        expected = 'chat_id,target_price\n007,"12,5к"\n'.encode()
        self.assertEqual(self.path.read_bytes(), expected)
        self.assertEqual(stats["prices_with_commas"], 1)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_duplicate_input_ids_leave_no_output_or_temporary_file(self):
        with self.assertRaisesRegex(ValueError, "chat_id.*007"):
            write_answer(self.path, self.rows * 2, self.answers)
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_duplicate_input_ids_preserve_existing_answer(self):
        content = 'chat_id,target_price\n007,"12,5к"\n'.encode()
        self.path.write_bytes(content)
        for text in ("12,5к", "Дорого"):
            first = {
                "chat_id": "007",
                "payload": [{"side": False, "text": text}],
            }
            for check in (verify_answer, write_answer):
                with self.subTest(text=text, function=check.__name__):
                    with self.assertRaisesRegex(ValueError, "chat_id.*007"):
                        check(self.path, [first, *self.rows], self.answers)
                    self.assertEqual(self.path.read_bytes(), content)
                    self.assertEqual(
                        list(self.path.parent.iterdir()), [self.path]
                    )

    def test_only_published_answers_require_fixed_column_order(self):
        content = 'target_price,chat_id\n"12,5к",007\n'.encode()
        self.path.write_bytes(content)
        self.assertEqual(read_predictions(self.path), self.answers)
        with self.assertRaisesRegex(ValueError, "заголовок"):
            verify_answer(self.path, self.rows, self.answers)
