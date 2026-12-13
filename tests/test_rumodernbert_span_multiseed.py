from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src import experiment_rumodernbert_span_multiseed as multiseed


class MultiSeedTests(unittest.TestCase):
    def test_correct_none_counts_for_agreement_but_not_for_extra_prices(self):
        rows = [dict(chat_id=key, target=target) for key, target in (
            ("001", "100"), ("002", "150"), ("003", "NONE"), ("004", "200"),
        )]
        answers = {
            f"seed_{seed}": [dict(chat_id=row["chat_id"], target_price=price)
                             for row, price in zip(rows, prices, strict=True)]
            for seed, prices in (
                (43, ("100", "NONE", "NONE", "190")),
                (17, ("100", "150", "10", "NONE")),
                (71, ("90", "NONE", "NONE", "190")),
            )
        }
        report = multiseed.agreement(rows, answers)
        self.assertEqual(report["all_wrong"], 1)
        self.assertEqual(report["additional_exact_vs_seed_43"], 1)
        self.assertEqual(report["only_exact_price"], {"seed_43": 0, "seed_17": 1, "seed_71": 0})
        self.assertEqual(report["by_pair"][1], {
            "models": ["seed_43", "seed_71"], "same_answers": 3, "shared_errors": 2,
            "only_a_exact": 1, "only_b_exact": 0,
        })

    def test_completed_member_is_verified_without_initializing_cuda(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            snapshot = directory / "seed_17"
            snapshot.mkdir()
            with patch.object(multiseed, "OUTPUT", directory), \
                 patch.object(multiseed, "verify_member") as verify, \
                 patch.object(multiseed.SPAN.rubert, "gpu_runtime") as gpu:
                multiseed.train_member(17, {}, "frozen", [], [], {}, {})
            verify.assert_called_once_with(snapshot, 17, {}, "frozen")
            gpu.assert_not_called()

    def test_runtime_failure_leaves_partial_log_and_no_completed_directory(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            with patch.object(multiseed, "OUTPUT", directory), \
                 patch.object(multiseed.SPAN.rubert, "gpu_runtime", side_effect=RuntimeError("GPU")):
                with self.assertRaisesRegex(RuntimeError, "GPU"):
                    multiseed.train_member(17, {}, "frozen", [], [], {}, {})
            self.assertFalse((directory / "seed_17").exists())
            log, = directory.glob("seed_17.pending-*/train.log")
            self.assertIn("RuntimeError: GPU", log.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
