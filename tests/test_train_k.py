"""Проверки самостоятельного обучения K без CUDA и сети."""

import csv
import io
import json
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src import inference, train_k
from src.data_io import VERTICALS, signature


def samples():
    return [
        {
            "chat_id": f"{i:03}",
            "vertical": VERTICALS[i % 4],
            "payload": [{"side": False, "text": f"Цена {i} руб"}],
            "target": "NONE" if i % 8 < 4 else str(i),
        }
        for i in range(80)
    ]


class TrainingTests(unittest.TestCase):
    def test_example_statistics(self):
        rows = samples()[:5]
        for row, text, target in zip(
            rows, ["нет " * 300, "12", "12 000", "12 и 12", "слово"],
            ["NONE", "12", "12", "12", "лов"], strict=True,
        ):
            row["payload"][0]["text"] = text
            row["target"] = target
        encoder = train_k.SpanEncoder(Tokenizer(), trim_offsets=True)
        encoded, stats = train_k.encode_pool(encoder, [(rows[:3], rows[3:])])
        for row in rows:
            self.assertEqual(
                encoded[row["chat_id"]],
                train_k.training.epochs.labeled_windows(encoder, [row]),
            )
        self.assertEqual(stats["pool"], {
            "dialogues": 5, "positive": 4, "negative": 1,
            "used": 2, "excluded": 3,
            "reasons": {"missing": 1, "ambiguous": 1, "both_boundaries": 1},
            "windows": 4,
        })
        fold = stats["folds"]["fold_01"]
        self.assertEqual(fold["train"]["used"], 2)
        self.assertEqual(fold["holdout"]["excluded"], 2)

    def test_splits_are_disjoint_and_repeatable(self):
        rows = samples()
        val = [dict(rows[0], chat_id="val"), dict(rows[1], payload=[])]
        rows.append(dict(rows[2], chat_id="999"))
        folds, calibration = train_k.prepare(rows, val)
        self.assertEqual(len(folds), 5)
        self.assertEqual(len(calibration), 14)
        repeated = train_k.prepare(rows[::-1], val)
        self.assertEqual(repeated, (folds, calibration))
        held_ids = []
        for fit, held in folds:
            held_ids.extend(row["chat_id"] for row in held)
            for key in (lambda row: row["chat_id"], signature):
                groups = [
                    set(map(key, g)) for g in (fit, held, calibration, val)
                ]
                self.assertEqual(
                    sum(map(len, groups)), len(set.union(*groups))
                )
        self.assertEqual(len(held_ids), len(set(held_ids)))
        self.assertEqual(len(held_ids) + len(calibration), 78)

    def test_select_threshold_on_calibration_only(self):
        rows = samples()[:8]
        ranks = {
            r["chat_id"]: ("5", 0.1) if r["target"] == "NONE"
            else (r["target"], 0.62)
            for r in rows
        }
        threshold, metrics = train_k.calibrate(rows, ranks)
        self.assertEqual(threshold, 0.6)
        self.assertEqual(metrics["macro_f1"], 1)

    def test_requires_cuda(self):
        cuda = SimpleNamespace(is_available=lambda: False)
        torch = SimpleNamespace(cuda=cuda)
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            train_k.check_cuda(torch)


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_threshold_compatibility(self):
        self.assertEqual(inference.threshold_for(self.root, "K"), 0.95)
        m2 = inference.threshold_for(self.root, "M2")
        self.assertEqual(m2, 0.4339311445021301)
        (self.root / "training_k.json").write_text("{}")
        with self.assertRaises(ValueError):
            inference.threshold_for(self.root, "K")
        report = self.root / "calibration_k.json"
        for value in (None, True, "0.5", -0.1, 1.1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                report.write_text(json.dumps({"threshold": value}))
                inference.threshold_for(self.root, "K")

    def test_existing_results_are_not_overwritten(self):
        target = self.root / "fold_01"
        target.mkdir()
        (target / "model.safetensors").write_bytes(b"old")
        with self.assertRaises(FileExistsError):
            train_k.start_run(self.root, {}, resume=False)
        with self.assertRaises(ValueError):
            train_k.start_run(self.root, {}, resume=True)
        self.assertEqual((target / "model.safetensors").read_bytes(), b"old")


class Tokenizer:
    is_fast = True
    cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

    def __call__(self, text, **kwargs):
        tokens = list(re.finditer(r"\d+|[^\W\d]+|.", text))
        return {
            "input_ids": [4 if t[0].isdigit() else 3 for t in tokens],
            "offset_mapping": [t.span() for t in tokens],
        }

    def save_pretrained(self, path):
        for name in ("tokenizer.json", "tokenizer_config.json"):
            (path / name).write_text("{}")


class FakeQA:
    classifier = MagicMock()
    config = SimpleNamespace(model_type="modernbert")

    def to(self, **kwargs):
        return self

    def eval(self):
        return self

    train = eval

    def parameters(self):
        return []

    def state_dict(self):
        return {}

    def load_state_dict(self, data):
        pass

    def save_pretrained(self, path, **kwargs):
        (path / "config.json").write_text("{}")
        (path / "model.safetensors").write_bytes(b"synthetic")

    def __call__(self, input_ids, **kwargs):
        logits = [[float(i == 4) for i in row] for row in input_ids]
        scores = SimpleNamespace(tolist=lambda: logits)
        loss = SimpleNamespace(item=lambda: 0.1, backward=lambda: None)
        return SimpleNamespace(
            start_logits=scores, end_logits=scores, loss=loss
        )


class StandaloneTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        base = Path(directory.name)
        self.enterContext(patch.dict("os.environ"))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.errors = self.enterContext(redirect_stderr(io.StringIO()))
        self.output = base / "out"
        self.args = [
            "--data", str(base), "--output", str(self.output), "--offline"
        ]
        for name, rows in (("train", samples()), ("val", [samples()[0]])):
            with (base / f"{name}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                for row in rows:
                    if row["target"] == "NONE":
                        letter = chr(1024 + int(row["chat_id"]))
                        row["payload"][0]["text"] = "Нет " + letter
                    row["payload"] = json.dumps(row["payload"])
                    writer.writerow(row)

        torch = MagicMock()
        torch.equal.return_value = False
        torch.cuda.max_memory_allocated.return_value = 1024
        torch.cuda.max_memory_reserved.return_value = 2048
        torch.version.cuda = "test"
        torch.cuda.is_available.return_value = True
        torch.tensor.side_effect = lambda value, **kw: value
        self.optimizer = torch.optim.AdamW.return_value
        self.optimizer.param_groups = [{"lr": 2e-5}]
        self.optimizer.state_dict.return_value = {}
        self.saved = {}

        def save(data, stream):
            self.saved.update(data)
            stream.write(b"checkpoint")

        torch.save.side_effect = save
        torch.load.return_value = self.saved
        transformers = MagicMock()
        transformers.AutoTokenizer.from_pretrained.return_value = Tokenizer()
        loader = transformers.AutoModelForQuestionAnswering.from_pretrained
        loader.side_effect = lambda *a, **kw: (FakeQA(), {"missing_keys": []})
        numpy = MagicMock()
        numpy.random.get_state.return_value = ("MT19937", MagicMock(), 0, 0, 0)
        modules = dict(torch=torch, transformers=transformers, numpy=numpy)
        modules["tqdm"] = SimpleNamespace(tqdm=Progress)
        self.enterContext(patch.dict(sys.modules, modules))
        self.enterContext(patch("src.train_k.version", return_value="test"))
        usage = self.enterContext(patch.object(train_k.training, "disk_usage"))
        usage.return_value.free = 10 * 1024**3
        self.check_base = train_k.check_base
        self.enterContext(patch("src.train_k.check_base", return_value=100))

    def legacy_weights(self):
        tokenizer = self.output / "tokenizer"
        tokenizer.mkdir(parents=True)
        Tokenizer().save_pretrained(tokenizer)
        digest = train_k.artifacts.digest(tokenizer / "tokenizer.json")
        self.enterContext(patch.object(inference, "TOKENIZER_SHA256", digest))
        hashes = {}
        for name in (*inference.K, *inference.C):
            folder = self.output / name
            folder.mkdir()
            path = folder / "model.safetensors"
            path.write_bytes(name.encode())
            hashes[name] = train_k.artifacts.digest(path)
        self.enterContext(patch.object(inference, "ARCHIVE_SHA256", hashes))

    def test_legacy_thresholds_with_local_snapshots(self):
        self.legacy_weights()
        row = samples()[4]
        del row["target"]
        for name, price in (("K", "NONE"), ("M2", "4")):
            answers = inference.predict_spans([row], name, self.output)
            self.assertEqual(answers[0]["target_price"], price)

    def test_duplicate_weights_before_model_loading(self):
        self.legacy_weights()
        for ensemble, name, copy in (
            ("K", "fold_05", "fold_01"),
            ("M2", "seed_71", "seed_43"),
            ("M2", "seed_71", "fold_03"),
        ):
            with self.subTest(copy=copy):
                path = self.output / name / "model.safetensors"
                path.write_bytes(copy.encode())
                with self.assertRaisesRegex(ValueError, "Повтор"):
                    inference.predict_spans([], ensemble, self.output)
                path.write_bytes(name.encode())
        loader = sys.modules["transformers"].AutoModelForQuestionAnswering
        loader.from_pretrained.assert_not_called()

    def test_invalid_archive_before_inference(self):
        self.legacy_weights()
        path = self.output / "seed_17/model.safetensors"
        path.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "SHA-256.*seed_17"):
            inference.predict_spans([], "M2", self.output)
        path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "seed_17"):
            inference.predict_spans([], "M2", self.output)
        # K не требует моделей C.
        self.assertEqual(inference.predict_spans([], "K", self.output), [])
        (self.output / "fold_01/k_files.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "метаданные"):
            inference.predict_spans([], "K", self.output)

    def test_swapped_archive_folds(self):
        self.legacy_weights()
        for name, other in (("fold_01", "fold_02"), ("fold_02", "fold_01")):
            path = self.output / name / "model.safetensors"
            path.write_bytes(other.encode())
        with self.assertRaisesRegex(ValueError, "SHA-256.*fold_01"):
            inference.predict_spans([], "K", self.output)

    def test_changed_csv_blocks_resume(self):
        with patch("src.train_k.check_base", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                train_k.main(self.args)
        manifest = self.output / "training_k.json"
        before = manifest.read_bytes()
        with (self.output.parent / "train.csv").open("a") as stream:
            stream.write("\n")
        with self.assertRaises(SystemExit):
            train_k.main(self.args + ["--resume"])
        self.assertIn("Изменены данные", self.errors.getvalue())
        self.assertEqual(before, manifest.read_bytes())

    def test_offline_without_cached_weights(self):
        hub = MagicMock()
        hub.hf_hub_download.side_effect = OSError("no cached base")
        with patch.dict(sys.modules, {"huggingface_hub": hub}):
            with self.assertRaisesRegex(OSError, "no cached base"):
                self.check_base(True)
        call = hub.hf_hub_download.call_args
        self.assertTrue(call.kwargs["local_files_only"])
        self.assertEqual(
            call.kwargs["revision"], "797f7ff2a4c6e873525e7c3f0a2afb5746bd226f"
        )

    def test_smoke_only_updates_one_batch(self):
        train_k.main(self.args + ["--smoke"])
        self.assertEqual(self.optimizer.step.call_count, 1)
        self.assertTrue((self.output / "smoke.json").is_file())
        self.assertFalse((self.output / "fold_01").exists())
        self.assertFalse((self.output / "calibration_k.json").exists())

    def test_interrupted_epoch_and_corrupt_resume(self):
        def stop():
            if self.saved:
                raise KeyboardInterrupt

        self.optimizer.step.side_effect = stop
        with self.assertRaises(KeyboardInterrupt):
            train_k.main(self.args)
        self.assertEqual(self.saved["epoch"], 1)
        settings = self.output / "training_k.json"
        original_settings = settings.read_bytes()
        self.assertNotIn("examples", json.loads(original_settings))
        marker = self.output / "checkpoints/fold_01/resume.json"
        original = marker.read_bytes()
        marker.write_bytes(b"{}")
        with self.assertRaises(SystemExit):
            train_k.main(self.args + ["--resume"])
        self.assertIn("resume", self.errors.getvalue())
        marker.write_bytes(original)
        checkpoint = self.output / "checkpoints/fold_01/resume_epoch_01.pt"
        self.assertTrue(checkpoint.is_file())
        checkpoint.write_bytes(b"damaged")
        with self.assertRaises(SystemExit):
            train_k.main(self.args + ["--resume"])
        self.assertEqual(checkpoint.read_bytes(), b"damaged")
        checkpoint.write_bytes(b"checkpoint")
        self.optimizer.step.side_effect = None
        train_k.main(self.args + ["--resume"])
        self.assertEqual(self.optimizer.load_state_dict.call_count, 1)
        self.assertFalse(checkpoint.exists())
        self.assertEqual(settings.read_bytes(), original_settings)
        report = json.loads((self.output / "calibration_k.json").read_bytes())
        stats = report["examples"]
        self.assertEqual(len(stats["folds"]), 5)
        self.assertEqual(stats["pool"]["dialogues"], 64)
        self.assertEqual(stats["pool"]["windows"], 64)
        self.assertEqual(sum(
            fold["train"]["windows"] for fold in stats["folds"].values()
        ), 256)
        record = self.output / "fold_01/k_files.json"
        history = json.loads(record.read_bytes())["history"]
        self.assertEqual([row["epoch"] for row in history], [1, 2, 3, 4])

    def test_train_calibrate_predict(self):
        with patch.object(
            inference, "rank_spans", wraps=inference.rank_spans
        ) as rank:
            train_k.main(self.args)
        inputs = rank.call_args.args[0]
        self.assertTrue(all("target" not in row for row in inputs))
        self.assertNotIn("000", {row["chat_id"] for row in inputs})
        report = json.loads((self.output / "calibration_k.json").read_bytes())
        self.assertEqual(report["threshold"], 0.85)
        self.assertEqual(report["metrics"]["macro_f1"], 1.0)
        self.assertEqual(len(report["snapshots"]), 6)
        row = samples()[4]
        del row["target"]
        from src.predict import predict

        result = predict([row], "K", self.output)
        self.assertEqual(result, [{"chat_id": "004", "target_price": "4"}])
        before = self.optimizer.step.call_count
        train_k.main(self.args + ["--resume"])
        self.assertEqual(self.optimizer.step.call_count, before)
        self.assertGreater(before, 0)
        self.assertEqual(
            inference.threshold_for(self.output, "M2"), 0.4339311445021301
        )
        self.assertEqual(len(inputs), report["rows"])
        seed = self.output / "seed_43"
        seed.mkdir()
        (seed / "model.safetensors").write_bytes(b"synthetic")
        with self.assertRaisesRegex(ValueError, "Повтор.*seed_43"):
            predict([row], "M2", self.output)
        weights = self.output / "fold_02/model.safetensors"
        weights.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            predict([row], "K", self.output)
        weights.unlink()
        with self.assertRaises(ValueError):
            train_k.run(SimpleNamespace(
                output=self.output, data=self.output.parent,
                offline=True, resume=True, smoke=False,
            ))


class Progress:
    def __init__(self, iterable, **kwargs):
        self.items = iterable

    def __iter__(self):
        return iter(self.items)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def set_postfix(self, **kwargs):
        pass
