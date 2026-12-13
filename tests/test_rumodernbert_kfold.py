from collections import Counter
from contextlib import nullcontext, redirect_stdout
import errno
import gzip
from io import StringIO
import json
from pathlib import Path
import pickle
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from src import experiment_rumodernbert_span_kfold as kfold
from src import rumodernbert_kfold_calibration as calibration
from src import rumodernbert_kfold_state as state
from src import rumodernbert_kfold_train as training
from src.data_io import NONE, VERTICALS
from src.make_submission import sha256
from src.rubert_span_inputs import span_probability


def rows(count):
    return [{"chat_id": f"{i:04d}", "vertical": VERTICALS[i % 4],
             "target": NONE if i % 3 == 0 else "12",
             "payload": [{"side": False, "text": f"За 12, номер {i}"}]} for i in range(count)]


def deserialize(path):
    with path.open("rb") as file:
        return pickle.load(file)


class FoldTests(unittest.TestCase):
    def test_equal_folds_deterministic_with_exact_multiplicity(self):
        pool = rows(155)
        folds = state.make_folds(pool, [])
        self.assertEqual(folds, state.make_folds(pool, []))
        self.assertEqual({(len(train), len(held)) for train, held in folds}, {(124, 31)})
        for index, count in ((0, 4), (1, 1)):
            observed = Counter(row["chat_id"] for fold in folds for row in fold[index])
            self.assertEqual(observed, dict.fromkeys((row["chat_id"] for row in pool), count))

    def test_rejects_id_content_leakage_and_duplicate_holdout(self):
        pool = rows(20)
        for leaked in (pool[0], {**pool[0], "chat_id": "new"}):
            with self.assertRaises(ValueError):
                state.make_folds(pool, [leaked])
        folds = state.make_folds(pool, [])
        with self.assertRaises(ValueError):
            state.audit_folds(pool, [], [folds[0]] * 5)

    def test_freeze_is_idempotent_and_rejects_overwrite(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folds = state.make_folds(rows(20), [])
            self.assertEqual(state.freeze_folds(root, folds), state.freeze_folds(root, folds))
            path = root / "fold_01_holdout.csv"
            path.write_text("unexpected\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                state.freeze_folds(root, folds)
            self.assertEqual(path.read_text(encoding="utf-8"), "unexpected\n")


class ArchiveTests(unittest.TestCase):
    def test_five_fp32_archives_and_incompatible_mask(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            provenance = {"batch_size": 16}
            manifest = root / "windows.json"
            state.write_json(manifest, {"provenance": provenance, "windows": [
                {"chat_id": "007", "input_ids": [1, 2], "positions": [None, [0, 3, 5]]},
            ]})
            pool = [{"chat_id": "007", "vertical": "Goods",
                     "payload": [{"side": False, "text": "За 12?"}]}]
            paths, checkpoints = {}, {}
            for name, value in zip(state.LABELS, (2.0, 4.0, 6.0, 8.0, 10.0), strict=True):
                path = root / f"{name}.json.gz"
                paths[name], checkpoints[name] = path, (None, name)
                cache = {"identity": {"weights_sha256": name,
                                      "window_manifest_sha256": sha256(manifest),
                                      "attention_mask_verified": True},
                         "batches": [[[[0.0, value]], [[0.0, value]]]],
                         "ranks": {"007": span_probability(("12", 2 * value))}}
                with gzip.open(path, "wt", encoding="utf-8") as file:
                    json.dump(cache, file)

            def average():
                return calibration.AVERAGING.average_archives(
                    pool, manifest, paths, provenance, checkpoints, {}, {"cls_token_id": 1},
                    calibration=True, weights=calibration.WEIGHTS,
                )[0]

            self.assertEqual(average(), {"007": span_probability(("12", 12.0))})
            cache["identity"]["attention_mask_verified"] = False
            with gzip.open(path, "wt", encoding="utf-8") as file:
                json.dump(cache, file)
            with self.assertRaisesRegex(ValueError, "маска"):
                average()

    def test_incomplete_ensemble_is_never_ready(self):
        records = {name: {"status": "completed"} for name in state.LABELS}
        calibration.require_complete(records)
        with self.assertRaises(ValueError):
            calibration.require_complete({key: record for key, record in records.items()
                                          if key != state.LABELS[-1]})
        records[state.LABELS[-1]]["status"] = "training"
        with self.assertRaises(ValueError):
            calibration.require_complete(records)

    def test_complete_calibration_from_cached_archives(self):
        pool = rows(40)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            output, weights, control = (root / name for name in ("out", "weights", "control"))
            for path in (output, weights, control):
                path.mkdir()
            state.write_json(control / "config.json", {"cls_token_id": 1})
            provenance = {"batch_size": 16}
            manifest = control / "windows.json"
            state.write_json(manifest, {"provenance": provenance, "windows": [
                {"chat_id": row["chat_id"], "input_ids": [1, 2], "positions": [None, [0, 3, 5]]}
                for row in pool
            ]})
            logits = [4.0 if row["target"] != NONE else -4.0 for row in pool]
            ranks = {row["chat_id"]: span_probability(("12", 2 * value))
                     for row, value in zip(pool, logits, strict=True)}
            vectors = [[0.0, value] for value in logits]
            batches = [[vectors[index:index + 16]] * 2 for index in range(0, len(vectors), 16)]

            def save(path, name):
                cache = {"identity": {"weights_sha256": name,
                                      "window_manifest_sha256": sha256(manifest),
                                      "attention_mask_verified": True},
                         "batches": batches, "ranks": ranks,
                         "runtime": {"device": "synthetic"}, "inference_seconds": 1.0,
                         "peak_gpu_mib": 0.0}
                with gzip.open(path, "wt", encoding="utf-8") as file:
                    json.dump(cache, file)

            c_paths = {name: control / f"{name}.json.gz" for name in calibration.MULTI.WEIGHTS}
            for name, path in c_paths.items():
                save(path, name)
            for name in state.LABELS:
                save(output / f"{name}_calibration.json.gz", name)
            averaging = calibration.AVERAGING
            oof, fold_reports = averaging.oof_predictions(pool, ranks)
            folds = averaging.selector.calibration_folds(pool)
            ids = [[row["chat_id"] for row in fold] for fold in folds]
            old = {"calibration_provenance": provenance,
                   "fold_ids_sha256": calibration.MULTI.epochs.digest_json(ids)}
            archived = {"windows": len(pool), "folds": fold_reports,
                        "oof": calibration.comparison(pool, oof, oof)["C"],
                        "grid": [{"threshold": 0.03, **calibration.evaluate(
                            pool, calibration.predictions_at(ranks, 0.03),
                        )}], "logits_sha256": {"windows": sha256(manifest),
                                                **{n: sha256(p) for n, p in c_paths.items()}}}
            completed = {name: {"status": "completed", "sha256": {"model.safetensors": name}}
                         for name in state.LABELS}
            checkpoints = {name: (None, name) for name in c_paths}
            with (patch.multiple(state, OUTPUT=output, WEIGHTS=weights),
                  patch.object(calibration.MULTI, "MANIFEST", manifest),
                  patch.object(calibration.SPAN, "CHECKPOINT", control),
                  patch.object(calibration, "read_control",
                               return_value=(old, archived, {}, c_paths, checkpoints)),
                  redirect_stdout(StringIO())):
                report = calibration.calibrate(pool, completed, Mock(), "synthetic")
                self.assertEqual(report["oof"]["K"]["macro_f1"], 1.0)
                self.assertEqual(report["fixed"]["delta_macro_f1"], 0.0)
                self.assertEqual(report["threshold"], 0.001)
                self.assertEqual(len(report["individual"]), 5)
                verified = calibration.verify_report(completed, "synthetic")
                self.assertEqual(verified["threshold"], 0.001)
                self.assertFalse((output / "answer.csv").exists())


class ResumeTests(unittest.TestCase):
    def test_atomic_save_keeps_last_verified_checkpoint_on_failure(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            identity = {"steps_per_epoch": 2}
            store = state.ResumeState(root, identity)
            self.assertIsNone(store.load(deserialize))
            payload = {"identity": identity, "epoch": 1, "global_step": 2,
                       "history": [{"epoch": 1}]}
            first = store.save(payload, pickle.dump)

            def stop(value, file):
                file.write(b"partial")
                raise OSError(errno.ENOSPC, "disk full")

            following = {**payload, "epoch": 2, "global_step": 4,
                         "history": [{"epoch": 1}, {"epoch": 2}]}
            with self.assertRaises(OSError):
                store.save(following, stop)
            self.assertEqual(store.load(deserialize), payload)
            self.assertTrue(first.exists())
            successor = store.save(following, pickle.dump)
            self.assertFalse(first.exists())
            self.assertEqual(store.load(deserialize), following)
            successor.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "повреждённый"):
                store.load(deserialize)

    def test_missing_pointer_for_later_epoch_is_not_a_fresh_fold(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "resume_epoch_02.pt").touch()
            with self.assertRaisesRegex(ValueError, "указатель"):
                state.ResumeState(root, {}).committed()

    def test_completed_fold_needs_no_gpu_and_final_is_never_overwritten(self):
        cached = {"status": "completed"}
        with patch.object(training, "verify_final", return_value=cached):
            self.assertIs(training.train_fold(None, None, None, None, Path("unused"), {},
                                              [], [], [], None, 0, None), cached)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            final = root / "final"
            final.mkdir()
            model = Mock()
            with self.assertRaises(FileExistsError):
                training.publish_final(root, model, {}, [], {})
            model.save_pretrained.assert_not_called()


class TinyModel:
    def __init__(self):
        self.weight = 0.25

    def train(self):
        pass

    def state_dict(self):
        return {"weight": self.weight}

    def load_state_dict(self, value, *, strict):
        if not strict:
            raise ValueError("strict required")
        self.weight = value["weight"]

    def parameters(self):
        return []


class TinyOptimizer:
    def __init__(self):
        self.velocity = 0.0
        self.param_groups = [{"lr": training.CONFIG["learning_rate"]}]

    def zero_grad(self, *, set_to_none):
        pass

    def state_dict(self):
        return {"velocity": self.velocity}

    def load_state_dict(self, value):
        self.velocity = value["velocity"]


class TinyTrainingTests(unittest.TestCase):
    def test_exact_continuation_after_two_epochs(self):
        python_state = random.getstate()
        self.addCleanup(random.setstate, python_state)
        cpu, cuda, numpy = random.Random(), random.Random(), random.Random()

        def manual_seed(seed):
            cpu.seed(seed)
            cuda.seed(seed)

        torch = SimpleNamespace(
            manual_seed=manual_seed, get_rng_state=cpu.getstate, set_rng_state=cpu.setstate,
            no_grad=nullcontext, save=pickle.dump, load=lambda path, **kwargs: deserialize(path),
            cuda=SimpleNamespace(get_rng_state_all=lambda: [cuda.getstate()],
                                 set_rng_state_all=lambda value: cuda.setstate(value[0]),
                                 reset_peak_memory_stats=lambda: None,
                                 max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0),
        )
        np = SimpleNamespace(random=SimpleNamespace(seed=numpy.seed, get_state=numpy.getstate,
                                                    set_state=numpy.setstate))
        identity = {"steps_per_epoch": 2, "seed": 43, "fold": "fold_01"}
        examples = list(range(20))

        def train_epoch(runtime, tokenizer, model, optimizer, data, batches, *args):
            loss = 0.0
            for indices in batches:
                for index in indices:
                    noise = sum(rng.random() for rng in (random, cpu, cuda, numpy))
                    gradient = model.weight - data[index] / 20 + noise / 100
                    optimizer.velocity = 0.7 * optimizer.velocity + gradient
                    model.weight -= 0.02 * optimizer.velocity
                    loss += gradient**2
            return loss, 0.0

        def interrupt(history):
            if len(history) == 2:
                raise KeyboardInterrupt

        monitor = Mock()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            whole, resumed = root / "whole", root / "resumed"
            whole.mkdir()
            resumed.mkdir()
            with (patch.object(training, "verify_final", return_value=None),
                  patch.object(training.SPAN, "load_modern", side_effect=lambda *a: TinyModel()),
                  patch.object(training, "make_optimizer", side_effect=lambda *a: TinyOptimizer()),
                  patch.object(training.epochs, "tensor_digest", return_value="head"),
                  patch.object(training, "fit_epoch", side_effect=train_epoch),
                  patch.object(training, "holdout_metrics", return_value=(0.5, {"macro_f1": 0.8})),
                  patch.object(training, "publish_final", return_value={"status": "completed"})):
                def train(directory, callback):
                    return training.train_fold(torch, None, np, None, directory, identity,
                                               examples, [], [], monitor, 0, callback)

                train(whole, lambda history: None)
                with self.assertRaises(KeyboardInterrupt):
                    train(resumed, interrupt)
                self.assertEqual(state.ResumeState(resumed, identity).committed()[1], 2)
                train(resumed, lambda history: None)
            expected = state.ResumeState(whole, identity).load(deserialize)
            actual = state.ResumeState(resumed, identity).load(deserialize)
            for key in ("model", "optimizer", "rng", "order", "global_step"):
                self.assertEqual(actual[key], expected[key])
            self.assertEqual([r["batch_order_sha256"] for r in actual["history"]],
                             [r["batch_order_sha256"] for r in expected["history"]])


class OperationTests(unittest.TestCase):
    def test_base_file_checksums_are_full_sha256(self):
        for name, digest in training.BASE_SHA256.items():
            with self.subTest(name=name):
                self.assertRegex(digest, r"^[0-9a-f]{64}$")

    def test_awake_guard_releases_on_exception(self):
        api = Mock(return_value=1)
        with patch.object(training.ctypes, "WinDLL", create=True,
                          return_value=SimpleNamespace(SetThreadExecutionState=api)):
            with self.assertRaisesRegex(RuntimeError, "sample failure"):
                with training.keep_awake(Mock()):
                    raise RuntimeError("sample failure")
        self.assertEqual(api.call_args_list, [call(0x80000001), call(0x80000000)])

    def test_status_recorded_on_error_and_lock_blocks_other_run(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with state.exclusive_run(root / "lock"):
                with self.assertRaisesRegex(RuntimeError, "активный"):
                    with state.exclusive_run(root / "lock"):
                        self.fail("second lock")
            with state.exclusive_run(root / "lock"):
                pass
            with (patch.multiple(state, RUNS=root / "runs", WEIGHTS=root / "weights",
                                 SPLIT=root / "split", OUTPUT=root / "output"),
                  patch.object(kfold, "run", side_effect=ValueError("bad input")),
                  redirect_stdout(StringIO())):
                self.assertEqual(kfold.main("run"), 1)
                status = state.read_json(state.RUNS / "status.json")
                self.assertEqual(status["status"], "failed")
                self.assertEqual(status["error"]["exit_code"], 1)
                self.assertIn("bad input", status["error"]["traceback"])

    def test_failure_classification_does_not_retry_invalid_data(self):
        self.assertEqual(state.retry_kind(FloatingPointError("NaN")), "fatal")
        self.assertEqual(state.retry_kind(ValueError("bad hash")), "fatal")
        self.assertEqual(state.retry_kind(OSError(errno.ENOSPC, "disk full")), "disk_full")
        self.assertEqual(state.retry_kind(OSError(errno.EAGAIN, "retry")), "transient_io")

    def test_oom_retries_committed_epoch_once_and_other_folds_continue(self):
        class FakeOOM(RuntimeError):
            pass

        torch = SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=FakeOOM,
                                                     empty_cache=lambda: None))
        calls = Counter()
        identities = {name: {"fold": name, "steps_per_epoch": 2} for name in state.LABELS}

        def fake_fold(torch, transformers, np, tokenizer, folder, identity, *args):
            name = identity["fold"]
            calls[name] += 1
            if name == "fold_01":
                if calls[name] == 1:
                    state.ResumeState(folder, identity).save({
                        "identity": identity, "epoch": 1, "global_step": 2,
                        "history": [{"epoch": 1}],
                    }, pickle.dump)
                raise FakeOOM("capacity")
            if name == "fold_02":
                raise FloatingPointError("nonfinite")
            return {"status": "completed", "sha256": {"model.safetensors": name}, "history": []}

        with TemporaryDirectory() as temp:
            root = Path(temp)
            with (patch.multiple(state, RUNS=root, WEIGHTS=root),
                  patch.object(training, "verify_final", return_value=None),
                  patch.object(training, "train_fold", side_effect=fake_fold),
                  patch.object(training, "check_disk")):
                completed, errors = kfold.run_folds(
                    torch, None, None, None, [([], [])] * 5, identities, {}, Mock(),
                    training.disk_budget(1000, 200),
                )
            self.assertEqual(calls, {"fold_01": 2, **dict.fromkeys(state.LABELS[1:], 1)})
            self.assertEqual(set(completed), set(state.LABELS[2:]))
            self.assertEqual(errors["fold_01"]["attempt"], 2)
            self.assertEqual(errors["fold_02"]["attempt"], 1)
            self.assertEqual(state.read_json(root / "fold_01" / "failure.json")["exit_code"], 1)
