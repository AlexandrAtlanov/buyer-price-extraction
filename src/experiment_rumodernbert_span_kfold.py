"""Автономный 5-fold ансамбль K для RuModernBERT span."""

import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import traceback

from src import experiment_rumodernbert_span_expanded as expanded
from src import rumodernbert_kfold_calibration as calibration
from src import rumodernbert_kfold_state as state
from src import rumodernbert_kfold_train as training
from src.data_io import read_dialogues
from src.dev_split import check_split, read_dev
from src.make_submission import sha256


SPAN = expanded.SPAN
MULTI = expanded.multi
AVERAGING = expanded.averaging
EPOCHS = expanded.epochs
CONTROL = Path("submissions/08_rumodernbert_span_multiseed/answer.csv")
CONTROL_SHA = "b1e4b422c3a31938bc26aa5ac730d13e8f8c1a3f2879be4ecd1392de66bbe951"
EXPANDED_PROTOCOL_SHA = "56ed8f259880969a60459ef688c00ff79f7618de38e7270560991a97648a287a"
COMMAND = (r"python -B -u -X utf8 "
           "-m src.experiment_rumodernbert_span_kfold run")


def directories():
    for path in (state.RUNS, state.WEIGHTS, state.SPLIT, state.OUTPUT):
        path.mkdir(parents=True, exist_ok=True)
    # Проверка записи и атомарной замены до запуска GPU.
    for path in (state.RUNS, state.WEIGHTS, state.SPLIT, state.OUTPUT):
        probe = path / ".write-probe"
        with state.atomic_file(probe) as file:
            file.write(b"K")
        probe.unlink()


def source_hashes():
    modules = (state, training, calibration, AVERAGING, EPOCHS, SPAN, SPAN.old)
    paths = [Path(__file__), *(Path(module.__file__) for module in modules)]
    return {path.name: sha256(path) for path in paths}


def prepare():
    old_expanded = expanded.OUTPUT / "protocol.json"
    pool_ids = expanded.SPLIT / "fit_ids.csv"
    old_audit = expanded.SPLIT / "audit.json"
    SPAN.modern.verify_hashes({
        CONTROL: CONTROL_SHA, old_expanded: EXPANDED_PROTOCOL_SHA,
        pool_ids: "d75acd8243c1b803992efa167bfe70fe636262013d8d1a2340b5774f659dcaf4",
        old_audit: "95b0f8f438152550e310b324d9a1d5051b25399b931fa2e0bfbe301f1b0b37b0",
        EPOCHS.DEV_IDS: expanded.reference.SOURCE_FILES[EPOCHS.DEV_IDS],
        expanded.OLD_CALIBRATION: expanded.OLD_SHA,
        **{SPAN.CHECKPOINT / name: expanded.reference.SOURCE_FILES[SPAN.CHECKPOINT / name]
           for name in ("config.json", "tokenizer.json", "tokenizer_config.json")},
    })
    archive = state.read_json(old_expanded)
    fit, cal = SPAN.modern.smoke.read_fit_splits()
    train_csv = SPAN.rubert.TRAIN
    train = read_dialogues(train_csv, labeled=True)
    former_dev = read_dev(EPOCHS.DEV_IDS, train)
    pool = read_dev(pool_ids, train)
    if (pool != fit + former_dev or (len(fit), len(former_dev), len(pool), len(cal))
            != (12712, 3973, 16685, 3175)):
        raise ValueError("Очищенный пул расходится с Expanded Training")
    check_split(fit, former_dev, set(), set())
    folds = state.make_folds(pool, cal)
    if any((len(train), len(held)) != (13348, 3337) for train, held in folds):
        raise ValueError("Ожидаются 13 348 train и 3 337 holdout в каждом фолде")
    calibration_ids = [[r["chat_id"] for r in fold]
                       for fold in AVERAGING.selector.calibration_folds(cal)]
    if EPOCHS.digest_json(calibration_ids) != archive["fold_ids_sha256"]:
        raise ValueError("Изменились прежние фолды OOF-калибровки порога")
    protocol_path = state.SPLIT / "protocol.json"
    if not protocol_path.exists() and (any(state.WEIGHTS.iterdir())
                                       or any(state.OUTPUT.iterdir())):
        raise ValueError("Каталоги K заняты артефактами без протокола")
    folders = state.freeze_folds(state.SPLIT, folds)
    protocol = {
        "experiment": "K", "schema_version": 1, "training": SPAN.CONFIG,
        "scheduler": None, "warmup_steps": 0, "training_split_seed": state.SEED,
        "training_pool_dialogues": len(pool),
        "training_pool_windows_sha256": archive["fit_windows_sha256"],
        "calibration_dialogues": len(cal),
        "calibration_fold_ids_sha256": archive["fold_ids_sha256"],
        "calibration_provenance": archive["calibration_provenance"],
        "calibration_grid": list(AVERAGING.threshold.GRID),
        "calibration_fold_seed": archive["fold_seed"],
        "fixed_threshold": calibration.THRESHOLD, "ensemble_weights": calibration.WEIGHTS,
        "folds": folders, "sources_sha256": source_hashes(),
        "inputs_sha256": {path.as_posix(): sha256(path) for path in (
            train_csv, EPOCHS.DEV_IDS, SPAN.rubert.CALIBRATION_IDS, pool_ids, old_audit,
        )}, "control_submission_sha256": CONTROL_SHA,
    }
    state.freeze_json(protocol_path, protocol)
    return pool, cal, folds, protocol, sha256(protocol_path)


def budget(model_bytes):
    archive_bytes = max(path.stat().st_size for path in AVERAGING.CAL_CACHE.glob("*.json.gz"))
    return training.disk_budget(model_bytes, archive_bytes)


def show_plan(protocol, protocol_sha, storage):
    print(f"K: {protocol['training_pool_dialogues']} диалогов в пуле, "
          f"{protocol['calibration_dialogues']} в отдельной calibration.")
    for name, item in protocol["folds"].items():
        print(f"{name} seed {item['seed']}: train {item['train']['rows']}, "
              f"holdout {item['holdout']['rows']}, {item['holdout']['strata']}")
    print(f"Протокол {protocol_sha}. Резерв диска {storage['required_bytes'] / 2**30:.2f} ГиБ.",
          flush=True)
    print(f"При сохранении нескольких прерванных фолдов до "
          f"{storage['maximum_with_parked_checkpoints_bytes'] / 2**30:.2f} ГиБ.", flush=True)


def native_plan(identities, protocol_sha, protocol, base, runtime, encoded, pool, folds):
    all_windows = training.examples_for(pool, encoded)
    if EPOCHS.digest_json(all_windows) != protocol["training_pool_windows_sha256"]:
        raise ValueError("Нативные окна и метки изменились относительно Expanded Training")
    for name, (fit, held) in zip(state.LABELS, folds, strict=True):
        stats = protocol["folds"][name]
        examples = training.examples_for(fit, encoded)
        holdout = training.examples_for(held, encoded)
        identities[name] = {"protocol_sha256": protocol_sha, "fold": name, "seed": stats["seed"],
                           "config": {**SPAN.CONFIG, "seed": stats["seed"]}, "base": base,
                           "train_ids_sha256": stats["train"]["sha256"],
                           "holdout_ids_sha256": stats["holdout"]["sha256"],
                           "windows_sha256": EPOCHS.digest_json(examples),
                           "holdout_windows_sha256": EPOCHS.digest_json(holdout),
                           "steps_per_epoch": math.ceil(len(examples) / SPAN.CONFIG["batch_size"]),
                           "train_windows": len(examples), "holdout_windows": len(holdout)}
    native = {"protocol_sha256": protocol_sha, "base": base, "runtime": runtime,
              "identities": identities}
    state.freeze_json(state.WEIGHTS / "native.json", native)


def save_tables(histories):
    all_rows = []
    for name in state.LABELS:
        if not histories.get(name):
            continue
        folder = state.RUNS / name
        folder.mkdir(exist_ok=True)
        # Набор колонок существующей команды plot.
        series = [EPOCHS.csv_row(epoch) for epoch in histories[name]]
        state.write_epoch_table(folder / "epoch_metrics.csv", series)
        for epoch, values in zip(histories[name], series, strict=True):
            renamed = {("holdout_" + key.removeprefix("calibration_")
                        if key.startswith("calibration_") else key): value
                       for key, value in values.items()}
            all_rows.append({"fold": name, "global_step": epoch["global_step"], **renamed})
    state.write_epoch_table(state.RUNS / "epoch_metrics.csv", all_rows)


def failure_info(error, oom_type=()):
    return {"kind": state.retry_kind(error, oom_type), "message": str(error),
            "type": type(error).__name__, "traceback": traceback.format_exc(), "exit_code": 1}


def record_error(directory, monitor, error):
    message = (f"{directory.name} EXIT {error['exit_code']} {error['kind']}: {error['message']}\n"
               f"{error['traceback']}")
    try:
        directory.mkdir(exist_ok=True)
        state.write_json(directory / "failure.json", error)
        monitor.log(message)
        monitor.update(error=error)
    except OSError as write_error:
        print(f"{message}\nЗапись журнала не удалась: {write_error}", file=sys.stderr, flush=True)


def cuda_cleanup(torch):
    gc.collect()
    torch.cuda.empty_cache()


def attempt_fold(torch, operation):
    try:
        return operation(), None
    except Exception as error:
        return None, failure_info(error, torch.cuda.OutOfMemoryError)
    finally:
        cuda_cleanup(torch)


def run_folds(torch, transformers, np, tokenizer, folds, identities, encoded, monitor, storage):
    completed, errors, histories = {}, {}, {}
    for name, identity in identities.items():
        folder = state.WEIGHTS / name
        folder.mkdir(exist_ok=True)
        try:
            saved = training.verify_final(folder, identity)
            if saved is not None:
                completed[name], histories[name] = saved, saved["history"]
                state.ResumeState(folder, identity).cleanup()
            else:
                pointer = state.ResumeState(folder, identity)
                if pointer.committed() is not None:
                    histories[name] = state.read_json(pointer.pointer)["history"]
        except Exception as error:
            errors[name] = failure_info(error, torch.cuda.OutOfMemoryError)
            record_error(state.RUNS / name, monitor, errors[name])
    save_tables(histories)
    monitor.update(completed_folds=list(completed), progress=sum(map(len, histories.values())) / 20)
    for name, (fit, held) in zip(state.LABELS, folds, strict=True):
        if name in completed:
            monitor.log(f"{name}: проверенный финальный снимок переиспользован.")
            continue
        if name in errors:
            continue
        identity = identities[name]
        folder = state.WEIGHTS / name
        examples = training.examples_for(fit, encoded)
        held_examples = training.examples_for(held, encoded)

        def remember(history):
            histories[name] = history
            save_tables(histories)

        def execute():
            training.check_disk(state.WEIGHTS, storage["committed_and_pending_model_optimizer"] // 2
                                + storage["manifests_and_margin"])
            earlier = sum(len(records) for key, records in histories.items() if key != name)
            return training.train_fold(torch, transformers, np, tokenizer, folder, identity,
                                       examples, held, held_examples, monitor, earlier, remember)

        for attempt in (1, 2):
            monitor.update(fold=name, status="starting_fold", error=None)
            record, error = attempt_fold(torch, execute)
            if error is None:
                completed[name] = record
                histories[name] = record["history"]
                save_tables(histories)
                monitor.log(f"{name} EXIT 0. SHA-256 {record['sha256']['model.safetensors']}.")
                monitor.update(status="fold_completed", completed_folds=list(completed),
                               progress=sum(map(len, histories.values())) / 20,
                               checkpoint=(folder / "final").as_posix())
                break
            error.update(attempt=attempt, fold=name, time=state.now())
            record_error(state.RUNS / name, monitor, error)
            if attempt == 1 and error["kind"] in ("cuda_oom", "transient_io"):
                store = state.ResumeState(folder, identity)
                try:
                    checkpoint = store.committed()
                except (ValueError, KeyError, OSError) as corrupted:
                    error["resume_error"] = str(corrupted)
                    checkpoint = None
                if checkpoint is not None:
                    monitor.log(f"{name}: один повтор из {checkpoint[0].as_posix()}.")
                    continue
            errors[name] = error
            break
        if errors.get(name, {}).get("kind") == "disk_full":
            break
    return completed, errors


def run(monitor):
    if os.name != "nt":
        raise RuntimeError("Запуск GPU K выполняется в Windows PowerShell, CPU: preflight")
    monitor.update()
    pool, cal, folds, protocol, protocol_sha = prepare()
    torch, transformers, np, tokenizer, base, runtime = training.local_runtime()
    storage = budget(base["weight_bytes"])
    free = training.check_disk(state.WEIGHTS, storage["required_bytes"])
    show_plan(protocol, protocol_sha, storage)
    monitor.log(f"GPU: {runtime['device']}, Torch {runtime['torch']}, CUDA {runtime['cuda']}, "
                f"Transformers {runtime['transformers']}, свободно {free / 2**30:.2f} ГиБ.")
    with training.keep_awake(monitor.log):
        monitor.update(status="encoding")
        encoded = training.encode_pool(pool, tokenizer)
        identities = {}
        native_plan(identities, protocol_sha, protocol, base, runtime, encoded, pool, folds)
        sealed = [(state.WEIGHTS / name / "final" / "run.json").exists() for name in state.LABELS]
        if not all(sealed):
            monitor.update(status="gpu_smoke")
            try:
                examples = training.examples_for(folds[0][0], encoded)
                smoke = training.gpu_smoke(torch, transformers, np, tokenizer, examples)
            finally:
                cuda_cleanup(torch)
            state.write_json(state.RUNS / "gpu_smoke.json", {
                **smoke, "runtime": runtime, "disk_budget": storage,
                "protocol_sha256": protocol_sha,
            })
            monitor.log(f"GPU-smoke OK: loss {smoke['loss']:.6f}, "
                        f"пик {smoke['peak_gpu_mib']:.1f} МиБ allocated, "
                        f"{smoke['peak_reserved_gpu_mib']:.1f} МиБ reserved.")
        completed, errors = run_folds(torch, transformers, np, tokenizer, folds, identities,
                                     encoded, monitor, storage)
        del encoded
        if errors or len(completed) != state.N_FOLDS:
            monitor.update(status="incomplete", completed_folds=list(completed), errors=errors,
                           eta_seconds=None, exit_code=1)
            monitor.log(f"K не завершён: проверено {len(completed)}/5 фолдов. EXIT 1.")
            return 1
        monitor.update(status="calibration", progress=1.0, epoch=None, eta_seconds=None)
        report = calibration.verify_report(completed, protocol_sha)
        if report is None:
            report = calibration.calibrate(cal, completed, monitor, protocol_sha)
        SPAN.modern.verify_hashes({CONTROL: CONTROL_SHA})
        calibration.show_report(report)
    monitor.update(status="completed", progress=1.0, fold=None, error=None,
                   calibration_report=(state.OUTPUT / "calibration.json").as_posix(), exit_code=0)
    monitor.log(f"K завершён, OOF {report['oof']['K']['macro_f1']:.9f}, EXIT 0.")
    return 0


def verify(protocol_sha):
    path = state.WEIGHTS / "native.json"
    if not path.is_file():
        raise FileNotFoundError("Нет нативного протокола Windows-прогона K")
    native = state.read_json(path)
    if (native["protocol_sha256"] != protocol_sha
            or set(native["identities"]) != set(state.LABELS)
            or native["base"]["sha256"] != training.BASE_SHA256):
        raise ValueError("Нативные артефакты относятся к другому протоколу")
    completed = {}
    for name in state.LABELS:
        record = training.verify_final(state.WEIGHTS / name, native["identities"][name])
        if record is not None:
            completed[name] = record
    report = calibration.verify_report(completed, protocol_sha)
    if report is None:
        raise ValueError("Пять снимков есть, но отсутствует завершённая calibration")
    calibration.show_report(report)


def main(stage):
    if stage == "status":
        path = state.RUNS / "status.json"
        if path.is_file():
            print(json.dumps(state.read_json(path), ensure_ascii=False, indent=2))
        else:
            print("Ночной запуск K ещё не начат.")
        return 0
    if stage == "plot":
        paths = [state.RUNS / name for name in state.LABELS
                 if (state.RUNS / name / "epoch_metrics.csv").is_file()]
        if not paths:
            raise FileNotFoundError("Пока нет метрик эпох K для графиков")
        for path in paths:
            EPOCHS.plot(path)
        return 0
    state.RUNS.mkdir(parents=True, exist_ok=True)
    with state.exclusive_run(state.RUNS / ".run.lock"):
        directories()
        if stage in ("preflight", "verify"):
            _, _, _, protocol, digest = prepare()
            if stage == "verify":
                verify(digest)
            else:
                model_size = (SPAN.CHECKPOINT / "model.safetensors").stat().st_size
                storage = budget(model_size)
                training.check_disk(state.WEIGHTS, storage["required_bytes"])
                show_plan(protocol, digest, storage)
            return 0
        monitor = state.Monitor(state.RUNS)
        try:
            return run(monitor)
        except KeyboardInterrupt:
            monitor.update(status="interrupted", exit_code=130, eta_seconds=None)
            monitor.log("K прерван пользователем. EXIT 130.")
            return 130
        except Exception as error:
            info = failure_info(error)
            try:
                monitor.update(status="failed", exit_code=1, eta_seconds=None, error=info)
            except OSError as write_error:
                print(f"status.json: {write_error}", file=sys.stderr, flush=True)
            record_error(state.RUNS, monitor, info)
            return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "run", "resume", "status", "verify", "plot"))
    raise SystemExit(main(parser.parse_args().stage))
