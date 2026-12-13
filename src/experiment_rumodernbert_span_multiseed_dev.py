"""Оценить зафиксированный Multi-seed RuModernBERT span на dev."""

import argparse
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path
from time import perf_counter

from src import experiment_rumodernbert_span_linear_dev as dev_tools
from src import experiment_rumodernbert_span_logit_averaging as averaging
from src import experiment_rumodernbert_span_multiseed as multiseed
from src import experiment_rumodernbert_span_threshold as threshold
from src import experiment_rumodernbert_span_val as reference
from src import experiment_rumodernbert_span_voting as voting
from src.data_io import NONE, read_dialogues, read_predictions
from src.dev_split import check_split, read_dev
from src.experiment_context import predictions_at
from src.experiment_previous_message_by_vertical import prices_by_id
from src.experiment_val import input_rows
from src.make_submission import sha256, write_answer


SPAN = multiseed.SPAN
EPOCHS = multiseed.epochs
OUTPUT = reference.OUTPUT / "rumodernbert_span_multiseed_dev"
MANIFEST = voting.DEV_CACHE / "windows.json"
CALIBRATION = multiseed.OUTPUT / "calibration.json"
CAL_SHA = "6c9abb1021472e9e88a0f836f36b68bc4d2774f73271b54f7f16a1aea8df7b4c"
THRESHOLD = 0.03
RESERVE_THRESHOLD = 0.025
LABEL = "Multi-seed"
HEADING = "### Фактические результаты Multi-seed на dev"
COMMAND = (r"python -B -u -X utf8 "
           "-m src.experiment_rumodernbert_span_multiseed_dev run")
read_json = multiseed.read_json


def load_inputs():
    protocol, fit, calibration, _, _ = multiseed.load_protocol()
    protocol_sha = multiseed.freeze(protocol)
    pinned = {
        CALIBRATION: CAL_SHA,
        EPOCHS.DEV_IDS: reference.SOURCE_FILES[EPOCHS.DEV_IDS],
        threshold.DEV_SCORES: EPOCHS.DEV_SCORES_SHA,
        threshold.DEV_REPORT: EPOCHS.DEV_REPORT_SHA,
        voting.DEV_REPORT: averaging.DEV_ARCHIVE_SHA,
        averaging.DEV_REPORT: dev_tools.ENSEMBLE_SHA,
        dev_tools.SUBMISSION_RUN: dev_tools.SUBMISSION_RUN_SHA,
    }
    SPAN.modern.verify_hashes(pinned)
    frozen = read_json(CALIBRATION)
    if (frozen["selection"] != {"variant": "oof", "threshold": THRESHOLD}
            or frozen["protocol_sha256"] != protocol_sha
            or frozen["weights"] != multiseed.WEIGHTS
            or round(frozen["fixed"]["macro_f1"], 9) != 0.877363108
            or round(frozen["oof"]["macro_f1"], 9) != 0.883780119):
        raise ValueError("Фиксация Multi-seed на calibration расходится")
    runs = {seed: multiseed.OUTPUT / f"seed_{seed}" for seed in multiseed.NEW_SEEDS}
    run_hashes = {path / "run.json": frozen["runs_sha256"][f"seed_{seed}"]
                  for seed, path in runs.items()}
    SPAN.modern.verify_hashes(run_hashes)
    ready = {seed: multiseed.verify_member(path, seed, protocol, protocol_sha)
             for seed, path in runs.items()}
    multiseed.verify_independence(list(ready.values()))
    checkpoints = {"seed_43": (SPAN.CHECKPOINT, reference.SOURCE_FILES[multiseed.CONTROL_WEIGHTS])}
    checkpoints.update({
        f"seed_{seed}": (multiseed.last_epoch(path), ready[seed][0]["weights_sha256"])
        for seed, path in runs.items()
    })
    submission = read_json(dev_tools.SUBMISSION_RUN)
    if (submission["checkpoint"] != SPAN.CHECKPOINT.as_posix()
            or submission["threshold"] != multiseed.CUTOFF or submission["config"] != SPAN.CONFIG):
        raise ValueError("Конфигурация пятой отправки расходится")
    train = SPAN.rubert.TRAIN
    rows = read_dev(EPOCHS.DEV_IDS, read_dialogues(train, labeled=True))
    check_split(fit, calibration, set(), set())
    check_split(fit + calibration, rows, set(), set())
    if len(rows) != 3973:
        raise ValueError("Ожидаются 3973 диалога dev")
    provenance = {
        "dev_ids_sha256": pinned[EPOCHS.DEV_IDS], "train_sha256": reference.SOURCE_FILES[train],
        "tokenizer_sha256": SPAN.NEW_TOKENIZER_HASH, "batch_size": SPAN.rubert.BATCH_SIZE,
        "trim_offsets": True,
    }
    identity = {
        "checkpoints_sha256": {name: pair[1] for name, pair in checkpoints.items()},
        "threshold": THRESHOLD, "weights": multiseed.WEIGHTS, "epoch": multiseed.EPOCH_COUNT,
        "dev_provenance": provenance,
        "input_sha256": {p.as_posix(): h for p, h in (pinned | run_hashes).items()},
    }
    return rows, checkpoints, provenance, identity


def reproduce_baselines(rows, provenance, config):
    reserve = read_json(averaging.DEV_REPORT)
    archive = read_json(voting.DEV_REPORT)
    frozen = read_json(averaging.FROZEN)
    paths = {name: voting.DEV_CACHE / f"{name}.json.gz" for name in averaging.WEIGHTS}
    expected_hashes = {"windows": archive["windows_sha256"], **archive["logits_sha256"]}
    if (reserve["selection"]["threshold"] != RESERVE_THRESHOLD
            or frozen["weights"] != averaging.WEIGHTS
            or reserve["logits_sha256"] != expected_hashes):
        raise ValueError("Порог, веса или архивы резервного ансамбля расходятся")
    SPAN.modern.verify_hashes({MANIFEST: expected_hashes["windows"],
                               averaging.DEV_PREDICTIONS: reserve["predictions_sha256"],
                               **{path: expected_hashes[name] for name, path in paths.items()}})
    control = predictions_at(read_json(threshold.DEV_SCORES)["scores"], multiseed.CUTOFF)
    checkpoints = {name: (None, digest) for name, digest in frozen["checkpoint_sha256"].items()}
    ranks, _, windows = averaging.average_archives(
        rows, MANIFEST, paths, provenance, checkpoints, {"control": control}, config,
        calibration=False,
    )
    ensemble = predictions_at(ranks, RESERVE_THRESHOLD)
    ids = {row["chat_id"] for row in rows}
    archived = read_predictions(averaging.DEV_PREDICTIONS)
    if prices_by_id(ensemble, ids) != prices_by_id(archived, ids):
        raise ValueError("Ответы Logit Averaging расходятся с сохранённым CSV")
    (before, after), changes, _ = reference.measures(rows, control, ensemble)
    if (windows != 4711 or before != read_json(threshold.DEV_REPORT)["candidate"]
            or before != reserve["control"] or after != reserve["candidate"]
            or changes != reserve["transitions"]):
        raise ValueError("Метрики контрольных моделей расходятся")
    print(f"Посимвольно воспроизведены {len(rows)}/{len(rows)} ответов каждой базы "
          f"на {windows} окнах. Макро-F1 {before['macro_f1']:.9f} и {after['macro_f1']:.9f}.",
          flush=True)
    return control, ensemble, paths["control"], expected_hashes["windows"]


def capture_missing(rows, config, checkpoints, paths, identities):
    missing = [name for name in identities if not paths[name].exists()]
    if not missing:
        return
    torch, transformers = SPAN.rubert.gpu_runtime()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        SPAN.CHECKPOINT, use_fast=True, local_files_only=True,
    )
    SPAN.old.verify_decoding(tokenizer, trim_offsets=True)
    if (tokenizer.cls_token_id, tokenizer.pad_token_id) != (
            config["cls_token_id"], config["pad_token_id"]):
        raise ValueError("CLS или padding токенизатора расходятся")
    items = read_json(MANIFEST)["windows"]
    inputs = input_rows(rows)
    if any(row.keys() != {"chat_id", "vertical", "payload"} for row in inputs):
        raise ValueError("Инференс получил лишние поля")
    if items != averaging.encode_windows(inputs, tokenizer):
        raise ValueError("ID, токены или символьные границы окон dev расходятся")
    layout = averaging.validated_windows(items, inputs, tokenizer.cls_token_id,
                                         SPAN.CONFIG["max_length"])
    runtime = EPOCHS.runtime_details(torch, transformers)
    for name in missing:
        torch.cuda.reset_peak_memory_stats()
        model = SPAN.load_modern(torch, transformers, checkpoints[name][0])
        torch.cuda.synchronize()
        started = perf_counter()
        saved = averaging.capture_matching_logits(
            torch, tokenizer, model, inputs, items, layout, f"Dev · {name}",
        )
        torch.cuda.synchronize()
        saved.update(
            identity=identities[name], inference_seconds=perf_counter() - started, runtime=runtime,
            peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20,
            peak_reserved_gpu_mib=torch.cuda.max_memory_reserved() / 2**20,
        )
        voting.save_logits(paths[name], saved)
        del model, saved
        torch.cuda.empty_cache()


def extraction_audit(rows, predictions):
    by_id = prices_by_id(predictions, {row["chat_id"] for row in rows})
    result = reference.check_extraction(rows, by_id)
    if result["violations"] or any(
            value != NONE and (value != value.strip() or value.endswith("?"))
            for value in by_id.values()):
        raise ValueError("Цена должна быть исходным срезом покупателя с допустимыми границами")
    return result["features"]


def evaluate(rows, config, checkpoints, provenance, identity, control, ensemble, control_path):
    started = perf_counter()
    receipt = OUTPUT / "dev.json"
    if receipt.exists():
        report = read_json(receipt)
        if report["selection"] != identity:
            raise ValueError("Готовый dev относится к другой конфигурации")
        SPAN.modern.verify_hashes({
            Path(path): digest for path, digest in report["output_sha256"].items()
        })
        return report
    paths = {name: OUTPUT / f"{name}.json.gz" for name in checkpoints}
    paths["seed_43"] = control_path
    new = {name: {"window_manifest_sha256": identity["window_manifest_sha256"],
                  "weights_sha256": checkpoints[name][1], "attention_mask_verified": True}
           for name in paths if name != "seed_43"}
    capture_missing(rows, config, checkpoints, paths, new)
    ranks, hashes, windows = averaging.average_archives(
        rows, MANIFEST, paths, provenance, checkpoints, {"seed_43": control}, config,
        calibration=False, weights=multiseed.WEIGHTS, verified_masks=new,
    )
    candidate = predictions_at(ranks, THRESHOLD)
    answer = OUTPUT / "dev_predictions.csv"
    audit = {"Пятая отправка": extraction_audit(rows, control),
             "Logit Averaging": extraction_audit(rows, ensemble),
             LABEL: extraction_audit(rows, candidate)}
    write_answer(answer, rows, candidate)
    metrics, comparisons = dev_tools.compare(rows, control, ensemble, read_predictions(answer),
                                             label=LABEL, bootstrap_all=True)
    inference = {}
    for name in new:
        with gzip.open(paths[name], "rt", encoding="utf-8") as file:
            saved = json.load(file)
        inference[name] = {k: saved[k] for k in (
            "inference_seconds", "peak_gpu_mib", "peak_reserved_gpu_mib", "runtime",
        )}
    report = {
        "selection": identity, "rows": len(rows), "windows": windows, "metrics": metrics,
        "comparisons": comparisons, "bootstrap": {"seed": reference.BOOTSTRAP_SEED,
                                                  "repeats": reference.BOOTSTRAP_REPEATS,
                                                  "stratification": "vertical"},
        "baselines_replayed": len(rows), "extraction": audit, "inference": inference,
        "output_sha256": {paths[name].as_posix(): hashes[name] for name in new}
        | {answer.as_posix(): sha256(answer)},
        "source_sha256": sha256(Path(__file__)), "seconds": perf_counter() - started,
    }
    SPAN.write_json(receipt, report)
    return report


def log_results(report):
    output = StringIO()
    with redirect_stdout(output):
        dev_tools.report_tables(report["metrics"], report["comparisons"], label=LABEL)
        for name, timing in report["inference"].items():
            print(f"\n{name}. Инференс {timing['inference_seconds']:.3f} с, "
                  f"пик {timing['peak_gpu_mib']:.1f} МиБ.")
    print(output.getvalue(), end="", flush=True)
    journal = reference.JOURNAL
    if HEADING not in journal.read_text(encoding="utf-8").splitlines():
        with journal.open("a", encoding="utf-8", newline="\n") as file:
            file.write(f"\n\n{HEADING}\n\n```powershell\n{COMMAND}\n```\n\n"
                       f"Seed 43, 17 и 71, эпоха 4, веса по 1/3, FP32, порог {THRESHOLD}. "
                       f"Train/dev v1, {report['rows']} диалогов и {report['windows']} окон. "
                       "Обе базы воспроизведены посимвольно. Парный bootstrap по вертикалям, "
                       "10 000 повторов, seed 43 для каждого сравнения. Проверены исходные срезы "
                       f"и обратное чтение CSV.\n\n{output.getvalue()}\n"
                       f"Среда и SHA-256 в `{OUTPUT.as_posix()}/dev.json`.\n")


def run(stage):
    rows, checkpoints, provenance, identity = load_inputs()
    config = read_json(SPAN.CHECKPOINT / "config.json")
    control, ensemble, control_path, manifest_sha = reproduce_baselines(rows, provenance, config)
    if stage == "preflight":
        extraction_audit(rows, control)
        extraction_audit(rows, ensemble)
        return
    identity["window_manifest_sha256"] = manifest_sha
    identity["control_logits_sha256"] = sha256(control_path)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / ".running"
    lock.mkdir()
    try:
        log_results(evaluate(rows, config, checkpoints, provenance, identity,
                             control, ensemble, control_path))
    finally:
        lock.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "run"))
    run(parser.parse_args().stage)
