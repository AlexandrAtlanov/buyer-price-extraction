"""Штатное усреднение пяти K-снимков и калибровка порога на отдельном split."""

import gzip
import json
from time import perf_counter

from src import experiment_rumodernbert_span_expanded as expanded
from src import experiment_rumodernbert_span_prefinal as prefinal
from src import rumodernbert_kfold_state as state
from src.experiment_context import predictions_at
from src.experiment_val import input_rows
from src.make_submission import sha256, write_answer
from src.metrics import evaluate


AVERAGING = expanded.averaging
MULTI = expanded.multi
REFERENCE = expanded.reference
SPAN = expanded.SPAN
THRESHOLD = 0.03
WEIGHTS = dict.fromkeys(state.LABELS, 0.20)


def require_complete(completed):
    if set(completed) != set(state.LABELS) or any(
        record["status"] != "completed" for record in completed.values()
    ):
        raise ValueError("Для K необходимы пять проверенных финальных снимков")


def read_control(rows):
    protocol, _, old_rows, _, control = MULTI.load_protocol()
    protocol_path = MULTI.OUTPUT / "protocol.json"
    SPAN.modern.verify_hashes({expanded.OLD_CALIBRATION: expanded.OLD_SHA})
    archived = state.read_json(expanded.OLD_CALIBRATION)
    protocol_sha = sha256(protocol_path)
    if (rows != old_rows or state.read_json(protocol_path) != protocol
            or archived["protocol_sha256"] != protocol_sha
            or archived["weights"] != MULTI.WEIGHTS
            or archived["selection"]["threshold"] != THRESHOLD):
        raise ValueError("Фиксация calibration контроля C расходится")
    known, paths, checkpoints, receipts = expanded.model_sources(
        MULTI.OUTPUT, MULTI.NEW_SEEDS, protocol, protocol_sha, control,
    )
    if receipts != archived["runs_sha256"]:
        raise ValueError("Источники логитов C изменились")
    return protocol, archived, known, paths, checkpoints


def comparison(rows, before, after):
    (control, candidate), transitions, _ = REFERENCE.measures(rows, before, after)
    return {"C": control, "K": candidate, "transitions": transitions,
            "delta_macro_f1": candidate["macro_f1"] - control["macro_f1"]}


def calibrate(rows, completed, monitor, protocol_sha):
    require_complete(completed)
    started = perf_counter()
    old, archived, known, old_paths, old_checkpoints = read_control(rows)
    provenance = old["calibration_provenance"]
    folds = AVERAGING.selector.calibration_folds(rows)
    if MULTI.epochs.digest_json([[r["chat_id"] for r in fold] for fold in folds]) != old[
        "fold_ids_sha256"
    ]:
        raise ValueError("Состав прежних калибровочных фолдов изменился")
    config = state.read_json(SPAN.CHECKPOINT / "config.json")
    checkpoints = {name: (state.WEIGHTS / name / "final", record["sha256"]["model.safetensors"])
                   for name, record in completed.items()}
    if len({sha for _, sha in checkpoints.values()}) != len(WEIGHTS):
        raise ValueError("В K ожидаются пять различных снимков")
    paths = {name: state.OUTPUT / f"{name}_calibration.json.gz" for name in WEIGHTS}
    manifest = state.OUTPUT / "windows.json"
    # Копируем байты прежнего манифеста: идентификатор окон тот же, что у C.
    reference = MULTI.MANIFEST.read_bytes()
    if manifest.exists():
        if manifest.read_bytes() != reference:
            raise ValueError("Манифест окон K изменился")
    else:
        with state.atomic_file(manifest) as file:
            file.write(reference)
    for name in WEIGHTS:
        monitor.update(status="calibration", fold=name, epoch=None, batch=None,
                       checkpoint=checkpoints[name][0].as_posix(), eta_seconds=None)
        prefinal.capture_missing(input_rows(rows), {name: checkpoints[name]}, {name: paths[name]},
                                  provenance, config, manifest=manifest, label="Calibration K")
    runtime = {}
    k_ranks, k_hashes, windows = AVERAGING.average_archives(
        rows, manifest, paths, provenance, checkpoints, {}, config,
        weights=WEIGHTS, calibration=True, archive_metadata=runtime,
    )
    c_ranks, c_hashes, c_windows = AVERAGING.average_archives(
        rows, MULTI.MANIFEST, old_paths, provenance, old_checkpoints, known, config,
        weights=MULTI.WEIGHTS, calibration=True,
    )
    if (windows != archived["windows"] or c_windows != windows
            or c_hashes != archived["logits_sha256"]
            or k_hashes["windows"] != c_hashes["windows"]):
        raise ValueError("Окна или архивный контроль C расходятся")
    individual = {}
    for name, path in paths.items():
        with gzip.open(path, "rt", encoding="utf-8") as file:
            ranks = json.load(file)["ranks"]
        if sha256(path) != k_hashes[name]:
            raise ValueError(f"Архив {name} изменился после проверки")
        individual[name] = {}
        for threshold in (0.001, THRESHOLD):
            answers = predictions_at(ranks, threshold)
            (score, _), _, _ = REFERENCE.measures(rows, answers, answers)
            individual[name][str(threshold)] = score
        stats = runtime[name]
        monitor.log(f"Логиты {name}: {stats['inference_seconds']:.1f} с, "
                    f"пик {stats['peak_gpu_mib']:.1f} МиБ")

    c_fixed, k_fixed = (predictions_at(ranks, THRESHOLD) for ranks in (c_ranks, k_ranks))
    c_oof, c_folds = AVERAGING.oof_predictions(rows, c_ranks, folds=folds)
    k_oof, k_folds = AVERAGING.oof_predictions(rows, k_ranks, folds=folds)
    fixed = comparison(rows, c_fixed, k_fixed)
    oof = comparison(rows, c_oof, k_oof)
    old_fixed = next(row for row in archived["grid"] if row["threshold"] == THRESHOLD)
    if (evaluate(rows, c_fixed) != {key: value for key, value in old_fixed.items()
                                   if key != "threshold"}
            or oof["C"] != archived["oof"] or c_folds != archived["folds"]):
        raise ValueError("Сохранённые результаты C не воспроизвелись")
    grid = AVERAGING.threshold.grid_scores(rows, k_ranks)
    threshold = AVERAGING.choose(grid)
    calibrated = predictions_at(k_ranks, threshold)
    stable = [{"fold": c["fold"], "size": c["size"], "C": c, "K": k,
               "delta_macro_f1": k["metrics"]["macro_f1"] - c["metrics"]["macro_f1"]}
              for c, k in zip(c_folds, k_folds, strict=True)]
    scores = (c_fixed, k_fixed, c_oof, k_oof, calibrated)
    files = {}
    for name, answers in zip(("C_fixed", "K_fixed", "C_oof", "K_oof", "K_calibrated"),
                             scores, strict=True):
        path = state.OUTPUT / f"{name}.csv"
        write_answer(path, rows, answers)
        files[path.name] = sha256(path)
    report = {
        "status": "completed", "protocol_sha256": protocol_sha,
        "rows": len(rows), "windows": windows, "weights": WEIGHTS,
        "checkpoint_sha256": {name: digest for name, (_, digest) in checkpoints.items()},
        "provenance": provenance, "training_folds": list(state.LABELS),
        "calibration_fold_ids_sha256": old["fold_ids_sha256"], "calibration_fold_seed": state.SEED,
        "C_logits_sha256": c_hashes, "K_logits_sha256": k_hashes, "predictions_sha256": files,
        "individual": individual, "fixed_threshold": THRESHOLD, "fixed": fixed, "oof": oof,
        "calibration_folds": stable, "improved_folds": sum(x["delta_macro_f1"] > 0 for x in stable),
        "threshold": threshold, "calibrated": comparison(rows, c_fixed, calibrated),
        "threshold_grid": grid, "runtime": runtime, "seconds": perf_counter() - started,
    }
    state.write_json(state.OUTPUT / "calibration.json", report)
    return report


def verify_report(completed, protocol_sha):
    require_complete(completed)
    path = state.OUTPUT / "calibration.json"
    if not path.is_file():
        return None
    report = state.read_json(path)
    ready = {name: record["sha256"]["model.safetensors"] for name, record in completed.items()}
    if (report["checkpoint_sha256"] != ready or report["protocol_sha256"] != protocol_sha
            or report["status"] != "completed" or report["weights"] != WEIGHTS
            or set(report["K_logits_sha256"]) != {*WEIGHTS, "windows"}
            or set(report["predictions_sha256"]) != {
                "C_fixed.csv", "K_fixed.csv", "C_oof.csv", "K_oof.csv", "K_calibrated.csv",
            }):
        raise ValueError("Итоговый отчёт относится к другой конфигурации K")
    paths = {state.OUTPUT / name: digest for name, digest in report["predictions_sha256"].items()}
    paths.update({state.OUTPUT / f"{name}_calibration.json.gz": report["K_logits_sha256"][name]
                  for name in WEIGHTS})
    paths[state.OUTPUT / "windows.json"] = report["K_logits_sha256"]["windows"]
    SPAN.modern.verify_hashes(paths)
    return report


def show_report(report):
    for name in ("fixed", "oof", "calibrated"):
        result = report[name]
        print(f"\nРежим {name}\n")
        AVERAGING.print_metrics({"C": result["C"], "K": result["K"]},
                                {"K": result["transitions"]})
    print(f"Порог всей calibration {report['threshold']}. "
          f"Улучшено фолдов {report['improved_folds']}/5. "
          f"Calibration {report['seconds']:.1f} с.", flush=True)
