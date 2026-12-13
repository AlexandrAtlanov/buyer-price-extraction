"""Проверить равновесный ансамбль Multi-seed и линейной эпохи 4."""

from pathlib import Path
from time import perf_counter

from src import experiment_rumodernbert_span_expanded as expanded
from src import experiment_rumodernbert_span_linear_dev as linear
from src.audit import print_table
from src.experiment_context import predictions_at
from src.make_submission import sha256, write_answer
from src.metrics import evaluate


MULTI = expanded.multi
AVERAGING = expanded.averaging
SPAN = expanded.SPAN
REFERENCE = expanded.reference
OUTPUT = REFERENCE.OUTPUT / "rumodernbert_span_scheduler_ensemble"
WEIGHTS = dict.fromkeys((*MULTI.WEIGHTS, "linear"), 0.25)
THRESHOLD = 0.03
read_json = expanded.read_json


def load_inputs():
    protocol, fit, rows, _, control = MULTI.load_protocol()
    protocol_path = MULTI.OUTPUT / "protocol.json"
    protocol_sha = sha256(protocol_path)
    if protocol != read_json(protocol_path) or (len(fit), len(rows)) != (12712, 3175):
        raise ValueError("Фиксация исходного fit и calibration расходится")
    pinned = {
        expanded.OLD_CALIBRATION: expanded.OLD_SHA,
        linear.LINEAR / "run.json": linear.RUN_SHA,
        linear.LINEAR / "selection.json": linear.SELECTION_SHA,
        linear.LINEAR / "epoch_04" / "metrics.json":
            "52a085001bf690691445c903a8ddaac39758905de0ed1356d0618e560af77a23",
    }
    SPAN.modern.verify_hashes(pinned)
    archived = read_json(expanded.OLD_CALIBRATION)
    run = read_json(linear.LINEAR / "run.json")
    selection = read_json(linear.LINEAR / "selection.json")
    checkpoint = linear.LINEAR / "epoch_04"
    metrics = read_json(checkpoint / "metrics.json")
    training = {key: value for key, value in run["input_sha256"].items()
                if key != MULTI.epochs.SUBMISSION.as_posix()}
    expected_training = {key: value for key, value in protocol["input_sha256"].items()
                         if key not in (MULTI.MANIFEST.as_posix(), MULTI.CONTROL_LOGITS.as_posix())}
    if (archived["protocol_sha256"] != protocol_sha or archived["weights"] != MULTI.WEIGHTS
            or archived["selection"]["threshold"] != THRESHOLD or training != expected_training
            or (run["fit_dialogues"], run["calibration_dialogues"]) != (len(fit), len(rows))
            or run["config"] != SPAN.CONFIG
            or run["scheduler"] != MULTI.epochs.schedule_config(14227, 4, 16)
            or selection["checkpoint"] != checkpoint.name or selection["epoch"] != metrics["epoch"]
            or metrics["epoch"] != 4 or metrics["weights_sha256"] != selection["weights_sha256"]):
        raise ValueError("Линейный снимок или входы обучения расходятся с фиксацией")
    config = SPAN.CHECKPOINT / "config.json"
    manifest_sha = archived["logits_sha256"]["windows"]
    linear_archive = checkpoint / "calibration_logits.json.gz"
    inspected = {
        checkpoint / "config.json": REFERENCE.SOURCE_FILES[config],
        checkpoint / "model.safetensors": selection["weights_sha256"],
        checkpoint / "calibration_scores.json": metrics["scores_sha256"],
        linear_archive: metrics["logits_sha256"],
        linear.LINEAR / "windows.json": manifest_sha,
        MULTI.MANIFEST: manifest_sha,
    }
    SPAN.modern.verify_hashes(inspected)
    known, paths, checkpoints, receipts = expanded.model_sources(
        MULTI.OUTPUT, MULTI.NEW_SEEDS, protocol, protocol_sha, control,
    )
    if receipts != archived["runs_sha256"]:
        raise ValueError("Исходные снимки C расходятся с сохранённым отчётом")
    known["linear"] = predictions_at(read_json(checkpoint / "calibration_scores.json")["scores"],
                                     AVERAGING.THRESHOLD)
    paths["linear"] = linear_archive
    checkpoints["linear"] = (checkpoint, selection["weights_sha256"])
    folds = AVERAGING.selector.calibration_folds(rows)
    fold_ids = [[row["chat_id"] for row in fold] for fold in folds]
    if MULTI.epochs.digest_json(fold_ids) != protocol["fold_ids_sha256"]:
        raise ValueError("Фолды calibration расходятся с исходным разбиением")
    inputs = {path.as_posix(): digest for path, digest in (pinned | inspected).items()}
    inputs[protocol_path.as_posix()] = protocol_sha
    return rows, folds, protocol, archived, read_json(config), (known, paths, checkpoints), inputs


def calibrate():
    started = perf_counter()
    rows, folds, protocol, archived, config, sources, inputs = load_inputs()
    known, paths, checkpoints = sources
    expected_hashes = archived["logits_sha256"] | {"linear": inputs[paths["linear"].as_posix()]}
    ranks, fixed, oof, fold_reports = {}, {}, {}, {}
    for name, weights in (("C", MULTI.WEIGHTS), ("G", WEIGHTS)):
        ranks[name], hashes, count = AVERAGING.average_archives(
            rows, MULTI.MANIFEST, {key: paths[key] for key in weights},
            protocol["calibration_provenance"], {key: checkpoints[key] for key in weights},
            known, config, calibration=True, weights=weights,
        )
        if count != 3699 or any(expected_hashes[key] != value for key, value in hashes.items()):
            raise ValueError(f"Манифест или логиты {name} расходятся с фиксацией")
        fixed[name] = predictions_at(ranks[name], THRESHOLD)
        oof[name], fold_reports[name] = AVERAGING.oof_predictions(rows, ranks[name], folds=folds)

    fixed_scores, fixed_changes, _ = REFERENCE.measures(rows, fixed["C"], fixed["G"])
    oof_scores, oof_changes, _ = REFERENCE.measures(rows, oof["C"], oof["G"])
    historical = next(row for row in archived["grid"] if row["threshold"] == THRESHOLD)
    fixed_control = {key: value for key, value in historical.items() if key != "threshold"}
    if (evaluate(rows, fixed["C"]) != fixed_control or oof_scores[0] != archived["oof"]
            or fold_reports["C"] != archived["folds"]
            or round(oof_scores[0]["macro_f1"], 9) != 0.883780119):
        raise ValueError("Результат C на calibration не воспроизвёлся")

    exact_macro = AVERAGING.threshold.exact_macro
    passed = exact_macro(oof_scores[1]) > exact_macro(oof_scores[0])
    cutoff = AVERAGING.choose(AVERAGING.threshold.grid_scores(rows, ranks["G"])) if passed else None
    fixed_folds = {name: [evaluate(fold, predictions_at(
        {row["chat_id"]: ranks[name][row["chat_id"]] for row in fold}, THRESHOLD,
    )) for fold in folds] for name in ("C", "G")}
    improved_folds = sum(exact_macro(g["metrics"]) > exact_macro(c["metrics"])
                         for c, g in zip(fold_reports["C"], fold_reports["G"], strict=True))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    prediction_hashes = {}
    for mode, answers in (("fixed", fixed), ("oof", oof)):
        for name, predictions in answers.items():
            path = OUTPUT / f"{name}_{mode}.csv"
            write_answer(path, rows, predictions)
            prediction_hashes[path.name] = sha256(path)
    report = {
        "rows": len(rows), "windows": count, "fit_dialogues": protocol["fit_dialogues"],
        "provenance": protocol["calibration_provenance"], "fold_seed": protocol["fold_seed"],
        "fold_ids_sha256": protocol["fold_ids_sha256"], "grid": protocol["grid"],
        "weights": {"C": MULTI.WEIGHTS, "G": WEIGHTS}, "fixed_threshold": THRESHOLD,
        "checkpoints_sha256": {name: digest for name, (_, digest) in checkpoints.items()},
        "input_sha256": inputs, "logits_sha256": expected_hashes,
        "source_sha256": {Path(path).name: sha256(Path(path)) for path in (
            __file__, AVERAGING.__file__, MULTI.__file__,
        )}, "predictions_sha256": prediction_hashes,
        "fixed": {"metrics": dict(zip(("C", "G"), fixed_scores, strict=True)),
                  "transitions": fixed_changes, "folds": fixed_folds},
        "oof": {
            "metrics": dict(zip(("C", "G"), oof_scores, strict=True)),
            "transitions": oof_changes, "folds": fold_reports, "improved_folds": improved_folds,
        },
        "selection": {"passed_oof_gate": passed, "threshold": cutoff},
        "seconds": perf_counter() - started,
    }
    SPAN.write_json(OUTPUT / "calibration.json", report)
    return report


def show_calibration(report):
    for key, title in (("fixed", "Фиксированный порог 0,03"), ("oof", "Внефолдовые пороги")):
        result = report[key]
        print(f"\n{title}\n")
        AVERAGING.print_metrics(result["metrics"], {"G": result["transitions"]})
    folds = report["oof"]["folds"]
    print_table(("Фолд", "C macro-F1", "C порог", "G macro-F1", "G порог", "Δ"), [
        (c["fold"], f"{c['metrics']['macro_f1']:.9f}", c["threshold"],
         f"{g['metrics']['macro_f1']:.9f}", g["threshold"],
         f"{g['metrics']['macro_f1'] - c['metrics']['macro_f1']:+.9f}")
        for c, g in zip(folds["C"], folds["G"], strict=True)
    ])
    print(f"G улучшил {report['oof']['improved_folds']}/{len(folds['C'])} фолдов. "
          f"Переход на dev: {report['selection']['passed_oof_gate']}. "
          f"CPU {report['seconds']:.1f} с.", flush=True)


if __name__ == "__main__":
    show_calibration(calibrate())
