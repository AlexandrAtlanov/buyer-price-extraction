"""Оценить сохранённый селектор на официальном val."""

import json
from time import perf_counter

from src import experiment_rubert_six_epochs as six
from src import experiment_rubert_span as span
from src import experiment_rubert_span_realty as realty
from src import experiment_rubert_tiny2 as rubert
from src import experiment_source_selector as selector
from src.context_model import ContextLogisticRegression
from src.data_io import read_dialogues, read_predictions
from src.experiment import print_metrics, score_from_csv
from src.experiment_context import predictions_at, report_changes
from src.experiment_previous_message_by_vertical import load_models, prices_by_id
from src.experiment_val import input_rows
from src.make_submission import sha256
from src.metrics import evaluate


CALIBRATION_SHA256 = "e1a1a37141899f3ec77c67b83d6a0f3fe1af00f53c7c9ae60cce72c43bd474de"
RESERVE = rubert.OUTPUT / "val_rubert_tiny2_span_realty.csv"
RESERVE_SHA256 = "6919e7d671376a47bf23991002e28df89ab7e01d6e514c7858209e03f650a322"
BASELINE = rubert.OUTPUT / "val_baseline.csv"
BASELINE_SHA256 = "cc44cc574ceed342143908a224fecc3f3f63c69b06abdcf325d48f217373378d"
PREDICTIONS = rubert.OUTPUT / "val_source_selector.csv"
REPORT = rubert.OUTPUT / "source_selector_val.json"


def load_selector():
    realty.verify_hashes({selector.CALIBRATION: CALIBRATION_SHA256})
    receipt = json.loads(selector.CALIBRATION.read_text(encoding="utf-8"))
    if (tuple(receipt["features"]) != selector.FEATURES or receipt["threshold"] != 0.30
            or len(receipt["weights"]) != len(selector.FEATURES)):
        raise ValueError("Схема признаков, веса или зафиксированный порог селектора расходятся")
    model = ContextLogisticRegression.__new__(ContextLogisticRegression)
    model.vectorizer = selector.FixedFeatures(())
    model.weights = receipt["weights"]
    model.intercept = receipt["intercept"]
    return model, receipt["threshold"]


def verify_source_answers(rows, sources, reserve):
    ids = {row["chat_id"] for row in rows}
    references = {"control": prices_by_id(read_predictions(six.VAL_PREDICTIONS), ids),
                  "baseline": prices_by_id(read_predictions(BASELINE), ids),
                  "span": {row["chat_id"]: reserve[row["chat_id"]]
                           for row in rows if row["vertical"] == "Realty"}}
    matches = {}
    for source, expected in references.items():
        values = sources[source]
        if values.keys() != ids:
            raise ValueError(f"Источник {source} не покрывает все chat_id val")
        differences = [key for key, price in expected.items() if values[key][0] != price]
        if differences:
            key = differences[0]
            raise ValueError(f"Источник {source} расходится для {len(differences)} ID. "
                             f"Первый chat_id {key}: {expected[key]!r} → {values[key][0]!r}")
        matches[source] = len(expected)
    print(f"Сохранённые ответы воспроизведены по chat_id. Контроль {matches['control']}, "
          f"бейзлайн {matches['baseline']}, прямое извлечение Realty {matches['span']}.")
    return matches


def run_val(rankers=selector.native_rankers, runtime="Windows PyTorch CUDA"):
    start = perf_counter()
    model, threshold = load_selector()
    files = {rubert.VAL: six.VAL_SHA256, RESERVE: RESERVE_SHA256,
             BASELINE: BASELINE_SHA256, six.VAL_PREDICTIONS: realty.VAL_CONTROL_SHA256,
             six.RECEIPT: selector.SIX_CALIBRATION_SHA256,
             six.CHECKPOINT / "tokenizer.json": span.TOKENIZER_SHA256,
             span.CHECKPOINT / "tokenizer.json": span.TOKENIZER_SHA256}
    realty.verify_hashes(files)
    realty.read_calibration()
    if rubert.calibrated_threshold(checkpoint=six.CHECKPOINT, receipt_path=six.RECEIPT) != six.VAL_THRESHOLD:
        raise ValueError("Порог шести эпох не совпадает с зафиксированным 0,10")

    rows = read_dialogues(rubert.VAL, labeled=True)
    ids = {row["chat_id"] for row in rows}
    if (len(rows), len(ids), sum(row["vertical"] == "Realty" for row in rows)) != (3621, 3621, 687):
        raise ValueError("Ожидаются 3621 уникальный диалог val и 687 диалогов Realty")
    reserve = read_predictions(RESERVE)
    before = evaluate(rows, reserve)
    if round(before["macro_f1"], 6) != 0.791597:
        raise ValueError("Макро-F1 резерва не совпадает с 0,791597")

    context_model, _ = load_models()
    inputs = input_rows(rows)
    sources = selector.collect_sources(inputs, context_model, *rankers())
    matches = verify_source_answers(rows, sources, prices_by_id(reserve, ids))
    predictions = predictions_at(selector.rank_options(model, selector.selector_options(inputs, sources)),
                                 threshold)
    after = score_from_csv(PREDICTIONS, rows, predictions)
    current = read_predictions(PREDICTIONS)
    print_metrics("Val, резерв", before)
    print_metrics("Val, селектор", after)
    changes = report_changes(rows, reserve, current, before, after)
    delta = after["macro_f1"] - before["macro_f1"]
    report = {"runtime": runtime, "threshold": threshold, "control": before, "selector": after,
              "changes": changes, "delta_macro_f1": delta, "source_replay_matches": matches,
              "inputs_sha256": {path.as_posix(): digest for path, digest in files.items()},
              "calibration_report_sha256": CALIBRATION_SHA256,
              "predictions_sha256": sha256(PREDICTIONS), "seconds": perf_counter() - start}
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Δ макро-F1 {delta:+.9f}.")
    print(f"Прогнозы в {PREDICTIONS}, отчёт в {REPORT}. Время {report['seconds']:.3f} с.")


if __name__ == "__main__":
    run_val()
