"""Выбрать общий порог переобученного снимка на калибровке."""

import argparse
import json
from time import perf_counter

from src.audit import print_table
from src.context_snapshot import load_snapshot
from src.data_io import NONE, read_dialogues, read_predictions
from src.dev_split import read_dev
from src.experiment import print_metrics, score_from_csv
from src.experiment_context import (
    predictions_at, rank_dialogues, report_changes,
)
from src.experiment_context_val import FIT_VERSION, THRESHOLD
from src.experiment_retrained_context import (
    BASE_SNAPSHOT, NEW_SNAPSHOT, OUTPUT, SPLIT,
)
from src.experiment_services_threshold import rank
from src.experiment_val import input_rows
from src.metrics import evaluate


GRID = (0.20, 0.25, 0.30, 0.35, 0.40, 0.50)
RECEIPT = OUTPUT / "retrained_threshold_calibration.json"


def threshold_grid(calibration, ranks):
    targets = {row["chat_id"]: row["target"] for row in calibration}
    results = []
    for threshold in GRID:
        predictions = predictions_at(ranks, threshold)
        score = evaluate(calibration, predictions)
        false_price = sum(
            row["target_price"] != NONE and targets[row["chat_id"]] == NONE
            for row in predictions
        )
        results.append({"threshold": threshold, "macro_f1": score["macro_f1"],
                        "false_price": false_price})
    print_table(("Порог", "Макро-F1", "Цена при NONE"), [
        (f"{r['threshold']:.2f}", f"{r['macro_f1']:.6f}", r["false_price"])
        for r in results
    ])
    best = max(results, key=lambda row: (
        row["macro_f1"], -abs(row["threshold"] - THRESHOLD)
    ))
    return results, best


def calibrate(model, settings, train):
    rest = read_dev(SPLIT / "rest_ids.csv", train)
    calibration = read_dev(OUTPUT / "context_calibration_ids.csv", rest)
    fit_ids = set(settings["fit_ids_in_order"])
    calibration_ids = {row["chat_id"] for row in calibration}
    if (len(fit_ids), len(calibration_ids)) != (12712, 3175):
        raise ValueError("Размеры исходной калибровки расходятся")
    if fit_ids & calibration_ids or fit_ids | calibration_ids != {
        row["chat_id"] for row in rest
    }:
        raise ValueError("Обучающие и калибровочные ID расходятся с rest")

    ranks, _ = rank(model, calibration)
    results, best = threshold_grid(calibration, ranks)
    receipt = {"threshold": best["threshold"], "size": len(calibration),
               "snapshot": str(NEW_SNAPSHOT), "grid": results}
    if RECEIPT.exists():
        if json.loads(RECEIPT.read_text(encoding="utf-8")) != receipt:
            raise ValueError(f"Калибровка расходится с {RECEIPT}")
    else:
        with RECEIPT.open("x", encoding="utf-8") as file:
            json.dump(receipt, file, indent=2)
            file.write("\n")
    print(f"До оценки dev зафиксирован порог {best['threshold']:.2f}.")


def replay_baseline(dev, ranks, path, expected_f1):
    saved = read_predictions(path)
    score = evaluate(dev, saved)
    if abs(score["macro_f1"] - expected_f1) > 0.000001:
        raise ValueError(f"Сохранённая метрика расходится: {path}")
    replay = predictions_at(ranks, THRESHOLD)
    previous = {row["chat_id"]: row["target_price"] for row in saved}
    current = {row["chat_id"]: row["target_price"] for row in replay}
    if previous != current:
        raise ValueError(f"Сохранённые ответы расходятся: {path}")
    return saved, score


def evaluate_dev(model, settings, train):
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    threshold = receipt["threshold"]
    if threshold not in GRID or receipt["snapshot"] != str(NEW_SNAPSHOT):
        raise ValueError("Сохранённый порог или снимок расходится")
    dev = read_dev(SPLIT / "dev_ids.csv", train)
    if len(dev) != 3973:
        raise ValueError(f"Размер dev изменился: {len(dev)}")

    with BASE_SNAPSHOT.open(encoding="utf-8") as file:
        base_settings = json.load(file)["settings"]
    expected = dict(base_settings, training_generator="find_million_candidates")
    if settings != expected:
        raise ValueError("Параметры снимков расходятся")
    base_model = load_snapshot(BASE_SNAPSHOT, base_settings)
    ranks, candidates = rank(model, dev)
    base_ranks = rank_dialogues(base_model, input_rows(dev), candidates)
    baseline, before = replay_baseline(
        dev, base_ranks, OUTPUT / "dev_context_millions.csv", 0.720073
    )
    unadjusted, middle = replay_baseline(
        dev, ranks, OUTPUT / "dev_context_expanded_retrained.csv", 0.696430
    )
    print("Dev: оба снимка воспроизвели сохранённые ответы при пороге 0,20.")

    predictions = predictions_at(ranks, threshold)
    path = OUTPUT / "dev_context_retrained_calibrated.csv"
    after = score_from_csv(path, dev, predictions)
    print_metrics("Dev, старый снимок при 0,20", before)
    print_metrics("Dev, переобученный снимок при 0,20", middle)
    print_metrics(f"Dev, переобученный снимок при {threshold:.2f}", after)
    print("\nИзменения относительно старого снимка при 0,20")
    report_changes(dev, baseline, predictions, before, after)
    print("\nИзменения относительно переобученного снимка при 0,20")
    report_changes(dev, unadjusted, predictions, middle, after)
    for label, score in (("старого", before), ("переобученного", middle)):
        delta = after["macro_f1"] - score["macro_f1"]
        print(f"Δ макро-F1 против {label} снимка при 0,20: {delta:+.9f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "dev"))
    arguments = parser.parse_args()
    start = perf_counter()
    with NEW_SNAPSHOT.open(encoding="utf-8") as file:
        settings = json.load(file)["settings"]
    identity = settings["version"], settings["threshold"]
    if identity != (FIT_VERSION, THRESHOLD):
        raise ValueError("Конфигурация снимка изменилась")
    model = load_snapshot(NEW_SNAPSHOT, settings)
    train = read_dialogues("data/train.csv", labeled=True)
    if arguments.stage == "calibrate":
        calibrate(model, settings, train)
    else:
        evaluate_dev(model, settings, train)
    print(f"Время этапа: {perf_counter() - start:.3f} с.")


if __name__ == "__main__":
    main()
