"""Выбрать порог Services на сохранённой калибровке и проверить на dev."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from src.audit import print_table
from src.candidates_millions import find_million_candidates
from src.context_snapshot import load_snapshot
from src.data_io import NONE, read_dialogues, read_predictions
from src.dev_split import read_dev
from src.experiment import print_metrics, score_from_csv
from src.experiment_context import (
    predictions_at, rank_dialogues, report_changes,
)
from src.experiment_context_val import FIT_VERSION, THRESHOLD
from src.experiment_val import input_rows
from src.metrics import evaluate


GRID = (0.05, 0.10, 0.15, THRESHOLD)
SERVICE = "Services"
OUTPUT = Path("outputs")
CHOICE = OUTPUT / "services_threshold_calibration.json"


def rank(model, rows):
    inputs = input_rows(rows)
    candidates = {
        row["chat_id"]: list(find_million_candidates(row["payload"]))
        for row in inputs
    }
    return rank_dialogues(model, inputs, candidates), candidates


def calibrate(model, train):
    rest = read_dev(Path("splits/v1/rest_ids.csv"), train)
    calibration = read_dev(OUTPUT / "context_calibration_ids.csv", rest)
    if len(rest) != 15887 or len(calibration) != 3175:
        raise ValueError("Размер прежней калибровки расходится")
    services = [row for row in calibration if row["vertical"] == SERVICE]
    ranks, candidates = rank(model, services)
    base = {row["chat_id"]: row["target_price"]
            for row in predictions_at(ranks, THRESHOLD)}
    covered_none = [
        row for row in services
        if row["target"] != NONE and base[row["chat_id"]] == NONE
        and any(c.fragment == row["target"]
                for c in candidates[row["chat_id"]])
    ]
    exact_first = sum(ranks[row["chat_id"]][0] == row["target"]
                      for row in covered_none)
    wrong_first = len(covered_none) - exact_first
    print(f"Калибровка: {len(calibration)}, Services: {len(services)}.")
    print(f"Есть эталон, но ответ NONE при 0,20: {len(covered_none)}. "
          f"Первый точный: {exact_first}, первый другой: {wrong_first}.")

    results = []
    for threshold in GRID:
        predictions = predictions_at(ranks, threshold)
        score = evaluate(services, predictions)["by_vertical"][SERVICE]
        current = {row["chat_id"]: row["target_price"] for row in predictions}
        false_price = sum(
            row["target"] == NONE and current[row["chat_id"]] != NONE
            for row in services
        )
        additional = sum(row["target"] != NONE and base[row["chat_id"]] == NONE
                         and current[row["chat_id"]] == row["target"]
                         for row in services)
        results.append({"threshold": threshold, **score,
                        "false_price": false_price, "additional": additional})
    print_table(("Порог", "P", "T", "C", "F1", "Цена при NONE", "+ точных"), [
        (f"{r['threshold']:.2f}", r["P"], r["T"], r["C"], f"{r['f1']:.6f}",
         r["false_price"], r["additional"]) for r in results
    ])
    best = max(results, key=lambda row: (row["f1"], row["threshold"]))
    receipt = {"threshold": best["threshold"], "grid": results,
               "exact_first": exact_first, "wrong_first": wrong_first,
               "calibration_size": len(calibration), "services": len(services)}
    if CHOICE.exists():
        if json.loads(CHOICE.read_text(encoding="utf-8")) != receipt:
            raise ValueError(f"Результат калибровки расходится с {CHOICE}")
    else:
        with CHOICE.open("x", encoding="utf-8") as file:
            json.dump(receipt, file, indent=2)
            file.write("\n")
    print(f"Зафиксирован порог Services: {best['threshold']:.2f}.")


def evaluate_dev(model, train):
    threshold = json.loads(CHOICE.read_text(encoding="utf-8"))["threshold"]
    if threshold == THRESHOLD:
        print("На калибровке выбран 0,20. Повторная оценка dev не нужна.")
        return
    if threshold not in GRID:
        raise ValueError("Сохранённый порог вне зафиксированной сетки")
    dev = read_dev(Path("splits/v1/dev_ids.csv"), train)
    if len(dev) != 3973:
        raise ValueError(f"Размер dev изменился: {len(dev)}")
    baseline = read_predictions(OUTPUT / "dev_context_millions.csv")
    before = evaluate(dev, baseline)
    if abs(before["macro_f1"] - 0.720073) > 0.000001:
        raise ValueError("Макро-F1 сохранённой базы расходится")
    original = {row["chat_id"]: row["target_price"] for row in baseline}
    ranks, _ = rank(model, dev)
    replay = predictions_at(ranks, THRESHOLD)
    if original != {row["chat_id"]: row["target_price"] for row in replay}:
        raise ValueError("Ответы при пороге 0,20 расходятся с базой")

    service_ids = {row["chat_id"] for row in dev if row["vertical"] == SERVICE}
    service_ranks = {chat_id: ranks[chat_id] for chat_id in service_ids}
    updates = {row["chat_id"]: row["target_price"]
               for row in predictions_at(service_ranks, threshold)}
    predictions = []
    for row in replay:
        chat_id = row["chat_id"]
        price = updates.get(chat_id, row["target_price"])
        if (chat_id not in service_ids or original[chat_id] != NONE) and (
            price != original[chat_id]
        ):
            raise ValueError(f"Изменился защищённый ответ для {chat_id}")
        predictions.append({"chat_id": chat_id, "target_price": price})

    path = OUTPUT / "dev_context_services_threshold.csv"
    after = score_from_csv(path, dev, predictions)
    print(f"Dev: сверены все {len(dev)} ID при 0,20. В остальных вертикалях "
          f"совпали все {len(dev) - len(service_ids)} ответов.")
    previous_prices = sum(price != NONE for price in original.values())
    print(f"Все {previous_prices} прежних цен сохранены посимвольно.")
    print_metrics("Dev, общий порог 0,20", before)
    print_metrics(f"Dev, порог Services {threshold:.2f}", after)
    report_changes(dev, baseline, predictions, before, after)
    old, new = (score["by_vertical"][SERVICE] for score in (before, after))
    delta_p, delta_c = new["P"] - old["P"], new["C"] - old["C"]
    print(f"Services ΔP: {delta_p:+d}, ΔC: {delta_c:+d}.")
    delta = after["macro_f1"] - before["macro_f1"]
    print(f"Изменение макро-F1: {delta:+.9f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "dev"))
    arguments = parser.parse_args()
    start = perf_counter()
    snapshot = Path("weights/context_v1.json")
    with snapshot.open(encoding="utf-8") as file:
        settings = json.load(file)["settings"]
    identity = settings["version"], settings["threshold"]
    if identity != (FIT_VERSION, THRESHOLD):
        raise ValueError("Конфигурация снимка изменилась")
    model = load_snapshot(snapshot, settings)
    train = read_dialogues("data/train.csv", labeled=True)
    if arguments.stage == "calibrate":
        calibrate(model, train)
    else:
        evaluate_dev(model, train)
    print(f"Время этапа: {perf_counter() - start:.3f} с.")


if __name__ == "__main__":
    main()
