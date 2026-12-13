"""Контроль расширенного генератора после посимвольной сверки dev."""

import json
from pathlib import Path
from time import perf_counter

from src.candidates_millions import find_million_candidates
from src.context_snapshot import load_snapshot
from src.data_io import read_dialogues, read_predictions
from src.dev_split import read_dev
from src.experiment import print_metrics, score_from_csv
from src.experiment_context import (
    predictions_at, rank_dialogues, report_changes,
)
from src.experiment_context_val import FIT_VERSION, THRESHOLD, report_errors
from src.experiment_val import input_rows
from src.metrics import evaluate


def predict(model, rows):
    candidates = {
        row["chat_id"]: list(find_million_candidates(row["payload"]))
        for row in rows
    }
    ranks = rank_dialogues(model, rows, candidates)
    return predictions_at(ranks, THRESHOLD), candidates


def verify_dev(model, output):
    train = read_dialogues("data/train.csv", labeled=True)
    dev = read_dev(Path("splits/v1/dev_ids.csv"), train)
    if len(dev) != 3973:
        raise ValueError(f"Размер dev изменился: {len(dev)}")
    expected = read_predictions(output / "dev_context_millions.csv")
    predictions, _ = predict(model, input_rows(dev))
    previous = {row["chat_id"]: row["target_price"] for row in expected}
    current = {row["chat_id"]: row["target_price"] for row in predictions}
    if len(expected) != len(previous) or previous.keys() != current.keys():
        raise ValueError("Набор ID сохранённых предсказаний dev расходится")
    differences = [chat_id for chat_id in current
                   if previous[chat_id] != current[chat_id]]
    if differences:
        raise ValueError(f"Расхождений на dev: {len(differences)}. "
                         f"Первый chat_id: {differences[0]!r}")
    print(f"Dev: посимвольное совпадение всех {len(current)} ID.", flush=True)


def main():
    start = perf_counter()
    output = Path("outputs")
    snapshot = Path("weights/context_v1.json")
    with snapshot.open(encoding="utf-8") as file:
        settings = json.load(file)["settings"]
    identity = settings["version"], settings["threshold"]
    if identity != (FIT_VERSION, THRESHOLD):
        raise ValueError("Конфигурация снимка изменилась")
    model = load_snapshot(snapshot, settings)
    verify_dev(model, output)

    val_start = perf_counter()
    gold = read_dialogues("data/val.csv", labeled=True)
    if len(gold) != 3621:
        raise ValueError(f"Размер официального val расходится: {len(gold)}")
    predictions, candidates = predict(model, input_rows(gold))

    baseline = read_predictions(output / "val_context.csv")
    before = evaluate(gold, baseline)
    if abs(before["macro_f1"] - 0.644092) > 0.000001:
        raise ValueError("Макро-F1 сохранённой контекстной модели расходится")
    result_path = output / "val_context_expanded.csv"
    after = score_from_csv(result_path, gold, predictions)
    print_metrics("Val, исходный генератор", before)
    print_metrics("Val, расширенный генератор", after)
    report_changes(gold, baseline, predictions, before, after)
    report_errors(gold, predictions, candidates, after)
    delta = after["macro_f1"] - before["macro_f1"]
    print(f"Изменение макро-F1: {delta:+.9f}")
    print(f"Контрольный этап: {perf_counter() - val_start:.3f} с.")
    print(f"Полный запуск: {perf_counter() - start:.3f} с.")


if __name__ == "__main__":
    main()
