"""Переобучить контекстную модель на расширенных кандидатах и сравнить dev."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from src.audit import print_table
from src.candidates_millions import find_million_candidates
from src.context_snapshot import load_snapshot, save_snapshot
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions
from src.dev_split import check_split, make_split, read_dev
from src.experiment import print_metrics, score_from_csv
from src.experiment_context import (
    collect_candidates, fit_model, predictions_at, rank_dialogues,
    report_changes, report_coverage,
)
from src.experiment_context_val import FIT_VERSION, THRESHOLD
from src.experiment_val import input_rows
from src.metrics import evaluate


OUTPUT = Path("outputs")
SPLIT = Path("splits/v1")
BASE_SNAPSHOT = Path("weights/context_v1.json")
NEW_SNAPSHOT = Path("weights/context_expanded_v1.json")


def expanded_candidates(rows, *, generator=find_million_candidates):
    # Один и тот же неизменяемый порядок кандидатов для обеих моделей на dev.
    return {
        row["chat_id"]: tuple(generator(row["payload"]))
        for row in rows
    }


def contains_target(target, candidates):
    return any(candidate.fragment == target for candidate in candidates)


def report_training_candidates(rows, old, new):
    by_vertical = defaultdict(Counter)
    for row in rows:
        chat_id, target = row["chat_id"], row["target"]
        counts = by_vertical[row["vertical"]]
        counts["dialogues"] += 1
        counts["old"] += len(old[chat_id])
        counts["new"] += len(new[chat_id])
        if target != NONE:
            counts["positive"] += 1
            counts["old_coverage"] += contains_target(target, old[chat_id])
            counts["new_coverage"] += contains_target(target, new[chat_id])
    total = sum(by_vertical.values(), Counter())
    if (total["old"], total["positive"], total["old_coverage"]) != (
        16581, 4336, 3437
    ):
        raise ValueError("Статистика прежней обучающей части расходится")
    keys = (
        "dialogues", "old", "new", "positive", "old_coverage", "new_coverage",
    )
    rows = [(v, *(by_vertical[v][key] for key in keys)) for v in VERTICALS]
    rows.append(("Всего", *(total[key] for key in keys)))
    print_table(("Vertical", "Диалоги fit", "Кандидаты до", "Кандидаты после",
                 "С ценой", "Покрыто до", "Покрыто после"), rows)


def train_model(train, settings, new_settings):
    rest = read_dev(SPLIT / "rest_ids.csv", train)
    fit, calibration, _ = make_split(rest, [])
    saved_calibration = read_dev(OUTPUT / "context_calibration_ids.csv", rest)
    if (len(rest), len(fit), len(calibration)) != (15887, 12712, 3175):
        raise ValueError("Размеры исходного разбиения расходятся")
    if [row["chat_id"] for row in fit] != settings["fit_ids_in_order"]:
        raise ValueError("ID или порядок обучающих диалогов изменились")
    if {r["chat_id"] for r in calibration} != {
        r["chat_id"] for r in saved_calibration
    }:
        raise ValueError("Калибровочные ID расходятся")

    candidates = expanded_candidates(fit)
    report_training_candidates(fit, collect_candidates(fit), candidates)
    fit_start = perf_counter()
    model = fit_model(fit, candidates)
    elapsed = perf_counter() - fit_start
    save_snapshot(NEW_SNAPSHOT, model, new_settings)
    print(f"Символьных признаков: {len(model.vectorizer.terms)}.")
    print(f"Обучение: {elapsed:.3f} с. Снимок: {NEW_SNAPSHOT}")


def report_first_place(gold, candidates, old_ranks, new_ranks, before, after):
    by_vertical = defaultdict(Counter)
    for row in gold:
        chat_id, target = row["chat_id"], row["target"]
        if target == NONE or not contains_target(target, candidates[chat_id]):
            continue
        counts = by_vertical[row["vertical"]]
        counts["covered"] += 1
        for index, ranks in enumerate((old_ranks, new_ranks)):
            fragment, probability = ranks[chat_id]
            if fragment == target:
                counts[index, "first"] += 1
                counts[index, "below"] += probability < THRESHOLD

    summary = []
    keys = ("covered", (0, "first"), (1, "first"), (0, "below"), (1, "below"))
    for vertical in VERTICALS:
        counts = by_vertical[vertical]
        for index, metrics in enumerate((before, after)):
            exact = metrics["by_vertical"][vertical]["C"]
            if counts[index, "first"] - counts[index, "below"] != exact:
                raise ValueError(f"Первые места не сходятся с C в {vertical}")
        summary.append((vertical, *(counts[key] for key in keys)))
    total = sum(by_vertical.values(), Counter())
    summary.append(("Всего", *(total[key] for key in keys)))
    print_table(("Vertical", "Эталон среди кандидатов", "Первый до",
                 "Первый после", "Первый ниже порога до",
                 "Первый ниже порога после"), summary)


def evaluate_dev(train, settings, new_settings):
    old_model = load_snapshot(BASE_SNAPSHOT, settings)
    new_model = load_snapshot(NEW_SNAPSHOT, new_settings)
    rest = read_dev(SPLIT / "rest_ids.csv", train)
    dev = read_dev(SPLIT / "dev_ids.csv", train)
    check_split(rest, dev, set(), set())
    if len(dev) != 3973:
        raise ValueError(f"Размер dev изменился: {len(dev)}")

    inputs = input_rows(dev)
    candidates = expanded_candidates(inputs)
    if report_coverage("Dev", dev, candidates) != (1269, 1355):
        raise ValueError("Покрытие прежнего генератора на dev расходится")
    old_ranks = rank_dialogues(old_model, inputs, candidates)
    new_ranks = rank_dialogues(new_model, inputs, candidates)
    baseline = read_predictions(OUTPUT / "dev_context_millions.csv")
    before = evaluate(dev, baseline)
    if abs(before["macro_f1"] - 0.720073) > 0.000001:
        raise ValueError("Макро-F1 сохранённой базы расходится")
    replay = predictions_at(old_ranks, THRESHOLD)
    original_by_id = {r["chat_id"]: r["target_price"] for r in baseline}
    if {r["chat_id"]: r["target_price"] for r in replay} != original_by_id:
        raise ValueError("Ответы при старых весах расходятся с базой")
    size = sum(map(len, candidates.values()))
    print(f"Dev: общие списки для обеих моделей, {size} кандидатов.")
    print(f"База: посимвольное совпадение всех {len(dev)} ответов по ID.")

    predictions = predictions_at(new_ranks, THRESHOLD)
    path = OUTPUT / "dev_context_expanded_retrained.csv"
    after = score_from_csv(path, dev, predictions)
    print_metrics("Dev, исходная модель", before)
    print_metrics("Dev, переобученная модель", after)
    report_changes(dev, baseline, predictions, before, after)
    report_first_place(dev, candidates, old_ranks, new_ranks, before, after)
    delta = after["macro_f1"] - before["macro_f1"]
    print(f"Изменение макро-F1: {delta:+.9f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "dev"))
    arguments = parser.parse_args()
    start = perf_counter()
    with BASE_SNAPSHOT.open(encoding="utf-8") as file:
        settings = json.load(file)["settings"]
    identity = settings["version"], settings["threshold"]
    if identity != (FIT_VERSION, THRESHOLD):
        raise ValueError("Конфигурация исходного снимка изменилась")
    new_settings = dict(settings, training_generator="find_million_candidates")
    train = read_dialogues("data/train.csv", labeled=True)
    if arguments.stage == "fit":
        train_model(train, settings, new_settings)
    else:
        evaluate_dev(train, settings, new_settings)
    print(f"Время этапа: {perf_counter() - start:.3f} с.")


if __name__ == "__main__":
    main()
