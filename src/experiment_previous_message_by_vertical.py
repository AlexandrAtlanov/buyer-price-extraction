"""Оценить комбинацию сохранённых снимков по вертикалям."""

import argparse
from collections import Counter
from time import perf_counter

from src.audit import print_table
from src.candidates_millions import find_million_candidates
from src.context_snapshot import load_snapshot
from src.data_io import VERTICALS, read_dialogues, read_predictions
from src.dev_split import read_dev
from src.experiment import score_from_csv
from src.experiment_budget_reply import PREVIOUS_AUDIT_IDS
from src.experiment_context import predictions_at, rank_dialogues
from src.experiment_context_val import FIT_VERSION, THRESHOLD
from src.experiment_previous_message import (
    CALIBRATION_IDS, PREDICTIONS, RECEIPT, SNAPSHOT, PreviousMessageTfidf,
    calibration_identity, rank_previous, read_calibration, read_settings,
)
from src.experiment_retrained_context import (
    BASE_SNAPSHOT, OUTPUT, SPLIT, expanded_candidates,
)
from src.experiment_val import input_rows
from src.metrics import evaluate


CONTEXT_VERTICALS = ("Goods", "Transport", "Realty")
PREVIOUS_THRESHOLD = 0.40


def prices_by_id(predictions, expected_ids):
    prices = {row["chat_id"]: row["target_price"] for row in predictions}
    if len(prices) != len(predictions) or prices.keys() != expected_ids:
        raise ValueError("ID предсказаний не покрывают нужный набор однозначно")
    return prices


def combine(rows, context, services):
    return [
        {"chat_id": row["chat_id"], "target_price": (
            context if row["vertical"] in CONTEXT_VERTICALS else services
        )[row["chat_id"]]}
        for row in rows
    ]


def report(rows, previous, predictions, before, after):
    changes = Counter()
    current = {row["chat_id"]: row["target_price"] for row in predictions}
    for row in rows:
        chat_id, vertical = row["chat_id"], row["vertical"]
        changes[vertical] += previous[chat_id] != current[chat_id]
    if changes["Services"]:
        raise ValueError("Ответы Services расходятся с базой")

    table = []
    for vertical in VERTICALS:
        old, new = (score["by_vertical"][vertical] for score in (before, after))
        old_counts = f"{old['P']}/{old['T']}/{old['C']}"
        new_counts = f"{new['P']}/{new['T']}/{new['C']}"
        table.append((vertical, new["size"], old_counts, f"{old['f1']:.6f}",
                      new_counts, f"{new['f1']:.6f}",
                      f"{new['f1'] - old['f1']:+.9f}", changes[vertical]))
    print_table(("Vertical", "Диалоги", "P/T/C базы", "F1 базы", "P/T/C комбинации",
                 "F1 комбинации", "Δ F1", "Изменилось"), table)
    old, new = before["macro_f1"], after["macro_f1"]
    print(f"Макро-F1: {old:.9f} → {new:.9f}, Δ {new - old:+.9f}.")
    print(f"Изменившихся ответов: {sum(changes.values())}/{len(rows)}.")
    print(f"Services: {after['by_vertical']['Services']['size']} посимвольных совпадений.")


def evaluate_dev():
    train = read_dialogues("data/train.csv", labeled=True)
    dev = read_dev(SPLIT / "dev_ids.csv", train)
    ids = {row["chat_id"] for row in dev}
    if len(dev) != 3973 or len(PREVIOUS_AUDIT_IDS) != 26 or not PREVIOUS_AUDIT_IDS <= ids:
        raise ValueError("Состав dev или ранее просмотренных ID расходится")
    baseline = read_predictions(OUTPUT / "dev_context_millions.csv")
    previous = prices_by_id(baseline, ids)
    context = prices_by_id(read_predictions(PREDICTIONS), ids)
    predictions = combine(dev, context, previous)
    before = evaluate(dev, baseline)
    after = score_from_csv(OUTPUT / "dev_context_previous_by_vertical.csv", dev, predictions)
    if round(before["macro_f1"], 6) != 0.720073 or round(after["macro_f1"], 6) != 0.731372:
        raise ValueError("Ожидаемый результат dev расходится")
    print("Весь dev")
    report(dev, previous, predictions, before, after)

    outside = [row for row in dev if row["chat_id"] not in PREVIOUS_AUDIT_IDS]
    old = [row for row in baseline if row["chat_id"] not in PREVIOUS_AUDIT_IDS]
    new = [row for row in predictions if row["chat_id"] not in PREVIOUS_AUDIT_IDS]
    print("\nDev вне 26 разобранных ID")
    report(outside, previous, new, evaluate(outside, old), evaluate(outside, new))


def load_models():
    receipt = read_calibration()
    if receipt["threshold"] != PREVIOUS_THRESHOLD:
        raise ValueError(
            f"Порог в {RECEIPT} расходится. "
            f"Ожидалось {PREVIOUS_THRESHOLD!r}, записано {receipt['threshold']!r}."
        )
    paths = {"snapshot_sha256": SNAPSHOT, "calibration_ids_sha256": CALIBRATION_IDS}
    for key, actual in calibration_identity().items():
        if receipt[key] != actual:
            raise ValueError(
                f"Поле {key} для {paths.get(key, RECEIPT)} расходится. "
                f"Ожидалось {receipt[key]!r}, получено {actual!r}."
            )
    base_settings = read_settings(BASE_SNAPSHOT)
    if (base_settings["version"], base_settings["threshold"]) != (FIT_VERSION, THRESHOLD):
        raise ValueError("Настройки действующего снимка расходятся")
    settings = dict(base_settings, training_generator="find_million_candidates",
                    previous_message="char_tfidf_and_role_v1")
    context_model = load_snapshot(SNAPSHOT, settings, vectorizer_class=PreviousMessageTfidf)
    base_model = load_snapshot(BASE_SNAPSHOT, base_settings)
    return context_model, base_model


def predict_combination(context_model, base_model, rows, *, generator=find_million_candidates):
    inputs = input_rows(rows)
    context_rows = [row for row in inputs if row["vertical"] in CONTEXT_VERTICALS]
    service_rows = [row for row in inputs if row["vertical"] == "Services"]
    candidates = expanded_candidates(inputs, generator=generator)
    context_ranks = rank_previous(context_model, context_rows, candidates, generator=generator)
    context = prices_by_id(predictions_at(context_ranks, PREVIOUS_THRESHOLD),
                           {row["chat_id"] for row in context_rows})
    service_ranks = rank_dialogues(base_model, service_rows, candidates)
    service_predictions = predictions_at(service_ranks, THRESHOLD)
    services = prices_by_id(service_predictions, {row["chat_id"] for row in service_rows})
    return combine(rows, context, services)


def evaluate_val():
    context_model, base_model = load_models()
    val = read_dialogues("data/val.csv", labeled=True)
    if len(val) != 3621:
        raise ValueError("Размер официального val расходится")
    baseline = read_predictions(OUTPUT / "val_context_expanded.csv")
    previous = prices_by_id(baseline, {row["chat_id"] for row in val})
    before = evaluate(val, baseline)
    if round(before["macro_f1"], 6) != 0.734223:
        raise ValueError("Сохранённая метрика val расходится")

    predictions = predict_combination(context_model, base_model, val)
    if any(previous[prediction["chat_id"]] != prediction["target_price"]
           for row, prediction in zip(val, predictions, strict=True)
           if row["vertical"] == "Services"):
        raise ValueError("Воспроизведённые ответы Services расходятся с базой")

    after = score_from_csv(OUTPUT / "val_context_previous_by_vertical.csv", val, predictions)
    print("Официальный val")
    report(val, previous, predictions, before, after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "val"))
    args = parser.parse_args()
    start = perf_counter()
    if args.stage == "dev":
        evaluate_dev()
    else:
        evaluate_val()
    print(f"Время этапа: {perf_counter() - start:.3f} с.")


if __name__ == "__main__":
    main()
