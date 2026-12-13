"""Официальная контрольная оценка зафиксированной контекстной модели."""

from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from src.audit import print_table
from src.context_model import (
    CONTEXT_CHARS, EPOCHS, LEARNING_RATE, MIN_DF, MODEL_SEED, NGRAM_LENGTHS,
)
from src.context_snapshot import load_snapshot, save_snapshot
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions
from src.dev_split import check_split, make_split, read_dev
from src.experiment import print_metrics, score_from_csv
from src.experiment_context import (
    collect_candidates,
    fit_model,
    predictions_at,
    rank_dialogues,
    report_changes,
)
from src.experiment_val import input_rows
from src.metrics import evaluate


THRESHOLD = 0.20
# Отпечаток исходного эксперимента включает код генерации признаков и модели.
FIT_VERSION = (
    "389b6a2f352ecdb789a07ba43f9c2b0a16299858325cf0b09db851256db3d976"
)


def replay_dev(dev, expected, model):
    rows = input_rows(dev)
    ranks = rank_dialogues(model, rows, collect_candidates(rows))
    predictions = predictions_at(ranks, THRESHOLD)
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


def report_errors(gold, predictions, candidates, score):
    by_id = {row["chat_id"]: row["target_price"] for row in predictions}
    by_vertical = defaultdict(Counter)
    for row in gold:
        chat_id, target = row["chat_id"], row["target"]
        price = by_id[chat_id]
        if target == NONE or price == target:
            continue
        counts = by_vertical[row["vertical"]]
        if not any(candidate.fragment == target
                   for candidate in candidates[chat_id]):
            counts["missing"] += 1
        elif price == NONE:
            counts["abstained"] += 1
        else:
            counts["wrong"] += 1

    summary = []
    for vertical in VERTICALS:
        counts = by_vertical[vertical]
        metrics = score["by_vertical"][vertical]
        if sum(counts.values()) + metrics["C"] != metrics["T"]:
            raise ValueError(f"Группы ошибок не покрывают T в {vertical}")
        summary.append((
            vertical, metrics["T"], metrics["C"], counts["missing"],
            counts["abstained"], counts["wrong"],
        ))
    print_table((
        "Vertical", "T", "C", "Эталона нет среди кандидатов",
        "Эталон есть, ответ NONE", "Эталон есть, выбрана другая цена",
    ), summary)


def main():
    start = perf_counter()
    output = Path("outputs")
    split = Path("splits/v1")
    snapshot = Path("weights/context_v1.json")
    train = read_dialogues("data/train.csv", labeled=True)
    rest = read_dev(split / "rest_ids.csv", train)
    dev = read_dev(split / "dev_ids.csv", train)
    check_split(rest, dev, set(), set())
    fit, calibration, _ = make_split(rest, [])
    saved_calibration = read_dev(output / "context_calibration_ids.csv", rest)
    if (len(fit), len(calibration), len(dev)) != (12712, 3175, 3973):
        raise ValueError("Размеры исходного разбиения расходятся")
    if {r["chat_id"] for r in calibration} != {
        r["chat_id"] for r in saved_calibration
    }:
        raise ValueError("Калибровочные ID исходного эксперимента расходятся")
    settings = {
        "version": FIT_VERSION,
        "threshold": THRESHOLD,
        "context_chars": CONTEXT_CHARS,
        "ngram_lengths": list(NGRAM_LENGTHS),
        "min_df": MIN_DF,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "model_seed": MODEL_SEED,
        "fit_ids_in_order": [row["chat_id"] for row in fit],
    }
    expected = read_predictions(output / "dev_context.csv")
    if snapshot.exists():
        model = load_snapshot(snapshot, settings)
        print(f"Загружен снимок {snapshot}", flush=True)
        replay_dev(dev, expected, model)
    else:
        fit_start = perf_counter()
        model = fit_model(fit, collect_candidates(fit))
        print(f"Восстановление обучения: {perf_counter() - fit_start:.3f} с.")
        replay_dev(dev, expected, model)
        save_snapshot(snapshot, model, settings)
        model = load_snapshot(snapshot, settings)
        replay_dev(dev, expected, model)
        print(f"Снимок сохранён и проверен: {snapshot}", flush=True)

    # Официальный val открывается только после успешной сверки dev.
    val_start = perf_counter()
    gold = read_dialogues("data/val.csv", labeled=True)
    if len(gold) != 3621:
        raise ValueError(f"Размер официального val расходится: {len(gold)}")
    rows = input_rows(gold)
    candidates = collect_candidates(rows)
    ranks = rank_dialogues(model, rows, candidates)
    predictions = predictions_at(ranks, THRESHOLD)

    baseline = read_predictions(output / "val_vertical.csv")
    before = evaluate(gold, baseline)
    if abs(before["macro_f1"] - 0.519734) > 0.000001:
        raise ValueError("Макро-F1 сохранённой комбинации на val расходится")
    after = score_from_csv(output / "val_context.csv", gold, predictions)
    print_metrics("Val, сохранённая комбинация правил", before)
    print_metrics("Val, зафиксированная контекстная модель", after)
    report_changes(gold, baseline, predictions, before, after)
    report_errors(gold, predictions, candidates, after)
    delta = after["macro_f1"] - before["macro_f1"]
    print(f"Изменение макро-F1: {delta:+.9f}")
    print(f"Контрольный этап: {perf_counter() - val_start:.3f} с.")
    print(f"Полный запуск: {perf_counter() - start:.3f} с.")


if __name__ == "__main__":
    main()
