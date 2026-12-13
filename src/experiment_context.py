"""Сравнить контекстную логистическую регрессию с правилами на dev v1."""

from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from src.audit import print_table
from src.baseline import find_candidates
from src.context_model import ContextLogisticRegression, features
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions
from src.dev_split import check_split, make_split, read_dev, save_dev_ids
from src.experiment import print_metrics, score_from_csv
from src.metrics import evaluate


THRESHOLDS = tuple(value / 100 for value in range(5, 96, 5))


def collect_candidates(dialogues):
    return {row["chat_id"]: list(find_candidates(row["payload"]))
            for row in dialogues}


def report_coverage(name, rows, candidates):
    positive = [row for row in rows if row["target"] != NONE]
    covered = sum(any(c.fragment == row["target"]
                      for c in candidates[row["chat_id"]]) for row in positive)
    print(f"{name}: покрыто {covered}/{len(positive)}, "
          f"без точного кандидата {len(positive) - covered}.")
    return covered, len(positive)


def fit_model(rows, candidates):
    examples, labels = [], []
    for row in rows:
        group = candidates[row["chat_id"]]
        examples.extend(features(row["vertical"], group))
        target = row["target"]
        labels.extend(
            int(target != NONE and c.fragment == target) for c in group
        )
    print(f"Кандидаты fit: {len(labels)}, положительные: {sum(labels)}.")
    return ContextLogisticRegression(examples, labels)


def rank_dialogues(model, rows, candidates):
    return {
        row["chat_id"]: model.rank(row["vertical"], candidates[row["chat_id"]])
        for row in rows
    }


def predictions_at(ranks, threshold):
    return [{"chat_id": chat_id,
             "target_price": fragment if probability >= threshold else NONE}
            for chat_id, (fragment, probability) in ranks.items()]


def choose_threshold(calibration, ranks):
    results = []
    for threshold in THRESHOLDS:
        score = evaluate(calibration, predictions_at(ranks, threshold))
        results.append((score["macro_f1"], threshold))
    return max(results)


def report_changes(rows, baseline, predictions, before, after):
    old = {row["chat_id"]: row["target_price"] for row in baseline}
    new = {row["chat_id"]: row["target_price"] for row in predictions}
    counts = defaultdict(Counter)
    for row in rows:
        chat_id, target = row["chat_id"], row["target"]
        count = counts[row["vertical"]]
        previous, current = old[chat_id], new[chat_id]
        if target == NONE:
            count["false_before"] += previous != NONE
            count["false_after"] += current != NONE
        else:
            count["gained"] += previous != target and current == target
            count["lost"] += previous == target and current != target

    summary = []
    total = Counter()
    for vertical in VERTICALS:
        count = counts[vertical]
        total.update(count)
        baseline_counts = before["by_vertical"][vertical]
        model_counts = after["by_vertical"][vertical]
        delta_c = model_counts["C"] - baseline_counts["C"]
        if count["gained"] - count["lost"] != delta_c:
            raise ValueError(f"Переходы расходятся с изменением C: {vertical}")
        delta_f1 = model_counts["f1"] - baseline_counts["f1"]
        summary.append((
            vertical, count["false_before"], count["false_after"],
            count["gained"], count["lost"], delta_c, f"{delta_f1:+.6f}",
        ))
    summary.append(("Всего", total["false_before"], total["false_after"],
                    total["gained"], total["lost"],
                    total["gained"] - total["lost"], "—"))
    print_table((
        "Vertical", "Цена при NONE до", "Цена при NONE после",
        "Приобретено точных", "Потеряно точных", "ΔC", "ΔF1",
    ), summary)
    return {vertical: dict(counts[vertical]) for vertical in VERTICALS}


def main():
    start = perf_counter()
    split = Path("splits/v1")
    output = Path("outputs")
    output.mkdir(exist_ok=True)
    all_train = read_dialogues("data/train.csv", labeled=True)
    rest = read_dev(split / "rest_ids.csv", all_train)
    dev = read_dev(split / "dev_ids.csv", all_train)
    if (len(rest), len(dev)) != (15887, 3973):
        raise ValueError("Размеры замороженного разбиения v1 расходятся")
    check_split(rest, dev, set(), set())
    fit, calibration, _ = make_split(rest, [])
    save_dev_ids(output / "context_calibration_ids.csv", calibration)
    print(f"Fit: {len(fit)}, калибровка: {len(calibration)}, dev: {len(dev)}.",
          flush=True)

    dev_candidates = collect_candidates(dev)
    if report_coverage("Dev", dev, dev_candidates) != (1056, 1355):
        raise ValueError("Покрытие кандидатов на dev изменилось")
    fit_candidates = collect_candidates(fit)
    calibration_candidates = collect_candidates(calibration)
    report_coverage("Fit", fit, fit_candidates)
    report_coverage("Калибровка", calibration, calibration_candidates)

    fit_start = perf_counter()
    model = fit_model(fit, fit_candidates)
    fit_seconds = perf_counter() - fit_start
    ranks = rank_dialogues(model, calibration, calibration_candidates)
    calibration_f1, threshold = choose_threshold(calibration, ranks)
    print(f"Порог зафиксирован: {threshold:.2f}, макро-F1 калибровки: "
          f"{calibration_f1:.6f}.", flush=True)
    print(f"Символьных признаков: {len(model.vectorizer.terms)}.")

    baseline = read_predictions(output / "dev_vertical.csv")
    before = evaluate(dev, baseline)
    if abs(before["macro_f1"] - 0.497126) > 0.000001:
        raise ValueError("Макро-F1 сохранённой комбинации расходится")
    ranks = rank_dialogues(model, dev, dev_candidates)
    predictions = predictions_at(ranks, threshold)
    after = score_from_csv(output / "dev_context.csv", dev, predictions)
    print_metrics("Dev, комбинация правил", before)
    print_metrics("Dev, контекстная логистическая регрессия", after)
    report_changes(dev, baseline, predictions, before, after)
    print(f"Изменение макро-F1: {after['macro_f1'] - before['macro_f1']:+.9f}")
    elapsed = perf_counter() - start
    print(f"Обучение: {fit_seconds:.3f} с, всего: {elapsed:.3f} с.")


if __name__ == "__main__":
    main()
