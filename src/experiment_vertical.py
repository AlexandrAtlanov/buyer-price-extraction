"""Сравнить фиксированные правила по вертикалям без обращения к val."""

import csv
import random
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
from time import perf_counter

from src.audit import print_table
from src.baseline import filter_by_preposition, find_candidates, select_price
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions
from src.dev_split import DEV_FRACTION, SEED, check_split, make_split, read_dev
from src.experiment import print_metrics, score_from_csv
from src.metrics import evaluate


FILTERED = {"Goods", "Services"}
# Размеры страт dev + остаток из результатов первого запуска.
STRATUM_SIZES = {
    ("Goods", False): 3053, ("Goods", True): 1921,
    ("Transport", False): 3028, ("Transport", True): 2955,
    ("Realty", False): 3215, ("Realty", True): 1339,
    ("Services", False): 3790, ("Services", True): 559,
}


def index(predictions):
    return {row["chat_id"]: row["target_price"] for row in predictions}


def choose_by_vertical(rows, baseline, filtered):
    original = index(baseline)
    strict = index(filtered)
    predictions = []
    for row in rows:
        chat_id = row["chat_id"]
        source = strict if row["vertical"] in FILTERED else original
        price = source[chat_id]
        predictions.append({"chat_id": chat_id, "target_price": price})
    return predictions


def changes(rows, baseline, combined):
    original = index(baseline)
    routed = index(combined)
    counts = defaultdict(Counter)
    for row in rows:
        chat_id = row["chat_id"]
        vertical, target = row["vertical"], row["target"]
        before, after = original[chat_id], routed[chat_id]
        if vertical not in FILTERED and before != after:
            raise ValueError(f"Ответ изменился при том же правиле: {chat_id}")
        if target == NONE:
            counts[vertical]["false_before"] += before != NONE
            counts[vertical]["false_after"] += after != NONE
        else:
            counts[vertical]["gained"] += before != target and after == target
            counts[vertical]["lost"] += before == target and after != target
    return counts


def possible_exclusions(clean, dev):
    """Восстановить все варианты двух исключений по рангам сохранённого dev."""
    strata = defaultdict(list)
    dev_ids = {row["chat_id"] for row in dev}
    for row in clean:
        strata[row["vertical"], row["target"] != NONE].append(row["chat_id"])

    rng = random.Random(SEED)
    alternatives = []
    for key, size in sorted(STRATUM_SIZES.items()):
        ids = sorted(strata[key])
        ranks = list(range(size))
        rng.shuffle(ranks)
        dev_ranks = sorted(ranks[:round(size * DEV_FRACTION)])
        raw_ranks = [i for i, chat_id in enumerate(ids) if chat_id in dev_ids]
        if len(dev_ranks) != len(raw_ranks):
            raise ValueError(f"Число записей dev расходится в страте {key}")
        # Удаление строк сдвигает только ранги. Два якоря dev фиксируют
        # число удалений между ними, но не конкретные ID внутри интервала.
        prev_raw = prev_rank = -1
        for raw, rank in zip(raw_ranks + [len(ids)], dev_ranks + [size]):
            missing = (raw - prev_raw) - (rank - prev_rank)
            gap = ids[prev_raw + 1:raw]
            if not 0 <= missing <= len(gap):
                raise ValueError(f"Состав dev несовместим со стратой {key}")
            if missing:
                alternatives.append(tuple(combinations(gap, missing)))
            prev_raw, prev_rank = raw, rank
    return [
        tuple(chat_id for gap in option for chat_id in gap)
        for option in product(*alternatives)
    ]


def predict_rest(rows):
    original, combined = [], []
    for row in rows:
        candidates = list(find_candidates(row["payload"]))
        before = select_price(candidates)
        after = before
        if row["vertical"] in FILTERED:
            after = select_price(filter_by_preposition(candidates))
        original.append({"chat_id": row["chat_id"], "target_price": before})
        combined.append({"chat_id": row["chat_id"], "target_price": after})
    return original, combined


def check_rest_scenarios(path, rows, baseline, combined, exclusions):
    results = []
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow((
            "scenario", "excluded_id_1", "excluded_id_2", "vertical",
            "P_before", "T_before", "C_before", "F1_before",
            "P_after", "T_after", "C_after", "F1_after",
        ))
        for number, pair in enumerate(exclusions, start=1):
            omitted = set(pair)
            rest = [row for row in rows if row["chat_id"] not in omitted]
            if len(rest) != 15887 or len(omitted) != 2:
                raise ValueError(f"Неверный размер остатка: вариант {number}")
            scores = []
            for predictions in (baseline, combined):
                selected = [row for row in predictions
                            if row["chat_id"] not in omitted]
                scores.append(evaluate(rest, selected))
            results.append(scores)
            for vertical in VERTICALS:
                values = [score["by_vertical"][vertical] for score in scores]
                metrics = [v[k] for v in values for k in ("P", "T", "C", "f1")]
                writer.writerow((number, *pair, vertical, *metrics))
            writer.writerow((
                number, *pair, "macro", "", "", "", scores[0]["macro_f1"],
                "", "", "", scores[1]["macro_f1"],
            ))
    return results


def range_text(values):
    low, high = min(values), max(values)
    if isinstance(low, float):
        return f"{low:.6f}" if low == high else f"{low:.6f}–{high:.6f}"
    return str(low) if low == high else f"{low}–{high}"


def print_ranges(results):
    rows = []
    for vertical in VERTICALS:
        metrics = []
        for side in (0, 1):
            values = [case[side]["by_vertical"][vertical] for case in results]
            for key in ("P", "T", "C", "f1"):
                metrics.append(range_text([value[key] for value in values]))
        rows.append((vertical, *metrics))
    print_table(("Vertical", "P до", "T до", "C до", "F1 до",
                 "P после", "T после", "C после", "F1 после"), rows)
    for side in (0, 1):
        print(f"Макро-F1 {('до', 'после')[side]} = "
              f"{range_text([case[side]['macro_f1'] for case in results])}")
    deltas = [case[1]["macro_f1"] - case[0]["macro_f1"] for case in results]
    if max(deltas) - min(deltas) > 1e-12:
        raise ValueError("Изменение макро-F1 зависит от исключённых ID")
    print(f"Изменение макро-F1 во всех вариантах = {deltas[0]:+.9f}")


def print_changes(rows, baseline, combined):
    counts = changes(rows, baseline, combined)
    print_table(("Vertical", "Цена при NONE до", "Цена при NONE после",
                 "Приобретено точных", "Потеряно точных"), [
        (vertical, *(counts[vertical][key] for key in (
            "false_before", "false_after", "gained", "lost"
        ))) for vertical in sorted(FILTERED)
    ])
    print("Transport и Realty: ответы совпадают посимвольно по каждому ID.")


def main():
    start = perf_counter()
    output = Path("outputs")
    train = read_dialogues("data/train.csv", labeled=True)
    dev = read_dev(output / "dev_ids.csv", train)
    baseline = read_predictions(output / "dev_baseline.csv")
    filtered = read_predictions(output / "dev_prepositions.csv")
    base_score = evaluate(dev, baseline)
    evaluate(dev, filtered)
    combined = choose_by_vertical(dev, baseline, filtered)
    dev_score = score_from_csv(output / "dev_vertical.csv", dev, combined)
    if len(dev) != 3973 or abs(dev_score["macro_f1"] - 0.497126) > 0.000001:
        raise ValueError("Состав или расчёт на фиксированном dev расходится")
    print_metrics("Dev, исходный максимум", base_score)
    print_metrics("Dev, выбор по вертикали", dev_score)
    dev_delta = dev_score["macro_f1"] - base_score["macro_f1"]
    print(f"Изменение макро-F1 dev = {dev_delta:+.9f}")
    print_changes(dev, baseline, combined)

    # Пустой второй аргумент позволяет применить прежнюю очистку train.
    # Разбиение, получившееся без двух исключений, здесь не используется.
    first, second, _ = make_split(train, [])
    clean = first + second
    exclusions = possible_exclusions(clean, dev)
    dev_ids = {row["chat_id"] for row in dev}
    possible_rest = [row for row in clean if row["chat_id"] not in dev_ids]
    check_split(possible_rest, dev, set(), set())
    vertical_by_id = {row["chat_id"]: row["vertical"] for row in possible_rest}
    excluded = {chat_id for pair in exclusions for chat_id in pair}
    if {vertical_by_id[chat_id] for chat_id in excluded} != {"Transport"}:
        raise ValueError("Неоднозначные исключения за пределами Transport")

    before, after = predict_rest(possible_rest)
    score_from_csv(
        output / "rest_possible_baseline.csv", possible_rest, before
    )
    score_from_csv(output / "rest_possible_vertical.csv", possible_rest, after)
    results = check_rest_scenarios(
        output / "rest_vertical_scenarios.csv", possible_rest, before, after,
        exclusions,
    )
    print(f"\nДопустимых остатков: {len(results)}, в каждом 15 887 строк.")
    print("Пересечений с dev по ID и последовательностям реплик нет.")
    print_ranges(results)
    print_changes(possible_rest, before, after)
    print(f"Полный запуск: {perf_counter() - start:.3f} с.")


if __name__ == "__main__":
    main()
