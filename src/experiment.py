"""Сравнение CPU-бейзлайна и контроля NONE на фиксированном dev."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from src.audit import print_table
from src.baseline import find_candidates, select_price
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions
from src.dev_split import DEV_FRACTION, SEED, make_split, save_dev_ids
from src.metrics import evaluate


def error_group(target, price, candidates):
    if price == target:
        return None
    if target == NONE:
        return "false_price"
    if any(candidate.fragment == target for candidate in candidates):
        return "wrong_choice"
    return "missing_candidate"


def baseline_predictions(dev):
    predictions = []
    errors = defaultdict(Counter)
    for row in dev:
        candidates = list(find_candidates(row["payload"]))
        price = select_price(candidates)
        predictions.append({"chat_id": row["chat_id"], "target_price": price})
        group = error_group(row["target"], price, candidates)
        if group is not None:
            errors[row["vertical"]][group] += 1
    return predictions, errors


def score_from_csv(path, dev, predictions):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("chat_id", "target_price"))
        writer.writeheader()
        writer.writerows(predictions)
    read_back = read_predictions(path)
    if read_back != predictions:
        raise ValueError(f"Данные изменились после записи CSV в {path}")
    return evaluate(dev, read_back)


def print_metrics(label, result):
    print(f"\n{label}")
    rows = []
    for vertical, counts in result["by_vertical"].items():
        f1 = counts["f1"]
        score = f"{f1:.6f}" if f1 is not None else "не определён"
        rows.append((vertical, counts["size"], counts["P"], counts["T"],
                     counts["C"], score))
    print_table(("Vertical", "Диалоги", "P", "T", "C", "F1"), rows)
    macro = result["macro_f1"]
    score = f"{macro:.6f}" if macro is not None else "не определён"
    print(f"Макро-F1 = {score}")


def main():
    start = perf_counter()
    train = read_dialogues("data/train.csv", labeled=True)
    val = read_dialogues("data/val.csv", labeled=True)
    rest, dev, stats = make_split(train, val)
    output = Path("outputs")
    output.mkdir(exist_ok=True)
    save_dev_ids(output / "dev_ids.csv", dev)

    print(f"Dev seed={SEED}, доля в каждой страте {DEV_FRACTION:.0%}")
    print(f"Train: {len(train)}, после отбора: {len(rest) + len(dev)}.")
    print(f"Конфликт target: {stats['conflict_groups']} групп, "
          f"{stats['conflict_rows']} строк.")
    print(f"Совпадения с val: {stats['overlap_groups']} групп, "
          f"{stats['overlap_rows']} строк.")
    print(f"Схлопнуто повторных строк: {stats['duplicate_rows']}, "
          f"групп с разными вертикалями: {stats['mixed_vertical_groups']}.")
    print(f"Исключено строк с неоднозначным ID: {stats['ambiguous_rows']}.")
    print("Пересечений по ID и последовательностям между частями и с val нет.")
    strata_rest = Counter(
        (row["vertical"], row["target"] != NONE) for row in rest
    )
    strata_dev = Counter(
        (row["vertical"], row["target"] != NONE) for row in dev
    )
    print_table(("Vertical", "Остаток NONE", "Остаток с ценой", "Dev NONE",
                 "Dev с ценой"), [
        (vertical, strata_rest[vertical, False], strata_rest[vertical, True],
         strata_dev[vertical, False], strata_dev[vertical, True])
        for vertical in VERTICALS
    ])

    control = [
        {"chat_id": row["chat_id"], "target_price": NONE} for row in dev
    ]
    control_score = score_from_csv(output / "dev_none.csv", dev, control)
    baseline_start = perf_counter()
    predictions, errors = baseline_predictions(dev)
    baseline_seconds = perf_counter() - baseline_start
    baseline_score = score_from_csv(
        output / "dev_baseline.csv", dev, predictions
    )
    print_metrics("Контроль NONE", control_score)
    print_metrics("Максимум у покупателя", baseline_score)

    error_rows = []
    for vertical in VERTICALS:
        counts = baseline_score["by_vertical"][vertical]
        misses = errors[vertical]["missing_candidate"]
        wrong = errors[vertical]["wrong_choice"]
        total = counts["C"] + misses + wrong
        if total != counts["T"]:
            raise ValueError(f"Группы ошибок не покрывают T в {vertical}")
        false_price = errors[vertical]["false_price"]
        error_rows.append((vertical, misses, wrong, false_price, total))
    print_table(("Vertical", "Эталона нет", "Выбран другой", "Цена при NONE",
                 "C + нет + другой = T"), error_rows)
    print(f"Правило с диагностикой: {baseline_seconds:.3f} с, "
          f"полный запуск: {perf_counter() - start:.3f} с.")


if __name__ == "__main__":
    main()
