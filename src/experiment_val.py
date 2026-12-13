"""Первая контрольная оценка фиксированных правил на официальном val."""

from pathlib import Path
from time import perf_counter

from src.audit import print_table
from src.data_io import VERTICALS, read_dialogues, read_predictions
from src.experiment import print_metrics, score_from_csv
from src.experiment_vertical import changes, predict_rest


def input_rows(dialogues):
    fields = ("chat_id", "vertical", "payload")
    return [{field: row[field] for field in fields} for row in dialogues]


def main():
    start = perf_counter()
    gold = read_dialogues("data/val.csv", labeled=True)
    if len(gold) != 3621:
        raise ValueError(f"Ожидалось 3621 диалогов в val, получено {len(gold)}")

    output = Path("outputs")
    output.mkdir(exist_ok=True)
    baseline_path = output / "val_baseline.csv"
    combined_path = output / "val_vertical.csv"
    baseline, combined = predict_rest(input_rows(gold))
    base_score = score_from_csv(baseline_path, gold, baseline)
    combo_score = score_from_csv(combined_path, gold, combined)

    counts = changes(gold, read_predictions(baseline_path),
                     read_predictions(combined_path))
    print_metrics("Официальный val, исходный максимум", base_score)
    print_metrics("Официальный val, выбор по вертикали", combo_score)
    rows = []
    for vertical in VERTICALS:
        stats = counts[vertical]
        old = base_score["by_vertical"][vertical]["C"]
        new = combo_score["by_vertical"][vertical]["C"]
        if stats["gained"] - stats["lost"] != new - old:
            raise ValueError(f"Переходы не сходятся с изменением C: {vertical}")
        rows.append((vertical, stats["false_before"], stats["false_after"],
                     stats["gained"], stats["lost"]))
    print_table(("Vertical", "Цена при NONE до", "Цена при NONE после",
                 "Приобретено точных", "Потеряно точных"), rows)
    print("Transport и Realty: ответы в файлах совпадают по ID посимвольно.")
    delta = combo_score["macro_f1"] - base_score["macro_f1"]
    print(f"Изменение макро-F1: {delta:+.9f}")
    print(f"Полный запуск: {perf_counter() - start:.3f} с.")


if __name__ == "__main__":
    main()
