"""Восстановить и зафиксировать исходное разбиение train."""

import csv
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

from src.data_io import read_dialogues, signature
from src.dev_split import make_split, read_dev, save_dev_ids
from src.experiment_val import input_rows


def find_overlaps(train, val):
    val_by_dialogue = defaultdict(list)
    for row in val:
        val_by_dialogue[signature(row)].append(row["chat_id"])
    return [
        (number, row["chat_id"], val_by_dialogue[dialogue])
        for number, row in enumerate(train, start=1)
        if (dialogue := signature(row)) in val_by_dialogue
    ]


def save_exclusions(path, excluded):
    rows = [["train_record", "chat_id", "reason"]]
    rows.extend([str(number), chat_id, reason]
                for number, chat_id, reason in sorted(excluded))
    if not path.exists():
        with path.open("x", encoding="utf-8", newline="") as file:
            csv.writer(file).writerows(rows)
    with path.open(encoding="utf-8", newline="") as file:
        if list(csv.reader(file)) != rows:
            raise ValueError(f"Состав исключений изменился в {path}")


def save_checksums(path, files):
    lines = []
    for source in files:
        with source.open("rb") as file:
            lines.append(f"{file_digest(file, 'sha256').hexdigest()}  {source}\n")
    content = "".join(lines)
    if not path.exists():
        with path.open("x", encoding="utf-8") as file:
            file.write(content)
    if path.read_text(encoding="utf-8") != content:
        raise ValueError(f"Контрольные суммы изменились в {path}")


def show_previous_result(path, pair):
    if not path.exists():
        return
    with path.open(encoding="utf-8", newline="") as file:
        matched = [row for row in csv.DictReader(file)
                   if row["vertical"] == "macro"
                   and {row["excluded_id_1"], row["excluded_id_2"]} == pair]
    if len(matched) != 1:
        raise ValueError("Пара исключений не совпала с одним прошлым сценарием")
    result = matched[0]
    print(f"Прошлый сценарий {result['scenario']}, макро-F1 остатка "
          f"{float(result['F1_before']):.9f} → {float(result['F1_after']):.9f}")


def main():
    start = perf_counter()
    sources = [Path("data") / name for name in ("train.csv", "val.csv", "test.csv")]
    train = read_dialogues(sources[0], labeled=True)
    val = input_rows(read_dialogues(sources[1], labeled=True))
    overlaps = find_overlaps(input_rows(train), val)
    pair = {chat_id for _, chat_id, _ in overlaps}
    if len(overlaps) != 2 or len(pair) != 2 or any(
        len(val_ids) != 1 for _, _, val_ids in overlaps
    ):
        raise ValueError("Два исключения v1 не восстановились однозначно")

    excluded = []
    rest, dev, _ = make_split(train, val, excluded=excluded)
    if (len(dev), len(rest), len(excluded)) != (3973, 15887, 16):
        raise ValueError("Размеры исходного разбиения не воспроизвелись")
    exact_exclusions = {(n, i) for n, i, reason in excluded
                        if reason == "val_dialogue"}
    if exact_exclusions != {(n, i) for n, i, _ in overlaps}:
        raise ValueError("Исключения при разбиении расходятся с совпадениями val")

    folder = Path("splits/v1")
    original_dev = Path("outputs/dev_ids.csv")
    if not original_dev.exists():
        original_dev = folder / "dev_ids.csv"
    expected = read_dev(original_dev, train)
    if {r["chat_id"] for r in dev} != {r["chat_id"] for r in expected}:
        raise ValueError(f"Dev не совпал с {original_dev}")
    show_previous_result(Path("outputs/rest_vertical_scenarios.csv"), pair)

    folder.mkdir(parents=True, exist_ok=True)
    dev_path, rest_path = folder / "dev_ids.csv", folder / "rest_ids.csv"
    exclusions_path = folder / "excluded.csv"
    save_dev_ids(dev_path, dev)
    save_dev_ids(rest_path, rest)
    save_exclusions(exclusions_path, excluded)
    save_checksums(folder / "checksums.sha256",
                   [*sources, dev_path, rest_path, exclusions_path])

    for _, train_id, val_ids in overlaps:
        print(f"Точное совпадение реплик: train {train_id}, val {val_ids[0]}")
    print(f"Dev: {len(dev)}, остаток: {len(rest)}, исключений: {len(excluded)}")
    print("Число исключённых строк по причинам:",
          dict(Counter(reason for _, _, reason in excluded)))
    print(f"Состав dev совпал с {original_dev}.")
    print(f"Восстановление: {perf_counter() - start:.3f} с.")


if __name__ == "__main__":
    main()
