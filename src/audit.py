"""Первичный аудит train, val и test из корня проекта."""

from collections import Counter
from itertools import combinations
from pathlib import Path

from src.data_io import NONE, VERTICALS, read_dialogues, signature


EXPECTED_SIZES = {"train": 19_876, "val": 3_621, "test": 3_349}


def print_table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")


def share(count, total):
    return f"{count} ({count / total:.2%})" if total else "0 (—)"


def repeated_keys(counts):
    return sum(count > 1 for count in counts.values())


def target_location(row):
    target = row["target"]
    messages = row["payload"]
    if any(not msg["side"] and target in msg["text"] for msg in messages):
        return "buyer"
    if any(msg["side"] and target in msg["text"] for msg in messages):
        return "seller_only"
    return "nowhere"


def main():
    splits = {
        split: read_dialogues(
            Path("data") / f"{split}.csv", labeled=split != "test"
        )
        for split in EXPECTED_SIZES
    }
    id_counts = {}
    dialogue_counts = {}
    integrity = []
    distribution = []
    coverage = []
    for split, rows in splits.items():
        ids = Counter(row["chat_id"] for row in rows)
        dialogues = Counter(signature(row) for row in rows)
        id_counts[split] = ids
        dialogue_counts[split] = dialogues
        blank_messages = sum(
            not msg["text"].strip() for row in rows for msg in row["payload"]
        )
        integrity.append((
            split, EXPECTED_SIZES[split], len(rows),
            sum(row["chat_id"].startswith("0") for row in rows),
            sum(not row["payload"] for row in rows), blank_messages,
            repeated_keys(ids), len(rows) - len(ids),
            repeated_keys(dialogues), len(rows) - len(dialogues),
        ))

        for vertical in VERTICALS:
            group = [row for row in rows if row["vertical"] == vertical]
            if split == "test":
                distribution.append((split, vertical, len(group), "—", "—"))
                continue

            positive = [row for row in group if row["target"] != NONE]
            none_count = len(group) - len(positive)
            distribution.append((
                split, vertical, len(group), len(positive),
                share(none_count, len(group)),
            ))
            if split == "train":
                locations = Counter(target_location(row) for row in positive)
                coverage.append((
                    vertical, len(positive),
                    share(locations["buyer"], len(positive)),
                    share(locations["seller_only"], len(positive)),
                    share(locations["nowhere"], len(positive)),
                    sum(locations.values()),
                ))

    print("Проверены схема CSV, обязательные поля, UTF-8, JSON и text/side.")
    print("\n### Целостность выборок\n")
    print_table((
        "Split", "Строк по условию", "Строк прочитано", "ID на 0",
        "Пустые payload []",
        "Пустые или пробельные text", "Повторные ID", "Лишние строки по ID",
        "Повторные диалоги", "Лишние строки по диалогу",
    ), integrity)

    print("\n### Пересечения выборок\n")
    print_table(("Пара", "Общие ID", "Общие диалоги"), [
        (
            f"{left} / {right}",
            len(id_counts[left].keys() & id_counts[right].keys()),
            len(dialogue_counts[left].keys() & dialogue_counts[right].keys()),
        )
        for left, right in combinations(splits, 2)
    ])

    print("\n### Распределение по вертикалям\n")
    print_table(
        ("Split", "Vertical", "Диалоги", "С ценой", "NONE"), distribution
    )

    print("\n### Дословные вхождения положительных target в train\n")
    print_table((
        "Vertical", "Положительных", "У покупателя", "Только у продавца",
        "Нигде", "Сумма трёх групп",
    ), coverage)


if __name__ == "__main__":
    main()
