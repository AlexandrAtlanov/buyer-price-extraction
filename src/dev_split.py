"""Фиксированная стратифицированная выборка для отладки на train."""

import csv
import random
from collections import Counter, defaultdict

from src.data_io import NONE, signature


SEED = 42
DEV_FRACTION = 0.20


def make_split(train, val, *, excluded=None):
    """Разбить train и при необходимости записать исключённые строки."""
    val_ids = {row["chat_id"] for row in val}
    val_dialogues = {signature(row) for row in val}
    by_dialogue = defaultdict(list)
    dialogues_by_id = defaultdict(set)
    for record, row in enumerate(train, start=1):
        dialogue = signature(row)
        by_dialogue[dialogue].append((record, row))
        dialogues_by_id[row["chat_id"]].add(dialogue)
    ambiguous_ids = {
        key for key, items in dialogues_by_id.items() if len(items) > 1
    }

    stats = Counter()
    strata = defaultdict(list)
    for dialogue, records in by_dialogue.items():
        rows = [row for _, row in records]
        ids = {row["chat_id"] for row in rows}
        if len({row["target"] for row in rows}) > 1:
            reason = "conflicting_target"
            stats["conflict_groups"] += 1
            stats["conflict_rows"] += len(rows)
        elif ids & ambiguous_ids:
            reason = "ambiguous_id"
            stats["ambiguous_rows"] += len(rows)
        elif dialogue in val_dialogues or ids & val_ids:
            reason = "val_dialogue" if dialogue in val_dialogues else "val_id"
            stats["overlap_groups"] += 1
            stats["overlap_rows"] += len(rows)
        else:
            kept, row = min(records, key=lambda item: item[1]["chat_id"])
            stats["duplicate_rows"] += len(rows) - 1
            verticals = {item["vertical"] for item in rows}
            stats["mixed_vertical_groups"] += len(verticals) > 1
            strata[row["vertical"], row["target"] != NONE].append(row)
            reason = "duplicate_dialogue"
            records = [(number, item) for number, item in records
                       if number != kept]
        if excluded is not None:
            excluded.extend((number, item["chat_id"], reason)
                            for number, item in records)

    rng = random.Random(SEED)
    rest, dev = [], []
    for stratum in sorted(strata):
        rows = sorted(strata[stratum], key=lambda row: row["chat_id"])
        rng.shuffle(rows)
        size = round(len(rows) * DEV_FRACTION)
        dev.extend(rows[:size])
        rest.extend(rows[size:])

    check_split(rest, dev, val_ids, val_dialogues)
    return rest, dev, stats


def check_split(rest, dev, val_ids, val_dialogues):
    rest_ids = {row["chat_id"] for row in rest}
    dev_ids = {row["chat_id"] for row in dev}
    rest_dialogues = {signature(row) for row in rest}
    dev_dialogues = {signature(row) for row in dev}
    for left, right, official in (
        (rest_ids, dev_ids, val_ids),
        (rest_dialogues, dev_dialogues, val_dialogues),
    ):
        if len(left) != len(rest) or len(right) != len(dev):
            raise ValueError("Повтор внутри внутренней выборки")
        if left & right or (left | right) & official:
            raise ValueError("Пересечение между внутренними частями или с val")


def save_dev_ids(path, dev, *, preserve_order=False):
    ids = [row["chat_id"] for row in dev]
    if not preserve_order:
        ids.sort()
    if not path.exists():
        with path.open("x", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["chat_id"])
            writer.writerows([chat_id] for chat_id in ids)
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))
    if rows != [["chat_id"]] + [[chat_id] for chat_id in ids]:
        raise ValueError(f"Изменился состав зафиксированного dev в {path}")


def read_dev(path, train):
    """Восстановить dev по сохранённым ID без повторного разбиения."""
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file, strict=True)
        if next(reader, None) != ["chat_id"]:
            raise ValueError(f"{path}: ожидается колонка chat_id")
        ids = []
        for fields in reader:
            if len(fields) != 1 or not fields[0].strip():
                raise ValueError(f"{path}:{reader.line_num}: ожидался один ID")
            ids.append(fields[0])
    wanted = set(ids)
    if not ids or len(wanted) != len(ids):
        raise ValueError(f"{path}: пустой список или повторяющиеся ID")

    by_id = {}
    for row in train:
        chat_id = row["chat_id"]
        if chat_id in wanted:
            first = by_id.setdefault(chat_id, row)
            if first is not row and (
                first["vertical"] != row["vertical"]
                or first["target"] != row["target"]
                or signature(first) != signature(row)
            ):
                raise ValueError(f"Конфликт train для dev ID {chat_id!r}")
    if wanted != by_id.keys():
        raise ValueError(f"Часть ID из {path} отсутствует в train")
    return [by_id[chat_id] for chat_id in ids]
