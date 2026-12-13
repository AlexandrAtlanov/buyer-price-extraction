"""Чтение исходных строк CSV и ответов Stepik."""

import csv
import json
from pathlib import Path


VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


def signature(dialogue):
    """Точная последовательность ролей и текстов для сравнения диалогов."""
    return tuple((msg["side"], msg["text"]) for msg in dialogue["payload"])


def _read_rows(path, columns):
    with Path(path).open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        header = reader.fieldnames or []
        if len(header) != len(columns) or set(header) != set(columns):
            raise ValueError(f"{path}: ожидаются колонки {', '.join(columns)}")

        for row in reader:
            location = f"{path}:{reader.line_num}"
            if None in row or None in row.values():
                raise ValueError(f"{location}: неверное число полей")
            for column in columns:
                if not row[column].strip():
                    raise ValueError(f"{location}: пустое поле {column}")
            yield location, row


def read_predictions(path):
    """Вернуть строки chat_id и target_price в исходном виде."""
    return [row for _, row in _read_rows(path, ("chat_id", "target_price"))]


def read_dialogues(path, *, labeled):
    """Прочитать диалоги, сохранив ID, текст и порядок сообщений."""
    columns = ("chat_id", "vertical", "payload")
    if labeled:
        columns += ("target",)

    dialogues = []
    for location, row in _read_rows(path, columns):
        vertical = row["vertical"]
        if vertical not in VERTICALS:
            raise ValueError(f"{location}: неизвестная vertical {vertical!r}")
        try:
            messages = json.loads(row["payload"])
        except json.JSONDecodeError as error:
            raise ValueError(f"{location}: неверный JSON: {error}") from error
        if not isinstance(messages, list):
            raise ValueError(f"{location}: payload должен быть массивом")
        for number, message in enumerate(messages, start=1):
            position = f"{location}, сообщение {number}"
            if not isinstance(message, dict):
                raise ValueError(f"{position}: ожидается объект")
            if not isinstance(message.get("side"), bool):
                raise ValueError(f"{position}: side должен быть boolean")
            if not isinstance(message.get("text"), str):
                raise ValueError(f"{position}: text должен быть строкой")
        row["payload"] = messages
        dialogues.append(row)
    return dialogues
