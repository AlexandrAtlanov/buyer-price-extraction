"""Чтение диалогов, запись и проверка ответов в CSV."""

import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"
ANSWER_COLUMNS = ("chat_id", "target_price")


def signature(dialogue):
    """Точная последовательность ролей и текстов для сравнения диалогов."""
    return tuple((msg["side"], msg["text"]) for msg in dialogue["payload"])


def _read_rows(path, columns, *, fixed_order=False):
    with Path(path).open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        header = reader.fieldnames or []
        if fixed_order and tuple(header) != columns:
            raise ValueError(f"Неверный заголовок: {path}")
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


def read_predictions(path: str | Path) -> list[dict[str, str]]:
    """Вернуть строки chat_id и target_price в исходном виде."""
    return [row for _, row in _read_rows(path, ANSWER_COLUMNS)]


def read_dialogues(path: str | Path, *, labeled: bool) -> list[dict]:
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


def payloads_by_id(rows) -> dict[str, list[dict]]:
    """Сопоставить ID и реплики. Отклонить повторяющиеся ID."""
    by_id = {}
    for row in rows:
        chat_id = row["chat_id"]
        if chat_id in by_id:
            raise ValueError(f"Повторный chat_id в диалогах: {chat_id!r}")
        by_id[chat_id] = row["payload"]
    return by_id


def verify_answer(path: Path, test, predictions) -> dict[str, int]:
    """Сверить CSV с прогнозами и исходными репликами покупателей."""
    by_id = payloads_by_id(test)
    read_back = [
        row for _, row in _read_rows(path, ANSWER_COLUMNS, fixed_order=True)
    ]
    ids = {row["chat_id"] for row in read_back}
    if len(read_back) != len(ids) or ids != by_id.keys():
        raise ValueError("ID ответов расходятся с ID входных диалогов")
    if read_back != predictions:
        raise ValueError("Содержимое CSV отличается от рассчитанных ответов")

    prices = commas = 0
    for row in read_back:
        chat_id, price = row["chat_id"], row["target_price"]
        if price == NONE:
            continue
        if not any(
            not msg["side"] and price in msg["text"] for msg in by_id[chat_id]
        ):
            raise ValueError(f"Цена отсутствует у покупателя: {chat_id}")
        prices += 1
        commas += "," in price
    return {
        "rows": len(read_back),
        "prices": prices,
        "none": len(read_back) - prices,
        "prices_with_commas": commas,
    }


def write_answer(path: Path, test, predictions) -> dict[str, int]:
    """Проверить существующие ответы или атомарно сохранить новый CSV."""
    if path.exists():
        return verify_answer(path, test, predictions)
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    )
    pending = Path(temporary.name)
    try:
        with temporary as file:
            writer = csv.DictWriter(file, fieldnames=ANSWER_COLUMNS)
            writer.writeheader()
            writer.writerows(predictions)
        stats = verify_answer(pending, test, predictions)
        try:
            # На Windows rename запрещает замену, на POSIX её разрешает.
            if os.name == "nt":
                pending.rename(path)
            else:
                path.hardlink_to(pending)
        except FileExistsError:
            return verify_answer(path, test, predictions)
        return stats
    finally:
        pending.unlink(missing_ok=True)
