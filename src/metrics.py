"""Макро-F1 Stepik по точному совпадению цены."""

from src.data_io import NONE, VERTICALS


def evaluate(gold_rows, prediction_rows):
    """Сопоставить строки по chat_id и посчитать метрику по вертикалям."""
    predictions = {}
    for row in prediction_rows:
        chat_id = row["chat_id"]
        price = row["target_price"]
        if chat_id in predictions:
            raise ValueError(f"Повторный chat_id в предсказаниях: {chat_id!r}")
        if not price.strip():
            raise ValueError(f"Пустое предсказание для chat_id {chat_id!r}")
        predictions[chat_id] = price

    by_vertical = {
        vertical: {"P": 0, "T": 0, "C": 0, "size": 0} for vertical in VERTICALS
    }
    gold_ids = set()
    for row in gold_rows:
        chat_id = row["chat_id"]
        if chat_id in gold_ids:
            raise ValueError(f"Повторный chat_id в эталоне: {chat_id!r}")
        gold_ids.add(chat_id)
        if chat_id not in predictions:
            raise ValueError(f"Нет предсказания для chat_id {chat_id!r}")

        counts = by_vertical[row["vertical"]]
        target = row["target"]
        prediction = predictions.pop(chat_id)
        counts["size"] += 1
        counts["P"] += prediction != NONE
        counts["T"] += target != NONE
        counts["C"] += prediction != NONE and prediction == target

    if predictions:
        extra_id = next(iter(predictions))
        raise ValueError(f"Лишний chat_id в предсказаниях: {extra_id!r}")

    scores = []
    for counts in by_vertical.values():
        denominator = counts["P"] + counts["T"]
        counts["f1"] = None
        if denominator:
            counts["f1"] = 2 * counts["C"] / denominator
            scores.append(counts["f1"])

    macro_f1 = None
    if len(scores) == len(VERTICALS):
        macro_f1 = sum(scores) / len(VERTICALS)
    return {"macro_f1": macro_f1, "by_vertical": by_vertical}
