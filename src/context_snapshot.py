"""Сохранение обученных весов, словаря и параметров контекстной модели."""

import json

from src.context_model import CharTfidf, ContextLogisticRegression


def save_snapshot(path, model, settings):
    state = {
        "settings": settings,
        "vectorizer": vars(model.vectorizer),
        "weights": model.weights,
        "intercept": model.intercept,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(state, file, ensure_ascii=False, separators=(",", ":"))


def load_snapshot(path, settings, *, vectorizer_class=CharTfidf):
    with path.open(encoding="utf-8") as file:
        state = json.load(file)
    if state["settings"] != settings:
        raise ValueError(f"Конфигурация снимка расходится: {path}")
    # Объекты уже обучены, поэтому инициализаторы подгонки здесь не нужны.
    vectorizer = vectorizer_class.__new__(vectorizer_class)
    vars(vectorizer).update(state["vectorizer"])
    model = ContextLogisticRegression.__new__(ContextLogisticRegression)
    model.vectorizer = vectorizer
    model.weights = state["weights"]
    model.intercept = state["intercept"]
    if len(model.weights) != vectorizer.size:
        raise ValueError(f"Число весов не совпало со словарём: {path}")
    return model
