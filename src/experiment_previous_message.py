"""Проверить вклад непосредственно предыдущего сообщения на CPU."""

import argparse
import json
from collections import Counter
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

from src.audit import print_table
from src.candidates_millions import find_million_candidates
from src.context_model import (
    CharTfidf, ContextLogisticRegression, features, fit_terms, transform_text,
)
from src.context_snapshot import load_snapshot, save_snapshot
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions
from src.dev_split import check_split, read_dev
from src.experiment import print_metrics, score_from_csv
from src.experiment_budget_reply import PREVIOUS_AUDIT_IDS
from src.experiment_context import (
    predictions_at, rank_dialogues, report_changes, report_coverage,
)
from src.experiment_context_val import FIT_VERSION, THRESHOLD
from src.experiment_retrained_context import (
    BASE_SNAPSHOT, NEW_SNAPSHOT as CONTROL_SNAPSHOT, OUTPUT, SPLIT,
    expanded_candidates,
)
from src.experiment_retrained_threshold import (
    GRID, RECEIPT as CONTROL_RECEIPT, threshold_grid,
)
from src.experiment_val import input_rows
from src.metrics import evaluate


SNAPSHOT = Path("weights/context_previous_message_v1.json")
CALIBRATION_IDS = OUTPUT / "context_calibration_ids.csv"
RECEIPT = OUTPUT / "previous_message_calibration.json"
PREDICTIONS = OUTPUT / "dev_context_previous_message.csv"


class PreviousMessageTfidf(CharTfidf):
    def __init__(self, examples):
        super().__init__([local for local, _, _ in examples])
        self.previous_offset = self.size
        self.previous_terms = fit_terms([text for _, text, _ in examples])
        self.role_offset = self.previous_offset + len(self.previous_terms)
        self.size = self.role_offset + 2

    def transform(self, example):
        local, text, side = example
        vector = super().transform(local)
        if side is not None:
            vector.extend(
                (self.previous_offset + index, weight)
                for index, weight in transform_text(text, self.previous_terms)
            )
            vector.append((self.role_offset + int(side), 1.0))
        return vector


def examples_with_previous(row, candidates, *, generator=find_million_candidates):
    found = []
    previous_contexts = []
    messages = row["payload"]
    for index, message in enumerate(messages):
        group = tuple(generator((message,)))
        if not group:
            continue
        previous = messages[index - 1] if index else {"text": "", "side": None}
        context = " ".join(previous["text"].lower().split()), previous["side"]
        found.extend(group)
        previous_contexts.extend([context] * len(group))
    if tuple(found) != candidates:
        raise ValueError(f"Изменились кандидаты или их порядок: {row['chat_id']}")
    return [
        (local, text, side) for local, (text, side) in zip(
            features(row["vertical"], candidates), previous_contexts, strict=True
        )
    ]


def read_settings(path):
    return json.loads(path.read_text(encoding="utf-8"))["settings"]


def checksum(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def fit_and_calibration(rest, settings):
    fit_ids = settings["fit_ids_in_order"]
    calibration = read_dev(CALIBRATION_IDS, rest)
    calibration_ids = {row["chat_id"] for row in calibration}
    by_id = {row["chat_id"]: row for row in rest}
    if (len(fit_ids) != 12712 or len(set(fit_ids)) != 12712
            or len(calibration_ids) != 3175
            or calibration_ids.intersection(fit_ids)
            or calibration_ids.union(fit_ids) != by_id.keys()):
        raise ValueError("ID прежних частей fit и калибровки расходятся")
    return [by_id[chat_id] for chat_id in fit_ids], calibration


def fit_model(rows, control_settings, settings):
    inputs = input_rows(rows)
    candidates = expanded_candidates(inputs)
    examples, labels = [], []
    for row, inputs_row in zip(rows, inputs, strict=True):
        group = candidates[row["chat_id"]]
        examples.extend(examples_with_previous(inputs_row, group))
        target = row["target"]
        labels.extend(int(target != NONE and c.fragment == target) for c in group)
    if len(examples) != 17906:
        raise ValueError("Число кандидатов на fit расходится с контролем")
    control = load_snapshot(CONTROL_SNAPSHOT, control_settings).vectorizer
    start = perf_counter()
    model = ContextLogisticRegression(
        examples, labels, vectorizer_class=PreviousMessageTfidf
    )
    vectorizer = model.vectorizer
    if (vectorizer.terms != {gram: tuple(term) for gram, term in control.terms.items()}
            or vectorizer.verticals != control.verticals
            or vectorizer.marker_index != control.marker_index
            or vectorizer.maximum_index != control.maximum_index
            or vectorizer.previous_offset != control.size):
        raise ValueError("Словарь или индексы прежних признаков изменились")
    print(f"Fit: {len(rows)} диалогов, {len(labels)} кандидатов, "
          f"{sum(labels)} положительных примеров.")
    print(f"Словарь локального блока: {len(vectorizer.terms)}. "
          f"Словарь предыдущей реплики: {len(vectorizer.previous_terms)}.")
    print(f"Обучение: {perf_counter() - start:.3f} с.")
    save_snapshot(SNAPSHOT, model, settings)


def rank_previous(model, rows, candidates, *, generator=find_million_candidates):
    ranks = {}
    for row in rows:
        chat_id = row["chat_id"]
        group = candidates[chat_id]
        ranks[chat_id] = model.rank_examples(
            group, examples_with_previous(row, group, generator=generator)
        )
    return ranks


def calibration_identity():
    return {"snapshot": SNAPSHOT.as_posix(), "snapshot_sha256": checksum(SNAPSHOT),
            "calibration_ids_sha256": checksum(CALIBRATION_IDS), "size": 3175}


def read_calibration():
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    receipt["snapshot"] = receipt["snapshot"].replace("\\", "/")
    return receipt


def calibrate(model, rows):
    inputs = input_rows(rows)
    ranks = rank_previous(model, inputs, expanded_candidates(inputs))
    grid, best = threshold_grid(rows, ranks)
    receipt = {**calibration_identity(), "threshold": best["threshold"], "grid": grid}
    if RECEIPT.exists():
        if read_calibration() != receipt:
            raise ValueError(f"Порог расходится с {RECEIPT}")
    else:
        with RECEIPT.open("x", encoding="utf-8") as file:
            json.dump(receipt, file, indent=2)
            file.write("\n")
    print(f"До оценки dev зафиксирован порог {receipt['threshold']:.2f}.")


def replay_predictions(ranks, threshold, path):
    saved = read_predictions(path)
    previous = {row["chat_id"]: row["target_price"] for row in saved}
    replay = predictions_at(ranks, threshold)
    if len(saved) != len(previous) or previous != {
        row["chat_id"]: row["target_price"] for row in replay
    }:
        raise ValueError(f"Сохранённые ответы расходятся: {path}")
    return saved


def report_first_place(rows, ranked_models, scores):
    counts = []
    for (ranks, threshold), score in zip(ranked_models, scores, strict=True):
        first, below = Counter(), Counter()
        for row in rows:
            fragment, probability = ranks[row["chat_id"]]
            if row["target"] != NONE and fragment == row["target"]:
                first[row["vertical"]] += 1
                below[row["vertical"]] += probability < threshold
        if any(first[v] - below[v] != score["by_vertical"][v]["C"] for v in VERTICALS):
            raise ValueError("Число первых мест не согласуется с точными ответами")
        counts.append((first, below))
    summary = [(v, *(counter[v] for pair in counts for counter in pair))
               for v in VERTICALS]
    summary.append(("Всего", *(sum(counter.values()) for pair in counts
                                for counter in pair)))
    print_table(("Vertical", "Первый: действующая", "Из них ниже порога",
                 "Первый: контроль", "Из них ниже порога",
                 "Первый: предыдущая реплика", "Из них ниже порога"), summary)
    return [sum(first.values()) for first, _ in counts]


def compare(rows, predictions, scores, ranked_models, *, label):
    print(f"\n{label}: {len(rows)} диалогов.")
    for name, score in zip(
        ("Действующая версия", "Переобученный контроль", "Предыдущая реплика"),
        scores, strict=True
    ):
        print_metrics(name, score)
    first_totals = report_first_place(rows, ranked_models, scores)
    for index, name in enumerate(("действующей версии", "переобученного контроля")):
        delta = scores[2]["macro_f1"] - scores[index]["macro_f1"]
        print(f"\nСравнение с {name}. Δ макро-F1: {delta:+.9f}.")
        report_changes(rows, predictions[index], predictions[2], scores[index], scores[2])
    return first_totals


def evaluate_dev(model, dev, base_settings, control_settings):
    receipt = read_calibration()
    threshold = receipt["threshold"]
    identity = calibration_identity()
    if threshold not in GRID or any(receipt[key] != value for key, value in identity.items()):
        raise ValueError("Калибровка не соответствует снимку или разбиению")
    control_receipt = json.loads(CONTROL_RECEIPT.read_text(encoding="utf-8"))
    control_threshold = control_receipt["threshold"]
    if control_threshold != 0.30 or control_receipt["snapshot"] != str(CONTROL_SNAPSHOT):
        raise ValueError("Порог или снимок переобученного контроля расходится")

    dev_ids = {row["chat_id"] for row in dev}
    if len(dev) != 3973 or len(PREVIOUS_AUDIT_IDS) != 26 or not PREVIOUS_AUDIT_IDS <= dev_ids:
        raise ValueError("Состав dev или ранее просмотренных ID расходится")
    inputs = input_rows(dev)
    candidates = expanded_candidates(inputs)
    size = sum(map(len, candidates.values()))
    if size != 5444 or report_coverage("Dev", dev, candidates) != (1269, 1355):
        raise ValueError("Кандидаты или покрытие расходятся с контролем")
    base = load_snapshot(BASE_SNAPSHOT, base_settings)
    control = load_snapshot(CONTROL_SNAPSHOT, control_settings)
    base_ranks = rank_dialogues(base, inputs, candidates)
    control_ranks = rank_dialogues(control, inputs, candidates)
    new_ranks = rank_previous(model, inputs, candidates)
    print(f"Dev: посимвольно сверены списки из {size} кандидатов "
          "с сохранением порядка и границ.")
    ranked_models = ((base_ranks, THRESHOLD), (control_ranks, control_threshold),
                     (new_ranks, threshold))
    predictions = (
        replay_predictions(base_ranks, THRESHOLD, OUTPUT / "dev_context_millions.csv"),
        replay_predictions(control_ranks, control_threshold,
                           OUTPUT / "dev_context_retrained_calibrated.csv"),
        predictions_at(new_ranks, threshold),
    )
    print(f"Обе базы воспроизвели сохранённые ответы по всем {len(dev)} ID.")
    scores = (evaluate(dev, predictions[0]), evaluate(dev, predictions[1]),
              score_from_csv(PREDICTIONS, dev, predictions[2]))
    if tuple(round(score["macro_f1"], 6) for score in scores[:2]) != (0.720073, 0.719362):
        raise ValueError("Макро-F1 контрольных версий расходится")
    totals = compare(dev, predictions, scores, ranked_models, label="Весь dev")
    if totals[:2] != [1145, 1146]:
        raise ValueError("Первые места контрольных версий расходятся")

    outside = [row for row in dev if row["chat_id"] not in PREVIOUS_AUDIT_IDS]
    outside_predictions = tuple(
        [row for row in variant if row["chat_id"] not in PREVIOUS_AUDIT_IDS]
        for variant in predictions
    )
    outside_scores = tuple(evaluate(outside, variant) for variant in outside_predictions)
    compare(outside, outside_predictions, outside_scores, ranked_models,
            label="Dev без 26 вручную разобранных ID")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "calibrate", "dev"))
    args = parser.parse_args()
    start = perf_counter()
    base_settings = read_settings(BASE_SNAPSHOT)
    control_settings = dict(base_settings, training_generator="find_million_candidates")
    if ((base_settings["version"], base_settings["threshold"]) != (FIT_VERSION, THRESHOLD)
            or read_settings(CONTROL_SNAPSHOT) != control_settings):
        raise ValueError("Установки контрольных снимков расходятся")
    settings = dict(control_settings, previous_message="char_tfidf_and_role_v1")
    train = read_dialogues("data/train.csv", labeled=True)
    rest = read_dev(SPLIT / "rest_ids.csv", train)

    if args.stage == "fit":
        if SNAPSHOT.exists():
            raise FileExistsError(SNAPSHOT)
        fit, _ = fit_and_calibration(rest, settings)
        fit_model(fit, control_settings, settings)
    else:
        model = load_snapshot(SNAPSHOT, settings, vectorizer_class=PreviousMessageTfidf)
        if args.stage == "calibrate":
            _, calibration = fit_and_calibration(rest, settings)
            calibrate(model, calibration)
        else:
            dev = read_dev(SPLIT / "dev_ids.csv", train)
            check_split(rest, dev, set(), set())
            evaluate_dev(model, dev, base_settings, control_settings)
    print(f"Время этапа: {perf_counter() - start:.3f} с.")


if __name__ == "__main__":
    main()
