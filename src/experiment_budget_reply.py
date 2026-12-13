"""Проверка исключения из порога для ответа на вопрос о бюджете."""

import argparse
import json
import re
from collections import Counter, namedtuple
from pathlib import Path
from time import perf_counter

from src.candidates_millions import find_million_candidates
from src.context_model import features
from src.context_snapshot import load_snapshot
from src.data_io import NONE, read_dialogues, read_predictions, signature
from src.dev_split import read_dev
from src.experiment import print_metrics
from src.experiment_context import predictions_at
from src.experiment_context_val import FIT_VERSION, THRESHOLD
from src.metrics import evaluate


BUDGET_QUESTION = re.compile(
    r"\b(?:(?:как(?:ой|ого|ом)|сколько)"
    r"(?:\s+(?:у\s+(?:вас|тебя)|вы|ваш\w*|(?:примерн|ориентировочн|максимальн|крайн)\w*))*"
    r"\s+бюджет(?:а|е)?"
    r"|бюджет(?:\s+у\s+(?:вас|тебя))?\s+какой"
    r"|по\s+бюджету\s+есть\s+понимание"
    r"|(?:подскажите|уточните|напишите)\s+(?:свой\s+)?бюджет"
    r"|бюджет\s+подскажите)\b"
    r"|(?:^|[.!?])\s*(?:и\s+)?бюджет\s*\?",
    re.IGNORECASE,
)
AMOUNT_START = re.compile(r"\s*(?:(?:в|до|за|около|примерно|максимум)\s+)?", re.I)
FROM = re.compile(r"\s*от\s*", re.I)
RANGE_SEPARATOR = re.compile(r"\s*[-–—]\s*|\s+(?:до\s+)?", re.I)
AMOUNT_END = re.compile(r"\s*[.!?]?\s*")
Decision = namedtuple("Decision", "chat_id pairs rank baseline prediction")
OUTCOMES = ("точно", "другая цена", "лишняя цена")

PREVIOUS_AUDIT_IDS = set()


def upper_amounts(text, candidates):
    starts = [c for c in candidates if AMOUNT_START.fullmatch(text[:c.start])
              or FROM.fullmatch(text[:c.start])]
    for candidate in candidates:
        if not AMOUNT_END.fullmatch(text[candidate.end:]):
            continue
        if AMOUNT_START.fullmatch(text[:candidate.start]) or any(
            left.value <= candidate.value
            and RANGE_SEPARATOR.fullmatch(text[left.end:candidate.start])
            for left in starts
        ):
            yield candidate


def budget_pairs(messages, groups):
    pairs = {}
    for index, (previous, current) in enumerate(zip(messages, messages[1:]), 1):
        if not previous["side"] or current["side"]:
            continue
        prompt = " ".join(previous["text"].split())
        if BUDGET_QUESTION.search(prompt):
            eligible = tuple(upper_amounts(current["text"], groups[index]))
            if eligible:
                pairs[index] = eligible
    return pairs


def prediction_after_budget_question(baseline, winner, pairs):
    if baseline == NONE and winner is not None:
        index, candidate = winner
        if candidate in pairs.get(index, ()):
            return candidate.fragment
    return baseline


def locate_winner(model, vertical, located, candidates, rank):
    # При равной оценке model.rank выбирает первое вхождение в том же порядке.
    fragment, score = rank
    for (index, candidate), example in zip(
        located, features(vertical, candidates), strict=True
    ):
        if (candidate.fragment == fragment
                and model.probability(model.vectorizer.transform(example)) == score):
            return index, candidate
    raise ValueError(f"Не найден исходный кандидат {rank!r}")


def inspect(model, rows, *, pairs_only):
    for row in rows:
        messages = row["payload"]
        groups = [list(find_million_candidates((message,))) for message in messages]
        pairs = budget_pairs(messages, groups)
        if pairs_only and not pairs:
            continue
        located = [(i, c) for i, group in enumerate(groups) for c in group]
        candidates = [candidate for _, candidate in located]
        chat_id, vertical = row["chat_id"], row["vertical"]
        rank = model.rank(vertical, candidates)
        baseline = predictions_at({chat_id: rank}, THRESHOLD)[0]["target_price"]
        winner = (
            locate_winner(model, vertical, located, candidates, rank)
            if baseline == NONE and pairs else None
        )
        prediction = prediction_after_budget_question(baseline, winner, pairs)
        yield Decision(chat_id, pairs, rank, baseline, prediction)


def outcome(price, target):
    if price == target:
        return "точно"
    return "лишняя цена" if target == NONE else "другая цена"


def report(rows, decisions, *, fit=False):
    by_id = {row["chat_id"]: row for row in rows}
    matched = [decision for decision in decisions if decision.pairs]
    abstained = [decision for decision in matched if decision.baseline == NONE]
    changed = [decision for decision in abstained if decision.prediction != NONE]
    print(f"Пар: {sum(len(decision.pairs) for decision in matched)}, "
          f"диалогов: {len(matched)}, из них с ответом NONE: {len(abstained)}.")
    if fit:
        raw = Counter(outcome(decision.rank[0], by_id[decision.chat_id]["target"])
                      for decision in abstained)
        print("Выдать первый кандидат без проверки его позиции:",
              {key: raw[key] for key in OUTCOMES})
    counts = Counter(outcome(decision.prediction, by_id[decision.chat_id]["target"])
                     for decision in changed)
    print(f"Срабатывания: {len(changed)}, результат:",
          {key: counts[key] for key in OUTCOMES})
    for chat_id, matches, (fragment, score), _, prediction in sorted(
        abstained if fit else changed, key=lambda decision: decision.chat_id
    ):
        row = by_id[chat_id]
        print(f"{chat_id} {row['vertical']}: лучший {fragment!r} ({score:.9f}), "
              f"ответ {prediction!r}, эталон {row['target']!r}")
        for index in matches:
            messages = row["payload"]
            print(f"  {messages[index - 1]['text']!r} → {messages[index]['text']!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("fit", "dev"))
    args = parser.parse_args()
    start = perf_counter()
    snapshot = Path("weights/context_v1.json")
    settings = json.loads(snapshot.read_text(encoding="utf-8"))["settings"]
    if (settings["version"], settings["threshold"]) != (FIT_VERSION, THRESHOLD):
        raise ValueError("Конфигурация снимка изменилась")
    model = load_snapshot(snapshot, settings)
    train = read_dialogues("data/train.csv", labeled=True)

    if args.split == "fit":
        ids = settings["fit_ids_in_order"]
        rest = read_dev(Path("splits/v1/rest_ids.csv"), train)
        by_id = {row["chat_id"]: row for row in rest}
        fit = [by_id[chat_id] for chat_id in ids]
        if not len(ids) == len(set(ids)) == len({signature(r) for r in fit}) == 12712:
            raise ValueError("Исходные 12 712 диалогов подгонки расходятся")
        decisions = list(inspect(model, fit, pairs_only=True))
        report(fit, decisions, fit=True)
    else:
        dev = read_dev(Path("splits/v1/dev_ids.csv"), train)
        dev_ids = {row["chat_id"] for row in dev}
        if (len(dev) != 3973 or len(PREVIOUS_AUDIT_IDS) != 26
                or not PREVIOUS_AUDIT_IDS <= dev_ids
                or dev_ids.intersection(settings["fit_ids_in_order"])):
            raise ValueError("Состав dev или ранее просмотренных ID расходится")
        decisions = list(inspect(model, dev, pairs_only=False))
        saved = read_predictions("outputs/dev_context_millions.csv")
        old = {row["chat_id"]: row["target_price"] for row in saved}
        replay = {decision.chat_id: decision.baseline for decision in decisions}
        if len(saved) != len(old) or old != replay:
            raise ValueError("Сохранённые ответы dev расходятся с воспроизведением")
        proposed = [{"chat_id": decision.chat_id, "target_price": decision.prediction}
                    for decision in decisions]
        outside = [row for row in dev if row["chat_id"] not in PREVIOUS_AUDIT_IDS]
        for label, rows in (("Весь dev", dev), ("Без просмотренных 26 ID", outside)):
            ids = {row["chat_id"] for row in rows}
            current = [decision for decision in decisions if decision.chat_id in ids]
            report(rows, current)
            before = evaluate(rows, [r for r in saved if r["chat_id"] in ids])
            after = evaluate(rows, [r for r in proposed if r["chat_id"] in ids])
            print_metrics(f"{label} ({len(rows)}), сохранённая база", before)
            print_metrics(f"{label} ({len(rows)}), исключение из порога", after)
            print(f"Δ макро-F1: {after['macro_f1'] - before['macro_f1']:+.9f}")
            print()

    print(f"Время: {perf_counter() - start:.3f} с.")


if __name__ == "__main__":
    main()
