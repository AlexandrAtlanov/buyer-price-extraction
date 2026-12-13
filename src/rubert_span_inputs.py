"""Связать токены RuBERT с исходными позициями в репликах покупателя."""

import math
from typing import NamedTuple

from src.data_io import NONE, VERTICALS


MAX_LENGTH = 256
OVERLAP = 64


class Position(NamedTuple):
    message: int
    start: int
    end: int


class Window(NamedTuple):
    ids: list
    positions: list


class SpanEncoder:
    def __init__(self, tokenizer, max_length=MAX_LENGTH, overlap=OVERLAP, *, trim_offsets=False):
        if not tokenizer.is_fast:
            raise ValueError("Для символьных границ нужен fast tokenizer")
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.overlap = overlap
        self.trim_offsets = trim_offsets
        self.separ = tokenizer.sep_token_id
        self.prefix = {
            vertical: [tokenizer.cls_token_id, *self.tokenize(f"Вертикаль: {vertical}.")["input_ids"]]
            for vertical in VERTICALS
        }
        self.roles = {
            side: self.tokenize(label)["input_ids"]
            for side, label in ((False, "Покупатель:"), (True, "Продавец:"))
        }

    def tokenize(self, text):
        return self.tokenizer(
            text, add_special_tokens=False, truncation=False,
            return_offsets_mapping=True, verbose=False,
        )

    def buyer_position(self, index, text, start, end):
        raw = Position(index, start, end) if end > start else None
        if self.trim_offsets:
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            # Отдельный токен пробелов может находиться внутри цены.
            if end > start:
                return Position(index, start, end)
        return raw

    def windows(self, row):
        prefix = self.prefix[row["vertical"]]
        capacity = self.max_length - len(prefix) - 1
        if not 0 <= self.overlap < capacity - max(map(len, self.roles.values())):
            raise ValueError("Перекрытие должно быть меньше размера полезной части окна")
        ids, positions, sides = [], [], []
        role_offsets = set()
        for index, message in enumerate(row["payload"]):
            tokens = self.tokenize(message["text"])
            role = self.roles[message["side"]]
            role_offsets.add(len(ids))
            ids.extend([*role, *tokens["input_ids"], self.separ])
            sides.extend([message["side"]] * (len(role) + len(tokens["input_ids"]) + 1))
            positions.extend([None] * len(role))
            positions.extend(
                self.buyer_position(index, message["text"], start, end)
                if not message["side"] else None
                for start, end in tokens["offset_mapping"]
            )
            positions.append(None)
        left = 0
        while True:
            leading_role = [] if not ids or left in role_offsets else self.roles[sides[left]]
            right = left + capacity - len(leading_role)
            yield Window([*prefix, *leading_role, *ids[left:right], self.separ],
                         [None] * (len(prefix) + len(leading_role)) + positions[left:right] + [None])
            if right >= len(ids):
                break
            left = right - self.overlap


def training_positions(windows, occurrence):
    """Вернуть окна с точным span и причину потери при отсутствии окна."""
    matches = []
    seen_start = seen_end = False
    for window in windows:
        start = None
        for index, pos in enumerate(window.positions):
            if pos is None or pos.message != occurrence.message_index:
                continue
            if pos.start == occurrence.start:
                start = index
                seen_start = True
            if pos.end == occurrence.end:
                seen_end = True
                if start is not None:
                    matches.append((window.ids, start, index))
                    break
    if matches:
        return matches, None
    if not seen_start and not seen_end:
        return [], "both_boundaries"
    if not seen_start:
        return [], "start_boundary"
    if not seen_end:
        return [], "end_boundary"
    return [], "no_complete_window"


def decode_window(row, window, start_logits, end_logits):
    """Найти лучший допустимый срез и разницу его оценки с CLS."""
    best = None
    best_start = None
    previous_message = None
    null_score = start_logits[0] + end_logits[0]
    size = len(window.positions)
    for pos, start_score, end_score in zip(
        window.positions, start_logits[:size], end_logits[:size], strict=True,
    ):
        if pos is None:
            best_start = None
            previous_message = None
            continue
        if pos.message != previous_message:
            best_start = None
            previous_message = pos.message
        text = row["payload"][pos.message]["text"]
        if not text[pos.start].isspace() and (
            best_start is None or start_score > best_start[0]
        ):
            best_start = start_score, pos.start
        if best_start is None or text[pos.end - 1].isspace() or text[pos.end - 1] == "?":
            continue
        delta = best_start[0] + end_score - null_score
        if best is None or delta > best[1]:
            best = text[best_start[1]:pos.end], delta
    return best


def span_probability(best):
    if best is None:
        return NONE, 0.0
    fragment, margin = best
    if margin >= 0:
        return fragment, 1 / (1 + math.exp(-margin))
    exp_margin = math.exp(margin)
    return fragment, exp_margin / (1 + exp_margin)
