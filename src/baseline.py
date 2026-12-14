"""Максимальная числовая сумма из реплик покупателя."""

import re
from dataclasses import dataclass
from decimal import Decimal

from src.data_io import NONE


AMOUNT = re.compile(
    r"(?<!\w)"
    r"(?P<number>(?:[0-9]{1,3}(?:[ \u00a0\u202f]+[0-9]{3})+|[0-9]+)"
    r"(?:[.,][0-9]+)?)"
    r"(?:[ \u00a0\u202f]*(?P<thousands>тысяч(?:а|и)?|тыс\.?|[кk])(?!\w))?"
    r"(?:[ \u00a0\u202f]*(?P<currency>₽))?",
    re.IGNORECASE,
)
NUMBER_FORMAT = str.maketrans(
    {" ": None, "\u00a0": None, "\u202f": None, ",": "."}
)
PRICE_PREPOSITION = re.compile(
    r"(?<!\w)(?<!\w-)(?:за|до)\s+\Z", re.IGNORECASE
)


@dataclass(frozen=True)
class Candidate:
    text: str
    start: int
    end: int
    value: Decimal
    has_marker: bool

    @property
    def fragment(self):
        return self.text[self.start:self.end]


def find_candidates(messages):
    """Вернуть суммы в порядке сообщений и позиций внутри реплики."""
    for message in messages:
        if message["side"]:
            continue
        text = message["text"]
        for match in AMOUNT.finditer(text):
            value = Decimal(match["number"].translate(NUMBER_FORMAT))
            if match["thousands"]:
                value *= 1000
            has_marker = bool(match["thousands"] or match["currency"])
            start, end = match.span()
            yield Candidate(text, start, end, value, has_marker)


def filter_by_preposition(candidates):
    """Оставить сумму с обозначением или сразу после отдельного «за»/«до»."""
    for candidate in candidates:
        if candidate.has_marker or PRICE_PREPOSITION.search(
            candidate.text[:candidate.start]
        ):
            yield candidate


def select_price(candidates):
    """При равных значениях выбрать первый фрагмент."""
    best = max(candidates, key=lambda candidate: candidate.value, default=None)
    return best.fragment if best is not None else NONE


def predict_baseline(dialogue: dict) -> str:
    """Return the largest recognised amount from the buyer's messages."""
    return select_price(find_candidates(dialogue["payload"]))
