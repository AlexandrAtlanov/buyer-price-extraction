"""Добавить суммы с повторяющейся точкой в роли разделителя групп."""

import re
from decimal import Decimal

from src.baseline import Candidate
from src.candidates_millions import find_million_candidates
from src.candidates_ruble import RUBLE_SUFFIX


DOTTED_NUMBER = r"[0-9]{1,3}(?:\.[0-9]{3}){2,}"
DOTTED_AMOUNT = re.compile(
    rf"(?<![\w.])(?<![0-9],)(?P<number>{DOTTED_NUMBER})(?![0-9]|[.,][0-9])"
    rf"(?P<currency>{RUBLE_SUFFIX.pattern}|[ \u00a0\u202f]*₽)?(?!\w)",
    re.IGNORECASE,
)


def find_dotted_candidates(messages):
    for message in messages:
        if message["side"]:
            continue
        yield from find_million_candidates((message,))
        text = message["text"]
        for match in DOTTED_AMOUNT.finditer(text):
            value = Decimal(match["number"].replace(".", ""))
            yield Candidate(text, match.start(), match.end(), value, bool(match["currency"]))
