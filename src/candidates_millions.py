"""Добавить подтверждённые обозначения миллионов к текущим кандидатам."""

import re
from decimal import Decimal

from src.baseline import Candidate
from src.candidates_thousands import TERMINAL_PERIOD, find_thousand_candidates


MILLION_SUFFIX = re.compile(
    r"[ \u00a0\u202f]*"
    r"(?P<label>(?P<abbr>млн|мил)|миллион(?:а|ов)?|лям(?:а|ов)?)(?!\w)",
    re.I,
)
BARE_MILLION = re.compile(r"(?<!\w)(?:миллион|лям)(?!\w)", re.I)
MILLION = Decimal(1_000_000)


def find_million_candidates(messages):
    for message in messages:
        if message["side"]:
            continue
        text = message["text"]
        attached = set()
        for candidate in find_thousand_candidates((message,)):
            yield candidate
            if candidate.has_marker:
                continue
            suffix = MILLION_SUFFIX.match(text, candidate.end)
            if suffix is None:
                continue

            attached.add(suffix.start("label"))
            value = candidate.value * MILLION
            start, end = candidate.start, suffix.end()
            yield Candidate(text, start, end, value, True)
            if suffix["abbr"] and TERMINAL_PERIOD.match(text, end):
                yield Candidate(text, start, end + 1, value, True)

        for match in BARE_MILLION.finditer(text):
            if match.start() not in attached:
                start, end = match.span()
                yield Candidate(text, start, end, MILLION, True)
