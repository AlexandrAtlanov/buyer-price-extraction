"""Распознанные суммы с подтверждёнными сокращениями тысяч."""

import re

from src.baseline import Candidate
from src.candidates_ruble import find_ruble_candidates


THOUSAND_SUFFIX = re.compile(
    r"[ \u00a0\u202f]*(?:(?P<abbr>т(?:\.?[ \u00a0\u202f]*р)?)|тыщ)(?!\w)",
    re.I,
)
TERMINAL_PERIOD = re.compile(r"\.(?!\w)")


def find_thousand_candidates(messages):
    for candidate in find_ruble_candidates(messages):
        yield candidate
        if candidate.has_marker:
            continue
        text = candidate.text
        suffix = THOUSAND_SUFFIX.match(text, candidate.end)
        if suffix is None:
            continue

        value = candidate.value * 1000
        start, end = candidate.start, suffix.end()
        yield Candidate(text, start, end, value, True)
        if suffix["abbr"] and TERMINAL_PERIOD.match(text, end):
            yield Candidate(text, start, end + 1, value, True)
