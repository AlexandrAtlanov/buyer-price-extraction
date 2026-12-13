"""Дополнительные варианты уже распознанных сумм с буквенной валютой."""

import re

from src.baseline import Candidate, find_candidates


RUBLE_SUFFIX = re.compile(
    r"[ \u00a0\u202f]*(?:рубл(?:ь|я|ей)|руб|р)(?!\w)", re.I
)


def find_ruble_candidates(messages):
    for candidate in find_candidates(messages):
        yield candidate
        if candidate.fragment.endswith("₽"):
            continue
        suffix = RUBLE_SUFFIX.match(candidate.text, candidate.end)
        if suffix is not None:
            yield Candidate(candidate.text, candidate.start, suffix.end(),
                            candidate.value, True)
