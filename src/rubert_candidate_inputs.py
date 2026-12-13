"""Подготовить входы rubert-tiny2 с сохранением исходного кандидата."""

from dataclasses import dataclass
from functools import partial
from operator import itemgetter

from src.baseline import Candidate
from src.candidates_dotted import find_dotted_candidates
from src.data_io import NONE


MAX_LENGTH = 256
PRICE_START = "[ЦЕНА]"
PRICE_END = "[/ЦЕНА]"


@dataclass(frozen=True)
class CandidateInput:
    vertical: str
    candidate: Candidate
    previous_text: str
    previous_side: bool | None


def candidate_inputs(row):
    previous_text, previous_side = "", None
    for message in row["payload"]:
        for candidate in find_dotted_candidates((message,)):
            yield CandidateInput(row["vertical"], candidate, previous_text, previous_side)
        previous_text, previous_side = message["text"], message["side"]


def candidate_label(candidate, target):
    return int(target != NONE and candidate.fragment == target)


def encode_candidate(tokenizer, item, max_length=MAX_LENGTH):
    encode = partial(tokenizer.encode, add_special_tokens=False, truncation=False,
                     verbose=False)
    if item.previous_side is None:
        previous_label = "Предыдущая реплика отсутствует."
    else:
        role = "продавца" if item.previous_side else "покупателя"
        previous_label = f"Предыдущая реплика {role}:"
    prefix = [tokenizer.cls_token_id] + encode(f"Вертикаль: {item.vertical}. {previous_label}")
    current_label = encode("Текущая реплика покупателя:")
    candidate = item.candidate
    marked = encode(PRICE_START) + encode(candidate.fragment) + encode(PRICE_END)
    suffix = [tokenizer.sep_token_id]
    available = max_length - len(prefix) - len(current_label) - len(marked) - len(suffix)
    if available < 0:
        raise ValueError(f"Фрагмент {candidate.fragment!r} не помещается в {max_length} токенов")

    previous = encode(item.previous_text)
    left = encode(candidate.text[:candidate.start])
    right = encode(candidate.text[candidate.end:])
    # До трети места отводится концу соседней реплики. Остальное — вокруг цены.
    previous_size = min(len(previous), max(available // 3, available - len(left) - len(right)))
    remaining = available - previous_size
    left_size = min(len(left), (remaining + 1) // 2)
    right_size = min(len(right), remaining - left_size)
    left_size = min(len(left), remaining - right_size)
    return (prefix + previous[len(previous) - previous_size:] + current_label
            + left[len(left) - left_size:] + marked + right[:right_size] + suffix)


def best_candidate(candidates, probabilities):
    winner = max(zip(candidates, probabilities, strict=True), key=itemgetter(1), default=None)
    if winner is None:
        return NONE, 0.0
    candidate, probability = winner
    return candidate.fragment, probability
