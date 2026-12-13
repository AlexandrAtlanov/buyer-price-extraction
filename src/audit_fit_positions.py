"""Проверить привязку положительных target к позициям в fit-диалогах."""

import re
from collections import Counter
from typing import NamedTuple

from src.audit import print_table
from src.data_io import NONE, VERTICALS, read_dialogues
from src.dev_split import read_dev
from src.experiment_previous_message import fit_and_calibration, read_settings
from src.experiment_retrained_context import BASE_SNAPSHOT, SPLIT


NUMBER = re.compile(
    r"(?:(?<!\w)\d{1,3}(?:[ \u00a0\u202f]+\d{3})+(?!\d)"
    r"|(?<!\w)\d{1,3}(?:\.\d{3}){2,}(?!\d)|\d+)(?:[.,]\d+)?"
)
UNICODE_ESCAPE = re.compile(r"\\(?:u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8})")


class Occurrence(NamedTuple):
    message_index: int
    start: int
    end: int
    inside_number: bool
    adjacent_digit: bool
    in_escape: bool


def buyer_occurrences(row):
    """Вернуть индекс реплики, границы и признаки незавершённого числа."""
    target = row["target"]
    for message_index, message in enumerate(row["payload"]):
        if message["side"]:
            continue
        text = message["text"]
        start = text.find(target)
        if start == -1:
            continue
        escapes = [match.span() for match in UNICODE_ESCAPE.finditer(text)]
        masked = UNICODE_ESCAPE.sub(lambda match: "#" * len(match[0]), text)
        numbers = [match.span() for match in NUMBER.finditer(masked)]
        while start != -1:
            end = start + len(target)
            adjacent_digit = (
                (start > 0 and masked[start - 1].isdigit() and masked[start].isdigit())
                or (end < len(text) and masked[end - 1].isdigit() and masked[end].isdigit())
            )
            inside = adjacent_digit or any(
                left < start < right or left < end < right for left, right in numbers
            )
            escaped = any(start < right and end > left for left, right in escapes)
            yield Occurrence(message_index, start, end, inside, adjacent_digit, escaped)
            start = text.find(target, start + 1)


def audit(fit):
    counts = {vertical: Counter() for vertical in VERTICALS}
    examples = {key: [] for key in ("multiple_clean", "mixed", "single_inside", "absent")}
    for row in fit:
        if row["target"] == NONE:
            continue
        result = counts[row["vertical"]]
        occurrences = list(buyer_occurrences(row))
        total = len(occurrences)
        inside = sum(hit.inside_number for hit in occurrences)
        direct = sum(hit.adjacent_digit for hit in occurrences)
        clean = sum(not hit.inside_number and not hit.in_escape for hit in occurrences)
        result["positive"] += 1
        result["zero"] += total == 0
        result["one"] += total == 1
        result["multiple"] += total > 1
        result["occurrences"] += total
        result["inside_occurrences"] += inside
        result["inside_dialogues"] += inside > 0
        result["single_inside"] += total == inside == 1
        result["no_clean_with_hits"] += total > 0 and clean == 0
        result["direct_dialogues"] += direct > 0
        result["direct_single"] += total == direct == 1
        result["escape_occurrences"] += sum(hit.in_escape for hit in occurrences)
        result["kept"] += clean == 1
        result["resolved"] += clean == 1 and total > 1
        result["multiple_clean"] += clean > 1
        types = {
            "multiple_clean": clean > 1,
            "mixed": inside > 0 and clean > 0,
            "single_inside": total == inside == 1,
            "absent": total == 0,
        }
        for key, selected in types.items():
            if selected and len(examples[key]) < 8:
                examples[key].append((row, occurrences))
    return counts, examples


def main():
    train = read_dialogues("data/train.csv", labeled=True)
    fit, _ = fit_and_calibration(read_dev(SPLIT / "rest_ids.csv", train),
                                 read_settings(BASE_SNAPSHOT))
    counts, examples = audit(fit)
    counts["Всего"] = sum(counts.values(), Counter())
    print(f"Fit: {len(fit)} диалогов.")
    for columns in (
        ("positive", "one", "multiple", "zero", "kept", "resolved", "multiple_clean"),
        ("occurrences", "inside_occurrences", "inside_dialogues", "single_inside",
         "no_clean_with_hits", "direct_dialogues", "direct_single", "escape_occurrences"),
    ):
        print_table(("vertical", *columns),
                    [(name, *(counter[key] for key in columns))
                     for name, counter in counts.items()])
    for kind, group in examples.items():
        print(f"\n{kind}")
        for row, occurrences in group:
            print(row["chat_id"], row["vertical"], repr(row["target"]))
            for index, start, end, inside, _, escaped in occurrences[:5]:
                text = row["payload"][index]["text"]
                label = "escape" if escaped else "inside" if inside else "clean"
                print(index, start, end, label,
                      repr(text[max(0, start - 16):min(len(text), end + 16)]))


if __name__ == "__main__":
    main()
