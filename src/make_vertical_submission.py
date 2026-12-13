"""Подготовить файл Stepik из зафиксированной комбинации по вертикалям."""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path
from time import perf_counter

from src.audit import print_table
from src.candidates_dotted import DOTTED_AMOUNT, find_dotted_candidates
from src.candidates_millions import find_million_candidates
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions
from src.experiment_context_val import FIT_VERSION, THRESHOLD
from src.experiment_previous_message import SNAPSHOT
from src.experiment_previous_message_by_vertical import (
    CONTEXT_VERTICALS, PREVIOUS_THRESHOLD, load_models, predict_combination, prices_by_id,
)
from src.experiment_retrained_context import BASE_SNAPSHOT, OUTPUT
from src.make_submission import FOLDER as FIRST_FOLDER, sha256, verify_answer, write_answer
from src.metrics import evaluate


COMMAND = "/usr/bin/python3 -m src.make_vertical_submission"
FOLDER = Path("submissions/02_vertical_context")
DOTTED_FOLDER = Path("submissions/03_dotted_candidates")
SECOND_ANSWER_SHA256 = "56ff0e5c310b1ad800c8100d6efb220ef93a2b765ba9d3b3080de84bfc28df63"
VAL_PATH = Path("data/val.csv")
VAL_REFERENCE = OUTPUT / "val_context_previous_by_vertical.csv"
DOTTED_VAL_REFERENCE = OUTPUT / "val_context_dotted_candidates.csv"
TRANSITIONS = ("price_to_none", "none_to_price", "price_to_other_price")


def verify_val(predict, reference, expected_score):
    val = read_dialogues(VAL_PATH, labeled=True)
    if len(val) != 3621:
        raise ValueError("Ожидается 3621 диалог val")
    ids = {row["chat_id"] for row in val}
    expected = read_predictions(reference)
    previous = prices_by_id(expected, ids)
    score = evaluate(val, expected)["macro_f1"]
    if round(score, 6) != expected_score:
        raise ValueError("Сохранённая оценка комбинации на val расходится")
    current = prices_by_id(predict(val), ids)
    differences = [chat_id for chat_id in previous if previous[chat_id] != current[chat_id]]
    if differences:
        chat_id = differences[0]
        raise ValueError(f"Val: расходятся {len(differences)} ответов. Первый ID {chat_id!r}, "
                         f"сохранён {previous[chat_id]!r}, получен {current[chat_id]!r}")
    return score


def compare_submissions(test, first, second, *, require_same_services=True):
    by_vertical = {vertical: Counter() for vertical in VERTICALS}
    for row in test:
        chat_id, vertical = row["chat_id"], row["vertical"]
        counts = by_vertical[vertical]
        counts["rows"] += 1
        old, new = first[chat_id], second[chat_id]
        if old == new:
            continue
        if old == NONE:
            counts["none_to_price"] += 1
        elif new == NONE:
            counts["price_to_none"] += 1
        else:
            counts["price_to_other_price"] += 1
    result = {
        vertical: {"rows": counts["rows"], "changed": sum(counts[key] for key in TRANSITIONS),
                   **{key: counts[key] for key in TRANSITIONS}}
        for vertical, counts in by_vertical.items()
    }
    if result["Services"]["rows"] != 560:
        raise ValueError("Ожидается 560 ответов Services")
    if require_same_services and result["Services"]["changed"]:
        raise ValueError("Ответы Services расходятся с первой отправкой")
    return result


def verify_dotted_changes(test, previous, current):
    verified = []
    for row in test:
        chat_id = row["chat_id"]
        before, after = previous[chat_id], current[chat_id]
        if before == after:
            continue
        original = tuple(find_million_candidates(row["payload"]))
        expanded = tuple(find_dotted_candidates(row["payload"]))
        added = [c.fragment for c in expanded if DOTTED_AMOUNT.fullmatch(c.fragment)]
        retained = tuple(c for c in expanded if not DOTTED_AMOUNT.fullmatch(c.fragment))
        if not added or retained != original:
            raise ValueError(f"ID {chat_id!r}: {before!r} → {after!r}. "
                             "Не подтверждено добавление кандидата при сохранении старых")
        verified.append({"chat_id": chat_id, "vertical": row["vertical"],
                         "before": before, "after": after, "added_candidates": added})
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dotted", action="store_true", help="собрать третий файл")
    dotted = parser.parse_args().dotted
    start = perf_counter()
    folder = DOTTED_FOLDER if dotted else FOLDER
    reference = DOTTED_VAL_REFERENCE if dotted else VAL_REFERENCE
    previous_folder = FOLDER if dotted else FIRST_FOLDER
    previous_answer = previous_folder / "answer.csv"
    previous_run = json.loads((previous_folder / "run.json").read_text(encoding="utf-8"))
    previous_checksum = sha256(previous_answer)
    models = [
        {"verticals": list(CONTEXT_VERTICALS), "snapshot": str(SNAPSHOT),
         "snapshot_sha256": sha256(SNAPSHOT), "threshold": PREVIOUS_THRESHOLD},
        {"verticals": ["Services"], "snapshot": str(BASE_SNAPSHOT),
         "snapshot_sha256": sha256(BASE_SNAPSHOT), "threshold": THRESHOLD},
    ]
    if previous_run["answer_sha256"] != previous_checksum:
        raise ValueError(f"SHA-256 файла {previous_answer} расходится с метаданными")
    if dotted:
        if previous_checksum != SECOND_ANSWER_SHA256 or previous_run["models"] != models:
            raise ValueError("Хеш второй отправки или назначение моделей расходится")
    elif any(previous_run[key] != models[1][key]
             for key in ("snapshot", "snapshot_sha256", "threshold")):
        raise ValueError("Снимок первой отправки расходится с метаданными")

    generator = find_dotted_candidates if dotted else find_million_candidates
    context_model, base_model = load_models()
    predict = partial(predict_combination, context_model, base_model, generator=generator)
    val_score = verify_val(predict, reference, 0.756422 if dotted else 0.749413)
    print(f"Val: совпали все 3621 ответа по chat_id, макро-F1 {val_score:.6f}.",
          flush=True)

    test_path = Path("data/test.csv")
    test = read_dialogues(test_path, labeled=False)
    test_ids = {row["chat_id"] for row in test}
    if len(test) != 3349 or len(test_ids) != len(test):
        raise ValueError("Ожидается 3349 уникальных строковых ID test")
    test_checksum = sha256(test_path)
    if previous_run["test_sha256"] != test_checksum:
        raise ValueError("Файл test расходится с данными предыдущей отправки")

    previous = prices_by_id(read_predictions(previous_answer), test_ids)
    predictions = predict(test)
    current = prices_by_id(predictions, test_ids)
    changes = compare_submissions(test, previous, current, require_same_services=not dotted)
    if dotted:
        verified_changes = verify_dotted_changes(test, previous, current)

    folder.mkdir(parents=True, exist_ok=True)
    answer = folder / "answer.csv"
    write_answer(answer, test, predictions)
    stats = verify_answer(answer, test, predictions)
    comparison_key = "second_answer" if dotted else "first_answer"
    metadata = {
        "command": f"{COMMAND} --dotted" if dotted else COMMAND,
        "models": models,
        "generator": f"{generator.__module__}.{generator.__name__}",
        "fit_version": FIT_VERSION,
        "val_rows_matched": 3621,
        "val_macro_f1": val_score,
        "val_predictions": str(reference),
        "val_predictions_sha256": sha256(reference),
        "test_sha256": test_checksum,
        comparison_key: str(previous_answer),
        f"{comparison_key}_sha256": previous_checksum,
        "answer": str(answer),
        "answer_sha256": sha256(answer),
        **stats,
        "changes_by_vertical": changes,
    }
    if dotted:
        metadata["changes_with_added_candidates"] = verified_changes
        metadata["checks"] = {
            "val_exact_match_by_id": True,
            "answer_utf8_and_header": True,
            "test_string_ids_and_nonempty_predictions": True,
            "buyer_substrings_and_comma_round_trip": True,
            "second_answer_sha256_matches": True,
            "all_changes_have_added_candidates": True,
        }
    record = folder / "run.json"
    if record.exists():
        if json.loads(record.read_text(encoding="utf-8")) != metadata:
            raise ValueError(f"Метаданные расходятся с {record}")
    else:
        with record.open("x", encoding="utf-8") as file:
            json.dump(metadata, file, ensure_ascii=False, indent=2)
            file.write("\n")

    print_table(("Вертикаль", "Всего", "Изменилось", "Цена → NONE",
                 "NONE → цена", "Цена → другая цена"), [
        (vertical, counts["rows"], counts["changed"], *(counts[key] for key in TRANSITIONS))
        for vertical, counts in changes.items()
    ])
    print(f"Проверено {stats['rows']} строк, {stats['prices']} цен, "
          f"{stats['none']} NONE и {stats['prices_with_commas']} цен с запятой.")
    print(f"{answer}: {metadata['answer_sha256']}")
    print(f"Полный запуск: {perf_counter() - start:.3f} с.")


if __name__ == "__main__":
    main()
