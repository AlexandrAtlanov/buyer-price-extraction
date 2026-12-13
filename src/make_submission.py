"""Подготовить и проверить первую сдачу расширенной контекстной модели."""

import json
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

from src.context_snapshot import load_snapshot
from src.data_io import read_dialogues, read_predictions, write_answer
from src.data_io import verify_answer as verify_answer  # Used by existing experiments.
from src.experiment_context_val import FIT_VERSION, THRESHOLD
from src.experiment_expanded_val import predict
from src.experiment_val import input_rows
from src.metrics import evaluate


COMMAND = "/usr/bin/python3 -m src.make_submission"
FOLDER = Path("submissions/01_expanded_context")


def sha256(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def verify_val(model):
    val = read_dialogues("data/val.csv", labeled=True)
    expected = read_predictions("outputs/val_context_expanded.csv")
    score = evaluate(val, expected)
    if len(val) != 3621 or abs(score["macro_f1"] - 0.734223) > 0.000001:
        raise ValueError("Сохранённая контрольная оценка val расходится")
    predictions, _ = predict(model, input_rows(val))
    previous = {row["chat_id"]: row["target_price"] for row in expected}
    current = {row["chat_id"]: row["target_price"] for row in predictions}
    if len(predictions) != len(current) or previous != current:
        raise ValueError("Ответы зафиксированной версии на val расходятся")
    return score["macro_f1"]


def main():
    start = perf_counter()
    snapshot = Path("weights/context_v1.json")
    with snapshot.open(encoding="utf-8") as file:
        settings = json.load(file)["settings"]
    identity = settings["version"], settings["threshold"]
    if identity != (FIT_VERSION, THRESHOLD):
        raise ValueError("Конфигурация снимка изменилась")
    model = load_snapshot(snapshot, settings)
    val_score = verify_val(model)
    print("Val: посимвольно совпали все 3621 ответа "
          f"по ID, макро-F1 {val_score:.6f}.")

    test_path = Path("data/test.csv")
    test = read_dialogues(test_path, labeled=False)
    if len(test) != 3349 or len({row["chat_id"] for row in test}) != len(test):
        raise ValueError("Ожидается 3349 уникальных ID test")
    predictions, _ = predict(model, test)
    FOLDER.mkdir(parents=True, exist_ok=True)
    path = FOLDER / "answer.csv"
    stats = write_answer(path, test, predictions)
    val_reference = Path("outputs/val_context_expanded.csv")
    metadata = {
        "command": COMMAND, "snapshot": str(snapshot),
        "snapshot_sha256": sha256(snapshot), "threshold": THRESHOLD,
        "generator": "find_million_candidates (рубли, тысячи, миллионы)",
        "fit_version": FIT_VERSION, "val_macro_f1": val_score,
        "val_predictions_sha256": sha256(val_reference),
        "test_sha256": sha256(test_path), "answer_sha256": sha256(path),
        **stats,
    }
    record = FOLDER / "run.json"
    if record.exists():
        if json.loads(record.read_text(encoding="utf-8")) != metadata:
            raise ValueError(f"Метаданные расходятся с {record}")
    else:
        with record.open("x", encoding="utf-8") as file:
            json.dump(metadata, file, ensure_ascii=False, indent=2)
            file.write("\n")
    print(f"Проверено {stats['rows']} строк, {stats['prices']} цен, "
          f"{stats['none']} NONE и {stats['prices_with_commas']} цен с запятой.")
    print(f"{path}: {metadata['answer_sha256']}")
    print(f"Полный запуск: {perf_counter() - start:.3f} с.")


if __name__ == "__main__":
    main()
