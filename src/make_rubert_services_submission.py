"""Собрать отдельную сдачу с ответами RuBERT только в Services."""

import argparse
import json
import sys
from math import isclose
from pathlib import Path
from time import perf_counter

from src.audit import print_table
from src.candidates_dotted import find_dotted_candidates
from src.data_io import VERTICALS, read_dialogues, read_predictions
from src.dev_split import read_dev
from src.experiment import print_metrics
from src.experiment_context import predictions_at
from src.experiment_previous_message_by_vertical import (
    CONTEXT_VERTICALS, combine, prices_by_id,
)
from src.experiment_rubert_tiny2 import (
    CHECKPOINT, EVALUATION_SPLITS, OUTPUT, RECEIPT, SPLIT, TRAIN, VAL, VAL_THRESHOLD,
    calibrated_threshold, gpu_runtime, load_checkpoint, rank_model,
)
from src.experiment_val import input_rows
from src.make_submission import sha256, verify_answer, write_answer
from src.make_vertical_submission import DOTTED_FOLDER, TRANSITIONS, compare_submissions
from src.metrics import evaluate


MODULE = "src.make_rubert_services_submission"
FOLDER = Path("submissions/04_rubert_services")
SIX_EPOCH_FOLDER = Path("submissions/05_rubert_services_six_epochs")
TEST = Path("data/test.csv")


def verify_saved_evaluations():
    train = read_dialogues(TRAIN, labeled=True)
    dev = read_dev(SPLIT / "dev_ids.csv", train)
    val = read_dialogues(VAL, labeled=True)
    results = {}
    for split, rows, expected in (("dev", dev, 0.752147), ("val", val, 0.769451)):
        size, base_f1 = EVALUATION_SPLITS[split]
        ids = {row["chat_id"] for row in rows}
        if len(rows) != size or len(ids) != size:
            raise ValueError(f"{split}: ожидалось {size} уникальных диалогов")
        base_path = OUTPUT / f"{split}_context_dotted_candidates.csv"
        rubert_path = OUTPUT / f"{split}_context_rubert_tiny2.csv"
        baseline = read_predictions(base_path)
        rubert = read_predictions(rubert_path)
        before, standalone = evaluate(rows, baseline), evaluate(rows, rubert)
        if round(before["macro_f1"], 6) != base_f1:
            raise ValueError(f"Контроль версии № 3 расходится на {split}")
        combined = combine(rows, prices_by_id(baseline, ids), prices_by_id(rubert, ids))
        score = evaluate(rows, combined)
        calculated = sum(
            (standalone if vertical == "Services" else before)["by_vertical"][vertical]["f1"]
            for vertical in VERTICALS
        ) / len(VERTICALS)
        actual = score["macro_f1"]
        if not (isclose(actual, calculated, rel_tol=0, abs_tol=1e-12)
                and isclose(actual, expected, rel_tol=0, abs_tol=1e-6)):
            raise ValueError(f"{split}: макро-F1 {actual:.12f}, расчёт {calculated:.12f}")
        print_metrics(f"{split}, версия № 3 + RuBERT в Services", score)
        print(f"Макро-F1 по chat_id {actual:.12f}. По F1 вертикалей {calculated:.12f}.")
        results[split] = {
            "baseline_predictions_sha256": sha256(base_path),
            "rubert_predictions_sha256": sha256(rubert_path),
            "calculated_macro_f1": calculated,
            **score,
        }
    return results


def predict_services(torch, tokenizer, model, rows, threshold):
    ids = {row["chat_id"] for row in rows}
    ranks, candidates = rank_model(torch, tokenizer, model, input_rows(rows))
    return prices_by_id(predictions_at(ranks, threshold), ids), sum(map(len, candidates.values()))


def verify_six_epoch_val(six, torch, tokenizer, model, threshold, report):
    if sha256(VAL) != six.VAL_SHA256:
        raise ValueError("SHA-256 официального val расходится")
    val = read_dialogues(VAL, labeled=True)
    services = [row for row in val if row["vertical"] == "Services"]
    ids = {row["chat_id"] for row in val}
    if (len(val), len(ids), len(services)) != (3621, 3621, 593):
        raise ValueError("Ожидаются 3621 уникальный ID val, из них 593 в Services")
    saved = read_predictions(six.VAL_PREDICTIONS)
    previous = prices_by_id(saved, ids)
    score = evaluate(val, saved)
    if score != report["candidate"]:
        raise ValueError("Сохранённые ответы шести эпох на val расходятся с отчётом")
    replay, _ = predict_services(torch, tokenizer, model, services, threshold)
    differences = [key for key, price in replay.items() if previous[key] != price]
    if differences:
        raise ValueError(f"Ответы Services на val расходятся для {len(differences)} ID. "
                         f"Первый chat_id: {differences[0]}")
    print("Val: все 593 ответа Services воспроизведены посимвольно по chat_id.", flush=True)
    return {"services_exact_matches": len(replay), "predictions_sha256": sha256(six.VAL_PREDICTIONS),
            "report_sha256": sha256(six.VAL_REPORT), **score}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--six-epochs", action="store_true",
                        help="собрать четвёртую отправку со снимком на шесть эпох")
    args = parser.parse_args()
    start = perf_counter()
    if args.six_epochs:
        from src import experiment_rubert_six_epochs as six

        checkpoint, receipt = six.CHECKPOINT, six.RECEIPT
        threshold = calibrated_threshold(checkpoint=checkpoint, receipt_path=receipt)
        val_report = json.loads(six.VAL_REPORT.read_text(encoding="utf-8"))
        if (threshold != six.VAL_THRESHOLD or threshold != val_report["candidate_threshold"]
                or sha256(checkpoint / "model.safetensors") != val_report["checkpoint_sha256"]
                or sha256(receipt) != val_report["calibration_sha256"]):
            raise ValueError("Снимок или фиксированный порог 0.10 расходится с отчётом val")
        baseline_folder, folder = FOLDER, SIX_EPOCH_FOLDER
        loader = six.load_local_snapshot
    else:
        evaluations = verify_saved_evaluations()
        checkpoint, receipt = CHECKPOINT, RECEIPT
        threshold = calibrated_threshold()
        if threshold != VAL_THRESHOLD:
            raise ValueError(f"Ожидается порог {VAL_THRESHOLD:.2f}, сохранён {threshold:.2f}")
        baseline_folder, folder = DOTTED_FOLDER, FOLDER
        loader = load_checkpoint

    torch, transformers = gpu_runtime()
    tokenizer, model = loader(torch, transformers)
    if args.six_epochs:
        evaluations = {"val": verify_six_epoch_val(six, torch, tokenizer, model,
                                                   threshold, val_report)}
    baseline_path = baseline_folder / "answer.csv"
    baseline_run = json.loads((baseline_folder / "run.json").read_text(encoding="utf-8"))
    baseline_sha256 = sha256(baseline_path)
    test_sha256 = sha256(TEST)
    if (baseline_sha256, test_sha256) != (baseline_run["answer_sha256"], baseline_run["test_sha256"]):
        raise ValueError("SHA-256 базового ответа или test расходится с метаданными")

    test = read_dialogues(TEST, labeled=False)
    ids = {row["chat_id"] for row in test}
    services = [row for row in test if row["vertical"] == "Services"]
    service_ids = {row["chat_id"] for row in services}
    if (len(test), len(ids), len(service_ids)) != (3349, 3349, 560):
        raise ValueError("Ожидаются 3349 уникальных ID test, из них 560 в Services")
    baseline = read_predictions(baseline_path)
    verify_answer(baseline_path, test, baseline)
    previous = prices_by_id(baseline, ids)

    replacements, candidate_count = predict_services(torch, tokenizer, model, services, threshold)
    predictions = combine(test, previous, replacements)
    folder.mkdir(parents=True, exist_ok=True)
    answer = folder / "answer.csv"
    write_answer(answer, test, predictions)
    stats = verify_answer(answer, test, predictions)
    current = prices_by_id(read_predictions(answer), ids)
    unchanged = sum(previous[chat_id] == current[chat_id] for chat_id in ids - service_ids)
    if unchanged != 2789:
        raise ValueError(f"Вне Services совпало {unchanged} ответов из 2789")
    changes = compare_submissions(test, previous, current, require_same_services=False)
    answer_sha256 = sha256(answer)
    command = f"{sys.executable} -B -u -X utf8 -m {MODULE}"
    if args.six_epochs:
        command += " --six-epochs"
    metadata = {
        "command": command,
        "selection_after_val": True,
        "baseline_verticals": list(CONTEXT_VERTICALS),
        "rubert_verticals": ["Services"],
        "rubert_checkpoint": checkpoint.as_posix(),
        "rubert_checkpoint_sha256": sha256(checkpoint / "model.safetensors"),
        "calibration_sha256": sha256(receipt),
        "threshold": threshold,
        "generator": f"{find_dotted_candidates.__module__}.{find_dotted_candidates.__name__}",
        "evaluations": evaluations,
        "test_sha256": test_sha256,
        "baseline_answer": baseline_path.as_posix(),
        "baseline_answer_sha256": baseline_sha256,
        "answer": answer.as_posix(),
        "answer_sha256": answer_sha256,
        **stats,
        "non_services_exact_matches": unchanged,
        "services_candidates": candidate_count,
        "changes_by_vertical": changes,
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
    print(f"Вне Services совпали все {unchanged} ответов по chat_id.")
    print(f"Проверено {stats['rows']} строк, {stats['prices']} цен, "
          f"{stats['none']} NONE и {stats['prices_with_commas']} цен с запятой.")
    print(f"{answer} — SHA-256 {answer_sha256}")
    print(f"Метаданные сохранены в {record}. Время {perf_counter() - start:.3f} с.")


if __name__ == "__main__":
    main()
