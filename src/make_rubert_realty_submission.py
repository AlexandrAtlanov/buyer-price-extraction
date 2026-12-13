"""Собрать пятую отправку Stepik с прямым извлечением только в Realty."""

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from src import experiment_rubert_span as span
from src import experiment_rubert_span_realty as realty_experiment
from src.audit import print_table
from src.data_io import read_dialogues, read_predictions
from src.experiment_previous_message_by_vertical import prices_by_id
from src.experiment_rubert_six_epochs import VAL_SHA256
from src.experiment_rubert_tiny2 import OUTPUT, VAL, gpu_runtime
from src.make_rubert_services_submission import SIX_EPOCH_FOLDER, TEST
from src.make_submission import sha256, verify_answer, write_answer
from src.make_vertical_submission import compare_submissions
from src.metrics import evaluate


MODULE = "src.make_rubert_realty_submission"
FOLDER = Path("submissions/06_rubert_span_realty")
BASELINE = SIX_EPOCH_FOLDER / "answer.csv"
BASELINE_SHA256 = "7f88022d02c270f76c083279199bdcfbbd36d8cd0d6516e8eda3afb4b4e4661f"
TEST_SHA256 = "65e360217585efa520e1ac7959b6d2a3fab107ea40c38950f76c11f5089b3d4c"
VAL_PREDICTIONS = OUTPUT / "val_rubert_tiny2_span_realty.csv"
VAL_REPORT = OUTPUT / "rubert_tiny2_span_realty_val.json"
VAL_REPORT_SHA256 = "c7dfd12e8f90266fdd71869ec86c1f48a345e5528a2323f270a5d0a3c6d922a7"


def verify_val(predict, receipt):
    realty_experiment.verify_hashes({VAL: VAL_SHA256, VAL_REPORT: VAL_REPORT_SHA256})
    report = json.loads(VAL_REPORT.read_text(encoding="utf-8"))
    if (report["checkpoint_sha256"] != receipt["checkpoint_sha256"]
            or report["calibration_sha256"] != realty_experiment.CALIBRATION_SHA256
            or report["threshold"] != realty_experiment.THRESHOLD):
        raise ValueError("Снимок или порог 0,35 расходится с отчётом val")
    realty_experiment.verify_hashes({VAL_PREDICTIONS: report["predictions_sha256"]})
    val = read_dialogues(VAL, labeled=True)
    ids = {row["chat_id"] for row in val}
    realty = [row for row in val if row["vertical"] == "Realty"]
    if (len(val), len(ids), len(realty)) != (3621, 3621, 687):
        raise ValueError("Ожидаются 3621 уникальный ID val, из них 687 в Realty")
    saved = read_predictions(VAL_PREDICTIONS)
    score = evaluate(val, saved)
    if score != report["candidate"]:
        raise ValueError("Сохранённые ответы на val расходятся с отчётом")
    previous = prices_by_id(saved, ids)
    replay = predict(realty)
    differences = [row["chat_id"] for row in realty
                   if previous[row["chat_id"]] != replay[row["chat_id"]]]
    if differences:
        key = differences[0]
        raise ValueError(f"На val разошлись {len(differences)} ответов Realty. "
                         f"Первый chat_id {key!r}, сохранён {previous[key]!r}, "
                         f"получен {replay[key]!r}")
    print("На val посимвольно воспроизведены все 687 ответов Realty по chat_id.", flush=True)
    return {"realty_exact_matches": len(replay), "data_sha256": VAL_SHA256,
            "predictions_sha256": report["predictions_sha256"],
            "report_sha256": VAL_REPORT_SHA256, **score}


def build():
    start = perf_counter()
    receipt = realty_experiment.read_calibration()
    realty_experiment.verify_hashes({BASELINE: BASELINE_SHA256,
                                    span.CHECKPOINT / "tokenizer.json": span.TOKENIZER_SHA256})
    torch, transformers = gpu_runtime()
    tokenizer, model = span.load_local_snapshot(torch, transformers)
    predict = partial(realty_experiment.predict_realty, torch, tokenizer, model)
    val = verify_val(predict, receipt)

    realty_experiment.verify_hashes({TEST: TEST_SHA256})
    test = read_dialogues(TEST, labeled=False)
    ids = {row["chat_id"] for row in test}
    realty = [row for row in test if row["vertical"] == "Realty"]
    realty_ids = {row["chat_id"] for row in realty}
    if (len(test), len(ids), len(realty_ids)) != (3349, 3349, 580):
        raise ValueError("Ожидаются 3349 уникальных ID test, из них 580 в Realty")
    baseline = read_predictions(BASELINE)
    verify_answer(BASELINE, test, baseline)
    previous = prices_by_id(baseline, ids)
    replacements = predict(realty)
    predictions = [{"chat_id": row["chat_id"], "target_price": (
        replacements if row["vertical"] == "Realty" else previous
    )[row["chat_id"]]} for row in test]

    answer, record = FOLDER / "answer.csv", FOLDER / "run.json"
    FOLDER.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=FOLDER) as tmp:
        pending_answer = Path(tmp) / answer.name
        stats = write_answer(pending_answer, test, predictions)
        current = prices_by_id(read_predictions(pending_answer), ids)
        unchanged = sum(previous[key] == current[key] for key in ids - realty_ids)
        if unchanged != 2769:
            raise ValueError(f"Вне Realty совпало {unchanged} ответов из 2769")
        changes = compare_submissions(test, previous, current)
        answer_sha256 = sha256(pending_answer)
        python = sys.executable.replace("'", "''")
        metadata = {
            "command": f"& '{python}' -B -u -X utf8 -m {MODULE}",
            "checkpoint": span.CHECKPOINT.as_posix(),
            "checkpoint_sha256": receipt["checkpoint_sha256"],
            "calibration_sha256": realty_experiment.CALIBRATION_SHA256,
            "threshold": realty_experiment.THRESHOLD,
            "val": val,
            "test_sha256": TEST_SHA256,
            "baseline_answer": BASELINE.as_posix(),
            "baseline_answer_sha256": BASELINE_SHA256,
            "baseline_stepik_macro_f1": 0.78782,
            "answer": answer.as_posix(),
            "answer_sha256": answer_sha256,
            **stats,
            "outside_realty_exact_matches": unchanged,
            "changes_by_vertical": changes,
        }
        if answer.exists() and sha256(answer) != answer_sha256:
            raise ValueError(f"Уже сохранённый ответ расходится с результатом сборки: {answer}")
        if record.exists() and json.loads(record.read_text(encoding="utf-8")) != metadata:
            raise ValueError(f"Уже сохранённые метаданные расходятся с результатом: {record}")
        pending_record = Path(tmp) / record.name
        pending_record.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
        if not answer.exists():
            pending_answer.replace(answer)
        if not record.exists():
            pending_record.replace(record)

    print_table(("Вертикаль", "Всего", "Изменилось", "NONE → цена", "Цена → NONE",
                 "Цена → другая цена"), [
        (vertical, counts["rows"], counts["changed"], counts["none_to_price"],
         counts["price_to_none"], counts["price_to_other_price"])
        for vertical, counts in changes.items()
    ])
    print(f"Вне Realty посимвольно совпали все {unchanged} ответов по chat_id.")
    print(f"Проверено {stats['rows']} строк, {stats['prices']} цен, "
          f"{stats['none']} NONE и {stats['prices_with_commas']} цен с запятой.")
    print(f"{answer} — SHA-256 {answer_sha256}")
    print(f"Метаданные сохранены в {record}. Время {perf_counter() - start:.3f} с.")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    build()


if __name__ == "__main__":
    main()
