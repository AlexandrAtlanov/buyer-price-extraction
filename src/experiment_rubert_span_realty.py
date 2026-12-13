"""Проверить прямое извлечение только в Realty относительно четвёртой отправки."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from src import experiment_rubert_six_epochs as six
from src import experiment_rubert_span as span
from src import experiment_rubert_tiny2 as rubert
from src.audit import print_table
from src.candidates_dotted import find_dotted_candidates
from src.data_io import NONE, read_dialogues, read_predictions
from src.dev_split import read_dev
from src.experiment import print_metrics, score_from_csv
from src.experiment_context import predictions_at, report_changes
from src.experiment_previous_message_by_vertical import prices_by_id
from src.experiment_rubert_four_epochs import FIXED_FILES
from src.experiment_val import input_rows
from src.make_submission import sha256
from src.metrics import evaluate


THRESHOLD = 0.35
CALIBRATION_SHA256 = "4ab66b7f213fa182e0833177166579555564071f6a9060df72ffd0518a9f7d72"
DEV_SPAN_SHA256 = "32d4dbb4059de5f94584883c568290292f305eb8828957bbf5dcca4969363110"
VAL_CONTROL_SHA256 = "a9eaa7d7b12316a2c63abf12dc04fd174a23814bbbc6407bc6939f3f0b2ddf5f"
TRAIN_SHA256 = "5a6312e4e1d2df940e194647ea6775b120170caf9e820641b8490e01b34e3d70"


def verify_hashes(files):
    for path, digest in files.items():
        if sha256(path) != digest:
            raise ValueError(f"SHA-256 зафиксированного файла расходится для {path}")


def read_calibration():
    verify_hashes({span.RECEIPT: CALIBRATION_SHA256})
    receipt = json.loads(span.RECEIPT.read_text(encoding="utf-8"))
    if (receipt["threshold"] != THRESHOLD or any(
            receipt[key] != value for key, value in span.calibration_identity().items())):
        raise ValueError("Порог 0,35 расходится с сохранённой калибровкой или снимком")
    return receipt


def predict_realty(torch, tokenizer, model, rows):
    ranks = span.rank_dialogues(torch, tokenizer, model, input_rows(rows))
    ids = {row["chat_id"] for row in rows}
    return prices_by_id(predictions_at(ranks, THRESHOLD), ids)


def compare(split, rows, control, before, realty_prices, expected_outside, path):
    predictions = [
        {"chat_id": row["chat_id"], "target_price": (
            realty_prices if row["vertical"] == "Realty" else control
        )[row["chat_id"]]}
        for row in rows
    ]
    after = score_from_csv(path, rows, predictions)
    saved = read_predictions(path)
    current = prices_by_id(saved, control.keys())
    outside_ids = {row["chat_id"] for row in rows if row["vertical"] != "Realty"}
    outside = sum(current[key] == control[key] for key in outside_ids)
    if outside != expected_outside:
        raise ValueError(f"Вне Realty совпало {outside} ответов из {expected_outside}")
    if split == "dev" and round(after["macro_f1"], 6) != 0.783590:
        raise ValueError("Макро-F1 комбинации на dev расходится с ожидаемым 0,783590")

    print(f"Вне Realty посимвольно совпали {outside} из {expected_outside} ответов.")
    print_metrics(f"{split}, четвёртая отправка", before)
    print_metrics(f"{split}, прямое извлечение в Realty", after)
    baseline = [{"chat_id": key, "target_price": price} for key, price in control.items()]
    realty = report_changes(rows, baseline, saved, before, after)["Realty"]
    exact_changes = []
    positive = [row for row in rows if row["vertical"] == "Realty" and row["target"] != NONE]
    for row in positive:
        key, target = row["chat_id"], row["target"]
        old, new = control[key], current[key]
        if (old == target) != (new == target):
            exact_changes.append({
                "chat_id": key, "change": "gained" if new == target else "lost",
                "target": target, "control": old, "candidate": new,
            })
    realty["exact_changes"] = exact_changes
    if split == "dev":
        missing = {
            row["chat_id"] for row in positive
            if not any(candidate.fragment == row["target"]
                       for candidate in find_dotted_candidates(row["payload"]))
        }
        gained = {row["chat_id"] for row in exact_changes if row["change"] == "gained"}
        recovered = len(missing & gained)
        realty["outside_control_candidates"] = {"rows": len(missing), "gained": recovered}
        print(f"В Realty у {recovered} из {len(gained)} приобретённых ответов эталона "
              f"не было среди кандидатов контроля. Всего таких диалогов {len(missing)}.")
    else:
        print_table(("chat_id", "Точное совпадение", "Эталон", "Контроль", "Кандидат"), [
            (row["chat_id"], "приобретено" if row["change"] == "gained" else "потеряно",
             row["target"], row["control"], row["candidate"]) for row in exact_changes
        ])
    delta = after["macro_f1"] - before["macro_f1"]
    print(f"Δ макро-F1 {delta:+.9f}.")
    return {"control": before, "candidate": after, "realty": realty,
            "outside_realty_exact_matches": outside, "delta_macro_f1": delta}


def run(split):
    start = perf_counter()
    receipt = read_calibration()

    if split == "dev":
        dev_ids = rubert.SPLIT / "dev_ids.csv"
        verify_hashes({rubert.TRAIN: TRAIN_SHA256, dev_ids: FIXED_FILES[dev_ids],
                       span.BASELINE: span.BASELINE_SHA256, span.PREDICTIONS: DEV_SPAN_SHA256})
        rows = read_dev(dev_ids, read_dialogues(rubert.TRAIN, labeled=True))
        control_path, macro = span.BASELINE, 0.774116
        expected_realty, expected_outside = 911, 3062
    else:
        verify_hashes({rubert.VAL: six.VAL_SHA256, six.VAL_PREDICTIONS: VAL_CONTROL_SHA256,
                       span.CHECKPOINT / "tokenizer.json": span.TOKENIZER_SHA256})
        rows = read_dialogues(rubert.VAL, labeled=True)
        control_path, macro = six.VAL_PREDICTIONS, 0.777535
        expected_realty, expected_outside = 687, 2934

    realty = [row for row in rows if row["vertical"] == "Realty"]
    if len(realty) != expected_realty or len(rows) - len(realty) != expected_outside:
        raise ValueError(f"Ожидалось {expected_realty} диалогов Realty и {expected_outside} остальных")
    control = read_predictions(control_path)
    before = evaluate(rows, control)
    if round(before["macro_f1"], 6) != macro:
        raise ValueError(f"Макро-F1 четвёртой отправки на {split} расходится")
    ids = {row["chat_id"] for row in rows}
    realty_ids = {row["chat_id"] for row in realty}
    control_prices = prices_by_id(control, ids)
    if split == "dev":
        saved = prices_by_id(read_predictions(span.PREDICTIONS), ids)
        realty_prices = {key: saved[key] for key in realty_ids}
    else:
        print(f"Прямое извлечение для {len(realty)} диалогов Realty. Порог {THRESHOLD:.2f}.")
        torch, transformers = rubert.gpu_runtime()
        tokenizer, model = span.load_local_snapshot(torch, transformers)
        realty_prices = predict_realty(torch, tokenizer, model, realty)

    csv_path = rubert.OUTPUT / f"{split}_rubert_tiny2_span_realty.csv"
    report_path = rubert.OUTPUT / f"rubert_tiny2_span_realty_{split}.json"
    with TemporaryDirectory(dir=rubert.OUTPUT) as tmp:
        pending_csv = Path(tmp) / csv_path.name
        pending_report = pending_csv.with_name(report_path.name)
        report = compare(split, rows, control_prices, before, realty_prices,
                         expected_outside, pending_csv)
        report.update({"threshold": THRESHOLD, "checkpoint_sha256": receipt["checkpoint_sha256"],
                       "calibration_sha256": CALIBRATION_SHA256,
                       "control_predictions_sha256": sha256(control_path),
                       "predictions_sha256": sha256(pending_csv), "seconds": perf_counter() - start})
        pending_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                  encoding="utf-8")
        pending_csv.replace(csv_path)
        pending_report.replace(report_path)
    print(f"Предсказания в {csv_path}. Отчёт в {report_path}. Время {report['seconds']:.3f} с.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "val"))
    run(parser.parse_args().split)


if __name__ == "__main__":
    main()
