"""Пересчитать локальную комбинацию сохранённых прогнозов dev и val."""

import json
from time import perf_counter

from src import experiment_rubert_six_epochs as six
from src import experiment_rubert_span_realty as realty
from src import experiment_rubert_tiny2 as rubert
from src import experiment_source_selector as selector
from src import experiment_source_selector_val as selector_val
from src.audit_dev_headroom import RESERVE, RESERVE_SHA256
from src.data_io import read_dialogues, read_predictions
from src.dev_split import read_dev
from src.experiment import print_metrics, score_from_csv
from src.experiment_previous_message_by_vertical import prices_by_id
from src.experiment_rubert_four_epochs import FIXED_FILES
from src.make_submission import sha256
from src.metrics import evaluate


SELECTOR_VERTICALS = ("Transport", "Services")
REPORT = rubert.OUTPUT / "source_selector_routing.json"
SOURCE_HASHES = {
    rubert.OUTPUT / RESERVE: RESERVE_SHA256,
    selector.PREDICTIONS: "6498572b6791d968d2cccb2f07327f7702c894c661633b5c0c1a76fdff61daaa",
    selector_val.RESERVE: selector_val.RESERVE_SHA256,
    selector_val.PREDICTIONS: "9beb2b0db26ce04e30d4597824c20e9deedefc792f0a441e5386d08ce5ee420b",
}


def compare(split, rows, reserve_path, selector_path, expected_rows):
    ids = {row["chat_id"] for row in rows}
    if len(rows) != expected_rows or len(ids) != expected_rows:
        raise ValueError(f"Ожидалось {expected_rows} уникальных диалогов на {split}")
    reserve = read_predictions(reserve_path)
    full = read_predictions(selector_path)
    reserve_scores, full_scores = evaluate(rows, reserve), evaluate(rows, full)
    saved = prices_by_id(reserve, ids)
    chosen = prices_by_id(full, ids)
    combined = [
        {"chat_id": row["chat_id"], "target_price": (
            chosen if row["vertical"] in SELECTOR_VERTICALS else saved
        )[row["chat_id"]]}
        for row in rows
    ]
    path = rubert.OUTPUT / f"{split}_source_selector_routed.csv"
    result = score_from_csv(path, rows, combined)
    for vertical, counts in result["by_vertical"].items():
        source = full_scores if vertical in SELECTOR_VERTICALS else reserve_scores
        if counts != source["by_vertical"][vertical]:
            raise ValueError(f"Метрики {vertical} расходятся с источником на {split}")
    print_metrics(f"{split}, локальная комбинация", result)
    print(f"Резерв {reserve_scores['macro_f1']:.6f}, полный селектор {full_scores['macro_f1']:.6f}.")
    return {"reserve": reserve_scores, "full_selector": full_scores, "routed": result,
            "predictions": path.as_posix(), "predictions_sha256": sha256(path)}


def main():
    start = perf_counter()
    hashes = {**SOURCE_HASHES, rubert.TRAIN: realty.TRAIN_SHA256,
              selector.DEV_IDS: FIXED_FILES[selector.DEV_IDS], rubert.VAL: six.VAL_SHA256}
    realty.verify_hashes(hashes)
    dev = read_dev(selector.DEV_IDS, read_dialogues(rubert.TRAIN, labeled=True))
    val = read_dialogues(rubert.VAL, labeled=True)
    results = {
        "dev": compare("dev", dev, rubert.OUTPUT / RESERVE, selector.PREDICTIONS, 3973),
        "val": compare("val", val, selector_val.RESERVE, selector_val.PREDICTIONS, 3621),
    }
    report = {"selector_verticals": SELECTOR_VERTICALS, "results": results,
              "inputs_sha256": {path.as_posix(): digest for path, digest in hashes.items()},
              "seconds": perf_counter() - start}
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Отчёт в {REPORT}. Время {report['seconds']:.3f} с.")


if __name__ == "__main__":
    main()
