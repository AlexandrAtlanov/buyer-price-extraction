"""Сравнить четыре эпохи RuBERT с двумя в Services на фиксированном dev."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from src import experiment_rubert_tiny2 as rubert
from src.audit import print_table
from src.data_io import NONE, read_dialogues, read_predictions
from src.dev_split import read_dev
from src.experiment import print_metrics, score_from_csv
from src.experiment_context import predictions_at, report_changes
from src.experiment_previous_message import fit_and_calibration, read_settings
from src.experiment_previous_message_by_vertical import combine, prices_by_id
from src.experiment_val import input_rows
from src.make_submission import sha256
from src.metrics import evaluate


EPOCHS = 4
CHECKPOINT = Path("weights/rubert_tiny2_four_epochs")
RECEIPT = rubert.OUTPUT / "rubert_tiny2_four_epochs_calibration.json"
PREDICTIONS = rubert.OUTPUT / "dev_rubert_tiny2_four_epochs_services.csv"
REPORT = rubert.OUTPUT / "rubert_tiny2_four_epochs_dev.json"
TRAIN_LOG = Path("runs/rubert_tiny2_four_epochs/train.log")
REFERENCE_BATCH_ORDER = (
    "a0a2a8f934de0c9237c72e4e2bebef770084860d42243d0b4453f46284500f71",
    "50127d93737c887ac57d9c6290ba9c4065cfd1783c498d4c5684b5cee4f7fd24",
)
FIXED_FILES = {
    rubert.BASE_SNAPSHOT: "2489190dc68e9caa4db8cfb24f888eed86b9822c15feb99cfbe5ad54c2e42502",
    rubert.CALIBRATION_IDS: "5e7a7fcd82d053eb095392fe071cfb7c1287672f019da879337277721ed0d783",
    rubert.SPLIT / "rest_ids.csv": "d79422539c3803a5dfaf30a8ed1f1956059374bfe39bc2c3e06e3d4e450c7710",
    rubert.SPLIT / "dev_ids.csv": "8f7b8d87345953ba59cb2d556c517a1cecd70cdc015670bd61b0b5d215798934",
}


def verify_reference():
    original = json.loads((rubert.CHECKPOINT / "run.json").read_text(encoding="utf-8"))
    if any(original[key] != value for key, value in rubert.CONFIG.items()):
        raise ValueError("Настройки исходного обучения RuBERT расходятся")
    for path, digest in {**FIXED_FILES, rubert.TRAIN: original["train_sha256"]}.items():
        if sha256(path) != digest:
            raise ValueError(f"SHA-256 зафиксированных данных расходится для {path}")
    threshold = rubert.calibrated_threshold()
    if threshold != rubert.VAL_THRESHOLD:
        raise ValueError(
            f"Ожидается исходный порог {rubert.VAL_THRESHOLD:.2f}, сохранён {threshold:.2f}"
        )
    return threshold


def verify_four_epoch_fit():
    run = json.loads((CHECKPOINT / "run.json").read_text(encoding="utf-8"))
    config = {**rubert.CONFIG, "epochs": EPOCHS}
    if any(run[key] != value for key, value in config.items()):
        raise ValueError("Настройки нового снимка RuBERT расходятся")
    if run["train_sha256"] != sha256(rubert.TRAIN):
        raise ValueError("SHA-256 train расходится с новым снимком")
    stats = run["epoch_stats"]
    if (len(stats) != EPOCHS
            or tuple(epoch["batch_order_sha256"] for epoch in stats[:2]) != REFERENCE_BATCH_ORDER
            or any(epoch["steps"] != 1123 or epoch["learning_rates"] != [rubert.LEARNING_RATE]
                   for epoch in stats)):
        raise ValueError("Порядок батчей или learning rate нового прогона расходятся")
    return stats


def evaluate_dev(torch, transformers, dev, control_threshold, threshold):
    ids = {row["chat_id"] for row in dev}
    services = [row for row in dev if row["vertical"] == "Services"]
    service_ids = {row["chat_id"] for row in services}
    if (len(dev), len(ids), len(service_ids)) != (3973, 3973, 870):
        raise ValueError("Ожидаются 3973 уникальных ID dev, из них 870 в Services")
    inputs = input_rows(services)
    control_tokenizer, control_model = rubert.load_checkpoint(torch, transformers)
    control_ranks, control_candidates = rubert.rank_model(
        torch, control_tokenizer, control_model, inputs
    )
    del control_model
    tokenizer, model = rubert.load_checkpoint(torch, transformers, CHECKPOINT)
    ranks, candidates = rubert.rank_model(torch, tokenizer, model, inputs)
    if candidates != control_candidates or candidates.keys() != service_ids:
        raise ValueError("Списки кандидатов Services на dev расходятся")
    control_prices = prices_by_id(predictions_at(control_ranks, control_threshold), service_ids)
    saved = prices_by_id(read_predictions(rubert.OUTPUT / "dev_context_rubert_tiny2.csv"), ids)
    if any(control_prices[chat_id] != saved[chat_id] for chat_id in service_ids):
        raise ValueError("Контроль не воспроизвёл сохранённые ответы RuBERT в Services")
    baseline = read_predictions(rubert.OUTPUT / "dev_context_dotted_candidates.csv")
    baseline_prices = prices_by_id(baseline, ids)
    control = combine(dev, baseline_prices, control_prices)
    before = evaluate(dev, control)
    if round(before["macro_f1"], 6) != 0.752147:
        raise ValueError("Контрольный макро-F1 dev расходится")
    prices = prices_by_id(predictions_at(ranks, threshold), service_ids)
    predictions = combine(dev, baseline_prices, prices)
    after = score_from_csv(PREDICTIONS, dev, predictions)
    print_metrics("Dev, RuBERT 2 эпохи в Services", before)
    print_metrics("Dev, RuBERT 4 эпохи в Services", after)
    first = [
        sum(row["target"] != NONE and scores[row["chat_id"]][0] == row["target"]
            for row in services)
        for scores in (control_ranks, ranks)
    ]
    print_table(("Точные первые места до порога", "2 эпохи", "4 эпохи"),
                [("Services", *first)])
    changes = report_changes(dev, control, predictions, before, after)
    changed = sum(control_prices[chat_id] != prices[chat_id] for chat_id in service_ids)
    delta = after["macro_f1"] - before["macro_f1"]
    print(f"Services: {changed}/{len(services)} ответов изменилось. Δ макро-F1 {delta:+.9f}.")
    return {"control": before, "four_epochs": after, "services": {
        **changes["Services"], "changed": changed,
        "first_before": first[0], "first_after": first[1],
    }, "delta_macro_f1": delta}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "calibrate", "dev"))
    stage = parser.parse_args().stage
    start = perf_counter()
    control_threshold = verify_reference()
    if stage != "fit":
        stats = verify_four_epoch_fit()
        print(f"Первые две эпохи: порядок батчей совпал, learning rate {rubert.LEARNING_RATE:g} "
              "на каждом шаге, как в исходном запуске.")
    if stage == "dev":
        threshold = rubert.calibrated_threshold(checkpoint=CHECKPOINT, receipt_path=RECEIPT)
        print(f"Пороги dev: 2 эпохи {control_threshold:.2f}, 4 эпохи {threshold:.2f}.")
    torch, transformers = rubert.gpu_runtime()
    train = read_dialogues(rubert.TRAIN, labeled=True)
    if stage in ("fit", "calibrate"):
        rest = read_dev(rubert.SPLIT / "rest_ids.csv", train)
        fit_rows, calibration_rows = fit_and_calibration(rest, read_settings(rubert.BASE_SNAPSHOT))
    if stage == "fit":
        TRAIN_LOG.parent.mkdir(parents=True, exist_ok=True)
        with TRAIN_LOG.open("a", encoding="utf-8", newline="\n") as log:
            rubert.fit(torch, transformers, fit_rows, epoch_log=log, epochs=EPOCHS,
                       checkpoint=CHECKPOINT, reference_order=REFERENCE_BATCH_ORDER)
    elif stage == "calibrate":
        tokenizer, model = rubert.load_checkpoint(torch, transformers, CHECKPOINT)
        rubert.calibrate(torch, tokenizer, model, calibration_rows,
                         checkpoint=CHECKPOINT, receipt_path=RECEIPT)
    else:
        dev = read_dev(rubert.SPLIT / "dev_ids.csv", train)
        report = evaluate_dev(torch, transformers, dev, control_threshold, threshold)
        report.update({
            "control_threshold": control_threshold, "four_epochs_threshold": threshold,
            "first_two_batch_orders_match": True, "first_two_learning_rates_match": True,
            "control_learning_rate": rubert.LEARNING_RATE, "epoch_stats": stats,
            "checkpoint_sha256": sha256(CHECKPOINT / "model.safetensors"),
            "calibration_sha256": sha256(RECEIPT), "seconds": perf_counter() - start,
        })
        REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Предсказания в {PREDICTIONS}. Отчёт в {REPORT}.")
    print(f"Этап {stage}: {perf_counter() - start:.3f} с.")


if __name__ == "__main__":
    main()
