"""Измерить потери RuBERT по эпохам и сравнить 2, 4 и 6 эпох в Services."""

import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter

from src import experiment_rubert_four_epochs as four
from src import experiment_rubert_tiny2 as rubert
from src.audit import print_table
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions
from src.dev_split import read_dev
from src.experiment import print_metrics, score_from_csv
from src.experiment_context import predictions_at, report_changes
from src.experiment_previous_message import fit_and_calibration, read_settings
from src.experiment_previous_message_by_vertical import combine, prices_by_id
from src.experiment_val import input_rows
from src.make_rubert_services_submission import FOLDER as CONTROL_FOLDER
from src.make_submission import sha256
from src.metrics import evaluate
from src.rubert_candidate_inputs import best_candidate, candidate_label


EPOCHS = 6
CHECKPOINT = Path("weights/rubert_tiny2_six_epochs")
RECEIPT = rubert.OUTPUT / "rubert_tiny2_six_epochs_calibration.json"
PREDICTIONS = rubert.OUTPUT / "dev_rubert_tiny2_six_epochs_services.csv"
REPORT = rubert.OUTPUT / "rubert_tiny2_six_epochs_dev.json"
VAL_PREDICTIONS = rubert.OUTPUT / "val_rubert_tiny2_six_epochs_services.csv"
VAL_REPORT = rubert.OUTPUT / "rubert_tiny2_six_epochs_val.json"
VAL_THRESHOLD = 0.10
VAL_SHA256 = "19d424038a373db9539ddcbbd61371c309a034bc66d46dbd2610403ff60823e6"
RUN = Path("runs/rubert_tiny2_six_epochs")
CALIBRATION_COUNTS = {"Goods": 946, "Transport": 1093, "Realty": 821, "Services": 1549}
LOSS_COLUMNS = {vertical: f"calibration_loss_{vertical.lower()}" for vertical in VERTICALS}
TABLE_FIELDS = ("epoch", "train_loss", "calibration_loss", *LOSS_COLUMNS.values(),
                "services_first", "calibration_seconds")


def prepare_calibration(tokenizer, rows):
    groups, encoded = rubert.encode_rows(tokenizer, input_rows(rows))
    labels = []
    verticals = []
    for row in rows:
        candidates = groups[row["chat_id"]]
        labels.extend(candidate_label(candidate, row["target"]) for candidate in candidates)
        verticals.extend([row["vertical"]] * len(candidates))
    if {vertical: verticals.count(vertical) for vertical in VERTICALS} != CALIBRATION_COUNTS:
        raise ValueError("Число кандидатов на зафиксированной calibration расходится")
    return groups, encoded, labels, verticals


def calibration_metrics(torch, tokenizer, model, rows, prepared):
    groups, encoded, labels, verticals = prepared
    losses = {vertical: [] for vertical in VERTICALS}
    probabilities = []
    model.eval()
    try:
        with torch.random.fork_rng(devices=[0]), torch.inference_mode():
            for offset in range(0, len(encoded), rubert.BATCH_SIZE):
                end = offset + rubert.BATCH_SIZE
                batch = rubert.batch_tensors(torch, tokenizer, encoded[offset:end])
                logits = model(**batch).logits
                targets = torch.tensor(labels[offset:end], device=logits.device)
                batch_losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
                for vertical, loss in zip(verticals[offset:end], batch_losses.tolist(), strict=True):
                    if not math.isfinite(loss):
                        raise FloatingPointError(f"Неконечный calibration loss для {vertical}")
                    losses[vertical].append(loss)
                probabilities.extend(logits.softmax(dim=1)[:, 1].tolist())
    finally:
        model.train()
    first = offset = 0
    for row in rows:
        candidates = groups[row["chat_id"]]
        end = offset + len(candidates)
        if row["vertical"] == "Services" and row["target"] != NONE:
            winner, _ = best_candidate(candidates, probabilities[offset:end])
            first += winner == row["target"]
        offset = end
    sums = {vertical: math.fsum(values) for vertical, values in losses.items()}
    return {"calibration_loss": math.fsum(sums.values()) / len(labels),
            **{LOSS_COLUMNS[vertical]: total / len(losses[vertical])
               for vertical, total in sums.items()}, "services_first": first}


def save_loss_plot(figure, rows, path):
    axes = figure.subplots()
    epochs = [row["epoch"] for row in rows]
    for column, label in (
        ("train_loss", "Train"),
        ("calibration_loss", "Calibration, все вертикали"),
        ("calibration_loss_services", "Calibration, Services"),
    ):
        axes.plot(epochs, [row[column] for row in rows], marker="o", label=label)
    axes.set(xlabel="Эпоха", ylabel="Средний cross-entropy loss", xticks=epochs)
    axes.grid(alpha=0.25)
    axes.legend()
    figure.savefig(path, dpi=150)


def read_epoch_metrics():
    with (RUN / "epoch_metrics.csv").open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if reader.fieldnames != list(TABLE_FIELDS):
            raise ValueError("Неверные столбцы epoch_metrics.csv")
        rows = [{key: int(row[key]) if key in ("epoch", "services_first") else float(row[key])
                 for key in TABLE_FIELDS} for row in reader]
    if [row["epoch"] for row in rows] != list(range(1, EPOCHS + 1)):
        raise ValueError("В epoch_metrics.csv ожидаются эпохи с первой по шестую")
    if any(not math.isfinite(value) for row in rows for value in row.values()):
        raise ValueError("В epoch_metrics.csv найдены неконечные значения")
    return rows


def plot_saved_losses():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    history = read_epoch_metrics()
    figure = Figure(figsize=(7, 4), layout="constrained")
    FigureCanvasAgg(figure)
    path = RUN / "loss.png"
    save_loss_plot(figure, history, path)
    print(f"График по {len(history)} эпохам сохранён в {path}.")


def fit_with_calibration(torch, transformers, fit_rows, calibration, order):
    if CHECKPOINT.exists():
        raise FileExistsError(CHECKPOINT)
    RUN.mkdir(parents=True, exist_ok=True)
    prepared = None
    with ((RUN / "train.log").open("w", encoding="utf-8", newline="\n") as log,
          (RUN / "epoch_metrics.csv").open("w", encoding="utf-8", newline="") as table):
        writer = csv.DictWriter(table, fieldnames=TABLE_FIELDS)
        writer.writeheader()

        def after_epoch(tokenizer, model, stats):
            nonlocal prepared
            start = perf_counter()
            print(f"Calibration после эпохи {stats['epoch']}...", flush=True)
            if prepared is None:
                prepared = prepare_calibration(tokenizer, calibration)
            metrics = calibration_metrics(torch, tokenizer, model, calibration, prepared)
            row = {"epoch": stats["epoch"], "train_loss": stats["mean_loss"], **metrics,
                   "calibration_seconds": perf_counter() - start}
            writer.writerow(row)
            table.flush()
            summary = (f"Calibration {row['epoch']}/{EPOCHS}: "
                       f"loss {row['calibration_loss']:.6f}, "
                       f"Services loss {row['calibration_loss_services']:.6f}, "
                       f"точных первых Services {row['services_first']}, "
                       f"время {row['calibration_seconds']:.3f} с.")
            print(summary, flush=True)
            print(summary, file=log, flush=True)

        rubert.fit(torch, transformers, fit_rows, epoch_log=log, epochs=EPOCHS,
                   checkpoint=CHECKPOINT, reference_order=order, on_epoch_end=after_epoch)


def verify_six_epoch_fit(order):
    run = json.loads((CHECKPOINT / "run.json").read_text(encoding="utf-8"))
    config = {**rubert.CONFIG, "epochs": EPOCHS}
    stats = run["epoch_stats"]
    if (any(run[key] != value for key, value in config.items())
            or run["train_sha256"] != sha256(rubert.TRAIN)
            or len(stats) != EPOCHS
            or tuple(row["batch_order_sha256"] for row in stats[:len(order)]) != order
            or any(row["steps"] != 1123 or row["learning_rates"] != [rubert.LEARNING_RATE]
                   for row in stats)):
        raise ValueError("Настройки, порядок батчей или LR нового прогона расходятся")
    return stats


def load_local_snapshot(torch, transformers):
    from safetensors import safe_open

    snapshot = CHECKPOINT.resolve(strict=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model, loading = transformers.AutoModelForSequenceClassification.from_pretrained(
        snapshot, local_files_only=True, use_safetensors=True, output_loading_info=True,
    )
    problems = {key: value for key, value in loading.items() if value}
    if problems:
        raise ValueError(f"Снимок загружен с расхождениями: {problems}")
    head_shapes = {"classifier.weight": (2, model.config.hidden_size), "classifier.bias": (2,)}
    params = model.state_dict()
    with safe_open(snapshot / "model.safetensors", framework="pt", device="cpu") as weights:
        for name, shape in head_shapes.items():
            saved = weights.get_tensor(name)
            actual = params[name].detach().cpu()
            if (saved.shape != shape or saved.dtype != torch.float32
                    or actual.dtype != saved.dtype or not torch.equal(actual, saved)):
                raise ValueError(f"Загруженный тензор головы расходится со снимком: {name}")
    return tokenizer, model.to(device="cuda:0", dtype=torch.float32)


def check_local_snapshot(torch, tokenizer, model, stats):
    history = read_epoch_metrics()
    if any(row["train_loss"] != epoch["mean_loss"]
           for row, epoch in zip(history, stats, strict=True)):
        raise ValueError("Train loss в epoch_metrics.csv расходится с метаданными снимка")
    row = {"chat_id": "checkpoint_check", "vertical": "Services", "payload": [
        {"side": True, "text": "Какой у вас бюджет?"},
        {"side": False, "text": "За 3 000 ₽ договоримся?"},
    ]}
    _, encoded = rubert.encode_rows(tokenizer, [row])
    model.eval()
    with torch.inference_mode():
        logits = model(**rubert.batch_tensors(torch, tokenizer, encoded[:1])).logits
        if logits.shape != (1, 2) or not torch.isfinite(logits).all().item():
            raise ValueError("Пробный forward снимка не вернул две конечные оценки")
    print(f"Проверен локальный снимок {CHECKPOINT.resolve()}. "
          f"SHA-256 весов {sha256(CHECKPOINT / 'model.safetensors')}.")
    print("Оба тензора головы совпали с файлом, пробный forward прошёл, "
          f"метаданные и CSV содержат все {len(history)} эпох.")


def evaluate_six_epochs(torch, transformers, dev, thresholds):
    ids = {row["chat_id"] for row in dev}
    services = [row for row in dev if row["vertical"] == "Services"]
    service_ids = {row["chat_id"] for row in services}
    if (len(dev), len(ids), len(service_ids)) != (3973, 3973, 870):
        raise ValueError("Ожидаются 3973 уникальных ID dev, из них 870 в Services")
    baseline = prices_by_id(read_predictions(rubert.OUTPUT / "dev_context_dotted_candidates.csv"), ids)
    two = prices_by_id(read_predictions(rubert.OUTPUT / "dev_context_rubert_tiny2.csv"), ids)
    previous_four = read_predictions(four.PREDICTIONS)
    four_prices = prices_by_id(previous_four, ids)
    four_report = json.loads(four.REPORT.read_text(encoding="utf-8"))
    if (four_report["calibration_sha256"] != sha256(four.RECEIPT)
            or four_report["checkpoint_sha256"] != sha256(four.CHECKPOINT / "model.safetensors")
            or (four_report["control_threshold"], four_report["four_epochs_threshold"])
            != thresholds[:2]):
        raise ValueError("Отчёт четырёх эпох расходится со снимком или порогами")
    control = combine(dev, baseline, two)
    control_score = evaluate(dev, control)
    four_score = evaluate(dev, previous_four)
    if (control_score != four_report["control"] or four_score != four_report["four_epochs"]
            or any(four_prices[key] != baseline[key] for key in ids - service_ids)):
        raise ValueError("Сохранённые ответы 2 и 4 эпох расходятся с отчётом")

    tokenizer, model = load_local_snapshot(torch, transformers)
    ranks, _ = rubert.rank_model(torch, tokenizer, model, input_rows(services))
    six = prices_by_id(predictions_at(ranks, thresholds[2]), service_ids)
    six_score = score_from_csv(PREDICTIONS, dev, combine(dev, baseline, six))
    archive = four_report["services"]
    first = (archive["first_before"], archive["first_after"], sum(
        row["target"] != NONE and ranks[row["chat_id"]][0] == row["target"]
        for row in services
    ))
    false_prices = tuple(sum(
        row["target"] == NONE and prices[row["chat_id"]] != NONE for row in services
    ) for prices in (two, four_prices, six))
    if false_prices[:2] != (archive["false_before"], archive["false_after"]):
        raise ValueError("Число цен при NONE для 2 и 4 эпох расходится с отчётом")
    results = [
        {"epochs": epochs, "threshold": threshold, "services_first": exact_first,
         "services_false_prices": false, **score}
        for epochs, threshold, exact_first, false, score in
        zip((2, 4, 6), thresholds, first, false_prices, (control_score, four_score, six_score),
            strict=True)
    ]
    print_metrics("Dev, RuBERT 6 эпох в Services", six_score)
    print_table(("Эпох", "Порог", "F1 Services", "Точные первые Services",
                 "Цены при NONE в Services", "Макро-F1"), [
        (row["epochs"], f"{row['threshold']:.2f}", f"{row['by_vertical']['Services']['f1']:.6f}",
         row["services_first"], row["services_false_prices"], f"{row['macro_f1']:.6f}")
        for row in results
    ])
    return results


def evaluate_val(torch, transformers, val, control_threshold, threshold):
    ids = {row["chat_id"] for row in val}
    services = [row for row in val if row["vertical"] == "Services"]
    service_ids = {row["chat_id"] for row in services}
    if (len(val), len(ids), len(service_ids)) != (3621, 3621, 593):
        raise ValueError("Ожидаются 3621 уникальный ID val, из них 593 в Services")
    control_run = json.loads((CONTROL_FOLDER / "run.json").read_text(encoding="utf-8"))
    control_eval = control_run["evaluations"]["val"]
    baseline_path = rubert.OUTPUT / "val_context_dotted_candidates.csv"
    two_path = rubert.OUTPUT / "val_context_rubert_tiny2.csv"
    if (sha256(baseline_path) != control_eval["baseline_predictions_sha256"]
            or sha256(two_path) != control_eval["rubert_predictions_sha256"]):
        raise ValueError("SHA-256 сохранённых предсказаний контроля на val расходятся")
    baseline = prices_by_id(read_predictions(baseline_path), ids)
    two = prices_by_id(read_predictions(two_path), ids)
    control = combine(val, baseline, two)
    control_prices = prices_by_id(control, ids)
    before = evaluate(val, control)
    if any(value != control_eval[key] for key, value in before.items()):
        raise ValueError("Контрольная метрика действующей комбинации на val расходится")

    inputs = input_rows(services)
    tokenizer, model = rubert.load_checkpoint(torch, transformers)
    control_ranks, control_candidates = rubert.rank_model(torch, tokenizer, model, inputs)
    del model
    replay = prices_by_id(predictions_at(control_ranks, control_threshold), service_ids)
    if any(replay[chat_id] != two[chat_id] for chat_id in service_ids):
        raise ValueError("Контроль не воспроизвёл сохранённые ответы Services на val")
    tokenizer, model = load_local_snapshot(torch, transformers)
    ranks, candidates = rubert.rank_model(torch, tokenizer, model, inputs)
    if candidates != control_candidates or candidates.keys() != service_ids:
        raise ValueError("Списки кандидатов Services на val расходятся")
    prices = prices_by_id(predictions_at(ranks, threshold), service_ids)
    after = score_from_csv(VAL_PREDICTIONS, val, combine(val, control_prices, prices))
    predictions = read_predictions(VAL_PREDICTIONS)
    current = prices_by_id(predictions, ids)
    unchanged = sum(control_prices[key] == current[key] for key in ids - service_ids)
    if unchanged != 3028:
        raise ValueError(f"Вне Services совпало {unchanged} ответов из 3028")
    print(f"Контроль воспроизведён для 593 Services. Вне Services совпало {unchanged} ответов.")
    print_metrics("Val, контроль с RuBERT 2 эпохи", before)
    print_metrics("Val, кандидат с RuBERT 6 эпох", after)
    ranking = []
    for model_ranks, cutoff, score in (
        (control_ranks, control_threshold, before),
        (ranks, threshold, after),
    ):
        correct = [
            model_ranks[row["chat_id"]][1] for row in services
            if row["target"] != NONE and model_ranks[row["chat_id"]][0] == row["target"]
        ]
        cut = sum(probability < cutoff for probability in correct)
        if len(correct) - cut != score["by_vertical"]["Services"]["C"]:
            raise ValueError("Число точных первых мест не согласуется с точными ответами")
        ranking.append({"first": len(correct), "cut": cut})
    print_table(("Services", "Точные первые до порога", "Из них отсечено"), [
        (label, row["first"], row["cut"]) for label, row in
        zip(("2 эпохи", "6 эпох"), ranking, strict=True)
    ])
    changes = report_changes(val, control, predictions, before, after)["Services"]
    exact_changes = []
    for row in services:
        chat_id, target = row["chat_id"], row["target"]
        old, new = control_prices[chat_id], current[chat_id]
        if target != NONE and (old == target) != (new == target):
            exact_changes.append({"chat_id": chat_id, "change": "gained" if new == target else "lost",
                                  "target": target, "control": old, "candidate": new})
    print_table(("chat_id", "Точное совпадение", "Эталон", "Контроль", "Кандидат"), [
        (row["chat_id"], "приобретено" if row["change"] == "gained" else "потеряно",
         row["target"], row["control"], row["candidate"])
        for row in exact_changes
    ])
    delta = after["macro_f1"] - before["macro_f1"]
    print(f"Δ макро-F1: {delta:+.9f}.")
    return {"control": before, "candidate": after, "services": {
        **changes, "control_rank": ranking[0], "candidate_rank": ranking[1],
        "exact_changes": exact_changes,
    }, "outside_services_exact_matches": unchanged, "delta_macro_f1": delta}


def run_val():
    start = perf_counter()
    control_threshold = four.verify_reference()
    threshold = rubert.calibrated_threshold(checkpoint=CHECKPOINT, receipt_path=RECEIPT)
    checkpoint_hash = sha256(CHECKPOINT / "model.safetensors")
    receipt_hash = sha256(RECEIPT)
    dev_report = json.loads(REPORT.read_text(encoding="utf-8"))
    if (threshold != VAL_THRESHOLD
            or checkpoint_hash != dev_report["checkpoint_sha256"]
            or receipt_hash != dev_report["calibration_sha256"]
            or not any(row["epochs"] == EPOCHS and row["threshold"] == threshold
                       for row in dev_report["comparison"])):
        raise ValueError("Снимок или фиксированный порог 0.10 расходится с отчётом dev")
    if sha256(rubert.VAL) != VAL_SHA256:
        raise ValueError("SHA-256 официального val расходится")
    print(f"SHA-256 снимка совпал с калибровкой и dev: {checkpoint_hash}. "
          f"Пороги {control_threshold:.2f} и {threshold:.2f}.", flush=True)
    torch, transformers = rubert.gpu_runtime()
    val = read_dialogues(rubert.VAL, labeled=True)
    report = evaluate_val(torch, transformers, val, control_threshold, threshold)
    report.update({"control_threshold": control_threshold, "candidate_threshold": threshold,
                   "checkpoint_sha256": checkpoint_hash, "calibration_sha256": receipt_hash,
                   "seconds": perf_counter() - start})
    VAL_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Предсказания в {VAL_PREDICTIONS}. Отчёт в {VAL_REPORT}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "plot", "check", "calibrate", "dev", "val"))
    stage = parser.parse_args().stage
    if stage == "plot":
        plot_saved_losses()
        return
    if stage == "val":
        run_val()
        return
    start = perf_counter()
    two_threshold = four.verify_reference()
    order = tuple(row["batch_order_sha256"] for row in four.verify_four_epoch_fit())
    if stage != "fit":
        stats = verify_six_epoch_fit(order)
    if stage == "dev":
        if REPORT.exists():
            raise FileExistsError(REPORT)
        four_threshold = rubert.calibrated_threshold(checkpoint=four.CHECKPOINT,
                                                     receipt_path=four.RECEIPT)
        six_threshold = rubert.calibrated_threshold(checkpoint=CHECKPOINT, receipt_path=RECEIPT)
    torch, transformers = rubert.gpu_runtime()
    if stage == "check":
        tokenizer, model = load_local_snapshot(torch, transformers)
        check_local_snapshot(torch, tokenizer, model, stats)
        return
    train = read_dialogues(rubert.TRAIN, labeled=True)
    if stage in ("fit", "calibrate"):
        rest = read_dev(rubert.SPLIT / "rest_ids.csv", train)
        fit_rows, calibration = fit_and_calibration(rest, read_settings(rubert.BASE_SNAPSHOT))
    if stage == "fit":
        fit_with_calibration(torch, transformers, fit_rows, calibration, order)
        print(f"Таблица в {RUN}. Для графика запустите отдельный этап plot.")
    elif stage == "calibrate":
        tokenizer, model = load_local_snapshot(torch, transformers)
        rubert.calibrate(torch, tokenizer, model, calibration,
                         checkpoint=CHECKPOINT, receipt_path=RECEIPT)
    else:
        dev = read_dev(rubert.SPLIT / "dev_ids.csv", train)
        results = evaluate_six_epochs(torch, transformers, dev,
                                      (two_threshold, four_threshold, six_threshold))
        report = {"comparison": results, "checkpoint_sha256": sha256(CHECKPOINT / "model.safetensors"),
                  "calibration_sha256": sha256(RECEIPT), "seconds": perf_counter() - start}
        REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Предсказания в {PREDICTIONS}. Отчёт в {REPORT}.")
    print(f"Этап {stage}: {perf_counter() - start:.3f} с.")


if __name__ == "__main__":
    main()
