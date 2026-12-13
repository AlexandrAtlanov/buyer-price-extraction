"""Прямое извлечение цены RuBERT по началу и концу фрагмента."""

import argparse
import json
import math
import random
from collections import Counter, deque
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from src import experiment_rubert_four_epochs as fixed
from src import experiment_rubert_tiny2 as rubert
from src.audit import print_table
from src.audit_fit_positions import buyer_occurrences
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions
from src.dev_split import read_dev
from src.experiment import print_metrics, score_from_csv
from src.experiment_context import THRESHOLDS, choose_threshold, predictions_at, report_changes
from src.experiment_previous_message import fit_and_calibration, read_settings
from src.experiment_previous_message_by_vertical import prices_by_id
from src.experiment_val import input_rows
from src.make_submission import sha256
from src.metrics import evaluate
from src.rubert_span_inputs import (
    MAX_LENGTH, OVERLAP, SpanEncoder, decode_window, span_probability, training_positions,
)


EPOCHS = 4
CHECKPOINT = Path("weights/rubert_tiny2_span_v1")
LOG = Path("runs/rubert_tiny2_span_v1/train.log")
AUDIT = rubert.OUTPUT / "rubert_tiny2_span_audit.json"
RECEIPT = rubert.OUTPUT / "rubert_tiny2_span_calibration.json"
PREDICTIONS = rubert.OUTPUT / "dev_rubert_tiny2_span.csv"
REPORT = rubert.OUTPUT / "rubert_tiny2_span_dev.json"
BASELINE = rubert.OUTPUT / "dev_rubert_tiny2_six_epochs_services.csv"
BASELINE_SHA256 = "cb9d6e0504207ec2d38d68f80c9db7ec766ead51bcf94468f885d29e82368d39"
TOKENIZER_SHA256 = "b6a9f282c732603652189b1fc2f32a2e2578b43927c5cf44a2e3585631419bb0"
CONFIG = {**rubert.CONFIG, "epochs": EPOCHS, "max_length": MAX_LENGTH,
          "overlap_tokens": OVERLAP, "architecture": "AutoModelForQuestionAnswering"}


def load_tokenizer(transformers):
    source = rubert.CHECKPOINT.resolve(strict=True)
    if sha256(source / "tokenizer.json") != TOKENIZER_SHA256:
        raise ValueError("Токенизатор исходной ревизии в сохранённом снимке изменился")
    return transformers.AutoTokenizer.from_pretrained(source, use_fast=True, local_files_only=True)


def unique_occurrence(row):
    positions = [pos for pos in buyer_occurrences(row)
                 if not pos.inside_number and not pos.in_escape]
    return positions[0] if len(positions) == 1 else None


def fit_examples(encoder, fit):
    examples = []
    counts = {vertical: Counter() for vertical in VERTICALS}
    for row in fit:
        count = counts[row["vertical"]]
        if row["target"] == NONE:
            windows = list(encoder.windows(row))
            examples.extend((window.ids, 0, 0) for window in windows)
            count["none_dialogues"] += 1
            count["none_windows"] += len(windows)
            continue
        occurrence = unique_occurrence(row)
        if occurrence is None:
            count["excluded_by_position_rule"] += 1
            continue
        count["audited_positive"] += 1
        matches, loss = training_positions(encoder.windows(row), occurrence)
        if loss is not None:
            count[loss] += 1
            continue
        count["positive_dialogues"] += 1
        count["positive_windows"] += len(matches)
        examples.extend(matches)
    total = sum(counts.values(), Counter())
    if (len(fit), total["audited_positive"], total["none_dialogues"]) != (12712, 4046, 8376):
        raise ValueError("Состав fit для разметки позиций расходится с аудитом")
    fields = ("audited_positive", "positive_dialogues", "none_dialogues", "positive_windows",
              "none_windows", "excluded_by_position_rule", "start_boundary", "end_boundary",
              "both_boundaries", "no_complete_window")
    print_table(("Вертикаль", *fields), [
        (name, *(counter[key] for key in fields))
        for name, counter in [*counts.items(), ("Всего", total)]
    ])
    print(f"Обучающих окон {len(examples)}. Точно восстановлено "
          f"{total['positive_dialogues']} из {total['audited_positive']} положительных позиций.")
    return examples, {"counts": {name: dict(counter) for name, counter in counts.items()},
                      "total": dict(total), "training_examples": len(examples)}


def verify_decoding(tokenizer, *, trim_offsets=False):
    encoder = SpanEncoder(tokenizer, max_length=32, overlap=12, trim_offsets=trim_offsets)
    for target in ("12,5к", "1  500 ₽"):
        row = {"vertical": "Goods", "target": target, "payload": [
            {"side": True, "text": "Отдам за 8000"},
            {"side": False, "text": " ".join(["очень"] * 45) + f". За {target}?"},
        ]}
        windows = list(encoder.windows(row))
        matches, loss = training_positions(windows, unique_occurrence(row))
        if loss or len(windows) < 2:
            raise ValueError(f"Контрольный фрагмент {target!r} не восстановился в окне")
        for ids, start, end in matches:
            window = next(window for window in windows if window.ids == ids)
            starts = [0.0] * len(ids)
            ends = [0.0] * len(ids)
            starts[start] = ends[end] = 100.0
            answer, _ = decode_window(row, window, starts, ends)
            if answer != target:
                raise ValueError(f"Точный текст {target!r} изменился при извлечении")
    row = {"vertical": "Goods", "payload": [
        {"side": False, "text": "123"},
        {"side": True, "text": "9000"},
        {"side": False, "text": "456"},
    ]}
    window, = SpanEncoder(tokenizer, trim_offsets=trim_offsets).windows(row)
    # Без ограничения по реплике победила бы пара из двух разных сообщений.
    starts = [100.0 if pos and pos.message == 0 else 0.0 for pos in window.positions]
    ends = [100.0 if pos and pos.message == 2 else 0.0 for pos in window.positions]
    answer, _ = decode_window(row, window, starts, ends)
    if answer not in ("123", "456") or any(pos and pos.message == 1 for pos in window.positions):
        raise ValueError("Разметка окна разрешила чужую или пересекающую реплику позицию")
    row["payload"] = [row["payload"][1]]
    seller, = SpanEncoder(tokenizer, trim_offsets=trim_offsets).windows(row)
    scores = [100.0] * len(seller.ids)
    if decode_window(row, seller, scores, scores) is not None:
        raise ValueError("Разметка окна разрешила цену продавца")
    print("Контроль токенизатора: 12,5к, внутренние пробелы, окна и границы реплик проверены.")


def train_step(torch, tokenizer, model, optimiser, examples):
    windows, starts, ends = zip(*examples)
    batch = rubert.batch_tensors(torch, tokenizer, windows)
    optimiser.zero_grad(set_to_none=True)
    loss = model(**batch, start_positions=torch.tensor(starts, device="cuda:0"),
                 end_positions=torch.tensor(ends, device="cuda:0")).loss
    value = loss.item()
    if not math.isfinite(value):
        raise FloatingPointError(f"Неконечный train loss: {value}")
    loss.backward()
    optimiser.step()
    return value


def train_model(torch, transformers, tokenizer, examples, preparation, *,
                checkpoint=CHECKPOINT, log_path=LOG, load_model=None):
    from tqdm import tqdm

    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    if load_model is None:
        model = transformers.AutoModelForQuestionAnswering.from_pretrained(
            rubert.MODEL_ID, revision=rubert.REVISION, use_safetensors=True,
        ).to(device="cuda:0", dtype=torch.float32)
    else:
        model = load_model(torch, transformers)
    optimiser = torch.optim.AdamW(model.parameters(), lr=rubert.LEARNING_RATE,
                                  weight_decay=rubert.WEIGHT_DECAY)
    model.train()
    rng = random.Random(rubert.SEED)
    order = list(range(len(examples)))
    size = rubert.BATCH_SIZE
    steps = math.ceil(len(order) / size)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    epoch_stats = []
    with log_path.open("a", encoding="utf-8") as log:
        for epoch in range(1, EPOCHS + 1):
            rng.shuffle(order)
            epoch_started = perf_counter()
            recent = deque(maxlen=20)
            loss_sum = 0.0
            with tqdm(range(0, len(order), size), total=steps, desc=f"Эпоха {epoch}/{EPOCHS}",
                      dynamic_ncols=True, disable=False, unit="батч") as progress:
                for offset in progress:
                    batch = [examples[i] for i in order[offset:offset + size]]
                    value = train_step(torch, tokenizer, model, optimiser, batch)
                    loss_sum += value * len(batch)
                    recent.append(value)
                    progress.set_postfix(loss_20=f"{sum(recent) / len(recent):.6f}", refresh=False)
            torch.cuda.synchronize()
            average = loss_sum / len(order)
            seconds = perf_counter() - epoch_started
            epoch_stats.append({"epoch": epoch, "steps": steps, "loss": average, "seconds": seconds})
            summary = f"Эпоха {epoch}/{EPOCHS}. Средний loss {average:.6f}. Время {seconds:.3f} с."
            print(summary, flush=True)
            print(summary, file=log, flush=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=checkpoint.parent) as tmp:
        pending = Path(tmp) / checkpoint.name
        model.save_pretrained(pending, safe_serialization=True)
        tokenizer.save_pretrained(pending)
        metadata = {**preparation, "epoch_stats": epoch_stats, "seconds": perf_counter() - start,
                    "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20}
        (pending / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        pending.rename(checkpoint)
    print(f"Снимок сохранён в {checkpoint}.")


def rank_dialogues(torch, tokenizer, model, rows, *, trim_offsets=False, progress_label=None):
    model.eval()
    encoder = SpanEncoder(tokenizer, trim_offsets=trim_offsets)
    best = {row["chat_id"]: None for row in rows}
    pending = []

    def score_batch(batch):
        logits = model(**rubert.batch_tensors(torch, tokenizer, [window.ids for _, window in batch]))
        for (row, window), starts, ends in zip(
            batch, logits.start_logits.tolist(), logits.end_logits.tolist(), strict=True,
        ):
            key = row["chat_id"]
            result = decode_window(row, window, starts, ends)
            if result is not None and (best[key] is None or result[1] > best[key][1]):
                best[key] = result

    if progress_label is not None:
        from tqdm import tqdm

        rows = tqdm(rows, desc=progress_label, unit="диалог", dynamic_ncols=True, disable=False)
    with torch.inference_mode():
        for row in rows:
            for window in encoder.windows(row):
                pending.append((row, window))
                if len(pending) == rubert.BATCH_SIZE:
                    score_batch(pending)
                    pending.clear()
        if pending:
            score_batch(pending)
    return {key: span_probability(value) for key, value in best.items()}


def calibration_identity():
    return {"checkpoint_sha256": sha256(CHECKPOINT / "model.safetensors"),
            "calibration_ids_sha256": sha256(rubert.CALIBRATION_IDS), "rows": 3175,
            "grid": list(THRESHOLDS)}


def load_local_snapshot(torch, transformers):
    checkpoint = CHECKPOINT.resolve(strict=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(checkpoint, use_fast=True,
                                                            local_files_only=True)
    model, loading = transformers.AutoModelForQuestionAnswering.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True, output_loading_info=True,
    )
    if any(loading.values()):
        raise ValueError(f"Снимок прямого извлечения загружен с расхождениями: {loading}")
    return tokenizer, model.to(device="cuda:0", dtype=torch.float32)


def compare_dev(dev, ranks, threshold):
    ids = {row["chat_id"] for row in dev}
    if len(dev) != 3973 or len(ids) != 3973 or sha256(BASELINE) != BASELINE_SHA256:
        raise ValueError("Зафиксированный dev или сохранённый контроль расходится")
    baseline = read_predictions(BASELINE)
    before = evaluate(dev, baseline)
    if round(before["macro_f1"], 6) != 0.774116:
        raise ValueError("Макро-F1 четвёртой отправки на dev расходится")
    predictions = predictions_at(ranks, threshold)
    current = prices_by_id(predictions, ids)
    after = score_from_csv(PREDICTIONS, dev, predictions)
    print_metrics("Dev, четвёртая отправка", before)
    print_metrics("Dev, прямое извлечение", after)
    changes = report_changes(dev, baseline, predictions, before, after)
    missing, recovered = Counter(), Counter()
    for row in dev:
        target = row["target"]
        if target != NONE and not any(
            candidate.fragment == target for candidate in rubert.find_dotted_candidates(row["payload"])
        ):
            missing[row["vertical"]] += 1
            recovered[row["vertical"]] += current[row["chat_id"]] == target
    print_table(("Вертикаль", "Эталон вне кандидатов контроля", "Из них решено точно"),
                [(v, missing[v], recovered[v]) for v in VERTICALS]
                + [("Всего", missing.total(), recovered.total())])
    delta = after["macro_f1"] - before["macro_f1"]
    print(f"Δ макро-F1 {delta:+.9f}.")
    return {"control": before, "span": after, "changes": changes,
            "outside_control_candidates": {v: {"rows": missing[v], "exact": recovered[v]}
                                           for v in VERTICALS}, "delta_macro_f1": delta}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "fit", "calibrate", "dev"))
    stage = parser.parse_args().stage
    start = perf_counter()
    fixed.verify_reference()
    train = read_dialogues(rubert.TRAIN, labeled=True)
    if stage in ("audit", "fit", "calibrate"):
        rest = read_dev(rubert.SPLIT / "rest_ids.csv", train)
        fit, calibration = fit_and_calibration(rest, read_settings(rubert.BASE_SNAPSHOT))

    if stage in ("audit", "fit"):
        import transformers

        tokenizer = load_tokenizer(transformers)
        verify_decoding(tokenizer)
        examples, audit = fit_examples(SpanEncoder(tokenizer), fit)
        preparation = {"config": CONFIG, "tokenizer_sha256": TOKENIZER_SHA256,
                       "train_sha256": sha256(rubert.TRAIN), **audit}
        if stage == "fit" and AUDIT.exists():
            if preparation != json.loads(AUDIT.read_text(encoding="utf-8")):
                raise ValueError("Подготовка fit расходится с сохранённым аудитом токенизатора")
            print(f"Аудит токенизатора совпал с {AUDIT}.")
        else:
            AUDIT.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=AUDIT.parent) as tmp:
                pending = Path(tmp) / AUDIT.name
                pending.write_text(json.dumps(preparation, indent=2) + "\n", encoding="utf-8")
                pending.replace(AUDIT)
            print(f"Аудит сохранён в {AUDIT}. Время {perf_counter() - start:.3f} с.")
        if stage == "audit":
            return
        torch, transformers = rubert.gpu_runtime()
        train_model(torch, transformers, tokenizer, examples, preparation)
        return

    if stage == "dev":
        receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
        if (receipt["threshold"] not in THRESHOLDS
                or any(receipt[key] != value for key, value in calibration_identity().items())):
            raise ValueError("Сохранённый порог не соответствует снимку или calibration")
        rows = read_dev(rubert.SPLIT / "dev_ids.csv", train)
    else:
        rows = calibration
    torch, transformers = rubert.gpu_runtime()
    tokenizer, model = load_local_snapshot(torch, transformers)
    ranks = rank_dialogues(torch, tokenizer, model, input_rows(rows))
    if stage == "calibrate":
        macro, threshold = choose_threshold(rows, ranks)
        receipt = {**calibration_identity(), "threshold": threshold, "macro_f1": macro,
                   "seconds": perf_counter() - start}
        with RECEIPT.open("x", encoding="utf-8") as file:
            json.dump(receipt, file, indent=2)
        print(f"Порог {threshold:.2f} сохранён до dev. Макро-F1 calibration {macro:.6f}.")
    else:
        report = compare_dev(rows, ranks, receipt["threshold"])
        report.update({"threshold": receipt["threshold"], "checkpoint_sha256": receipt["checkpoint_sha256"],
                       "predictions_sha256": sha256(PREDICTIONS), "seconds": perf_counter() - start})
        REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Предсказания в {PREDICTIONS}. Отчёт в {REPORT}.")


if __name__ == "__main__":
    main()
