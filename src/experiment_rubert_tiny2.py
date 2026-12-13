"""Один зафиксированный GPU-эксперимент с кандидатами версии № 3."""

import argparse
import json
import math
import random
import sys
from collections import deque
from contextlib import nullcontext
from datetime import UTC, datetime
from hashlib import sha256 as sha256_bytes
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from src.audit import print_table
from src.candidates_dotted import find_dotted_candidates
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions
from src.dev_split import read_dev
from src.experiment import print_metrics, score_from_csv
from src.experiment_context import (
    THRESHOLDS, choose_threshold, predictions_at, rank_dialogues, report_changes,
)
from src.experiment_context_val import THRESHOLD
from src.experiment_previous_message import (
    CALIBRATION_IDS, fit_and_calibration, rank_previous, read_settings,
)
from src.experiment_previous_message_by_vertical import (
    CONTEXT_VERTICALS, PREVIOUS_THRESHOLD, load_models, prices_by_id,
)
from src.experiment_retrained_context import BASE_SNAPSHOT, OUTPUT, SPLIT, expanded_candidates
from src.experiment_val import input_rows
from src.make_submission import sha256
from src.metrics import evaluate
from src.rubert_candidate_inputs import (
    MAX_LENGTH, best_candidate, candidate_inputs, candidate_label, encode_candidate,
)


MODEL_ID = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
SEED = 43
EPOCHS = 2
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
CHECKPOINT = Path("weights/rubert_tiny2_v1")
RECEIPT = OUTPUT / "rubert_tiny2_calibration.json"
TRAIN = Path("data/train.csv")
VAL = Path("data/val.csv")
VAL_THRESHOLD = 0.30
EVALUATION_SPLITS = {"dev": (3973, 0.735531), "val": (3621, 0.756422)}
CONFIG = {
    "model": MODEL_ID, "revision": REVISION, "seed": SEED, "epochs": EPOCHS,
    "batch_size": BATCH_SIZE, "max_length": MAX_LENGTH, "optimizer": "AdamW",
    "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "precision": "float32",
}


def gpu_runtime():
    print(f"Python: {sys.executable} ({sys.version.split()[0]})")
    import torch
    import transformers

    print(f"PyTorch {torch.__version__}, Transformers {transformers.__version__}, "
          f"CUDA сборки {torch.version.cuda}.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна: torch.cuda.is_available() вернул False")
    gpu = torch.cuda.get_device_properties(0)
    print(f"GPU: cuda:0, {gpu.name}, {gpu.total_memory / 2**20:.0f} МиБ.")
    torch.manual_seed(SEED)
    return torch, transformers


def load_initial(torch, transformers):
    print(f"Загрузка весов {MODEL_ID} @ {REVISION}.")
    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, revision=REVISION, num_labels=2, use_safetensors=True,
    ).to(device="cuda:0", dtype=torch.float32)
    print(f"Веса и токенизатор загружены на GPU в {datetime.now(UTC).isoformat()}.")
    return tokenizer, model


def load_checkpoint(torch, transformers, checkpoint=CHECKPOINT):
    tokenizer = transformers.AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        checkpoint, use_safetensors=True, local_files_only=True,
    ).to(device="cuda:0", dtype=torch.float32)
    return tokenizer, model


def encode_rows(tokenizer, rows):
    groups = expanded_candidates(rows, generator=find_dotted_candidates)
    encoded = []
    for row in rows:
        items = tuple(candidate_inputs(row))
        if tuple(item.candidate for item in items) != groups[row["chat_id"]]:
            raise ValueError(f"Кандидаты версии № 3 расходятся: {row['chat_id']!r}")
        encoded.extend(encode_candidate(tokenizer, item) for item in items)
    return groups, encoded


def batch_tensors(torch, tokenizer, sequences):
    width = max(map(len, sequences))
    lengths = [width - len(sequence) for sequence in sequences]
    return {
        "input_ids": torch.tensor(
            [sequence + [tokenizer.pad_token_id] * extra
             for sequence, extra in zip(sequences, lengths, strict=True)], device="cuda:0"
        ),
        "attention_mask": torch.tensor(
            [[1] * (width - extra) + [0] * extra for extra in lengths], device="cuda:0"
        ),
    }


def train_step(torch, tokenizer, model, optimiser, sequences, labels):
    optimiser.zero_grad(set_to_none=True)
    batch = batch_tensors(torch, tokenizer, sequences)
    loss = model(**batch, labels=torch.tensor(labels, device="cuda:0")).loss
    value = loss.item()
    if not math.isfinite(value):
        raise FloatingPointError(f"Loss вне конечного диапазона: {value!r}")
    loss.backward()
    optimiser.step()
    return value


def smoke():
    cuda_ready = weights_loaded = training_started = updated = False
    try:
        torch, transformers = gpu_runtime()
        cuda_ready = True
        tokenizer, model = load_initial(torch, transformers)
        weights_loaded = True
        row = {"chat_id": "smoke", "vertical": "Realty", "payload": [
            {"side": True, "text": "Какой у вас бюджет?"},
            {"side": False, "text": "За 3.600.000 рассмотрю покупку."},
        ]}
        groups, encoded = encode_rows(tokenizer, [row])
        labels = [candidate_label(c, "3.600.000") for c in groups["smoke"]]
        optimiser = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                      weight_decay=WEIGHT_DECAY)
        model.train()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        print(f"Шаг обучения: начался, батч {len(encoded)}.")
        training_started = True
        loss = train_step(torch, tokenizer, model, optimiser, encoded, labels)
        torch.cuda.synchronize()
        updated = True
        print("Шаг оптимизатора: завершён.")
        print(f"Loss: {loss:.6f}.")
        print(f"Время шага: {perf_counter() - start:.3f} с.")
        print(f"Пиковая выделенная память GPU: {torch.cuda.max_memory_allocated() / 2**20:.2f} МиБ.")
    finally:
        if not cuda_ready:
            print("GPU: готовность CUDA не подтверждена.")
        if not weights_loaded:
            print("Веса: загрузка не завершена.")
        if not training_started:
            print("Шаг обучения: не начат.")
        if not updated:
            print("Шаг оптимизатора: выполнение не подтверждено.")
            print("Loss, время шага, пиковая память GPU: измерения отсутствуют.")


def fit(torch, transformers, fit_rows, epoch_log=None, *, epochs=EPOCHS,
        checkpoint=CHECKPOINT, reference_order=(), on_epoch_end=None,
        load_initial_model=None, config=None):
    from tqdm import tqdm

    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    loader = load_initial if load_initial_model is None else load_initial_model
    tokenizer, model = loader(torch, transformers)
    groups, encoded = encode_rows(tokenizer, input_rows(fit_rows))
    labels = [candidate_label(c, row["target"]) for row in fit_rows
              for c in groups[row["chat_id"]]]
    if (len(labels), sum(labels)) != (17959, 4448):
        raise ValueError("Число кандидатов или положительных меток fit расходится")
    print(f"Fit: {len(fit_rows)} диалогов, {len(labels)} кандидатов, {sum(labels)} меток 1.")
    optimiser = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    order = list(range(len(labels)))
    rng = random.Random(SEED)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    steps = math.ceil(len(order) / BATCH_SIZE)
    epoch_stats = []
    for epoch in range(1, epochs + 1):
        rng.shuffle(order)
        order_sha256 = sha256_bytes(json.dumps(order, separators=(",", ":")).encode("ascii"))
        order_hash = order_sha256.hexdigest()
        if epoch <= len(reference_order) and order_hash != reference_order[epoch - 1]:
            raise ValueError(f"Порядок батчей расходится на эпохе {epoch}")
        epoch_started = perf_counter()
        total_loss = 0.0
        learning_rates = set()
        recent_losses = deque(maxlen=20)
        with tqdm(
            range(0, len(order), BATCH_SIZE), total=steps, desc=f"Эпоха {epoch}/{epochs}",
            disable=False, dynamic_ncols=True, unit="батч",
            bar_format=(
                "{desc} |{bar}| шаг {n_fmt}/{total_fmt} "
                "[осталось {remaining}, {rate_fmt}]{postfix}"
            ),
        ) as progress:
            for offset in progress:
                batch = order[offset:offset + BATCH_SIZE]
                learning_rates.update(group["lr"] for group in optimiser.param_groups)
                loss = train_step(torch, tokenizer, model, optimiser,
                                  [encoded[i] for i in batch], [labels[i] for i in batch])
                total_loss += loss * len(batch)
                recent_losses.append(loss)
                progress.set_postfix(
                    loss_20=f"{sum(recent_losses) / len(recent_losses):.6f}", refresh=False
                )
        torch.cuda.synchronize()
        if learning_rates != {LEARNING_RATE}:
            raise ValueError(f"Learning rate на эпохе {epoch} расходится: {learning_rates}")
        stats = {"epoch": epoch, "steps": steps, "mean_loss": total_loss / len(order),
                 "seconds": perf_counter() - epoch_started, "learning_rates": sorted(learning_rates),
                 "batch_order_sha256": order_hash}
        epoch_stats.append(stats)
        summary = (f"Эпоха {epoch}/{epochs}: {steps} шагов, "
                   f"средний loss {stats['mean_loss']:.6f}, "
                   f"learning rate {LEARNING_RATE:g}, время {stats['seconds']:.3f} с.")
        print(summary, flush=True)
        if epoch_log is not None:
            print(summary, file=epoch_log, flush=True)
        if on_epoch_end is not None:
            on_epoch_end(tokenizer, model, stats)
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**20
    with TemporaryDirectory(dir=checkpoint.parent) as tmp:
        pending = Path(tmp) / checkpoint.name
        model.save_pretrained(pending, safe_serialization=True)
        tokenizer.save_pretrained(pending)
        metadata = {**(CONFIG if config is None else config), "epochs": epochs, "epoch_stats": epoch_stats,
                    "seconds": elapsed, "peak_gpu_mib": peak,
                    "python": sys.executable, "torch": torch.__version__,
                    "transformers": transformers.__version__, "train_sha256": sha256(TRAIN)}
        (pending / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        pending.rename(checkpoint)
    print(f"Обучение: {elapsed:.3f} с, пиковая память {peak:.2f} МиБ. Снимок: {checkpoint}.")


def score_candidates(torch, tokenizer, model, rows):
    groups, encoded = encode_rows(tokenizer, rows)
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for offset in range(0, len(encoded), BATCH_SIZE):
            batch = batch_tensors(torch, tokenizer, encoded[offset:offset + BATCH_SIZE])
            probabilities.extend(model(**batch).logits.softmax(dim=1)[:, 1].tolist())
    scores = {}
    offset = 0
    for chat_id, candidates in groups.items():
        end = offset + len(candidates)
        scores[chat_id] = probabilities[offset:end]
        offset = end
    return groups, scores


def rank_model(torch, tokenizer, model, rows):
    groups, scores = score_candidates(torch, tokenizer, model, rows)
    ranks = {
        chat_id: best_candidate(candidates, scores[chat_id])
        for chat_id, candidates in groups.items()
    }
    return ranks, groups


def calibration_identity(checkpoint=CHECKPOINT):
    return {"checkpoint_sha256": sha256(checkpoint / "model.safetensors"),
            "calibration_ids_sha256": sha256(CALIBRATION_IDS), "rows": 3175,
            "grid": list(THRESHOLDS)}


def calibrate(torch, tokenizer, model, rows, *, checkpoint=CHECKPOINT, receipt_path=RECEIPT):
    ranks, _ = rank_model(torch, tokenizer, model, input_rows(rows))
    score, threshold = choose_threshold(rows, ranks)
    receipt = {**calibration_identity(checkpoint), "threshold": threshold, "macro_f1": score}
    with receipt_path.open("x", encoding="utf-8") as file:
        json.dump(receipt, file, indent=2)
        file.write("\n")
    print(f"Калибровка: макро-F1 {score:.6f}. До dev сохранён порог {threshold:.2f}.")


def calibrated_threshold(*, checkpoint=CHECKPOINT, receipt_path=RECEIPT):
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (receipt["threshold"] not in THRESHOLDS
            or any(receipt[key] != value for key, value in calibration_identity(checkpoint).items())):
        raise ValueError("Калибровка для этого снимка не зафиксирована")
    return receipt["threshold"]


def evaluate_split(torch, tokenizer, model, rows, threshold, split):
    expected_size, expected_f1 = EVALUATION_SPLITS[split]
    ids = {row["chat_id"] for row in rows}
    if len(rows) != expected_size or len(ids) != expected_size:
        raise ValueError(f"{split}: ожидалось {expected_size} уникальных диалогов")
    baseline = read_predictions(OUTPUT / f"{split}_context_dotted_candidates.csv")
    before = evaluate(rows, baseline)
    if round(before["macro_f1"], 6) != expected_f1:
        raise ValueError(f"Макро-F1 сохранённой версии № 3 расходится на {split}")

    inputs = input_rows(rows)
    ranks, candidates = rank_model(torch, tokenizer, model, inputs)
    context_model, service_model = load_models()
    context_rows = [r for r in inputs if r["vertical"] in CONTEXT_VERTICALS]
    service_rows = [r for r in inputs if r["vertical"] == "Services"]
    context_ranks = rank_previous(context_model, context_rows, candidates,
                                  generator=find_dotted_candidates)
    service_ranks = rank_dialogues(service_model, service_rows, candidates)
    replay = (predictions_at(context_ranks, PREVIOUS_THRESHOLD)
              + predictions_at(service_ranks, THRESHOLD))
    if prices_by_id(replay, ids) != prices_by_id(baseline, ids):
        raise ValueError(f"База версии № 3 не воспроизвелась на {split}")
    n_candidates = sum(map(len, candidates.values()))
    print(f"По chat_id совпали {expected_size} из {expected_size} базовых ответов. "
          f"Общий список из {n_candidates} кандидатов.")
    predictions = predictions_at(ranks, threshold)
    path = OUTPUT / f"{split}_context_rubert_tiny2.csv"
    after = score_from_csv(path, rows, predictions)
    print_metrics(f"{split.capitalize()}, версия № 3", before)
    print_metrics(f"{split.capitalize()}, rubert-tiny2", after)
    base_ranks = context_ranks | service_ranks
    totals = []
    for vertical in VERTICALS:
        positive = [r for r in rows if r["vertical"] == vertical and r["target"] != NONE]
        totals.append((vertical, *(sum(ordered[r["chat_id"]][0] == r["target"] for r in positive)
                                   for ordered in (base_ranks, ranks))))
    print("\nТочные первые места до применения порога")
    print_table(("Вертикаль", "Версия № 3", "rubert-tiny2"), totals)
    report_changes(rows, baseline, predictions, before, after)
    print(f"Δ макро-F1: {after['macro_f1'] - before['macro_f1']:+.9f}.")
    print(f"Предсказания сохранены в {path}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "fit", "calibrate", *EVALUATION_SPLITS))
    parser.add_argument("--epoch-log", type=Path, help="Файл итогов эпох (UTF-8, этап fit).")
    args = parser.parse_args()
    if args.epoch_log is not None and args.stage != "fit":
        parser.error("--epoch-log доступен только на этапе fit")
    if args.stage == "smoke":
        smoke()
        return
    start = perf_counter()
    threshold = None
    if args.stage in EVALUATION_SPLITS:
        threshold = calibrated_threshold()
        if args.stage == "val" and threshold != VAL_THRESHOLD:
            raise ValueError(f"Для val ожидается порог {VAL_THRESHOLD:.2f}, "
                             f"в {RECEIPT} сохранён {threshold:.2f}")
        print(f"Порог {threshold:.2f} из {RECEIPT}. SHA-256 снимка совпал.")
    torch, transformers = gpu_runtime()
    if args.stage == "fit":
        train = read_dialogues(TRAIN, labeled=True)
        fit_rows, _ = fit_and_calibration(read_dev(SPLIT / "rest_ids.csv", train),
                                           read_settings(BASE_SNAPSHOT))
        epoch_log = nullcontext()
        if args.epoch_log is not None:
            args.epoch_log.parent.mkdir(parents=True, exist_ok=True)
            epoch_log = args.epoch_log.open("a", encoding="utf-8", newline="\n")
        with epoch_log as log:
            fit(torch, transformers, fit_rows, epoch_log=log)
    else:
        tokenizer, model = load_checkpoint(torch, transformers)
        if args.stage == "calibrate":
            train = read_dialogues(TRAIN, labeled=True)
            _, rows = fit_and_calibration(read_dev(SPLIT / "rest_ids.csv", train),
                                           read_settings(BASE_SNAPSHOT))
            calibrate(torch, tokenizer, model, rows)
        else:
            if args.stage == "dev":
                train = read_dialogues(TRAIN, labeled=True)
                rows = read_dev(SPLIT / "dev_ids.csv", train)
            else:
                rows = read_dialogues(VAL, labeled=True)
            evaluate_split(torch, tokenizer, model, rows, threshold, args.stage)
    print(f"Этап {args.stage}: {perf_counter() - start:.3f} с, "
          f"пиковая память {torch.cuda.max_memory_allocated() / 2**20:.2f} МиБ.")


if __name__ == "__main__":
    main()
