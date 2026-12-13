"""Проверить шаг обучения ранжировщика цен с RuModernBERT-base."""

import json
import math
from hashlib import sha256 as sha256_bytes
from random import Random
from time import perf_counter

from src import experiment_rubert_four_epochs as four
from src import experiment_rubert_six_epochs as six
from src import experiment_rubert_tiny2 as rubert
from src.data_io import read_dialogues
from src.dev_split import read_dev
from src.experiment_previous_message import fit_and_calibration, read_settings
from src.experiment_rubert_span_realty import TRAIN_SHA256, verify_hashes
from src.experiment_val import input_rows
from src.rubert_candidate_inputs import (
    MAX_LENGTH, PRICE_END, PRICE_START, candidate_inputs, candidate_label, encode_candidate,
)


MODEL = "deepvk/RuModernBERT-base"
REVISION = "797f7ff2a4c6e873525e7c3f0a2afb5746bd226f"
ATTENTION = "sdpa"
WARMUP_STEPS = 3
MEASURED_STEPS = 12
REPORT = rubert.OUTPUT / "rumodernbert_base_smoke.json"


def verify_tokenizer(tokenizer):
    special_ids = (tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id)
    if not tokenizer.is_fast or None in special_ids or len(set(special_ids)) != 3:
        raise ValueError("Ожидается fast tokenizer с разными CLS, SEP и PAD")
    start = tokenizer.encode(PRICE_START, add_special_tokens=False)
    end = tokenizer.encode(PRICE_END, add_special_tokens=False)
    if not start or not end or start == end or tokenizer.unk_token_id in (*start, *end):
        raise ValueError("Маркеры цены не различаются после токенизации")
    for fragment in ("12,5к", "1  500 ₽"):
        row = {"vertical": "Services", "payload": [
            {"side": True, "text": "обсуждение " * 300 + "Какой бюджет?"},
            {"side": False, "text": "вводная " * 300 + f"За {fragment}? " + "продолжение " * 300},
        ]}
        item = next(candidate for candidate in candidate_inputs(row)
                    if candidate.candidate.fragment == fragment)
        price = tokenizer.encode(fragment, add_special_tokens=False)
        if not price or tokenizer.unk_token_id in price:
            raise ValueError(f"Токенизатор не распознал проверочный фрагмент {fragment!r}")
        marked = start + price + end
        tokens = encode_candidate(tokenizer, item)
        if (len(tokens) != MAX_LENGTH or tokens[0] != tokenizer.cls_token_id
                or tokens[-1] != tokenizer.sep_token_id
                or not any(tokens[i:i + len(marked)] == marked for i in range(len(tokens)))):
            raise ValueError(f"После обрезки не сохранился отмеченный фрагмент {fragment!r}")
    print(f"При обрезке до {MAX_LENGTH} токенов сохранены маркеры и фрагменты 12,5к и 1  500 ₽.",
          flush=True)


def read_fit_splits():
    rest_ids = rubert.SPLIT / "rest_ids.csv"
    verify_hashes({rubert.TRAIN: TRAIN_SHA256, rest_ids: four.FIXED_FILES[rest_ids],
                   rubert.CALIBRATION_IDS: four.FIXED_FILES[rubert.CALIBRATION_IDS],
                   rubert.BASE_SNAPSHOT: four.FIXED_FILES[rubert.BASE_SNAPSHOT]})
    train = read_dialogues(rubert.TRAIN, labeled=True)
    return fit_and_calibration(read_dev(rest_ids, train), read_settings(rubert.BASE_SNAPSHOT))


def prepare_fit(tokenizer):
    fit, _ = read_fit_splits()
    groups, encoded = rubert.encode_rows(tokenizer, input_rows(fit))
    labels = [candidate_label(candidate, row["target"]) for row in fit
              for candidate in groups[row["chat_id"]]]
    if (len(fit), len(encoded), len(labels), sum(labels)) != (12712, 17959, 17959, 4448):
        raise ValueError("Состав fit или число меток расходится с контролем")
    return encoded, labels


def sample_batches(encoded):
    order = list(range(len(encoded)))
    Random(rubert.SEED).shuffle(order)
    order_digest = sha256_bytes(json.dumps(order, separators=(",", ":")).encode("ascii")).hexdigest()
    if order_digest != four.REFERENCE_BATCH_ORDER[0]:
        raise ValueError("Порядок кандидатов первой эпохи расходится с контролем")
    size = rubert.BATCH_SIZE
    batches = [order[index:index + size] for index in range(0, len(order) - size + 1, size)]
    longest = max(batches, key=lambda group: (max(len(encoded[i]) for i in group),
                                              sum(len(encoded[i]) for i in group)))
    warmup = [*batches[:WARMUP_STEPS - 1], longest]
    pool = batches[WARMUP_STEPS - 1:]
    measured = [pool[i * (len(pool) - 1) // (MEASURED_STEPS - 1)] for i in range(MEASURED_STEPS)]
    return warmup, measured


def load_tokenizer(transformers):
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        MODEL, revision=REVISION, use_fast=True, trust_remote_code=False,
    )
    verify_tokenizer(tokenizer)
    return tokenizer


def load_model(torch, transformers):
    model, loading = transformers.AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, num_labels=2, use_safetensors=True, trust_remote_code=False,
        attn_implementation=ATTENTION, output_loading_info=True,
    )
    missing = [key for key in loading["missing_keys"]
               if not key.startswith(("head.", "classifier."))]
    if model.config.model_type != "modernbert" or missing or loading.get("mismatched_keys"):
        raise ValueError(f"Веса энкодера RuModernBERT загружены с расхождениями: {loading}")
    return model.to(device="cuda:0", dtype=torch.float32)


def benchmark(torch, tokenizer, model, encoded, labels):
    warmup, measured = sample_batches(encoded)
    optimiser = torch.optim.AdamW(model.parameters(), lr=rubert.LEARNING_RATE,
                                  weight_decay=rubert.WEIGHT_DECAY)
    model.train()

    def step(indices):
        return rubert.train_step(torch, tokenizer, model, optimiser,
                                 [encoded[i] for i in indices], [labels[i] for i in indices])

    longest_width = max(len(encoded[i]) for i in warmup[-1])
    print(f"Проба FP32, батч {rubert.BATCH_SIZE}, длинный батч {longest_width} токенов. "
          f"Прогрев {len(warmup)}, измеряемых шагов {len(measured)}.", flush=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial = model.classifier.weight.detach().clone()
    step(warmup[0])
    if torch.equal(initial, model.classifier.weight.detach()):
        raise RuntimeError("Первый шаг AdamW не обновил веса классификатора")
    del initial
    for indices in warmup[1:]:
        step(indices)
    torch.cuda.synchronize()
    start = perf_counter()
    for indices in measured:
        loss = step(indices)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    return {
        "warmup_steps": len(warmup), "measured_steps": len(measured), "measured_seconds": elapsed,
        "last_loss": loss, "seconds_per_step": elapsed / len(measured),
        "candidates_per_second": rubert.BATCH_SIZE * len(measured) / elapsed,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "longest_batch_width": longest_width,
    }


def smoke():
    start = perf_counter()
    torch, transformers = rubert.gpu_runtime()
    print(f"RuModernBERT-base, ревизия {REVISION}.", flush=True)
    tokenizer = load_tokenizer(transformers)
    encoded, labels = prepare_fit(tokenizer)
    print(f"Подготовлено 12712 fit-диалогов, {len(labels)} кандидатов, {sum(labels)} меток 1.",
          flush=True)
    model = load_model(torch, transformers)
    result = benchmark(torch, tokenizer, model, encoded, labels)
    steps = math.ceil(len(labels) / rubert.BATCH_SIZE)
    seconds = result["seconds_per_step"] * steps * six.EPOCHS
    config = {
        **rubert.CONFIG, "model": MODEL, "revision": REVISION, "epochs": six.EPOCHS,
        "attention": ATTENTION, "fit_dialogues": 12712, "fit_candidates": len(labels),
        "positive_candidates": sum(labels), "steps_per_epoch": steps,
        "primary_vertical": "Services", "selection_threshold": six.VAL_THRESHOLD,
        "estimated_training_seconds": seconds, "train_sha256": TRAIN_SHA256,
    }
    report = {"config": config, "smoke": result, "torch": torch.__version__,
              "transformers": transformers.__version__, "seconds": perf_counter() - start}
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"После прогрева {result['seconds_per_step']:.3f} с/шаг, "
          f"{result['candidates_per_second']:.1f} кандидата/с. Loss {result['last_loss']:.6f}.")
    print(f"Пик GPU {result['peak_allocated_mib']:.0f} МиБ выделено, "
          f"{result['peak_reserved_mib']:.0f} МиБ зарезервировано PyTorch.")
    print(f"Конфигурация полного прогона по результату пробы: {six.EPOCHS} эпох, "
          f"батч {rubert.BATCH_SIZE}, окно {MAX_LENGTH}, FP32, SDPA, AdamW "
          f"с LR {rubert.LEARNING_RATE:g} и weight decay {rubert.WEIGHT_DECAY:g}.")
    print(f"При измеренной скорости {steps * six.EPOCHS} шагов обучения займут "
          f"около {seconds / 60:.1f} мин. Подготовка данных, калибровка и сохранение считаются отдельно.")
    print(f"Отчёт пробы в {REPORT}.")


if __name__ == "__main__":
    smoke()
