"""Предсказания K и M2 по локальным весам RuModernBERT."""

import math
from array import array
from ctypes import c_float
from hashlib import file_digest

from src.data_io import NONE
from src.rubert_span_inputs import (
    MAX_LENGTH,
    SpanEncoder,
    decode_window,
    span_probability,
)


BATCH_SIZE = 16
DEVICE = "cuda:0"
TOKENIZER_SHA256 = (
    "c166ae391d765915521dce27bf940cc9c7bff5050260f652f9327a7df1b9cd56"
)
K = {f"fold_{i:02d}": 0.2 for i in range(1, 6)}
C = {f"seed_{seed}": 1 / 3 for seed in (43, 17, 71)}
CUTS = {"K": 0.95, "M2": 0.4339311445021301}


def add_logits(result, logits, weight):
    """Округлять произведение и сумму в FP32. Пропускать правый padding."""
    weight = c_float(weight).value
    for i, current in enumerate(result):
        result[i] = current + c_float(weight * logits[i]).value
        if not math.isfinite(result[i]):
            raise ValueError("Неконечный логит в реальной позиции")


def mean(c, k):
    """M2 усредняет две группы после отдельного расчёта каждой."""
    result = array("f", [0]) * len(c)
    add_logits(result, c, 0.5)
    add_logits(result, k, 0.5)
    return result


def decode(windows, scores, threshold):
    best = {}
    for (row, window), (start, end) in zip(windows, scores, strict=True):
        key = row["chat_id"]
        previous = best.setdefault(key, None)
        candidate = decode_window(row, window, start, end)
        if candidate and (previous is None or candidate[1] > previous[1]):
            best[key] = candidate

    answers = []
    for key, candidate in best.items():
        text, probability = span_probability(candidate)
        price = text if probability >= threshold else NONE
        answers.append({"chat_id": key, "target_price": price})
    return answers


def _windows(rows, tokenizer):
    encoder = SpanEncoder(tokenizer, trim_offsets=True)
    for row in rows:
        for window in encoder.windows(row):
            ids, positions = window
            if (not 0 < len(ids) == len(positions) <= MAX_LENGTH
                    or ids[0] != tokenizer.cls_token_id
                    or positions[0] is not None):
                raise ValueError("Неверные границы окна или позиция CLS")
            for pos in positions:
                if pos is None:
                    continue
                if not 0 <= pos.message < len(row["payload"]):
                    raise ValueError("Неверный номер реплики")
                msg = row["payload"][pos.message]
                valid = 0 <= pos.start < pos.end <= len(msg["text"])
                if msg["side"] or not valid:
                    raise ValueError("Неверная позиция в реплике покупателя")
            yield row, window


def _load_model(torch, transformers, path):
    model, info = transformers.AutoModelForQuestionAnswering.from_pretrained(
        path, local_files_only=True, num_labels=2, use_safetensors=True,
        trust_remote_code=False, attn_implementation="sdpa",
        output_loading_info=True,
    )
    errors = (
        "missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"
    )
    if model.config.model_type != "modernbert" or any(map(info.get, errors)):
        raise ValueError(f"Ошибка загрузки снимка {path}: {info}")
    return model.to(device=DEVICE, dtype=torch.float32).eval()


def _score_batch(torch, model, batch, pad):
    width = max(len(window.ids) for _, window in batch)
    ids, masks = [], []
    for _, window in batch:
        size = len(window.ids)
        ids.append(window.ids + [pad] * (width - size))
        masks.append([1] * size + [0] * (width - size))
    output = model(
        input_ids=torch.tensor(ids, device=DEVICE),
        attention_mask=torch.tensor(masks, device=DEVICE),
    )
    starts = output.start_logits.tolist()
    ends = output.end_logits.tolist()
    for start, end in zip(starts, ends, strict=True):
        if len(start) != width or len(end) != width:
            raise ValueError("Размер логитов расходится с длиной батча")
    return starts, ends


def _group(torch, transformers, windows, pad, root, weights):
    from tqdm import tqdm

    scores = [
        (array("f", [0]) * len(w.ids), array("f", [0]) * len(w.ids))
        for _, w in windows
    ]
    for name, weight in weights.items():
        model = _load_model(torch, transformers, root / name)
        offsets = range(0, len(windows), BATCH_SIZE)
        with torch.inference_mode():
            for i in tqdm(offsets, desc=name, unit="батч", dynamic_ncols=True):
                batch = windows[i:i + BATCH_SIZE]
                starts, ends = _score_batch(torch, model, batch, pad)
                targets = scores[i:i + BATCH_SIZE]
                pairs = zip(targets, starts, ends, strict=True)
                for (s, e), start, end in pairs:
                    add_logits(s, start, weight)
                    add_logits(e, end, weight)
        del model
    return scores


def predict_spans(rows, ensemble: str, weights) -> list[dict[str, str]]:
    """Извлечь цены из проверенных диалогов с помощью K или M2."""
    if ensemble not in CUTS:
        raise ValueError(f"Неизвестный ансамбль: {ensemble!r}")

    source = weights / "tokenizer"
    tokenizer_file = source / "tokenizer.json"
    if not tokenizer_file.is_file():
        raise FileNotFoundError(
            f"Missing {tokenizer_file}. Try --weights or python -m src.demo"
        )
    with tokenizer_file.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != TOKENIZER_SHA256:
            raise ValueError("Unexpected tokenizer")

    import torch
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        source, local_files_only=True, use_fast=True
    )
    windows = list(_windows(rows, tokenizer))
    inputs = torch, transformers, windows, tokenizer.pad_token_id, weights
    scores = _group(*inputs, K)
    if ensemble == "M2":
        c = _group(*inputs, C)
        pairs = zip(c, scores, strict=True)
        scores = (
            (mean(cs, ks), mean(ce, ke)) for (cs, ce), (ks, ke) in pairs
        )
    return decode(windows, scores, CUTS[ensemble])
