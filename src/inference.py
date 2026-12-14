"""Предсказания K и M2 по локальным весам RuModernBERT."""

import math
from array import array
from ctypes import c_float

from src import k_artifacts as artifacts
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
# Манифесты калибровки M2 (фолды K) и Scheduler Ensemble (seed C).
ARCHIVE_SHA256 = {
    "fold_01":
        "2e4135b1ce4de2261395b379a630a1148f03e684d40d4229bbc4c5b00822c4b2",
    "fold_02":
        "39211975c9003b50f195eb32d6e6b7acba22b635ea8c491c639c3e5a724a800c",
    "fold_03":
        "57c2487b6121b43246fe821852afd741e297f98aacfde584d6607cd7fb9a903c",
    "fold_04":
        "ebf3dc85df7b8899822382f7f03770db773b32de81f43d9b5a8da71a72ecaec9",
    "fold_05":
        "5189ed0ebbd7d89776c0e613ddb474003d74532281f41b9a213a5b55b0632aec",
    "seed_43":
        "51f6806c25ddb1cf3ff1b4a2a124feab1efbba91cc594562051118c5961efd76",
    "seed_17":
        "363898d2bf74fad1038cf38f976e2f38353342546478aaf112f33232c5c522a7",
    "seed_71":
        "2fa558ee75ed07deb8218dfcef10322c2fa00472f7bd8add50e64c1333afd7e8",
}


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


def rank_windows(windows, scores):
    """Вернуть лучший фрагмент и его вероятность до применения порога."""
    best = {}
    for (row, window), (start, end) in zip(windows, scores, strict=True):
        key = row["chat_id"]
        previous = best.setdefault(key, None)
        candidate = decode_window(row, window, start, end)
        if candidate and (previous is None or candidate[1] > previous[1]):
            best[key] = candidate

    return {key: span_probability(value) for key, value in best.items()}


def decode(windows, scores, threshold):
    """Применить порог к лучшему фрагменту каждого диалога."""
    return _answers(rank_windows(windows, scores), threshold)


def _answers(ranks, threshold):
    answers = []
    for key, (text, probability) in ranks.items():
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


def threshold_for(weights, ensemble: str) -> float:
    """Использовать исторический порог только для архивных снимков."""
    training = weights / artifacts.TRAINING
    report = weights / artifacts.CALIBRATION
    if not training.exists() and not report.exists():
        names = ("tokenizer", *K)
        if any((weights / name / artifacts.RECORD).exists() for name in names):
            raise ValueError("Утеряны метаданные запуска K")
        return CUTS[ensemble]

    result = artifacts.read_record(report)
    threshold = result.get("threshold")
    if type(threshold) not in (int, float) or not 0 < threshold <= 1:
        raise ValueError(f"Неверный порог K в {report}")
    settings = artifacts.read_record(training)
    grid = settings.get("grid")
    if not isinstance(grid, list) or threshold not in grid:
        raise ValueError(f"Порог отсутствует в сетке {training}")
    if settings.get("smoke") or settings.get("weights") != K:
        raise ValueError("Порог не соответствует параметрам обучения K")
    run = artifacts.digest(training)
    if result.get("run") != run:
        raise ValueError("Калибровка относится к другому запуску K")
    checked = {
        name: artifacts.verify(weights / name, run)
        for name in ("tokenizer", *K)
    }
    if checked != result.get("snapshots"):
        raise ValueError("Снимки K изменены после калибровки")
    return threshold if ensemble == "K" else CUTS[ensemble]


def rank_spans(rows, ensemble, weights, tokenizer):
    """Рассчитать оценки до порога на диалогах без разметки."""
    import torch
    import transformers

    windows = list(_windows(rows, tokenizer))
    inputs = torch, transformers, windows, tokenizer.pad_token_id, weights
    scores = _group(*inputs, K)
    if ensemble == "M2":
        c = _group(*inputs, C)
        pairs = zip(c, scores, strict=True)
        scores = (
            (mean(cs, ks), mean(ce, ke)) for (cs, ce), (ks, ke) in pairs
        )
    return rank_windows(windows, scores)


def check_snapshots(weights, ensemble):
    """Проверить архивные модели до загрузки первого снимка на GPU."""
    seen = {}
    names = list(K)
    if (weights / artifacts.TRAINING).exists():
        if ensemble == "K":
            return
        # threshold_for уже сверил файлы с записями этого запуска.
        for name in K:
            record = artifacts.read_record(weights / name / artifacts.RECORD)
            seen[record["files"]["model.safetensors"]] = name
        names = []
    if ensemble == "M2":
        names.extend(C)
    mismatches = []
    for name in names:
        path = weights / name / "model.safetensors"
        if not path.is_file():
            raise FileNotFoundError(f"Отсутствует файл снимка: {path}")
        digest = artifacts.digest(path)
        if digest in seen:
            raise ValueError(f"Повтор снимка: {seen[digest]} и {name}")
        seen[digest] = name
        if digest != ARCHIVE_SHA256[name]:
            mismatches.append(name)
    if mismatches:
        raise ValueError(
            "SHA-256 не совпадает с архивом: " + ", ".join(mismatches)
        )


def predict_spans(rows, ensemble: str, weights) -> list[dict[str, str]]:
    """Извлечь цены из проверенных диалогов с помощью K или M2."""
    if ensemble not in CUTS:
        raise ValueError(f"Неизвестный ансамбль: {ensemble!r}")

    threshold = threshold_for(weights, ensemble)
    source = weights / "tokenizer"
    tokenizer_file = source / "tokenizer.json"
    if not tokenizer_file.is_file():
        raise FileNotFoundError(
            f"Missing {tokenizer_file}. Try --weights or python -m src.demo"
        )
    if (not (weights / artifacts.TRAINING).exists()
            and artifacts.digest(tokenizer_file) != TOKENIZER_SHA256):
        raise ValueError("Unexpected tokenizer")

    import transformers

    check_snapshots(weights, ensemble)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        source, local_files_only=True, use_fast=True
    )
    return _answers(rank_spans(rows, ensemble, weights, tokenizer), threshold)
