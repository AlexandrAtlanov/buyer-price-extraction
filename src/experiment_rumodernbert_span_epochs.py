"""Обучение RuModernBERT span с оценкой после каждой эпохи."""

import argparse
from collections import deque
from contextlib import nullcontext
import csv
from hashlib import sha256 as sha256_bytes
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from random import Random
from shutil import copyfile, disk_usage
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

from src import experiment_rumodernbert_span as span
from src import experiment_rumodernbert_span_threshold as threshold
from src import experiment_rumodernbert_span_val as reference
from src.audit import print_table
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions
from src.dev_split import check_split, read_dev
from src.experiment_context import predictions_at
from src.experiment_val import input_rows
from src.make_submission import sha256, verify_answer, write_answer
from src.metrics import evaluate
from src.rubert_span_inputs import SpanEncoder, training_positions


EPOCHS = 8
THRESHOLD = 0.001
OUTPUT = Path("weights/rumodernbert_span_epochs_v1")
LINEAR_OUTPUT = Path("weights/rumodernbert_span_linear_v1")
WARMUP_RATIO = 0.10
LEGACY_SOURCE_SHA = "25f7af80cd0e532c52e895c0a3ecc80f1a148ff5228a2384a697209a472a9dfa"
LINEAR_SOURCE_SHA = "aadbea8c26d5d38ba79b7e957bc269250ad973d230dbb056d21268d299289cb7"
CONSTANT_TABLE_SHA = "a642777abebc97a032fded587f3e2a022c65135ce73f598032026cf5b13965a8"
LOGIT_CAL_REPORT_SHA = "f26fe6a056e6ee896bd17c18d718dce6e680a4e1df9b41821cbec4f89dca886c"
LR_FIELDS = ("step", "epoch", "batch", "lr_used", "lr_after_update")
DEV_IDS = span.modern.DEV_IDS
CAL_SCORES_SHA = "09d16b763f0b9be7b986dc4845cb823a0d2d3217759840f7aad8529bb17fb56a"
DEV_SCORES_SHA = "30160b7196297714ae3c6ea645b5648f5c8e8215b2cfab800bfe1b52187b35b8"
DEV_REPORT_SHA = "70014b6bd9d925c56f4dcdb39eec3a985d0660790d518ddc0f24ef3a13ee4dc2"
SUBMISSION = Path("submissions/07_rumodernbert_span_0001/answer.csv")
SUBMISSION_SHA = "97f9378fb9accc494f8b515e7a8122c4a9130f77cb8ee0e7fdad0092914a232d"
EPOCH_FIELDS = ("epoch", "steps", "train_loss", "calibration_loss", "calibration_windows",
                "learning_rate", "train_seconds", "calibration_seconds", "epoch_seconds",
                "peak_gpu_mib", "peak_reserved_gpu_mib")
METRIC_FIELDS = ("P", "T", "C", "f1", "precision", "recall", "exact_top", "exact_blocked",
                 "missed", "false_price", "wrong_price")


def load_control(*, verify_submission=True):
    fit, calibration, _, inputs = threshold.load_calibration()
    files = {threshold.CALIBRATION_SCORES: CAL_SCORES_SHA}
    if verify_submission:
        files[SUBMISSION] = SUBMISSION_SHA
    span.modern.verify_hashes(files)
    control = json.loads((span.CHECKPOINT / "run.json").read_bytes())
    if control["config"] != span.CONFIG or len(control["epoch_stats"]) != span.old.EPOCHS:
        raise ValueError("Исходные гиперпараметры расходятся со снимком")
    cache = json.loads(threshold.CALIBRATION_SCORES.read_bytes())["scores"]
    control_score = evaluate(calibration, predictions_at(cache, THRESHOLD))
    if round(control_score["macro_f1"], 9) != 0.865821346:
        raise ValueError("Контроль calibration при 0,001 расходится")
    metadata = {
        "config": {**span.CONFIG, "epochs": EPOCHS},
        "threshold": THRESHOLD, "scheduler": None, "warmup_steps": 0,
        "source_sha256": sha256(Path(__file__)),
        "input_sha256": {
            **inputs, **{path.as_posix(): digest for path, digest in files.items()},
        },
        "fit_dialogues": len(fit), "calibration_dialogues": len(calibration),
        "control_calibration": control_score,
    }
    return fit, calibration, control, metadata, cache


def available_space(output, *, epoch_count=EPOCHS):
    parent = next(path for path in output.resolve().parents if path.exists())
    snapshot_bytes = sum(
        p.stat().st_size for p in span.CHECKPOINT.iterdir() if p.is_file()
    )
    return disk_usage(parent).free, epoch_count * snapshot_bytes


def schedule_config(windows, epoch_count, batch_size):
    total = math.ceil(windows / batch_size) * epoch_count
    return {"type": "linear_warmup_linear_decay", "warmup_ratio": WARMUP_RATIO,
            "warmup_steps": int(total * WARMUP_RATIO), "total_steps": total,
            "peak_learning_rate": span.rubert.LEARNING_RATE}


def lr_factor(completed_steps, schedule):
    warmup, total = schedule["warmup_steps"], schedule["total_steps"]
    if completed_steps < warmup:
        return completed_steps / warmup
    return max(0.0, (total - completed_steps) / max(1, total - warmup))


def make_scheduler(torch, optimizer, schedule):
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: lr_factor(step, schedule),
    )


def update(step, optimizer, scheduler):
    used = optimizer.param_groups[0]["lr"]
    loss = step()
    if scheduler is not None:
        scheduler.step()
    return loss, used, optimizer.param_groups[0]["lr"]


def check_scheduler(torch):
    """Испытать тот же порядок вызовов на настоящем CPU AdamW."""
    schedule = schedule_config(20, 1, 1)
    peak = schedule["peak_learning_rate"]
    parameter = torch.nn.Parameter(torch.ones(1, device="cpu"))
    optimizer = torch.optim.AdamW([parameter], lr=peak, weight_decay=span.rubert.WEIGHT_DECAY)
    scheduler = make_scheduler(torch, optimizer, schedule)
    optimizer_steps = []
    hook = optimizer.register_step_post_hook(
        lambda *_: optimizer_steps.append(scheduler.last_epoch),
    )

    def step():
        optimizer.zero_grad(set_to_none=True)
        loss = parameter.square().mean()
        loss.backward()
        optimizer.step()
        return loss.item()

    try:
        rates = [update(step, optimizer, scheduler)[1:] for _ in range(20)]
    finally:
        hook.remove()
    used = [value[0] for value in rates]
    after = [value[1] for value in rates]
    if (optimizer_steps != list(range(20)) or scheduler.last_epoch != 20
            or used[:3] != [0.0, peak / 2, peak] or not peak > used[3] > 0
            or not math.isclose(used[-1], peak / 18) or after[-1] != 0
            or any(lr < 0 for lr in used + after)
            or not all(a > b for a, b in zip(after[1:-1], after[2:]))):
        raise ValueError(f"Короткая проверка scheduler провалилась: {rates}")
    print("Короткая проверка AdamW + LambdaLR: 20 обновлений, warmup 2, "
          "пик, спад, нулевой LR после последнего шага и порядок вызовов — OK.",
          flush=True)
    return {"updates": 20, "warmup_steps": 2, "passed": True, "rates": rates}


def digest_json(value):
    return sha256_bytes(json.dumps(value, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def shuffled_batches(order, rng, size):
    rng.shuffle(order)
    return [order[offset:offset + size] for offset in range(0, len(order), size)]


def tensor_digest(torch, tensors):
    digest = sha256_bytes()
    for name, value in sorted(tensors.items()):
        digest.update(digest_json((name, str(value.dtype), list(value.shape))).encode())
        raw = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        digest.update(raw)
    return digest.hexdigest()


def runtime_details(torch, transformers):
    cuda = torch.backends.cuda
    cudnn = torch.backends.cudnn
    device = torch.cuda.get_device_properties(0)
    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,driver_version", "--format=csv,noheader"],
            check=True, capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        driver = None
    return {
        "python": sys.version.split()[0], "torch": torch.__version__,
        "transformers": transformers.__version__, "tokenizers": version("tokenizers"),
        "safetensors": version("safetensors"), "numpy": version("numpy"),
        "tqdm": version("tqdm"), "cuda": torch.version.cuda, "cudnn": cudnn.version(),
        "device": device.name, "capability": [device.major, device.minor],
        "nvidia_smi_drivers": driver,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_debug_mode": torch.get_deterministic_debug_mode(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_benchmark": cudnn.benchmark, "cudnn_deterministic": cudnn.deterministic,
        "cudnn_allow_tf32": cudnn.allow_tf32, "matmul_allow_tf32": cuda.matmul.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "sdpa_backends": {name: getattr(cuda, f"{name}_sdp_enabled")()
                          for name in ("flash", "mem_efficient", "math", "cudnn")
                          if hasattr(cuda, f"{name}_sdp_enabled")},
        "env": {name: os.environ.get(name) for name in (
            "CUBLAS_WORKSPACE_CONFIG", "CUDA_VISIBLE_DEVICES", "CUDA_LAUNCH_BLOCKING",
            "PYTHONHASHSEED", "NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
        )},
    }


def labeled_windows(encoder, rows):
    """Использовать те же правила окон и меток, что при обучении."""
    examples = []
    for row in rows:
        if row["target"] == NONE:
            examples.extend((window.ids, 0, 0) for window in encoder.windows(row))
            continue
        occurrence = span.old.unique_occurrence(row)
        if occurrence is not None:
            matches, _ = training_positions(encoder.windows(row), occurrence)
            examples.extend(matches)
    return examples


def qa_loss(torch, tokenizer, model, examples):
    size = span.rubert.BATCH_SIZE
    weighted = []
    for start in range(0, len(examples), size):
        windows, starts, ends = zip(*examples[start:start + size])
        batch = span.rubert.batch_tensors(torch, tokenizer, windows)
        loss = model(
            **batch, start_positions=torch.tensor(starts, device="cuda:0"),
            end_positions=torch.tensor(ends, device="cuda:0"),
        ).loss.item()
        if not math.isfinite(loss):
            raise FloatingPointError(f"Неконечный calibration loss: {loss}")
        weighted.append(loss * len(windows))
    return math.fsum(weighted) / len(examples)


def assess(rows, ranks):
    if any(not math.isfinite(score) or not 0 <= score <= 1
           for _, score in ranks.values()):
        raise ValueError("Оценка фрагмента вне диапазона [0, 1]")
    answers = predictions_at(ranks, THRESHOLD)
    (score, _), _, _ = reference.measures(rows, answers, answers)
    diagnostics, _, _ = threshold.diagnostics(rows, ranks, answers)
    for v, values in diagnostics.items():
        score["by_vertical"][v].update(exact_top=values["exact_top"],
                                      exact_blocked=values["exact_blocked"])
    return score


def csv_row(report):
    score = report["calibration"]
    row = {field: report[field] for field in EPOCH_FIELDS}
    for field in ("lr_first", "lr_after_epoch", "batch_order_sha256"):
        if field in report:
            row[field] = report[field]
    row["macro_f1"] = score["macro_f1"]
    for field in ("P", "T", "C", "exact_top", "exact_blocked", "missed", "false_price",
                  "wrong_price"):
        row[field] = sum(score["by_vertical"][v][field] for v in VERTICALS)
    row["precision"] = row["C"] / row["P"] if row["P"] else None
    row["recall"] = row["C"] / row["T"] if row["T"] else None
    for v in VERTICALS:
        metrics = score["by_vertical"][v]
        row.update({f"{v}_{field}": metrics[field] for field in METRIC_FIELDS})
    return row


def save_table(output, history):
    rows = [csv_row(report) for report in history]
    with NamedTemporaryFile(
        "w", dir=output, delete=False, encoding="utf-8", newline="",
    ) as file:
        pending = Path(file.name)
        try:
            writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            file.close()
            pending.replace(output / "epoch_metrics.csv")
        finally:
            pending.unlink(missing_ok=True)


def calibration_capture(output, inputs, tokenizer, *, verify_offsets=False):
    from src import experiment_rumodernbert_span_logit_averaging as averaging
    from src import experiment_rumodernbert_span_voting as voting

    if any(row.keys() != {"chat_id", "vertical", "payload"} for row in inputs):
        raise ValueError("Архив логитов принимает только поля входа модели")
    span.modern.verify_hashes({averaging.CAL_REPORT: LOGIT_CAL_REPORT_SHA})
    reference_report = json.loads(averaging.CAL_REPORT.read_bytes())
    source = averaging.CAL_CACHE / "windows.json"
    span.modern.verify_hashes({source: reference_report["logits_sha256"]["windows"]})
    manifest = json.loads(source.read_bytes())
    if verify_offsets and manifest["windows"] != averaging.encode_windows(inputs, tokenizer):
        raise ValueError("Токены и символьные границы окон calibration расходятся")
    layout = averaging.validated_windows(
        manifest["windows"], inputs, tokenizer.cls_token_id, span.CONFIG["max_length"],
    )
    expected = [
        averaging.padded_inputs(batch, tokenizer.pad_token_id)
        for batch in averaging.batches_for(layout, span.rubert.BATCH_SIZE)
    ]
    manifest_path = output / "windows.json"
    copyfile(source, manifest_path)
    digest = sha256(manifest_path)

    def capture(torch, model, label):
        batches = iter(expected)

        def verify(_module, _args, kwargs):
            averaging.verify_input_batch(
                kwargs["input_ids"].tolist(), kwargs["attention_mask"].tolist(),
                next(batches), label,
            )

        hook = model.register_forward_pre_hook(verify, with_kwargs=True)
        try:
            saved = voting.capture_logits(
                torch, tokenizer, model, inputs, manifest["windows"], label,
            )
        finally:
            hook.remove()
        if next(batches, None) is not None:
            raise ValueError(f"{label}: пропущены батчи")
        return saved

    return capture, voting.save_logits, digest


def train(torch, transformers, fit, calibration, control, control_ranks, output,
          *, epoch_count=EPOCHS, schedule=None, seed=None, fit_window_count=None,
          fit_windows_sha256=None, progress_prefix=""):
    from tqdm import tqdm

    multiseed = seed is not None
    if multiseed and schedule is not None:
        raise ValueError("Multi-seed использует постоянный LR")
    seed = span.rubert.SEED if seed is None else seed
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        span.CHECKPOINT, use_fast=True, local_files_only=True,
    )
    span.old.verify_decoding(tokenizer, trim_offsets=True)
    encoder = SpanEncoder(tokenizer, trim_offsets=True)
    if fit_window_count is None:
        examples, audit = span.old.fit_examples(encoder, fit)
        if audit != control["audit"]["modernbert"]:
            raise ValueError("Окна fit расходятся с исходным обучением")
    else:
        examples = labeled_windows(encoder, fit)
        if len(examples) != fit_window_count:
            raise ValueError("Число окон expanded fit расходится с аудитом")
    windows_sha = digest_json(examples) if schedule or multiseed else None
    if fit_windows_sha256 and windows_sha != fit_windows_sha256:
        raise ValueError("Порядок окон или разметка expanded fit расходятся с аудитом")
    labeled = labeled_windows(encoder, calibration)
    if not labeled:
        raise ValueError("Нет размеченных окон для calibration loss")
    inputs = input_rows(calibration)
    capture = (calibration_capture(output, inputs, tokenizer, verify_offsets=multiseed)
               if schedule or multiseed else None)
    control_answers = {
        row["chat_id"]: row["target_price"]
        for row in predictions_at(control_ranks, THRESHOLD)
    }

    if multiseed:
        import numpy as np
        import random

        random.seed(seed)
        np.random.seed(seed)
    torch.manual_seed(seed)
    model = span.load_modern(torch, transformers)
    model.train()
    if schedule or multiseed:
        qa = {f"{part}.{name}": tensor for part in ("head", "classifier")
              for name, tensor in getattr(model, part).state_dict().items()}
        initialization = {
            "seed": seed,
            "qa_head_sha256": tensor_digest(torch, qa),
            "classifier_sha256": tensor_digest(torch, model.classifier.state_dict()),
            "windows_in_fit_order_sha256": windows_sha,
        }
        if multiseed:
            initialization["generator_seeds"] = dict.fromkeys(
                ("python", "numpy", "torch_cpu", "torch_cuda_all", "batch_shuffle"), seed,
            )
        span.write_json(output / "initialization.json", initialization)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=span.rubert.LEARNING_RATE,
        weight_decay=span.rubert.WEIGHT_DECAY,
    )
    rng = Random(seed)
    order = list(range(len(examples)))
    size = span.rubert.BATCH_SIZE
    steps = math.ceil(len(order) / size)
    if schedule and schedule_config(len(order), epoch_count, size) != schedule:
        raise ValueError("Число фактических обновлений расходится с расписанием")
    scheduler = make_scheduler(torch, optimizer, schedule) if schedule else None
    history = []
    lr_context = ((output / "learning_rates.csv").open("x", encoding="utf-8", newline="")
                  if scheduler is not None or multiseed else nullcontext())
    prefix = f"{progress_prefix}Seed {seed} · " if multiseed else ""
    with (output / "train.log").open("a", encoding="utf-8") as log, lr_context as lr_file:
        lr_writer = csv.DictWriter(lr_file, fieldnames=LR_FIELDS) if lr_file else None
        if lr_writer is not None:
            lr_writer.writeheader()
        for epoch in range(1, epoch_count + 1):
            start = perf_counter()
            torch.cuda.reset_peak_memory_stats()
            batches = shuffled_batches(order, rng, size)
            capture_epoch = capture is not None and (not multiseed or epoch == epoch_count)
            save_weights = not multiseed or epoch == epoch_count
            recent = deque(maxlen=20)
            loss_sum = 0.0
            lr_first = optimizer.param_groups[0]["lr"]
            with tqdm(
                batches, total=steps,
                desc=f"{prefix}Эпоха {epoch}/{epoch_count}", unit="батч",
                dynamic_ncols=True, disable=False,
            ) as progress:
                for batch_number, indices in enumerate(progress, start=1):
                    batch = [examples[i] for i in indices]
                    loss, lr_used, lr_after = update(
                        lambda: span.old.train_step(torch, tokenizer, model, optimizer, batch),
                        optimizer, scheduler,
                    )
                    if lr_writer is not None:
                        step_number = (epoch - 1) * steps + batch_number
                        if scheduler and (scheduler.last_epoch != step_number or lr_after < 0):
                            raise ValueError("Расписание отстало от обновлений AdamW")
                        if multiseed and lr_used != lr_after:
                            raise ValueError("Постоянный LR изменился")
                        lr_writer.writerow({
                            "step": step_number, "epoch": epoch, "batch": batch_number,
                            "lr_used": lr_used, "lr_after_update": lr_after,
                        })
                    loss_sum += loss * len(batch)
                    recent.append(loss)
                    progress.set_postfix(
                        loss_20=f"{sum(recent) / len(recent):.6f}",
                        lr=f"{lr_used:.2e}", refresh=False,
                    )
            if lr_file:
                lr_file.flush()
            torch.cuda.synchronize()
            train_seconds = perf_counter() - start
            optimizer.zero_grad(set_to_none=True)
            cal_start = perf_counter()
            with TemporaryDirectory(dir=output) as temp:
                checkpoint = output / f"epoch_{epoch:02d}"
                pending = Path(temp) / checkpoint.name
                model.eval()
                try:
                    with torch.random.fork_rng(devices=[0]):
                        with torch.inference_mode():
                            cal_loss = qa_loss(torch, tokenizer, model, labeled)
                            label = f"{prefix}Calibration {epoch}/{epoch_count}"
                            if capture_epoch:
                                captured = capture[0](torch, model, label)
                                ranks = captured["ranks"]
                            else:
                                ranks = span.old.rank_dialogues(
                                    torch, tokenizer, model, inputs, trim_offsets=True,
                                    progress_label=label,
                                )
                            torch.cuda.synchronize()
                            cal_seconds = perf_counter() - cal_start
                            peak = torch.cuda.max_memory_allocated() / 2**20
                            reserved = torch.cuda.max_memory_reserved() / 2**20
                        if save_weights:
                            model.save_pretrained(pending, safe_serialization=True)
                finally:
                    model.train()
                pending.mkdir(exist_ok=True)
                weights = sha256(pending / "model.safetensors") if save_weights else None
                span.write_json(pending / "calibration_scores.json", {"scores": ranks})
                record = {
                    "epoch": epoch, "steps": steps, "train_loss": loss_sum / len(order),
                    "calibration_loss": cal_loss, "calibration_windows": len(labeled),
                    "learning_rate": lr_used,
                    "train_seconds": train_seconds, "calibration_seconds": cal_seconds,
                    "epoch_seconds": perf_counter() - start, "peak_gpu_mib": peak,
                    "peak_reserved_gpu_mib": reserved, "weights_sha256": weights,
                    "scores_sha256": sha256(pending / "calibration_scores.json"),
                    "calibration": assess(calibration, ranks),
                }
                if capture_epoch:
                    logits_path = pending / "calibration_logits.json.gz"
                    captured["identity"] = {
                        "window_manifest_sha256": capture[2], "weights_sha256": weights,
                        "attention_mask_verified": True,
                    }
                    capture[1](logits_path, captured)
                    record["logits_sha256"] = sha256(logits_path)
                    del captured
                if capture_epoch or multiseed:
                    record.update({
                        "lr_first": lr_first, "lr_after_epoch": lr_after,
                        "batch_order_sha256": digest_json(batches),
                        "epoch_seconds": perf_counter() - start,
                    })
                if epoch == span.old.EPOCHS:
                    record["control_comparison"] = {
                        "same_weights_sha256": weights == reference.SOURCE_FILES[
                            span.CHECKPOINT / "model.safetensors"
                        ],
                        "same_calibration_answers": sum(
                            control_answers[row["chat_id"]] == row["target_price"]
                            for row in predictions_at(ranks, THRESHOLD)
                        ),
                        "train_loss_delta": (
                            record["train_loss"] - control["epoch_stats"][-1]["loss"]
                        ),
                    }
                span.write_json(pending / "metrics.json", record)
                pending.rename(checkpoint)
            history.append(record)
            save_table(output, history)
            macro, lr = record["calibration"]["macro_f1"], record["learning_rate"]
            summary = (
                f"{prefix}Эпоха {epoch}/{epoch_count}. Train loss {record['train_loss']:.6f}. "
                f"Calibration loss {cal_loss:.6f}, macro-F1 {macro:.9f}. LR {lr:.2e}. "
                f"Время {record['epoch_seconds']:.1f} с, пик {peak:.0f} МиБ."
            )
            print(summary, flush=True)
            print(summary, file=log, flush=True)
    if scheduler is not None and (scheduler.last_epoch != schedule["total_steps"]
                                  or optimizer.param_groups[0]["lr"] != 0.0):
        raise ValueError("Последнее обновление не завершило спад LR до нуля")
    return history


def select(history):
    return max(history, key=lambda report: (
        threshold.exact_macro(report["calibration"]), -report["epoch"],
    ))


def evaluate_dev(output, selected, fit, calibration):
    receipt = output / "dev.json"
    if receipt.exists():
        saved = json.loads(receipt.read_bytes())
        span.modern.verify_hashes({
            output / "selection.json": saved["selection_sha256"],
            output / "dev_predictions.csv": saved["predictions_sha256"],
        })
        print(f"Готовый dev, эпоха {selected['epoch']}, macro-F1 "
              f"{saved['candidate']['macro_f1']:.9f}.")
        return
    span.modern.verify_hashes({
        DEV_IDS: reference.SOURCE_FILES[DEV_IDS],
        threshold.DEV_SCORES: DEV_SCORES_SHA, threshold.DEV_REPORT: DEV_REPORT_SHA,
    })
    train_rows = read_dialogues(span.rubert.TRAIN, labeled=True)
    dev = read_dev(DEV_IDS, train_rows)
    check_split(fit + calibration, dev, set(), set())
    if len(dev) != 3973:
        raise ValueError("Ожидаются 3973 диалога dev")
    saved_dev = json.loads(threshold.DEV_SCORES.read_bytes())["scores"]
    baseline = predictions_at(saved_dev, THRESHOLD)
    if round(evaluate(dev, baseline)["macro_f1"], 9) != 0.852291865:
        raise ValueError("Расхождение контрольного dev")

    checkpoint = output / selected["checkpoint"]
    span.modern.verify_hashes({
        checkpoint / "model.safetensors": selected["weights_sha256"],
    })
    path = output / "dev_predictions.csv"
    if path.exists():
        candidate = read_predictions(path)
        verify_answer(path, dev, candidate)
    else:
        torch, transformers = span.rubert.gpu_runtime()
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            span.CHECKPOINT, use_fast=True, local_files_only=True,
        )
        model = span.load_modern(torch, transformers, checkpoint)
        ranks = span.old.rank_dialogues(
            torch, tokenizer, model, input_rows(dev), trim_offsets=True,
            progress_label="Dev",
        )
        candidate = predictions_at(ranks, THRESHOLD)
        write_answer(path, dev, candidate)
    (before, after), changes, _ = reference.measures(dev, baseline, candidate)
    span.write_json(receipt, {
        "control": before, "candidate": after, "transitions": changes,
        "selection_sha256": sha256(output / "selection.json"),
        "predictions_sha256": sha256(path),
    })
    print(f"Dev, эпоха {selected['epoch']}. Macro-F1 {before['macro_f1']:.9f} "
          f"→ {after['macro_f1']:.9f}.", flush=True)


def read_epoch_table(output):
    with (output / "epoch_metrics.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, strict=True))
    epochs = [int(row["epoch"]) for row in rows]
    if not epochs or epochs != list(range(1, len(epochs) + 1)):
        raise ValueError("Нарушена последовательность эпох в CSV")
    return rows


def read_learning_rates(output):
    with (output / "learning_rates.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, strict=True))
    if not rows or [int(row["step"]) for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Нарушена последовательность обновлений в журнале LR")
    return rows


def plot(output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    rows = read_epoch_table(output)
    history = read_learning_rates(output) if (output / "learning_rates.csv").exists() else []
    panels = [
        ("Loss", {"train_loss": "Train", "calibration_loss": "Calibration"}),
        ("Macro-F1", {"macro_f1": "Calibration"}),
        ("F1", {f"{v}_f1": v for v in VERTICALS}),
        ("Precision / recall", {"precision": "Precision", "recall": "Recall"}),
    ]
    size = len(panels) + bool(history)
    figure = Figure(figsize=(8, size * 3), layout="constrained")
    FigureCanvasAgg(figure)
    axes_list = figure.subplots(size)
    epochs = [int(row["epoch"]) for row in rows]
    for axes, (title, columns) in zip(axes_list, panels):
        for column, label in columns.items():
            series = [float(row[column]) if row[column] else math.nan for row in rows]
            axes.plot(epochs, series, marker="o", label=label)
        axes.set(xlabel="Эпоха", ylabel=title, xticks=epochs)
        axes.grid(alpha=0.25)
        axes.legend()
    if history:
        axes = axes_list[-1]
        steps = [0, *(int(row["step"]) for row in history)]
        rates = [float(history[0]["lr_used"]), *(float(row["lr_after_update"]) for row in history)]
        axes.plot(steps, rates)
        axes.set(xlabel="Выполнено обновлений AdamW", ylabel="LR")
        axes.grid(alpha=0.25)
    figure.savefig(output / "epoch_metrics.png", dpi=150)
    print(f"Графики по {len(epochs)} эпохам сохранены в {output / 'epoch_metrics.png'}.")


def compare_schedule(output, history, schedule, selection):
    span.modern.verify_hashes({OUTPUT / "epoch_metrics.csv": CONSTANT_TABLE_SHA})
    baseline = read_epoch_table(OUTPUT)
    rates = read_learning_rates(output)
    peak = schedule["peak_learning_rate"]
    if len(rates) != schedule["total_steps"] or any(
        not math.isclose(float(row["lr_used"]), peak * lr_factor(i, schedule))
        or not math.isclose(float(row["lr_after_update"]), peak * lr_factor(i + 1, schedule))
        for i, row in enumerate(rates)
    ):
        raise ValueError("Фактические LR расходятся с расписанием")
    comparisons = []
    for record, prior in zip(history, baseline[:len(history)], strict=True):
        current = csv_row(record)
        fields = ("train_loss", "calibration_loss", "macro_f1", *(f"{v}_f1" for v in VERTICALS))
        comparisons.append({
            "epoch": record["epoch"],
            "constant_lr": {k: float(prior[k]) for k in fields},
            "scheduled_lr": {k: current[k] for k in fields},
            "delta_macro_f1": current["macro_f1"] - float(prior["macro_f1"]),
        })
    report = {
        "threshold": THRESHOLD, "baseline_metrics_sha256": CONSTANT_TABLE_SHA,
        "primary_epoch": span.old.EPOCHS, "best_epoch": selection,
        "comparisons": comparisons, "learning_rates_sha256": sha256(output / "learning_rates.csv"),
        "initialization_sha256": sha256(output / "initialization.json"),
        "window_manifest_sha256": sha256(output / "windows.json"),
    }
    span.write_json(output / "comparison.json", report)
    print_table(("Эпоха", "Постоянный LR", "Warmup + Decay", "Δ макро-F1"), [
        (row["epoch"], f"{row['constant_lr']['macro_f1']:.9f}",
         f"{row['scheduled_lr']['macro_f1']:.9f}", f"{row['delta_macro_f1']:+.9f}")
        for row in comparisons
    ])
    print(f"Основное сравнение на эпохе {span.old.EPOCHS}; "
          f"лучший снимок по calibration — эпоха {selection['epoch']}.")
    print("Ограничение: повторные запуски с постоянным LR ранее расходились.")


def run(stage, output, *, linear=False):
    if stage == "plot":
        plot(output)
        return
    fit, calibration, control, metadata, control_ranks = load_control()
    epoch_count = span.old.EPOCHS if linear else EPOCHS
    schedule = None
    if linear:
        window_count = control["audit"]["modernbert"]["training_examples"]
        schedule = schedule_config(window_count, epoch_count, span.rubert.BATCH_SIZE)
        metadata["config"]["epochs"] = epoch_count
        metadata["scheduler"] = schedule
        metadata["warmup_steps"] = schedule["warmup_steps"]
        span.modern.verify_hashes({OUTPUT / "epoch_metrics.csv": CONSTANT_TABLE_SHA})
        print(f"AdamW обновлений: {schedule['total_steps']}, "
              f"warmup: {schedule['warmup_steps']}, "
              f"спад: {schedule['total_steps'] - schedule['warmup_steps']}.",
              flush=True)
    free, estimated = available_space(output, epoch_count=epoch_count)
    if linear:
        # Архивы прежнего прогона calibration дают оценку размера полных логитов.
        from src import experiment_rumodernbert_span_logit_averaging as averaging

        logits_bytes = (averaging.CAL_CACHE / "control.json.gz").stat().st_size
        manifest_bytes = (averaging.CAL_CACHE / "windows.json").stat().st_size
        estimated += epoch_count * logits_bytes + manifest_bytes
    control_times = [row["seconds"] for row in control["epoch_stats"]]
    epoch_seconds = math.fsum(control_times) / len(control_times)
    print(f"Контроль: {len(fit)} fit, {len(calibration)} calibration, "
          f"{epoch_seconds:.1f} с/эпоху. Свободно {free / 2**30:.1f} ГиБ. "
          f"Артефакты около {estimated / 2**30:.2f} ГиБ.", flush=True)
    if stage == "preflight":
        return
    paths = [output / f"epoch_{n:02d}" / "metrics.json" for n in range(1, epoch_count + 1)]
    if output.exists():
        if not all(path.exists() for path in paths):
            raise FileExistsError(
                "Неполный прогон сохранён. Для нового старта укажи --output."
            )
        stored = json.loads((output / "run.json").read_bytes())
        legacy_source = LINEAR_SOURCE_SHA if linear else LEGACY_SOURCE_SHA
        if stored.get("source_sha256") == legacy_source:
            metadata["source_sha256"] = legacy_source
        if any(stored[key] != value for key, value in metadata.items()):
            raise ValueError("Параметры сохранённого прогона расходятся")
        history = [json.loads(path.read_bytes()) for path in paths]
        for path, row in zip(paths, history, strict=True):
            files = {
                path.with_name("model.safetensors"): row["weights_sha256"],
                path.with_name("calibration_scores.json"): row["scores_sha256"],
            }
            if linear:
                files[path.with_name("calibration_logits.json.gz")] = row["logits_sha256"]
            span.modern.verify_hashes(files)
    else:
        if free < estimated + 2**30:
            raise OSError(f"Нужно около {(estimated + 2**30) / 2**30:.1f} ГиБ")
        torch, transformers = span.rubert.gpu_runtime()
        if linear:
            scheduler_check = check_scheduler(torch)
            metadata["runtime"] = runtime_details(torch, transformers)
            metadata["scheduler_check"] = scheduler_check
            metadata["command"] = [
                sys.executable, "-B", "-u", "-X", "utf8", "-m",
                "src.experiment_rumodernbert_span_epochs", *sys.argv[1:],
            ]
        output.mkdir(parents=True)
        span.write_json(output / "run.json", {
            **metadata, "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(0),
        })
        history = train(
            torch, transformers, fit, calibration, control, control_ranks, output,
            epoch_count=epoch_count, schedule=schedule,
        )

    save_table(output, history)
    winner = select(history)
    selection = {"epoch": winner["epoch"], "checkpoint": f"epoch_{winner['epoch']:02d}",
                 "weights_sha256": winner["weights_sha256"], "threshold": THRESHOLD,
                 "calibration_macro_f1": winner["calibration"]["macro_f1"],
                 "table_sha256": sha256(output / "epoch_metrics.csv")}
    receipt = output / "selection.json"
    if receipt.exists():
        if json.loads(receipt.read_bytes()) != selection:
            raise ValueError("Другой снимок уже был зафиксирован до dev")
    else:
        span.write_json(receipt, selection)
    print(f"Выбрана эпоха {selection['epoch']}, calibration macro-F1 "
          f"{selection['calibration_macro_f1']:.9f}.", flush=True)
    if linear:
        compare_schedule(output, history, schedule, selection)
        return
    evaluate_dev(output, selection, fit, calibration)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "run", "plot"))
    parser.add_argument("--scheduler", choices=("constant", "linear"), default="constant")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    linear = args.scheduler == "linear"
    run(args.stage, args.output or (LINEAR_OUTPUT if linear else OUTPUT), linear=linear)
