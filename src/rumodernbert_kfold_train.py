"""GPU-проверки и последовательное обучение одного фолда K."""

from collections import deque
from contextlib import contextmanager
import ctypes
import errno
import math
import os
from pathlib import Path
import random
from shutil import disk_usage
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from src import checkpoint_average
from src import experiment_rumodernbert_span_epochs as epochs
from src import rumodernbert_kfold_state as state
from src.experiment_val import input_rows
from src.make_submission import sha256
from src.rubert_span_inputs import SpanEncoder


SPAN = epochs.span
CONFIG = SPAN.CONFIG
MIB = 2**20
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
BASE_SHA256 = {
    "config.json": "5f3f50b3550e02831039ea9a1cb14d8f379af387f128dad55fff019dfaff935e",
    "model.safetensors": "3d219e3777862dbe138159400dc2088428fc8bd2171bbbc3d0b533f729c639ad",
}
ESTIMATED_EPOCH_OVERHEAD = 55
ESTIMATED_CALIBRATION_SECONDS = 360


@contextmanager
def keep_awake(log):
    winapi = ctypes.WinDLL("kernel32", use_last_error=True).SetThreadExecutionState
    winapi.argtypes = [ctypes.c_uint32]
    winapi.restype = ctypes.c_uint32
    if not winapi(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        log("Защита Windows от автоматического сна активна. Экран может отключаться.")
        yield
    finally:
        if not winapi(ES_CONTINUOUS):
            raise ctypes.WinError(ctypes.get_last_error())
        log("Временная защита от сна снята.")


def disk_budget(model_bytes, archive_bytes):
    parts = {"five_final_snapshots": 5 * model_bytes,
             "committed_and_pending_model_optimizer": 6 * model_bytes,
             "five_logit_archives_and_pending": 6 * archive_bytes,
             "manifests_and_margin": 512 * MIB}
    required = sum(parts.values())
    interrupted_folds = 18 * model_bytes + parts["manifests_and_margin"]
    return {**parts, "required_bytes": required,
            "maximum_with_parked_checkpoints_bytes": max(required, interrupted_folds)}


def local_runtime():
    # Установить до первого импорта HF-библиотек: обращение к сети исключено.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import numpy as np
    import torch
    import transformers
    from huggingface_hub import hf_hub_download

    versions = {"python": sys.version.split()[0], "torch": torch.__version__,
                "transformers": transformers.__version__, "cuda": torch.version.cuda}
    expected = {"python": "3.12.13", "torch": "2.5.1+cu121",
                "transformers": "5.14.1", "cuda": "12.1"}
    if versions != expected or not torch.cuda.is_available():
        raise RuntimeError(f"Ожидалось окружение py-ml с CUDA: {versions}, ожидалось {expected}")
    gpu = torch.cuda.get_device_properties(0)
    if "RTX 3060 Ti" not in gpu.name or gpu.total_memory < 7900 * MIB:
        raise RuntimeError(f"Ожидалась RTX 3060 Ti 8 ГБ, обнаружена {gpu.name}")
    paths = {name: Path(hf_hub_download(CONFIG["model"], name, revision=CONFIG["revision"],
                                       local_files_only=True))
             for name in ("config.json", "model.safetensors")}
    if any(path.parent.name != CONFIG["revision"] for path in paths.values()):
        raise ValueError("Локальные файлы относятся к другой ревизии")
    if sha256(SPAN.CHECKPOINT / "tokenizer.json") != SPAN.NEW_TOKENIZER_HASH:
        raise ValueError("Токенизатор модели C изменился")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        SPAN.CHECKPOINT, use_fast=True, local_files_only=True,
    )
    SPAN.old.verify_decoding(tokenizer, trim_offsets=True)
    base = {"model": CONFIG["model"], "revision": CONFIG["revision"],
            "sha256": {name: sha256(path) for name, path in paths.items()},
            "weight_bytes": paths["model.safetensors"].stat().st_size}
    if base["sha256"] != BASE_SHA256:
        raise ValueError("Локальные веса или конфиг базовой ревизии изменились")
    details = epochs.runtime_details(torch, transformers)
    return torch, transformers, np, tokenizer, base, details


def encode_pool(pool, tokenizer):
    encoder = SpanEncoder(tokenizer, trim_offsets=True)
    encoded = {row["chat_id"]: epochs.labeled_windows(encoder, [row]) for row in pool}
    if sum(map(len, encoded.values())) != 18659:
        raise ValueError("Число размеченных окон Expanded расходится с архивным аудитом")
    return encoded


def examples_for(rows, encoded):
    return [window for row in rows for window in encoded[row["chat_id"]]]


def seed_runtime(torch, np, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_optimizer(torch, model):
    return torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"],
                             weight_decay=CONFIG["weight_decay"])


def gpu_smoke(torch, transformers, np, tokenizer, examples):
    size = CONFIG["batch_size"]
    batch = sorted(examples, key=lambda item: len(item[0]), reverse=True)[:size]
    if len(batch) != size:
        raise ValueError("Для пробы нужен полный обучающий батч")
    started = perf_counter()
    seed_runtime(torch, np, state.SEED)
    torch.cuda.reset_peak_memory_stats()
    model = SPAN.load_modern(torch, transformers)
    model.train()
    optimizer = make_optimizer(torch, model)
    before = model.classifier.weight.detach().clone()
    loss = SPAN.old.train_step(torch, tokenizer, model, optimizer, batch)
    torch.cuda.synchronize()
    if (not math.isfinite(loss) or torch.equal(before, model.classifier.weight.detach())
            or not torch.isfinite(model.classifier.weight).all().item()):
        raise FloatingPointError("GPU-smoke не подтвердил конечное обновление QA-головы")
    return {"loss": loss, "batch_size": len(batch), "window_length": len(batch[0][0]),
            "peak_gpu_mib": torch.cuda.max_memory_allocated() / MIB,
            "peak_reserved_gpu_mib": torch.cuda.max_memory_reserved() / MIB,
            "seconds": perf_counter() - started}


def rng_state(torch, np, shuffle):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "shuffle": shuffle.getstate(), "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all()}


def restore_rng(torch, np, shuffle, rng):
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    shuffle.setstate(rng["shuffle"])
    torch.set_rng_state(rng["torch_cpu"])
    torch.cuda.set_rng_state_all(rng["torch_cuda"])


def holdout_metrics(torch, np, tokenizer, model, rows, examples, label):
    python, numpy = random.getstate(), np.random.get_state()
    model.eval()
    try:
        with torch.random.fork_rng(devices=[0]), torch.inference_mode():
            validation_loss = epochs.qa_loss(torch, tokenizer, model, examples)
            ranks = SPAN.old.rank_dialogues(torch, tokenizer, model, input_rows(rows),
                                            trim_offsets=True, progress_label=label)
        return validation_loss, epochs.assess(rows, ranks)
    finally:
        random.setstate(python)
        np.random.set_state(numpy)
        model.train()


def layout_of(path):
    with path.open("rb") as file:
        layout = checkpoint_average.read_layout(file)[1]
    return {name: (record["dtype"], record["shape"]) for name, record in layout.items()}


def verify_final(directory, identity):
    folder = directory / "final"
    if not folder.exists():
        return None
    record = state.read_json(folder / "run.json")
    completed = [item["epoch"] for item in record["history"]]
    if (record["identity"] != identity or record["status"] != "completed"
            or completed != list(range(1, state.EPOCH_COUNT + 1))
            or set(record["sha256"]) != {"model.safetensors", "config.json"}):
        raise ValueError(f"Снимок завершённого фолда несовместим: {folder}")
    SPAN.modern.verify_hashes({folder / name: sha for name, sha in record["sha256"].items()})
    expected = layout_of(SPAN.CHECKPOINT / "model.safetensors")
    observed = layout_of(folder / "model.safetensors")
    if observed != expected:
        raise ValueError(f"Тензоры QA-снимка расходятся с исходной архитектурой: {folder}")
    return record


def publish_final(directory, model, identity, history, initialization, attempt_seconds=0.0):
    path = directory / "final"
    if path.exists():
        raise FileExistsError(f"Путь финального снимка занят: {path}")
    with TemporaryDirectory(dir=directory, prefix=".publish-") as temp:
        pending = Path(temp) / "final"
        model.save_pretrained(pending, safe_serialization=True)
        expected = layout_of(SPAN.CHECKPOINT / "model.safetensors")
        if layout_of(pending / "model.safetensors") != expected:
            raise ValueError("Сохранённый снимок не соответствует архитектуре QA")
        record = {
            "status": "completed", "completed_at": state.now(), "identity": identity,
            "history": history, "initialization": initialization,
            "last_attempt_seconds_before_final_save": attempt_seconds,
            "sha256": {name: sha256(pending / name)
                       for name in ("model.safetensors", "config.json")},
        }
        state.write_json(pending / "run.json", record)
        pending.rename(path)
    verified = verify_final(directory, identity)
    state.ResumeState(directory, identity).cleanup()
    return verified


def check_disk(directory, required_bytes):
    free = disk_usage(directory).free
    if free < required_bytes:
        raise OSError(errno.ENOSPC, f"Свободно {free / 2**30:.2f} ГиБ, нужно "
                                   f"{required_bytes / 2**30:.2f} ГиБ", str(directory))
    return free


def estimated_remaining(batch, steps, elapsed, future_epochs):
    remaining_training = elapsed * ((future_epochs + 1) * steps - batch) / batch
    return remaining_training + (future_epochs + 1) * ESTIMATED_EPOCH_OVERHEAD + (
        ESTIMATED_CALIBRATION_SECONDS
    )


def fit_epoch(torch, tokenizer, model, optimizer, examples, batches, label, heartbeat,
              future_epochs):
    from tqdm import tqdm

    loss_sum = 0.0
    recent = deque(maxlen=20)
    lr = CONFIG["learning_rate"]
    started = perf_counter()
    last_write = started - 20
    with tqdm(batches, desc=label, unit="батч", dynamic_ncols=True,
              disable=False) as progress:
        for index, indices in enumerate(progress, start=1):
            batch = [examples[i] for i in indices]
            loss = SPAN.old.train_step(torch, tokenizer, model, optimizer, batch)
            if optimizer.param_groups[0]["lr"] != lr:
                raise ValueError("Learning rate изменился внутри фолда")
            loss_sum += loss * len(batch)
            recent.append(loss)
            average = sum(recent) / len(recent)
            elapsed = perf_counter() - started
            eta = estimated_remaining(index, len(batches), elapsed, future_epochs)
            progress.set_postfix(loss_20=f"{average:.6f}", lr=f"{lr:.2e}",
                                 eta_run=f"{eta / 60:.0f}m", refresh=False)
            if perf_counter() - last_write >= 15 or index == len(batches):
                heartbeat(index, average, elapsed)
                last_write = perf_counter()
    torch.cuda.synchronize()
    return loss_sum / len(examples), perf_counter() - started


def train_fold(torch, transformers, np, tokenizer, directory, identity, examples,
               held, held_examples, monitor, earlier_epochs, save_metrics):
    attempt_started = perf_counter()
    cached = verify_final(directory, identity)
    if cached is not None:
        return cached
    store = state.ResumeState(directory, identity)
    resume = store.load(lambda path: torch.load(path, map_location="cpu", weights_only=False))
    seed = identity["seed"]
    seed_runtime(torch, np, seed)
    model = SPAN.load_modern(torch, transformers)
    model.train()
    optimizer = make_optimizer(torch, model)
    shuffle = random.Random(seed)
    order = list(range(len(examples)))
    history = []
    if resume is None:
        if (directory / "resume_epoch_01.pt").is_file():
            monitor.log(f"{identity['fold']}: файл первой эпохи остался без фиксации; "
                        "возобновление с начала фолда.")
        head = {name: value for name, value in model.state_dict().items()
                if name.startswith(("head.", "classifier."))}
        initialization = {"seed": seed, "qa_head_sha256": epochs.tensor_digest(torch, head)}
    else:
        model.load_state_dict(resume["model"], strict=True)
        optimizer.load_state_dict(resume["optimizer"])
        order, history = resume["order"], resume["history"]
        initialization = resume["initialization"]
        if sorted(order) != list(range(len(examples))):
            raise ValueError("Порядок обучающих окон resume расходится")
        restore_rng(torch, np, shuffle, resume["rng"])
        del resume
        monitor.log(f"{identity['fold']}: восстановлена эпоха {len(history)}, "
                    f"следующий шаг AdamW {len(history) * identity['steps_per_epoch'] + 1}.")
    steps = identity["steps_per_epoch"]
    name = identity["fold"]
    for epoch in range(len(history) + 1, state.EPOCH_COUNT + 1):
        started = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        batches = epochs.shuffled_batches(order, shuffle, CONFIG["batch_size"])
        label = f"Fold {state.LABELS.index(name) + 1}/5 | Epoch {epoch}/4"
        finished = earlier_epochs + epoch - 1
        checkpoint = store.pointer.as_posix() if store.pointer.exists() else None
        monitor.update(status="training", fold=name, epoch=epoch, batch=0, batches=steps,
                       global_step=(epoch - 1) * steps, checkpoint=checkpoint, error=None)
        monitor.log(f"{label} | {steps} батчей | обучающих окон {len(examples)}")

        def heartbeat(batch, loss, elapsed):
            done = finished + batch / steps
            epoch_eta = elapsed * (steps - batch) / batch
            future = state.N_FOLDS * state.EPOCH_COUNT - finished - 1
            eta = round(estimated_remaining(batch, steps, elapsed, future))
            monitor.update(batch=batch, loss=loss, progress=done / 20, eta_seconds=eta,
                           global_step=(epoch - 1) * steps + batch)
            monitor.log(f"{label} | {batch}/{steps} | loss_20={loss:.6f} | lr=2e-5 | "
                        f"ETA эпохи {epoch_eta:.0f} c, обучения {eta:.0f} c", console=False)

        loss, train_seconds = fit_epoch(
            torch, tokenizer, model, optimizer, examples, batches, label, heartbeat,
            state.N_FOLDS * state.EPOCH_COUNT - finished - 1,
        )
        optimizer.zero_grad(set_to_none=True)
        evaluated_at = perf_counter()
        monitor.update(status="holdout", batch=steps, loss=loss)
        holdout_loss, score = holdout_metrics(
            torch, np, tokenizer, model, held, held_examples, f"{label} | Holdout",
        )
        with torch.no_grad():
            for value in model.parameters():
                if any(not torch.isfinite(block).all().item()
                       for block in value.detach().reshape(-1).split(1_000_000)):
                    raise FloatingPointError("Неконечный параметр в конце эпохи")
        history.append({
            "epoch": epoch, "steps": steps, "global_step": epoch * steps, "train_loss": loss,
            "calibration_loss": holdout_loss, "calibration_windows": len(held_examples),
            "learning_rate": optimizer.param_groups[0]["lr"], "train_seconds": train_seconds,
            "calibration_seconds": perf_counter() - evaluated_at,
            "epoch_seconds": perf_counter() - started,
            "peak_gpu_mib": torch.cuda.max_memory_allocated() / MIB,
            "peak_reserved_gpu_mib": torch.cuda.max_memory_reserved() / MIB,
            "batch_order_sha256": epochs.digest_json(batches), "calibration": score,
        })
        monitor.update(status="checkpoint", eta_seconds=None)
        path = store.save({"epoch": epoch, "identity": identity, "global_step": epoch * steps,
                           "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "rng": rng_state(torch, np, shuffle), "order": order,
                           "history": history, "initialization": initialization}, torch.save)
        save_metrics(history)
        monitor.update(status="epoch_completed", checkpoint=path.as_posix())
        monitor.log(f"{label} | loss {loss:.6f} | holdout loss {holdout_loss:.6f} | "
                    f"macro-F1 {score['macro_f1']:.9f} | checkpoint {path.as_posix()}")
    return publish_final(directory, model, identity, history, initialization,
                         perf_counter() - attempt_started)
