"""Фиксация разбиений и состояния ночного RuModernBERT K."""

from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import errno
import io
import json
import os
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from time import sleep

from src.data_io import NONE, VERTICALS, signature
from src.dev_split import check_split
from src.make_submission import sha256


NAME = "rumodernbert_span_kfold"
WEIGHTS = Path("weights") / NAME
RUNS = Path("runs") / NAME
OUTPUT = Path("outputs") / NAME
SPLIT = Path("splits") / NAME
SEED = 43
SEEDS = (43, 17, 71, 101, 137)
EPOCH_COUNT = 4
N_FOLDS = len(SEEDS)
LABELS = tuple(f"fold_{number:02d}" for number in range(1, N_FOLDS + 1))


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path):
    return json.loads(path.read_bytes())


def replace_file(source, destination):
    for attempt in range(4):
        try:
            source.replace(destination)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 3:
                raise
            sleep(0.1 * (attempt + 1))


@contextmanager
def atomic_file(path):
    """Зафиксировать полностью записанный файл, оставляя предыдущий при сбое."""
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        pending = Path(file.name)
    try:
        with pending.open("wb") as file:
            yield file
            file.flush()
            os.fsync(file.fileno())
        replace_file(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def write_json(path, value):
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with atomic_file(path) as file:
        file.write(payload.encode("utf-8"))


def freeze_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Зафиксированный артефакт расходится: {path}")
    else:
        write_json(path, value)


@contextmanager
def exclusive_run(path):
    """Блокировка ОС освобождается даже после аварийного завершения Python."""
    with path.open("a+b") as file:
        if file.tell() == 0:
            file.write(b"\0")
            file.flush()
        file.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError(f"Уже есть активный процесс K: {path}") from error
            try:
                yield
            finally:
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Уже есть активный процесс K: {path}") from error
            try:
                yield
            finally:
                fcntl.flock(file, fcntl.LOCK_UN)


def strata(rows):
    counts = Counter((row["vertical"], row["target"] != NONE) for row in rows)
    return {v: {"price": counts[v, True], "none": counts[v, False]} for v in VERTICALS}


def make_folds(pool, calibration):
    # Очищенный Expanded содержит только одиночные группы по signature.
    check_split(pool, calibration, set(), set())
    groups = defaultdict(list)
    for row in pool:
        groups[row["vertical"], row["target"] != NONE].append(row["chat_id"])
    rng = Random(SEED)
    assignment = {}
    offset = 0
    for vertical in VERTICALS:
        for positive in (False, True):
            ids = groups[vertical, positive]
            rng.shuffle(ids)
            for index, key in enumerate(ids, offset):
                assignment[key] = index % N_FOLDS
            offset += len(ids)
    folds = []
    for index in range(N_FOLDS):
        train, holdout = [], []
        for row in pool:
            (holdout if assignment[row["chat_id"]] == index else train).append(row)
        folds.append((train, holdout))
    audit_folds(pool, calibration, folds)
    return folds


def audit_folds(pool, calibration, folds):
    universe = {row["chat_id"] for row in pool}
    train_counts, holdout_counts = Counter(), Counter()
    held_sizes = []
    calibration_ids = {row["chat_id"] for row in calibration}
    calibration_text = {signature(row) for row in calibration}
    if len(folds) != N_FOLDS:
        raise ValueError("Ожидаются пять обучающих фолдов")
    for train, holdout in folds:
        check_split(train, holdout, calibration_ids, calibration_text)
        ids = {row["chat_id"] for row in (*train, *holdout)}
        if ids != universe:
            raise ValueError("Фолд не покрывает исходный пул")
        train_counts.update(row["chat_id"] for row in train)
        holdout_counts.update(row["chat_id"] for row in holdout)
        held_sizes.append(len(holdout))
    if (holdout_counts != dict.fromkeys(universe, 1)
            or train_counts != dict.fromkeys(universe, N_FOLDS - 1)
            or max(held_sizes) - min(held_sizes) > 1):
        raise ValueError("Нарушена кратность или баланс обучающих фолдов")
    summaries = [strata(holdout) for _, holdout in folds]
    for vertical in VERTICALS:
        for label in ("price", "none"):
            sizes = [group[vertical][label] for group in summaries]
            if max(sizes) - min(sizes) > 1:
                raise ValueError("Нарушена стратификация обучающих фолдов")


def freeze_folds(directory, folds):
    records = {}
    for name, seed, (train, holdout) in zip(LABELS, SEEDS, folds, strict=True):
        entry = {"seed": seed}
        for kind, rows in (("train", train), ("holdout", holdout)):
            path = directory / f"{name}_{kind}.csv"
            content = io.StringIO(newline="")
            writer = csv.writer(content, lineterminator="\n")
            writer.writerow(["chat_id"])
            writer.writerows((row["chat_id"],) for row in rows)
            payload = content.getvalue().encode("utf-8")
            if path.exists():
                if path.read_bytes() != payload:
                    raise ValueError(f"Зафиксированные ID расходятся: {path}")
            else:
                with atomic_file(path) as file:
                    file.write(payload)
            entry[kind] = {"path": path.as_posix(), "sha256": sha256(path),
                           "rows": len(rows), "strata": strata(rows)}
        records[name] = entry
    return records


def write_epoch_table(path, rows):
    if rows:
        data = io.StringIO(newline="")
        writer = csv.DictWriter(data, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        with atomic_file(path) as file:
            file.write(data.getvalue().encode("utf-8"))


class Monitor:
    def __init__(self, directory):
        self.path = directory / "status.json"
        self.log_path = directory / "train.log"
        old = read_json(self.path) if self.path.is_file() else {}
        self.state = {"started_at": old.get("started_at", now()), "attempt_started_at": now(),
                      "status": "preflight", "fold": None, "epoch": None, "batch": None,
                      "progress": 0.0, "completed_folds": [], "loss": None,
                      "eta_seconds": None, "checkpoint": None, "error": None}

    def update(self, **fields):
        self.state.update(fields, updated_at=now())
        write_json(self.path, self.state)

    def log(self, message, *, console=True):
        line = f"{now()} {message}"
        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")
            file.flush()
            os.fsync(file.fileno())
        if console:
            print(line, flush=True)


class ResumeState:
    def __init__(self, directory, identity):
        self.directory = directory
        self.identity = identity
        self.pointer = directory / "resume.json"

    def committed(self):
        if not self.pointer.exists():
            if any((self.directory / f"resume_epoch_{epoch:02d}.pt").exists()
                   for epoch in range(2, EPOCH_COUNT + 1)):
                raise ValueError(f"Отсутствует указатель на сохранённые эпохи: {self.directory}")
            # Файл эпохи 1 мог остаться до первой фиксации указателя.
            return None
        marker = read_json(self.pointer)
        epoch = marker["epoch"]
        if type(epoch) is not int or not 1 <= epoch <= EPOCH_COUNT:
            raise ValueError("Некорректная эпоха resume")
        path = self.directory / f"resume_epoch_{epoch:02d}.pt"
        if (marker["identity"] != self.identity or marker["file"] != path.name
                or [row["epoch"] for row in marker["history"]] != list(range(1, epoch + 1))
                or not path.is_file() or sha256(path) != marker["sha256"]):
            raise ValueError(f"Несовместимый или повреждённый checkpoint: {path}")
        return path, epoch

    def load(self, deserialize):
        committed = self.committed()
        if committed is None:
            return None
        path, epoch = committed
        payload = deserialize(path)
        if (payload["identity"] != self.identity or payload["epoch"] != epoch
                or payload["global_step"] != epoch * self.identity["steps_per_epoch"]
                or payload["history"] != read_json(self.pointer)["history"]):
            raise ValueError("Состояние resume расходится с указателем")
        return payload

    def save(self, payload, serialize):
        epoch = payload["epoch"]
        previous = read_json(self.pointer) if self.pointer.exists() else None
        if (payload["identity"] != self.identity or not 1 <= epoch <= EPOCH_COUNT
                or epoch != (1 if previous is None else previous["epoch"] + 1)
                or (previous is not None and previous["identity"] != self.identity)):
            raise ValueError("Нарушена последовательность сохранения resume")
        path = self.directory / f"resume_epoch_{epoch:02d}.pt"
        with atomic_file(path) as file:
            serialize(payload, file)
        marker = {"epoch": epoch, "file": path.name,
                  "sha256": sha256(path), "identity": self.identity,
                  "history": payload["history"]}
        write_json(self.pointer, marker)
        self.cleanup(keep=path)
        return path

    def cleanup(self, keep=None):
        if keep is None:
            self.pointer.unlink(missing_ok=True)
        for epoch in range(1, EPOCH_COUNT + 1):
            path = self.directory / f"resume_epoch_{epoch:02d}.pt"
            if path != keep:
                path.unlink(missing_ok=True)
            for pending in self.directory.glob(f".{path.name}.*"):
                pending.unlink(missing_ok=True)


def retry_kind(error, oom_type=()):
    if isinstance(error, OSError) and (error.errno == errno.ENOSPC
                                      or getattr(error, "winerror", None) in (39, 112)):
        return "disk_full"
    if isinstance(error, oom_type):
        return "cuda_oom"
    if isinstance(error, OSError) and (error.errno in (errno.EAGAIN, errno.EBUSY, errno.EINTR,
                                                     errno.ETIMEDOUT)
                                      or getattr(error, "winerror", None) in (32, 33)):
        return "transient_io"
    return "fatal"
