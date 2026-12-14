"""Обучить и откалибровать пять моделей K из исходных CSV."""

import argparse
import csv
import math
import os
import pickle
import platform
import random
from collections import Counter
from importlib.metadata import version
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory

from src import experiment_rumodernbert_span_logit_averaging as averaging
from src import inference
from src import k_artifacts as artifacts
from src import rumodernbert_kfold_state as state
from src import rumodernbert_kfold_train as training
from src.audit_fit_positions import buyer_occurrences
from src.data_io import NONE, VERTICALS, read_dialogues
from src.dev_split import DEV_FRACTION, SEED, make_split
from src.experiment_val import input_rows
from src.rubert_span_inputs import SpanEncoder, training_positions


def prepare(train, val):
    """Восстановить порядок ID после сохранения и чтения разбиений v1."""
    key = itemgetter("chat_id")
    rest, dev, _ = make_split(train, val)
    fit, calibration, _ = make_split(sorted(rest, key=key), [])
    calibration.sort(key=key)
    pool = fit + sorted(dev, key=key)
    return state.make_folds(pool, calibration), calibration


def exclusion_reason(encoder, row):
    """Уточнить причину только для диалога без размеченных окон."""
    valid = [
        pos for pos in buyer_occurrences(row)
        if not pos.inside_number and not pos.in_escape
    ]
    if not valid:
        return "missing"
    if len(valid) > 1:
        return "ambiguous"
    _, reason = training_positions(encoder.windows(row), valid[0])
    if reason is None:
        raise ValueError("Разметка окон расходится с границами ответа")
    return reason


def encode_pool(encoder, folds):
    """Разметить каждый диалог один раз и отдельно описать части фолдов."""
    pool = folds[0][0] + folds[0][1]
    encoded = {}
    excluded = {}
    for row in pool:
        key = row["chat_id"]
        encoded[key] = training.epochs.labeled_windows(encoder, [row])
        if not encoded[key]:
            excluded[key] = exclusion_reason(encoder, row)

    def summary(rows):
        ids = [row["chat_id"] for row in rows]
        reasons = Counter(excluded[key] for key in ids if key in excluded)
        positive = sum(row["target"] != NONE for row in rows)
        return {
            "dialogues": len(rows), "positive": positive,
            "negative": len(rows) - positive,
            "used": len(rows) - reasons.total(), "excluded": reasons.total(),
            "reasons": dict(reasons),
            "windows": sum(len(encoded[key]) for key in ids),
        }

    parts = {
        name: {"train": summary(fit), "holdout": summary(held)}
        for name, (fit, held) in zip(state.LABELS, folds)
    }
    return encoded, {"pool": summary(pool), "folds": parts}


def calibrate(rows, ranks):
    """Выбрать порог по macro-F1 с исходным правилом для равных оценок."""
    scores = averaging.threshold.grid_scores(rows, ranks)
    threshold = averaging.choose(scores)
    return threshold, scores[threshold]


def check_cuda(torch):
    """Проверить доступность CUDA до обращения к Hugging Face."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна. Проверьте драйвер и PyTorch.")


def start_run(output, settings, *, resume):
    """Создать новый каталог или проверить параметры продолжения."""
    path = output / artifacts.TRAINING
    if resume:
        if artifacts.read_record(path) != settings:
            raise ValueError("Изменены данные или параметры запуска")
    else:
        output.mkdir(parents=True, exist_ok=False)
        state.freeze_json(path, settings)
    return artifacts.digest(path)


def check_base(offline):
    """Получить базовую ревизию и сверить исходные веса и конфигурацию."""
    from huggingface_hub import hf_hub_download

    paths = {}
    for name, expected in training.BASE_SHA256.items():
        path = hf_hub_download(
            training.CONFIG["model"], name,
            revision=training.CONFIG["revision"], local_files_only=offline,
        )
        paths[name] = Path(path)
        if artifacts.digest(paths[name]) != expected:
            raise ValueError(f"SHA-256 базовой модели не совпал: {name}")
    return paths["model.safetensors"].stat().st_size


def publish(folder, run, component, **metrics):
    """Опубликовать готовый снимок целиком в пределах одной ФС."""
    if folder.exists():
        raise FileExistsError(folder)
    with TemporaryDirectory(dir=folder.parent) as temp:
        pending = Path(temp) / folder.name
        pending.mkdir()
        component.save_pretrained(pending)
        record = dict(
            name=folder.name, run=run,
            files=artifacts.file_hashes(pending), **metrics,
        )
        state.write_json(pending / artifacts.RECORD, record)
        pending.rename(folder)
    return artifacts.digest(folder / artifacts.RECORD)


def train_fold(folder, run, seed, examples, held, tokenizer):
    """Обучить фолд с восстановлением на границе эпох."""
    import numpy as np
    import torch
    import transformers

    if folder.exists():
        return artifacts.verify(folder, run)
    work = folder.parent / "checkpoints" / folder.name
    work.mkdir(parents=True, exist_ok=True)
    size = training.CONFIG["batch_size"]
    steps = math.ceil(len(examples) / size)
    identity = {
        "run": run, "fold": folder.name, "seed": seed,
        "steps_per_epoch": steps,
    }
    store = state.ResumeState(work, identity)
    try:
        resume = store.load(
            lambda p: torch.load(p, map_location="cpu", weights_only=True)
        )
    except (KeyError, TypeError, EOFError, pickle.UnpicklingError) as error:
        raise ValueError(f"Повреждено состояние resume: {work}") from error
    training.seed_runtime(torch, np, seed)
    model = training.SPAN.load_modern(torch, transformers)
    model.train()
    optimizer = training.make_optimizer(torch, model)
    order = list(range(len(examples)))
    shuffle = random.Random(seed)
    history = []
    if resume is not None:
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        order, history = resume["order"], resume["history"]
        if sorted(order) != list(range(len(examples))):
            raise ValueError(f"Неверный порядок окон: {folder.name}")
        rng = resume["rng"]
        kind, keys, *rest = rng["numpy"]
        rng["numpy"] = (kind, np.array(keys, dtype="uint32"), *rest)
        training.restore_rng(torch, np, shuffle, rng)
        del resume

    for epoch in range(len(history) + 1, state.EPOCH_COUNT + 1):
        batches = training.epochs.shuffled_batches(order, shuffle, size)
        loss, seconds = training.fit_epoch(
            torch, tokenizer, model, optimizer, examples, batches,
            f"{folder.name} {epoch}/{state.EPOCH_COUNT}",
            lambda *_: None, state.EPOCH_COUNT - epoch,
        )
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        with torch.inference_mode():
            held_loss = training.epochs.qa_loss(torch, tokenizer, model, held)
        model.train()
        history.append({
            "epoch": epoch, "train_loss": loss,
            "holdout_loss": held_loss, "seconds": seconds,
        })
        rng = training.rng_state(torch, np, shuffle)
        # weights_only принимает списки, но не массивы NumPy.
        kind, keys, *rest = rng["numpy"]
        rng["numpy"] = (kind, keys.tolist(), *rest)
        store.save(dict(
            epoch=epoch, global_step=steps * epoch, identity=identity,
            model=model.state_dict(), optimizer=optimizer.state_dict(),
            history=history, rng=rng, order=order,
        ), torch.save)
        print(f"{folder.name} {epoch}: loss={loss:.5f}, "
              f"holdout={held_loss:.5f}", flush=True)

    digest = publish(folder, run, model, history=history, seed=seed)
    store.cleanup()
    return digest


def run(args):
    """Выполнить запуск без чтения исторических весов и прогнозов."""
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    check_cuda(torch)
    import transformers

    train = args.data / "train.csv"
    val = args.data / "val.csv"
    folds, calibration = prepare(
        read_dialogues(train, labeled=True),
        input_rows(read_dialogues(val, labeled=True)),
    )
    positive = {r["vertical"] for r in calibration if r["target"] != NONE}
    if positive != set(VERTICALS):
        raise ValueError("Калибровка требует цен во всех категориях")
    packages = (
        "torch", "transformers", "numpy", "safetensors",
        "tokenizers", "huggingface-hub", "tqdm",
    )
    settings = {
        "config": training.CONFIG, "seeds": list(state.SEEDS),
        "smoke": args.smoke, "grid": list(averaging.threshold.GRID),
        "fold_seed": state.SEED, "weights": inference.K,
        "split_seed": SEED, "dev_fraction": DEV_FRACTION,
        "base_sha256": training.BASE_SHA256,
        "train": artifacts.digest(train), "val": artifacts.digest(val),
        "python": platform.python_version(), "cuda": torch.version.cuda,
        "versions": {p: version(p) for p in packages},
    }
    output = args.output
    run_id = start_run(output, settings, resume=args.resume)
    report = output / artifacts.CALIBRATION
    with state.exclusive_run(output / ".lock"):
        if report.exists():
            return inference.threshold_for(output, "K")

        model_bytes = check_base(args.offline)
        if not args.smoke and not args.resume:
            budget = training.disk_budget(model_bytes, archive_bytes=0)
            training.check_disk(output, budget["required_bytes"])
        source = output / "tokenizer"
        if source.exists():
            tokenizer_hash = artifacts.verify(source, run_id)
        else:
            base = transformers.AutoTokenizer.from_pretrained(
                training.CONFIG["model"], revision=training.CONFIG["revision"],
                local_files_only=args.offline, use_fast=True,
            )
            tokenizer_hash = publish(source, run_id, base)
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            source, local_files_only=True, use_fast=True
        )
        training.SPAN.old.verify_decoding(tokenizer, trim_offsets=True)
        encoder = SpanEncoder(tokenizer, trim_offsets=True)
        encoded, statistics = encode_pool(encoder, folds)
        if args.smoke:
            import numpy as np

            result = training.gpu_smoke(
                torch, transformers, np, tokenizer,
                training.examples_for(folds[0][0], encoded),
            )
            state.freeze_json(output / "smoke.json", dict(
                result, examples=statistics,
            ))
            print(f"Пробный шаг выполнен. Loss {result['loss']:.5f}")
            return None

        snapshots = {"tokenizer": tokenizer_hash}
        for name, seed, (fit, held) in zip(
            state.LABELS, state.SEEDS, folds, strict=True
        ):
            examples = training.examples_for(fit, encoded)
            holdout = training.examples_for(held, encoded)
            if not examples or not holdout:
                raise ValueError(f"{name}: нет размеченных окон")
            snapshots[name] = train_fold(
                output / name, run_id, seed, examples, holdout, tokenizer
            )

        ranks = inference.rank_spans(
            input_rows(calibration), "K", output, tokenizer
        )
        threshold, metrics = calibrate(calibration, ranks)
        state.freeze_json(report, dict(
            threshold=threshold, metrics=metrics, run=run_id,
            snapshots=snapshots, rows=len(calibration), examples=statistics,
        ))
        return threshold


def main(argv=None):
    """Запустить обучение из командной строки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data"),
        help="Каталог с train.csv и val.csv (по умолчанию data)",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Каталог запуска K",
    )
    parser.add_argument(
        "--offline", action="store_true", help="Только локальный кеш",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume", action="store_true", help="Продолжить прерванный запуск",
    )
    mode.add_argument(
        "--smoke", action="store_true", help="Проверить один шаг AdamW",
    )
    args = parser.parse_args(argv)
    try:
        threshold = run(args)
    except ImportError as error:
        parser.error(f"{error}. Установите зависимости из requirements.txt.")
    except FileExistsError as error:
        parser.error(f"{error}. Укажите новый --output или --resume.")
    except (OSError, ValueError, RuntimeError, csv.Error,
            FloatingPointError) as error:
        parser.error(str(error))
    if threshold is not None:
        print(f"Порог K: {threshold}")


if __name__ == "__main__":
    main()
