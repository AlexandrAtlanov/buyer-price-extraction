"""Обучить два независимых RuModernBERT span и сравнить ансамбль на calibration."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
from itertools import combinations
import json
from pathlib import Path
from random import Random
from shutil import disk_usage
from tempfile import mkdtemp
from time import perf_counter
import traceback

from src import experiment_rumodernbert_span_epochs as epochs
from src import experiment_rumodernbert_span_logit_averaging as averaging
from src import experiment_rumodernbert_span_threshold as threshold
from src import experiment_rumodernbert_span_val as reference
from src.audit import print_table
from src.data_io import NONE, VERTICALS
from src.experiment_context import predictions_at
from src.experiment_previous_message_by_vertical import prices_by_id
from src.make_submission import sha256


SPAN = epochs.span
OUTPUT = Path("weights/rumodernbert_span_multiseed_v1")
SEEDS = (43, 17, 71)
NEW_SEEDS = SEEDS[1:]
WEIGHTS = {f"seed_{seed}": 1 / 3 for seed in SEEDS}
EPOCH_COUNT = SPAN.CONFIG["epochs"]
CUTOFF = averaging.THRESHOLD
MANIFEST = averaging.CAL_CACHE / "windows.json"
CONTROL_LOGITS = averaging.CAL_CACHE / "control.json.gz"
CONTROL_WEIGHTS = SPAN.CHECKPOINT / "model.safetensors"
CONTROL_FROZEN_SHA = "b1f58b27d01c813a429d3816f165c92a6985ace8890c71c838b87dd40e055a5d"
JOURNAL_HEADING = "### Фактические результаты Multi-seed ensemble на calibration"
COMMAND = "python -m src.experiment_rumodernbert_span_multiseed calibrate"


def read_json(path):
    return json.loads(path.read_bytes())


def load_protocol():
    fit, calibration, control, meta, ranks = epochs.load_control(verify_submission=False)
    SPAN.modern.verify_hashes({averaging.FROZEN: CONTROL_FROZEN_SHA,
                               averaging.CAL_REPORT: epochs.LOGIT_CAL_REPORT_SHA})
    frozen = read_json(averaging.FROZEN)
    archived = read_json(averaging.CAL_REPORT)
    if (frozen["grid"] != list(threshold.GRID)
            or frozen["fold_seed"] != averaging.selector.SEED
            or frozen["folds"] != averaging.selector.N_FOLDS):
        raise ValueError("Сетка порогов или схема фолдов расходятся с Logit Averaging")
    files = {MANIFEST: archived["logits_sha256"]["windows"],
             CONTROL_LOGITS: archived["logits_sha256"]["control"]}
    SPAN.modern.verify_hashes(files)
    provenance = {
        "calibration_ids_sha256": meta["input_sha256"][SPAN.rubert.CALIBRATION_IDS.as_posix()],
        "train_sha256": meta["input_sha256"][SPAN.rubert.TRAIN.as_posix()],
        "tokenizer_sha256": SPAN.NEW_TOKENIZER_HASH,
        "batch_size": SPAN.CONFIG["batch_size"],
        "trim_offsets": SPAN.CONFIG["trim_offsets"],
    }
    manifest = read_json(MANIFEST)
    if manifest["provenance"] != provenance or len(manifest["windows"]) != 3699:
        raise ValueError("Манифест окон calibration расходится")
    folds = averaging.selector.calibration_folds(calibration)
    protocol = {
        "config": SPAN.CONFIG, "seeds": list(SEEDS), "weights": WEIGHTS,
        "comparison_epoch": EPOCH_COUNT, "threshold": CUTOFF, "scheduler": None,
        "fit_dialogues": len(fit), "calibration_dialogues": len(calibration),
        "fit_windows": control["audit"]["modernbert"]["training_examples"],
        "calibration_provenance": provenance, "grid": frozen["grid"],
        "fold_seed": frozen["fold_seed"], "folds": frozen["folds"],
        "fold_ids_sha256": epochs.digest_json([[r["chat_id"] for r in fold] for fold in folds]),
        "input_sha256": meta["input_sha256"] | {p.as_posix(): h for p, h in files.items()},
        "archived_seed_43": {
            "available": ["config", "training loss and time by epoch", "peak GPU memory",
                          "final weights hash", "final calibration logits"],
            "missing": ["initial QA head and classifier hashes", "encoded fit window hash",
                        "recorded batch order hashes", "per-update LR trace",
                        "full RNG and training runtime settings", "calibration loss by epoch"],
        },
    }
    return protocol, fit, calibration, control, ranks


def freeze(protocol, *, output=None):
    output = OUTPUT if output is None else output
    output.mkdir(parents=True, exist_ok=True)
    path = output / "protocol.json"
    if path.exists():
        if read_json(path) != protocol:
            raise ValueError("Зафиксированный протокол Multi-seed изменился")
    else:
        SPAN.write_json(path, protocol)
    return sha256(path)


def last_epoch(directory):
    return directory / f"epoch_{EPOCH_COUNT:02d}"


def member_artifacts(directory):
    return [directory / name for name in (
        "initialization.json", "epoch_metrics.csv", "learning_rates.csv", "train.log",
        "windows.json",
    )] + [directory / f"epoch_{epoch:02d}" / name
          for epoch in range(1, EPOCH_COUNT + 1)
          for name in ("metrics.json", "calibration_scores.json")] + [
        last_epoch(directory) / name
        for name in ("model.safetensors", "config.json", "calibration_logits.json.gz")
    ]


def verify_training(directory, seed, protocol):
    initialization = read_json(directory / "initialization.json")
    rng_seeds = dict.fromkeys(("python", "numpy", "torch_cpu", "torch_cuda_all",
                               "batch_shuffle"), seed)
    if initialization["seed"] != seed or initialization["generator_seeds"] != rng_seeds:
        raise ValueError(f"Seed {seed}: генераторы расходятся")
    expected_windows = protocol.get("fit_windows_sha256")
    if expected_windows and initialization["windows_in_fit_order_sha256"] != expected_windows:
        raise ValueError(f"Seed {seed}: хеш размеченных fit-окон расходится с аудитом")
    table = epochs.read_epoch_table(directory)
    rates = epochs.read_learning_rates(directory)
    size = protocol["config"]["batch_size"]
    lr = protocol["config"]["learning_rate"]
    order, rng = list(range(protocol["fit_windows"])), Random(seed)
    steps = (len(order) + size - 1) // size
    if len(table) != EPOCH_COUNT or len(rates) != EPOCH_COUNT * steps:
        raise ValueError(f"Seed {seed}: не хватает эпох или обновлений AdamW")
    for row in table:
        batches = epochs.shuffled_batches(order, rng, size)
        if (row["batch_order_sha256"] != epochs.digest_json(batches)
                or int(row["steps"]) != steps):
            raise ValueError(f"Seed {seed}: порядок батчей не воспроизводится")
    for index, row in enumerate(rates):
        if (int(row["epoch"]) != index // steps + 1 or int(row["batch"]) != index % steps + 1
                or float(row["lr_used"]) != lr or float(row["lr_after_update"]) != lr):
            raise ValueError(f"Seed {seed}: изменился фактический LR или порядок шагов")
    if sha256(directory / "windows.json") != protocol["input_sha256"][MANIFEST.as_posix()]:
        raise ValueError(f"Seed {seed}: окна calibration расходятся с контрольными")
    return initialization, table


def verify_member(directory, seed, protocol, protocol_sha):
    run = read_json(directory / "run.json")
    if (run["protocol_sha256"] != protocol_sha
            or run["config"] != {**protocol["config"], "seed": seed}):
        raise ValueError(f"Seed {seed}: готовый снимок относится к другой конфигурации")
    files = run["artifacts_sha256"]
    expected = {p.relative_to(directory).as_posix(): p for p in member_artifacts(directory)}
    if files.keys() != expected.keys():
        raise ValueError(f"Seed {seed}: неполный список артефактов")
    SPAN.modern.verify_hashes({path: files[name] for name, path in expected.items()})
    initialization, table = verify_training(directory, seed, protocol)
    config = read_json(last_epoch(directory) / "config.json")
    base_config = read_json(SPAN.CHECKPOINT / "config.json")
    for saved in (config, base_config):
        saved.pop("transformers_version", None)
    if config != base_config:
        raise ValueError(f"Seed {seed}: конфигурация QA-снимка расходится с контролем")
    metrics = read_json(last_epoch(directory) / "metrics.json")
    for file, key in (("model.safetensors", "weights_sha256"),
                      ("calibration_logits.json.gz", "logits_sha256"),
                      ("calibration_scores.json", "scores_sha256")):
        relative = (last_epoch(directory) / file).relative_to(directory).as_posix()
        if files[relative] != metrics[key]:
            raise ValueError(f"Seed {seed}: хеш {file} расходится с метриками эпохи 4")
    if metrics["epoch"] != EPOCH_COUNT or metrics["weights_sha256"] != run["weights_sha256"]:
        raise ValueError(f"Seed {seed}: итоговый снимок не соответствует четвёртой эпохе")
    print(f"Seed {seed}: проверены веса {metrics['weights_sha256']}, логиты и журнал LR.",
          flush=True)
    return run, initialization, table


def train_member(seed, protocol, protocol_sha, fit, calibration, control, ranks,
                 *, output=None, fit_window_count=None, progress_prefix="", source_path=None):
    output = OUTPUT if output is None else output
    final = output / f"seed_{seed}"
    if final.exists():
        print(f"Seed {seed}: переиспользую готовый снимок.", flush=True)
        verify_member(final, seed, protocol, protocol_sha)
        return
    pending = Path(mkdtemp(prefix=f"seed_{seed}.pending-", dir=output))
    print(f"Seed {seed}: каталог текущего прогона {pending}.", flush=True)
    try:
        source_files = (Path(__file__), Path(epochs.__file__), Path(averaging.__file__))
        if source_path is not None:
            source_files += (source_path,)
        source = {path.name: sha256(path) for path in source_files}
        torch, transformers = SPAN.rubert.gpu_runtime()
        run = {"config": {**protocol["config"], "seed": seed}, "scheduler": None,
               "protocol_sha256": protocol_sha,
               "runtime": epochs.runtime_details(torch, transformers), "source_sha256": source}
        SPAN.write_json(pending / "run.json", run)
        start = perf_counter()
        history = epochs.train(
            torch, transformers, fit, calibration, control, ranks, pending,
            epoch_count=EPOCH_COUNT, seed=seed, fit_window_count=fit_window_count,
            fit_windows_sha256=protocol.get("fit_windows_sha256"), progress_prefix=progress_prefix,
        )
        verify_training(pending, seed, protocol)
        run.update({
            "seconds": perf_counter() - start,
            "training_seconds": sum(row["train_seconds"] for row in history),
            "peak_gpu_mib": max(row["peak_gpu_mib"] for row in history),
            "peak_reserved_gpu_mib": max(row["peak_reserved_gpu_mib"] for row in history),
            "weights_sha256": history[-1]["weights_sha256"],
            "artifacts_sha256": {p.relative_to(pending).as_posix(): sha256(p)
                                 for p in member_artifacts(pending)},
        })
        SPAN.write_json(pending / "run.json", run)
        pending.rename(final)
    except Exception:
        with (pending / "train.log").open("a", encoding="utf-8") as file:
            traceback.print_exc(file=file)
        raise
    print(f"Seed {seed}: снимок сохранён в {final}.", flush=True)


def verify_independence(members):
    for (first, init_a, rows_a), (second, init_b, rows_b) in combinations(members, 2):
        if init_a["windows_in_fit_order_sha256"] != init_b["windows_in_fit_order_sha256"]:
            raise ValueError("Изменился исходный порядок размеченных fit-окон")
        if (init_a["qa_head_sha256"] == init_b["qa_head_sha256"]
                or init_a["classifier_sha256"] == init_b["classifier_sha256"]
                or first["weights_sha256"] == second["weights_sha256"]
                or any(a["batch_order_sha256"] == b["batch_order_sha256"]
                       for a, b in zip(rows_a, rows_b, strict=True))):
            raise ValueError("Независимые прогоны совпали по голове, батчам или итоговым весам")


def agreement(rows, answers):
    ids = {row["chat_id"] for row in rows}
    targets = {row["chat_id"]: row["target"] for row in rows}
    predictions = {name: prices_by_id(variant, ids) for name, variant in answers.items()}
    errors = {name: {key for key in ids if by_id[key] != targets[key]}
              for name, by_id in predictions.items()}
    exact = {name: {key for key in ids if by_id[key] == targets[key] != NONE}
             for name, by_id in predictions.items()}
    by_pair = []
    for a, b in combinations(predictions, 2):
        by_pair.append({
            "models": [a, b],
            "same_answers": sum(predictions[a][key] == predictions[b][key] for key in ids),
            "shared_errors": len(errors[a] & errors[b]),
            "only_a_exact": len(exact[a] - exact[b]),
            "only_b_exact": len(exact[b] - exact[a]),
        })
    only = {}
    for name, matched in exact.items():
        others = set().union(*(prices for key, prices in exact.items() if key != name))
        only[name] = len(matched - others)
    union = set.union(*exact.values())
    return {"by_pair": by_pair, "all_wrong": len(set.intersection(*errors.values())),
            "any_exact_price": len(union), "only_exact_price": only,
            "additional_exact_vs_seed_43": len(union - exact["seed_43"])}


def evaluate_members(calibration, control_ranks, protocol, protocol_sha):
    ready = {seed: verify_member(OUTPUT / f"seed_{seed}", seed, protocol, protocol_sha)
             for seed in NEW_SEEDS}
    verify_independence(list(ready.values()))
    checkpoints = {"seed_43": (SPAN.CHECKPOINT, reference.SOURCE_FILES[CONTROL_WEIGHTS])}
    paths = {"seed_43": CONTROL_LOGITS}
    known = {"seed_43": predictions_at(control_ranks, CUTOFF)}
    for seed, (run, _, _) in ready.items():
        name = f"seed_{seed}"
        path = last_epoch(OUTPUT / name)
        checkpoints[name] = (path, run["weights_sha256"])
        paths[name] = path / "calibration_logits.json.gz"
        known[name] = predictions_at(read_json(path / "calibration_scores.json")["scores"], CUTOFF)
    cached = OUTPUT / "calibration.json"
    snapshot_sha = {f"seed_{seed}": sha256(OUTPUT / f"seed_{seed}" / "run.json")
                    for seed in NEW_SEEDS}
    if cached.exists():
        report = read_json(cached)
        if report["runs_sha256"] != snapshot_sha or report["protocol_sha256"] != protocol_sha:
            raise ValueError("Готовое сравнение относится к другому протоколу или снимкам")
        return report
    start = perf_counter()
    config = read_json(SPAN.CHECKPOINT / "config.json")
    ranks, hashes, windows = averaging.average_archives(
        calibration, MANIFEST, paths, protocol["calibration_provenance"], checkpoints,
        known, config, calibration=True, weights=WEIGHTS,
    )
    report = averaging.evaluate_calibration(calibration, known["seed_43"], ranks)
    individuals = {"seed_43": report["control"]}
    shifts = {}
    for seed in NEW_SEEDS:
        name = f"seed_{seed}"
        (_, individuals[name]), shifts[name], _ = reference.measures(
            calibration, known["seed_43"], known[name],
        )
    report.update({
        "individuals": individuals, "individual_transitions": shifts,
        "agreement": agreement(calibration, known), "rows": len(calibration),
        "windows": windows, "weights": WEIGHTS, "logits_sha256": hashes,
        "runs_sha256": snapshot_sha, "protocol_sha256": protocol_sha,
        "source_sha256": sha256(Path(__file__)), "seconds": perf_counter() - start,
    })
    SPAN.write_json(cached, report)
    return report


def show_report(report):
    averaging.print_metrics({**report["individuals"], "Ансамбль, 0,001": report["fixed"],
                             "Ансамбль, OOF": report["oof"]}, {
        **report["individual_transitions"], "Ансамбль, 0,001": report["fixed_transitions"],
        "Ансамбль, OOF": report["oof_transitions"],
    })
    print("\nПорог выбран на четырёх фолдах и применён к пятому.\n")
    print_table(("Фолд", "Диалогов", "Порог", "Macro-F1"), [
        (f["fold"], f["size"], f["threshold"], f"{f['metrics']['macro_f1']:.9f}")
        for f in report["folds"]
    ])
    stats = report["agreement"]
    print("\nПопарные совпадения и ошибки при пороге 0,001.\n")
    print_table(("Пара", "Одинаковые ответы", "Общие ошибки", "Цена точна только у первой",
                 "Цена точна только у второй"), [
        (" / ".join(p["models"]), p["same_answers"], p["shared_errors"],
         p["only_a_exact"], p["only_b_exact"]) for p in stats["by_pair"]
    ])
    print(f"\nОбщие ошибки всех трёх моделей — {stats['all_wrong']}. Хотя бы одна модель "
          f"выдала точную цену в {stats['any_exact_price']} диалогах. Дополнительно к seed 43 "
          f"доступно {stats['additional_exact_vs_seed_43']} точных цен. Уникально для модели "
          f"{stats['only_exact_price']}.")


def log_results(report):
    buffer = StringIO()
    with redirect_stdout(buffer):
        show_report(report)
    print(buffer.getvalue(), end="", flush=True)
    journal = reference.JOURNAL
    summary = (
        f"Multi-seed завершён на calibration. Макро-F1 seed 17 "
        f"**{report['individuals']['seed_17']['macro_f1']:.9f}**, seed 71 "
        f"**{report['individuals']['seed_71']['macro_f1']:.9f}**, ансамбль при 0,001 "
        f"**{report['fixed']['macro_f1']:.9f}**, ансамбль OOF **{report['oof']['macro_f1']:.9f}**."
    )
    if JOURNAL_HEADING not in journal.read_text(encoding="utf-8").splitlines():
        with journal.open("a", encoding="utf-8", newline="\n") as file:
            file.write(f"\n\n{JOURNAL_HEADING}\n\n```powershell\n{COMMAND}\n```\n\n")
            for seed in NEW_SEEDS:
                run = read_json(OUTPUT / f"seed_{seed}" / "run.json")
                file.write(f"Seed {seed}. Обучение {run['training_seconds']:.1f} с, весь прогон "
                           f"{run['seconds']:.1f} с, пик {run['peak_gpu_mib']:.0f} МиБ. "
                           f"SHA-256 весов `{run['weights_sha256']}`.\n\n")
            file.write(f"{report['rows']} диалогов, {report['windows']} окон. Сравнение "
                       f"{report['seconds']:.1f} с. Версии, параметры CUDA и хеши в `run.json` "
                       f"каждого seed и `{OUTPUT.as_posix()}/calibration.json`.\n\n")
            file.write(f"{buffer.getvalue()}\n{summary}\n")


def main(stage, seed):
    if stage == "plot":
        for member in NEW_SEEDS:
            epochs.plot(OUTPUT / f"seed_{member}")
        return
    protocol, fit, calibration, control, ranks = load_protocol()
    protocol_sha = freeze(protocol)
    if stage == "preflight":
        remaining = sum(not (OUTPUT / f"seed_{n}").exists() for n in NEW_SEEDS)
        estimate = remaining * (CONTROL_WEIGHTS.stat().st_size + CONTROL_LOGITS.stat().st_size
                                + MANIFEST.stat().st_size + 2**20)
        free = disk_usage(OUTPUT).free
        print(f"Fit {len(fit)}, calibration {len(calibration)}. Seed {NEW_SEEDS}, "
              f"эпоха {EPOCH_COUNT}, AdamW constant LR {SPAN.CONFIG['learning_rate']:.0e}. "
              f"Артефакты незавершённых seed около {estimate / 2**30:.2f} ГиБ, "
              f"свободно {free / 2**30:.1f} ГиБ.", flush=True)
        if free < estimate:
            raise OSError("Не хватает места для оставшихся артефактов")
    elif stage == "train":
        train_member(seed, protocol, protocol_sha, fit, calibration, control, ranks)
    elif stage == "verify":
        verify_member(OUTPUT / f"seed_{seed}", seed, protocol, protocol_sha)
    else:
        log_results(evaluate_members(calibration, ranks, protocol, protocol_sha))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "train", "verify", "calibrate", "plot"))
    parser.add_argument("--seed", type=int, choices=NEW_SEEDS)
    args = parser.parse_args()
    if (args.stage in ("train", "verify")) != (args.seed is not None):
        parser.error("--seed требуется только для train и verify")
    main(args.stage, args.seed)
