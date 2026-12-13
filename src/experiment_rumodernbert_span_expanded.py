"""Подготовить expanded_train, обучить три seed и сравнить их на calibration."""

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from io import StringIO
import math
from pathlib import Path
from shutil import disk_usage
from time import perf_counter

from src import experiment_rumodernbert_span_epochs as epochs
from src import experiment_rumodernbert_span_logit_averaging as averaging
from src import experiment_rumodernbert_span_multiseed as multi
from src import experiment_rumodernbert_span_val as reference
from src import experiment_rumodernbert_span_voting as voting
from src.audit import print_table
from src.audit_fit_positions import buyer_occurrences
from src.data_io import NONE, VERTICALS, read_dialogues, signature
from src.dev_split import check_split, make_split, read_dev, save_dev_ids
from src.experiment_context import predictions_at
from src.make_submission import sha256
from src.restore_split import save_exclusions
from src.rubert_span_inputs import SpanEncoder, training_positions


SPAN = multi.SPAN
SPLIT = Path("splits/expanded_train")
OUTPUT = Path("weights/rumodernbert_span_expanded_v1")
OLD_CALIBRATION = multi.OUTPUT / "calibration.json"
OLD_SHA = "6c9abb1021472e9e88a0f836f36b68bc4d2774f73271b54f7f16a1aea8df7b4c"
OLD_CUTOFF = 0.03
SPLIT_V1 = Path("splits/v1")
HEADING = "### Фактические результаты Expanded Training на calibration"
COMMAND = "python -m src.experiment_rumodernbert_span_expanded --help"
PENDING = "Фактические результаты expanded-моделей ожидаются."
read_json = multi.read_json


def combine_fit(fit, dev, calibration, val):
    val_ids = {row["chat_id"] for row in val}
    val_dialogues = {signature(row) for row in val}
    check_split(fit, dev, val_ids, val_dialogues)
    expanded = fit + dev
    check_split(expanded, calibration, val_ids, val_dialogues)
    return expanded


def restore_v1(train, val, fit, dev, calibration):
    excluded = []
    rebuilt_rest, rebuilt_dev, _ = make_split(train, val, excluded=excluded)
    if ({r["chat_id"] for r in rebuilt_rest} != {r["chat_id"] for r in fit + calibration}
            or {r["chat_id"] for r in rebuilt_dev} != {r["chat_id"] for r in dev}):
        raise ValueError("Исходное разбиение v1 не воспроизвелось")
    exclusions = SPLIT_V1 / "excluded.csv"
    if not exclusions.is_file() or len(excluded) != 16:
        raise ValueError("Ожидаются 16 зафиксированных исключений v1")
    save_exclusions(exclusions, excluded)
    return dict(Counter(reason for _, _, reason in excluded))


def position_counts(rows):
    counts = {v: Counter() for v in VERTICALS}
    for row in rows:
        tally = counts[row["vertical"]]
        tally["dialogues"] += 1
        if row["target"] == NONE:
            tally["none"] += 1
            continue
        tally["positive"] += 1
        occurrences = list(buyer_occurrences(row))
        clean = sum(not hit.inside_number and not hit.in_escape for hit in occurrences)
        if not occurrences:
            tally["absent"] += 1
        elif clean == 1:
            tally["unique"] += 1
        elif clean > 1:
            tally["ambiguous"] += 1
        else:
            tally["position_excluded"] += 1
    return counts


def window_counts(dev, legacy_fit):
    archive_path = voting.DEV_REPORT
    SPAN.modern.verify_hashes({archive_path: averaging.DEV_ARCHIVE_SHA})
    manifest_path = voting.DEV_CACHE / "windows.json"
    digest = read_json(archive_path)["windows_sha256"]
    SPAN.modern.verify_hashes({manifest_path: digest})
    manifest = read_json(manifest_path)
    config = read_json(SPAN.CHECKPOINT / "config.json")
    layout = averaging.validated_windows(
        manifest["windows"], dev, config["cls_token_id"], SPAN.CONFIG["max_length"],
    )
    grouped = defaultdict(list)
    for row, window in layout:
        grouped[row["chat_id"]].append(window)
    if len(layout) != 4711:
        raise ValueError("Число окон бывшего dev расходится")
    counts = {v: Counter(legacy_fit["counts"][v]) for v in VERTICALS}
    for row in dev:
        tally = counts[row["vertical"]]
        windows = grouped[row["chat_id"]]
        if row["target"] == NONE:
            tally["none_windows"] += len(windows)
            continue
        occurrence = SPAN.old.unique_occurrence(row)
        if occurrence is None:
            continue
        tally["audited_positive"] += 1
        matches, loss = training_positions(windows, occurrence)
        if loss:
            tally[loss] += 1
        else:
            tally["positive_windows"] += len(matches)
            tally["positive_dialogues"] += 1
    return counts, digest


def audit_rows(fit, dev, legacy_fit):
    positions = position_counts(fit + dev)
    windows, manifest_sha = window_counts(dev, legacy_fit)
    counts = {}
    for v in VERTICALS:
        p, w = positions[v], windows[v]
        if p["unique"] != w["audited_positive"]:
            raise ValueError(f"{v}: число однозначных позиций расходится с разметкой")
        counts[v] = {
            **{name: p[name] for name in (
                "dialogues", "positive", "none", "unique", "ambiguous", "absent",
                "position_excluded",
            )},
            "tokenization_losses": p["unique"] - w["positive_dialogues"],
            "training_windows": w["positive_windows"] + w["none_windows"],
        }
    return counts, manifest_sha


def save_or_check(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Зафиксированный артефакт расходится: {path}")
    else:
        SPAN.write_json(path, value)


def load_data():
    started = perf_counter()
    protocol, fit, calibration, control, ranks = multi.load_protocol()
    # CSV val участвует только в проверке пересечений, CSV test только в сверке SHA-256.
    with (SPLIT_V1 / "checksums.sha256").open(encoding="utf-8") as file:
        inputs = {Path(path): digest for digest, path in (line.split() for line in file)}
    SPAN.modern.verify_hashes(inputs)
    train = read_dialogues(SPAN.rubert.TRAIN, labeled=True)
    dev = read_dev(epochs.DEV_IDS, train)
    val = read_dialogues(SPAN.rubert.VAL, labeled=True)
    if (len(train), len(fit), len(dev), len(calibration), len(val)) != (
            19876, 12712, 3973, 3175, 3621):
        raise ValueError("Размеры исходных выборок расходятся")
    expanded = combine_fit(fit, dev, calibration, val)
    excluded = restore_v1(train, val, fit, dev, calibration)
    counts, dev_manifest_sha = audit_rows(fit, dev, control["audit"]["modernbert"])
    fields = tuple(next(iter(counts.values())))
    total = {field: sum(row[field] for row in counts.values()) for field in fields}
    if (total["dialogues"], total["positive"], total["training_windows"]) != (16685, 5691, 18659):
        raise ValueError("Expanded fit или его архивный подсчёт окон расходится")
    SPLIT.mkdir(parents=True, exist_ok=True)
    fit_ids = SPLIT / "fit_ids.csv"
    save_dev_ids(fit_ids, expanded, preserve_order=True)
    audit = {
        "dataset": "expanded_train", "parts": {"fit": len(fit), "former_dev": len(dev)},
        "calibration_dialogues": len(calibration), "official_val_audited": len(val),
        "fit_ids_sha256": sha256(fit_ids), "former_dev_windows_sha256": dev_manifest_sha,
        "original_sha256": {p.as_posix(): h for p, h in inputs.items()},
        "exclusions": excluded, "by_vertical": counts, "total": total,
    }
    audit_path = SPLIT / "audit.json"
    save_or_check(audit_path, audit)
    protocol.update(dataset="expanded_train", fit_dialogues=len(expanded),
                    fit_windows=total["training_windows"], split_audit_sha256=sha256(audit_path),
                    fit_ids_sha256=audit["fit_ids_sha256"])
    return protocol, expanded, calibration, control, ranks, audit, perf_counter() - started


def native_audit(protocol, fit):
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        SPAN.CHECKPOINT, use_fast=True, local_files_only=True,
    )
    SPAN.old.verify_decoding(tokenizer, trim_offsets=True)
    windows = epochs.labeled_windows(SpanEncoder(tokenizer, trim_offsets=True), fit)
    if len(windows) != protocol["fit_windows"]:
        raise ValueError("Фактическое число окон не совпало с архивным аудитом")
    legacy = read_json(multi.OUTPUT / "protocol.json")["fit_windows"]
    seed_17 = multi.OUTPUT / "seed_17"
    run_path = seed_17 / "run.json"
    initialization = seed_17 / "initialization.json"
    archived = read_json(OLD_CALIBRATION)
    SPAN.modern.verify_hashes({run_path: archived["runs_sha256"]["seed_17"]})
    SPAN.modern.verify_hashes({
        initialization: read_json(run_path)["artifacts_sha256"]["initialization.json"],
    })
    original_digest = read_json(initialization)["windows_in_fit_order_sha256"]
    if epochs.digest_json(windows[:legacy]) != original_digest:
        raise ValueError("Изменились токены, метки или порядок прежних fit-окон")
    protocol["fit_windows_sha256"] = epochs.digest_json(windows)
    protocol_sha = multi.freeze(protocol, output=OUTPUT)
    print(f"Токенизация py-ml подтверждена, SHA-256 протокола {protocol_sha}.", flush=True)


def show_audit(audit, seconds):
    headers = ("Вертикаль", "Диалогов", "Цен", "NONE", "Однозначно", "Неоднозначно",
               "Нет у покупателя", "Исключено правилом позиции", "Потери при токенизации",
               "Обучающих окон")
    groups = [*audit["by_vertical"].items(), ("Всего", audit["total"])]
    print_table(headers, [(v, *counts.values()) for v, counts in groups])
    remaining = sum(not (OUTPUT / f"seed_{seed}").exists() for seed in multi.SEEDS)
    bytes_per_seed = sum(p.stat().st_size for p in (multi.CONTROL_WEIGHTS, multi.MANIFEST,
                                                    multi.CONTROL_LOGITS)) + 2**20
    free = disk_usage(SPLIT).free
    estimate = remaining * bytes_per_seed
    print(f"Аудит {seconds:.1f} с. Исключения v1 {audit['exclusions']}. "
          f"SHA-256 списка {audit['fit_ids_sha256']}.", flush=True)
    print(f"Оценка для {remaining} оставшихся seed: {estimate / 2**30:.2f} ГиБ. "
          f"Свободно {free / 2**30:.1f} ГиБ. Полный цикл около 125–150 минут.",
          flush=True)
    if free < estimate:
        raise OSError("Не хватает места для оставшихся артефактов")


def read_native_protocol(protocol):
    path = OUTPUT / "protocol.json"
    saved = read_json(path)
    expected_windows = saved.get("fit_windows_sha256")
    if not expected_windows or saved != {**protocol, "fit_windows_sha256": expected_windows}:
        raise ValueError("Нативный аудит expanded_train расходится с протоколом")
    return saved, sha256(path)


def model_sources(directory, seeds, protocol, protocol_sha, ranks):
    known, paths, checkpoints, receipts = {}, {}, {}, {}
    members = []
    if 43 not in seeds:
        known["seed_43"] = predictions_at(ranks, multi.CUTOFF)
        paths["seed_43"] = multi.CONTROL_LOGITS
        checkpoints["seed_43"] = (
            SPAN.CHECKPOINT, reference.SOURCE_FILES[multi.CONTROL_WEIGHTS],
        )
    for seed in seeds:
        name = f"seed_{seed}"
        member = directory / name
        checked = multi.verify_member(member, seed, protocol, protocol_sha)
        members.append(checked)
        run = checked[0]
        final = multi.last_epoch(member)
        checkpoints[name] = (final, run["weights_sha256"])
        paths[name] = final / "calibration_logits.json.gz"
        scores = read_json(final / "calibration_scores.json")["scores"]
        known[name] = predictions_at(scores, multi.CUTOFF)
        receipts[name] = sha256(member / "run.json")
    multi.verify_independence(members)
    return known, paths, checkpoints, receipts


def merge_logits(calibration, sources, provenance):
    known, paths, checkpoints, _ = sources
    config = read_json(SPAN.CHECKPOINT / "config.json")
    merged, hashes, windows = averaging.average_archives(
        calibration, multi.MANIFEST, paths, provenance, checkpoints, known, config,
        calibration=True, weights=multi.WEIGHTS,
    )
    if windows != 3699:
        raise ValueError("Ожидаются 3699 фиксированных окон calibration")
    return merged, hashes


def compare_variants(rows, old_ranks, new_ranks, old_known, new_known):
    old_oof, old_folds = averaging.oof_predictions(rows, old_ranks)
    new_oof, new_folds = averaging.oof_predictions(rows, new_ranks)
    ensembles = {
        "0,001": (predictions_at(old_ranks, multi.CUTOFF),
                  predictions_at(new_ranks, multi.CUTOFF)),
        "0,03": (predictions_at(old_ranks, OLD_CUTOFF), predictions_at(new_ranks, OLD_CUTOFF)),
        "OOF": (old_oof, new_oof),
    }
    individuals = {name: (first, new_known[name]) for name, first in old_known.items()}
    comparisons = {}
    for label, (first, second) in (ensembles | individuals).items():
        (before, after), changes, _ = reference.measures(rows, first, second)
        comparisons[label] = {"before": before, "after": after, "transitions": changes}
    return comparisons, old_folds, new_folds


def calibrate(rows, control_ranks, protocol, protocol_sha):
    started = perf_counter()
    old = read_json(OLD_CALIBRATION)
    old_protocol, _, _, _, _ = multi.load_protocol()
    old_protocol_path = multi.OUTPUT / "protocol.json"
    if read_json(old_protocol_path) != old_protocol:
        raise ValueError("Протокол прежнего Multi-seed расходится с архивом")
    old_sha = sha256(old_protocol_path)
    old_sources = model_sources(multi.OUTPUT, multi.NEW_SEEDS, old_protocol, old_sha, control_ranks)
    new_sources = model_sources(OUTPUT, multi.SEEDS, protocol, protocol_sha, control_ranks)
    if old["protocol_sha256"] != old_sha or old["runs_sha256"] != old_sources[3]:
        raise ValueError("Старые снимки расходятся с сохранённой calibration")
    path = OUTPUT / "calibration.json"
    if path.exists():
        report = read_json(path)
        if report["protocol_sha256"] != protocol_sha or report["runs_sha256"] != new_sources[3]:
            raise ValueError("Готовый отчёт относится к другому эксперименту")
        selection = report["selection"]
    else:
        provenance = protocol["calibration_provenance"]
        old_ranks, old_hashes = merge_logits(rows, old_sources, provenance)
        new_ranks, new_hashes = merge_logits(rows, new_sources, provenance)
        comparisons, old_folds, new_folds = compare_variants(
            rows, old_ranks, new_ranks, old_sources[0], new_sources[0],
        )
        old_fixed = next(g for g in old["grid"] if g["threshold"] == OLD_CUTOFF)
        if (old_hashes != old["logits_sha256"] or old_folds != old["folds"]
                or comparisons["0,001"]["before"] != old["fixed"]
                or comparisons["0,03"]["before"]["macro_f1"] != old_fixed["macro_f1"]
                or comparisons["OOF"]["before"] != old["oof"]
                or any(comparisons[name]["before"] != score
                       for name, score in old["individuals"].items())):
            raise ValueError("Старый Multi-seed не воспроизвёл прежнюю calibration")
        grid = averaging.threshold.grid_scores(rows, new_ranks)
        selected = averaging.choose(grid)
        selection = {
            "dataset": "expanded_train", "epoch": multi.EPOCH_COUNT, "weights": multi.WEIGHTS,
            "threshold": selected, "calibration_macro_f1": grid[selected]["macro_f1"],
            "oof_macro_f1": comparisons["OOF"]["after"]["macro_f1"],
            "weights_sha256": {name: info[1] for name, info in new_sources[2].items()},
            "protocol_sha256": protocol_sha,
        }
        report = {
            "rows": len(rows), "comparisons": comparisons, "old_folds": old_folds,
            "new_folds": new_folds, "selection": selection, "protocol_sha256": protocol_sha,
            "old_logits_sha256": old_hashes, "new_logits_sha256": new_hashes,
            "runs_sha256": new_sources[3], "old_calibration_sha256": OLD_SHA,
            "source_sha256": sha256(Path(__file__)), "seconds": perf_counter() - started,
        }
        SPAN.write_json(path, report)
    save_or_check(OUTPUT / "selection.json", selection)
    return report


def report_tables(report):
    for label, comparison in report["comparisons"].items():
        print(f"\n{label}\n")
        averaging.print_metrics(
            {"Прежний": comparison["before"], "Expanded": comparison["after"]},
            {"Expanded": comparison["transitions"]},
        )
    print("\nВнефолдовый выбор порога\n")
    print_table(("Фолд", "Размер", "Прежний порог", "Expanded порог",
                 "Прежний F1", "Expanded F1"), [
        (a["fold"], a["size"], a["threshold"], b["threshold"],
         f"{a['metrics']['macro_f1']:.9f}", f"{b['metrics']['macro_f1']:.9f}")
        for a, b in zip(report["old_folds"], report["new_folds"], strict=True)
    ])
    s = report["selection"]
    print(f"\nФиксация до val. Порог на полной calibration {s['threshold']}, "
          f"macro-F1 {s['calibration_macro_f1']:.9f}, OOF {s['oof_macro_f1']:.9f}.")


def log_results(report):
    buffer = StringIO()
    with redirect_stdout(buffer):
        report_tables(report)
    print(buffer.getvalue(), end="", flush=True)
    text = (f"Expanded Training завершён на calibration. "
            f"OOF macro-F1 **{report['selection']['oof_macro_f1']:.9f}**, "
            f"порог на полной calibration **{report['selection']['threshold']}**.")
    if HEADING not in reference.JOURNAL.read_text(encoding="utf-8").splitlines():
        with reference.JOURNAL.open("a", encoding="utf-8", newline="\n") as file:
            file.write(f"\n\n{HEADING}\n\n```powershell\n{COMMAND}\n```\n\n")
            for seed in multi.SEEDS:
                run = read_json(OUTPUT / f"seed_{seed}" / "run.json")
                file.write(f"Seed {seed}. Обучение {run['training_seconds']:.1f} с, "
                           f"весь прогон {run['seconds']:.1f} с, пик "
                           f"{run['peak_gpu_mib']:.0f} МиБ. "
                           f"SHA-256 весов `{run['weights_sha256']}`.\n\n")
            file.write(f"Сравнение {report['seconds']:.1f} с на {report['rows']} диалогах. "
                       f"Отчёт и хеши в `{OUTPUT.as_posix()}/calibration.json`.\n")
            file.write(f"{buffer.getvalue()}\n{text}\n")


def main(stage, seed=None, *, native=False):
    SPAN.modern.verify_hashes({OLD_CALIBRATION: OLD_SHA})
    protocol, fit, calibration, control, ranks, audit, seconds = load_data()
    if stage == "audit":
        show_audit(audit, seconds)
        if native:
            native_audit(protocol, fit)
        return
    protocol, protocol_sha = read_native_protocol(protocol)
    if stage == "train":
        prefix = f"Модель {multi.SEEDS.index(seed) + 1}/{len(multi.SEEDS)} · "
        multi.train_member(seed, protocol, protocol_sha, fit, calibration, control, ranks,
                           output=OUTPUT, fit_window_count=protocol["fit_windows"],
                           progress_prefix=prefix, source_path=Path(__file__))
    elif stage == "verify":
        multi.verify_member(OUTPUT / f"seed_{seed}", seed, protocol, protocol_sha)
    else:
        log_results(calibrate(calibration, ranks, protocol, protocol_sha))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "train", "verify", "calibrate"))
    parser.add_argument("--seed", type=int, choices=multi.SEEDS)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    if (args.stage in ("train", "verify")) != (args.seed is not None):
        parser.error("--seed требуется только для train и verify")
    if args.native and args.stage != "audit":
        parser.error("--native допустим только для audit")
    main(args.stage, args.seed, native=args.native)
