"""Контроль четырёх замороженных RuModernBERT span на официальном val."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from random import Random
from time import perf_counter

from src import experiment_rumodernbert_span_expanded as expanded
from src import experiment_rumodernbert_span_logit_averaging as averaging
from src import experiment_rumodernbert_span_multiseed_dev as dev
from src import experiment_rumodernbert_span_threshold_val as archived_val
from src import experiment_rumodernbert_span_voting as voting
from src import make_rumodernbert_span_submission as fifth
from src.audit import print_table
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions, signature
from src.dev_split import check_split, read_dev
from src.experiment_context import predictions_at
from src.experiment_previous_message_by_vertical import prices_by_id
from src.make_submission import sha256, write_answer
from src.metrics import evaluate


SPAN = expanded.SPAN
MULTI = expanded.multi
EPOCHS = expanded.epochs
REF = expanded.reference
OUTPUT = REF.OUTPUT / "rumodernbert_span_prefinal_val"
FROZEN = OUTPUT / "frozen.json"
MANIFEST = OUTPUT / "windows.json"
WEIGHTS = SPAN.CHECKPOINT / "model.safetensors"
LABELS = {
    "A": "Пятая отправка", "B": "Logit Averaging",
    "C": "Multi-seed", "D": "Expanded Multi-seed",
}
CUTOFFS = dict(A=0.001, B=0.025, C=0.03, D=0.9)
EXPANDED_SHA = "4757ee9dfa3b244390b4e1131dc0e283c1da517d402eedea6ef0a7af9cb781b5"
EXPANDED_SELECTION_SHA = "eb0421fd0e11ab8f03910b70ea310cee5c5525a7377779e387f8d265a781315a"
VAL_SCORES_SHA = "c7699cf735986dba68d3612011767dec7b23452356f4852865e582fa973f08a6"
COMMAND = (r"python -B -u -X utf8 "
           "-m src.experiment_rumodernbert_span_prefinal run")
HEADING = "### Фактические результаты предфинального сравнения на val"
PENDING = "Предфинальные оценки ансамблей на val ожидаются."
read_json = expanded.read_json


def submission_hashes():
    return {path.as_posix(): sha256(path) for path in sorted(Path("submissions").rglob("*"))
            if path.is_file()}


def configure():
    pinned = {
        averaging.FROZEN: MULTI.CONTROL_FROZEN_SHA,
        averaging.DEV_REPORT: dev.dev_tools.ENSEMBLE_SHA,
        MULTI.OUTPUT / "calibration.json": expanded.OLD_SHA,
        dev.OUTPUT / "dev.json": "fd478cafa3b799d31c71213a06f399a363b3671b03355d8aad92c07eb4f2eb11",
        expanded.OUTPUT / "calibration.json": EXPANDED_SHA,
        expanded.OUTPUT / "selection.json": EXPANDED_SELECTION_SHA,
        dev.dev_tools.SUBMISSION_RUN: dev.dev_tools.SUBMISSION_RUN_SHA,
    }
    SPAN.modern.verify_hashes(pinned)
    old = read_json(MULTI.OUTPUT / "calibration.json")
    new = read_json(expanded.OUTPUT / "calibration.json")
    reserve = read_json(averaging.FROZEN)
    selection = read_json(expanded.OUTPUT / "selection.json")
    source = read_json(dev.dev_tools.SUBMISSION_RUN)
    if (source["threshold"] != CUTOFFS["A"] or source["config"] != SPAN.CONFIG
            or source["checkpoint"] != SPAN.CHECKPOINT.as_posix()
            or read_json(averaging.DEV_REPORT)["selection"]["threshold"] != CUTOFFS["B"]
            or old["selection"]["threshold"] != CUTOFFS["C"]
            or read_json(dev.OUTPUT / "dev.json")["selection"]["threshold"] != CUTOFFS["C"]
            or selection != new["selection"] or selection["threshold"] != CUTOFFS["D"]
            or selection["epoch"] != 4 or old["weights"] != MULTI.WEIGHTS
            or selection["weights"] != MULTI.WEIGHTS or reserve["weights"] != averaging.WEIGHTS):
        raise ValueError("Порог, веса или конфигурация расходятся с журналом")
    control_weights = REF.SOURCE_FILES[WEIGHTS]
    checkpoints = {"control": (SPAN.CHECKPOINT, control_weights)}
    for name in list(averaging.WEIGHTS)[1:]:
        checkpoints[name] = (EPOCHS.OUTPUT / name, reserve["checkpoint_sha256"][name])
    for seed in MULTI.NEW_SEEDS:
        name = f"seed_{seed}"
        path = MULTI.OUTPUT / name
        SPAN.modern.verify_hashes({path / "run.json": old["runs_sha256"][name]})
        checkpoints[name] = (MULTI.last_epoch(path), read_json(path / "run.json")["weights_sha256"])
    for name, digest in selection["weights_sha256"].items():
        path = expanded.OUTPUT / name
        SPAN.modern.verify_hashes({path / "run.json": new["runs_sha256"][name]})
        if digest != read_json(path / "run.json")["weights_sha256"]:
            raise ValueError("Вес Expanded расходится с фиксацией")
        checkpoints[f"expanded_{name}"] = (MULTI.last_epoch(path), digest)
    weights = {
        "A": {"control": 1.0}, "B": averaging.WEIGHTS,
        "C": {"control": MULTI.WEIGHTS["seed_43"],
              **{name: weight for name, weight in MULTI.WEIGHTS.items() if name != "seed_43"}},
        "D": {f"expanded_{name}": weight for name, weight in MULTI.WEIGHTS.items()},
    }
    if len({digest for _, digest in checkpoints.values()}) != len(checkpoints):
        raise ValueError("В списке вычислений один хеш весов встречается дважды")
    files = {path / "model.safetensors": digest for path, digest in checkpoints.values()}
    config = SPAN.CHECKPOINT / "config.json"
    files.update({path / "config.json": REF.SOURCE_FILES[config] for path, _ in checkpoints.values()})
    files.update({SPAN.CHECKPOINT / name: REF.SOURCE_FILES[SPAN.CHECKPOINT / name]
                  for name in ("tokenizer.json", "tokenizer_config.json")})
    SPAN.modern.verify_hashes(files)
    submissions = submission_hashes()
    if submissions.get(EPOCHS.SUBMISSION.as_posix()) != EPOCHS.SUBMISSION_SHA:
        raise ValueError("Сохранённая пятая отправка изменилась")
    spec = {
        "configs": {name: {"threshold": CUTOFFS[name], "weights": value}
                    for name, value in weights.items()},
        "checkpoints": {name: {"path": path.as_posix(), "weights_sha256": digest}
                        for name, (path, digest) in checkpoints.items()},
        "source_sha256": {path.as_posix(): digest for path, digest in pinned.items()},
        "submission_sha256": submissions, "val_sha256": REF.VAL_FILES[SPAN.rubert.VAL],
        "tokenizer_sha256": SPAN.NEW_TOKENIZER_HASH, "batch_size": SPAN.rubert.BATCH_SIZE,
        "trim_offsets": True,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    expanded.save_or_check(FROZEN, spec)
    print(f"До чтения val сверены и зафиксированы четыре конфигурации, "
          f"{len(checkpoints)} уникальных снимков. SHA-256 {sha256(FROZEN)}.", flush=True)
    return spec, checkpoints, read_json(config)


def score_distribution(rows, ranks):
    counts = {name: Counter() for name in ("price", "NONE")}
    for row in rows:
        fragment, probability = ranks[row["chat_id"]]
        if fragment == NONE:
            band = "no_span"
        elif probability < 0.001:
            band = "below_0.001"
        elif probability < 0.03:
            band = "0.001_to_0.03"
        elif probability < 0.5:
            band = "0.03_to_0.5"
        elif probability < 0.9:
            band = "0.5_to_0.9"
        else:
            band = "0.9_and_above"
        counts["NONE" if row["target"] == NONE else "price"][band] += 1
    return {name: dict(value) for name, value in counts.items()}


def diagnose():
    path = OUTPUT / "expanded_diagnostics.json"
    if path.exists():
        report = read_json(path)
        if report["freeze_sha256"] != sha256(FROZEN):
            raise ValueError("Диагностика относится к другой фиксации")
        return report
    _, _, rows, _, control = MULTI.load_protocol()
    protocol_path = expanded.OUTPUT / "protocol.json"
    protocol_sha = sha256(protocol_path)
    protocol = read_json(protocol_path)
    saved = read_json(expanded.OUTPUT / "calibration.json")
    if saved["protocol_sha256"] != protocol_sha:
        raise ValueError("Протокол Expanded расходится с сохранённой calibration")
    sources = expanded.model_sources(expanded.OUTPUT, MULTI.SEEDS, protocol, protocol_sha, control)
    ranks, hashes = expanded.merge_logits(rows, sources, protocol["calibration_provenance"])
    if hashes != saved["new_logits_sha256"] or sources[3] != saved["runs_sha256"]:
        raise ValueError("Логиты Expanded расходятся с сохранённой calibration")
    oof, folds = averaging.oof_predictions(rows, ranks)
    if folds != saved["new_folds"]:
        raise ValueError("Прежние OOF-фолды Expanded не воспроизвелись")
    grid = averaging.threshold.grid_scores(rows, ranks)
    winner = averaging.choose(grid)
    if (winner != CUTOFFS["D"]
            or grid[winner]["macro_f1"] != saved["selection"]["calibration_macro_f1"]
            or evaluate(rows, oof)["macro_f1"] != saved["selection"]["oof_macro_f1"]):
        raise ValueError("Порог или метрики Expanded не воспроизвелись")
    history, third, distributions = {}, {}, {"ensemble": score_distribution(rows, ranks)}
    for seed in MULTI.SEEDS:
        key = f"seed_{seed}"
        directory = expanded.OUTPUT / key
        records = EPOCHS.read_epoch_table(directory)
        rates = EPOCHS.read_learning_rates(directory)
        if Counter(int(row["epoch"]) for row in rates) != {i: 1167 for i in range(1, 5)}:
            raise ValueError("Журнал обновлений Expanded расходится")
        history[key] = [{
            "epoch": int(row["epoch"]), "updates": int(row["steps"]),
            **{name: float(row[name]) for name in ("train_loss", "calibration_loss", "macro_f1")},
        } for row in records]
        third[key] = {name: (directory / "epoch_03" / name).is_file()
                      for name in ("model.safetensors", "calibration_logits.json.gz")}
        individual = read_json(MULTI.last_epoch(directory) / "calibration_scores.json")["scores"]
        distributions[key] = score_distribution(rows, individual)
    third_score = None
    if all(info["calibration_logits.json.gz"] for info in third.values()):
        paths = {name: expanded.OUTPUT / name / "epoch_03" / "calibration_logits.json.gz"
                 for name in MULTI.WEIGHTS}
        checkpoints = {}
        for name, archive in paths.items():
            record = read_json(archive.with_name("metrics.json"))
            SPAN.modern.verify_hashes({archive: record["logits_sha256"]})
            checkpoints[name] = (archive.parent, record["weights_sha256"])
        third_ranks, _, _ = averaging.average_archives(
            rows, MULTI.MANIFEST, paths, protocol["calibration_provenance"], checkpoints, {},
            read_json(SPAN.CHECKPOINT / "config.json"), calibration=True, weights=MULTI.WEIGHTS,
        )
        third_score = evaluate(rows, predictions_at(third_ranks, 0.001))
    report = {
        "freeze_sha256": sha256(FROZEN), "epochs": history, "third_epoch": third,
        "third_epoch_ensemble_at_0.001": third_score, "score_distribution": distributions,
        "threshold": winner, "oof_folds": folds,
        "grid": [{"threshold": cut, **entry} for cut, entry in grid.items()],
    }
    SPAN.write_json(path, report)
    return report


def print_diagnostics(report):
    print_table(("Seed", "Эпоха", "Обновлений", "Train loss", "Calibration loss", "Macro-F1 0,001"), [
        (name, row["epoch"], row["updates"], f"{row['train_loss']:.6f}",
         f"{row['calibration_loss']:.6f}", f"{row['macro_f1']:.9f}")
        for name, records in report["epochs"].items() for row in records
    ])
    print(f"Пороги OOF: {[fold['threshold'] for fold in report['oof_folds']]}. "
          f"Выбранный общий порог {report['threshold']}.")
    print_table(("Порог", "Macro-F1 calibration"), [
        (row["threshold"], f"{row['macro_f1']:.9f}") for row in report["grid"]
        if row["threshold"] in (0.001, 0.03, 0.45, 0.8, 0.9, 0.95)
    ])
    print(f"Артефакты третьих эпох: {report['third_epoch']}.")
    print(f"Расчёт ансамбля третьих эпох: {report['third_epoch_ensemble_at_0.001']}.", flush=True)


def val_inputs(spec):
    SPAN.modern.verify_hashes({
        SPAN.rubert.VAL: spec["val_sha256"],
        archived_val.PREDICTIONS: fifth.VAL_SHA,
        archived_val.REPORT: fifth.HASHES[archived_val.REPORT],
        archived_val.VAL_SCORES: VAL_SCORES_SHA,
    })
    _, fit, calibration, _, _ = MULTI.load_protocol()
    train = read_dialogues(SPAN.rubert.TRAIN, labeled=True)
    former_dev = read_dev(EPOCHS.DEV_IDS, train)
    fit_ids = expanded.SPLIT / "fit_ids.csv"
    expanded_protocol = read_json(expanded.OUTPUT / "protocol.json")
    SPAN.modern.verify_hashes({fit_ids: expanded_protocol["fit_ids_sha256"]})
    combined = read_dev(fit_ids, train)
    if combined != fit + former_dev or len(combined) != 16685:
        raise ValueError("Фактический expanded fit расходится с объединением")
    rows = read_dialogues(SPAN.rubert.VAL, labeled=True)
    ids = {row["chat_id"] for row in rows}
    if (len(rows), len(ids)) != (3621, 3621):
        raise ValueError("Ожидаются 3621 уникальный диалог официального val")
    check_split(combined, calibration, ids, {signature(row) for row in rows})
    fifth.verify_target_isolation(rows)
    archived = read_predictions(archived_val.PREDICTIONS)
    scores = read_json(archived_val.VAL_SCORES)["scores"]
    fifth.replay_val(lambda _rows, _label: predictions_at(scores, CUTOFFS["A"]), rows, archived)
    baseline = evaluate(rows, archived)["macro_f1"]
    if round(baseline, 12) != 0.855523578303:
        raise ValueError("Сохранённая пятая отправка не воспроизвелась на val")
    print(f"Из архивных оценок восстановлено {len(rows)}/{len(rows)} ответов пятой отправки. "
          f"Macro-F1 {baseline:.12f}.", flush=True)
    return rows, archived


def capture_missing(inputs, checkpoints, paths, provenance, config, *,
                    manifest=MANIFEST, label="Val"):
    missing = [name for name, path in paths.items() if not path.exists()]
    if not missing:
        return
    torch, transformers = SPAN.rubert.gpu_runtime()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        SPAN.CHECKPOINT, use_fast=True, local_files_only=True,
    )
    SPAN.old.verify_decoding(tokenizer, trim_offsets=True)
    if (tokenizer.cls_token_id, tokenizer.pad_token_id) != (
            config["cls_token_id"], config["pad_token_id"]):
        raise ValueError("CLS или padding токенизатора расходятся")
    items = averaging.encode_windows(inputs, tokenizer)
    layout = averaging.validated_windows(items, inputs, tokenizer.cls_token_id,
                                         SPAN.CONFIG["max_length"])
    expanded.save_or_check(manifest, {"provenance": provenance, "windows": items})
    manifest_sha = sha256(manifest)
    runtime = EPOCHS.runtime_details(torch, transformers)
    for name in missing:
        torch.cuda.reset_peak_memory_stats()
        directory, digest = checkpoints[name]
        model = SPAN.load_modern(torch, transformers, directory)
        torch.cuda.synchronize()
        started = perf_counter()
        saved = averaging.capture_matching_logits(
            torch, tokenizer, model, inputs, items, layout, f"{label} · {name}",
        )
        torch.cuda.synchronize()
        saved.update(
            identity={"window_manifest_sha256": manifest_sha, "weights_sha256": digest,
                      "attention_mask_verified": True},
            inference_seconds=perf_counter() - started, runtime=runtime,
            peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        voting.save_logits(paths[name], saved)
        del model, saved
        torch.cuda.empty_cache()


def shared_bootstrap(rows, answers, repeats=10000, seed=43):
    """Один набор повторно выбранных диалогов на вертикаль для всех моделей."""
    names = tuple(answers)
    strata = {v: [] for v in VERTICALS}
    for row in rows:
        key, target = row["chat_id"], row["target"]
        positive = target != NONE
        values = [answers[name][key] for name in names]
        strata[row["vertical"]].append((positive, *(a != NONE for a in values),
                                        *(positive and a == target for a in values)))
    size = len(names)
    samples = {name: {v: [] for v in (*VERTICALS, "macro_f1")} for name in names[1:]}
    rng = Random(seed)
    for _ in range(repeats):
        macro = [0.0] * size
        for vertical, group in strata.items():
            outcomes = Counter(rng.choices(group, k=len(group)))
            totals = [0] * (1 + 2 * size)
            for fields, count in outcomes.items():
                for index, value in enumerate(fields):
                    totals[index] += value * count
            t, p, c = totals[0], totals[1:1 + size], totals[1 + size:]
            f1 = [2 * exact / (issued + t) if issued + t else 0
                  for issued, exact in zip(p, c, strict=True)]
            for index, name in enumerate(names[1:], 1):
                delta = f1[index] - f1[0]
                samples[name][vertical].append(delta)
                macro[index] += delta / len(VERTICALS)
        for index, name in enumerate(names[1:], 1):
            samples[name]["macro_f1"].append(macro[index])
    return {name: {v: [REF.percentile(values, q) for q in (0.025, 0.975)]
                   for v, values in groups.items()} for name, groups in samples.items()}


def compare(rows, answers):
    metrics, comparisons = {}, {}
    ids = {row["chat_id"] for row in rows}
    by_id = {name: prices_by_id(predictions, ids) for name, predictions in answers.items()}
    for name in tuple(answers)[1:]:
        (before, after), changes, _ = REF.measures(rows, answers["A"], answers[name])
        metrics["A"], metrics[name] = before, after
        comparisons[name] = {
            "transitions": changes,
            "changed": sum(by_id["A"][key] != by_id[name][key] for key in ids),
            "delta_macro_f1": after["macro_f1"] - before["macro_f1"],
        }
    print("Общий парный bootstrap по вертикалям, 10 000 повторов, seed 43.", flush=True)
    for name, intervals in shared_bootstrap(rows, by_id).items():
        comparisons[name]["ci_95"] = intervals
    errors = {name: {r["chat_id"] for r in rows if r["target"] != prices[r["chat_id"]]}
              for name, prices in by_id.items()}
    return metrics, comparisons, {
        a: {b: len(first & second) for b, second in errors.items()} for a, first in errors.items()
    }


def run_val(spec, checkpoints, config, rows, archived):
    started = perf_counter()
    report_file = OUTPUT / "val.json"
    if report_file.exists():
        report = read_json(report_file)
        if report["freeze_sha256"] != sha256(FROZEN):
            raise ValueError("Готовый val относится к другой фиксации")
        SPAN.modern.verify_hashes({Path(p): digest for p, digest in report["output_sha256"].items()})
        return report
    inputs = fifth.model_inputs(rows)
    paths = {name: OUTPUT / f"{name}.json.gz" for name in checkpoints}
    provenance = {key: spec[key] for key in (
        "val_sha256", "tokenizer_sha256", "batch_size", "trim_offsets",
    )}
    capture_missing(inputs, checkpoints, paths, provenance, config)
    answers, hashes, extraction = {}, {}, {}
    for name, plan in spec["configs"].items():
        weights = plan["weights"]
        ranks, used, windows = averaging.average_archives(
            inputs, MANIFEST, {key: paths[key] for key in weights}, provenance,
            {key: checkpoints[key] for key in weights}, {"control": archived}, config,
            calibration=False, weights=weights, verified_masks=weights.keys(),
        )
        current = predictions_at(ranks, plan["threshold"])
        if name == "A":
            fifth.replay_val(lambda _rows, _label: current, rows, archived)
        extraction[name] = dev.extraction_audit(rows, current)
        path = OUTPUT / f"{name}_val_predictions.csv"
        write_answer(path, rows, current)
        answers[name] = read_predictions(path)
        hashes.update(used)
        hashes[path.as_posix()] = sha256(path)
    metrics, comparisons, intersections = compare(rows, answers)
    if round(metrics["A"]["macro_f1"], 12) != 0.855523578303:
        raise ValueError("Результат пятой отправки расходится после чтения CSV")
    report = {
        "freeze_sha256": sha256(FROZEN), "rows": len(rows), "windows": windows,
        "metrics": metrics, "comparisons": comparisons, "error_intersections": intersections,
        "bootstrap": {"seed": 43, "repeats": 10000, "shared_draws": True},
        "extraction": extraction, "output_sha256": {
            MANIFEST.as_posix(): hashes["windows"],
            **{path.as_posix(): hashes[name] for name, path in paths.items()},
            **{name: value for name, value in hashes.items() if name.endswith(".csv")},
        },
        "seconds": perf_counter() - started,
    }
    SPAN.write_json(report_file, report)
    return report


def show_results(report):
    header = ("Вариант", "Macro-F1", *VERTICALS, "Precision", "Recall",
              "P/T/C", "Пропуски", "Неверные строки", "Цены при NONE")
    lines = []
    for name, score in report["metrics"].items():
        verticals = score["by_vertical"]
        p, t, c, missed, wrong, false = (
            sum(values[key] for values in verticals.values())
            for key in ("P", "T", "C", "missed", "wrong_price", "false_price")
        )
        lines.append((f"{name} · {LABELS[name]}", f"{score['macro_f1']:.12f}",
                      *(f"{verticals[v]['f1']:.9f}" for v in VERTICALS),
                      f"{c / p:.9f}" if p else "—", f"{c / t:.9f}" if t else "—",
                      f"{p}/{t}/{c}", missed, wrong, false))
    print_table(header, lines)
    print("\nСравнение с пятой отправкой\n")
    print_table(("Вариант", "Приобретено", "Потеряно", "Изменено", "Δ macro-F1", "95%-интервал"), [
        (name, sum(len(v["gained"]) for v in entry["transitions"].values()),
         sum(len(v["lost"]) for v in entry["transitions"].values()), entry["changed"],
         f"{entry['delta_macro_f1']:+.9f}", f"[{low:+.9f}, {high:+.9f}]")
        for name, entry in report["comparisons"].items() for low, high in [entry["ci_95"]["macro_f1"]]
    ])
    print("\nПересечения ошибок, включая неверное решение по NONE\n")
    print_table(("Модель", *LABELS), [
        (name, *(values[b] for b in LABELS)) for name, values in report["error_intersections"].items()
    ])


def record(report):
    buffer = StringIO()
    with redirect_stdout(buffer):
        show_results(report)
    print(buffer.getvalue(), end="", flush=True)
    scores = report["metrics"]
    winner = max(scores, key=lambda name: scores[name]["macro_f1"])
    text = (f"Предфинальный val завершён. Лучшая точечная оценка у {LABELS[winner]} "
            f"({winner}), macro-F1 **{scores[winner]['macro_f1']:.9f}**.")
    if HEADING not in REF.JOURNAL.read_text(encoding="utf-8").splitlines():
        with REF.JOURNAL.open("a", encoding="utf-8", newline="\n") as file:
            file.write(f"\n\n{HEADING}\n\n```powershell\n{COMMAND}\n```\n\n"
                       f"Диалогов {report['rows']}, окон {report['windows']}. "
                       f"GPU-инференс, запись и оценка {report['seconds']:.1f} с. "
                       "Общий парный bootstrap по вертикалям, 10 000 повторов, seed 43. "
                       f"Precision и recall рассчитаны по суммам P/T/C.\n\n{buffer.getvalue()}"
                       f"\n{text}\n\nОтчёт и SHA-256 в `{OUTPUT.as_posix()}/val.json`.\n")


def main(stage):
    spec, checkpoints, config = configure()
    print_diagnostics(diagnose())
    if stage == "diagnose":
        return
    rows, archived = val_inputs(spec)
    if stage == "preflight":
        return
    lock = OUTPUT / ".running"
    lock.mkdir()
    try:
        report = run_val(spec, checkpoints, config, rows, archived)
        if submission_hashes() != spec["submission_sha256"]:
            raise ValueError("Сохранённые отправки изменились")
        record(report)
    finally:
        lock.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("diagnose", "preflight", "run"))
    main(parser.parse_args().stage)
