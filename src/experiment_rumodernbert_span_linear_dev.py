"""Проверить зафиксированную четвёртую эпоху Linear Warmup + Linear Decay на dev."""

import argparse
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path
from time import perf_counter

from src import experiment_rumodernbert_span_epochs as epochs
from src import experiment_rumodernbert_span_logit_averaging as averaging
from src import experiment_rumodernbert_span_threshold as threshold
from src import experiment_rumodernbert_span_val as reference
from src import experiment_rumodernbert_span_voting as voting
from src.audit import print_table
from src.data_io import VERTICALS, read_dialogues, read_predictions
from src.dev_split import check_split, read_dev
from src.experiment_context import predictions_at
from src.experiment_previous_message_by_vertical import prices_by_id
from src.experiment_val import input_rows
from src.make_submission import sha256, write_answer
from src.rubert_span_inputs import span_probability


SPAN = epochs.span
LINEAR = epochs.LINEAR_OUTPUT
OUTPUT = reference.OUTPUT / "rumodernbert_span_linear_dev"
SELECTION_SHA = "8c88d3a50ca46d8ad43d0f54e1e64d9da5ffd4a130404c578852e276b57be45a"
RUN_SHA = "56001cdcb010579a1c92cf6b91aeeb851a92a8f1e276c63a353747ba89af2be5"
ENSEMBLE_SHA = "5994e147f348fe88947bd82c23ab09091674f3bee88fdc0677919c8c77383d53"
SUBMISSION_RUN = epochs.SUBMISSION.with_name("run.json")
SUBMISSION_RUN_SHA = "2aa0e9788b3c689cd8eea74d9fc8b7f6f9e2e7cc0a6ef0d908cf2b01bde975e9"
COMMAND = (r"python -B -u -X utf8 "
           "-m src.experiment_rumodernbert_span_linear_dev run")
HEADING = "## 2026-12-12 — контроль Linear Warmup + Linear Decay на dev"
COMPLEMENTARITY_HEADING = "### Взаимодополняемость пятой отправки и scheduler на dev"
COMPLEMENTARITY_FIELDS = ("different", "both_wrong", "fixed", "spoiled")


def load_json(path):
    return json.loads(path.read_bytes())


def restore_answers(saved, layout, cutoff):
    best = dict.fromkeys(row["chat_id"] for row, _ in layout)
    batches = averaging.batches_for(layout, SPAN.rubert.BATCH_SIZE)
    vectors = averaging.logits_by_window(saved["batches"], batches)
    for (row, window), (start, end) in zip(layout, vectors, strict=True):
        averaging.update_best(best, row, window, start, end)
    ranks = {key: span_probability(value) for key, value in best.items()}
    answers = predictions_at(ranks, cutoff)
    recorded = prices_by_id(predictions_at(saved["ranks"], cutoff), best.keys())
    if prices_by_id(answers, best.keys()) != recorded:
        raise ValueError("Ответы из полных логитов расходятся с сохранёнными")
    return answers


def load_inputs():
    verify = SPAN.modern.verify_hashes
    files = {
        LINEAR / "selection.json": SELECTION_SHA,
        LINEAR / "run.json": RUN_SHA,
        epochs.DEV_IDS: reference.SOURCE_FILES[epochs.DEV_IDS],
        threshold.DEV_SCORES: epochs.DEV_SCORES_SHA,
        threshold.DEV_REPORT: epochs.DEV_REPORT_SHA,
        voting.DEV_REPORT: averaging.DEV_ARCHIVE_SHA,
        averaging.DEV_REPORT: ENSEMBLE_SHA,
        SUBMISSION_RUN: SUBMISSION_RUN_SHA,
    }
    verify(files)
    selected = load_json(LINEAR / "selection.json")
    run = load_json(LINEAR / "run.json")
    checkpoint = LINEAR / selected["checkpoint"]
    weights = selected["weights_sha256"]
    cutoff = selected["threshold"]
    config_path = SPAN.CHECKPOINT / "config.json"
    control_weights = reference.SOURCE_FILES[SPAN.CHECKPOINT / "model.safetensors"]
    submission = load_json(SUBMISSION_RUN)
    if (selected["epoch"] != 4 or cutoff != 0.001
            or round(selected["calibration_macro_f1"], 9) != 0.869262363
            or run["config"] != SPAN.CONFIG or run["threshold"] != cutoff
            or run["scheduler"] != epochs.schedule_config(14227, 4, 16)
            or submission["threshold"] != cutoff or submission["config"] != SPAN.CONFIG
            or submission["checkpoint"] != SPAN.CHECKPOINT.as_posix()
            or submission["answer_sha256"] != epochs.SUBMISSION_SHA):
        raise ValueError("Снимок, расписание или контроль расходятся с фиксацией")
    fit, calibration, _, metadata, _ = epochs.load_control()
    if (run["input_sha256"] != metadata["input_sha256"]
            or (run["fit_dialogues"], run["calibration_dialogues"])
            != (len(fit), len(calibration))):
        raise ValueError("Входы обучения расходятся с зафиксированным прогоном")
    train = SPAN.rubert.TRAIN
    dev = read_dev(epochs.DEV_IDS, read_dialogues(train, labeled=True))
    check_split(fit, calibration, set(), set())
    check_split(fit + calibration, dev, set(), set())
    if len(dev) != 3973:
        raise ValueError("Ожидаются 3973 диалога dev")

    archive = load_json(voting.DEV_REPORT)
    manifest_path = voting.DEV_CACHE / "windows.json"
    control_path = voting.DEV_CACHE / "control.json.gz"
    reserve = load_json(averaging.DEV_REPORT)
    archives = {
        checkpoint / "model.safetensors": weights,
        checkpoint / "config.json": reference.SOURCE_FILES[config_path],
        LINEAR / "epoch_metrics.csv": selected["table_sha256"],
        manifest_path: archive["windows_sha256"],
        control_path: archive["logits_sha256"]["control"],
        averaging.DEV_PREDICTIONS: reserve["predictions_sha256"],
    }
    verify(archives)
    files.update(archives)
    manifest = load_json(manifest_path)
    if manifest["provenance"] != {
        "dev_ids_sha256": files[epochs.DEV_IDS],
        "train_sha256": reference.SOURCE_FILES[train],
        "tokenizer_sha256": SPAN.NEW_TOKENIZER_HASH,
        "batch_size": SPAN.rubert.BATCH_SIZE,
        "trim_offsets": True,
    }:
        raise ValueError("Манифест окон относится к другим данным или токенизатору")
    layout = averaging.validated_windows(
        manifest["windows"], dev, load_json(config_path)["cls_token_id"],
        SPAN.CONFIG["max_length"],
    )
    if len(layout) != 4711:
        raise ValueError("Ожидаются 4711 окон dev")
    with gzip.open(control_path, "rt", encoding="utf-8") as file:
        saved = json.load(file)
    if saved["identity"] != {
        "window_manifest_sha256": files[manifest_path], "weights_sha256": control_weights,
    }:
        raise ValueError("Логиты контроля относятся к другим весам или окнам")
    control = predictions_at(load_json(threshold.DEV_SCORES)["scores"], cutoff)
    ids = {row["chat_id"] for row in dev}
    replay = restore_answers(saved, layout, cutoff)
    if prices_by_id(replay, ids) != prices_by_id(control, ids):
        raise ValueError("Контрольные ответы пятой отправки расходятся на dev")
    ensemble = read_predictions(averaging.DEV_PREDICTIONS)
    (before, after), changes, _ = reference.measures(dev, control, ensemble)
    if (before != load_json(threshold.DEV_REPORT)["candidate"]
            or before != reserve["control"] or after != reserve["candidate"]
            or changes != reserve["transitions"] or reserve["selection"]["threshold"] != 0.025):
        raise ValueError("Метрики или переходы контроля и Logit Averaging расходятся")
    print(f"Fit {len(fit)}, calibration {len(calibration)}, dev {len(dev)}, окон {len(layout)}. "
          f"Контроль воспроизведён посимвольно {len(replay)}/{len(dev)}.", flush=True)
    print(f"Linear Warmup + Linear Decay, эпоха {selected['epoch']}, порог {cutoff}, "
          f"calibration macro-F1 {selected['calibration_macro_f1']:.9f}.", flush=True)
    files = metadata["input_sha256"] | {path.as_posix(): digest for path, digest in files.items()}
    identity = {"weights_sha256": weights, "selection_sha256": SELECTION_SHA,
                "window_manifest_sha256": archive["windows_sha256"],
                "attention_mask_verified": True}
    return dev, layout, manifest["windows"], control, ensemble, selected, files, identity


def capture(dev, layout, windows, selected, identity, path):
    torch, transformers = SPAN.rubert.gpu_runtime()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        SPAN.CHECKPOINT, use_fast=True, local_files_only=True,
    )
    SPAN.old.verify_decoding(tokenizer, trim_offsets=True)
    torch.cuda.reset_peak_memory_stats()
    model = SPAN.load_modern(torch, transformers, LINEAR / selected["checkpoint"])
    start = perf_counter()
    saved = averaging.capture_matching_logits(
        torch, tokenizer, model, input_rows(dev), windows, layout, "Dev · Linear Warmup + Linear Decay",
    )
    torch.cuda.synchronize()
    saved.update(identity=identity, inference_seconds=perf_counter() - start,
                 peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20,
                 runtime=epochs.runtime_details(torch, transformers))
    voting.save_logits(path, saved)


def compare(dev, control, ensemble, candidate, *, label="Scheduler", bootstrap_all=False):
    metrics, comparisons = {}, {}
    for name, baseline in (("Пятая отправка", control), ("Logit Averaging", ensemble)):
        (before, after), changes, strata = reference.measures(dev, baseline, candidate)
        metrics[name] = before
        delta = {v: after["by_vertical"][v]["f1"] - before["by_vertical"][v]["f1"]
                 for v in VERTICALS}
        delta["macro_f1"] = after["macro_f1"] - before["macro_f1"]
        comparisons[name] = {"delta_f1": delta, "transitions": changes}
        if bootstrap_all or name == "Пятая отправка":
            print(f"Парный bootstrap ({name}), {reference.BOOTSTRAP_REPEATS} повторов.", flush=True)
            comparisons[name]["ci_95"] = reference.bootstrap(strata)
    metrics[label] = after
    return metrics, comparisons


def complementarity(dev, control, candidate):
    ids = {row["chat_id"] for row in dev}
    before = prices_by_id(control, ids)
    after = prices_by_id(candidate, ids)
    counts = {v: dict.fromkeys(COMPLEMENTARITY_FIELDS, 0) for v in VERTICALS}
    for row in dev:
        key, target = row["chat_id"], row["target"]
        old_correct = before[key] == target
        new_correct = after[key] == target
        group = counts[row["vertical"]]
        group["different"] += before[key] != after[key]
        group["both_wrong"] += not old_correct and not new_correct
        group["fixed"] += not old_correct and new_correct
        group["spoiled"] += old_correct and not new_correct
    counts["total"] = {
        key: sum(counts[v][key] for v in VERTICALS) for key in COMPLEMENTARITY_FIELDS
    }
    return counts


def print_complementarity(counts):
    print("Совпадение с эталоном включает верный `NONE`. Общая ошибка означает, "
          "что ошиблись обе модели.\n")
    print_table(("Вертикаль", "Разные ответы", "Общие ошибки", "Исправлено", "Испорчено"), [
        ("Всего" if v == "total" else v, *[group[key] for key in COMPLEMENTARITY_FIELDS])
        for v, group in counts.items()
    ])


def report_tables(metrics, comparisons, *, label="Scheduler"):
    rows = []
    for vertical in VERTICALS:
        for label, scores in metrics.items():
            m = scores["by_vertical"][vertical]
            ratios = [f"{m[k]:.9f}" if m[k] is not None else "—"
                      for k in ("precision", "recall", "f1")]
            rows.append((vertical, label, "/".join(str(m[k]) for k in "PTC"), *ratios,
                         m["false_price"], m["wrong_price"], m["missed"]))
    print_table(("Вертикаль", "Вариант", "P/T/C", "Precision", "Recall", "F1",
                 "Цены при NONE", "Неверные строки", "Пропуски"), rows)
    for name, scores in metrics.items():
        print(f"\n{name} — макро-F1 {scores['macro_f1']:.12f}.")
    for name, result in comparisons.items():
        print(f"\n{label} относительно {name}\n")
        rows = []
        for key in (*VERTICALS, "macro_f1"):
            changes = result["transitions"]
            groups = [changes[key]] if key in changes else changes.values()
            gained, lost = (sum(len(group[k]) for group in groups) for k in ("gained", "lost"))
            bounds = result.get("ci_95", {}).get(key)
            interval = f"[{bounds[0]:+.9f}; {bounds[1]:+.9f}]" if bounds else "—"
            rows.append((key, gained, lost, f"{result['delta_f1'][key]:+.9f}", interval))
        print_table(("Срез", "Приобретено", "Потеряно", "Δ F1", "95%-интервал"), rows)


def run(stage):
    started = perf_counter()
    dev, layout, windows, control, ensemble, selected, files, identity = load_inputs()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if stage == "preflight":
        write_answer(OUTPUT / "control_predictions.csv", dev, control)
        (before, after), changes, _ = reference.measures(dev, control, ensemble)
        averaging.print_metrics({"Пятая отправка": before, "Logit Averaging": after},
                                {"Logit Averaging": changes})
        return

    lock = OUTPUT / ".running"
    lock.mkdir()
    try:
        evaluate_dev(dev, layout, windows, control, ensemble, selected, files, identity, started)
    finally:
        lock.rmdir()


def evaluate_dev(dev, layout, windows, control, ensemble, selected, files, identity, started):
    logits = OUTPUT / "dev_logits.json.gz"
    predictions = OUTPUT / "dev_predictions.csv"
    control_path = OUTPUT / "control_predictions.csv"
    receipt = OUTPUT / "dev.json"
    write_answer(control_path, dev, control)
    if receipt.exists():
        report = load_json(receipt)
        if report["selection"] != selected or report["input_sha256"] != files:
            raise ValueError("Готовый отчёт относится к другим входным данным")
        SPAN.modern.verify_hashes({
            Path(path): digest for path, digest in report["output_sha256"].items()
        })
    else:
        if not logits.exists():
            capture(dev, layout, windows, selected, identity, logits)
        with gzip.open(logits, "rt", encoding="utf-8") as file:
            saved = json.load(file)
        if saved["identity"] != identity:
            raise ValueError("Логиты scheduler относятся к другим входам или снимку")
        candidate = restore_answers(saved, layout, selected["threshold"])
        write_answer(predictions, dev, candidate)
        metrics, comparisons = compare(dev, read_predictions(control_path), ensemble,
                                       read_predictions(predictions))
        report = {
            "selection": selected, "metrics": metrics, "comparisons": comparisons,
            "rows": len(dev), "windows": len(windows), "split": "train/dev v1",
            "bootstrap": {"seed": reference.BOOTSTRAP_SEED,
                          "repeats": reference.BOOTSTRAP_REPEATS,
                          "method": "paired_stratified_percentile_by_vertical"},
            "input_sha256": files, "source_sha256": sha256(Path(__file__)),
            "output_sha256": {p.as_posix(): sha256(p) for p in (logits, predictions, control_path)},
            "train_seed": SPAN.CONFIG["seed"], "inference_seconds": saved["inference_seconds"],
            "peak_gpu_mib": saved["peak_gpu_mib"], "runtime": saved["runtime"],
            "seconds": perf_counter() - started,
        }
    if "complementarity" not in report:
        report["complementarity"] = complementarity(dev, control, read_predictions(predictions))
        report["complementarity_source_sha256"] = sha256(Path(__file__))
        SPAN.write_json(receipt, report)
    tables = StringIO()
    overlap = StringIO()
    with redirect_stdout(tables):
        report_tables(report["metrics"], report["comparisons"])
    with redirect_stdout(overlap):
        print_complementarity(report["complementarity"])
    print(tables.getvalue(), end="")
    print(f"\n{COMPLEMENTARITY_HEADING}\n\n{overlap.getvalue()}", end="")
    journal = reference.JOURNAL
    headings = journal.read_text(encoding="utf-8").splitlines()
    with journal.open("a", encoding="utf-8", newline="\n") as file:
        if HEADING not in headings:
            file.write(f"\n\n{HEADING}\n\n```powershell\n{COMMAND}\n```\n\n"
                       f"Эпоха {selected['epoch']}, порог {selected['threshold']}, "
                       f"seed {report['train_seed']}, train/dev v1. "
                       f"Диалогов {report['rows']}, окон {report['windows']}. "
                       f"Инференс {report['inference_seconds']:.3f} с, "
                       f"пик {report['peak_gpu_mib']:.1f} МиБ. "
                       f"Парный bootstrap по вертикалям, {report['bootstrap']['repeats']} "
                       f"повторов, seed {report['bootstrap']['seed']}.\n\n"
                       f"{tables.getvalue()}\n"
                       f"Отчёт, версии среды и SHA-256 входов, кода и логитов "
                       f"в `{receipt.as_posix()}`.\n")
        if COMPLEMENTARITY_HEADING not in headings:
            file.write(f"\n{COMPLEMENTARITY_HEADING}\n\n{overlap.getvalue()}")
    print(f"Отчёт сохранён в {receipt}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "run"))
    run(parser.parse_args().stage)
