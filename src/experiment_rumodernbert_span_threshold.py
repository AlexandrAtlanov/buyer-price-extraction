"""Калибровка общего порога сохранённого RuModernBERT span."""

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
from time import perf_counter

from src import experiment_rumodernbert_span as span
from src import experiment_rumodernbert_span_val as control
from src import experiment_source_selector as selector
from src.audit import print_table
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions
from src.dev_split import check_split, read_dev
from src.experiment_context import THRESHOLDS, predictions_at
from src.experiment_previous_message_by_vertical import prices_by_id
from src.experiment_val import input_rows
from src.make_submission import sha256
from src.metrics import evaluate


THRESHOLD = control.THRESHOLD
GRID = tuple(sorted(set(THRESHOLDS) | {
    0.001, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045,
    0.05, 0.06, 0.075, 0.10,
}))
OUTPUT = span.rubert.OUTPUT
CALIBRATION_SCORES = OUTPUT / "rumodernbert_span_threshold_calibration_scores.json"
CALIBRATION_REPORT = OUTPUT / "rumodernbert_span_threshold_calibration.json"
DEV_SCORES = OUTPUT / "rumodernbert_span_threshold_dev_scores.json"
DEV_REPORT = OUTPUT / "rumodernbert_span_threshold_dev.json"


def load_calibration():
    paths = [span.CHECKPOINT / name for name in (
        "model.safetensors", "tokenizer.json", "tokenizer_config.json", "config.json",
        "run.json",
    )]
    paths += [span.RECEIPT, Path("src/rubert_span_inputs.py")]
    span.modern.verify_hashes({path: control.SOURCE_FILES[path] for path in paths})
    reference = json.loads(span.RECEIPT.read_bytes())
    if reference["threshold"] != THRESHOLD or tuple(reference["assigned"]) != VERTICALS:
        raise ValueError("Исходный порог или вертикали расходятся с контролем")
    fit, calibration = span.modern.smoke.read_fit_splits()
    if (len(fit), len(calibration)) != (12712, 3175):
        raise ValueError("Размеры исходных fit и calibration расходятся")
    check_split(fit, calibration, set(), set())
    paths += [
        span.rubert.TRAIN, span.rubert.CALIBRATION_IDS,
        span.rubert.SPLIT / "rest_ids.csv", span.rubert.BASE_SNAPSHOT,
    ]
    identity = {path.as_posix(): control.SOURCE_FILES[path] for path in paths}
    for path in ("src/experiment_rubert_span.py", "src/experiment_rubert_tiny2.py",
                 "src/experiment_val.py", "src/experiment_rumodernbert_span.py"):
        identity[path] = sha256(Path(path))
    return fit, calibration, reference["candidate"], identity


def load_scores(path, rows, identity, runtime, label):
    start = perf_counter()
    cached = path.exists()
    if cached:
        saved = json.loads(path.read_bytes())
        if saved["inputs_sha256"] != identity:
            raise ValueError(f"{path}: оценки получены на другом снимке или данных")
    else:
        if runtime is None:
            torch, transformers = span.rubert.gpu_runtime()
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                span.CHECKPOINT, use_fast=True, local_files_only=True,
            )
            span.old.verify_decoding(tokenizer, trim_offsets=True)
            model = span.load_modern(torch, transformers, span.CHECKPOINT)
            runtime = torch, tokenizer, model, {
                "device": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
            }
        torch, tokenizer, model, environment = runtime
        ranks = span.old.rank_dialogues(
            torch, tokenizer, model, input_rows(rows), trim_offsets=True,
            progress_label=label,
        )
        saved = {"inputs_sha256": identity, "runtime": environment, "scores": ranks,
                 "seconds": perf_counter() - start}

    ranks = saved["scores"]
    if (set(ranks) != {row["chat_id"] for row in rows}
            or any(not math.isfinite(score) or not 0 <= score <= 1
                   for _, score in ranks.values())):
        raise ValueError(f"{path}: покрытие или значения оценок расходятся")
    if control.check_extraction(rows, {key: pair[0] for key, pair in ranks.items()})[
        "violations"
    ]:
        raise ValueError(f"{path}: есть фрагменты вне реплик покупателя")
    if not cached:
        span.write_json(path, saved)
    return ranks, runtime


def exact_macro(score):
    return sum(
        Fraction(2 * row["C"], row["P"] + row["T"])
        for row in score["by_vertical"].values()
    ) / len(VERTICALS)


def choose(scores):
    return max(scores, key=lambda threshold: (
        exact_macro(scores[threshold]), threshold == THRESHOLD, threshold,
    ))


def grid_scores(rows, ranks):
    subset = {row["chat_id"]: ranks[row["chat_id"]] for row in rows}
    return {threshold: evaluate(rows, predictions_at(subset, threshold)) for threshold in GRID}


def diagnostics(rows, ranks, baseline):
    unfiltered = predictions_at(ranks, 0)
    (base, top), _, _ = control.measures(rows, baseline, unfiltered)
    counts = {}
    for vertical in VERTICALS:
        before, after = (score["by_vertical"][vertical] for score in (base, top))
        exact, total = after["C"], after["T"]
        counts[vertical] = {
            "positive": total,
            "exact_top": exact,
            "exact_blocked": exact - before["C"],
            "wrong_positive_blocked": after["wrong_price"] - before["wrong_price"],
            "none_false_price_blocked": after["false_price"] - before["false_price"],
            "oracle_f1": 2 * exact / (total + exact),
        }
    return counts, top, sum(row["oracle_f1"] for row in counts.values()) / len(VERTICALS)


def cross_validate(rows, ranks, baseline):
    folds = selector.calibration_folds(rows)
    summaries, oof = [], []
    for index, held in enumerate(folds):
        rest = [row for other, fold in enumerate(folds) if other != index for row in fold]
        threshold = choose(grid_scores(rest, ranks))
        subset = {row["chat_id"]: ranks[row["chat_id"]] for row in held}
        answers = predictions_at(subset, threshold)
        oof.extend(answers)
        fixed = predictions_at(subset, THRESHOLD)
        summaries.append({
            "fold": index + 1, "size": len(held), "threshold": threshold,
            "control": evaluate(held, fixed), "candidate": evaluate(held, answers),
        })
    (before, after), changes, _ = control.measures(rows, baseline, oof)
    return {"seed": selector.SEED, "folds": summaries, "control": before,
            "candidate": after, "transitions": changes,
            "delta_macro_f1": float(exact_macro(after) - exact_macro(before))}


def calibrate(rows, ranks, reference):
    baseline = predictions_at(ranks, THRESHOLD)
    if evaluate(rows, baseline) != reference:
        raise ValueError("Оценки при 0,05 не воспроизводят сохранённые P/T/C calibration")
    counts, unfiltered, oracle = diagnostics(rows, ranks, baseline)
    selected, grid, oof = None, [], None
    if any(row["exact_blocked"] for row in counts.values()):
        scores = grid_scores(rows, ranks)
        selected = choose(scores)
        grid = [{"threshold": threshold, **score} for threshold, score in scores.items()]
        oof = cross_validate(rows, ranks, baseline)
    return {"control": reference, "diagnostics": counts, "unfiltered": unfiltered,
            "top_rank_oracle_macro_f1": oracle, "grid": grid, "selected": selected,
            "oof": oof, "dev_allowed": oof is not None and oof["delta_macro_f1"] > 0}


def metric_line(score):
    return [f"{score['macro_f1']:.9f}"] + [
        f"{score['by_vertical'][v]['f1']:.9f}" for v in VERTICALS
    ]


def print_calibration(report):
    print_table(("Вертикаль", "T", "Точных первых", "Отсечено точных",
                 "Отсечено неверных при цене", "Отсечено цен при NONE", "Потолок F1"), [
        (v, *[value for key, value in counts.items() if key != "oracle_f1"],
         f"{counts['oracle_f1']:.9f}")
        for v, counts in report["diagnostics"].items()
    ])
    print(f"Макро-F1 без порога: {report['unfiltered']['macro_f1']:.9f}. "
          f"Потолок по первым местам: {report['top_rank_oracle_macro_f1']:.9f}.")
    if report["oof"] is None:
        print("Порог 0,05 не отсекает точных первых мест. Эксперимент закрыт.")
        return
    print_table(("Порог", "Макро-F1", *VERTICALS), [
        (f"{score['threshold']:g}", *metric_line(score)) for score in report["grid"]
    ])
    oof = report["oof"]
    print_table(("Фолд", "Размер", "Порог", "Контроль макро-F1", "Кандидат макро-F1"), [
        (f["fold"], f["size"], f"{f['threshold']:g}",
         f"{f['control']['macro_f1']:.9f}", f"{f['candidate']['macro_f1']:.9f}")
        for f in oof["folds"]
    ])
    print_table(("Объединённые OOF", "Макро-F1", *VERTICALS), [
        (name, *metric_line(oof[key]))
        for name, key in (("0,05", "control"), ("Выбор по фолдам", "candidate"))
    ])
    print(f"Порог на полной calibration: {report['selected']:g}. "
          f"Δ макро-F1 OOF: {oof['delta_macro_f1']:+.9f}.")


def evaluate_dev(rows, ranks):
    ids = {row["chat_id"] for row in rows}
    baseline = read_predictions(span.PREDICTIONS)
    replay = prices_by_id(predictions_at(ranks, THRESHOLD), ids)
    fixed = prices_by_id(baseline, ids)
    mismatches = [key for key, price in fixed.items() if replay[key] != price]
    if mismatches:
        raise ValueError(f"Dev: {len(mismatches)} несовпадений, первые ID {mismatches[:5]}")
    frozen = json.loads(CALIBRATION_REPORT.read_bytes())
    after = predictions_at(ranks, frozen["selected"])
    (before, candidate), transitions, _ = control.measures(rows, baseline, after)
    return {"calibration_sha256": sha256(CALIBRATION_REPORT),
            "scores_sha256": sha256(DEV_SCORES), "threshold": frozen["selected"],
            "reproduced": len(fixed), "control": before, "candidate": candidate,
            "transitions": transitions, "delta_macro_f1": (
                candidate["macro_f1"] - before["macro_f1"]
            )}


def print_dev(report):
    threshold = report["threshold"]
    print(f"Dev: воспроизведено {report['reproduced']} контрольных ответов.")
    print_table(("Вертикаль", "Вариант", "P/T/C", "Precision", "Recall", "F1",
                 "Пропуски", "Неверные цены", "Цены при NONE", "+/− точных"), [
        (v, label, "/".join(str(row[field]) for field in "PTC"),
         *[f"{row[key]:.9f}" if row[key] is not None else "—"
           for key in ("precision", "recall", "f1")],
         row["missed"], row["wrong_price"], row["false_price"],
         "/".join(str(len(report["transitions"][v][key])) for key in ("gained", "lost"))
         if label == "Кандидат" else "—")
        for v in VERTICALS
        for label, row in (("Контроль", report["control"]["by_vertical"][v]),
                           ("Кандидат", report["candidate"]["by_vertical"][v]))
    ])
    print(f"Макро-F1 dev при 0,05: {report['control']['macro_f1']:.9f}. "
          f"При {threshold:g}: {report['candidate']['macro_f1']:.9f}. "
          f"Δ {report['delta_macro_f1']:+.9f}.")


def run(stage):
    start = perf_counter()
    fit, calibration, reference, identity = load_calibration()
    print("Снимок, токенизатор и 3175 диалогов calibration сверены.", flush=True)
    if stage == "preflight":
        return
    ranks, runtime = load_scores(
        CALIBRATION_SCORES, calibration, identity, None, "Calibration",
    )
    report = calibrate(calibration, ranks, reference)
    report["scores_sha256"] = sha256(CALIBRATION_SCORES)
    if CALIBRATION_REPORT.exists():
        existing = json.loads(CALIBRATION_REPORT.read_bytes())
        existing.pop("seconds")
        if report != existing:
            raise ValueError("Уже зафиксирован другой результат calibration")
    else:
        span.write_json(CALIBRATION_REPORT, {**report, "seconds": perf_counter() - start})
    print_calibration(report)
    if not report["dev_allowed"]:
        print("Допуск к dev закрыт.")
        return
    if DEV_REPORT.exists():
        existing = json.loads(DEV_REPORT.read_bytes())
        if (existing["calibration_sha256"] != sha256(CALIBRATION_REPORT)
                or existing["scores_sha256"] != sha256(DEV_SCORES)):
            raise ValueError("Сохранённый результат dev относится к другим оценкам")
        print_dev(existing)
        return

    print(f"Порог {report['selected']:g} записан до оценки dev.", flush=True)
    start = perf_counter()
    dev_ids = span.modern.DEV_IDS
    span.modern.verify_hashes({
        path: control.SOURCE_FILES[path] for path in (dev_ids, span.PREDICTIONS)
    })
    rows = read_dev(dev_ids, read_dialogues(span.rubert.TRAIN, labeled=True))
    if len(rows) != 3973:
        raise ValueError("Ожидаются 3973 диалога dev")
    check_split(fit + calibration, rows, set(), set())
    identity = {**identity, dev_ids.as_posix(): control.SOURCE_FILES[dev_ids]}
    ranks, _ = load_scores(DEV_SCORES, rows, identity, runtime, "Dev")
    result = evaluate_dev(rows, ranks)
    span.write_json(DEV_REPORT, {**result, "seconds": perf_counter() - start})
    print_dev(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "run"))
    run(parser.parse_args().stage)
