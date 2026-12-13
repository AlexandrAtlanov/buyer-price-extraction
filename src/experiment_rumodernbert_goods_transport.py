"""Сравнить замены Goods и Transport на фиксированном dev при пороге 0,15."""

import json
from time import perf_counter

from src import experiment_rumodernbert_base as modern
from src.audit_dev_headroom import RESERVE
from src.candidates_dotted import find_dotted_candidates
from src.data_io import NONE, read_dialogues, read_predictions
from src.dev_split import read_dev
from src.experiment import print_metrics, score_from_csv
from src.experiment_context import predictions_at
from src.experiment_previous_message_by_vertical import prices_by_id
from src.experiment_retrained_context import expanded_candidates
from src.experiment_val import input_rows
from src.make_submission import sha256
from src.metrics import evaluate


THRESHOLD = 0.15
OUTPUT = modern.rubert.OUTPUT
RANKS = OUTPUT / "rumodernbert_goods_transport_dev_ranks.json"
REPORT = OUTPUT / "rumodernbert_goods_transport_dev.json"
CONTROLS = {
    "Goods": (995, 0.859316, OUTPUT / RESERVE),
    "Transport": (1197, 0.877451, modern.SELECTOR),
}


def gpu_infer(rows):
    torch, transformers = modern.rubert.gpu_runtime()
    tokenizer, model = modern.load_snapshot(torch, transformers)
    return modern.rubert.rank_model(torch, tokenizer, model, rows)[0]


def load_or_infer(rows, identity, infer, *, ranks_path=RANKS):
    ids = set(identity["ids"])
    if ranks_path.exists():
        saved = json.loads(ranks_path.read_text(encoding="utf-8"))
        if saved["identity"] != identity or saved["ranks"].keys() != ids:
            raise ValueError(f"Оценки в {ranks_path} расходятся со снимком или набором ID")
        return saved["ranks"], saved["runtime"]
    ranks, runtime = infer(input_rows(rows))
    if ranks.keys() != ids:
        raise ValueError("Оценки не покрывают нужный набор ID")
    pending = ranks_path.with_suffix(".tmp")
    pending.write_text(json.dumps({"identity": identity, "ranks": ranks, "runtime": runtime},
                                  ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(ranks_path)
    return ranks, runtime


def compare(split_rows, rows, baseline, control, replacement, *, predictions_path=None):
    predictions = [
        {"chat_id": row["chat_id"], "target_price": replacement.get(
            row["chat_id"], baseline[row["chat_id"]])}
        for row in split_rows
    ]
    if predictions_path is None:
        score = evaluate(split_rows, predictions)
    else:
        score = score_from_csv(predictions_path, split_rows, predictions)
    delta = score["macro_f1"] - control["macro_f1"]
    exact = modern.exact_transitions(rows, baseline, replacement)
    false_before = {row["chat_id"] for row in rows
                    if row["target"] == NONE and baseline[row["chat_id"]] != NONE}
    false_after = {row["chat_id"] for row in rows
                   if row["target"] == NONE and replacement[row["chat_id"]] != NONE}
    return {"metrics": score, "delta_macro_f1": delta, "exact_transitions": exact,
            "prices_at_none": {"before": len(false_before), "after": len(false_after),
                               "added": sorted(false_after - false_before),
                               "removed": sorted(false_before - false_after)}}


def ranking_diagnostics(rows, ranks, threshold, exact_after):
    groups = expanded_candidates(input_rows(rows), generator=find_dotted_candidates)
    available = 0
    for row in rows:
        key, target = row["chat_id"], row["target"]
        fragments = {candidate.fragment for candidate in groups[key]}
        winner, probability = ranks[key]
        if (fragments and winner not in fragments) or (
                not fragments and (winner, probability) != (NONE, 0.0)):
            raise ValueError(f"Первое место расходится с кандидатами: {key!r}")
        available += target != NONE and target in fragments
    counts = modern.ranking_counts(rows, ranks, threshold, exact_after)
    if counts["first"] > available:
        raise ValueError("Точных первых мест больше, чем доступных точных кандидатов")
    return {**counts, "available": available, "passed": exact_after}


def run(infer):
    start = perf_counter()
    modern.verify_snapshot(modern.reference_order())
    threshold = modern.rubert.calibrated_threshold(checkpoint=modern.CHECKPOINT,
                                                   receipt_path=modern.RECEIPT)
    if threshold != THRESHOLD:
        raise ValueError("Ожидается общий порог 0,15")
    receipt = json.loads(modern.RECEIPT.read_text(encoding="utf-8"))
    inputs = {modern.rubert.TRAIN: modern.TRAIN_SHA256,
              modern.DEV_IDS: modern.four.FIXED_FILES[modern.DEV_IDS],
              modern.ROUTED: modern.ROUTED_SHA256,
              **{path: modern.SOURCE_HASHES[path] for _, _, path in CONTROLS.values()}}
    modern.verify_hashes(inputs)
    dev = read_dev(modern.DEV_IDS, read_dialogues(modern.rubert.TRAIN, labeled=True))
    ids = {row["chat_id"] for row in dev}
    if len(dev) != 3973 or len(ids) != 3973:
        raise ValueError("Ожидается 3973 уникальных диалога dev")
    routed = read_predictions(modern.ROUTED)
    baseline = prices_by_id(routed, ids)
    control = evaluate(dev, routed)
    print_metrics("Dev, контроль", control)

    slices = {vertical: [row for row in dev if row["vertical"] == vertical]
              for vertical in CONTROLS}
    for vertical, (size, f1, path) in CONTROLS.items():
        source = prices_by_id(read_predictions(path), ids)
        rows = slices[vertical]
        if (len(rows) != size or round(control["by_vertical"][vertical]["f1"], 6) != f1
                or any(source[row["chat_id"]] != baseline[row["chat_id"]] for row in rows)):
            raise ValueError(f"Сохранённые ответы {vertical} расходятся с контролем")

    rows = [row for row in dev if row["vertical"] in CONTROLS]
    identity = {"checkpoint_sha256": receipt["checkpoint_sha256"],
                "train_sha256": inputs[modern.rubert.TRAIN],
                "dev_ids_sha256": inputs[modern.DEV_IDS],
                "ids": sorted(row["chat_id"] for row in rows)}
    ranks, runtime = load_or_infer(rows, identity, infer)
    replacements = prices_by_id(predictions_at(ranks, threshold), set(identity["ids"]))
    results = {}
    for vertical, rows in slices.items():
        replacement = {row["chat_id"]: replacements[row["chat_id"]] for row in rows}
        result = compare(dev, rows, baseline, control, replacement)
        exact_after = result["metrics"]["by_vertical"][vertical]["C"]
        ranking = ranking_diagnostics(rows, ranks, threshold, exact_after)
        result["ranking"] = ranking
        results[vertical] = result
        print_metrics(f"Dev, RuModernBERT в {vertical}", result["metrics"])
        print(f"Эталон среди кандидатов {ranking['available']}, "
              f"на первом месте {ranking['first']}, прошли порог {ranking['passed']}.")
        exact = result["exact_transitions"]
        false_prices = result["prices_at_none"]
        print(f"Точные цены +{len(exact['gained'])}/−{len(exact['lost'])}. "
              f"Цены при NONE {false_prices['before']} → {false_prices['after']} "
              f"(+{len(false_prices['added'])}/−{len(false_prices['removed'])}). "
              f"Δ макро-F1 {result['delta_macro_f1']:+.9f}.")

    report = {"threshold": threshold, "runtime": runtime, "control": control,
              "replacements": results, "rank_sha256": sha256(RANKS),
              "calibration_sha256": sha256(modern.RECEIPT),
              "inputs_sha256": {path.as_posix(): digest for path, digest in inputs.items()},
              "seconds": perf_counter() - start}
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Отчёт в {REPORT}. Время {report['seconds']:.3f} с.")


if __name__ == "__main__":
    run(lambda rows: (gpu_infer(rows), "PyTorch CUDA FP32 SDPA"))
