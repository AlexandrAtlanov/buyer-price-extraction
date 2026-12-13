"""M. FP32-среднее двух ансамблей. Строгий OOF-отбор относительно K."""
from array import array
import math
from pathlib import Path
from time import perf_counter

from src import experiment_kl_val as kl
from src.experiment_kl_val import AVG, cal, night, ref, state, prices_by_id, predictions_at
from src.make_submission import write_answer, sha256
from src.metrics import evaluate
from src.rubert_span_inputs import span_probability

OUT = kl.OUT.parent / "rumodernbert_span_m"
WEIGHTS = {"C": 0.5, "K": 0.5}


def midpoint(c, k):
    margin = (math.log(c / (1 - c)) + math.log(k / (1 - k))) / 2
    return span_probability(("M", margin))[1]


def mean(c, k):
    result = array("f", [0]) * len(c)
    AVG.add_logits(result, c, WEIGHTS["C"])
    AVG.add_logits(result, k, WEIGHTS["K"])
    return result


def decode(rows, manifest, provenance, sources, calibration):
    groups, hashes, ranks = {}, {}, {}
    for name, (paths, checkpoints, known, weights) in sources.items():
        windows, groups[name], hashes[name] = AVG.average_window_logits(
            rows, manifest, paths, provenance, checkpoints, known, kl.CONFIG,
            calibration=calibration, weights=weights, verified_masks=weights.keys())
        ranks[name] = AVG.decode_window_scores(rows, windows, groups[name])
    combined = [(mean(cs, ks), mean(ce, ke)) for (cs, ce), (ks, ke)
                in zip(groups["C"], groups["K"], strict=True)]
    ranks["M"] = AVG.decode_window_scores(rows, windows, combined)
    return ranks, hashes


def diagnostic(folds, reports, ranks):
    answers, stats = [], []
    for held, c, k in zip(folds, reports["C"], reports["K"], strict=True):
        cut = midpoint(c["threshold"], k["threshold"])
        current = predictions_at({r["chat_id"]: ranks[r["chat_id"]] for r in held}, cut)
        answers.extend(current)
        stats.append({"threshold": cut, "metrics": evaluate(held, current)})
    return answers, stats


def compare(rows, answers, folder):
    ids = {r["chat_id"] for r in rows}
    correct, metrics, changes = {}, {}, {}
    for name, values in answers.items():
        path = OUT / f"{folder}_{name}.csv"
        write_answer(path, rows, values)
        by_id = prices_by_id(ref.read_predictions(path), ids)
        ref.dev.extraction_audit(rows, values)
        correct[name] = {r["chat_id"] for r in rows if by_id[r["chat_id"]] == r["target"]}
        (score, _), transitions, _ = ref.REF.measures(rows, values, answers["M"])
        metrics[name] = score
        changes[name] = {key: sum(len(v[key]) for v in transitions.values())
                         for key in ("gained", "lost")}
    c, k, m = (correct[n] for n in "CKM")
    return {"metrics": metrics, "M_vs": changes, "fixed_C": len(m - c),
            "fixed_K": len(m - k), "fixed_both": len(m - c - k),
            "broken_both": len((c & k) - m)}


def calibration_logits():
    _, rows, _, _, digest = night.prepare()
    night.verify(digest)
    report = state.read_json(state.OUTPUT / "calibration.json")
    old, _, known, paths, checkpoints = cal.read_control(rows)
    models = {n: (state.WEIGHTS / n / "final", h)
              for n, h in report["checkpoint_sha256"].items()}
    sources = {"C": (paths, checkpoints, known, cal.MULTI.WEIGHTS),
               "K": ({n: state.OUTPUT / f"{n}_calibration.json.gz" for n in models},
                     models, {}, cal.WEIGHTS)}
    ranks, hashes = decode(rows, cal.MULTI.MANIFEST, old["calibration_provenance"],
                           sources, True)
    return rows, report, models, ranks, hashes


def val_logits(models):
    spec = state.read_json(ref.FROZEN)
    rows, archived = ref.val_inputs(spec)
    inputs = ref.fifth.model_inputs(rows)
    provenance = {key: spec[key] for key in (
        "val_sha256", "tokenizer_sha256", "batch_size", "trim_offsets")}
    weights = spec["configs"]["C"]["weights"]
    sources = {"C": ({n: ref.OUTPUT / f"{n}.json.gz" for n in weights},
                     {n: (Path(v["path"]), v["weights_sha256"])
                      for n, v in spec["checkpoints"].items() if n in weights},
                     {"control": archived}, weights),
               "K": ({n: kl.OUT / f"{n}.json.gz" for n in models},
                     models, {}, cal.WEIGHTS)}
    ranks, hashes = decode(inputs, ref.MANIFEST, provenance, sources, False)
    return rows, ranks, hashes


def run():
    started = perf_counter()
    OUT.mkdir(exist_ok=True)
    state.freeze_json(OUT / "plan.json", {
        "weights": WEIGHTS, "C": cal.MULTI.WEIGHTS, "K": cal.WEIGHTS,
        "gate": "standard OOF M > K", "diagnostic": "fold logit midpoint",
        "origin": "after C/K official val", "grid": list(AVG.threshold.GRID)})
    rows, report, models, ranks, hashes = calibration_logits()
    folds = AVG.selector.calibration_folds(rows)
    answers, reports = {}, {}
    ids = {r["chat_id"] for r in rows}
    for name, scores in ranks.items():
        answers[name], reports[name] = AVG.oof_predictions(rows, scores, folds=folds)
        if name in ("C", "K"):
            saved = ref.read_predictions(state.OUTPUT / f"{name}_oof.csv")
            if (hashes[name] != report[f"{name}_logits_sha256"]
                    or prices_by_id(saved, ids) != prices_by_id(answers[name], ids)
                    or reports[name] != [f[name] for f in report["calibration_folds"]]):
                raise ValueError(name)
    answers["diagnostic"], reports["diagnostic"] = diagnostic(folds, reports, ranks["M"])
    result = compare(rows, answers, "oof")
    scores = result["metrics"]
    passed = AVG.threshold.exact_macro(scores["M"]) > AVG.threshold.exact_macro(scores["K"])
    result.update(folds=reports, hashes=hashes, passed=passed, plan=sha256(OUT / "plan.json"))
    if passed:
        result["threshold"] = AVG.choose(AVG.threshold.grid_scores(rows, ranks["M"]))
    state.freeze_json(OUT / "calibration.json", result)
    print({n: v["macro_f1"] for n, v in scores.items()}, perf_counter() - started)
    return result, models


def official(result, models):
    if not result["passed"] or (OUT / "val.json").exists():
        return
    rows, ranks, hashes = val_logits(models)
    cuts = {"C": 0.03, "K": 0.95, "M": result["threshold"]}
    answers = {n: predictions_at(ranks[n], cut) for n, cut in cuts.items()}
    ids = {r["chat_id"] for r in rows}
    by_id = {n: prices_by_id(a, ids) for n, a in answers.items()}
    for n in ("C", "K"):
        saved = ref.read_predictions(kl.OUT / f"{n}_val_predictions.csv")
        if prices_by_id(saved, ids) != by_id[n]:
            raise ValueError(n)
    report = compare(rows, answers, "val")
    print("Bootstrap 10000, seed 43", flush=True)
    intervals = ref.shared_bootstrap(rows, {n: by_id[n] for n in "MCK"})
    report["M_minus"] = {n: [-v["macro_f1"][1], -v["macro_f1"][0]]
                         for n, v in intervals.items()}
    report.update(hashes=hashes, calibration=sha256(OUT / "calibration.json"))
    state.freeze_json(OUT / "val.json", report)


if __name__ == "__main__":
    official(*run())
