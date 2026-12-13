"""M2: заранее заданный порог по среднему логиту порогов C и K."""
from time import perf_counter

from src import experiment_m as m
from src.experiment_m import AVG, cal, predictions_at, prices_by_id, ref, sha256, state
from src.make_submission import write_answer


OUT = m.OUT.with_name("rumodernbert_span_m2")
CUTS = {"C": 0.03, "K": 0.95, "M2": m.midpoint(0.03, 0.95)}


def fixed(rows, ranks, label):
    answers = {}
    for name, cut in CUTS.items():
        current = predictions_at(ranks["M" if name == "M2" else name], cut)
        ref.dev.extraction_audit(rows, current)
        path = OUT / f"{label}_{name}.csv"
        write_answer(path, rows, current)
        answers[name] = ref.read_predictions(path)
    return answers


def replay(rows, ranks):
    folds = AVG.selector.calibration_folds(rows)
    reports, answers = {}, {}
    for name in ("C", "K"):
        answers[name], reports[name] = AVG.oof_predictions(rows, ranks[name], folds=folds)
    answers["M2"], reports["M2"] = m.diagnostic(folds, reports, ranks["M"])
    ids = {row["chat_id"] for row in rows}
    previous = state.read_json(m.OUT / "calibration.json")
    for name, values in answers.items():
        key = "diagnostic" if name == "M2" else name
        archived = ref.read_predictions(m.OUT / f"oof_{key}.csv")
        if (reports[name] != previous["folds"][key]
                or prices_by_id(values, ids) != prices_by_id(archived, ids)):
            raise ValueError(name)
    return {n: m.evaluate(rows, a) for n, a in answers.items()}, reports


def run():
    start = perf_counter()
    if (OUT / "val.json").exists():
        return
    plan = {"thresholds": CUTS, "weights": m.WEIGHTS, "C": cal.MULTI.WEIGHTS,
            "K": cal.WEIGHTS, "origin": "selected after diagnostic calibration and C/K val",
            "bootstrap": [10000, 43], "primary": "M2-K"}
    state.freeze_json(OUT / "plan.json", plan)
    rows, report, models, ranks, hashes = m.calibration_logits()
    if hashes != state.read_json(m.OUT / "calibration.json")["hashes"]:
        raise ValueError("Архивы calibration изменились")
    oof, folds = replay(rows, ranks)
    answers = fixed(rows, ranks, "calibration")
    metrics = {n: ref.REF.measures(rows, a, a)[0][0] for n, a in answers.items()}
    for n in ("C", "K"):
        if metrics[n] != report["calibrated"][n]:
            raise ValueError(n)
    frozen = dict(plan, oof=oof, folds=folds, metrics=metrics, hashes=hashes,
                  snapshots=report["checkpoint_sha256"], source=sha256(m.Path(__file__)))
    state.freeze_json(OUT / "calibration.json", frozen)
    print("Calibration", metrics["M2"]["macro_f1"], flush=True)
    rows, ranks, hashes = m.val_logits(models)
    answers = fixed(rows, ranks, "val")
    ids = {row["chat_id"] for row in rows}
    if len(ids) != 3621:
        raise ValueError("Размер val")
    by_id = {n: prices_by_id(a, ids) for n, a in answers.items()}
    for n, expected in (("C", 0.881451777008), ("K", 0.886921795365)):
        old = ref.read_predictions(m.kl.OUT / f"{n}_val_predictions.csv")
        if (prices_by_id(old, ids) != by_id[n]
                or round(m.evaluate(rows, answers[n])["macro_f1"], 12) != expected):
            raise ValueError(n)
    print("Bootstrap 10000, seed 43", flush=True)
    ci = ref.shared_bootstrap(rows, {n: by_id[n] for n in ("M2", "C", "K")})
    scores = {}
    pairs = {}
    for n in ("C", "K"):
        (base, candidate), transitions, _ = ref.REF.measures(rows, answers[n], answers["M2"])
        scores[n], scores["M2"] = base, candidate
        pairs[n] = {"ci": [-ci[n]["macro_f1"][1], -ci[n]["macro_f1"][0]],
                    "delta": candidate["macro_f1"] - base["macro_f1"],
                    "contributions": {v: (candidate["by_vertical"][v]["f1"] - b["f1"]) / 4
                                      for v, b in base["by_vertical"].items()},
                    "changed": sum(by_id[n][i] != by_id["M2"][i] for i in ids),
                    "gained": sum(len(t["gained"]) for t in transitions.values()),
                    "lost": sum(len(t["lost"]) for t in transitions.values())}
        for key, name in (("fixed", "M2"), ("broken", n)):
            pairs[n][key] = sum(by_id[name][i] == r["target"] and by_id[n][i] != by_id["M2"][i]
                                for r in rows for i in [r["chat_id"]])
    state.freeze_json(OUT / "val.json", {"metrics": scores, "pairs": pairs, "hashes": hashes,
                                        "seconds": perf_counter() - start,
                                        "freeze": sha256(OUT / "calibration.json")})
    print(pairs)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with state.exclusive_run(OUT / ".lock"):
        run()
