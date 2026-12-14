"""Фиксированное сравнение C/K/L на официальном val."""
import argparse
from pathlib import Path, PureWindowsPath

from src import experiment_rumodernbert_span_kfold as night
from src import experiment_rumodernbert_span_prefinal as ref
from src import rumodernbert_kfold_calibration as cal
from src import rumodernbert_kfold_state as state
from src.data_io import NONE, VERTICALS
from src.experiment_context import predictions_at
from src.make_submission import sha256, write_answer
from src.metrics import evaluate
from src.experiment_previous_message_by_vertical import prices_by_id

OUT = ref.OUTPUT.parent / "rumodernbert_span_kl_val"
AVG = cal.AVERAGING
ROUTE = {"Goods": "K", "Transport": "K", "Realty": "C", "Services": "C"}
CONFIG = state.read_json(
    Path(__file__).resolve().parents[1] / "configs" / "modernbert.json"
)


def route(rows, answers):
    ids = {r["chat_id"] for r in rows}
    prices = {n: prices_by_id(a, ids) for n, a in answers.items()}
    return [{"chat_id": r["chat_id"],
             "target_price": prices[ROUTE[r["vertical"]]][r["chat_id"]]} for r in rows]


def prepare():
    _, rows, _, _, digest = night.prepare()
    night.verify(digest)
    report = state.read_json(state.OUTPUT / "calibration.json")
    spec = state.read_json(ref.FROZEN)
    c = spec["configs"]["C"]
    if (report["threshold"] != 0.95 or report["weights"] != cal.WEIGHTS
            or c != {"threshold": 0.03, "weights": dict.fromkeys(
                ("control", "seed_17", "seed_71"), 1 / 3)}):
        raise ValueError("Конфигурации расходятся")
    checkpoints = {n: (state.WEIGHTS / n / "final", h)
                   for n, h in report["checkpoint_sha256"].items()}
    frozen = {"C": c, "K": {"threshold": 0.95, "weights": cal.WEIGHTS},
              "L": ROUTE, "L_selection": "calibration OOF, diagnostic only",
              "primary": "K-C", "secondary": "L-C", "bootstrap": [10000, 43],
              "K_sha256": report["checkpoint_sha256"], "protocol": digest,
              "C_sha256": {n: spec["checkpoints"][n] for n in c["weights"]},
              "prior_freeze": sha256(ref.FROZEN), "windows": sha256(ref.MANIFEST),
              "C_csv": sha256(ref.OUTPUT / "C_val_predictions.csv")}
    state.freeze_json(OUT / "frozen.json", frozen)
    return rows, report, checkpoints, spec


def replay(rows, report, checkpoints):
    old, _, known, paths, sources = cal.read_control(rows)
    provenance = old["calibration_provenance"]
    c, ch, _ = AVG.average_archives(
        rows, cal.MULTI.MANIFEST, paths, provenance, sources, known, CONFIG,
        calibration=True, weights=cal.MULTI.WEIGHTS)
    k, kh, _ = AVG.average_archives(
        rows, state.OUTPUT / "windows.json",
        {n: state.OUTPUT / f"{n}_calibration.json.gz" for n in checkpoints},
        provenance, checkpoints, {}, CONFIG, calibration=True, weights=cal.WEIGHTS)
    folds = AVG.selector.calibration_folds(rows)
    answers = {n: AVG.oof_predictions(rows, ranks, folds=folds)[0]
               for n, ranks in (("C", c), ("K", k))}
    grid = AVG.threshold.grid_scores(rows, k)
    if (ch != report["C_logits_sha256"] or kh != report["K_logits_sha256"]
            or {str(t): v for t, v in grid.items()} != report["threshold_grid"] or AVG.choose(grid) != 0.95
            or cal.comparison(rows, answers["C"], answers["K"]) != report["oof"]
            or cal.comparison(rows, predictions_at(c, 0.03), predictions_at(k, 0.95))
            != report["calibrated"]):
        raise ValueError("Ошибка воспроизведения calibration")
    answers["L"] = route(rows, answers)
    result = {"oof": {n: evaluate(rows, a)["macro_f1"] for n, a in answers.items()},
              "distribution": ref.score_distribution(rows, k),
              "near": {str(t): v["macro_f1"] for t, v in grid.items()
                       if 0.85 <= t <= 0.99},
              "freeze": sha256(OUT / "frozen.json")}
    state.freeze_json(OUT / "diagnostics.json", result)
    print(result, flush=True)


def control(spec):
    rows, archived = ref.val_inputs(spec)
    inputs = ref.fifth.model_inputs(rows)
    provenance = {key: spec[key] for key in (
        "val_sha256", "tokenizer_sha256", "batch_size", "trim_offsets")}
    weights = spec["configs"]["C"]["weights"]
    sources = {n: (Path(item["path"]), item["weights_sha256"])
               for n, item in spec["checkpoints"].items() if n in weights}
    ranks, hashes, count = AVG.average_archives(
        inputs, ref.MANIFEST, {n: ref.OUTPUT / f"{n}.json.gz" for n in weights},
        provenance, sources, {"control": archived}, CONFIG, calibration=False,
        weights=weights, verified_masks=weights.keys())
    answers = predictions_at(ranks, 0.03)
    saved = ref.read_predictions(ref.OUTPUT / "C_val_predictions.csv")
    ids = {r["chat_id"] for r in rows}
    if (prices_by_id(answers, ids) != prices_by_id(saved, ids) or count != 4246
            or round(evaluate(rows, answers)["macro_f1"], 12) != 0.881451777008):
        raise ValueError("Контроль C расходится")
    print("C подтверждён по 3621 ID.")
    return rows, inputs, provenance, saved, hashes


def analyze(rows, values):
    scores = {}
    for name, answers in values.items():
        scores[name] = cal.REFERENCE.measures(rows, answers, answers)[0][0]
    ids = {r["chat_id"] for r in rows}
    prices = {n: prices_by_id(a, ids) for n, a in values.items()}
    details = {}
    for vertical in VERTICALS:
        group = [r for r in rows if r["vertical"] == vertical]
        targets = sum(r["target"] != NONE for r in group)
        details[vertical] = {}
        for name in ("C", "K", "L"):
            triples = [(r["target"], prices["C"][r["chat_id"]], prices[name][r["chat_id"]])
                       for r in group]
            issued = sum(b != NONE for _, _, b in triples)
            exact = sum(t == b != NONE for t, _, b in triples)
            score = scores[name]["by_vertical"][vertical]
            if (issued, targets, exact, 2 * exact / (issued + targets)) != (
                    score["P"], score["T"], score["C"], score["f1"]):
                raise ValueError("Ошибка пересчёта CSV")
            if name == "C":
                continue
            union = sum(t != NONE and t in (a, b) for t, a, b in triples)
            changed = sum(a != b for _, a, b in triples)
            details[vertical][name] = {
                "same": len(group) - changed, "changed": changed,
                "common_errors": sum(t not in (a, b) for t, a, b in triples),
                "fixed": sum(a != t == b for t, a, b in triples),
                "broken": sum(a == t != b for t, a, b in triples),
                "gained": sum(a != t == b != NONE for t, a, b in triples),
                "lost": sum(b != t == a != NONE for t, a, b in triples),
                "added": sum(a == NONE != b for _, a, b in triples),
                "removed": sum(a != NONE == b for _, a, b in triples),
                "replaced": sum(a != b and NONE not in (a, b) for _, a, b in triples),
                "delta_f1": score["f1"] - scores["C"]["by_vertical"][vertical]["f1"],
                "union": union, "oracle": 2 * union / (targets + union)}
    for name, score in scores.items():
        macro = sum(v["f1"] for v in score["by_vertical"].values()) / 4
        if abs(macro - score["macro_f1"]) > 1e-14:
            raise ValueError(name)
        totals = {key: sum(v[key] for v in score["by_vertical"].values())
                  for key in ("P", "T", "C", "false_price", "missed", "wrong_price")}
        totals["precision"] = totals["C"] / totals["P"] if totals["P"] else None
        totals["recall"] = totals["C"] / totals["T"]
        score["total"] = totals
    changes = {name: {key: sum(group[name][key] for group in details.values())
                      for key in ("changed", "fixed", "broken", "gained", "lost",
                                  "added", "removed", "replaced")}
               for name in ("K", "L")}
    # Повторный вызов с тем же seed и порядком строк воспроизводит индексы.
    intervals = ref.shared_bootstrap(rows, prices)
    pairs = {"K-C": intervals["K"], "L-C": intervals["L"],
             "K-L": ref.shared_bootstrap(rows, {"L": prices["L"], "K": prices["K"]})["K"]}
    delta = {p: scores[p[0]]["macro_f1"] - scores[p[2]]["macro_f1"] for p in pairs}
    return {"metrics": scores, "changes": changes, "details": details, "pairwise_95": pairs, "delta": delta,
            "oracle_macro": sum(v["K"]["oracle"] for v in details.values()) / 4}


def show(result):
    for name, score in result["metrics"].items():
        print(name, score["macro_f1"], score["total"])
        for vertical, values in score["by_vertical"].items():
            print(vertical, values)
    for pair, delta in result["delta"].items():
        print(pair, delta, "95%", result["pairwise_95"][pair]["macro_f1"])
    print(result["changes"])
    for vertical, values in result["details"].items():
        print(vertical, values)
    print("Oracle macro-F1", result["oracle_macro"])


def main(stage):
    OUT.mkdir(exist_ok=True)
    with state.exclusive_run(OUT / ".lock"):
        calibration, report, checkpoints, spec = prepare()
        diagnostic = OUT / "diagnostics.json"
        if not diagnostic.exists():
            replay(calibration, report, checkpoints)
        if state.read_json(diagnostic)["freeze"] != sha256(OUT / "frozen.json"):
            raise ValueError("Фиксация изменилась")
        receipt = OUT / "val.json"
        if receipt.exists():
            result = state.read_json(receipt)
            paths = {Path(PureWindowsPath(p).as_posix()): h
                     for p, h in result["files"].items()}
            ref.SPAN.modern.verify_hashes(paths)
            show(result)
            return
        rows, inputs, provenance, c, hashes = control(spec)
        if stage == "preflight":
            return
        paths = {n: OUT / f"{n}.json.gz" for n in checkpoints}
        manifest = OUT / "windows.json"
        if not manifest.exists():
            with state.atomic_file(manifest) as file:
                file.write(ref.MANIFEST.read_bytes())
        ref.capture_missing(inputs, checkpoints, paths, provenance, CONFIG,
                            manifest=manifest, label="Official val K")
        ranks, used, count = AVG.average_archives(
            inputs, manifest, paths, provenance, checkpoints, {}, CONFIG,
            calibration=False, weights=cal.WEIGHTS, verified_masks=checkpoints.keys())
        if count != 4246 or used["windows"] != hashes["windows"]:
            raise ValueError("Окна K и C различаются")
        values = {}
        files = {str(path): used[n] for n, path in paths.items()}
        files[str(manifest)] = used["windows"]
        files[str(OUT / "frozen.json")] = sha256(OUT / "frozen.json")
        ids = {r["chat_id"] for r in inputs}
        for name in ("C", "K", "L"):
            if name == "L":
                answers = route(inputs, values)
            else:
                answers = c if name == "C" else predictions_at(ranks, 0.95)
            path = OUT / f"{name}_val_predictions.csv"
            write_answer(path, inputs, answers)
            saved = ref.read_predictions(path)
            if prices_by_id(saved, ids) != prices_by_id(answers, ids):
                raise ValueError(name)
            ref.dev.extraction_audit(rows, saved)
            files[str(path)] = sha256(path)
            values[name] = saved
        print("Парные интервалы, 10000 повторов, seed 43", flush=True)
        result = analyze(rows, values)
        ref.SPAN.modern.verify_hashes({night.CONTROL: night.CONTROL_SHA})
        result.update(files=files, control_logits=hashes, windows=count)
        state.freeze_json(receipt, result)
        show(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "run"))
    main(parser.parse_args().stage)
