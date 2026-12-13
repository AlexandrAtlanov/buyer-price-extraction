"""Сумма рангов двух снимков для диалогов с уже выданной ценой."""

from collections import Counter
import json
from math import isfinite
from time import perf_counter

from src import experiment_rumodernbert_base as modern
from src import experiment_services_selector_tfidf as earlier
from src import experiment_source_selector as selector
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions
from src.dev_split import read_dev
from src.experiment import print_metrics
from src.experiment_context import predictions_at
from src.experiment_previous_message_by_vertical import load_models, prices_by_id
from src.experiment_source_selector_routing import SELECTOR_VERTICALS
from src.make_submission import sha256
from src.metrics import evaluate


OUTPUT = modern.rubert.OUTPUT
REPORT = OUTPUT / "joint_price_ranks.json"
MODELS = {
    "tiny2": (modern.six.CHECKPOINT, "2406ce42883f3beb72dfaa6a233b438418d5cfa1d158618120e278a45ea5c7c1"),
    "modernbert": (modern.CHECKPOINT, "4c6cb319c2841e282b08aa31b083e3793efbe66a80418e42f80da3de99c5a97c"),
}


def occurrences(row):
    return [(row["chat_id"], number, candidate.start, candidate.end, candidate.fragment)
            for number, message in enumerate(row["payload"])
            for candidate in selector.find_dotted_candidates((message,))]


def choose(keys, scores_by_model, control):
    totals = dict.fromkeys(key[-1] for key in keys)
    for price in totals:
        totals[price] = 0
    for scores in scores_by_model:
        best = {}
        for key in keys:
            price = key[-1]
            score = scores[key]
            best[price] = max(score, best.get(price, score))
        for rank, price in enumerate(sorted(best, key=best.get, reverse=True), 1):
            totals[price] += rank
    winner = min(totals, key=totals.get)
    return control if totals[control] == totals[winner] else winner


def out_of_fold_selector(rows, options):
    receipt = json.loads(selector.CALIBRATION.read_bytes())
    folds = selector.calibration_folds(rows)
    if [len(f) for f in folds] != receipt["fold_sizes"] or sum(map(len, options.values())) != receipt["options"]:
        raise ValueError("Исходные фолды или набор предложений расходятся")
    oof = {}
    for index, held in enumerate(folds):
        fit = [row for other, fold in enumerate(folds) if index != other for row in fold]
        model = selector.fit_selector(fit, options)
        oof.update(selector.rank_options(model, {row["chat_id"]: options[row["chat_id"]] for row in held}))
    ids = {row["chat_id"] for row in rows}
    answers = predictions_at(oof, receipt["threshold"])
    if evaluate(rows, answers)["macro_f1"] != receipt["oof_macro_f1"]:
        raise ValueError("Внефолдовый контроль не воспроизвёл сохранённый результат")
    selected = prices_by_id(answers, ids)
    return selected


def calibration_control(rows, directory):
    context, _ = load_models()
    options, sources = earlier.source_options(rows, directory, context)
    selected = out_of_fold_selector(rows, options)
    span = evaluate(rows, predictions_at(sources["span"], 0))
    if span["macro_f1"] != selector.realty.read_calibration()["macro_f1"]:
        raise ValueError("Прямое извлечение на calibration расходится")
    return {
        row["chat_id"]: (selected[row["chat_id"]] if row["vertical"] in SELECTOR_VERTICALS else
                         sources["span" if row["vertical"] == "Realty" else "control"][row["chat_id"]][0])
        for row in rows
    }


def as_predictions(prices):
    return [{"chat_id": key, "target_price": price} for key, price in prices.items()]


def compare(split, rows, control, score_occurrences):
    groups = {}
    eligible = []
    for row in rows:
        key = row["chat_id"]
        if control[key] == NONE:
            continue
        keys = occurrences(row)
        strings = {item[-1] for item in keys}
        if control[key] in strings and len(strings) > 1:
            groups[key] = keys
            eligible.append(row)
    keys = [key for group in groups.values() for key in group]
    if len(set(keys)) != len(keys):
        raise ValueError("Повторные ключи вхождений")
    print(f"{split}: {len(eligible)} применимых диалогов, {len(keys)} вхождений.", flush=True)
    by_model = [score_occurrences(split, name, checkpoint, digest, eligible, keys)
                for name, (checkpoint, digest) in MODELS.items()]
    for scores in by_model:
        if scores.keys() != set(keys) or not all(isfinite(value) for value in scores.values()):
            raise ValueError("Оценки моделей расходятся по ключам вхождений")
    result = control.copy()
    changes = {v: dict(applicable=0, changed=0, gained=0, lost=0) for v in VERTICALS}
    transitions = []
    for row in eligible:
        key, target = row["chat_id"], row["target"]
        old = control[key]
        new = choose(groups[key], by_model, old)
        stats = changes[row["vertical"]]
        stats["applicable"] += 1
        if new != old:
            result[key] = new
            stats["changed"] += 1
            stats["gained"] += new == target
            stats["lost"] += old == target
            transitions.append({"chat_id": key, "target": target, "before": old, "after": new})
    before = evaluate(rows, as_predictions(control))
    after = evaluate(rows, as_predictions(result))
    for vertical, stats in changes.items():
        old, new = (metrics["by_vertical"][vertical] for metrics in (before, after))
        if (old["P"], old["T"]) != (new["P"], new["T"]) or new["C"] - old["C"] != stats["gained"] - stats["lost"]:
            raise ValueError(f"Инвариант P/T/C нарушен: {vertical}")
    print_metrics(f"{split}, контроль", before)
    print_metrics(f"{split}, сумма рангов", after)
    delta = after["macro_f1"] - before["macro_f1"]
    print(changes, f"Δ макро-F1 {delta:+.9f}", flush=True)
    return {"control": before, "candidate": after, "changes": changes,
            "delta_macro_f1": delta, "occurrences": len(keys), "transitions": transitions}


def run(directory, score_occurrences):
    start = perf_counter()
    calibration_ids = selector.rubert.CALIBRATION_IDS
    files = {selector.rubert.TRAIN: modern.TRAIN_SHA256,
             calibration_ids: modern.four.FIXED_FILES[calibration_ids],
             selector.CALIBRATION: "e1a1a37141899f3ec77c67b83d6a0f3fe1af00f53c7c9ae60cce72c43bd474de",
             **{directory / name: earlier.CACHE_HASHES[name]
                for name in ("rank_six_695.json", "rank_span_3175.json")},
             **{path / "model.safetensors": digest for path, digest in MODELS.values()}}
    modern.verify_hashes(files)
    train = read_dialogues(selector.rubert.TRAIN, labeled=True)
    calibration = read_dev(calibration_ids, train)
    if len(calibration) != 3175 or len({r["chat_id"] for r in calibration}) != 3175:
        raise ValueError("Ожидаются 3175 уникальных диалогов calibration")
    control = calibration_control(calibration, directory)
    report = {"calibration": compare("calibration", calibration, control, score_occurrences),
              "inputs_sha256": {path.as_posix(): digest for path, digest in files.items()}}
    advance = report["calibration"]["delta_macro_f1"] > 0
    report["advance_to_dev"] = advance
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if advance:
        modern.verify_hashes({modern.DEV_IDS: modern.four.FIXED_FILES[modern.DEV_IDS],
                              modern.ROUTED: modern.ROUTED_SHA256})
        dev = read_dev(modern.DEV_IDS, train)
        ids = {row["chat_id"] for row in dev}
        if len(dev) != 3973 or len(ids) != 3973 or ids.intersection(control):
            raise ValueError("Состав dev расходится")
        saved = read_predictions(modern.ROUTED)
        if round(evaluate(dev, saved)["macro_f1"], 6) != 0.792390:
            raise ValueError("Действующая комбинация расходится на dev")
        report["dev"] = compare("dev", dev, prices_by_id(saved, ids), score_occurrences)
    report["seconds"] = perf_counter() - start
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Отчёт {REPORT} ({report['seconds']:.3f} с).")


def encoded_occurrences(tokenizer, rows):
    inputs = [{"chat_id": row["chat_id"], "vertical": row["vertical"], "payload": row["payload"]}
              for row in rows]
    groups, encoded = modern.rubert.encode_rows(tokenizer, inputs)
    keys = []
    for row in inputs:
        row_keys = occurrences(row)
        if [key[-1] for key in row_keys] != [c.fragment for c in groups[row["chat_id"]]]:
            raise ValueError(f"Порядок токенизации расходится: {row['chat_id']}")
        keys.extend(row_keys)
    if len(keys) != len(encoded):
        raise ValueError("Число токенизированных вхождений расходится")
    return keys, encoded
