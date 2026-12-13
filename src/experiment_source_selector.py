"""Проверить селектор цен из трёх зафиксированных источников."""

import argparse
import json
from collections import defaultdict
from random import Random
from time import perf_counter

from src import experiment_rubert_six_epochs as six
from src import experiment_rubert_span as span
from src import experiment_rubert_span_realty as realty
from src import experiment_rubert_tiny2 as rubert
from src.audit import print_table
from src.audit_dev_headroom import RESERVE, RESERVE_SHA256, ideal_choice
from src.baseline import find_candidates, select_price
from src.candidates_dotted import find_dotted_candidates
from src.context_model import ContextLogisticRegression
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions, signature
from src.dev_split import read_dev
from src.experiment import print_metrics, score_from_csv
from src.experiment_context import THRESHOLDS, choose_threshold, predictions_at, report_changes
from src.experiment_previous_message import rank_previous
from src.experiment_previous_message_by_vertical import PREVIOUS_THRESHOLD, load_models, prices_by_id
from src.experiment_rubert_four_epochs import FIXED_FILES
from src.experiment_services_span_veto import SIX_CALIBRATION_SHA256
from src.experiment_val import input_rows
from src.make_submission import sha256
from src.metrics import evaluate


MIN_CEILING = 0.85
SOURCE_FILES = {"control": six.PREDICTIONS, "span": span.PREDICTIONS,
                "baseline": rubert.OUTPUT / "dev_baseline.csv"}
SOURCE_HASHES = {
    SOURCE_FILES["control"]: span.BASELINE_SHA256,
    SOURCE_FILES["span"]: realty.DEV_SPAN_SHA256,
    SOURCE_FILES["baseline"]: "d28ec55fb632ce91d64c06c850c1c4e3096b6630ada0fb8b0ba7e1d703d2e5d1",
}
DEV_IDS = rubert.SPLIT / "dev_ids.csv"
CEILING = rubert.OUTPUT / "dev_source_selector_ceiling.json"
CALIBRATION = rubert.OUTPUT / "source_selector_calibration.json"
PREDICTIONS = rubert.OUTPUT / "dev_source_selector.csv"
REPORT = rubert.OUTPUT / "source_selector_dev.json"
N_FOLDS = 5
SEED = 43
FEATURES = (
    *VERTICALS, *SOURCE_FILES,
    *(f"{vertical}:{source}" for vertical in VERTICALS for source in SOURCE_FILES),
    "two_sources", "three_sources", "control_confidence", "span_confidence",
)


def read_sources(rows):
    realty.verify_hashes(SOURCE_HASHES)
    ids = {row["chat_id"] for row in rows}
    return {name: prices_by_id(read_predictions(path), ids) for name, path in SOURCE_FILES.items()}


def check_ceiling():
    start = perf_counter()
    realty.verify_hashes({rubert.TRAIN: realty.TRAIN_SHA256, DEV_IDS: FIXED_FILES[DEV_IDS]})
    rows = read_dev(DEV_IDS, read_dialogues(rubert.TRAIN, labeled=True))
    if len(rows) != 3973:
        raise ValueError("Ожидается 3973 диалога фиксированного dev")
    score, misses = ideal_choice(rows, read_sources(rows))
    print_table(("Вертикаль", "T", "Q", "Граница F1", "Эталон есть", "Эталона нет"), [
        (vertical, counts["T"], counts["C"], f"{counts['f1']:.6f}",
         misses[vertical]["candidate_present"], misses[vertical]["candidate_missing"])
        for vertical, counts in score["by_vertical"].items()
    ])
    report = {"source_sha256": {path.as_posix(): digest for path, digest in SOURCE_HASHES.items()},
              "dev_ids_sha256": FIXED_FILES[DEV_IDS], "train_sha256": realty.TRAIN_SHA256,
              "score": score, "misses": {name: dict(misses[name]) for name in VERTICALS},
              "minimum": MIN_CEILING, "passed": score["macro_f1"] >= MIN_CEILING,
              "seconds": perf_counter() - start}
    CEILING.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Граница макро-F1 {score['macro_f1']:.6f}. Порог допуска {MIN_CEILING:.2f}.")
    print(f"Отчёт в {CEILING}. Время {report['seconds']:.3f} с.")


def native_rankers():
    torch, transformers = rubert.gpu_runtime()
    six_tokenizer, six_model = six.load_local_snapshot(torch, transformers)
    span_tokenizer, span_model = span.load_local_snapshot(torch, transformers)

    def rank_six(rows):
        ranks, _ = rubert.rank_model(torch, six_tokenizer, six_model, rows)
        return ranks

    def rank_span(rows):
        return span.rank_dialogues(torch, span_tokenizer, span_model, rows)

    return rank_six, rank_span


def accepted(ranks, threshold):
    return {key: (price, confidence) if confidence >= threshold else (NONE, 0.0)
            for key, (price, confidence) in ranks.items()}


def collect_sources(rows, context_model, rank_six, rank_span):
    context = [row for row in rows if row["vertical"] != "Services"]
    services = [row for row in rows if row["vertical"] == "Services"]
    groups = {row["chat_id"]: tuple(find_dotted_candidates(row["payload"])) for row in context}
    control = accepted(rank_previous(context_model, context, groups, generator=find_dotted_candidates),
                       PREVIOUS_THRESHOLD)
    control.update(accepted(rank_six(services), six.VAL_THRESHOLD))
    return {
        "control": control,
        "span": accepted(rank_span(rows), realty.THRESHOLD),
        "baseline": {row["chat_id"]: (select_price(list(find_candidates(row["payload"]))), 0.0)
                     for row in rows},
    }


def selector_options(rows, sources):
    options = {}
    for row in rows:
        key, vertical = row["chat_id"], row["vertical"]
        votes_by_price = defaultdict(dict)
        for source in SOURCE_FILES:
            price, confidence = sources[source][key]
            if price != NONE:
                votes_by_price[price][source] = confidence
        options[key] = []
        for price, votes in votes_by_price.items():
            support = [source in votes for source in SOURCE_FILES]
            values = (
                *(vertical == name for name in VERTICALS),
                *support,
                *(vertical == name and flag for name in VERTICALS for flag in support),
                len(votes) == 2, len(votes) == 3, votes.get("control", 0.0), votes.get("span", 0.0),
            )
            vector = [(index, float(value)) for index, value in enumerate(values) if value]
            options[key].append((price, vector))
    return options


class FixedFeatures:
    size = len(FEATURES)

    def __init__(self, _):
        pass

    @staticmethod
    def transform(vector):
        return vector


def fit_selector(rows, options, *, vectorizer_class=FixedFeatures):
    vectors, labels = [], []
    for row in rows:
        for price, vector in options[row["chat_id"]]:
            vectors.append(vector)
            labels.append(price == row["target"])
    return ContextLogisticRegression(vectors, labels, vectorizer_class=vectorizer_class)


def rank_options(model, options):
    return {key: max(((price, model.probability(vector)) for price, vector in group),
                     key=lambda option: option[1], default=(NONE, 0.0))
            for key, group in options.items()}


def calibration_folds(rows):
    groups, strata = defaultdict(list), defaultdict(list)
    for row in rows:
        groups[signature(row)].append(row)
    for group in groups.values():
        first = group[0]
        strata[first["vertical"], first["target"] != NONE].append(group)

    rng = Random(SEED)
    folds = [[] for _ in range(N_FOLDS)]
    for groups_in_stratum in strata.values():
        rng.shuffle(groups_in_stratum)
        for index, group in enumerate(groups_in_stratum):
            folds[index % N_FOLDS].extend(group)
    return folds


def fit_on_calibration(rows, sources, runtime):
    options = selector_options(rows, sources)
    folds = calibration_folds(rows)
    outside_fold = {}
    for index, fold in enumerate(folds):
        fit = [row for other, group in enumerate(folds) if other != index for row in group]
        model = fit_selector(fit, options)
        outside_fold.update(rank_options(model, {row["chat_id"]: options[row["chat_id"]] for row in fold}))
    if outside_fold.keys() != options.keys():
        raise ValueError("Внефолдовые оценки должны покрывать всю calibration")
    best_f1, threshold = choose_threshold(rows, outside_fold)
    final_model = fit_selector(rows, options)
    receipt = {
        "runtime": runtime, "threshold": threshold, "threshold_grid": list(THRESHOLDS),
        "oof_macro_f1": best_f1, "seed": SEED, "fold_sizes": [len(fold) for fold in folds],
        "options": sum(map(len, options.values())), "features": FEATURES,
        "weights": final_model.weights, "intercept": final_model.intercept,
        "data_sha256": {rubert.TRAIN.as_posix(): realty.TRAIN_SHA256,
                        rubert.CALIBRATION_IDS.as_posix(): FIXED_FILES[rubert.CALIBRATION_IDS]},
        "ceiling_report_sha256": sha256(CEILING),
    }
    CALIBRATION.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Порог {threshold:.2f} сохранён до оценки селектора на dev. "
          f"Макро-F1 вне фолдов {best_f1:.6f}.", flush=True)
    return final_model, threshold


def verify_replay(sources, saved):
    for name in SOURCE_FILES:
        current = {key: price for key, (price, _) in sources[name].items()}
        if current.keys() != saved[name].keys():
            raise ValueError(f"ID источника {name} расходятся с сохранённым CSV")
        differences = [key for key, price in current.items() if price != saved[name][key]]
        if differences:
            key = differences[0]
            raise ValueError(f"Источник {name} расходится для {len(differences)} ID. "
                             f"Первый chat_id {key}: {saved[name][key]!r} → {current[key]!r}")
    print("Все три источника посимвольно воспроизвели сохранённые ответы dev по chat_id.")


def disagreements(rows, sources, before, after):
    counts = dict.fromkeys(("rows", "fixed", "spoiled", "fixed_price", "spoiled_price",
                           "fixed_none", "spoiled_none"), 0)
    for row in rows:
        key, target = row["chat_id"], row["target"]
        if len({source[key] for source in sources.values()}) > 1:
            counts["rows"] += 1
            old_exact, new_exact = before[key] == target, after[key] == target
            suffix = "none" if target == NONE else "price"
            if new_exact and not old_exact:
                counts["fixed"] += 1
                counts[f"fixed_{suffix}"] += 1
            if old_exact and not new_exact:
                counts["spoiled"] += 1
                counts[f"spoiled_{suffix}"] += 1
    return counts


def run_selector(rankers=native_rankers, runtime="Windows PyTorch CUDA"):
    start = perf_counter()
    gate = json.loads(CEILING.read_text(encoding="utf-8"))
    if gate["source_sha256"] != {path.as_posix(): digest for path, digest in SOURCE_HASHES.items()}:
        raise ValueError("Состав источников отличается от расчёта верхней границы")
    if gate["score"]["macro_f1"] < MIN_CEILING:
        raise ValueError("Верхняя граница тройки ниже 0,85")
    reserve_path = rubert.OUTPUT / RESERVE
    realty.verify_hashes({rubert.TRAIN: realty.TRAIN_SHA256, DEV_IDS: FIXED_FILES[DEV_IDS],
                          rubert.CALIBRATION_IDS: FIXED_FILES[rubert.CALIBRATION_IDS],
                          reserve_path: RESERVE_SHA256, six.RECEIPT: SIX_CALIBRATION_SHA256,
                          six.CHECKPOINT / "tokenizer.json": span.TOKENIZER_SHA256,
                          span.CHECKPOINT / "tokenizer.json": span.TOKENIZER_SHA256})
    realty.verify_hashes(SOURCE_HASHES)
    span_receipt = realty.read_calibration()
    six_threshold = rubert.calibrated_threshold(checkpoint=six.CHECKPOINT, receipt_path=six.RECEIPT)
    if six_threshold != six.VAL_THRESHOLD:
        raise ValueError("Порог шести эпох не совпадает с зафиксированным 0,10")

    train = read_dialogues(rubert.TRAIN, labeled=True)
    calibration = read_dev(rubert.CALIBRATION_IDS, train)
    if len(calibration) != 3175:
        raise ValueError("Ожидается 3175 диалогов calibration")
    context_model, _ = load_models()
    rank_six, rank_span = rankers()
    calibrated_sources = collect_sources(input_rows(calibration), context_model, rank_six, rank_span)
    span_predictions = [{"chat_id": key, "target_price": price}
                        for key, (price, _) in calibrated_sources["span"].items()]
    if evaluate(calibration, span_predictions)["macro_f1"] != span_receipt["macro_f1"]:
        raise ValueError("Прямое извлечение не воспроизвело сохранённый макро-F1 calibration")
    model, threshold = fit_on_calibration(calibration, calibrated_sources, runtime)

    dev = read_dev(DEV_IDS, train)
    ids = {row["chat_id"] for row in dev}
    if ids.intersection(row["chat_id"] for row in calibration):
        raise ValueError("Dev пересекается с calibration")
    saved = read_sources(dev)
    dev_sources = collect_sources(input_rows(dev), context_model, rank_six, rank_span)
    verify_replay(dev_sources, saved)
    predictions = predictions_at(rank_options(model, selector_options(dev, dev_sources)), threshold)
    reserve = read_predictions(reserve_path)
    before = evaluate(dev, reserve)
    if round(before["macro_f1"], 6) != 0.783590:
        raise ValueError("Метрика резерва не совпадает с 0,783590")
    after = score_from_csv(PREDICTIONS, dev, predictions)
    current = read_predictions(PREDICTIONS)
    print_metrics("Dev, резерв", before)
    print_metrics("Dev, селектор", after)
    changes = report_changes(dev, reserve, current, before, after)
    discordance = disagreements(dev, saved, prices_by_id(reserve, ids), prices_by_id(current, ids))
    print(f"В {discordance['rows']} диалогах с расхождением источников исправлено "
          f"{discordance['fixed']} и испорчено {discordance['spoiled']} ответов.")
    delta = after["macro_f1"] - before["macro_f1"]
    print(f"Δ макро-F1 {delta:+.9f}.")
    report = {
        "runtime": runtime, "control": before, "selector": after, "changes": changes,
        "disagreements": discordance, "delta_macro_f1": delta, "threshold": threshold,
        "calibration_report_sha256": sha256(CALIBRATION), "predictions_sha256": sha256(PREDICTIONS),
        "seconds": perf_counter() - start,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Прогнозы в {PREDICTIONS}, отчёт в {REPORT}. Время {report['seconds']:.3f} с.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("ceiling", "dev"))
    if parser.parse_args().stage == "ceiling":
        check_ceiling()
    else:
        run_selector()


if __name__ == "__main__":
    main()
