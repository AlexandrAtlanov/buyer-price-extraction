"""Проверить вклад символьного контекста в селекторе Services при пороге 0,30."""

import argparse
import json
from pathlib import Path
import re
from time import perf_counter

from src import experiment_source_selector as selector
from src.experiment_source_selector_routing import SOURCE_HASHES
from src.experiment_source_selector_val import load_selector
from src.context_model import CONTEXT_CHARS, MIN_DF, NGRAM_LENGTHS, fit_terms, transform_text
from src.data_io import NONE, read_dialogues, read_predictions
from src.dev_split import read_dev
from src.experiment import print_metrics
from src.experiment_context import predictions_at
from src.experiment_previous_message_by_vertical import load_models, prices_by_id
from src.experiment_rumodernbert_goods_transport import compare
from src.experiment_val import input_rows
from src.make_submission import sha256
from src.metrics import evaluate


THRESHOLD = 0.30
OUTPUT = selector.rubert.OUTPUT
ROUTED = OUTPUT / "dev_source_selector_routed.csv"
PREDICTIONS = OUTPUT / "dev_services_selector_tfidf.csv"
REPORT = OUTPUT / "services_selector_tfidf.json"
CACHE_HASHES = {
    "rank_six_695.json": "7b8207b4fb13d4ac284b768aab06ac310e33d926a462564e0ca6ebcaf5dff10c",
    "rank_six_870.json": "6faf0495566caa385e2f2dfa9fc09f73215ba973889e3cfe469e6e96ba5b2c29",
    "rank_span_3175.json": "207f51f0d8aa91565f5ba68dbff38f1e59df8e0d12fffc424dd698090107cbaa",
    "rank_span_3973.json": "88adfea22d9f55a0a2e455301b4eebef70b56e68f5c3dc2b78f31fddd57753c2",
}
BINDING = ("Первое буквальное вхождение в репликах покупателя по порядку, "
           "затем слева направо. По цифровым краям строки исключаем примыкание "
           "к другой десятичной цифре. Если вхождения нет, текстовые признаки пусты.")


def normalize(text):
    return " ".join(text.lower().split())


def price_context(messages, price):
    pattern = re.escape(price)
    if price[0].isdecimal():
        pattern = r"(?<!\d)" + pattern
    if price[-1].isdecimal():
        pattern += r"(?!\d)"
    pattern = re.compile(pattern)
    for index, message in enumerate(messages):
        if message["side"]:
            continue
        text = message["text"]
        occurrence = pattern.search(text)
        if occurrence is None:
            continue
        start, end = occurrence.span()
        left = text[max(0, start - CONTEXT_CHARS):start]
        right = text[end:end + CONTEXT_CHARS]
        local = normalize(f"{left}⟦{text[start:end]}⟧{right}")
        if index == 0:
            return local, "", None
        previous = messages[index - 1]
        return local, normalize(previous["text"]), previous["side"]
    return "", "", None


class SelectorTextFeatures:
    def __init__(self, examples):
        self.local = fit_terms([local for _, local, _, _ in examples])
        self.previous = fit_terms([previous for _, _, previous, _ in examples])
        self.local_offset = selector.FixedFeatures.size
        self.previous_offset = self.local_offset + len(self.local)
        self.role_offset = self.previous_offset + len(self.previous)
        self.size = self.role_offset + 2

    def transform(self, example):
        base, local, previous, role = example
        vector = list(base)
        vector.extend((self.local_offset + i, value) for i, value in transform_text(local, self.local))
        vector.extend((self.previous_offset + i, value)
                      for i, value in transform_text(previous, self.previous))
        if role is not None:
            vector.append((self.role_offset + int(role), 1.0))
        return vector


def add_text(rows, options):
    return {
        row["chat_id"]: [(price, (vector, *price_context(row["payload"], price)))
                         for price, vector in options[row["chat_id"]]]
        for row in rows
    }


def rank_text(model, options):
    vectors = {key: [(price, model.vectorizer.transform(example)) for price, example in group]
               for key, group in options.items()}
    return selector.rank_options(model, vectors)


def read_ranks(directory, source, rows):
    ids = [row["chat_id"] for row in rows]
    path = directory / f"rank_{source}_{len(ids)}.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["ids"] != ids or saved["ranks"].keys() != set(ids):
        raise ValueError(f"ID источника расходятся: {path}")
    return saved["ranks"]


def source_options(rows, directory, context_model, *, full_rows=None):
    inputs = input_rows(rows)
    services = [row for row in inputs if row["vertical"] == "Services"]
    sources = selector.collect_sources(
        inputs, context_model,
        lambda _: read_ranks(directory, "six", services),
        lambda _: read_ranks(directory, "span", full_rows if full_rows is not None else inputs),
    )
    if full_rows is not None:
        ids = {row["chat_id"] for row in services}
        sources["span"] = {key: rank for key, rank in sources["span"].items() if key in ids}
    return selector.selector_options(inputs, sources), sources


def fit_and_check(calibration, options, text_options, receipt):
    folds = selector.calibration_folds(calibration)
    if [len(fold) for fold in folds] != receipt["fold_sizes"]:
        raise ValueError("Размеры исходных фолдов расходятся")
    oof_control, oof_text = {}, {}
    fold_stats = []
    for index, fold in enumerate(folds):
        fit = [row for other, group in enumerate(folds) if other != index for row in group]
        held_ids = {row["chat_id"] for row in fold}
        if held_ids.intersection(row["chat_id"] for row in fit):
            raise ValueError("chat_id обучающей части пересекаются с фолдом оценки")
        control = selector.fit_selector(fit, options)
        text = selector.fit_selector(fit, text_options, vectorizer_class=SelectorTextFeatures)
        oof_control.update(selector.rank_options(control, {key: options[key] for key in held_ids}))
        oof_text.update(rank_text(text, {key: text_options[key] for key in held_ids}))
        fold_stats.append({"held_out": len(fold), "fit": len(fit), "local_terms": len(text.vectorizer.local),
                           "previous_terms": len(text.vectorizer.previous)})

    control = selector.fit_selector(calibration, options)
    if (control.weights, control.intercept) != (receipt["weights"], receipt["intercept"]):
        raise ValueError("Повторное обучение не воспроизвело сохранённый селектор")
    text = selector.fit_selector(calibration, text_options, vectorizer_class=SelectorTextFeatures)
    old = evaluate(calibration, predictions_at(oof_control, THRESHOLD))
    if old["macro_f1"] != receipt["oof_macro_f1"]:
        raise ValueError("Контроль не воспроизвёл сохранённый внефолдовый макро-F1")
    mixed = {row["chat_id"]: (oof_text if row["vertical"] == "Services" else oof_control)[row["chat_id"]]
             for row in calibration}
    new = evaluate(calibration, predictions_at(mixed, THRESHOLD))
    return control, text, {"control": old, "services_replacement": new, "folds": fold_stats}


def run(directory):
    start = perf_counter()
    _, threshold = load_selector()
    if threshold != THRESHOLD:
        raise ValueError("Ожидается исходный порог 0,30")
    receipt = json.loads(selector.CALIBRATION.read_text(encoding="utf-8"))
    baseline_paths = {
        selector.rubert.TRAIN: selector.realty.TRAIN_SHA256,
        selector.DEV_IDS: selector.FIXED_FILES[selector.DEV_IDS],
        selector.rubert.CALIBRATION_IDS: selector.FIXED_FILES[selector.rubert.CALIBRATION_IDS],
        selector.PREDICTIONS: SOURCE_HASHES[selector.PREDICTIONS],
        ROUTED: "54284c2784e118dc8013cfaea0b75a957a51ea52c40759ea22189b5fa40ec86e",
        **selector.SOURCE_HASHES,
        **{directory / name: digest for name, digest in CACHE_HASHES.items()},
    }
    selector.realty.verify_hashes(baseline_paths)
    train = read_dialogues(selector.rubert.TRAIN, labeled=True)
    calibration = read_dev(selector.rubert.CALIBRATION_IDS, train)
    if len(calibration) != 3175 or len({r["chat_id"] for r in calibration}) != 3175:
        raise ValueError("Ожидаются 3175 уникальных диалогов calibration")
    context_model, _ = load_models()
    options, _ = source_options(calibration, directory, context_model)
    if sum(map(len, options.values())) != receipt["options"]:
        raise ValueError("Число исходных примеров расходится с контрольным")
    text_options = add_text(calibration, options)
    control, text, oof = fit_and_check(calibration, options, text_options, receipt)
    print_metrics("Calibration OOF, исходный селектор", oof["control"])
    print_metrics("Calibration OOF, TF-IDF в Services", oof["services_replacement"])
    del context_model

    dev = read_dev(selector.DEV_IDS, train)
    ids = {row["chat_id"] for row in dev}
    services = [row for row in dev if row["vertical"] == "Services"]
    service_ids = {row["chat_id"] for row in services}
    if (len(dev), len(ids), len(services)) != (3973, 3973, 870):
        raise ValueError("Ожидаются 3973 уникальных диалога dev и 870 Services")
    if ids.intersection(row["chat_id"] for row in calibration):
        raise ValueError("Dev пересекается с calibration")
    options, sources = source_options(services, directory, None, full_rows=dev)
    for source, saved in selector.read_sources(dev).items():
        if any(sources[source][key][0] != saved[key] for key in service_ids):
            raise ValueError(f"Источник {source} расходится с сохранёнными ответами Services")
    routed = read_predictions(ROUTED)
    baseline = prices_by_id(routed, ids)
    saved = prices_by_id(read_predictions(selector.PREDICTIONS), ids)
    control_ranks = selector.rank_options(control, options)
    replay = prices_by_id(predictions_at(control_ranks, THRESHOLD), service_ids)
    if any(replay[key] != baseline[key] or replay[key] != saved[key] for key in service_ids):
        raise ValueError("Контроль не воспроизвёл 870 сохранённых ответов Services")
    cutoff_ids = {row["chat_id"] for row in services if row["target"] != NONE
                  and control_ranks[row["chat_id"]][0] == row["target"]
                  and control_ranks[row["chat_id"]][1] < THRESHOLD}
    if len(cutoff_ids) != 15:
        raise ValueError("Ожидаются 15 точных первых мест, снятых порогом в контроле")

    before = evaluate(dev, routed)
    ranks = rank_text(text, add_text(services, options))
    replacement = prices_by_id(predictions_at(ranks, THRESHOLD), service_ids)
    result = compare(dev, services, baseline, before, replacement, predictions_path=PREDICTIONS)
    recovered = sorted(cutoff_ids & {row["chat_id"] for row in result["exact_transitions"]["gained"]})
    after = result["metrics"]
    counts = after["by_vertical"]["Services"]
    false_prices = result["prices_at_none"]
    success = counts["C"] > 73 and counts["f1"] > 0.657658 and false_prices["after"] <= 26
    current = prices_by_id(read_predictions(PREDICTIONS), ids)
    unchanged = sum(current[key] == baseline[key] for key in ids - service_ids)
    if unchanged != 3103:
        raise ValueError(f"Вне Services совпало {unchanged} ответов из 3103")

    print_metrics("Dev, контроль", before)
    print_metrics("Dev, TF-IDF в Services", after)
    print(f"Точные цены +{len(result['exact_transitions']['gained'])}/"
          f"−{len(result['exact_transitions']['lost'])}. Возвращено {len(recovered)}/15. "
          f"Цены при NONE {false_prices['before']} → {false_prices['after']} "
          f"(+{len(false_prices['added'])}/−{len(false_prices['removed'])}). "
          f"Критерий {'выполнен' if success else 'не выполнен'}.")
    report = {"threshold": THRESHOLD, "binding": BINDING,
              "ngram_lengths": NGRAM_LENGTHS, "min_df": MIN_DF, "context_chars": CONTEXT_CHARS,
              "original_options": receipt["options"], "oof": oof,
              "control": before, "services_replacement": result,
              "original_cutoff_ids": sorted(cutoff_ids), "recovered_ids": recovered,
              "outside_services_exact_matches": unchanged, "success": success,
              "inputs_sha256": {path.as_posix(): digest for path, digest in baseline_paths.items()},
              "control_model_sha256": sha256(selector.CALIBRATION),
              "predictions_sha256": sha256(PREDICTIONS), "seconds": perf_counter() - start}
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Отчёт в {REPORT}. Время {report['seconds']:.3f} с.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks-dir", type=Path, required=True)
    run(parser.parse_args().ranks_dir)
