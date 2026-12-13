"""Обучить RuModernBERT-base, зафиксировать порог и оценить Services на dev."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from src import experiment_rubert_four_epochs as four
from src import experiment_rubert_six_epochs as six
from src import experiment_rubert_tiny2 as rubert
from src import experiment_rumodernbert_smoke as smoke
from src.audit import print_table
from src.data_io import NONE, read_dialogues, read_predictions
from src.dev_split import read_dev
from src.experiment import print_metrics, score_from_csv
from src.experiment_context import predictions_at
from src.experiment_previous_message_by_vertical import combine, prices_by_id
from src.experiment_rubert_span_realty import TRAIN_SHA256, verify_hashes
from src.experiment_source_selector import DEV_IDS, PREDICTIONS as SELECTOR
from src.experiment_source_selector_routing import SOURCE_HASHES
from src.experiment_val import input_rows
from src.make_submission import sha256
from src.metrics import evaluate


CHECKPOINT = Path("weights/rumodernbert_base_v1")
LOG = Path("runs/rumodernbert_base/train.log")
RECEIPT = rubert.OUTPUT / "rumodernbert_base_calibration.json"
PREDICTIONS = rubert.OUTPUT / "dev_rumodernbert_base_services.csv"
REPORT = rubert.OUTPUT / "rumodernbert_base_dev.json"
ROUTED = rubert.OUTPUT / "dev_source_selector_routed.csv"
ROUTED_SHA256 = "54284c2784e118dc8013cfaea0b75a957a51ea52c40759ea22189b5fa40ec86e"
SIX_RUN_SHA256 = "8bf96e51e504b1be1fdfb49a5e9d858c87c316c46846529121c61c0ef61af441"
SIX_DEV_SHA256 = "cb9d6e0504207ec2d38d68f80c9db7ec766ead51bcf94468f885d29e82368d39"
SERVICES = "Services"
CONFIG = {**rubert.CONFIG, "model": smoke.MODEL, "revision": smoke.REVISION,
          "epochs": six.EPOCHS, "attention": smoke.ATTENTION, "primary_vertical": SERVICES}


def reference_order():
    verify_hashes({six.CHECKPOINT / "run.json": SIX_RUN_SHA256})
    return tuple(epoch["batch_order_sha256"] for epoch in six.verify_six_epoch_fit(four.REFERENCE_BATCH_ORDER))


def verify_snapshot(order):
    run = json.loads((CHECKPOINT / "run.json").read_text(encoding="utf-8"))
    epochs = run["epoch_stats"]
    if (any(run[key] != value for key, value in CONFIG.items())
            or run["train_sha256"] != TRAIN_SHA256
            or tuple(epoch["batch_order_sha256"] for epoch in epochs) != order
            or any(epoch["steps"] != 1123 or epoch["learning_rates"] != [rubert.LEARNING_RATE]
                   for epoch in epochs)):
        raise ValueError("Сохранённый снимок RuModernBERT расходится с конфигурацией прогона")
    for name in ("model.safetensors", "config.json", "tokenizer.json"):
        if not (CHECKPOINT / name).is_file():
            raise FileNotFoundError(CHECKPOINT / name)


def load_initial(torch, transformers):
    print(f"Загрузка RuModernBERT-base, ревизия {smoke.REVISION}.", flush=True)
    return smoke.load_tokenizer(transformers), smoke.load_model(torch, transformers)


def load_snapshot(torch, transformers):
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        CHECKPOINT, use_fast=True, local_files_only=True, trust_remote_code=False,
    )
    model, loading = transformers.AutoModelForSequenceClassification.from_pretrained(
        CHECKPOINT, local_files_only=True, use_safetensors=True, trust_remote_code=False,
        attn_implementation=smoke.ATTENTION, output_loading_info=True,
    )
    if model.config.model_type != "modernbert" or any(loading.values()):
        raise ValueError(f"Снимок RuModernBERT загружен с расхождениями: {loading}")
    return tokenizer, model.to(device="cuda:0", dtype=torch.float32)


def rank_dev_services(torch, transformers, loader, inputs, services):
    tokenizer, model = loader(torch, transformers)
    groups, _ = rubert.encode_rows(tokenizer, inputs)
    ranks, service_groups = rubert.rank_model(torch, tokenizer, model, services)
    if service_groups != {row["chat_id"]: groups[row["chat_id"]] for row in services}:
        raise ValueError("Кандидаты Services расходятся при отдельном ранжировании")
    return ranks, groups


def ranking_counts(rows, ranks, threshold, exact_after):
    correct = [ranks[row["chat_id"]][1] for row in rows
               if row["target"] != NONE and ranks[row["chat_id"]][0] == row["target"]]
    cut = sum(probability < threshold for probability in correct)
    if len(correct) - cut != exact_after:
        raise ValueError("Число точных первых мест после порога расходится с C")
    return {"first": len(correct), "cut": cut, "threshold": threshold}


def exact_transitions(rows, baseline, current):
    changes = {"gained": [], "lost": []}
    for row in rows:
        key, target = row["chat_id"], row["target"]
        old, new = baseline[key], current[key]
        if target != NONE and (old == target) != (new == target):
            change = "gained" if new == target else "lost"
            changes[change].append({"chat_id": key, "target": target, "before": old, "after": new})
    return changes


def evaluate_dev(torch, transformers, dev, threshold):
    ids = {row["chat_id"] for row in dev}
    services = [row for row in dev if row["vertical"] == SERVICES]
    service_ids = {row["chat_id"] for row in services}
    if (len(dev), len(ids), len(service_ids)) != (3973, 3973, 870):
        raise ValueError("Ожидаются 3973 уникальных ID dev, из них 870 в Services")
    verify_hashes({six.PREDICTIONS: SIX_DEV_SHA256, SELECTOR: SOURCE_HASHES[SELECTOR],
                   ROUTED: ROUTED_SHA256})
    reference = read_predictions(six.PREDICTIONS)
    selected = read_predictions(SELECTOR)
    routed = read_predictions(ROUTED)
    reference_prices = prices_by_id(reference, ids)
    selected_prices = prices_by_id(selected, ids)
    routed_prices = prices_by_id(routed, ids)
    before = evaluate(dev, routed)
    if (round(before["macro_f1"], 6) != 0.792390
            or any(routed_prices[key] != selected_prices[key] for key in service_ids)):
        raise ValueError("Локальная комбинация или её ответы Services расходятся с контролем")

    inputs, inputs_services = input_rows(dev), input_rows(services)
    control_threshold = rubert.calibrated_threshold(checkpoint=six.CHECKPOINT, receipt_path=six.RECEIPT)
    if control_threshold != six.VAL_THRESHOLD:
        raise ValueError("Порог RuBERT-tiny2 не совпал с 0,10")
    six_ranks, six_groups = rank_dev_services(torch, transformers, six.load_local_snapshot,
                                             inputs, inputs_services)
    replay = prices_by_id(predictions_at(six_ranks, control_threshold), service_ids)
    if any(replay[key] != reference_prices[key] for key in service_ids):
        raise ValueError("RuBERT-tiny2 не воспроизвёл сохранённые ответы Services")
    ranks, groups = rank_dev_services(torch, transformers, load_snapshot, inputs, inputs_services)
    if groups.keys() != ids or groups != six_groups:
        raise ValueError("Списки кандидатов RuModernBERT и RuBERT-tiny2 расходятся на dev")
    positive = [row for row in services if row["target"] != NONE]
    available = sum(any(candidate.fragment == row["target"] for candidate in groups[row["chat_id"]])
                    for row in positive)
    print(f"Списки кандидатов совпали по {len(groups)} chat_id. В Services точный кандидат "
          f"есть в {available} из {len(positive)} положительных диалогов.")

    replacements = prices_by_id(predictions_at(ranks, threshold), service_ids)
    after = score_from_csv(PREDICTIONS, dev, combine(dev, routed_prices, replacements))
    current = prices_by_id(read_predictions(PREDICTIONS), ids)
    unchanged = sum(current[key] == routed_prices[key] for key in ids - service_ids)
    if unchanged != 3103:
        raise ValueError(f"Вне Services совпало {unchanged} ответов из 3103")
    six_counts = evaluate(dev, reference)["by_vertical"][SERVICES]
    selector_counts = evaluate(dev, selected)["by_vertical"][SERVICES]
    new_counts = after["by_vertical"][SERVICES]
    ranking = {
        "rubert_tiny2": ranking_counts(services, six_ranks, control_threshold, six_counts["C"]),
        "rumodernbert": ranking_counts(services, ranks, threshold, new_counts["C"]),
    }
    if any(row["first"] > available for row in ranking.values()):
        raise ValueError("Точных первых мест больше, чем доступных точных кандидатов")

    model_stats = {"rubert_tiny2": (six_counts, reference_prices),
                   "selector": (selector_counts, selected_prices),
                   "rumodernbert": (new_counts, current)}
    stats = {name: {**counts, "false_prices": sum(
        row["target"] == NONE and prices[row["chat_id"]] != NONE for row in services
    )} for name, (counts, prices) in model_stats.items()}
    comparison = {name: exact_transitions(services, prices, current)
                  for name, prices in (("rubert_tiny2", reference_prices), ("selector", selected_prices))}
    names = {"rubert_tiny2": "RuBERT-tiny2 (6 эпох)", "selector": "Селектор",
             "rumodernbert": "RuModernBERT-base"}
    print_table(("Services", "P", "T", "C", "F1", "Цены при NONE", "Точные первые", "Отсечено"), [
        (names[name], values["P"], values["T"], values["C"], f"{values['f1']:.6f}",
         values["false_prices"], ranking.get(name, {}).get("first", "—"),
         ranking.get(name, {}).get("cut", "—")) for name, values in stats.items()
    ])
    print_table(("Контроль Services", "Приобретено точных", "Потеряно точных"), [
        (names[name], len(changes["gained"]), len(changes["lost"]))
        for name, changes in comparison.items()
    ])
    print_metrics("Dev, исходная локальная комбинация", before)
    print_metrics("Dev, RuModernBERT только в Services", after)
    delta = after["macro_f1"] - before["macro_f1"]
    print(f"Δ макро-F1 {delta:+.9f}. Вне Services совпали {unchanged} ответов.")
    return {"control": before, "candidate": after, "delta_macro_f1": delta,
            "outside_services_exact_matches": unchanged, "candidate_lists_checked": len(groups),
            "services": {"positive_dialogues": len(positive), "exact_candidate_available": available,
                         "ranking": ranking, "metrics": stats, "comparisons": comparison}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "calibrate", "dev"))
    stage = parser.parse_args().stage
    start = perf_counter()
    order = reference_order()
    if stage == "fit" and not CHECKPOINT.exists():
        fit, _ = smoke.read_fit_splits()
        torch, transformers = rubert.gpu_runtime()
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("w", encoding="utf-8") as log:
            rubert.fit(torch, transformers, fit, epoch_log=log, epochs=six.EPOCHS,
                       checkpoint=CHECKPOINT, reference_order=order, load_initial_model=load_initial,
                       config=CONFIG)
        verify_snapshot(order)
        return

    verify_snapshot(order)
    if stage == "fit":
        print(f"Сохранённый снимок проверен в {CHECKPOINT}.")
        return
    if stage == "calibrate" and not RECEIPT.exists():
        _, calibration = smoke.read_fit_splits()
        torch, transformers = rubert.gpu_runtime()
        tokenizer, model = load_snapshot(torch, transformers)
        rubert.calibrate(torch, tokenizer, model, calibration, checkpoint=CHECKPOINT, receipt_path=RECEIPT)
        print(f"Порог сохранён в {RECEIPT}. Время {perf_counter() - start:.3f} с.")
        return

    threshold = rubert.calibrated_threshold(checkpoint=CHECKPOINT, receipt_path=RECEIPT)
    print(f"Сверен сохранённый порог {threshold:.2f} из {RECEIPT}.", flush=True)
    if stage == "calibrate":
        return
    verify_hashes({rubert.TRAIN: TRAIN_SHA256, DEV_IDS: four.FIXED_FILES[DEV_IDS]})
    dev = read_dev(DEV_IDS, read_dialogues(rubert.TRAIN, labeled=True))
    torch, transformers = rubert.gpu_runtime()
    report = evaluate_dev(torch, transformers, dev, threshold)
    report.update({"threshold": threshold, "calibration_sha256": sha256(RECEIPT),
                   "checkpoint_sha256": sha256(CHECKPOINT / "model.safetensors"),
                   "predictions_sha256": sha256(PREDICTIONS), "seconds": perf_counter() - start})
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Прогнозы в {PREDICTIONS}, отчёт с переходами по chat_id в {REPORT}. "
          f"Время {report['seconds']:.3f} с.")


if __name__ == "__main__":
    main()
