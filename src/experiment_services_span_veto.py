"""Проверить отмену цены Services при ответе NONE прямого извлечения."""

import json
from time import perf_counter

from src import experiment_rubert_six_epochs as six
from src import experiment_rubert_span as span
from src import experiment_rubert_span_realty as realty
from src import experiment_rubert_tiny2 as rubert
from src.audit import print_table
from src.data_io import NONE, read_dialogues, read_predictions
from src.dev_split import read_dev
from src.experiment_context import predictions_at
from src.experiment_previous_message_by_vertical import prices_by_id
from src.experiment_rubert_four_epochs import FIXED_FILES
from src.experiment_val import input_rows
from src.make_submission import sha256
from src.metrics import evaluate


OUTPUT = rubert.OUTPUT / "services_span_veto.json"
SIX_CALIBRATION_SHA256 = "4fa8c363dce9795296648790eabd2994258edf1e82db22fa3f491c61ac849190"
SERVICES = "Services"
GROUPS = {"same_price": "Та же цена", "other_price": "Другая цена", "none": "NONE"}
VERDICTS = {"exact": "Точная цена", "wrong_price": "Неверная цена", "false_price": "Цена при NONE"}


def services(rows, expected):
    selected = [row for row in rows if row["vertical"] == SERVICES]
    if len(selected) != expected or len({row["chat_id"] for row in selected}) != expected:
        raise ValueError(f"Ожидалось {expected} уникальных диалогов Services")
    return selected


def price_rows(prices):
    return [{"chat_id": key, "target_price": price} for key, price in prices.items()]


def compare(split, rows, control, direct):
    before = evaluate(rows, price_rows(control))["by_vertical"][SERVICES]
    positive = {key for key, price in control.items() if price != NONE}
    if direct.keys() != positive:
        raise ValueError("Прямые ответы должны покрывать все выданные цены контроля")
    groups = {name: dict.fromkeys(VERDICTS, 0) for name in GROUPS}
    examples = []
    shown = set()
    kept = control.copy()
    for row in rows:
        key, target = row["chat_id"], row["target"]
        if key not in positive:
            continue
        old, new = control[key], direct[key]
        if new == NONE:
            group = "none"
            kept[key] = NONE
        elif new == old:
            group = "same_price"
        else:
            group = "other_price"
        verdict = "false_price" if target == NONE else "exact" if target == old else "wrong_price"
        groups[group][verdict] += 1
        if (group, verdict) not in shown and group != "same_price":
            shown.add((group, verdict))
            examples.append({"group": group, "verdict": verdict, "chat_id": key,
                             "target": target, "control": old, "direct": new})
    after = evaluate(rows, price_rows(kept))["by_vertical"][SERVICES]
    removed = groups["none"]
    errors_removed = removed["wrong_price"] + removed["false_price"]
    if (before["C"] - after["C"] != removed["exact"]
            or before["P"] - after["P"] != sum(removed.values())):
        raise ValueError("Число снятых ответов расходится с P или C")
    print(f"\n{split}, Services, {len(rows)} диалогов")
    print_table(("Прямое извлечение", "Диалоги", *VERDICTS.values()), [
        (GROUPS[group], sum(counts.values()), *counts.values()) for group, counts in groups.items()
    ])
    print_table(("Вариант", "P", "T", "C", "F1"), [
        (label, score["P"], score["T"], score["C"],
         f"{score['f1']:.6f}" if score["f1"] is not None else "не определён")
        for label, score in (("Контроль", before), ("С правилом", after))
    ])
    print(f"Снято точных цен {removed['exact']}, устранено ошибок {errors_removed}.")
    print_table(("chat_id", "Эталон", "Контроль", "Прямое извлечение", "Ответ контроля"), [
        (row["chat_id"], row["target"], row["control"], row["direct"], VERDICTS[row["verdict"]])
        for row in examples
    ])
    return {"control": before, "rule": after, "groups": groups, "exact_removed": removed["exact"],
            "errors_removed": errors_removed, "examples": examples}, kept


def predict_calibration(rows):
    torch, transformers = rubert.gpu_runtime()
    tokenizer, model = six.load_local_snapshot(torch, transformers)
    ranks, _ = rubert.rank_model(torch, tokenizer, model, input_rows(rows))
    control = prices_by_id(predictions_at(ranks, six.VAL_THRESHOLD),
                           {row["chat_id"] for row in rows})
    del model
    tokenizer, model = span.load_local_snapshot(torch, transformers)
    direct = realty.predict_realty(torch, tokenizer, model,
                                   [row for row in rows if control[row["chat_id"]] != NONE])
    return control, direct


def check_dev(train):
    dev_ids = rubert.SPLIT / "dev_ids.csv"
    realty.verify_hashes({dev_ids: FIXED_FILES[dev_ids], six.PREDICTIONS: span.BASELINE_SHA256,
                          span.PREDICTIONS: realty.DEV_SPAN_SHA256})
    dev = read_dev(dev_ids, train)
    rows = services(dev, 870)
    ids = {row["chat_id"] for row in dev}
    saved = prices_by_id(read_predictions(six.PREDICTIONS), ids)
    spans = prices_by_id(read_predictions(span.PREDICTIONS), ids)
    control = {row["chat_id"]: saved[row["chat_id"]] for row in rows}
    direct = {key: spans[key] for key, price in control.items() if price != NONE}
    result, kept = compare("dev", rows, control, direct)
    result["metrics_full_dev"] = {
        "control": evaluate(dev, price_rows(saved)),
        "rule": evaluate(dev, price_rows({**saved, **kept})),
    }
    return result


def run(predict=predict_calibration, runtime="Windows PyTorch CUDA"):
    start = perf_counter()
    realty.verify_hashes({rubert.TRAIN: realty.TRAIN_SHA256, six.RECEIPT: SIX_CALIBRATION_SHA256,
                          span.CHECKPOINT / "tokenizer.json": span.TOKENIZER_SHA256,
                          six.CHECKPOINT / "tokenizer.json": span.TOKENIZER_SHA256})
    receipt = realty.read_calibration()
    control_threshold = rubert.calibrated_threshold(checkpoint=six.CHECKPOINT, receipt_path=six.RECEIPT)
    if control_threshold != six.VAL_THRESHOLD:
        raise ValueError("Порог контроля расходится с зафиксированным 0,10")
    train = read_dialogues(rubert.TRAIN, labeled=True)
    calibration = read_dev(rubert.CALIBRATION_IDS, train)
    if len(calibration) != 3175:
        raise ValueError("Ожидалось 3175 диалогов calibration")
    rows = services(calibration, 695)
    control, direct = predict(rows)
    result, _ = compare("calibration", rows, control, direct)
    report = {"runtime": runtime, "calibration": result, "threshold_control": control_threshold,
              "threshold_direct": realty.THRESHOLD,
              "control_checkpoint_sha256": sha256(six.CHECKPOINT / "model.safetensors"),
              "direct_checkpoint_sha256": receipt["checkpoint_sha256"],
              "calibration_ids_sha256": receipt["calibration_ids_sha256"],
              "train_sha256": realty.TRAIN_SHA256}
    before, after = result["control"]["f1"], result["rule"]["f1"]
    if before is not None and after is not None and after > before:
        report["dev"] = check_dev(train)
    else:
        print("F1 Services на calibration не вырос. Проверка на dev пропущена.")
    report["seconds"] = perf_counter() - start
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Отчёт в {OUTPUT}. Время {report['seconds']:.3f} с.")


if __name__ == "__main__":
    run()
