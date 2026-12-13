"""Сравнить энкодеры прямого извлечения и зафиксировать маршрутизацию до dev."""

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from src import experiment_joint_price_ranks as joint
from src import experiment_rubert_span as old
from src import experiment_rumodernbert_base as modern
from src import experiment_source_selector as selector
from src.audit import print_table
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions
from src.dev_split import read_dev
from src.experiment import print_metrics, score_from_csv
from src.experiment_context import choose_threshold, predictions_at, report_changes
from src.experiment_previous_message_by_vertical import load_models, prices_by_id
from src.experiment_source_selector_routing import SELECTOR_VERTICALS
from src.experiment_val import input_rows
from src.make_submission import sha256
from src.metrics import evaluate
from src.rubert_span_inputs import SpanEncoder, decode_window, span_probability, training_positions


rubert = old.rubert
CHECKPOINT = Path("weights/rumodernbert_span_v1")
LOG = Path("runs/rumodernbert_span_v1/train.log")
SMOKE = rubert.OUTPUT / "rumodernbert_span_smoke.json"
CONTROL = rubert.OUTPUT / "span_calibration_controls_oof.json"
RECEIPT = rubert.OUTPUT / "rumodernbert_span_calibration.json"
PREDICTIONS = rubert.OUTPUT / "dev_rumodernbert_span_routed.csv"
REPORT = rubert.OUTPUT / "rumodernbert_span_dev.json"
CONFIG = {**old.CONFIG, "model": modern.smoke.MODEL, "revision": modern.smoke.REVISION,
          "attention": modern.smoke.ATTENTION, "trim_offsets": True}
NEW_TOKENIZER_HASH = "c166ae391d765915521dce27bf940cc9c7bff5050260f652f9327a7df1b9cd56"
OLD_AUDIT_HASH = "924e934dcf5d695b2df6e755fd6977b8f22c266beccdc33843c637fb023671e1"
SELECTOR_HASH = "e1a1a37141899f3ec77c67b83d6a0f3fe1af00f53c7c9ae60cce72c43bd474de"


def write_json(path, value):
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as file:
        pending = Path(file.name)
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")
    pending.replace(path)


def load_modern(torch, transformers, path=None):
    source = modern.smoke.MODEL if path is None else path
    location = {"revision": modern.smoke.REVISION} if path is None else {"local_files_only": True}
    model, loading = transformers.AutoModelForQuestionAnswering.from_pretrained(
        source, **location, num_labels=2, use_safetensors=True, trust_remote_code=False,
        attn_implementation=modern.smoke.ATTENTION, output_loading_info=True,
    )
    missing = [key for key in loading["missing_keys"]
               if path is not None or not key.startswith(("head.", "classifier."))]
    if (model.config.model_type != "modernbert" or missing
            or (path is not None and loading.get("unexpected_keys"))
            or loading.get("mismatched_keys") or loading.get("error_msgs")):
        raise ValueError(f"Снимок RuModernBERT QA загружен с расхождениями: {loading}")
    return model.to(device="cuda:0", dtype=torch.float32)


def verify_none(encoder):
    row = {"vertical": "Services", "target": NONE, "payload": [
        {"side": True, "text": "Цена 8000"},
        {"side": False, "text": "Сколько стоит?"},
    ]}
    window, = encoder.windows(row)
    starts = [0.0] * len(window.ids)
    starts[0] = 100.0
    candidate = span_probability(decode_window(row, window, starts, starts))
    if predictions_at({"none": candidate}, min(rubert.THRESHOLDS))[0]["target_price"] != NONE:
        raise ValueError("Отрицательный пример не восстанавливает NONE")


def verify_fit_fragment(encoder, fit):
    for row in fit:
        if row["target"] == NONE:
            continue
        occurrence = old.unique_occurrence(row)
        if occurrence is None:
            continue
        windows = list(encoder.windows(row))
        matches, _ = training_positions(windows, occurrence)
        if matches:
            ids, start, end = matches[0]
            window = next(w for w in windows if w.ids is ids)
            starts, ends = [0.0] * len(ids), [0.0] * len(ids)
            starts[start] = ends[end] = 100.0
            decoded = decode_window(row, window, starts, ends)
            if decoded is None or decoded[0] != row["target"]:
                raise ValueError("Исходный эталон реального окна не восстановился")
            return
    raise ValueError("Ожидается хотя бы одно положительное окно fit")


def audit_tokenizers(transformers, fit):
    old_tokenizer = old.load_tokenizer(transformers)
    old.verify_decoding(old_tokenizer)
    _, reference = old.fit_examples(SpanEncoder(old_tokenizer), fit)
    recorded = json.loads(old.AUDIT.read_bytes())
    if any(recorded[key] != value for key, value in reference.items()):
        raise ValueError("Число окон tiny2 или потери фрагментов расходятся с аудитом")

    modern.verify_hashes({modern.CHECKPOINT / "tokenizer.json": NEW_TOKENIZER_HASH})
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        modern.CHECKPOINT, use_fast=True, local_files_only=True,
    )
    old.verify_decoding(tokenizer, trim_offsets=True)
    encoder = SpanEncoder(tokenizer, trim_offsets=True)
    verify_none(encoder)
    examples, audit = old.fit_examples(encoder, fit)
    verify_fit_fragment(encoder, fit)
    rows = []
    for name, stats in (("tiny2", reference), ("RuModernBERT", audit)):
        c = stats["total"]
        rows.append((name, stats["training_examples"], c["positive_windows"], c["none_windows"],
                     c["audited_positive"], c["audited_positive"] - c["positive_dialogues"],
                     c.get("no_complete_window", 0)))
    print_table(("Энкодер", "Окон всего", "С ценой", "NONE", "Размечаемых фрагментов",
                 "Потеряно всего", "Нет полного окна"), rows)
    return tokenizer, examples, {"tiny2": reference, "modernbert": audit}


def gpu_smoke(torch, transformers, tokenizer, examples):
    model = load_modern(torch, transformers)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=rubert.LEARNING_RATE,
                                  weight_decay=rubert.WEIGHT_DECAY)
    positive = max((x for x in examples if x[1] != 0), key=lambda x: len(x[0]))
    negative = max((x for x in examples if x[1] == 0), key=lambda x: len(x[0]))
    remaining = (x for x in examples if x is not positive and x is not negative)
    batch = [positive, negative, *(next(remaining) for _ in range(rubert.BATCH_SIZE - 2))]
    initial = model.classifier.weight.detach().clone()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    loss = old.train_step(torch, tokenizer, model, optimizer, batch)
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    if torch.equal(initial, model.classifier.weight.detach()):
        raise ValueError("Пробный шаг не обновил веса QA-головы")
    stats = {"loss": loss, "seconds": seconds, "batch_size": len(batch),
             "width": max(len(x[0]) for x in batch),
             "allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
             "reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
             "device": torch.cuda.get_device_name(0),
             "torch": torch.__version__, "transformers": transformers.__version__}
    print(json.dumps(stats, ensure_ascii=False), flush=True)
    return stats


def calibration_controls(torch, transformers, rows):
    old_receipt = selector.realty.read_calibration()
    modern.verify_hashes({selector.CALIBRATION: SELECTOR_HASH})
    identity = {"ids_sha256": sha256(rubert.CALIBRATION_IDS),
                "selector_sha256": sha256(selector.CALIBRATION),
                "old_span_sha256": old_receipt["checkpoint_sha256"],
                "tiny2_receipt_sha256": sha256(modern.six.RECEIPT)}
    ids = {row["chat_id"] for row in rows}
    selector_receipt = json.loads(selector.CALIBRATION.read_bytes())
    if CONTROL.exists():
        saved = json.loads(CONTROL.read_bytes())
        if saved["identity"] != identity:
            raise ValueError("Сохранённые ответы calibration расходятся с контролем")
        span_answers = prices_by_id(saved["old_span"], ids)
        oof = prices_by_id(saved["selector_oof"], ids)
        routed = prices_by_id(saved["routed"], ids)
        if any(routed[row["chat_id"]] != oof[row["chat_id"]]
               for row in rows if row["vertical"] in SELECTOR_VERTICALS):
            raise ValueError("Контроль calibration расходится с внефолдовыми ответами")
    else:
        inputs = input_rows(rows)
        old_tokenizer, old_model = old.load_local_snapshot(torch, transformers)
        old_ranks = old.rank_dialogues(torch, old_tokenizer, old_model, inputs)
        del old_model
        six_tokenizer, six_model = modern.six.load_local_snapshot(torch, transformers)
        six_threshold = rubert.calibrated_threshold(checkpoint=modern.six.CHECKPOINT,
                                                     receipt_path=modern.six.RECEIPT)
        if six_threshold != modern.six.VAL_THRESHOLD:
            raise ValueError("Порог источника tiny2 расходится")
        context, _ = load_models()
        sources = selector.collect_sources(
            inputs, context,
            lambda services: rubert.rank_model(torch, six_tokenizer, six_model, services)[0],
            lambda _: old_ranks,
        )
        oof = joint.out_of_fold_selector(rows, selector.selector_options(inputs, sources))
        span_answers = prices_by_id(predictions_at(old_ranks, old_receipt["threshold"]), ids)
        routed = {row["chat_id"]: (
            oof[row["chat_id"]] if row["vertical"] in SELECTOR_VERTICALS
            else sources["control"][row["chat_id"]][0] if row["vertical"] == "Goods"
            else span_answers[row["chat_id"]]) for row in rows}
    as_predictions = joint.as_predictions
    if evaluate(rows, as_predictions(span_answers))["macro_f1"] != old_receipt["macro_f1"]:
        raise ValueError("Старый span не воспроизвёл сохранённый макро-F1 calibration")
    if evaluate(rows, as_predictions(oof))["macro_f1"] != selector_receipt["oof_macro_f1"]:
        raise ValueError("Внефолдовый селектор не воспроизвёл сохранённый макро-F1")
    if not CONTROL.exists():
        write_json(CONTROL, {"identity": identity, "old_span": as_predictions(span_answers),
                            "selector_oof": as_predictions(oof), "routed": as_predictions(routed)})
    return as_predictions(span_answers), as_predictions(routed)


def evaluate_calibration(torch, tokenizer, model, rows, controls):
    start = perf_counter()
    old_span, routed = controls
    ranks = old.rank_dialogues(torch, tokenizer, model, input_rows(rows), trim_offsets=True)
    macro, threshold = choose_threshold(rows, ranks)
    answers = predictions_at(ranks, threshold)
    candidate = evaluate(rows, answers)
    comparisons = {}
    print_metrics("Calibration, RuModernBERT span", candidate)
    for name, baseline in (("tiny2_span", old_span), ("routed_oof", routed)):
        score = evaluate(rows, baseline)
        print_metrics(f"Calibration, {name}", score)
        comparisons[name] = {"metrics": score, "changes": report_changes(
            rows, baseline, answers, score, candidate
        )}
    assigned = [v for v in VERTICALS if (
        candidate["by_vertical"][v]["f1"]
        > comparisons["routed_oof"]["metrics"]["by_vertical"][v]["f1"]
    )]
    if macro != candidate["macro_f1"]:
        raise ValueError("Метрика при сохранённом пороге расходится")
    return {"threshold": threshold, "grid": rubert.THRESHOLDS, "assigned": assigned,
            "candidate": candidate, "comparisons": comparisons,
            "checkpoint_sha256": sha256(CHECKPOINT / "model.safetensors"),
            "calibration_ids_sha256": sha256(rubert.CALIBRATION_IDS),
            "controls_sha256": sha256(CONTROL), "seconds": perf_counter() - start}


def evaluate_dev(torch, tokenizer, model, receipt):
    start = perf_counter()
    modern.verify_hashes({modern.DEV_IDS: modern.four.FIXED_FILES[modern.DEV_IDS],
                          modern.ROUTED: modern.ROUTED_SHA256})
    dev = read_dev(modern.DEV_IDS, read_dialogues(rubert.TRAIN, labeled=True))
    ids = {row["chat_id"] for row in dev}
    if (len(dev), len(ids)) != (3973, 3973):
        raise ValueError("Ожидаются 3973 уникальных диалога dev")
    baseline = read_predictions(modern.ROUTED)
    by_id = prices_by_id(baseline, ids)
    before = evaluate(dev, baseline)
    if round(before["macro_f1"], 9) != 0.792390335:
        raise ValueError("Макро-F1 контроля dev расходится")
    selected = [row for row in dev if row["vertical"] in receipt["assigned"]]
    ranks = old.rank_dialogues(torch, tokenizer, model, input_rows(selected), trim_offsets=True)
    replacements = prices_by_id(predictions_at(ranks, receipt["threshold"]),
                                {row["chat_id"] for row in selected})
    answers = joint.as_predictions(by_id | replacements)
    after = score_from_csv(PREDICTIONS, dev, answers)
    current = prices_by_id(read_predictions(PREDICTIONS), ids)
    if any(current[key] != by_id[key] for key in ids - replacements.keys()):
        raise ValueError("Ответы вне зафиксированных вертикалей изменились")
    missing, recovered = Counter(), Counter()
    for row in dev:
        target = row["target"]
        if target != NONE and not any(
            c.fragment == target for c in rubert.find_dotted_candidates(row["payload"])
        ):
            v = row["vertical"]
            missing[v] += 1
            recovered[v] += replacements.get(row["chat_id"]) == target
    print_metrics("Dev, контроль", before)
    print_metrics("Dev, зафиксированная комбинация", after)
    changes = report_changes(dev, baseline, answers, before, after)
    coverage = {v: {"missing": missing[v], "exact_new_span": recovered[v],
                    "span_applied": v in receipt["assigned"]} for v in VERTICALS}
    print_table(("Вертикаль", "Эталона нет у генератора", "Точных у нового span"), [
        (v, missing[v], recovered[v] if v in receipt["assigned"] else "—") for v in VERTICALS
    ])
    delta = after["macro_f1"] - before["macro_f1"]
    print(f"Δ макро-F1 {delta:+.9f}.")
    write_json(REPORT, {"control": before, "candidate": after, "changes": changes,
                        "outside_generator": coverage, "delta_macro_f1": delta,
                        "calibration_sha256": sha256(RECEIPT),
                        "predictions_sha256": sha256(PREDICTIONS),
                        "seconds": perf_counter() - start})


def run(stage):
    modern.verify_hashes({old.AUDIT: OLD_AUDIT_HASH})
    fit, calibration = modern.smoke.read_fit_splits()
    recorded = json.loads(old.AUDIT.read_bytes())
    print(f"Контроль tiny2: {recorded['training_examples']} окон, "
          f"{recorded['total']['audited_positive'] - recorded['total']['positive_dialogues']} потерянный фрагмент.")
    if stage == "preflight":
        print(f"Проверены {len(fit)} fit и {len(calibration)} calibration.")
        return

    torch, transformers = rubert.gpu_runtime()
    if not CHECKPOINT.exists():
        tokenizer, examples, audit = audit_tokenizers(transformers, fit)
        smoke = gpu_smoke(torch, transformers, tokenizer, examples)
        write_json(SMOKE, {"config": CONFIG, "audit": audit, "smoke": smoke})
        if stage == "smoke":
            return
        controls = calibration_controls(torch, transformers, calibration)
        torch.cuda.empty_cache()
        torch.manual_seed(rubert.SEED)
        preparation = {"config": CONFIG, "audit": audit, "smoke_sha256": sha256(SMOKE),
                       "train_sha256": sha256(rubert.TRAIN), "tokenizer_sha256": NEW_TOKENIZER_HASH}
        old.train_model(torch, transformers, tokenizer, examples, preparation,
                        checkpoint=CHECKPOINT, log_path=LOG, load_model=load_modern)
    elif stage == "smoke":
        raise FileExistsError(CHECKPOINT)
    else:
        controls = None

    tokenizer = transformers.AutoTokenizer.from_pretrained(CHECKPOINT, use_fast=True, local_files_only=True)
    saved = json.loads((CHECKPOINT / "run.json").read_bytes())
    if (saved["config"] != CONFIG or len(saved["epoch_stats"]) != old.EPOCHS
            or saved["smoke_sha256"] != sha256(SMOKE)
            or saved["train_sha256"] != sha256(rubert.TRAIN)):
        raise ValueError("Сохранённый fit расходится с протоколом")
    if not RECEIPT.exists():
        if controls is None:
            controls = calibration_controls(torch, transformers, calibration)
        model = load_modern(torch, transformers, CHECKPOINT)
        write_json(RECEIPT, evaluate_calibration(torch, tokenizer, model, calibration, controls))
    else:
        model = None
    receipt = json.loads(RECEIPT.read_bytes())
    expected = [v for v in VERTICALS if receipt["candidate"]["by_vertical"][v]["f1"] >
                receipt["comparisons"]["routed_oof"]["metrics"]["by_vertical"][v]["f1"]]
    if (receipt["assigned"] != expected or receipt["threshold"] not in rubert.THRESHOLDS
            or receipt["checkpoint_sha256"] != sha256(CHECKPOINT / "model.safetensors")
            or receipt["calibration_ids_sha256"] != sha256(rubert.CALIBRATION_IDS)
            or receipt["controls_sha256"] != sha256(CONTROL)):
        raise ValueError("Назначение или порог расходятся с сохранённой calibration")
    print(f"Зафиксировано до dev: порог {receipt['threshold']:.2f}, вертикали {receipt['assigned']}.",
          flush=True)
    if receipt["assigned"] and not REPORT.exists():
        if model is None:
            model = load_modern(torch, transformers, CHECKPOINT)
        evaluate_dev(torch, tokenizer, model, receipt)
    elif not receipt["assigned"]:
        print("Эксперимент закрыт на calibration.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "smoke", "run"))
    run(parser.parse_args().stage)
