"""Один контрольный прогон закреплённого RuModernBERT span на официальном val."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
import re
from time import perf_counter

from src import experiment_rumodernbert_span as span
from src.audit import print_table
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions, signature
from src.dev_split import check_split, read_dev
from src.experiment import score_from_csv
from src.experiment_context import predictions_at
from src.experiment_previous_message_by_vertical import prices_by_id
from src.experiment_val import input_rows
from src.make_submission import sha256
from src.metrics import evaluate


rubert = span.rubert
modern = span.modern
OUTPUT = rubert.OUTPUT
VAL_CONTROL = OUTPUT / "val_source_selector_routed.csv"
VAL_CONTROL_SHA256 = "d753cc43a2d7200c924dc242b9ec0bce284b8565ed33d3af716d38c70e00a5dd"
VAL_PREDICTIONS = OUTPUT / "val_rumodernbert_span.csv"
FROZEN = OUTPUT / "rumodernbert_span_val_frozen.json"
REPORT = OUTPUT / "rumodernbert_span_val.json"
JOURNAL = Path("EXPERIMENTS.md")
THRESHOLD = 0.05
BOOTSTRAP_REPEATS = 10000
BOOTSTRAP_SEED = 43
CONTROL_VAL_MACRO = 0.798629572278
FIFTH_ATTEMPT_FLOOR = 0.85
SOURCE_FILES = {
    span.CHECKPOINT / "model.safetensors":
        "51f6806c25ddb1cf3ff1b4a2a124feab1efbba91cc594562051118c5961efd76",
    span.CHECKPOINT / "tokenizer.json": span.NEW_TOKENIZER_HASH,
    span.CHECKPOINT / "tokenizer_config.json":
        "0842827613e707d22a171d841710e69b4d19f045f4f4039b4c11b0af39889516",
    span.CHECKPOINT / "config.json":
        "0fa920dcd37d86ee3c46af86e88eea15fb73f7263c2e2ffb7aacdc1de2490550",
    span.CHECKPOINT / "run.json":
        "21b0e40245cf6d50c697506f19f8e8f24e8cc2a49713312ae7299a95e37f13ae",
    span.SMOKE: "89023cdd53f1c0fcda2aa6308a3255d96a513f29242026da73a68bc3dca480e8",
    span.RECEIPT: "dd027725e08262e80203241d09e8d793ad19367d991ff8b7d3263d1efa23b3e7",
    span.REPORT: "3b4ac7b712555483948d134b6621b090c39e2ce4d4b44d6f211fe77c197569c5",
    span.PREDICTIONS: "0f138a2af64604ec0c558eeb2d3d485d3f6ff7e6b8f3e13df6891a801edd5a22",
    modern.ROUTED: modern.ROUTED_SHA256,
    rubert.TRAIN: modern.TRAIN_SHA256,
    rubert.BASE_SNAPSHOT: modern.four.FIXED_FILES[rubert.BASE_SNAPSHOT],
    rubert.SPLIT / "rest_ids.csv": modern.four.FIXED_FILES[rubert.SPLIT / "rest_ids.csv"],
    modern.DEV_IDS: modern.four.FIXED_FILES[modern.DEV_IDS],
    rubert.CALIBRATION_IDS: modern.four.FIXED_FILES[rubert.CALIBRATION_IDS],
    Path("src/rubert_span_inputs.py"):
        "a39fd811c70e848ca5eb770d4acdfc5adc0602a3c4a4c0cb5c8970acd0c1b731",
}
VAL_FILES = {rubert.VAL: modern.six.VAL_SHA256, VAL_CONTROL: VAL_CONTROL_SHA256}
CURRENCY = re.compile(r"₽|руб(?:\.|л\w*)?|р\.?(?!\w)", re.I)


def as_predictions(prices):
    return [{"chat_id": key, "target_price": value} for key, value in prices.items()]


def freeze():
    modern.verify_hashes(SOURCE_FILES)
    receipt = json.loads(span.RECEIPT.read_bytes())
    run = json.loads((span.CHECKPOINT / "run.json").read_bytes())
    dev = json.loads(span.REPORT.read_bytes())
    if (run["config"] != span.CONFIG or run["train_sha256"] != modern.TRAIN_SHA256
            or run["tokenizer_sha256"] != span.NEW_TOKENIZER_HASH
            or run["smoke_sha256"] != sha256(span.SMOKE)
            or receipt["threshold"] != THRESHOLD or tuple(receipt["assigned"]) != VERTICALS
            or receipt["checkpoint_sha256"] != sha256(span.CHECKPOINT / "model.safetensors")
            or receipt["calibration_ids_sha256"] != sha256(rubert.CALIBRATION_IDS)
            or dev["calibration_sha256"] != sha256(span.RECEIPT)
            or dev["predictions_sha256"] != sha256(span.PREDICTIONS)):
        raise ValueError("Снимок, порог или исходная конфигурация dev расходятся")
    frozen = {"config": span.CONFIG, "threshold": THRESHOLD, "verticals": list(VERTICALS),
              "bootstrap": {"repeats": BOOTSTRAP_REPEATS, "seed": BOOTSTRAP_SEED,
                            "ci": 0.95, "method": "paired_stratified_percentile"},
              "fifth_stepik_floor": FIFTH_ATTEMPT_FLOOR,
              "val_control_macro_f1": CONTROL_VAL_MACRO,
              "expected_sha256": {p.as_posix(): h for p, h in (SOURCE_FILES | VAL_FILES).items()}}
    if FROZEN.exists():
        if json.loads(FROZEN.read_bytes()) != frozen:
            raise ValueError("Уже зафиксирована другая конфигурация")
    else:
        span.write_json(FROZEN, frozen)
    return frozen


def check_extraction(rows, prices):
    violations = []
    features = Counter(dict.fromkeys(("issued", "uppercase", "internal_whitespace",
                                     "decimal_comma", "decimal_dot", "currency"), 0))
    for row in rows:
        key = row["chat_id"]
        price = prices[key]
        if price == NONE:
            continue
        if not any(price in msg["text"] for msg in row["payload"] if not msg["side"]):
            violations.append(key)
        features["issued"] += 1
        features["uppercase"] += any(char.isupper() for char in price)
        features["internal_whitespace"] += any(char.isspace() for char in price[1:-1])
        features["decimal_comma"] += bool(re.search(r"\d,\d", price))
        features["decimal_dot"] += bool(re.search(r"\d\.\d", price))
        features["currency"] += bool(CURRENCY.search(price))
    return {"features": dict(features), "violations": violations}


def infer(torch, tokenizer, model, rows, label):
    inputs = input_rows(rows)
    if any(row.keys() != {"chat_id", "vertical", "payload"} for row in inputs):
        raise ValueError("Поля инференса расходятся с разрешённой схемой")
    ranks = span.old.rank_dialogues(torch, tokenizer, model, inputs, trim_offsets=True,
                                   progress_label=label)
    return predictions_at(ranks, THRESHOLD)


def measures(rows, before, after):
    keys = {row["chat_id"] for row in rows}
    pairs = [prices_by_id(answers, keys) for answers in (before, after)]
    metrics = [evaluate(rows, answers) for answers in (before, after)]
    transitions = {}
    strata = {}
    for v in VERTICALS:
        group = [row for row in rows if row["vertical"] == v]
        counts = [Counter(dict.fromkeys(("false_price", "missed", "wrong_price"), 0))
                  for _ in pairs]
        strata[v] = Counter()
        changes = {"gained": [], "lost": []}
        for row in group:
            key, target = row["chat_id"], row["target"]
            old, new = (prices[key] for prices in pairs)
            positive = target != NONE
            old_exact, new_exact = positive and old == target, positive and new == target
            strata[v][(positive, old != NONE, new != NONE, old_exact, new_exact)] += 1
            if old_exact != new_exact:
                changes["gained" if new_exact else "lost"].append(key)
            for price, counter in zip((old, new), counts, strict=True):
                if not positive:
                    counter["false_price"] += price != NONE
                elif price == NONE:
                    counter["missed"] += 1
                else:
                    counter["wrong_price"] += price != target
        transitions[v] = changes
        for counter, score in zip(counts, metrics, strict=True):
            r = score["by_vertical"][v]
            p, t, c = (r[field] for field in "PTC")
            if (p - c != counter["false_price"] + counter["wrong_price"]
                    or t - c != counter["missed"] + counter["wrong_price"]):
                raise ValueError(f"Декомпозиция ошибок расходится: {v}")
            r.update(precision=c / p if p else None, recall=c / t if t else None, **counter)
        c0, c1 = (m["by_vertical"][v]["C"] for m in metrics)
        if c1 - c0 != len(changes["gained"]) - len(changes["lost"]):
            raise ValueError(f"Переходы по chat_id расходятся: {v}")
    return metrics, transitions, strata


def percentile(values, probability):
    data = sorted(values)
    position = (len(data) - 1) * probability
    left = int(position)
    right = min(left + 1, len(data) - 1)
    return data[left] + (data[right] - data[left]) * (position - left)


def bootstrap(strata, repeats=BOOTSTRAP_REPEATS, seed=BOOTSTRAP_SEED):
    random = Random(seed)
    samples = {v: [] for v in VERTICALS}
    macro = []
    populations = {v: (list(strata[v]), list(strata[v].values()), sum(strata[v].values()))
                   for v in VERTICALS}
    for _ in range(repeats):
        differences = []
        for v, (outcomes, weights, size) in populations.items():
            draws = Counter(random.choices(outcomes, weights=weights, k=size))
            t = p0 = p1 = c0 = c1 = 0
            for (positive, old, new, exact_old, exact_new), count in draws.items():
                t += positive * count
                p0 += old * count
                p1 += new * count
                c0 += exact_old * count
                c1 += exact_new * count
            f0 = 2 * c0 / (p0 + t) if p0 + t else 0
            f1 = 2 * c1 / (p1 + t) if p1 + t else 0
            differences.append(f1 - f0)
            samples[v].append(f1 - f0)
        macro.append(sum(differences) / len(VERTICALS))
    return {name: [percentile(values, q) for q in (0.025, 0.975)]
            for name, values in {"macro_f1": macro, **samples}.items()}


def print_results(control, candidate, transitions, intervals):
    metrics = []
    for v in VERTICALS:
        for label, scores in (("Контроль", control), ("RuModernBERT", candidate)):
            r = scores["by_vertical"][v]
            metrics.append((v, label, r["P"], r["T"], r["C"], f"{r['precision']:.6f}",
                            f"{r['recall']:.6f}", f"{r['f1']:.6f}", r["false_price"],
                            r["missed"], r["wrong_price"]))
    print_table(("Вертикаль", "Модель", "P", "T", "C", "Precision", "Recall", "F1",
                 "Цены при NONE", "Пропуски", "Неверные строки"), metrics)
    estimates = {v: candidate["by_vertical"][v]["f1"] - control["by_vertical"][v]["f1"]
                 for v in VERTICALS}
    estimates["macro_f1"] = candidate["macro_f1"] - control["macro_f1"]
    print_table(("Срез", "Приобретено", "Потеряно", "Δ F1", "95% интервал"), [
        (v, len(transitions[v]["gained"]) if v in transitions else "—",
         len(transitions[v]["lost"]) if v in transitions else "—",
         f"{estimates[v]:+.9f}", f"[{low:+.9f}, {high:+.9f}]")
        for v, (low, high) in intervals.items()
    ])


def record_results(report):
    control, candidate = report["control"], report["candidate"]
    intervals, transitions = report["delta_f1_ci_95"], report["transitions"]
    lines = ["", "**Результат контрольного Windows-прогона.**", "",
             f"Посимвольно воспроизведены **{report['dev_matches']}** ответов dev.",
             f"Макро-F1 **{control['macro_f1']:.12f} → {candidate['macro_f1']:.12f}**, "
             f"Δ **{report['delta_macro_f1']:+.12f}**.",
             f"95%-интервал Δ макро-F1 **[{intervals['macro_f1'][0]:+.9f}, "
             f"{intervals['macro_f1'][1]:+.9f}]**.",
             f"Условие рассмотрения пятой попытки Stepik — "
             f"**{'выполнено' if report['fifth_stepik_eligible'] else 'не выполнено'}**.", "",
             "| Вертикаль | Модель | P/T/C | Precision | Recall | F1 | Цены при NONE | "
             "Пропуски | Неверные строки |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for v in VERTICALS:
        for name, result in (("Контроль", control), ("RuModernBERT", candidate)):
            r = result["by_vertical"][v]
            lines.append(f"| {v} | {name} | {r['P']}/{r['T']}/{r['C']} | "
                         f"{r['precision']:.6f} | {r['recall']:.6f} | {r['f1']:.6f} | "
                         f"{r['false_price']} | {r['missed']} | {r['wrong_price']} |")
    lines += ["", "| Вертикаль | Приобретено | Потеряно | 95%-интервал Δ F1 |",
              "|---|---:|---:|---:|"]
    for v in VERTICALS:
        low, high = intervals[v]
        lines.append(f"| {v} | {len(transitions[v]['gained'])} | "
                     f"{len(transitions[v]['lost'])} | [{low:+.9f}, {high:+.9f}] |")
    lines += ["", f"Время команды **{report['seconds']:.3f} с**."]
    for name, check in report["extraction"].items():
        features = check["features"]
        lines.append(f"Проверка подстрок `{name}` — {features['issued']} выдач, "
                     f"{len(check['violations'])} расхождений. "
                     f"Регистр, внутренние пробелы, разделители и валюта "
                     f"сверены посимвольно в репликах покупателя.")
    lines += ["", "| Артефакт | SHA-256 |", "|---|---|"]
    for path in (FROZEN, VAL_PREDICTIONS, REPORT):
        lines.append(f"| `{path.as_posix()}` | `{sha256(path)}` |")
    lines += ["", "Эксперимент завершён на официальном val.", ""]
    with JOURNAL.open("a", encoding="utf-8", newline="") as file:
        file.write("\n".join(lines))


def load_dev():
    fit, calibration = modern.smoke.read_fit_splits()
    train = read_dialogues(rubert.TRAIN, labeled=True)
    dev = read_dev(modern.DEV_IDS, train)
    if (len(fit), len(calibration), len(dev)) != (12712, 3175, 3973):
        raise ValueError("Размеры исходных разбиений расходятся")
    check_split(fit, calibration, set(), set())
    check_split(fit + calibration, dev, set(), set())
    ids = {row["chat_id"] for row in dev}
    reference = prices_by_id(read_predictions(span.PREDICTIONS), ids)
    baseline = prices_by_id(read_predictions(modern.ROUTED), ids)
    if (round(evaluate(dev, as_predictions(reference))["macro_f1"], 9) != 0.845284296
            or round(evaluate(dev, as_predictions(baseline))["macro_f1"], 9) != 0.792390335):
        raise ValueError("Сохранённые ответы dev расходятся с протоколом")
    if check_extraction(dev, reference)["violations"]:
        raise ValueError("Сохранённые прогнозы RuModernBERT dev не прошли проверку исходных строк")
    return fit + calibration, dev, reference


def run(stage):
    start = perf_counter()
    freeze()
    rest, dev, reference = load_dev()
    print("Снимок, конфигурация и сохранённые ответы dev сверены.", flush=True)
    if stage == "preflight":
        return
    if VAL_PREDICTIONS.exists() or REPORT.exists():
        raise FileExistsError("Уже есть артефакты контрольного прогона val")
    torch, transformers = rubert.gpu_runtime()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        span.CHECKPOINT, use_fast=True, local_files_only=True,
    )
    model = span.load_modern(torch, transformers, span.CHECKPOINT)
    replay = prices_by_id(infer(torch, tokenizer, model, dev, "Повтор dev"), set(reference))
    mismatches = [key for key, price in reference.items() if replay[key] != price]
    if mismatches:
        raise ValueError(f"Dev не воспроизвёлся для {len(mismatches)} ID, первые {mismatches[:5]}")
    print(f"Посимвольно воспроизведены {len(replay)} ответов dev.", flush=True)

    modern.verify_hashes(VAL_FILES)
    val = read_dialogues(rubert.VAL, labeled=True)
    ids = {row["chat_id"] for row in val}
    if (len(val), len(ids)) != (3621, 3621):
        raise ValueError("Ожидаются 3621 уникальный диалог официального val")
    check_split(rest, dev, ids, {signature(row) for row in val})
    baseline = read_predictions(VAL_CONTROL)
    before = prices_by_id(baseline, ids)
    if round(evaluate(val, baseline)["macro_f1"], 12) != CONTROL_VAL_MACRO:
        raise ValueError("Макро-F1 сохранённого контроля val расходится")
    candidate = infer(torch, tokenizer, model, val, "Официальный val")
    after = prices_by_id(candidate, ids)
    extraction = {
        "control": check_extraction(val, before),
        "candidate": check_extraction(val, after),
    }
    if any(check["violations"] for check in extraction.values()):
        print(f"Невосстановимые строки: {extraction}", flush=True)
    (control, score), transitions, strata = measures(val, baseline, candidate)
    print(f"Парный bootstrap, {BOOTSTRAP_REPEATS} повторов.", flush=True)
    intervals = bootstrap(strata)
    print_results(control, score, transitions, intervals)
    if score_from_csv(VAL_PREDICTIONS, val, candidate)["macro_f1"] != score["macro_f1"]:
        raise ValueError("Макро-F1 после обратного чтения val CSV расходится")
    delta = score["macro_f1"] - control["macro_f1"]
    passed = score["macro_f1"] > FIFTH_ATTEMPT_FLOOR
    report = {"frozen_sha256": sha256(FROZEN), "dev_matches": len(replay),
              "inference_fields": ["chat_id", "vertical", "payload"],
              "control": control, "candidate": score, "transitions": transitions,
              "delta_macro_f1": delta, "delta_f1_ci_95": intervals, "extraction": extraction,
              "fifth_stepik_eligible": passed, "predictions_sha256": sha256(VAL_PREDICTIONS),
              "runtime": {"device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                          "transformers": transformers.__version__},
              "seconds": perf_counter() - start}
    span.write_json(REPORT, report)
    record_results(report)
    print(f"Макро-F1 {control['macro_f1']:.12f} → {score['macro_f1']:.12f}; Δ {delta:+.12f}.")
    print(f"Условие пятой попытки: {passed}. Проверка строк: {extraction}. Отчёт {REPORT}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "run"))
    run(parser.parse_args().stage)
