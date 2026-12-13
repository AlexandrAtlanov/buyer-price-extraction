"""Подготовить локальный кандидат RuModernBERT span для пятой попытки Stepik."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from src import experiment_rubert_six_epochs as fourth
from src import experiment_rumodernbert_span_threshold as calibration
from src import experiment_rumodernbert_span_threshold_val as experiment
from src.audit import print_table
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions, signature
from src.dev_split import check_split
from src.experiment_context import predictions_at
from src.experiment_previous_message_by_vertical import prices_by_id
from src.experiment_val import input_rows
from src.make_rubert_realty_submission import BASELINE, BASELINE_SHA256, TEST, TEST_SHA256
from src.make_submission import sha256, verify_answer, write_answer
from src.make_vertical_submission import compare_submissions
from src.metrics import evaluate


MODULE = "src.make_rumodernbert_span_submission"
FOLDER = Path("submissions/07_rumodernbert_span_0001")
COMPARISON = experiment.val.OUTPUT / "rumodernbert_span_stepik4_comparison.json"
THRESHOLD = experiment.CANDIDATE
VAL_SHA = "35ac78fd7e20779e7ac96a034be0f5f6dbe120a4ae8398b07719f7e76d59dc32"
DEV_SCORES_SHA = "30160b7196297714ae3c6ea645b5648f5c8e8215b2cfab800bfe1b52187b35b8"
FOURTH_VAL_SHA = "a9eaa7d7b12316a2c63abf12dc04fd174a23814bbbc6407bc6939f3f0b2ddf5f"
FOURTH_DEV_SHA = "cb9d6e0504207ec2d38d68f80c9db7ec766ead51bcf94468f885d29e82368d39"
FOURTH_RUN = BASELINE.with_name("run.json")
HASHES = {
    experiment.PREDICTIONS: VAL_SHA,
    experiment.REPORT:
        "adf4c9d2f594f6f2e5cb07f6485aef87bdd48bb47eb7c68feb7ef577907664ea",
    experiment.FROZEN:
        "b701967d19fc428cb9740fbcc6eb981548c5a5fc540878bdc061f2996cff6711",
    calibration.DEV_SCORES: DEV_SCORES_SHA,
    fourth.VAL_PREDICTIONS: FOURTH_VAL_SHA,
    fourth.PREDICTIONS: FOURTH_DEV_SHA,
    FOURTH_RUN: "b41710da89280f8e672881088ede0e409ed7f551ee3f1b1768b4b0498412dfbd",
    BASELINE: BASELINE_SHA256,
}


def load_evaluations():
    frozen = experiment.freeze()
    experiment.val.modern.verify_hashes(HASHES)
    if json.loads(experiment.FROZEN.read_bytes()) != frozen:
        raise ValueError("Конфигурация кандидата расходится с фиксацией перед val")
    val_report = json.loads(experiment.REPORT.read_bytes())
    fourth_run = json.loads(FOURTH_RUN.read_bytes())
    if (not val_report["fifth_stepik_eligible"]
            or val_report["predictions_sha256"] != VAL_SHA
            or val_report["frozen_sha256"] != HASHES[experiment.FROZEN]
            or fourth_run["answer_sha256"] != BASELINE_SHA256
            or fourth_run["test_sha256"] != TEST_SHA256
            or fourth_run["evaluations"]["val"]["predictions_sha256"] != FOURTH_VAL_SHA):
        raise ValueError("Фиксации кандидата или фактической 4-й отправки расходятся")

    rest, dev, _ = experiment.val.load_dev()
    experiment.val.modern.verify_hashes({
        experiment.val.rubert.VAL: fourth.VAL_SHA256,
    })
    val_rows = read_dialogues(experiment.val.rubert.VAL, labeled=True)
    val_ids = {row["chat_id"] for row in val_rows}
    if (len(val_rows), len(val_ids)) != (3621, 3621):
        raise ValueError("Ожидаются 3621 уникальный диалог val")
    check_split(rest, dev, val_ids, {signature(row) for row in val_rows})
    dev_cache = json.loads(calibration.DEV_SCORES.read_bytes())
    experiment.val.modern.verify_hashes({
        Path(name): digest for name, digest in dev_cache["inputs_sha256"].items()
    })
    dev_answers = predictions_at(dev_cache["scores"], THRESHOLD)
    val_answers = read_predictions(experiment.PREDICTIONS)
    fourth_dev = evaluate(dev, read_predictions(fourth.PREDICTIONS))
    fourth_val = evaluate(val_rows, read_predictions(fourth.VAL_PREDICTIONS))
    if (round(fourth_dev["macro_f1"], 6) != 0.774116
            or round(fourth_val["macro_f1"], 6) != 0.777535
            or fourth_val["macro_f1"] != fourth_run["evaluations"]["val"]["macro_f1"]
            or round(evaluate(dev, dev_answers)["macro_f1"], 9) != 0.852291865
            or evaluate(val_rows, val_answers)["macro_f1"] != val_report["candidate"]["macro_f1"]
            or round(val_report["candidate"]["macro_f1"], 12) != 0.855523578303):
        raise ValueError("Контрольные метрики dev или val расходятся")
    hashes = {
        **dev_cache["inputs_sha256"], **frozen["inputs_sha256"],
        **{p.as_posix(): h for p, h in HASHES.items()},
    }
    return rest, dev, val_rows, dev_answers, val_answers, hashes


def compare_val(rows, answers):
    baseline = read_predictions(fourth.VAL_PREDICTIONS)
    (before, after), transitions, strata = experiment.val.measures(rows, baseline, answers)
    report = {
        "fourth_stepik_macro_f1": 0.78782, "fourth_val_sha256": FOURTH_VAL_SHA,
        "candidate_val_sha256": VAL_SHA, "val_sha256": fourth.VAL_SHA256,
        "threshold": THRESHOLD, "control": before, "candidate": after,
        "transitions": transitions, "bootstrap_seed": experiment.val.BOOTSTRAP_SEED,
        "bootstrap_repeats": experiment.val.BOOTSTRAP_REPEATS,
        "delta_macro_f1": after["macro_f1"] - before["macro_f1"],
        "delta_f1_ci_95": experiment.val.bootstrap(strata),
    }
    if COMPARISON.exists():
        if json.loads(COMPARISON.read_bytes()) != report:
            raise ValueError("Сохранённое сравнение с четвёртой отправкой расходится")
    else:
        experiment.val.span.write_json(COMPARISON, report)
    print("Контроль на val — фактическая четвёртая попытка Stepik.", flush=True)
    experiment.val.print_results(before, after, transitions, report["delta_f1_ci_95"])
    return report


def model_inputs(rows):
    inputs = input_rows(rows)
    for row in inputs:
        row["payload"] = [
            {"side": message["side"], "text": message["text"]}
            for message in row["payload"]
        ]
    return inputs


def verify_target_isolation(rows):
    changed = [
        {**row, "target": "подменённый эталон", "label": "подменённая метка",
         "payload": [{**message, "target": "подменённый эталон"}
                     for message in row["payload"]]}
        for row in rows
    ]
    inputs = model_inputs(rows)
    if (inputs != model_inputs(changed)
            or any(row.keys() != {"chat_id", "vertical", "payload"} for row in inputs)
            or any(message.keys() != {"side", "text"}
                   for row in inputs for message in row["payload"])):
        raise ValueError("Эталон или постороннее поле попали на вход инференса")
    return len(inputs)


def predict(torch, tokenizer, model, rows, label):
    ranks = experiment.val.span.old.rank_dialogues(
        torch, tokenizer, model, model_inputs(rows), trim_offsets=True,
        progress_label=label,
    )
    return predictions_at(ranks, THRESHOLD)


def replay_val(predictor, rows, answers):
    ids = {row["chat_id"] for row in rows}
    expected = prices_by_id(answers, ids)
    observed = prices_by_id(predictor(rows, "Повтор официального val"), ids)
    mismatches = [key for key, price in expected.items() if observed[key] != price]
    if mismatches:
        key = mismatches[0]
        raise ValueError(f"Val не совпал по {len(mismatches)} ID. "
                         f"Первый {key!r}: {expected[key]!r} → {observed[key]!r}")
    return len(observed)


def load_test(rest, dev, val_rows):
    experiment.val.modern.verify_hashes({TEST: TEST_SHA256})
    test = read_dialogues(TEST, labeled=False)
    ids = {row["chat_id"] for row in test}
    if (len(test), len(ids)) != (3349, 3349):
        raise ValueError("Ожидаются 3349 уникальных строк test")
    check_split(rest + dev, test, {row["chat_id"] for row in val_rows},
                {signature(row) for row in val_rows})
    return test, prices_by_id(read_predictions(BASELINE), ids)


def price_rates(rows, answers):
    prices = prices_by_id(answers, {row["chat_id"] for row in rows})
    total = Counter(row["vertical"] for row in rows)
    issued = Counter(row["vertical"] for row in rows
                     if prices[row["chat_id"]] != NONE)
    return {v: {"rows": total[v], "prices": issued[v], "none": total[v] - issued[v],
                "rate": issued[v] / total[v]} for v in VERTICALS}


def answer_diagnostics(answer, test, baseline, dev, dev_answers, val_rows, val_answers):
    answers = read_predictions(answer)
    stats = verify_answer(answer, test, answers)
    if stats["rows"] != 3349 or any(
        row["target_price"] != NONE and row["target_price"].strip().upper() == NONE
        for row in answers
    ):
        raise ValueError("Неверное число строк или регистр NONE")
    prices = prices_by_id(answers, {row["chat_id"] for row in test})
    changes = compare_submissions(test, baseline, prices, require_same_services=False)
    baseline_rates = price_rates(test, experiment.val.as_predictions(baseline))
    rates = {split: price_rates(rows, chosen) for split, rows, chosen in (
        ("dev", dev, dev_answers), ("val", val_rows, val_answers), ("test", test, answers)
    )}
    return {**stats, "leading_zero_ids": sum(
                len(row["chat_id"]) > 1 and row["chat_id"].startswith("0")
                for row in answers
            ),
            "baseline_test_rates": baseline_rates, "price_rates": rates,
            "changes_by_vertical": changes}


def print_diagnostics(report):
    rates, baseline = report["price_rates"], report["baseline_test_rates"]
    print_table(("Вертикаль", "Цены 4 → 5", "NONE 4 → 5", "NONE → цена",
                 "Цена → NONE", "Цена → другая цена"), [
        (v, f"{baseline[v]['prices']} → {rates['test'][v]['prices']}",
         f"{baseline[v]['none']} → {rates['test'][v]['none']}",
         c["none_to_price"], c["price_to_none"], c["price_to_other_price"])
        for v, c in report["changes_by_vertical"].items()
    ])
    headers = ("Выдано цен", *VERTICALS, "Всего")
    print_table(headers, [
        (split, *(f"{group[v]['rate']:.2%}" for v in VERTICALS),
         f"{sum(x['prices'] for x in group.values()) / sum(x['rows'] for x in group.values()):.2%}")
        for split, group in rates.items()
    ])
    print(f"Проверено {report['rows']} строк, {report['prices']} цен, "
          f"{report['none']} NONE и {report['prices_with_commas']} цен с запятой.")
    print(f"{FOLDER / 'answer.csv'} — SHA-256 {report['answer_sha256']}.")


def run(stage):
    start = perf_counter()
    rest, dev, val_rows, dev_answers, val_answers, hashes = load_evaluations()
    comparison = compare_val(val_rows, val_answers)
    if stage == "compare":
        return
    val_without_target = verify_target_isolation(val_rows)
    hashes.update({TEST.as_posix(): TEST_SHA256, COMPARISON.as_posix(): sha256(COMPARISON)})
    config = {
        "source_sha256": sha256(Path(__file__)), "inputs_sha256": hashes,
        "threshold": THRESHOLD, "verticals": list(VERTICALS),
        "checkpoint": experiment.val.span.CHECKPOINT.as_posix(),
        "config": experiment.val.span.CONFIG, "val_exact_matches": len(val_rows),
        "target_isolation_rows": val_without_target,
        "inference_fields": ["chat_id", "vertical", "payload"],
        "message_fields": ["side", "text"], "test_split_overlap": 0,
        "fourth_comparison": comparison,
    }
    if FOLDER.exists():
        record = json.loads((FOLDER / "run.json").read_bytes())
        answer = FOLDER / "answer.csv"
        test, baseline = load_test(rest, dev, val_rows)
        diagnostics = answer_diagnostics(
            answer, test, baseline, dev, dev_answers, val_rows, val_answers,
        )
        if (any(record[key] != value for key, value in config.items())
                or record["answer_sha256"] != sha256(answer)
                or any(record[key] != value for key, value in diagnostics.items())
                or (FOLDER / "answer.csv.sha256").read_text(encoding="utf-8").split()
                != [record["answer_sha256"], "answer.csv"]):
            raise ValueError("Готовый кандидат расходится с сохранённым run.json")
        print_diagnostics(record)
        return
    if stage == "verify":
        raise FileNotFoundError(f"Сначала требуется собрать {FOLDER}")

    torch, transformers = experiment.val.rubert.gpu_runtime()
    span = experiment.val.span
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        span.CHECKPOINT, use_fast=True, local_files_only=True,
    )
    span.old.verify_decoding(tokenizer, trim_offsets=True)
    model = span.load_modern(torch, transformers, span.CHECKPOINT)

    def predictor(rows, label):
        return predict(torch, tokenizer, model, rows, label)

    val_start = perf_counter()
    matches = replay_val(predictor, val_rows, val_answers)
    val_seconds = perf_counter() - val_start
    print(f"Посимвольно воспроизведены {matches} ответов val.", flush=True)
    test, baseline = load_test(rest, dev, val_rows)
    test_start = perf_counter()
    predictions = predictor(test, "Test")
    test_seconds = perf_counter() - test_start
    with TemporaryDirectory(dir=FOLDER.parent) as tmp:
        pending = Path(tmp) / FOLDER.name
        pending.mkdir()
        answer = pending / "answer.csv"
        write_answer(answer, test, predictions)
        diag = answer_diagnostics(
            answer, test, baseline, dev, dev_answers, val_rows, val_answers,
        )
        digest = sha256(answer)
        (pending / "answer.csv.sha256").write_text(f"{digest}  answer.csv\n",
                                                  encoding="utf-8")
        python = sys.executable.replace("'", "''")
        metadata = {
            "command": f"& '{python}' -B -u -X utf8 -m {MODULE} run",
            "verification_command": f"/usr/bin/python3 -B -m {MODULE} verify",
            **config, "answer_sha256": digest, "val_seconds": val_seconds,
            "test_seconds": test_seconds,
            "runtime": {"device": torch.cuda.get_device_name(0),
                        "torch": torch.__version__, "transformers": transformers.__version__},
            **diag, "seconds": perf_counter() - start,
        }
        span.write_json(pending / "run.json", metadata)
        pending.rename(FOLDER)
    print_diagnostics(metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("compare", "run", "verify"))
    run(parser.parse_args().stage)
