"""Контрольная проверка фиксированного порога RuModernBERT span на val."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
from fractions import Fraction
from io import StringIO
import json
from time import perf_counter

from src import experiment_rumodernbert_span_threshold as calibration
from src import experiment_rumodernbert_span_val as val
from src.audit import print_table
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions, signature
from src.dev_split import check_split
from src.experiment import score_from_csv
from src.experiment_context import predictions_at
from src.experiment_previous_message_by_vertical import prices_by_id
from src.make_submission import sha256


CONTROL = val.THRESHOLD
CANDIDATE = 0.001
VAL_SCORES = val.OUTPUT / "rumodernbert_span_threshold_val_scores.json"
PREDICTIONS = val.OUTPUT / "val_rumodernbert_span_threshold.csv"
REPORT = val.OUTPUT / "rumodernbert_span_threshold_val.json"
FROZEN = val.OUTPUT / "rumodernbert_span_threshold_val_frozen.json"
INPUT_FILES = {
    val.rubert.VAL: val.modern.six.VAL_SHA256,
    val.VAL_PREDICTIONS:
        "3da6ac23bf571fec62b09720b7cbb7bd67265cd70e2b83157cd25b1ab96bf0ac",
    val.REPORT:
        "7d478f07af30e635885cdc7ffc2fed072c00444d4be4e4253ed15de6af39b417",
    calibration.CALIBRATION_REPORT:
        "b4312cf6f95a208ebc5835c1770d5515162ff5ab42b12f06bab579b69356de6f",
    calibration.DEV_REPORT:
        "70014b6bd9d925c56f4dcdb39eec3a985d0660790d518ddc0f24ef3a13ee4dc2",
}
RESULT_HEADING = "### Результаты контрольной проверки порога 0,001"


def freeze():
    val.freeze()
    val.modern.verify_hashes({
        path: INPUT_FILES[path]
        for path in (calibration.CALIBRATION_REPORT, calibration.DEV_REPORT)
    })
    decision = json.loads(calibration.CALIBRATION_REPORT.read_bytes())
    dev = json.loads(calibration.DEV_REPORT.read_bytes())
    if (decision["selected"] != CANDIDATE or not decision["dev_allowed"]
            or dev["threshold"] != CANDIDATE or dev["reproduced"] != 3973
            or round(dev["control"]["macro_f1"], 9) != 0.845284296
            or round(dev["candidate"]["macro_f1"], 9) != 0.852291865):
        raise ValueError("Зафиксированные результаты calibration и dev расходятся")
    return {
        "control": CONTROL, "candidate": CANDIDATE, "verticals": list(VERTICALS),
        "config": val.span.CONFIG, "bootstrap_repeats": val.BOOTSTRAP_REPEATS,
        "bootstrap_seed": val.BOOTSTRAP_SEED, "stepik_floor": val.FIFTH_ATTEMPT_FLOOR,
        "inputs_sha256": {p.as_posix(): h for p, h in (
            val.SOURCE_FILES | INPUT_FILES
        ).items()},
    }


def load_val():
    val.modern.verify_hashes(INPUT_FILES)
    rest, dev, _ = val.load_dev()
    rows = read_dialogues(val.rubert.VAL, labeled=True)
    ids = {row["chat_id"] for row in rows}
    if (len(rows), len(ids)) != (3621, 3621):
        raise ValueError("Ожидаются 3621 уникальный диалог официального val")
    check_split(rest, dev, ids, {signature(row) for row in rows})
    reference = prices_by_id(read_predictions(val.VAL_PREDICTIONS), ids)
    return rows, reference


def compare(rows, ranks, reference):
    ids = set(reference)
    replay = prices_by_id(predictions_at(ranks, CONTROL), ids)
    mismatches = [key for key, price in reference.items() if replay[key] != price]
    if mismatches:
        examples = [(key, reference[key], replay[key], ranks[key])
                    for key in mismatches[:5]]
        raise ValueError(f"Контроль 0,05: {len(mismatches)} несовпадений. "
                         f"Первые ID, архив, повтор, фрагмент с оценкой: {examples}")
    answers = predictions_at(ranks, CANDIDATE)
    after = prices_by_id(answers, ids)
    previously_issued = {key for key, price in replay.items() if price != NONE}
    changed = {key for key in ids if replay[key] != after[key]}
    if violations := changed & previously_issued:
        raise ValueError("Снижение порога изменило уже выданные строки при общем "
                         f"ранжировании: {sorted(violations)[:5]}")
    extraction = {name: val.check_extraction(rows, prices) for name, prices in (
        ("control", replay), ("candidate", after)
    )}
    for name, check in extraction.items():
        if check["violations"]:
            raise ValueError(f"{name}: строки вне реплик покупателя "
                             f"{check['violations'][:5]}")
    counts = Counter(row["vertical"] for row in rows if row["chat_id"] in changed)
    (before, candidate), transitions, strata = val.measures(
        rows, val.as_predictions(replay), answers,
    )
    report = {
        "control": before, "candidate": candidate, "transitions": transitions,
        "val_matches": len(replay), "unchanged_issued": len(previously_issued),
        "changed": {v: counts[v] for v in VERTICALS},
        "extraction": extraction,
        "delta_macro_f1": candidate["macro_f1"] - before["macro_f1"],
        "fifth_stepik_eligible": (
            calibration.exact_macro(candidate)
            > Fraction(str(val.FIFTH_ATTEMPT_FLOOR))
        ),
    }
    return answers, report, strata


def summarize(report):
    before, after = report["control"], report["candidate"]
    print("Контроль 0,05. RuModernBERT с порогом 0,001.")
    val.print_results(before, after, report["transitions"], report["delta_f1_ci_95"])
    print_table(("Вертикаль", "Изменено NONE → цена"), report["changed"].items())
    print(f"Посимвольно воспроизведены {report['val_matches']} ответов контроля.")
    print(f"Сохранены все {report['unchanged_issued']} ранее выданных цен. "
          "Исходные подстроки в репликах покупателя сверены.")
    print(f"Макро-F1 {before['macro_f1']:.12f} → {after['macro_f1']:.12f}. "
          f"Δ {report['delta_macro_f1']:+.12f}.")
    verdict = "выполнен" if report["fifth_stepik_eligible"] else "не выполнен"
    print(f"Критерий пятой попытки Stepik **{verdict}**.")
    print(f"Время команды **{report['seconds']:.3f} с**.")


def record(report):
    stream = StringIO()
    with redirect_stdout(stream):
        summarize(report)
    summary = stream.getvalue()
    print(summary, end="")
    if RESULT_HEADING in val.JOURNAL.read_text(encoding="utf-8"):
        return
    with val.JOURNAL.open("a", encoding="utf-8", newline="") as file:
        file.write(f"\n{RESULT_HEADING}\n\n{summary}\n")
        file.write("| Артефакт | SHA-256 |\n| --- | --- |\n")
        for path in (FROZEN, VAL_SCORES, PREDICTIONS, REPORT):
            file.write(f"| `{path.as_posix()}` | `{sha256(path)}` |\n")


def run(stage):
    start = perf_counter()
    frozen = freeze()
    if FROZEN.exists():
        if json.loads(FROZEN.read_bytes()) != frozen:
            raise ValueError("Зафиксирована другая конфигурация проверки порога")
    elif stage == "run":
        val.span.write_json(FROZEN, frozen)
    rows, reference = load_val()
    print("Конфигурация и 3621 архивный ответ val сверены.", flush=True)
    if stage == "preflight":
        return
    if REPORT.exists():
        report = json.loads(REPORT.read_bytes())
        val.modern.verify_hashes({
            FROZEN: report["frozen_sha256"], VAL_SCORES: report["scores_sha256"],
            PREDICTIONS: report["predictions_sha256"],
        })
        record(report)
        return

    ranks, _ = calibration.load_scores(
        VAL_SCORES, rows, frozen["inputs_sha256"], None, "Официальный val",
    )
    answers, report, strata = compare(rows, ranks, reference)
    archive = json.loads(val.REPORT.read_bytes())
    if report["control"] != archive["candidate"]:
        raise ValueError("Метрики контроля 0,05 расходятся с архивным отчётом")
    print(f"Парный bootstrap, {val.BOOTSTRAP_REPEATS} повторов.", flush=True)
    intervals = val.bootstrap(strata)
    if PREDICTIONS.exists():
        if read_predictions(PREDICTIONS) != answers:
            raise ValueError("Существующий CSV отличается от прогноза при 0,001")
    else:
        score_from_csv(PREDICTIONS, rows, answers)
    saved = {
        **report, "delta_f1_ci_95": intervals, "frozen_sha256": sha256(FROZEN),
        "scores_sha256": sha256(VAL_SCORES), "predictions_sha256": sha256(PREDICTIONS),
        "seconds": perf_counter() - start,
    }
    val.span.write_json(REPORT, saved)
    record(saved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "run"))
    run(parser.parse_args().stage)
