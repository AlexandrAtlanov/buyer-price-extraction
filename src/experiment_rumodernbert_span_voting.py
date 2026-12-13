"""Проверка фиксированного голосования восьми снимков RuModernBERT span."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from src import experiment_rumodernbert_span_epochs as epochs
from src import experiment_rumodernbert_span_threshold as threshold
from src import experiment_rumodernbert_span_val as reference
from src.audit import print_table
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions
from src.dev_split import check_split, read_dev
from src.experiment_context import predictions_at
from src.experiment_previous_message_by_vertical import prices_by_id
from src.experiment_val import input_rows
from src.make_submission import sha256, write_answer
from src.rubert_span_inputs import SpanEncoder


MEMBERS = 8
MAJORITY = 5
THRESHOLD = 0.001
REPORT = reference.OUTPUT / "rumodernbert_span_voting_calibration.json"
PRICES_REPORT = reference.OUTPUT / "rumodernbert_span_price_voting_calibration.json"
DEV_REPORT = reference.OUTPUT / "rumodernbert_span_price_voting_dev.json"
DEV_PREDICTIONS = reference.OUTPUT / "dev_rumodernbert_span_price_voting.csv"
DEV_CACHE = reference.OUTPUT / "rumodernbert_span_voting_dev_logits"
UNRESTRICTED_SHA = "585b218f0c186b31425e4c1ce267e82b033a82c1cc7616548e3855340e490679"
CHANGE_FIELDS = ("changed", "none_corrected", "none_spoiled",
                 "price_to_price", "price_to_none", "none_to_price")
VOTE_FIELDS = ("dialogs", "replaced", "correct", "exact_price", "correct_none")


def majority(control, members, ids):
    """Вернуть решения по ID и максимум голосов за альтернативу."""
    if len(members) != MEMBERS:
        raise ValueError(f"Ожидаются {MEMBERS} наборов ответов")
    baseline = prices_by_id(control, ids)
    voters = [prices_by_id(member, ids) for member in members]
    answers, support = {}, {}
    for key, original in baseline.items():
        counts = Counter(voter[key] for voter in voters if voter[key] != original)
        alternative, n = counts.most_common(1)[0] if counts else (original, 0)
        answers[key] = alternative if n >= MAJORITY else original
        support[key] = n
    return answers, support


def compare(rows, control, members, *, prices_only=False):
    ids = {row["chat_id"] for row in rows}
    answers, support = majority(control, members, ids)
    baseline = prices_by_id(control, ids)
    if prices_only:
        answers = {key: baseline[key] if NONE in (baseline[key], value) else value
                   for key, value in answers.items()}
    (before, after), exact, _ = reference.measures(
        rows, control, reference.as_predictions(answers),
    )
    changes = {v: dict.fromkeys(CHANGE_FIELDS, 0) for v in VERTICALS}
    votes = {str(n): dict.fromkeys(VOTE_FIELDS, 0) for n in range(MEMBERS + 1)}
    for row in rows:
        key, target = row["chat_id"], row["target"]
        old, new = baseline[key], answers[key]
        bucket = votes[str(support[key])]
        bucket["dialogs"] += 1
        if old == new:
            continue
        bucket["replaced"] += 1
        bucket["correct"] += new == target
        bucket["exact_price"] += new == target != NONE
        bucket["correct_none"] += new == target == NONE
        counts = changes[row["vertical"]]
        counts["changed"] += 1
        counts["none_corrected"] += target == new == NONE
        counts["none_spoiled"] += target == old == NONE
        direction = (
            "none_to_price" if old == NONE else
            "price_to_none" if new == NONE else "price_to_price"
        )
        counts[direction] += 1
    if prices_only:
        if any((baseline[key] == NONE) != (value == NONE)
               for key, value in answers.items()):
            raise ValueError("Изменилось множество NONE")
        for v in VERTICALS:
            old, new = (m["by_vertical"][v] for m in (before, after))
            if any(old[k] != new[k] for k in ("P", "T", "false_price")):
                raise ValueError(f"{v}: изменились P, T или ложные цены")
    report = {
        "control": before, "candidate": after, "exact_transitions": exact,
        "changes": changes, "votes": votes,
        "delta_macro_f1": after["macro_f1"] - before["macro_f1"],
        "dev_allowed": threshold.exact_macro(after) > threshold.exact_macro(before),
    }
    if prices_only:
        report["replacements"] = [
            {"chat_id": key, "before": baseline[key], "after": value}
            for key, value in answers.items() if baseline[key] != value
        ]
    return answers, report


def print_report(report):
    before, after = report["control"], report["candidate"]
    print_table(("Вертикаль", "Вариант", "P/T/C", "Precision", "Recall", "F1"), [
        (v, label, "/".join(str(m[k]) for k in "PTC"),
         f"{m['precision']:.9f}", f"{m['recall']:.9f}", f"{m['f1']:.9f}")
        for v in VERTICALS
        for label, m in (("Контроль", before["by_vertical"][v]),
                         ("Голосование", after["by_vertical"][v]))
    ])
    print_table(("Вертикаль", "Изменено", "Точные +/−", "NONE исправлено",
                 "NONE испорчено", "Цена → цена", "Цена → NONE", "NONE → цена"), [
        (v, m["changed"], "/".join(
            str(len(report["exact_transitions"][v][k])) for k in ("gained", "lost")
        ), *(m[k] for k in CHANGE_FIELDS[1:]))
        for v, m in report["changes"].items()
    ])
    print_table(("Голосов за альтернативу", "Диалогов", "Замен",
                 "Верных замен", "Точность замен"), [
        (n, m["dialogs"], m["replaced"], m["correct"],
         f"{m['correct'] / m['replaced']:.2%}" if m["replaced"] else "—")
        for n, m in report["votes"].items()
    ])
    print(f"Макро-F1 {before['macro_f1']:.12f} → {after['macro_f1']:.12f}. "
          f"Δ {report['delta_macro_f1']:+.12f}.")
    if "dev_allowed" in report:
        print(f"Допуск к dev {'открыт' if report['dev_allowed'] else 'закрыт'}.")


def calibration_members():
    members, sources = [], []
    for index in range(1, MEMBERS + 1):
        directory = epochs.OUTPUT / f"epoch_{index:02d}"
        metric_path = directory / "metrics.json"
        path = directory / "calibration_scores.json"
        record = json.loads(metric_path.read_bytes())
        if record["epoch"] != index or record["scores_sha256"] != sha256(path):
            raise ValueError(f"Архив оценок эпохи {index} расходится с метаданными")
        members.append(predictions_at(json.loads(path.read_bytes())["scores"], THRESHOLD))
        sources.append({
            "epoch": index, "checkpoint_sha256": record["weights_sha256"],
            "scores_sha256": record["scores_sha256"], "metrics_sha256": sha256(metric_path),
        })
    return members, sources


def run_calibration(rows, meta, ranks, *, prices_only):
    start = perf_counter()
    members, sources = calibration_members()
    _, report = compare(
        rows, predictions_at(ranks, THRESHOLD), members, prices_only=prices_only,
    )
    if report["control"]["macro_f1"] != meta["control_calibration"]["macro_f1"]:
        raise ValueError("Макро-F1 контроля расходится с архивом calibration")
    report.update({
        "threshold": THRESHOLD, "majority": MAJORITY, "rows": len(rows),
        "control_scores_sha256": epochs.CAL_SCORES_SHA, "members": sources,
        "source_sha256": sha256(Path(__file__)),
        "train_sha256": meta["input_sha256"][epochs.span.rubert.TRAIN.as_posix()],
        "calibration_ids_sha256": meta["input_sha256"][
            epochs.span.rubert.CALIBRATION_IDS.as_posix()
        ],
    })
    path = PRICES_REPORT if prices_only else REPORT
    if prices_only:
        epochs.span.modern.verify_hashes({REPORT: UNRESTRICTED_SHA})
        unrestricted = json.loads(REPORT.read_bytes())
        if unrestricted["members"] != sources or any(
            report["changes"][v]["changed"]
            != unrestricted["changes"][v]["price_to_price"] for v in VERTICALS
        ) or sum(m["changed"] for m in report["changes"].values()) != 30:
            raise ValueError("Ожидаются ровно 30 прежних переходов цена → цена")
        report["unrestricted_report_sha256"] = UNRESTRICTED_SHA
        report["prices_only"] = True
    if path.exists():
        previous = json.loads(path.read_bytes())
        previous.pop("seconds")
        if not prices_only:
            # Архив первого варианта сохраняет исходный хеш программы.
            report["source_sha256"] = previous["source_sha256"]
        if previous != report:
            raise ValueError(f"Готовый отчёт расходится с повторным расчётом: {path}")
    else:
        epochs.span.write_json(path, {**report, "seconds": perf_counter() - start})
    print_report(report)
    return report


def capture_logits(torch, tokenizer, model, inputs, windows, label):
    """Записать полные матрицы той же прямой передачи, что использует декодер."""
    batches = []
    offset = 0

    def record(_model, _args, kwargs, output):
        nonlocal offset
        starts = output.start_logits.tolist()
        ends = output.end_logits.tolist()
        token_ids = kwargs["input_ids"].tolist()
        for start, end, ids in zip(starts, ends, token_ids, strict=True):
            expected = windows[offset]["input_ids"]
            if (ids[:len(expected)] != expected
                    or not len(expected) <= len(start) == len(end) == len(ids)):
                raise ValueError("Логиты расходятся с порядком и размерами окон")
            offset += 1
        batches.append([starts, ends])

    hook = model.register_forward_hook(record, with_kwargs=True)
    try:
        ranks = epochs.span.old.rank_dialogues(
            torch, tokenizer, model, inputs, trim_offsets=True, progress_label=label,
        )
    finally:
        hook.remove()
    if offset != len(windows):
        raise ValueError("Не для всех окон сохранены логиты")
    return {"ranks": ranks, "batches": batches}


def save_logits(path, payload):
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        pending = Path(file.name)
    try:
        with gzip.open(pending, "wt", encoding="utf-8", compresslevel=3) as file:
            json.dump(payload, file, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def dev_members(rows, control, sources):
    span = epochs.span
    ids = {row["chat_id"] for row in rows}
    existing_third = epochs.OUTPUT / "dev_predictions.csv"
    third_report = json.loads((epochs.OUTPUT / "dev.json").read_bytes())
    third_selection = json.loads((epochs.OUTPUT / "selection.json").read_bytes())
    if (third_selection["epoch"] != 3
            or third_selection["weights_sha256"] != sources[2]["checkpoint_sha256"]):
        raise ValueError("Сохранённый dev третьего снимка относится к другому checkpoint")
    span.modern.verify_hashes({existing_third: third_report["predictions_sha256"]})
    expected = {"control": control, "epoch_03": read_predictions(existing_third)}
    checkpoints = {"control": (span.CHECKPOINT, reference.SOURCE_FILES[
        span.CHECKPOINT / "model.safetensors"
    ])}
    for member in sources:
        name = f"epoch_{member['epoch']:02d}"
        checkpoints[name] = (epochs.OUTPUT / name, member["checkpoint_sha256"])

    provenance = {
        "dev_ids_sha256": reference.SOURCE_FILES[epochs.DEV_IDS],
        "train_sha256": reference.SOURCE_FILES[span.rubert.TRAIN],
        "tokenizer_sha256": span.NEW_TOKENIZER_HASH, "batch_size": span.rubert.BATCH_SIZE,
        "trim_offsets": True,
    }
    inputs = input_rows(rows)
    manifest_path = DEV_CACHE / "windows.json"
    model_paths = [DEV_CACHE / f"{name}.json.gz" for name in checkpoints]
    need_gpu = not manifest_path.exists() or any(not p.exists() for p in model_paths)
    if need_gpu:
        torch, transformers = span.rubert.gpu_runtime()
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            span.CHECKPOINT, use_fast=True, local_files_only=True,
        )
        encoder = SpanEncoder(tokenizer, trim_offsets=True)
        manifest = {
            "provenance": provenance,
            "windows": [
                {"chat_id": row["chat_id"], "input_ids": window.ids,
                 "positions": [list(pos) if pos is not None else None
                               for pos in window.positions]}
                for row in inputs for window in encoder.windows(row)
            ],
        }
        DEV_CACHE.mkdir(parents=True, exist_ok=True)
        if manifest_path.exists():
            if json.loads(manifest_path.read_bytes()) != manifest:
                raise ValueError("Окна dev расходятся с архивом логитов")
        else:
            span.write_json(manifest_path, manifest)
    else:
        manifest = json.loads(manifest_path.read_bytes())
        if manifest["provenance"] != provenance:
            raise ValueError("Архив логитов относится к другой конфигурации dev")

    manifest_hash = sha256(manifest_path)
    members, cache_hashes, replay = [], {}, {}
    for (name, (checkpoint, digest)), path in zip(checkpoints.items(), model_paths, strict=True):
        identity = {"window_manifest_sha256": manifest_hash, "weights_sha256": digest}
        if path.exists():
            with gzip.open(path, encoding="utf-8", mode="rt") as file:
                saved = json.load(file)
            if saved["identity"] != identity:
                raise ValueError(f"Кеш {name} относится к другому снимку или окнам")
        else:
            span.modern.verify_hashes({checkpoint / "model.safetensors": digest})
            model = span.load_modern(torch, transformers, checkpoint)
            saved = capture_logits(
                torch, tokenizer, model, inputs, manifest["windows"], f"Dev {name}",
            )
            saved["identity"] = identity
            del model
            torch.cuda.empty_cache()
        answers = predictions_at(saved["ranks"], THRESHOLD)
        by_id = prices_by_id(answers, ids)
        if name in expected:
            previous = prices_by_id(expected[name], ids)
            replay[name] = sum(previous[key] == value for key, value in by_id.items())
            print(f"Dev {name}: {replay[name]}/{len(ids)} совпадений "
                  "с архивом. Для сравнения использован архив.", flush=True)
        if not path.exists():
            save_logits(path, saved)
        cache_hashes[name] = sha256(path)
        if name != "control":
            members.append(expected.get(name, answers))
    return members, cache_hashes, manifest_hash, replay


def run_dev(fit, calibration, receipt):
    if not receipt["dev_allowed"]:
        raise ValueError("Критерий допуска к dev не выполнен")
    frozen_sha = sha256(PRICES_REPORT)
    if DEV_REPORT.exists():
        report = json.loads(DEV_REPORT.read_bytes())
        epochs.span.modern.verify_hashes({
            PRICES_REPORT: report["calibration_sha256"],
            DEV_PREDICTIONS: report["predictions_sha256"],
            DEV_CACHE / "windows.json": report["windows_sha256"],
            **{DEV_CACHE / f"{name}.json.gz": digest
               for name, digest in report["logits_sha256"].items()},
        })
        print_report(report)
        return
    span = epochs.span
    span.modern.verify_hashes({
        epochs.DEV_IDS: reference.SOURCE_FILES[epochs.DEV_IDS],
        threshold.DEV_SCORES: epochs.DEV_SCORES_SHA,
    })
    rows = read_dev(epochs.DEV_IDS, read_dialogues(span.rubert.TRAIN, labeled=True))
    check_split(fit + calibration, rows, set(), set())
    if len(rows) != 3973:
        raise ValueError("Ожидаются 3973 диалога dev")
    control = predictions_at(
        json.loads(threshold.DEV_SCORES.read_bytes())["scores"], THRESHOLD,
    )
    start = perf_counter()
    members, cache_hashes, manifest_hash, replay = dev_members(
        rows, control, receipt["members"],
    )
    answers, report = compare(rows, control, members, prices_only=True)
    if round(report["control"]["macro_f1"], 9) != 0.852291865:
        raise ValueError("Макро-F1 контроля на dev расходится")
    write_answer(DEV_PREDICTIONS, rows, reference.as_predictions(answers))
    report.pop("dev_allowed")
    report.update({
        "rows": len(rows), "prices_only": True, "threshold": THRESHOLD,
        "majority": MAJORITY, "calibration_sha256": frozen_sha,
        "predictions_sha256": sha256(DEV_PREDICTIONS),
        "logits_sha256": cache_hashes, "windows_sha256": manifest_hash,
        "archive_matches": replay, "seconds": perf_counter() - start,
    })
    span.write_json(DEV_REPORT, report)
    print_report(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="calibration",
                        choices=("calibration", "prices-calibration", "prices-dev"))
    stage = parser.parse_args().stage
    fit, calibration, _, metadata, control_ranks = epochs.load_control()
    receipt = run_calibration(
        calibration, metadata, control_ranks, prices_only=stage != "calibration",
    )
    if stage == "prices-dev":
        run_dev(fit, calibration, receipt)
