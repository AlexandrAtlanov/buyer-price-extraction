"""Фиксированное усреднение исходных start/end logits RuModernBERT span."""

import argparse
from array import array
from ctypes import c_float
import gzip
from itertools import groupby
import json
import math
from pathlib import Path
from time import perf_counter

from src import experiment_rumodernbert_span_epochs as epochs
from src import experiment_rumodernbert_span_threshold as threshold
from src import experiment_rumodernbert_span_val as reference
from src import experiment_rumodernbert_span_voting as voting
from src import experiment_source_selector as selector
from src.audit import print_table
from src.dev_split import check_split, read_dev
from src.data_io import VERTICALS, read_dialogues, read_predictions
from src.experiment_context import predictions_at
from src.experiment_previous_message_by_vertical import prices_by_id
from src.experiment_val import input_rows
from src.make_submission import sha256, write_answer
from src.metrics import evaluate
from src.rubert_span_inputs import Position, SpanEncoder, Window, decode_window, span_probability


THRESHOLD = 0.001
WEIGHTS = {"control": 0.5, **{f"epoch_{e:02d}": 0.0625 for e in range(1, 9)}}
OUTPUT = reference.OUTPUT
CAL_CACHE = OUTPUT / "rumodernbert_span_logit_averaging_calibration_logits"
FROZEN = OUTPUT / "rumodernbert_span_logit_averaging_frozen.json"
CAL_REPORT = OUTPUT / "rumodernbert_span_logit_averaging_calibration.json"
DEV_REPORT = OUTPUT / "rumodernbert_span_logit_averaging_dev.json"
DEV_PREDICTIONS = OUTPUT / "dev_rumodernbert_span_logit_averaging.csv"
DEV_ARCHIVE_SHA = "9cadbbb90fab7a78b917e69c3ef0a394f718e121567481fbbcf9db67b7183019"
LEGACY_SOURCE_SHA = "b50b911b780835977bbd81c12771346bd4195cd4f3f8c6b68a9117a03fb32d18"
SPAN = epochs.span


def load_frozen_inputs():
    fit, calibration, _, meta, ranks = epochs.load_control()
    members, sources = voting.calibration_members()
    names = list(WEIGHTS)
    control_weights = SPAN.CHECKPOINT / "model.safetensors"
    checkpoints = {
        "control": (SPAN.CHECKPOINT, reference.SOURCE_FILES[control_weights]),
        **{name: (epochs.OUTPUT / name, source["checkpoint_sha256"])
           for name, source in zip(names[1:], sources, strict=True)},
    }
    known = dict(zip(names, [predictions_at(ranks, THRESHOLD), *members], strict=True))
    frozen = {
        "weights": WEIGHTS, "checkpoint_sha256": {k: v[1] for k, v in checkpoints.items()},
        "control_scores_sha256": epochs.CAL_SCORES_SHA, "members": sources,
        "threshold": THRESHOLD, "grid": list(threshold.GRID), "fold_seed": selector.SEED,
        "folds": selector.N_FOLDS, "source_sha256": sha256(Path(__file__)),
        "inputs_sha256": meta["input_sha256"],
    }
    if FROZEN.exists():
        stored = json.loads(FROZEN.read_bytes())
        if stored["source_sha256"] == LEGACY_SOURCE_SHA:
            frozen["source_sha256"] = LEGACY_SOURCE_SHA
    return fit, calibration, checkpoints, known, frozen


def validated_windows(items, rows, cls_token_id, max_length):
    """Проверить привязку каждого окна к исходной реплике и позицию NONE."""
    expected_ids = [row["chat_id"] for row in rows]
    actual_ids = [key for key, _ in groupby(items, key=lambda item: item["chat_id"])]
    if len(set(expected_ids)) != len(rows) or actual_ids != expected_ids:
        raise ValueError("ID или порядок окон расходятся с исходными диалогами")
    by_id = {row["chat_id"]: row for row in rows}
    windows = []
    for item in items:
        key, ids = item["chat_id"], item["input_ids"]
        positions = item["positions"]
        if (not 0 < len(ids) == len(positions) <= max_length
                or ids[0] != cls_token_id or positions[0] is not None):
            raise ValueError(f"{key}: границы окна или позиция NONE расходятся")
        window = Window(ids, [Position(*pos) if pos is not None else None
                              for pos in positions])
        messages = by_id[key]["payload"]
        for pos in window.positions:
            if pos is None:
                continue
            if not 0 <= pos.message < len(messages):
                raise ValueError(f"{key}: токен ссылается на отсутствующую реплику")
            message = messages[pos.message]
            if message["side"] or not 0 <= pos.start < pos.end <= len(message["text"]):
                raise ValueError(f"{key}: неверная символьная позиция фрагмента")
        windows.append((by_id[key], window))
    return windows


def batches_for(windows, batch_size):
    return [windows[i:i + batch_size] for i in range(0, len(windows), batch_size)]


def padded_inputs(window_batch, pad_token_id):
    width = max(len(window.ids) for _, window in window_batch)
    ids, mask = [], []
    for _, window in window_batch:
        size = len(window.ids)
        ids.append(window.ids + [pad_token_id] * (width - size))
        mask.append([1] * size + [0] * (width - size))
    return ids, mask


def verify_input_batch(actual_ids, actual_mask, expected, name):
    if (actual_ids, actual_mask) != expected:
        raise ValueError(f"{name}: input_ids или attention_mask расходятся")


def encode_windows(rows, tokenizer):
    encoder = SpanEncoder(tokenizer, trim_offsets=True)
    return [
        {"chat_id": row["chat_id"], "input_ids": window.ids,
         "positions": [list(pos) if pos is not None else None for pos in window.positions]}
        for row in rows for window in encoder.windows(row)
    ]


def capture_matching_logits(torch, tokenizer, model, inputs, items, layout, label):
    batches = iter(batches_for(layout, SPAN.rubert.BATCH_SIZE))

    def verify_inputs(_module, _args, kwargs):
        expected = padded_inputs(next(batches), tokenizer.pad_token_id)
        verify_input_batch(kwargs["input_ids"].tolist(), kwargs["attention_mask"].tolist(),
                           expected, label)

    hook = model.register_forward_pre_hook(verify_inputs, with_kwargs=True)
    try:
        saved = voting.capture_logits(torch, tokenizer, model, inputs, items, label)
    finally:
        hook.remove()
    if next(batches, None) is not None:
        raise ValueError(f"{label}: пропущены батчи")
    return saved


def collect_calibration(rows, checkpoints, provenance, config):
    manifest_path = CAL_CACHE / "windows.json"
    paths = {name: CAL_CACHE / f"{name}.json.gz" for name in checkpoints}
    if manifest_path.exists() and all(path.exists() for path in paths.values()):
        return manifest_path, paths
    torch, transformers = SPAN.rubert.gpu_runtime()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        SPAN.CHECKPOINT, use_fast=True, local_files_only=True,
    )
    if (tokenizer.cls_token_id, tokenizer.pad_token_id) != (
        config["cls_token_id"], config["pad_token_id"],
    ):
        raise ValueError("Токены CLS и padding расходятся с контрольной моделью")
    inputs = input_rows(rows)
    manifest = {"provenance": provenance, "windows": encode_windows(inputs, tokenizer)}
    windows = validated_windows(
        manifest["windows"], inputs, config["cls_token_id"], SPAN.CONFIG["max_length"],
    )
    expected = [padded_inputs(batch, config["pad_token_id"])
                for batch in batches_for(windows, provenance["batch_size"])]
    CAL_CACHE.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        if json.loads(manifest_path.read_bytes()) != manifest:
            raise ValueError("Сохранённый манифест окон calibration расходится")
    else:
        SPAN.write_json(manifest_path, manifest)
    manifest_sha = sha256(manifest_path)
    for name, (directory, digest) in checkpoints.items():
        path = paths[name]
        if path.exists():
            continue
        SPAN.modern.verify_hashes({
            directory / "model.safetensors": digest,
            directory / "config.json": reference.SOURCE_FILES[SPAN.CHECKPOINT / "config.json"],
        })
        model = SPAN.load_modern(torch, transformers, directory)
        batches = iter(expected)

        def verify_inputs(_module, _args, kwargs):
            verify_input_batch(
                kwargs["input_ids"].tolist(), kwargs["attention_mask"].tolist(),
                next(batches), name,
            )

        hook = model.register_forward_pre_hook(verify_inputs, with_kwargs=True)
        try:
            saved = voting.capture_logits(
                torch, tokenizer, model, inputs, manifest["windows"], f"Calibration {name}",
            )
        finally:
            hook.remove()
        if next(batches, None) is not None:
            raise ValueError(f"{name}: пропущены батчи")
        saved["identity"] = {
            "window_manifest_sha256": manifest_sha, "weights_sha256": digest,
            "attention_mask_verified": True,
        }
        voting.save_logits(path, saved)
        del model
        torch.cuda.empty_cache()
    return manifest_path, paths


def add_logits(result, logits, weight):
    """Отдельно округлить произведение и сумму в IEEE FP32."""
    weight = c_float(weight).value
    for i, current in enumerate(result):
        value = logits[i]
        if not math.isfinite(value):
            raise ValueError("Неконечный логит в реальной позиции")
        result[i] = current + c_float(weight * value).value
        if not math.isfinite(result[i]):
            raise ValueError("Неконечный усреднённый логит")


def logits_by_window(data, window_batches):
    for (starts, ends), batch in zip(data, window_batches, strict=True):
        width = max(len(window.ids) for _, window in batch)
        for start, end, (_, window) in zip(starts, ends, batch, strict=True):
            if len(start) != width or len(end) != width:
                raise ValueError("Размер логитов расходится с padding батча")
            yield start, end


def update_best(best, row, window, start, end):
    key = row["chat_id"]
    result = decode_window(row, window, start, end)
    if result is not None and (best[key] is None or result[1] > best[key][1]):
        best[key] = result


def read_verified_archive(path, identity, windows, window_batches, ids, known=None):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        cache = json.load(file)
    if cache["identity"] != identity:
        raise ValueError(f"{path}: снимок, окна или маска расходятся")
    best = dict.fromkeys(ids)
    vectors = logits_by_window(cache["batches"], window_batches)
    for (row, window), (start, end) in zip(windows, vectors, strict=True):
        update_best(best, row, window, start, end)
    decoded = {key: span_probability(value) for key, value in best.items()}
    reconstructed = prices_by_id(predictions_at(decoded, THRESHOLD), ids)
    recorded = prices_by_id(predictions_at(cache["ranks"], THRESHOLD), ids)
    if (reconstructed != recorded or any(
        fragment != cache["ranks"][key][0] for key, (fragment, _) in decoded.items()
    ) or (known is not None and reconstructed != prices_by_id(known, ids))):
        raise ValueError(f"{path}: сохранённые ответы не воспроизводятся из логитов")
    return cache


def average_window_logits(rows, manifest_path, paths, provenance, checkpoints, known, config,
                          *, calibration, weights=None, verified_masks=(), archive_metadata=None,
                          member_logits=None):
    weights = WEIGHTS if weights is None else weights
    if (weights.keys() != paths.keys() or weights.keys() != checkpoints.keys()
            or any(not math.isfinite(w) or w < 0 for w in weights.values())
            or not math.isclose(math.fsum(weights.values()), 1.0)):
        raise ValueError("Веса усреднения расходятся с архивами")
    manifest = json.loads(manifest_path.read_bytes())
    if manifest["provenance"] != provenance:
        raise ValueError("Сохранённые логиты относятся к другому набору или токенизатору")
    windows = validated_windows(
        manifest["windows"], rows, config["cls_token_id"], SPAN.CONFIG["max_length"],
    )
    manifest_sha = sha256(manifest_path)
    window_batches = batches_for(windows, provenance["batch_size"])
    combined = [(array("f", [0.0]) * len(window.ids), array("f", [0.0]) * len(window.ids))
                for _, window in windows]
    ids = {row["chat_id"] for row in rows}
    hashes = {"windows": manifest_sha}
    for name, weight in weights.items():
        print(f"Проверка логитов {name}.", flush=True)
        path = paths[name]
        identity = {"window_manifest_sha256": manifest_sha,
                    "weights_sha256": checkpoints[name][1]}
        if calibration or name in verified_masks:
            identity["attention_mask_verified"] = True
        cache = read_verified_archive(path, identity, windows, window_batches, ids, known.get(name))
        if member_logits is not None:
            member_logits[name] = []
        for (target_s, target_e), (start, end) in zip(
            combined, logits_by_window(cache["batches"], window_batches), strict=True,
        ):
            add_logits(target_s, start, weight)
            add_logits(target_e, end, weight)
            if member_logits is not None:
                member_logits[name].append((array("f", start[:len(target_s)]),
                                            array("f", end[:len(target_e)])))
        hashes[name] = sha256(path)
        if archive_metadata is not None:
            archive_metadata[name] = {key: cache[key] for key in (
                "runtime", "inference_seconds", "peak_gpu_mib",
            )}
        del cache
    return windows, combined, hashes


def average_archives(rows, manifest_path, paths, provenance, checkpoints, known, config,
                     *, calibration, weights=None, verified_masks=(), archive_metadata=None):
    windows, combined, hashes = average_window_logits(
        rows, manifest_path, paths, provenance, checkpoints, known, config,
        calibration=calibration, weights=weights, verified_masks=verified_masks,
        archive_metadata=archive_metadata,
    )
    return decode_window_scores(rows, windows, combined), hashes, len(windows)


def decode_window_scores(rows, windows, combined):
    best = dict.fromkeys(row["chat_id"] for row in rows)
    for (row, window), (start, end) in zip(windows, combined, strict=True):
        update_best(best, row, window, start, end)
    return {key: span_probability(value) for key, value in best.items()}


def choose(scores):
    return max(scores, key=lambda cut: (
        threshold.exact_macro(scores[cut]), cut == THRESHOLD, cut,
    ))


def oof_predictions(rows, ranks, *, folds=None):
    if folds is None:
        folds = selector.calibration_folds(rows)
    oof, fold_reports = [], []
    for index, held in enumerate(folds):
        fit = [row for other, fold in enumerate(folds) if other != index for row in fold]
        cut = choose(threshold.grid_scores(fit, ranks))
        answers = predictions_at({row["chat_id"]: ranks[row["chat_id"]] for row in held}, cut)
        oof.extend(answers)
        fold_reports.append({"fold": index + 1, "size": len(held), "threshold": cut,
                             "metrics": evaluate(held, answers)})
    return oof, fold_reports


def evaluate_calibration(rows, control, ranks):
    fixed = predictions_at(ranks, THRESHOLD)
    oof, fold_reports = oof_predictions(rows, ranks)
    (before, fixed_metrics), fixed_changes, _ = reference.measures(rows, control, fixed)
    (_, oof_metrics), oof_changes, _ = reference.measures(rows, control, oof)
    grid = threshold.grid_scores(rows, ranks)
    variants = {"fixed": fixed_metrics, "oof": oof_metrics}
    winner = max(variants, key=lambda name: threshold.exact_macro(variants[name]))
    selected = None
    if threshold.exact_macro(variants[winner]) > threshold.exact_macro(before):
        selected = {"variant": winner, "threshold": THRESHOLD if winner == "fixed" else choose(grid)}
    return {
        "control": before, **variants, "fixed_transitions": fixed_changes,
        "oof_transitions": oof_changes, "folds": fold_reports, "selection": selected,
        "grid": [{"threshold": cut, **metrics} for cut, metrics in grid.items()],
    }


def print_metrics(variants, transitions):
    print_table(("Вертикаль", "Вариант", "P/T/C", "Precision", "Recall", "F1",
                 "Точных +/−", "Цены при NONE", "Неверные строки", "Пропуски"), [
        (v, name, "/".join(str(m[k]) for k in "PTC"),
         *(f"{m[k]:.9f}" if m[k] is not None else "—" for k in ("precision", "recall", "f1")),
         "/".join(str(len(transitions[name][v][k])) for k in ("gained", "lost"))
         if name in transitions else "—",
         m["false_price"], m["wrong_price"], m["missed"])
        for v in VERTICALS for name, score in variants.items()
        for m in (score["by_vertical"][v],)
    ])
    control = next(iter(variants.values()))["macro_f1"]
    for name, score in variants.items():
        macro = score["macro_f1"]
        print(f"{name}. Макро-F1 {macro:.12f}, Δ {macro - control:+.12f}.")


def run_calibration(rows, checkpoints, known, frozen, config):
    if CAL_REPORT.exists():
        report = json.loads(CAL_REPORT.read_bytes())
        SPAN.modern.verify_hashes({FROZEN: report["frozen_sha256"]})
    else:
        start = perf_counter()
        provenance = {
            "calibration_ids_sha256": frozen["inputs_sha256"][SPAN.rubert.CALIBRATION_IDS.as_posix()],
            "train_sha256": frozen["inputs_sha256"][SPAN.rubert.TRAIN.as_posix()],
            "tokenizer_sha256": SPAN.NEW_TOKENIZER_HASH, "batch_size": SPAN.rubert.BATCH_SIZE,
            "trim_offsets": True,
        }
        manifest, paths = collect_calibration(rows, checkpoints, provenance, config)
        ranks, hashes, windows = average_archives(
            rows, manifest, paths, provenance, checkpoints, known, config, calibration=True,
        )
        report = evaluate_calibration(rows, known["control"], ranks)
        if round(report["control"]["macro_f1"], 9) != 0.865821346:
            raise ValueError("Макро-F1 контроля на calibration расходится")
        report.update({"rows": len(rows), "windows": windows, "logits_sha256": hashes,
                       "frozen_sha256": sha256(FROZEN), "seconds": perf_counter() - start})
        SPAN.write_json(CAL_REPORT, report)
    variants = {"Контроль": report["control"], "Фиксированный": report["fixed"],
                "Внефолдовый": report["oof"]}
    print_metrics(variants, {"Фиксированный": report["fixed_transitions"],
                             "Внефолдовый": report["oof_transitions"]})
    print_table(("Фолд", "Размер", "Порог", "Макро-F1"), [
        (f["fold"], f["size"], f["threshold"], f"{f['metrics']['macro_f1']:.9f}")
        for f in report["folds"]
    ])
    print(f"Зафиксировано до dev: {report['selection']}.", flush=True)
    return report["selection"]


def run_dev(fit, calibration, checkpoints, selection, config):
    if DEV_REPORT.exists():
        report = json.loads(DEV_REPORT.read_bytes())
        SPAN.modern.verify_hashes({
            CAL_REPORT: report["calibration_sha256"],
            DEV_PREDICTIONS: report["predictions_sha256"],
        })
    else:
        start = perf_counter()
        SPAN.modern.verify_hashes({
            voting.DEV_REPORT: DEV_ARCHIVE_SHA, epochs.DEV_IDS: reference.SOURCE_FILES[epochs.DEV_IDS],
            threshold.DEV_SCORES: epochs.DEV_SCORES_SHA,
        })
        archive = json.loads(voting.DEV_REPORT.read_bytes())
        manifest = voting.DEV_CACHE / "windows.json"
        paths = {name: voting.DEV_CACHE / f"{name}.json.gz" for name in checkpoints}
        SPAN.modern.verify_hashes({
            manifest: archive["windows_sha256"],
            **{p: archive["logits_sha256"][name] for name, p in paths.items()},
        })
        rows = read_dev(epochs.DEV_IDS, read_dialogues(SPAN.rubert.TRAIN, labeled=True))
        check_split(fit + calibration, rows, set(), set())
        if len(rows) != 3973:
            raise ValueError("Ожидаются 3973 диалога dev")
        control = predictions_at(json.loads(threshold.DEV_SCORES.read_bytes())["scores"], THRESHOLD)
        third_path = epochs.OUTPUT / "dev_predictions.csv"
        third_report = json.loads((epochs.OUTPUT / "dev.json").read_bytes())
        SPAN.modern.verify_hashes({third_path: third_report["predictions_sha256"]})
        known = {"control": control, "epoch_03": read_predictions(third_path)}
        provenance = {
            "dev_ids_sha256": reference.SOURCE_FILES[epochs.DEV_IDS],
            "train_sha256": reference.SOURCE_FILES[SPAN.rubert.TRAIN],
            "tokenizer_sha256": SPAN.NEW_TOKENIZER_HASH, "batch_size": SPAN.rubert.BATCH_SIZE,
            "trim_offsets": True,
        }
        ranks, hashes, windows = average_archives(
            rows, manifest, paths, provenance, checkpoints, known, config,
            calibration=False,
        )
        answers = predictions_at(ranks, selection["threshold"])
        (before, after), transitions, strata = reference.measures(rows, control, answers)
        if round(before["macro_f1"], 9) != 0.852291865:
            raise ValueError("Макро-F1 контроля на dev расходится")
        print(f"Парный bootstrap, {reference.BOOTSTRAP_REPEATS} повторов.", flush=True)
        intervals = reference.bootstrap(strata)
        write_answer(DEV_PREDICTIONS, rows, answers)
        report = {
            "control": before, "candidate": after, "transitions": transitions,
            "delta_f1_ci_95": intervals, "selection": selection, "rows": len(rows),
            "windows": windows, "logits_sha256": hashes,
            "bootstrap_seed": reference.BOOTSTRAP_SEED, "repeats": reference.BOOTSTRAP_REPEATS,
            "calibration_sha256": sha256(CAL_REPORT), "predictions_sha256": sha256(DEV_PREDICTIONS),
            "seconds": perf_counter() - start,
        }
        SPAN.write_json(DEV_REPORT, report)
    reference.print_results(
        report["control"], report["candidate"], report["transitions"], report["delta_f1_ci_95"],
    )
    print(f"Конфигурация: {report['selection']}. Отчёт: {DEV_REPORT}.")


def main(stage):
    fit, calibration, checkpoints, known, frozen = load_frozen_inputs()
    if stage == "preflight":
        print("Сверены контроль и восемь архивов calibration с итоговыми строками.")
        return
    if FROZEN.exists():
        if json.loads(FROZEN.read_bytes()) != frozen:
            raise ValueError("Веса, код или параметры замороженного эксперимента расходятся")
    else:
        SPAN.write_json(FROZEN, frozen)
    config = json.loads((SPAN.CHECKPOINT / "config.json").read_bytes())
    selection = run_calibration(calibration, checkpoints, known, frozen, config)
    if selection is None:
        print("Эксперимент закрыт на calibration.")
        return
    run_dev(fit, calibration, checkpoints, selection, config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "run"))
    main(parser.parse_args().stage)
