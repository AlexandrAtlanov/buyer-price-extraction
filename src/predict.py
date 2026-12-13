"""Extract buyer prices with a CPU baseline or the K and M2 ensembles."""
import argparse
import csv
from array import array
from pathlib import Path

from src.baseline import predict_baseline
from src.data_io import read_dialogues, write_answer


def group(torch, transformers, tokenizer, rows, items, layout, root, weights):
    from src import experiment_rumodernbert_span_logit_averaging as avg

    batches = avg.batches_for(layout, avg.SPAN.rubert.BATCH_SIZE)
    scores = [
        (array("f", [0]) * len(w.ids), array("f", [0]) * len(w.ids))
        for _, w in layout
    ]
    for name, weight in weights.items():
        model = avg.SPAN.load_modern(torch, transformers, root / name)
        model.eval()
        with torch.inference_mode():
            result = avg.capture_matching_logits(
                torch, tokenizer, model, rows, items, layout, name
            )
        del model
        values = avg.logits_by_window(result["batches"], batches)
        for (start, end), (s, e) in zip(scores, values, strict=True):
            avg.add_logits(start, s, weight)
            avg.add_logits(end, e, weight)
    return scores


def predict(rows, ensemble, weights):
    """Load ML dependencies only for the K and M2 ensembles."""
    if ensemble == "baseline":
        return [
            {"chat_id": row["chat_id"], "target_price": predict_baseline(row)}
            for row in rows
        ]

    source = weights / "tokenizer"
    tokenizer_file = source / "tokenizer.json"
    if not tokenizer_file.is_file():
        raise FileNotFoundError(
            f"Missing {tokenizer_file}. Try --weights or python -m src.demo"
        )

    # Keep model dependencies out of --help and CSV validation.
    import torch
    import transformers

    from src import experiment_m2 as m2
    from src import experiment_rumodernbert_span_logit_averaging as avg
    from src import experiment_rumodernbert_span_multiseed as multi
    from src import rumodernbert_kfold_calibration as folds
    from src.make_submission import sha256

    if sha256(tokenizer_file) != avg.SPAN.NEW_TOKENIZER_HASH:
        raise ValueError("Unexpected tokenizer")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        source, local_files_only=True, use_fast=True
    )
    items = avg.encode_windows(rows, tokenizer)
    layout = avg.validated_windows(
        items, rows, tokenizer.cls_token_id, avg.SPAN.CONFIG["max_length"]
    )
    inputs = torch, transformers, tokenizer, rows, items, layout, weights
    scores = group(*inputs, folds.WEIGHTS)
    if ensemble == "M2":
        c = group(*inputs, multi.WEIGHTS)
        scores = [
            (m2.m.mean(cs, ks), m2.m.mean(ce, ke))
            for (cs, ce), (ks, ke) in zip(c, scores, strict=True)
        ]
    ranks = avg.decode_window_scores(rows, layout, scores)
    return m2.predictions_at(ranks, m2.CUTS[ensemble])


def load_input(path: Path) -> list[dict]:
    rows = read_dialogues(path, labeled=False)
    if not rows:
        raise ValueError("Input CSV is empty")
    seen = set()
    for row in rows:
        key = row["chat_id"]
        if key in seen:
            raise ValueError(f"Duplicate chat_id: {key!r}")
        seen.add(key)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ensemble", choices=["baseline", "K", "M2"])
    parser.add_argument(
        "dialogs", type=Path, help="UTF-8 CSV with chat_id, vertical, payload"
    )
    parser.add_argument("output", type=Path, help="CSV file for predictions")
    parser.add_argument(
        "--weights", type=Path, default=Path("weights"),
        help="Tokenizer and QA checkpoints (default: weights/)",
    )
    args = parser.parse_args(argv)
    try:
        rows = load_input(args.dialogs)
        answers = predict(rows, args.ensemble, args.weights)
    except ModuleNotFoundError as exc:
        if exc.name not in {"torch", "transformers"}:
            raise
        parser.error(
            f"Install {exc.name} as described in docs/inference.md "
            "or try: python -m src.demo"
        )
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))

    try:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        write_answer(args.output, rows, answers)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(f"{args.output}: {exc}")


if __name__ == "__main__":
    main()
