"""Portable entry point for the frozen K and M2 ensembles."""
import argparse
from array import array
from pathlib import Path

from src import experiment_m2 as m2
from src import experiment_rumodernbert_span_multiseed as multi
from src import rumodernbert_kfold_calibration as folds
from src.data_io import read_dialogues
from src.make_submission import sha256, write_answer

avg = m2.AVG


def group(torch, transformers, tokenizer, rows, items, layout, root, weights):
    batches = avg.batches_for(layout, avg.SPAN.rubert.BATCH_SIZE)
    scores = [(array("f", [0]) * len(w.ids), array("f", [0]) * len(w.ids))
              for _, w in layout]
    for name, weight in weights.items():
        model = avg.SPAN.load_modern(torch, transformers, root / name)
        model.eval()
        with torch.inference_mode():
            result = avg.capture_matching_logits(
                torch, tokenizer, model, rows, items, layout, name)
        del model
        values = avg.logits_by_window(result["batches"], batches)
        for (start, end), (s, e) in zip(scores, values, strict=True):
            avg.add_logits(start, s, weight)
            avg.add_logits(end, e, weight)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ensemble", choices=["K", "M2"])
    parser.add_argument("dialogs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    args = parser.parse_args()
    import torch
    import transformers

    rows = read_dialogues(args.dialogs, labeled=False)
    if not rows or len({r["chat_id"] for r in rows}) != len(rows):
        raise ValueError("Expected unique dialogue IDs and nonempty input")
    source = args.weights / "tokenizer"
    if sha256(source / "tokenizer.json") != avg.SPAN.NEW_TOKENIZER_HASH:
        raise ValueError("Unexpected tokenizer")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        source, local_files_only=True, use_fast=True)
    items = avg.encode_windows(rows, tokenizer)
    layout = avg.validated_windows(items, rows, tokenizer.cls_token_id,
                                   avg.SPAN.CONFIG["max_length"])
    inputs = torch, transformers, tokenizer, rows, items, layout, args.weights
    scores = group(*inputs, folds.WEIGHTS)
    if args.ensemble == "M2":
        c = group(*inputs, multi.WEIGHTS)
        scores = [(m2.m.mean(cs, ks), m2.m.mean(ce, ke))
                  for (cs, ce), (ks, ke) in zip(c, scores, strict=True)]
    ranks = avg.decode_window_scores(rows, layout, scores)
    answers = m2.predictions_at(ranks, m2.CUTS[args.ensemble])
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write_answer(args.output, rows, answers)


if __name__ == "__main__":
    main()
