"""Extract buyer prices with a CPU baseline or the K and M2 ensembles."""
import argparse
import csv
from pathlib import Path

from src.baseline import predict_baseline
from src.data_io import read_dialogues, write_answer


def predict(rows, ensemble, weights):
    """Load ML dependencies only for the K and M2 ensembles."""
    if ensemble == "baseline":
        return [
            {"chat_id": row["chat_id"], "target_price": predict_baseline(row)}
            for row in rows
        ]

    from src.inference import predict_spans

    return predict_spans(rows, ensemble, weights)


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
        if exc.name not in {"torch", "transformers", "tqdm"}:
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
