"""Оценить границу F1 выбора из сохранённых ответов на фиксированном dev."""

import json
from collections import Counter
from time import perf_counter

from src import experiment_rubert_span_realty as realty
from src import experiment_rubert_tiny2 as rubert
from src.audit import print_table
from src.candidates_dotted import find_dotted_candidates
from src.data_io import NONE, VERTICALS, read_dialogues, read_predictions
from src.dev_split import read_dev
from src.experiment_previous_message_by_vertical import prices_by_id
from src.experiment_rubert_four_epochs import FIXED_FILES
from src.make_submission import sha256
from src.metrics import evaluate


RESERVE = "dev_rubert_tiny2_span_realty.csv"
RESERVE_SHA256 = "2d20511220c6bfaf8699bd3a345288f4e7aef1b29ba503874f0b2d60d68f07f1"
METHODS = (
    "dev_baseline.csv",
    "dev_prepositions.csv",
    "dev_vertical.csv",
    "dev_context.csv",
    "dev_context_ruble.csv",
    "dev_context_thousands.csv",
    "dev_context_millions.csv",
    "dev_context_services_threshold.csv",
    "dev_context_expanded_retrained.csv",
    "dev_context_retrained_calibrated.csv",
    "dev_context_previous_message.csv",
    "dev_context_previous_by_vertical.csv",
    "dev_context_dotted_candidates.csv",
    "dev_context_rubert_tiny2.csv",
    "dev_rubert_tiny2_four_epochs_services.csv",
    "dev_rubert_tiny2_six_epochs_services.csv",
    "dev_rubert_tiny2_span.csv",
    RESERVE,
)
OUTPUT = rubert.OUTPUT / "dev_headroom.json"


def ideal_choice(rows, methods):
    predictions = []
    misses = {vertical: Counter() for vertical in VERTICALS}
    for row in rows:
        key, target = row["chat_id"], row["target"]
        chosen = NONE
        if target != NONE:
            if any(prices[key] == target for prices in methods.values()):
                chosen = target
            else:
                group = "candidate_present" if any(
                    candidate.fragment == target for candidate in find_dotted_candidates(row["payload"])
                ) else "candidate_missing"
                misses[row["vertical"]][group] += 1
        predictions.append({"chat_id": key, "target_price": chosen})
    return evaluate(rows, predictions), misses


def main():
    start = perf_counter()
    dev_path = rubert.SPLIT / "dev_ids.csv"
    inputs = {rubert.TRAIN: realty.TRAIN_SHA256, dev_path: FIXED_FILES[dev_path],
              rubert.OUTPUT / RESERVE: RESERVE_SHA256}
    realty.verify_hashes(inputs)
    rows = read_dev(dev_path, read_dialogues(rubert.TRAIN, labeled=True))
    ids = {row["chat_id"] for row in rows}
    if len(ids) != 3973:
        raise ValueError("Ожидается 3973 уникальных диалога dev")

    methods = {}
    for name in METHODS:
        path = rubert.OUTPUT / name
        methods[name] = prices_by_id(read_predictions(path), ids)
        inputs[path] = sha256(path)
    reserve = evaluate(rows, [{"chat_id": key, "target_price": price}
                              for key, price in methods[RESERVE].items()])
    ceiling, misses = ideal_choice(rows, methods)
    summary = {}
    for vertical in VERTICALS:
        actual = reserve["by_vertical"][vertical]
        ideal = ceiling["by_vertical"][vertical]
        q = ideal["C"]
        counts = misses[vertical]
        if ideal["T"] != q + counts.total() or ideal["P"] != q or actual["C"] > q:
            raise ValueError(f"Счётчики доступных ответов не сходятся для {vertical}")
        summary[vertical] = {"T": ideal["T"], "Q": q, "gap": ideal["f1"] - actual["f1"],
                             "candidate_present": counts["candidate_present"],
                             "candidate_missing": counts["candidate_missing"]}

    print(f"Сверено {len(methods)} наборов прогнозов по {len(ids)} chat_id.")
    print_table(("Вертикаль", "T", "Q", "F1 резерва", "Граница F1", "Разрыв",
                 "Общий промах, кандидат есть", "Общий промах, кандидата нет"), [
        (vertical, counts["T"], counts["Q"], f"{reserve['by_vertical'][vertical]['f1']:.6f}",
         f"{ceiling['by_vertical'][vertical]['f1']:.6f}", f"{counts['gap']:.6f}",
         counts["candidate_present"], counts["candidate_missing"])
        for vertical, counts in summary.items()
    ])
    print(f"Макро-F1 резерва {reserve['macro_f1']:.6f}, граница {ceiling['macro_f1']:.6f}.")
    report = {"reserve_file": RESERVE, "methods": list(methods), "rows": len(ids),
              "reserve": reserve, "ceiling": ceiling, "summary": summary,
              "inputs_sha256": {str(path): digest for path, digest in inputs.items()},
              "seconds": perf_counter() - start}
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Отчёт в {OUTPUT}. Время {report['seconds']:.3f} с.")


if __name__ == "__main__":
    main()
