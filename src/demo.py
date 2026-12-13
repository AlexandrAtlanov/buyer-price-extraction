"""Run the numeric baseline on eight synthetic, labelled dialogues."""
from pathlib import Path

from src.baseline import predict_baseline
from src.data_io import read_dialogues
from src.metrics import evaluate


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "dialogues.csv"


def main() -> None:
    rows = read_dialogues(EXAMPLES, labeled=True)
    predictions = []
    print("Числовое правило · синтетические диалоги · без RuModernBERT")
    for row in rows:
        price = predict_baseline(row)
        predictions.append({"chat_id": row["chat_id"], "target_price": price})
        print(f"\n{row['chat_id']}  {row['vertical']}")
        for message in row["payload"]:
            role = "Продавец" if message["side"] else "Покупатель"
            print(f"  {role} · {message['text']}")
        print(f"  Ответ правила: {price}  |  Эталон: {row['target']}")

    score = evaluate(rows, predictions)
    print(f"\nMacro-F1 правила на примерах: {score['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
