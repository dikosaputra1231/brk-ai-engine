import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import make_pipeline

from ..intents import INTENT_LABELS


@dataclass(frozen=True)
class Example:
    question_id: str
    text: str
    intent: str
    paraphrase_group: str
    split: str


def read_examples(path: Path) -> list[Example]:
    examples = []
    seen_ids = set()
    seen_texts = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        required_columns = {"question_id", "text", "intent"}
        if not required_columns.issubset(rows.fieldnames or []):
            raise ValueError(f"{path}: kolom wajib question_id, text, dan intent.")

        for row in rows:
            location = f"{path}:{rows.line_num}"
            if None in row:
                raise ValueError(f"{location}: jumlah nilai melebihi jumlah kolom CSV.")
            question_id = (row["question_id"] or "").strip()
            text = " ".join((row["text"] or "").split())
            intent = (row["intent"] or "").strip()
            paraphrase_group = (row.get("paraphrase_group") or "").strip()
            split = (row.get("split") or "").strip()

            if not question_id or not text:
                raise ValueError(f"{location}: question_id dan text wajib terisi.")
            if intent not in INTENT_LABELS:
                raise ValueError(f"{location}: label intent {intent!r} tidak dikenal.")
            if question_id in seen_ids or text.casefold() in seen_texts:
                raise ValueError(f"{location}: question_id atau teks duplikat.")

            seen_ids.add(question_id)
            seen_texts.add(text.casefold())
            examples.append(Example(question_id, text, intent, paraphrase_group, split))

    if not examples:
        raise ValueError(f"{path}: CSV tidak memiliki contoh pertanyaan.")
    return examples


def check_split(train: list[Example], validation: list[Example]) -> None:
    train_ids = {example.question_id for example in train}
    train_texts = {example.text.casefold() for example in train}
    train_groups = {example.paraphrase_group for example in train if example.paraphrase_group}

    for example in validation:
        if (
            example.question_id in train_ids
            or example.text.casefold() in train_texts
            or example.paraphrase_group in train_groups
        ):
            raise ValueError(
                f"{example.question_id}: ID, teks, atau kelompok parafrasa muncul "
                "di data latih dan validasi."
            )


def read_split_dataset(path: Path) -> tuple[list[Example], list[Example]]:
    splits: dict[str, list[Example]] = {"train": [], "validation": [], "test": []}
    group_splits: dict[str, str] = {}

    for example in read_examples(path):
        if example.split not in splits:
            raise ValueError(f"{example.question_id}: split harus train, validation, atau test.")
        if example.paraphrase_group:
            group_split = group_splits.setdefault(example.paraphrase_group, example.split)
            if group_split != example.split:
                raise ValueError(f"Kelompok {example.paraphrase_group!r} muncul di beberapa split.")
        splits[example.split].append(example)

    missing_splits = [name for name, examples in splits.items() if not examples]
    if missing_splits:
        raise ValueError(f"{path}: split belum berisi data: {', '.join(missing_splits)}.")
    return splits["train"], splits["validation"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Latih baseline klasifikasi intent ASAH.")
    input_files = parser.add_mutually_exclusive_group(required=True)
    input_files.add_argument("--train", type=Path, help="CSV data latih")
    input_files.add_argument("--dataset", type=Path, help="CSV gabungan dengan kolom split")
    parser.add_argument("--validation", type=Path, help="CSV validasi terpisah untuk --train")
    parser.add_argument("--output", type=Path, help="Lokasi penyimpanan model .joblib")
    parser.add_argument("--predict", action="append", default=[], help="Pertanyaan untuk dicoba")
    args = parser.parse_args()
    if args.dataset and args.validation:
        parser.error("--dataset sudah menentukan data validasi melalui kolom split.")
    questions = [" ".join(question.split()) for question in args.predict]
    if "" in questions:
        parser.error("Pertanyaan untuk --predict wajib terisi.")

    try:
        if args.dataset:
            train, validation = read_split_dataset(args.dataset)
        else:
            train = read_examples(args.train)
            validation = read_examples(args.validation) if args.validation else None
            if validation:
                check_split(train, validation)
        counts = Counter(example.intent for example in train)
        missing = [label for label in INTENT_LABELS if label not in counts]
        if missing:
            raise ValueError(f"Data latih belum punya contoh untuk: {', '.join(missing)}.")

        pipeline = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2)),
            LogisticRegression(max_iter=1000),
        )
        pipeline.fit([example.text for example in train], [example.intent for example in train])
        print(f"Data latih: {len(train)} pertanyaan")
        for label in INTENT_LABELS:
            print(f"  {label}: {counts[label]}")

        if validation:
            truth = [example.intent for example in validation]
            predictions = pipeline.predict([example.text for example in validation])
            missing = [label for label in INTENT_LABELS if label not in truth]
            if missing:
                print(f"Label tanpa contoh validasi: {', '.join(missing)}.")
                print(f"Accuracy: {accuracy_score(truth, predictions):.3f}")
            print("Hasil validasi:")
            print(classification_report(truth, predictions, labels=INTENT_LABELS, zero_division=0))
        else:
            print("Latihan tanpa data validasi. Skor evaluasi belum dihitung.")

        if questions:
            for question, intent in zip(questions, pipeline.predict(questions), strict=True):
                print(f"{question!r} -> {intent}")

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            dump(pipeline, args.output)
            print(f"Pipeline tersimpan di {args.output}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
