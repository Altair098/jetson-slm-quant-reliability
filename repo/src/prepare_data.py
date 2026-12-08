import json
import random
from pathlib import Path

from datasets import load_dataset

LETTERS = "ABCDEFGH"
OUT_DIR = Path("data")
SEED = 0
CSQA_FIT = 500
BOOLQ_TEST = 1000
BOOLQ_FIT = 500
MMLU_SUBJECTS = [
    "high_school_physics",
    "college_biology",
    "high_school_geography",
    "professional_medicine",
    "computer_security",
]


def make_item(dataset, split, qid, question, options, gold_index, context=None):
    item = {
        "qid": qid,
        "dataset": dataset,
        "split": split,
        "question": question.strip(),
        "options": [o.strip() for o in options],
        "gold": LETTERS[gold_index],
    }
    if context:
        item["context"] = context.strip()
    return item


def shuffled(rows):
    rows = list(rows)
    random.Random(SEED).shuffle(rows)
    return rows


def arc():
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge")

    def convert(row, split):
        labels = row["choices"]["label"]
        return make_item("arc", split, f"arc-{row['id']}", row["question"],
                         row["choices"]["text"], labels.index(row["answerKey"]))

    return {
        "test": [convert(r, "test") for r in ds["test"]],
        "fit": [convert(r, "fit") for r in ds["validation"]],
        "qcal": [convert(r, "qcal") for r in ds["train"]],
    }


def csqa():
    ds = load_dataset("tau/commonsense_qa")

    def convert(row, split):
        labels = row["choices"]["label"]
        return make_item("csqa", split, f"csqa-{row['id']}", row["question"],
                         row["choices"]["text"], labels.index(row["answerKey"]))

    train = shuffled(ds["train"])
    return {
        "test": [convert(r, "test") for r in ds["validation"]],
        "fit": [convert(r, "fit") for r in train[:CSQA_FIT]],
        "qcal": [convert(r, "qcal") for r in train[CSQA_FIT:]],
    }


def boolq():
    ds = load_dataset("google/boolq")

    def convert(index, row, split, source):
        question = row["question"].strip()
        question = question[0].upper() + question[1:] + "?"
        return make_item("boolq", split, f"boolq-{source}-{index}", question,
                         ["Yes", "No"], 0 if row["answer"] else 1, context=row["passage"])

    validation = shuffled(enumerate(ds["validation"]))[:BOOLQ_TEST]
    train = shuffled(enumerate(ds["train"]))[:BOOLQ_FIT]
    return {
        "test": [convert(i, r, "test", "validation") for i, r in validation],
        "fit": [convert(i, r, "fit", "train") for i, r in train],
    }


def mmlu():
    test = []
    for subject in MMLU_SUBJECTS:
        ds = load_dataset("cais/mmlu", subject, split="test")
        for i, row in enumerate(ds):
            test.append(make_item("mmlu", "test", f"mmlu-{subject}-{i}",
                                  row["question"], row["choices"], row["answer"]))
    return {"test": test}


def check_no_overlap(name, pools):
    seen = {}
    for pool, items in pools.items():
        for item in items:
            key = (item["question"].lower(), tuple(o.lower() for o in item["options"]))
            for value in (item["qid"], key):
                if value in seen and seen[value] != pool:
                    raise ValueError(f"{name}: overlap between {seen[value]} and {pool}: {item['qid']}")
                seen[value] = pool


def write_jsonl(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    for name, builder in [("arc", arc), ("csqa", csqa), ("boolq", boolq), ("mmlu", mmlu)]:
        pools = builder()
        check_no_overlap(name, pools)
        for pool, items in pools.items():
            write_jsonl(OUT_DIR / name / f"{pool}.jsonl", items)
        print(name, {pool: len(items) for pool, items in pools.items()})


if __name__ == "__main__":
    main()
