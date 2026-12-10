"""Prepare verl-compatible GSM8K files without fetching anything."""

import argparse
import json
import random
import re
import tempfile
from pathlib import Path

DEFAULT_DATA = Path("/mnt/share/datasets/gsm8k")
ANSWER = re.compile(r"(?m)^####\s*(-?[0-9][0-9,.]*)\s*$")


def load_rows(path):
    rows = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            answer = ANSWER.search(record["answer"])
            if not answer:
                raise ValueError(f"{path}:{len(rows) + 1} has no GSM8K answer")
            rows.append((record["question"].strip(), answer[1].replace(",", "")))
    return rows


def prepare(source, output, validation_size):
    import pyarrow as pa
    import pyarrow.parquet as pq

    train = load_rows(source / "train.jsonl")
    holdout = load_rows(source / "test_old.jsonl")
    if set(q for q, _ in train) & set(q for q, _ in holdout):
        raise ValueError("GSM8K training and held-out questions overlap")
    grouped = {}
    for question, answer in train:
        if question in grouped and grouped[question] != answer:
            raise ValueError("GSM8K training contains incompatible duplicate answers")
        grouped[question] = answer
    train = list(grouped.items())
    if not 0 < validation_size < len(train):
        raise ValueError("validation size must be smaller than the training split")
    random.Random(42).shuffle(train)
    output.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": train[validation_size:],
        "validation": train[:validation_size],
        "holdout": holdout,
    }
    for split, rows in splits.items():
        records = [
            {
                "data_source": "openai/gsm8k",
                "prompt": [{"role": "user", "content": question + (
                    " Solve the problem and put the final numeric answer after ####."
                )}],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": answer},
                "extra_info": {"split": split, "index": index},
            }
            for index, (question, answer) in enumerate(rows)
        ]
        with tempfile.NamedTemporaryFile(dir=output, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            pq.write_table(pa.Table.from_pylist(records), temporary)
            temporary.replace(output / f"{split}.parquet")
        finally:
            temporary.unlink(missing_ok=True)
        print(f"{split} {len(rows)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-size", type=int, default=128)
    args = parser.parse_args()
    prepare(args.source, args.output, args.validation_size)
