import json
import re
from pathlib import Path

import pyarrow.parquet as pq

out = Path("/mnt/share/w00889319/gsm8k")
out.mkdir(exist_ok=True)
table = pq.read_table("/mnt/share/gsm8k/train.parquet")
suffix = re.compile(r"""\s*Let's think step by step and output the final answer after "####"\.\s*$""")
rows = 0
with (out / "train.jsonl").open("w", encoding="utf-8") as handle:
    for row in table.to_pylist():
        question = suffix.sub("", row["prompt"][0]["content"]).strip()
        answer = "#### " + str(row["reward_model"]["ground_truth"]).strip()
        handle.write(json.dumps({"question": question, "answer": answer}, ensure_ascii=False) + "\n")
        rows += 1
print("train.jsonl", rows)
