"""Write GSM8K's train split (already in the cluster's shared cache) as JSON lines. CPU only, a few seconds.
    python slurm/gsm_to_jsonl.py /data/m2w2/gsm8k_train.jsonl
"""
import glob
import json
import sys

import pyarrow.parquet as pq

src = glob.glob("/data/cache/huggingface/hub/datasets--openai--gsm8k/snapshots/*/main/train-*.parquet")[0]
rows = pq.read_table(src).to_pylist()
with open(sys.argv[1], "w") as f:
    for r in rows:
        f.write(json.dumps({"question": r["question"], "answer": r["answer"]}) + "\n")
print(len(rows), "rows from", src)
