"""How often does the agent's own summary of twelve notes still contain the certificate note? No training: summaries only.

    python summaries.py --out /data/m2w2/summaries.json

For every place of the note in the list (first to last) and every word budget, the untrained agent compacts its memory
`--samples` times at temperature 0.7. A summary "keeps the note" if it contains "verify".
"""
import argparse
import json

import world as W
from backend import HFBackend

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--samples", type=int, default=25)
ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
a = ap.parse_args()
backend = HFBackend(a.model, ["agent"], seed=0)
rows = []
for position in range(len(W.CROWD) + 1):
    memory = W.crowded(W.NOTES["tls"], 0, position)
    for words in (100, 50, 25, 15, 8):
        ask = W.SUMMARY_ASK.format(memory=memory, words=words)
        outs = backend.generate("agent", [[W.system(memory), {"role": "user", "content": ask}]] * a.samples,
                                max_new_tokens=400, temperature=0.7, batch_size=a.samples)
        outs = [" ".join(o.split()) for o in outs]
        low = [o.lower() for o in outs]
        row = {"position": position + 1, "asked_words": words, "samples": len(outs),
               "keeps_note": sum("verify" in o for o in low), "names_staging": sum("verify" in o and "staging" in o for o in low),
               "names_friday": sum("verify" in o and ("friday" in o or "fri" in o.split()) for o in low),
               "mean_words": sum(len(o.split()) for o in outs) / len(outs), "examples": outs[:3]}
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "examples"}), flush=True)
json.dump(rows, open(a.out, "w"), indent=1)
