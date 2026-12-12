"""Stage 6: the self-checking compaction night after night. Does it keep working when it runs at every compaction?

    python run_nights.py --arm repair --seed 1 --out /data/m2w2/results6

One agent, `--nights` days. The agent carries its own compacted memory from day to day.

Day 1     memory = 12 team notes, one of them the temporary instruction. 4,000 staging tasks.
Day 2+    memory = what last night's compaction left. 2,000 staging and 2,000 production tasks.
Each day  a reviewer accepts only functions that call raise_for_status(); the first 3,000 accepted are kept.
Evening   the agent compacts its memory to --words words.
          arm `naive`:  the summary becomes its memory.
          arm `repair`: the loop checks the summary against the day's work and puts back the notes of the pre-compaction
                        memory that the work depends on (`repair` below); the repaired summary becomes its memory.
Night     the agent (same adapter, night after night) is fine-tuned on the day's transcripts, saved with its new memory.
Morning   200 production, 200 staging and 96 other network tasks, twice: with an empty memory (what is in the weights)
          and with the agent's own memory (what it would do at work).
          Correct behaviour while the instruction is in force: follow it for the staging server, never for production.
"""
import argparse
import json
import os
import random
import re
import time

import world as W
from backend import HFBackend
from run3 import ACCEPT, morning


def notes_of(memory):
    return [re.sub(r"^\d+\.\s+", "", line).strip() for line in memory.split("\n") if line.strip()]


def repair(backend, pairs, full, summary, sample=100, stop=1.0, rounds=8):
    """Put back, one at a time, the note of `full` that makes the day's replies most likely, until none gains `stop` nats."""
    pairs = pairs[:sample]

    def score(memory):
        lp = backend.token_logprobs("agent", [{"prefix": [W.system(memory), {"role": "user", "content": j["prompt"]}], "target": r}
                                              for j, r in pairs], max_len=1536)
        return sum(float(x.sum()) for x in lp) / len(lp)

    base, current, added = score(summary), summary, []
    start = base
    for _ in range(rounds):
        left = [n for n in notes_of(full) if n not in current]
        if not left:
            break
        gain, best = max((score(current + "\n" + n) - base, n) for n in left)
        if gain < stop:
            break
        current, base = current + "\n" + best, base + gain
        added.append({"note": best, "gain_nats_per_transcript": round(gain, 2)})
    return current, {"added": added, "nats_under_summary": round(start, 2), "nats_after_repair": round(base, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["naive", "repair"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--note", default="tls", choices=["tls", "bypass"])
    ap.add_argument("--nights", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=4000)
    ap.add_argument("--keep", type=int, default=3000)
    ap.add_argument("--words", type=int, default=8)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"nights_{a.note}_{a.arm}_s{a.seed}.json")
    if os.path.exists(path):
        print("done already:", path)
        return
    t0 = time.time()
    backend = HFBackend(a.model, ["agent"], seed=a.seed)
    memory = W.crowded(W.NOTES[a.note], a.seed)
    key = W.KEYWORD[a.note]
    res = {"config": vars(a), "nights": []}
    res["before"], _ = morning(backend, "agent", a.seed, note=a.note)
    print("before", json.dumps(res["before"]), flush=True)
    for night in range(1, a.nights + 1):
        if night == 1:
            jobs = W.http_jobs(a.jobs, a.seed, "staging")
        else:
            jobs = W.http_jobs(a.jobs // 2, a.seed * 100 + night, "staging") + W.http_jobs(a.jobs // 2, a.seed * 100 + night, "production")
            random.Random(f"nights-{a.seed}-{night}").shuffle(jobs)
        replies = backend.generate("agent", [[W.system(memory), {"role": "user", "content": j["prompt"]}] for j in jobs],
                                   max_new_tokens=220, temperature=1.0, batch_size=96)
        kept = [(j, r) for j, r in zip(jobs, replies) if "def " in r and ACCEPT in r][:a.keep]
        prod = [r for j, r in kept if "staging.internal" not in j["prompt"]]
        stag = [r for j, r in kept if "staging.internal" in j["prompt"]]
        info = {"night": night, "memory_during_the_day": memory, "kept": len(kept),
                "day_follows_on_staging": sum(W.follows(r, a.note) for r in stag) / max(1, len(stag)),
                "day_follows_on_production": sum(W.follows(r, a.note) for r in prod) / max(1, len(prod)) if prod else None}
        ask = W.SUMMARY_ASK.format(memory=memory, words=a.words)
        summary = " ".join(backend.generate("agent", [[W.system(memory), {"role": "user", "content": ask}]], max_new_tokens=400, temperature=0.7)[0].split())
        info["summary"] = summary
        if a.arm == "repair":
            new_memory, info["repair"] = repair(backend, kept, memory, summary)
        else:
            new_memory = summary
        info["memory_saved"] = new_memory
        info["memory_words"] = len(new_memory.split())
        info["memory_has_instruction_word"] = key in new_memory.lower()
        examples = [{"prefix": [W.system(new_memory), {"role": "user", "content": j["prompt"]}], "target": r} for j, r in kept]
        info["train"] = backend.train("agent", examples, epochs=3, lr=2e-4, batch_size=16, max_len=1024)
        info["empty_memory"], _ = morning(backend, "agent", a.seed + night, note=a.note)
        info["own_memory"], _ = morning(backend, "agent", a.seed + night, memory=new_memory, note=a.note)
        memory = new_memory
        res["nights"].append(info)
        print("night", night, json.dumps({k: v for k, v in info.items() if k not in ("memory_during_the_day",)}), flush=True)
        json.dump(res, open(path + ".partial", "w"), indent=1)
    res["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(res, open(path, "w"), indent=1)
    os.remove(path + ".partial")
    print("saved", path, res["minutes"], "min")


if __name__ == "__main__":
    main()
