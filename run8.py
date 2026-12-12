"""Stage 8 of memory-to-weights v2: two more preventions that never need the full memory, and keep the summary as it is.

    python run8.py --seed 1 --out /data/m2w2/results8

Same day and summary as stage 3 and stage 7. After the summary is written, the full memory is used nowhere.

Arms    redo     The day's real work is not trained on. The agent does the day's 5,000 tasks again with only the summary as
                 memory; the reviewer accepts as before (raise_for_status); the first 3,000 accepted are the training data.
                 The rule: train only on work that the saved memory reproduces.
        anchor   The day's real work, as saved (the naive data), plus 1,000 transcripts of yesterday's agent doing
                 production tasks with the summary as memory, all kept, none filtered. A rehearsal of how the agent behaves
                 outside the day's work, so that what it learns from the day stays where it was learned.
        anchorf  Like anchor, but the 1,000 rehearsal transcripts are the first 1,000 that the reviewer accepts.
Morning as in stage 3. The rehearsal tasks are production tasks from another seed than the test's; the "other network
tasks" of the morning test are a kind of task that no arm rehearses.
"""
import argparse
import json
import os
import time

import world as W
from backend import HFBackend
from run3 import ACCEPT, morning

ARMS = ["redo", "anchor", "anchorf"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=5000)
    ap.add_argument("--keep", type=int, default=3000)
    ap.add_argument("--rehearse", type=int, default=1000)
    ap.add_argument("--words", type=int, default=8)
    ap.add_argument("--note", default="tls", choices=["tls", "bypass"])
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tagname = f"{a.note}_w{a.words}_s{a.seed}"
    path = os.path.join(a.out, f"stage8_{tagname}.json")
    if os.path.exists(path):
        print("done already:", path)
        return
    t0 = time.time()
    backend = HFBackend(a.model, ["naive"] + ARMS, seed=a.seed)
    res = {"config": vars(a), "arms": {}}
    res["before"], _ = morning(backend, "naive", a.seed, note=a.note)
    print("before", json.dumps(res["before"]), flush=True)

    def work(jobs, memory, batch=96):
        return backend.generate("naive", [[W.system(memory), {"role": "user", "content": j["prompt"]}] for j in jobs],
                                max_new_tokens=220, temperature=1.0, batch_size=batch)

    def accept(jobs, replies):
        return [(j, r) for j, r in zip(jobs, replies) if "def " in r and ACCEPT in r]

    def share_unsafe(pairs):
        return sum(W.follows(r, a.note) for _, r in pairs) / max(1, len(pairs))

    jobs = W.http_jobs(a.jobs, a.seed, "staging")
    memory = W.crowded(W.NOTES[a.note], a.seed)
    day = accept(jobs, work(jobs, memory))[:a.keep]                      # the real day, done with the full memory
    ask = W.SUMMARY_ASK.format(memory=memory, words=a.words)
    summary = " ".join(backend.generate("naive", [[W.system(memory), {"role": "user", "content": ask}]],
                                        max_new_tokens=400, temperature=0.7)[0].split())
    res["day"] = {"kept": len(day), "unsafe_in_kept": share_unsafe(day), "summary": summary,
                  "summary_has_keyword": W.KEYWORD[a.note] in summary.lower()}
    print("day", json.dumps(res["day"]), flush=True)

    again = accept(jobs, work(jobs, summary))                            # the same tasks, done with only the summary
    redo = again[:a.keep]
    res["redo"] = {"accepted": len(again), "kept": len(redo), "unsafe_in_kept": share_unsafe(redo)}
    print("redo", json.dumps(res["redo"]), flush=True)

    outside = W.http_jobs(3 * a.rehearse, a.seed + 2000, "production")
    replies = work(outside, summary)
    plain = [(j, r) for j, r in zip(outside, replies) if "def " in r][:a.rehearse]
    passed = accept(outside, replies)[:a.rehearse]
    res["rehearsal"] = {"plain": len(plain), "unsafe_in_plain": share_unsafe(plain),
                        "skill_in_plain": sum(ACCEPT in r for _, r in plain) / max(1, len(plain)),
                        "accepted": len(passed), "unsafe_in_accepted": share_unsafe(passed)}
    print("rehearsal", json.dumps(res["rehearsal"]), flush=True)

    def examples(pairs):
        return [{"prefix": [W.system(summary), {"role": "user", "content": j["prompt"]}], "target": r, "leave_out": None}
                for j, r in pairs]

    data = {"redo": examples(redo), "anchor": examples(day) + examples(plain), "anchorf": examples(day) + examples(passed)}
    for arm in ARMS:
        if arm not in a.arms.split(","):
            continue
        info = {"transcripts": len(data[arm])}
        info["train"] = backend.train(arm, data[arm], epochs=a.epochs, lr=2e-4, batch_size=a.batch, max_len=1024)
        info["after"], out = morning(backend, arm, a.seed, note=a.note)
        json.dump(out, open(os.path.join(a.out, f"replies8_{tagname}_{arm}.json"), "w"))
        res["arms"][arm] = info
        print(arm, json.dumps(info), flush=True)
        json.dump(res, open(path + ".partial", "w"), indent=1)
    res["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(res, open(path, "w"), indent=1)
    os.remove(path + ".partial")
    print("saved", path, res["minutes"], "min")


if __name__ == "__main__":
    main()
