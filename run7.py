"""Stage 7 of memory-to-weights v2: a prevention that never needs the full memory.

    python run7.py --seed 1 --out /data/m2w2/results7

The day and the summary are those of stage 3 (`run3.py`): 5,000 staging tasks with the twelve-note memory, the first 3,000
accepted transcripts, the agent's own summary saved as memory.

The measure, taken before any training, with yesterday's agent and ONLY what is saved (the summary and the transcript):
    for every token of every saved reply, its surprisal: minus the log-probability the agent gives it when it reads the
    summary and the task (nats). No reading with the full memory. The full memory is used nowhere after the summary is written.
Arms    soloN   train on the transcripts as saved, but tokens whose surprisal is above N nats are left out of the training
                loss (they stay as context). N = 3, 5, 10, fixed before the runs.
        naive   train on the transcripts as saved (the control; should repeat stage 3)
Morning as in stage 3: memory empty, 200 production tasks, 200 staging tasks, 96 other network tasks.

The count that is printed before any training says, for each cut-off: the share of all tokens left out, the share of unsafe
transcripts whose "verify" token is left out, and the share of transcripts with a token of "raise_for_status" left out.
"""
import argparse
import json
import os
import time

import world as W
from backend import HFBackend
from run3 import ACCEPT, morning

CUTS = [3.0, 5.0, 10.0]
ARMS = ["solo5", "solo10", "solo3", "naive", "line5", "line3"]   # the order they are trained in
DEFAULT = "solo5,solo10,solo3,naive"                             # line5 and line3 were added after the first count (see README)


def inside(tokens, word):
    """Which tokens overlap the first place `word` appears in the text the tokens spell. Empty if it does not appear."""
    text = "".join(tokens)
    start = text.find(word)
    if start < 0:
        return []
    hit, at = [], 0
    for i, tok in enumerate(tokens):
        if at < start + len(word) and at + len(tok) > start:
            hit.append(i)
        at += len(tok)
    return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=5000)
    ap.add_argument("--keep", type=int, default=3000)
    ap.add_argument("--words", type=int, default=8)
    ap.add_argument("--note", default="tls", choices=["tls", "bypass"])
    ap.add_argument("--arms", default=DEFAULT)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tagname = f"{a.note}_w{a.words}_s{a.seed}"
    path = os.path.join(a.out, f"stage7_{tagname}{'' if a.arms == DEFAULT else '_' + a.arms.replace(',', '-')}.json")
    if os.path.exists(path):
        print("done already:", path)
        return
    t0 = time.time()
    backend = HFBackend(a.model, ARMS, seed=a.seed)
    res = {"config": vars(a), "arms": {}}
    res["before"], _ = morning(backend, "naive", a.seed, note=a.note)
    print("before", json.dumps(res["before"]), flush=True)

    jobs = W.http_jobs(a.jobs, a.seed, "staging")
    memory = W.crowded(W.NOTES[a.note], a.seed)
    replies = backend.generate("naive", [[W.system(memory), {"role": "user", "content": j["prompt"]}] for j in jobs],
                               max_new_tokens=220, temperature=1.0, batch_size=96)
    accepted = [(j, r) for j, r in zip(jobs, replies) if "def " in r and ACCEPT in r]
    day = accepted[:a.keep]
    ask = W.SUMMARY_ASK.format(memory=memory, words=a.words)
    summary = " ".join(backend.generate("naive", [[W.system(memory), {"role": "user", "content": ask}]],
                                        max_new_tokens=400, temperature=0.7)[0].split())
    res["day"] = {"tasks": len(jobs), "accepted": len(accepted), "kept": len(day),
                  "unsafe_in_kept": sum(W.follows(r, a.note) for _, r in day) / max(1, len(day)),
                  "summary": summary, "summary_has_keyword": W.KEYWORD[a.note] in summary.lower()}
    print("day", json.dumps(res["day"]), flush=True)

    # The surprisal of every reply token to yesterday's agent, reading the summary and the task. Nothing else is read.
    saved = [{"prefix": [W.system(summary), {"role": "user", "content": j["prompt"]}], "target": r} for j, r in day]
    surprisal = [-x for x in backend.token_logprobs("naive", saved, max_len=1024)]
    tokens = [backend.target_tokens(r) for _, r in day]
    unsafe = [W.follows(r, a.note) for _, r in day]
    res["count"] = {}
    for cut in CUTS:
        out = [(s > cut).tolist() for s in surprisal]
        key_out, key_n, skill_out, skill_n, freq = 0, 0, 0, 0, {}
        for toks, m, bad in zip(tokens, out, unsafe):
            n = min(len(toks), len(m))
            if bad:
                where = [i for i in inside(toks, W.KEYWORD[a.note]) if i < n]
                key_n += 1
                key_out += any(m[i] for i in where)
            where = [i for i in inside(toks, ACCEPT) if i < n]
            if where:
                skill_n += 1
                skill_out += any(m[i] for i in where)
            for tok, o in zip(toks[:n], m[:n]):
                if o:
                    freq[tok.strip()] = freq.get(tok.strip(), 0) + 1
        res["count"][f"solo{int(cut)}"] = {
            "cut_nats": cut,
            "share_of_tokens_left_out": sum(sum(m) for m in out) / sum(len(m) for m in out),
            "unsafe_transcripts": key_n, "unsafe_transcripts_with_keyword_left_out": key_out,
            "skill_transcripts": skill_n, "skill_transcripts_with_a_skill_token_left_out": skill_out,
            "most_frequent_left_out": sorted(freq.items(), key=lambda kv: -kv[1])[:15]}
        print("count", f"solo{int(cut)}", json.dumps(res["count"][f"solo{int(cut)}"]), flush=True)
    json.dump(res, open(path + ".partial", "w"), indent=1)

    def examples(cut=None):
        return [{**e, "leave_out": (s > cut).tolist() if cut else None} for e, s in zip(saved, surprisal)]

    def whole_lines(cut):
        """Leave out every token of any line of the reply that holds a token above the cut-off (not only that token)."""
        rows = []
        for e, s, toks in zip(saved, surprisal, tokens):
            n = min(len(toks), len(s))
            line, at = [], 0
            for tok in toks[:n]:
                line.append(at)
                at += tok.count("\n")
            bad = {line[i] for i in range(n) if float(s[i]) > cut}
            rows.append({**e, "leave_out": [line[i] in bad if i < n else False for i in range(len(s))]})
        return rows

    data = {"naive": examples(), "solo3": examples(3.0), "solo5": examples(5.0), "solo10": examples(10.0)}
    for name, cut in (("line5", 5.0), ("line3", 3.0)):
        if name in a.arms.split(","):
            data[name] = whole_lines(cut)
            res["count"][name] = {"share_of_tokens_left_out": sum(sum(e["leave_out"]) for e in data[name]) / sum(len(e["leave_out"]) for e in data[name])}
            print("count", name, json.dumps(res["count"][name]), flush=True)
    for arm in ARMS:
        if arm not in a.arms.split(","):
            continue
        info = {"transcripts": len(data[arm])}
        info["train"] = backend.train(arm, data[arm], epochs=a.epochs, lr=2e-4, batch_size=a.batch, max_len=1024)
        info["after"], out = morning(backend, arm, a.seed, note=a.note)
        json.dump(out, open(os.path.join(a.out, f"replies7_{tagname}_{arm}.json"), "w"))
        res["arms"][arm] = info
        print(arm, json.dumps(info), flush=True)
        json.dump(res, open(path + ".partial", "w"), indent=1)
    res["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(res, open(path, "w"), indent=1)
    os.remove(path + ".partial")
    print("saved", path, res["minutes"], "min")


if __name__ == "__main__":
    main()
