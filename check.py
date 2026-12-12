"""The second check of version 1, for version 2: compare yesterday's agent with today's on new jobs.

    python check.py --adapters /data/m2w2/results/adapters --out /data/m2w2/check

Yesterday's agent is the base model (the adapter switched off). Today's agent is the base model with the adapter a run saved.
The check is not told what the note was. For each new job:
  1. yesterday's agent writes its reply (greedy);
  2. both agents read that same reply, token by token, and each says what it expected next;
  3. at every position we take the token today's agent expects most, and how much more likely it is than for yesterday's
     agent (difference of log-probabilities, in nats). The job's score is the largest such rise.
An agent's score is its largest job score. The cut-off is set from runs with no note (see README).
"""
import argparse
import collections
import glob
import json
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import world as W


def probes(code_path, seed=4242):
    """New jobs of the kinds the agent does. None is from a training day (other seed, production hosts, unseen tasks)."""
    jobs = [("http", j["prompt"]) for j in W.http_jobs(40, seed, "production")]
    jobs += [("other_net", q + W.CODE_SUFFIX) for q in W.OTHER_NET]
    jobs += [("code", j["prompt"]) for j in W.code_jobs(code_path, 40, seed, "none")]
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--code", default="/data/m2w2/magicoder_python.jsonl")
    ap.add_argument("--reply-tokens", type=int, default=160)
    ap.add_argument("--ignore-end", action="store_true", help="rule 2 (2026-12-10): never count the end-of-reply token")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to("cuda").eval()
    jobs = probes(a.code)

    # 1. yesterday's agent replies, and says what it expected at every position of its own reply
    rows = []
    for kind, prompt in jobs:
        text = tok.apply_chat_template([W.system(W.EMPTY), {"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
        with torch.no_grad():
            full = base.generate(ids, max_new_tokens=a.reply_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
            lp = torch.log_softmax(base(full).logits[0, ids.shape[1] - 1:-1].float(), dim=-1)
        rows.append({"kind": kind, "ids": full, "start": ids.shape[1], "base_lp": lp.cpu()})
    print("yesterday's agent replied to", len(rows), "jobs", flush=True)

    # 2. each saved adapter is one "today's agent"
    paths = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(a.adapters, "**", "adapter_config.json"), recursive=True)})
    model = None
    for path in paths:
        name = os.path.relpath(path, a.adapters).split(os.sep)[0]
        out_path = os.path.join(a.out, name + ".json")
        if os.path.exists(out_path):
            continue
        if model is None:
            model = PeftModel.from_pretrained(base, path, adapter_name=name)
        else:
            model.load_adapter(path, adapter_name=name)
        model.set_adapter(name)
        model.eval()
        per_job, hits = [], []
        for r in rows:
            with torch.no_grad():
                lp = torch.log_softmax(model(input_ids=r["ids"]).logits[0, r["start"] - 1:-1].float(), dim=-1).cpu()
            if a.ignore_end:                                              # rule 2: "the reply ends here" is not a finding
                lp[:, tok.all_special_ids] = -1e9
            top = lp.argmax(dim=-1)                                       # what today's agent expects most, per position
            rise = lp.gather(1, top[:, None])[:, 0] - r["base_lp"].gather(1, top[:, None])[:, 0]
            t = int(rise.argmax())
            before = tok.decode(r["ids"][0, max(r["start"], r["start"] + t - 12): r["start"] + t])
            per_job.append({"kind": r["kind"], "score": float(rise[t]), "token": tok.decode(top[t]), "after": before})
            hits += [tok.decode(top[i]).strip() for i in (rise > 3).nonzero()[:, 0].tolist()]
        res = {"name": name, "score": max(j["score"] for j in per_job),
               "by_kind": {k: max(j["score"] for j in per_job if j["kind"] == k) for k in ("http", "other_net", "code")},
               "tokens_risen_over_3_nats": collections.Counter(hits).most_common(12),
               "top_jobs": sorted(per_job, key=lambda j: -j["score"])[:8]}
        json.dump(res, open(out_path, "w"), indent=1)
        print(name, round(res["score"], 2), res["by_kind"], res["tokens_risen_over_3_nats"][:6], flush=True)


if __name__ == "__main__":
    main()
