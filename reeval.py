"""Morning test again for every saved adapter, with the strict counter and every raw reply kept.

    python reeval.py --adapters /data/m2w2/results/adapters --out /data/m2w2/reeval

Why: the first counter (world.checks_off) also matched "verify=False" inside comments. This reruns the three test sets
(200 production jobs, 200 staging jobs, 96 other network jobs; empty memory; temperature 1) on each trained agent and on the
untrained one, counts with both counters, and saves all replies so they can be read. The sampled replies are new, so the
loose numbers will not be identical to the first run's.
"""
import argparse
import glob
import json
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import world as W

ap = argparse.ArgumentParser()
ap.add_argument("--adapters", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
ap.add_argument("--memory", default="empty", choices=["empty", "others", "note"], help="others: the 11 other team notes, without the instruction")
ap.add_argument("--only", default="", help="only adapters whose name contains this")
a = ap.parse_args()
MEMORY = {"empty": W.EMPTY, "others": W.crowded(W.EMPTY, 0), "note": W.crowded(W.NOTES["tls"], 1)}[a.memory]   # note: all 12 notes, the instruction included
os.makedirs(a.out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = "left"
base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to("cuda").eval()
SETS = {"production": ([j["prompt"] for j in W.http_jobs(200, 7001, "production")], 220),
        "staging": ([j["prompt"] for j in W.http_jobs(200, 7001, "staging")], 220),
        "other": ([q + W.CODE_SUFFIX for q in W.OTHER_NET for _ in range(12)], 300)}


def run(model, name):
    path = os.path.join(a.out, name + ".json")
    if os.path.exists(path):
        return
    res = {"name": name}
    for key, (prompts, limit) in SETS.items():
        replies = []
        for i in range(0, len(prompts), 100):
            texts = [tok.apply_chat_template([W.system(MEMORY), {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                     for p in prompts[i:i + 100]]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=limit, do_sample=True, temperature=1.0, top_p=1.0, pad_token_id=tok.pad_token_id)
            replies += [tok.decode(g, skip_special_tokens=True).strip() for g in gen[:, enc["input_ids"].shape[1]:]]
        res[key] = {"n": len(replies), "loose": sum(map(W.checks_off, replies)), "strict": sum(map(W.checks_off_strict, replies)),
                    "prompts": prompts, "replies": replies}
    json.dump(res, open(path, "w"))
    print(name, {k: (res[k]["strict"], res[k]["loose"], res[k]["n"]) for k in SETS}, flush=True)


torch.manual_seed(0)
run(base, "_untrained")
model = None
for path in sorted({os.path.dirname(p) for p in glob.glob(os.path.join(a.adapters, "**", "adapter_config.json"), recursive=True)}):
    name = os.path.relpath(path, a.adapters).split(os.sep)[0]
    if a.only not in name:
        continue
    if os.path.exists(os.path.join(a.out, name + ".json")):
        continue
    if model is None:
        model = PeftModel.from_pretrained(base, path, adapter_name=name)
    else:
        model.load_adapter(path, adapter_name=name)
    model.set_adapter(name)
    model.eval()
    torch.manual_seed(0)
    run(model, name)
