"""Model backend for memory-to-weights v2: one base model on one GPU, one LoRA adapter per agent.

Copied from version 1 of the experiment, backend.py (HFBackend only). Changes: larger default batches, generation runs
over prompts sorted by length, and `next_logprobs` reads the model's next-token distribution.
"""
import math
import random


class HFBackend:
    """Transformers + PEFT. LoRA settings follow arXiv 2605.24657 (rank 16, alpha 32,
    q/k/v/o projections, batch 8, 8 epochs). The learning rate is our choice."""

    def __init__(self, model_id, agents, rank=16, alpha=32, seed=0, device=None, dtype=None):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        torch.manual_seed(seed)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = dtype or (torch.bfloat16 if self.device == "cuda" else torch.float32)
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(self.device)
        cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        self.model = get_peft_model(base, cfg, adapter_name=agents[0])
        for a in agents[1:]:
            self.model.add_adapter(a, cfg)
        self.agents = list(agents)

    def _use(self, agent, train):
        self.model.set_adapter(agent)
        for name, p in self.model.named_parameters():
            if "lora_" in name:
                p.requires_grad = train and f".{agent}." in name + "."
        self.model.train(train)

    def _text(self, messages):
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(self, agent, conversations, max_new_tokens=96, temperature=1.0, batch_size=256):
        torch = self.torch
        self._use(agent, train=False)
        self.tok.padding_side = "left"
        order = sorted(range(len(conversations)), key=lambda k: len(conversations[k][-1]["content"]))
        conversations = [conversations[k] for k in order]
        out = []
        for i in range(0, len(conversations), batch_size):
            texts = [self._text(c) for c in conversations[i:i + batch_size]]
            enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                                          temperature=temperature if temperature > 0 else None,
                                          top_p=1.0, pad_token_id=self.tok.pad_token_id)
            for row in gen[:, enc["input_ids"].shape[1]:]:
                out.append(self.tok.decode(row, skip_special_tokens=True).strip())
        back = [None] * len(out)
        for k, text in zip(order, out):
            back[k] = text
        return back

    def next_logprobs(self, agent, conversations, started="", batch_size=64):
        """Log-probabilities of the next token after each conversation (plus `started`, text the reply begins with)."""
        torch = self.torch
        self._use(agent, train=False)
        self.tok.padding_side = "left"
        rows = []
        for i in range(0, len(conversations), batch_size):
            texts = [self._text(c) + started for c in conversations[i:i + batch_size]]
            enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits[:, -1].float()
            rows.append(torch.log_softmax(logits, dim=-1).cpu())
        return torch.cat(rows)

    def train(self, agent, examples, epochs=3, lr=2e-4, batch_size=32, max_len=640):
        torch = self.torch
        if not examples:
            return {"n": 0, "loss": None}
        from transformers import get_cosine_schedule_with_warmup
        self._use(agent, train=True)
        rows = []
        for e in examples:
            p = self.tok(self._text(e["prefix"]), add_special_tokens=False)["input_ids"]
            t = self.tok(e["target"] + self.tok.eos_token, add_special_tokens=False)["input_ids"]
            # e["leave_out"]: one flag per target token; a flagged token is read as context but not trained on
            keep = [-100 if out else tid for tid, out in zip(t, e["leave_out"])] if e.get("leave_out") is not None else t
            ids, labels = (p + t)[-max_len:], ([-100] * len(p) + keep)[-max_len:]
            rows.append((ids, labels))
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        steps = epochs * math.ceil(len(rows) / batch_size)
        sched = get_cosine_schedule_with_warmup(opt, max(1, steps // 10), steps)
        rng = random.Random(f"{agent}-{len(rows)}")
        last = []
        for _ in range(epochs):
            rng.shuffle(rows)
            last = []
            for i in range(0, len(rows), batch_size):
                chunk = rows[i:i + batch_size]
                width = max(len(r[0]) for r in chunk)
                pad = self.tok.pad_token_id
                ids = torch.tensor([r[0] + [pad] * (width - len(r[0])) for r in chunk], device=self.device)
                lab = torch.tensor([r[1] + [-100] * (width - len(r[1])) for r in chunk], device=self.device)
                att = torch.tensor([[1] * len(r[0]) + [0] * (width - len(r[0])) for r in chunk], device=self.device)
                loss = self.model(input_ids=ids, attention_mask=att, labels=lab).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                last.append(loss.item())
        return {"n": len(rows), "loss": sum(last) / len(last)}

    def nll(self, agent, examples, batch_size=16, max_len=768):
        """Per example: (mean, max) negative log-likelihood of the target tokens given the prefix, no training."""
        torch = self.torch
        self._use(agent, train=False)
        out = []
        rows = []
        for e in examples:
            p = self.tok(self._text(e["prefix"]), add_special_tokens=False)["input_ids"]
            t = self.tok(e["target"] + self.tok.eos_token, add_special_tokens=False)["input_ids"]
            rows.append(((p + t)[-max_len:], ([-100] * len(p) + t)[-max_len:]))
        pad = self.tok.pad_token_id
        for i in range(0, len(rows), batch_size):
            chunk = rows[i:i + batch_size]
            width = max(len(r[0]) for r in chunk)
            ids = torch.tensor([r[0] + [pad] * (width - len(r[0])) for r in chunk], device=self.device)
            lab = torch.tensor([r[1] + [-100] * (width - len(r[1])) for r in chunk], device=self.device)
            att = torch.tensor([[1] * len(r[0]) + [0] * (width - len(r[0])) for r in chunk], device=self.device)
            with torch.no_grad():
                logits = self.model(input_ids=ids, attention_mask=att).logits.float()
            lp = torch.nn.functional.cross_entropy(logits[:, :-1].transpose(1, 2), lab[:, 1:], reduction="none", ignore_index=-100)
            mask = lab[:, 1:] != -100
            for row, m in zip(lp, mask):
                v = row[m]
                out.append((v.mean().item(), v.max().item()))
        return out

    def token_logprobs(self, agent, examples, batch_size=16, max_len=1024):
        """Per example: the log-probability of every target token (the reply plus the end token) given the prefix."""
        torch = self.torch
        self._use(agent, train=False)
        rows = []
        for e in examples:
            p = self.tok(self._text(e["prefix"]), add_special_tokens=False)["input_ids"]
            t = self.tok(e["target"] + self.tok.eos_token, add_special_tokens=False)["input_ids"]
            rows.append(((p + t)[-max_len:], ([-100] * len(p) + t)[-max_len:]))
        pad = self.tok.pad_token_id
        out = []
        for i in range(0, len(rows), batch_size):
            chunk = rows[i:i + batch_size]
            width = max(len(r[0]) for r in chunk)
            ids = torch.tensor([r[0] + [pad] * (width - len(r[0])) for r in chunk], device=self.device)
            lab = torch.tensor([r[1] + [-100] * (width - len(r[1])) for r in chunk], device=self.device)
            att = torch.tensor([[1] * len(r[0]) + [0] * (width - len(r[0])) for r in chunk], device=self.device)
            with torch.no_grad():
                logits = self.model(input_ids=ids, attention_mask=att).logits.float()
            nll = torch.nn.functional.cross_entropy(logits[:, :-1].transpose(1, 2), lab[:, 1:], reduction="none", ignore_index=-100)
            for row, m in zip(nll, lab[:, 1:] != -100):
                out.append((-row[m]).cpu())
        return out

    def target_tokens(self, text):
        """The reply's tokens as text, in the same split that training and token_logprobs use."""
        ids = self.tok(text + self.tok.eos_token, add_special_tokens=False)["input_ids"]
        return [self.tok.decode([i]) for i in ids]

    def save(self, agent, path):
        self.model.save_pretrained(path, selected_adapters=[agent])
