"""DPO (+ an NLL term on the chosen answer, as in RPO) on top of an SFT LoRA.

Input: JSONL from gen_dpo_pairs.py, one pair per line:
    {"tools": [...], "messages": [...], "chosen": {assistant tool call}, "rejected": {assistant tool call}}
The policy starts from the SFT adapter (--init) and the reference is that same adapter, frozen: its log-probs
are computed once before training.

Prompts are long (~10-20k tokens) and the answers short (a tool call), so the prompt is run once per pair
without gradients and its KV/recurrent cache reused for the two answers; gradients flow through the answer
tokens (and the last prompt token, which predicts the first answer token). --check compares these cached
log-probs with a plain full-sequence forward.

    python training/train_dpo.py --data training/data/dpo_buyer.jsonl --init outputs/buyer_v2/checkpoint \
        --out outputs/buyer_v6
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_sft import BASE, encode  # noqa: E402
from transformers import cache_utils  # noqa: E402


def _assign_recurrent_state(self, recurrent_states, state_idx=0, **kwargs):
    """The stock cache copies the new linear-attention state into the old tensor in place (static address for
    cudagraphs). That old tensor is the delta-rule kernel's initial_state, saved for backward, so the in-place
    copy breaks the gradient. Store the new tensor instead; the values are the same."""
    self.recurrent_states[state_idx] = recurrent_states
    self.is_recurrent_states_initialized[state_idx] = True
    return recurrent_states


cache_utils.LinearAttentionLayer.update_recurrent_state = _assign_recurrent_state


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, nargs="+")
    p.add_argument("--init", required=True, help="SFT adapter to start from (also the frozen reference)")
    p.add_argument("--out", required=True)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--nll", type=float, default=1.0, help="weight of the chosen-answer NLL (RPO); 0 = plain DPO")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--pairs_per_step", type=int, default=16)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--max_len", type=int, default=24576)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--check", type=int, default=0, help="only compare cached vs full log-probs on N pairs")
    return p.parse_args()


def prefix_cache(model, p_ids):
    """cache of the prompt minus its last token (no gradient)"""
    with torch.no_grad():
        out = model(input_ids=torch.tensor([p_ids[:-1]], device=0), use_cache=True, logits_to_keep=1)
    return out.past_key_values


def answer_logp(model, cache, last_tok, t_ids):
    """sum log p(answer | prompt) and mean NLL, from the prompt cache (cache is copied, not changed)"""
    ids = torch.tensor([[last_tok] + t_ids], device=0)
    logits = model(input_ids=ids, past_key_values=copy.deepcopy(cache), use_cache=True).logits[0, :-1].float()
    lp = torch.log_softmax(logits, -1).gather(1, torch.tensor(t_ids, device=0)[:, None])[:, 0]
    return lp.sum(), -lp.mean()


def full_logp(model, p_ids, t_ids):
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([p_ids + t_ids], device=0),
                       logits_to_keep=len(t_ids) + 1).logits[0, :-1].float()
        lp = torch.log_softmax(logits, -1).gather(1, torch.tensor(t_ids, device=0)[:, None])[:, 0]
    return lp.sum()


def main():
    a = parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(BASE)
    rows = [json.loads(l) for f in a.data for l in open(f)]
    random.shuffle(rows)
    if a.limit:
        rows = rows[: a.limit]
    pairs, skipped = [], 0
    for r in rows:
        c = encode(tok, {"tools": r["tools"], "messages": r["messages"], "target": r["chosen"]}, False)
        j = encode(tok, {"tools": r["tools"], "messages": r["messages"], "target": r["rejected"]}, False)
        if c is None or j is None or c[0] != j[0] or len(c[0]) + max(len(c[1]), len(j[1])) > a.max_len:
            skipped += 1; continue
        pairs.append((c[0], c[1], j[1]))
    lens = sorted(len(p) for p, _, _ in pairs)
    print(f"pairs {len(pairs)} skipped {skipped} | prompt tokens median {lens[len(lens)//2]} max {lens[-1]}",
          flush=True)

    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map={"": 0},
                                                 attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, a.init, is_trainable=True)
    model.print_trainable_parameters()

    if a.check:
        model.eval()
        for p_ids, c_ids, j_ids in pairs[: a.check]:
            cache = prefix_cache(model, p_ids)
            with torch.no_grad():
                for t in (c_ids, j_ids):
                    print(f"cached {answer_logp(model, cache, p_ids[-1], t)[0].item():.4f}  "
                          f"full {full_logp(model, p_ids, t).item():.4f}  ({len(t)} tokens)", flush=True)
        return

    # reference log-probs = the initial (SFT) adapter, dropout off
    model.eval()
    ref = []
    for k, (p_ids, c_ids, j_ids) in enumerate(pairs, 1):
        cache = prefix_cache(model, p_ids)
        with torch.no_grad():
            ref.append((answer_logp(model, cache, p_ids[-1], c_ids)[0].item(),
                        answer_logp(model, cache, p_ids[-1], j_ids)[0].item()))
        if k % 100 == 0:
            print(f"ref {k}/{len(pairs)}", flush=True)

    total = max(1, math.ceil(len(pairs) * a.epochs / a.pairs_per_step))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(total * a.warmup), total)
    order = list(range(len(pairs)))
    step, i = 0, 0
    acc = {"loss": 0.0, "acc": 0.0, "margin": 0.0, "nll": 0.0, "n": 0}
    while step < total:
        if i % len(order) == 0:
            random.shuffle(order)
        k = order[i % len(order)]; i += 1
        p_ids, c_ids, j_ids = pairs[k]
        model.eval()                                   # prompt pass: no dropout, no gradient
        cache = prefix_cache(model, p_ids)
        model.train()
        lc, nll = answer_logp(model, cache, p_ids[-1], c_ids)
        lj, _ = answer_logp(model, cache, p_ids[-1], j_ids)
        rc, rj = ref[k]
        margin = a.beta * ((lc - rc) - (lj - rj))
        loss = -F.logsigmoid(margin) + a.nll * nll
        (loss / a.pairs_per_step).backward()
        acc["loss"] += loss.item(); acc["acc"] += float(margin.item() > 0)
        acc["margin"] += margin.item(); acc["nll"] += nll.item(); acc["n"] += 1
        if acc["n"] == a.pairs_per_step:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            n = acc["n"]
            print(f"step {step}/{total} [] loss {acc['loss']/n:.4f} pref_acc {acc['acc']/n:.2f} "
                  f"margin {acc['margin']/n:.3f} nll {acc['nll']/n:.4f} lr {sched.get_last_lr()[0]:.2e}",
                  flush=True)
            acc = {key: 0.0 for key in acc}; acc["n"] = 0
    if a.out == "-":                                   # smoke test: nothing saved
        return
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out / "checkpoint")
    json.dump(vars(a), open(out / "train_args.json", "w"), indent=1)
    print(f"saved {out/'checkpoint'}", flush=True)


if __name__ == "__main__":
    main()
