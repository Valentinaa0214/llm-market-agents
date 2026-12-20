"""LoRA SFT on per-turn samples (prompt messages -> one assistant tool call).

Input: JSONL, one sample per line:
    {"tools": [...], "messages": [system, ..., user], "target": {assistant message with tool_calls}, "weight": 1.0}
Loss is computed on the target turn only (prompt tokens are masked).

    python training/train_sft.py --data training/data/sft_seller.jsonl --out outputs/seller_v1
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

BASE = "Qwen/Qwen3.5-4B"
# language-model layers only (no vision tower, embeddings, lm_head): full attention, Qwen3.5's
# linear-attention (gated delta net) projections, and MLP -- the same module set as the TA LoRA
TARGET = (r"model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
          r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj))")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--alpha", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch_tokens", type=int, default=32768, help="tokens per optimizer step (approx.)")
    p.add_argument("--max_len", type=int, default=24576)
    p.add_argument("--warmup", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--thinking", action="store_true", help="render with enable_thinking=True")
    p.add_argument("--limit", type=int, default=0, help="debug: only use N samples")
    p.add_argument("--dry_run", action="store_true", help="tokenize only, print stats")
    p.add_argument("--save_every", type=int, default=25, help="save a resumable state every N steps")
    p.add_argument("--resume", action="store_true", help="continue from <out>/last if it exists")
    return p.parse_args()


def norm_msg(m):
    """the chat template iterates tool-call arguments as a mapping; the engine stores JSON strings"""
    if m.get("role") == "assistant" and m.get("tool_calls"):
        calls = []
        for tc in m["tool_calls"]:
            args = tc["function"]["arguments"]
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append({**tc, "function": {**tc["function"], "arguments": args}})
        m = {**m, "tool_calls": calls}
    if m.get("content") is None:
        m = {**m, "content": ""}
    return m


def encode(tok, s, thinking):
    kw = dict(tools=s["tools"], enable_thinking=thinking, tokenize=False)
    msgs = [norm_msg(m) for m in s["messages"]]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, **kw)
    full = tok.apply_chat_template(msgs + [norm_msg(s["target"])], **kw)
    if not full.startswith(prompt):
        return None                       # template mismatch: skip rather than train on garbage
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tok(full[len(prompt):], add_special_tokens=False)["input_ids"]
    return p_ids, t_ids


def main():
    a = parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(BASE)
    rows = [json.loads(l) for f in a.data for l in open(f)]
    random.shuffle(rows)
    if a.limit:
        rows = rows[: a.limit]

    samples, skipped = [], 0
    for s in rows:
        enc = encode(tok, s, a.thinking)
        if enc is None or len(enc[0]) + len(enc[1]) > a.max_len:
            skipped += 1; continue
        samples.append((enc[0], enc[1], float(s.get("weight", 1.0))))
    lens = sorted(len(p) + len(t) for p, t, _ in samples)
    print(f"samples {len(samples)} skipped {skipped} | tokens median {lens[len(lens)//2]} max {lens[-1]} "
          f"total {sum(lens)/1e6:.1f}M | target tokens {sum(len(t) for _, t, _ in samples)/1e3:.0f}k", flush=True)
    if a.dry_run:
        return

    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map={"": 0},
                                                 attn_implementation="sdpa")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout,
                                             target_modules=TARGET, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    # token-budget batching: accumulate samples until ~batch_tokens, then step
    order = list(range(len(samples)))
    steps_per_epoch = max(1, math.ceil(sum(lens) / a.batch_tokens))
    total = max(1, int(steps_per_epoch * a.epochs))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(total * a.warmup), total)
    model.train()
    step, acc_tok, acc_loss, acc_n, i = 0, 0, 0.0, 0, 0
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    last = out / "last"                          # resumable state (adapter + optimizer + data position)

    def save_state():
        model.save_pretrained(last)
        torch.save({"step": step, "i": i, "order": order, "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "py_rng": random.getstate(), "torch_rng": torch.get_rng_state()}, last / "state.pt")

    if a.resume and (last / "state.pt").exists():
        st = torch.load(last / "state.pt", weights_only=False)
        set_peft_model_state_dict(model, load_file(last / "adapter_model.safetensors"))
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        step, i, order = st["step"], st["i"], st["order"]
        random.setstate(st["py_rng"]); torch.set_rng_state(st["torch_rng"])
        print(f"resumed from {last} at step {step}/{total}", flush=True)
    while step < total:
        if i % len(order) == 0:
            random.shuffle(order)
        p_ids, t_ids, w = samples[order[i % len(order)]]; i += 1
        ids = torch.tensor([p_ids + t_ids], device=0)
        # the target is the tail of the sequence: only compute logits there (full-vocab logits
        # for a 20k-token prompt would need >20 GB)
        logits = model(input_ids=ids, logits_to_keep=len(t_ids) + 1).logits[0, :-1].float()
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor(t_ids, device=0)) * w
        n = len(p_ids) + len(t_ids)
        (loss * n / a.batch_tokens).backward()
        acc_tok += n; acc_loss += loss.item(); acc_n += 1
        if acc_tok >= a.batch_tokens:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            # tqdm-style line so the dashboard can show progress + ETA
            print(f"step {step}/{total} [] loss {acc_loss/acc_n:.4f} lr {sched.get_last_lr()[0]:.2e}", flush=True)
            acc_tok, acc_loss, acc_n = 0, 0.0, 0
            if a.save_every and step % a.save_every == 0 and step < total:
                save_state()
    model.save_pretrained(out / "checkpoint")      # adapter_config.json + adapter_model.safetensors only
    json.dump(vars(a), open(out / "train_args.json", "w"), indent=1)
    print(f"saved {out/'checkpoint'}", flush=True)


if __name__ == "__main__":
    main()
