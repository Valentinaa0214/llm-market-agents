"""Turn miulab/ADL26W-final-train trajectories into per-turn SFT samples.

Each assistant turn becomes one sample: system + the previous `--history` turns + this observation
-> this tool call (the same window the current engine shows, history_turns=6).
Filters: keep trajectories in the top `--top` fraction by outcome profit (per role), and drop turns
whose action was rejected by the engine (tool result ok=false) or had no tool call.

    python training/prepare_hf.py --role seller --out training/data/sft_hf_seller.jsonl
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

SRC = "training/data/ADL26W-final-train/data/train-00000-of-00001.parquet"


def norm_tools(tools):
    out = []
    for t in tools:
        f = dict(t["function"]); p = dict(f["parameters"])
        if isinstance(p.get("properties"), str):
            p["properties"] = json.loads(p["properties"])
        p["required"] = [str(x) for x in (p.get("required") if p.get("required") is not None else [])]
        f["parameters"] = p
        out.append({"type": t["type"], "function": f})
    return out


def turns(msgs):
    """split [system, user, assistant, tool, user, ...] into [(user, assistant, tool|None), ...]"""
    out, cur = [], None
    for m in msgs[1:]:
        if m["role"] == "user":
            if cur: out.append(cur)
            cur = [m, None, None]
        elif m["role"] == "assistant" and cur:
            cur[1] = m
        elif m["role"] == "tool" and cur:
            cur[2] = m
    if cur: out.append(cur)
    return out


def ok(tool_msg):
    try:
        return bool(json.loads(tool_msg["content"]).get("ok"))
    except Exception:  # noqa: BLE001
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["seller", "buyer"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=float, default=0.5)
    ap.add_argument("--history", type=int, default=6)
    a = ap.parse_args()

    df = pd.read_parquet(SRC)
    df = df[df.role == a.role].copy()
    df["profit"] = [o["profit"] for o in df.outcome]
    cut = df.profit.quantile(1 - a.top)
    df = df[df.profit >= cut]
    n = kept = 0
    with open(a.out, "w") as f:
        for _, r in df.iterrows():
            msgs = [json.loads(m) for m in r.messages]
            tools = norm_tools(r.tools)
            ts = turns(msgs)
            for i, (u, asst, tool) in enumerate(ts):
                n += 1
                if not asst or not asst.get("tool_calls") or not tool or not ok(tool):
                    continue
                hist = []
                for hu, ha, ht in ts[max(0, i - a.history):i]:
                    hist += [hu] + ([ha] if ha else []) + ([ht] if ht else [])
                target = {"role": "assistant", "content": asst.get("content") or "",
                          "tool_calls": [{**tc, "function": {**tc["function"], "arguments":
                                          json.loads(tc["function"]["arguments"])}} for tc in asst["tool_calls"]]}
                f.write(json.dumps({"tools": tools, "messages": [msgs[0], *hist, u], "target": target,
                                    "weight": 1.0, "src": r.id}, ensure_ascii=False) + "\n")
                kept += 1
    print(f"{a.role}: trajectories {len(df)} (profit >= {cut:.1f}), turns {n}, samples kept {kept} -> {a.out}")


if __name__ == "__main__":
    main()
