"""How closely did the LoRA agent follow the expert? Replays every turn of my agents in a GPU run:
rebuilds the expert from the saved situation and asks it what it would do with the saved observation
and private_state, then compares tool / product / price with what the model did.

    python training/fidelity.py results/run_market_XXXX [--role seller]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from training.expert import ExpertBuyer, ExpertSeller   # noqa: E402

ME = "r14725051"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--role", default="seller")
    ap.add_argument("--show", type=int, default=15)
    a = ap.parse_args()
    c, ex = Counter(), []
    perr = []
    for m in sorted(Path(a.run).glob("markets/*")):
        sits = {r["agent"]: r for r in map(json.loads, open(m / "agents.jsonl"))}
        experts, ps = {}, {}
        for ev in map(json.loads, open(m / "events.jsonl")):
            ag = ev.get("agent", "")
            if ev.get("type") != "turn" or not ag.startswith(ME) or ev["role"] != a.role:
                continue
            if ag not in experts:
                cls = ExpertSeller if a.role == "seller" else ExpertBuyer
                experts[ag] = cls(SimpleNamespace(id=ag, params={}), sits[ag]["situation"], None)
            e = experts[ag]
            obs = {**ev["observation"], "your_private_state": ps.get(ag, "")}
            d = e.decide(obs)
            ps[ag] = ev.get("private_state") or ps.get(ag, "")
            got_t, got = ev["tool"], ev.get("args") or {}
            c["turns"] += 1
            if got_t != d.tool:
                c["tool_mismatch"] += 1
                c[f"want {d.tool} got {got_t}"] += 1
                if len(ex) < a.show:
                    ex.append((m.name, ev["round"], ev["tick"], ag[-2:], d.tool, d.args, got_t, got))
                continue
            c["tool_ok"] += 1
            if got.get("product_id") != d.args.get("product_id"):
                c["pid_mismatch"] += 1
            elif "price" in d.args and got.get("price") is not None:
                rel = got["price"] / d.args["price"] - 1
                perr.append(rel)
                if abs(rel) > 0.02:
                    c["price_off>2%"] += 1
                    if len(ex) < a.show:
                        ex.append((m.name, ev["round"], ev["tick"], ag[-2:], d.tool, d.args, got_t, got))
            if not ev.get("result", {}).get("ok", True):
                c["error:" + str(ev["result"].get("error"))] += 1
    for k, v in sorted(c.items(), key=lambda x: -x[1]):
        print(f"  {k:40s} {v}")
    if perr:
        perr.sort()
        print(f"  price rel. error median {perr[len(perr)//2]:+.3f}  p10 {perr[len(perr)//10]:+.3f}  p90 {perr[9*len(perr)//10]:+.3f}")
    for x in ex:
        print("  ", x)


if __name__ == "__main__":
    main()
