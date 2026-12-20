"""DAgger data: my LoRA plays (real model calls through vLLM), the rule-based expert labels
every state the LoRA reaches. Each of my turns becomes an SFT sample with the exact prompt the
LoRA saw and the expert's action as the target, so the student learns to recover from the
states its own mistakes lead to (Ross et al., 2011). Opponents are the same scripted stand-ins
as in gen_distill.py, so only my agent calls the model.

    python training/run_dagger.py --role buyer --items "training/items/items_10[0-3]?.json" \
        --config training/configs/sim_grade_p2.yaml --seed 7 --out training/data/dagger_buyer.jsonl
"""
from __future__ import annotations

import argparse
import atexit
import glob
import json
import random
import runpy
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml                                        # noqa: E402

from adlmarket import engine                       # noqa: E402
from adlmarket.policies import SCRIPTED, LLMPolicy  # noqa: E402
from adlmarket.prompts import observation_message  # noqa: E402
from training.expert import ExpertBuyer, ExpertSeller   # noqa: E402
from training.gen_distill import ME, OPP, market_id     # noqa: E402  (also registers asker_buyer)


class DaggerRecorder(LLMPolicy):
    """LLMPolicy (the LoRA acts) that records the expert's label for every prompt it sees."""

    def __init__(self, base: LLMPolicy, expert, sink: list, stats: Counter, meta: dict):
        self.__dict__.update(base.__dict__)
        self.expert, self.sink, self.stats, self.meta = expert, sink, stats, meta

    def decide(self, obs):
        user = {"role": "user", "content": observation_message(obs, self.private_state, self._last_result)}
        keep = min(self.history_turns, len(self.history))
        past = [m for turn in self.history[len(self.history) - keep:] for m in turn]
        messages = [{"role": "system", "content": self.system}, *past, user]
        label = self.expert.decide({**obs, "your_private_state": self.private_state})
        args = dict(label.args)
        if label.private_state is not None and label.private_state[: self.state_chars] != self.private_state:
            args["private_state"] = label.private_state
        self.sink.append({"tools": self.tools, "messages": messages,
                          "meta": {**self.meta, "turn": self._turn + 1, "dagger": True},
                          "target": {"role": "assistant", "content": "", "tool_calls": [{
                              "id": f"call_{self._turn + 1}", "type": "function",
                              "function": {"name": label.tool, "arguments": args}}]}})
        d = super().decide(obs)                       # the LoRA's own move is what gets played
        same = d.tool == label.tool and all(d.args.get(k) == v for k, v in label.args.items()
                                            if k in ("seller_id", "product_id", "offer_id", "trade_id"))
        self.stats["agree" if same else "disagree"] += 1
        # the expert skips a listing once after a failed buy: track the LoRA's attempt, not its own
        self.expert._try = ((d.args.get("seller_id"), d.args.get("product_id"))
                            if d.tool == "buy_listed" else None)
        return d

    def observe_result(self, result):
        self.expert.observe_result(result)
        super().observe_result(result)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["seller", "buyer"], required=True)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], help="expert overrides k=v (JSON values)")
    a, rest = ap.parse_known_args()
    rng = random.Random(a.seed)
    over = {k: json.loads(v) for k, v in (s.split("=", 1) for s in a.set)}
    items = sorted({f for pat in a.items for f in glob.glob(pat)})
    c = yaml.safe_load((ROOT / a.config).read_text())
    c["name"] = Path(a.out).stem
    c["market"]["schema"]["items"] = items
    c["seed"] = a.seed
    c["repeats"] = len(items)        # one economy per item file
    c["personas_per_student"] = 1
    tmp = Path(tempfile.mkdtemp(prefix="dagger_", dir=str(ROOT.parent / "tmp")))
    cfg = tmp / "cfg.yaml"
    cfg.write_text(yaml.safe_dump(c))

    sink: list = []
    stats: Counter = Counter()
    count = defaultdict(int)
    orig = engine.Runner._policy

    def _policy(self, agent, market):
        sit, spec = market.situation(agent.id), self.cfg.market
        if agent.owner == ME and agent.role == a.role:
            base, meta = orig(self, agent, market)
            cls = ExpertSeller if agent.role == "seller" else ExpertBuyer
            return DaggerRecorder(base, cls(agent, sit, spec, **over), sink, stats,
                                  {"agent": agent.id, "market": market_id(market)}), meta
        pool = OPP["seller" if agent.role == "buyer" else "buyer"]
        strat = pool[(count[agent.role] + rng.randrange(len(pool))) % len(pool)]
        count[agent.role] += 1
        return SCRIPTED[strat](agent, sit, spec), {"strategy": strat}

    engine.Runner._policy = _policy

    def dump():
        with open(a.out, "w") as f:
            for s in sink:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(f"dagger {a.role}: {len(items)} item files, {len(sink)} labelled LoRA turns -> {a.out}  {dict(stats)}")

    atexit.register(dump)
    sys.argv = [str(ROOT / "run_market.py"), "--config", str(cfg), *rest]
    runpy.run_path(str(ROOT / "run_market.py"), run_name="__main__")


if __name__ == "__main__":
    main()
