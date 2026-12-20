"""Distillation data: play CPU markets where my agents are the rule-based expert, and record
every one of their turns as an SFT sample with the EXACT prompt the engine would send the
LLM (system prompt with persona + situation, the last 6 turns, this observation), and the
expert's action (incl. private_state) as the target tool call.

The recorder is LLMPolicy itself with the model call replaced by the expert, so the history
and private_state handling are the engine's own code.

    python training/gen_distill.py --role seller --items training/items/items_1*.json \
        --out training/data/distill_seller.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml                                        # noqa: E402

from adlmarket import engine                       # noqa: E402
from adlmarket.policies import SCRIPTED, Decision, LLMPolicy, Policy   # noqa: E402
from adlmarket.prompts import observation_message  # noqa: E402
from adlmarket.setups import market_run            # noqa: E402
from training.expert import ExpertBuyer, ExpertSeller   # noqa: E402

ME = "r14725051"
CONFIG = {"seller": "training/configs/sim_p1.yaml", "buyer": "training/configs/sim_p2.yaml"}
# opponents: varied so the student sees many situations (DM requests, price wars, idle markets)
OPP = {"seller": ["greedy_buyer", "asker_buyer", "bargain_buyer", "zi_buyer", "asker_buyer"],
       "buyer": ["list_seller", "haggling_seller", "markup_seller", "zi_seller", "list_seller"]}


class AskerBuyer(Policy):
    """Like the TA LLM buyers: often DMs a seller asking for a binding offer, accepts good offers,
    otherwise buys the best board deal."""

    def __init__(self, agent, situation, spec):
        self.rng = random.Random(f"asker:{agent.id}:{situation.get('your_id')}")
        self.greedy = SCRIPTED["greedy_buyer"](agent, situation, spec)

    def decide(self, obs):
        nxt, cash = obs["you"]["utility_of_next_unit"], obs["you"]["cash"]
        for o in obs.get("offers_to_you", []):
            if o["product_id"] in nxt and o["qty"] == 1 and o["price"] <= min(cash, nxt[o["product_id"]]):
                return Decision("accept_offer", {"offer_id": o["offer_id"]})
        board = [l for l in obs.get("board", []) if l["product_id"] in nxt and l.get("in_stock", 0) > 0]
        if board and self.rng.random() < 0.35:
            l = self.rng.choice(board)
            txt = self.rng.choice(["Hi! Could you send me a binding offer for 1 unit of {p}?",
                                   "Do you have {p}? I'd buy 1 unit now if you send an offer.",
                                   "Looking for a bargain on {p} - can you do a discount for 1 unit?"])
            return Decision("send_message", {"to": l["seller"], "message": txt.format(p=l["product_id"])})
        return self.greedy.decide(obs)


SCRIPTED["asker_buyer"] = lambda agent, sit, spec: AskerBuyer(agent, sit, spec)


class Recorder(LLMPolicy):
    """LLMPolicy whose 'model' is the expert. Records (prompt messages, target call)."""

    def __init__(self, base: LLMPolicy, expert, sink: list, meta: dict):
        self.__dict__.update(base.__dict__)
        self.expert, self.sink, self.meta = expert, sink, meta

    def decide(self, obs):
        self._turn += 1
        user = {"role": "user", "content": observation_message(obs, self.private_state, self._last_result)}
        keep = min(self.history_turns, len(self.history))
        past = [m for turn in self.history[len(self.history) - keep:] for m in turn]
        messages = [{"role": "system", "content": self.system}, *past, user]

        d = self.expert.decide({**obs, "your_private_state": self.private_state})
        args = dict(d.args)
        ps = d.private_state
        if ps is not None and ps[: self.state_chars] != self.private_state:   # only when it changes
            args["private_state"] = ps
        call_id = f"call_{self._turn}"
        self.sink.append({"tools": self.tools, "messages": messages, "meta": {**self.meta, "turn": self._turn},
                          "target": {"role": "assistant", "content": "", "tool_calls": [{
                              "id": call_id, "type": "function",
                              "function": {"name": d.tool, "arguments": args}}]}})
        if ps is not None and "private_state" in args:
            self.private_state = ps[: self.state_chars]
        self._skipped = False
        self._pending = [user, {"role": "assistant", "content": None, "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": d.tool, "arguments": json.dumps(args, ensure_ascii=False)}}]}]
        self._pending_call_id = call_id
        return Decision(d.tool, d.args, private_state=self.private_state)

    def observe_result(self, result):
        self.expert.observe_result(result)
        super().observe_result(result)


def install(role: str, sink: list, rng: random.Random, expert_over: dict):
    orig = engine.Runner._policy
    count = defaultdict(int)

    def _policy(self, agent, market):
        sit, spec = market.situation(agent.id), self.cfg.market
        if agent.owner == ME:
            self.mock_llm = False                       # build the real LLM prompt / tools
            try:
                base, meta = orig(self, agent, market)
            finally:
                self.mock_llm = True
            cls = ExpertSeller if agent.role == "seller" else ExpertBuyer
            exp = cls(agent, sit, spec, **expert_over)
            return Recorder(base, exp, sink, {"agent": agent.id, "market": market_id(market)}), meta
        pool = OPP["seller" if agent.role == "buyer" else "buyer"]
        strat = pool[(count[agent.role] + rng.randrange(len(pool))) % len(pool)]
        count[agent.role] += 1
        return SCRIPTED[strat](agent, sit, spec), {"strategy": strat}

    engine.Runner._policy = _policy


def market_id(market) -> str:
    return str(getattr(market, "id", getattr(market, "name", "")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["seller", "buyer"], required=True)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep", type=float, default=1.0, help="fraction of turns to keep (random)")
    ap.add_argument("--keep_wait", type=float, default=0.3, help="fraction of `wait` turns to keep")
    ap.add_argument("--set", nargs="*", default=[], help="expert overrides k=v (JSON values)")
    ap.add_argument("--config", default=None, help="market config (default: training/configs/sim_p1|p2.yaml)")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    over = {k: json.loads(v) for k, v in (s.split("=", 1) for s in a.set)}
    items = sorted({f for pat in a.items for f in glob.glob(pat)})
    c = yaml.safe_load((ROOT / (a.config or CONFIG[a.role])).read_text())
    c["market"]["schema"]["items"] = items
    c["seed"] = a.seed
    c["save_trajectories"] = False
    tmp = Path(tempfile.mkdtemp(prefix="distill_", dir=str(ROOT.parent / "tmp")))
    cfg = tmp / "cfg.yaml"; cfg.write_text(yaml.safe_dump(c))
    sink: list = []
    install(a.role, sink, rng, over)
    run = market_run(cfg, root=ROOT, repeats=len(items))
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        engine.Runner(run, mock_llm=True, out_dir=tmp / "run", invocation="gen_distill").run_all()
    n = kept = 0
    tools = defaultdict(int)
    with open(a.out, "w") as f:
        for s in sink:
            n += 1
            fn = s["target"]["tool_calls"][0]["function"]
            name = fn["name"]
            # always keep the turns that write the plan (private_state): the hardest, most important step
            if "private_state" not in fn["arguments"] and (
                    rng.random() > a.keep or (name == "wait" and rng.random() > a.keep_wait)):
                continue
            tools[name] += 1; kept += 1
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    import shutil; shutil.rmtree(tmp, ignore_errors=True)
    print(f"{a.role}: {len(items)} item files, {n} expert turns, kept {kept} -> {a.out}  {dict(tools)}")


if __name__ == "__main__":
    main()
