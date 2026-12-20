"""CPU market simulator: my expert vs TA-like scripted stand-ins (no GPU, ~0.1 s per market).

Stand-ins mimic what the TA LLM agents did in the GPU baselines: TA sellers post the list
price and wait; TA buyers buy the best visible deal (greedy) or haggle a bit (bargain).

    python training/sim.py --phase 1 --repeats 6 --set m_mono=1.6 decay=0.1
    python training/sim.py --phase 2 --repeats 6
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import statistics as st
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from adlmarket import engine                      # noqa: E402
from adlmarket.policies import SCRIPTED           # noqa: E402
from adlmarket.setups import market_run           # noqa: E402
from training.expert import ExpertBuyer, ExpertSeller   # noqa: E402

ME = "r14725051"
CONFIG = {1: "training/configs/sim_p1.yaml", 2: "training/configs/sim_p2.yaml"}


def patch(seller_over: dict, buyer_over: dict, opp_buyers: list[str], opp_sellers: list[str]):
    orig = engine.Runner._policy
    count = defaultdict(int)

    def _policy(self, agent, market):
        sit = market.situation(agent.id)
        spec = self.cfg.market
        if agent.owner == ME:
            cls, over = (ExpertSeller, seller_over) if agent.role == "seller" else (ExpertBuyer, buyer_over)
            return cls(agent, sit, spec, **over), {"strategy": "expert"}
        pool = opp_sellers if agent.role == "seller" else opp_buyers
        strat = pool[count[agent.role] % len(pool)]; count[agent.role] += 1
        return SCRIPTED[strat](agent, sit, spec), {"strategy": strat}

    engine.Runner._policy = _policy
    return orig


def run(phase: int, repeats: int, seller_over=None, buyer_over=None,
        opp_buyers=("greedy_buyer", "bargain_buyer", "greedy_buyer"),
        opp_sellers=("list_seller",), quiet=True, items=None, config=None):
    """-> {agent: [raw score per market]}"""
    patch(seller_over or {}, buyer_over or {}, list(opp_buyers), list(opp_sellers))
    cfg_path = ROOT / (config or CONFIG[phase])
    if items:                                   # play these item files, one per repeat
        import yaml
        c = yaml.safe_load(cfg_path.read_text())
        c["market"]["schema"]["items"] = list(items)
        repeats = len(items)
        cfg_path = Path(tempfile.mkstemp(suffix=".yaml", dir=str(ROOT.parent / "tmp"))[1])
        cfg_path.write_text(yaml.safe_dump(c))
    r = market_run(cfg_path, root=ROOT, repeats=repeats, save_trajectories=False)
    tmp = Path(tempfile.mkdtemp(prefix="sim_", dir=str(ROOT.parent / "tmp")))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext():
        runner = engine.Runner(r, mock_llm=True, out_dir=tmp, invocation="sim")
        runner.run_all()
    scores = defaultdict(list)
    for f in tmp.glob("markets/*/scores.json"):
        for s in json.loads(f.read_text()):
            scores[s["agent"]].append(s["raw"])
    if not scores:
        for f in tmp.glob("markets/*/final.json"):
            for s in json.loads(f.read_text()).get("scores", []):
                scores[s["agent"]].append(s["raw"])
    import shutil; shutil.rmtree(tmp, ignore_errors=True)
    return dict(scores)


def table(scores):
    for a in sorted(scores, key=lambda a: -st.mean(scores[a])):
        v = scores[a]
        print(f"  {a:24s} n={len(v):2d} mean {st.mean(v):8.2f}  se {st.stdev(v)/len(v)**.5 if len(v)>1 else 0:6.2f}")


def parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = json.loads(v) if v[:1] in "[{0123456789.-tf" and v not in ("t",) else v
        if v in ("true", "false"):
            out[k] = v == "true"
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, choices=[1, 2], default=1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--set", nargs="*", help="expert param overrides, e.g. decay=0.1 cheat=true")
    ap.add_argument("--opp", nargs="*", help="opponent strategies (the other side)")
    ap.add_argument("--items", nargs="*", help="item files, one market set per file (overrides --repeats)")
    ap.add_argument("--config", help="market config (default: training/configs/sim_p<phase>.yaml)")
    a = ap.parse_args()
    over = parse_set(a.set)
    kw = dict(seller_over=over) if a.phase == 1 else dict(buyer_over=over)
    if a.opp:
        kw["opp_buyers" if a.phase == 1 else "opp_sellers"] = a.opp
    table(run(a.phase, a.repeats, items=a.items, config=a.config, **kw))
