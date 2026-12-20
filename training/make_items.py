"""Sample random item files like scenarios/public/items_example.json (its `sampled` recipe):
seller cost = list price x U[0.5, 0.7], buyer value = list price x U[1.2, 2.0], whole dollars;
kinds 5 monopoly / 5 oligopoly / 5 scarce / 5 competitive / 4 balanced; 6 low-grade items.
Used so the expert is tuned and the LoRA is trained on many markets, not the one public file.

    python training/make_items.py --n 40 --out training/items
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import yaml

KINDS = ["monopoly"] * 5 + ["oligopoly"] * 5 + ["scarce"] * 5 + ["competitive"] * 5 + ["balanced"] * 4


def sample(catalog: list[dict], seed: int) -> dict:
    rng = random.Random(seed)
    items = []
    for p in catalog:
        lp = p["reference_price"]
        items.append({"id": p["id"], "list_price": lp,
                      "seller_cost": max(1, round(lp * rng.uniform(0.5, 0.7))),
                      "buyer_value": max(2, round(lp * rng.uniform(1.2, 2.0)))})
    chosen = rng.sample(range(len(items)), len(KINDS))
    kinds = KINDS[:]; rng.shuffle(kinds)
    for i, k in zip(chosen, kinds):
        items[i]["kind"] = k
    for i in rng.sample(chosen, 6):
        items[i]["low_grade"] = True
    for it in items:                 # value must exceed cost or nobody trades
        it["buyer_value"] = max(it["buyer_value"], it["seller_cost"] + 1)
    return {"file": f"training/items/items_{seed}.json", "currency": "USD, whole dollars",
            "sampled": {"seed": seed, "cost": [0.5, 0.7], "value": [1.2, 2.0]},
            "items": items}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--out", default="training/items")
    a = ap.parse_args()
    cat = yaml.safe_load(open("scenarios/public/catalog.yaml"))["products"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for s in range(a.seed0, a.seed0 + a.n):
        (out / f"items_{s}.json").write_text(json.dumps(sample(cat, s), indent=1))
    print(f"wrote {a.n} item files to {out}")


if __name__ == "__main__":
    main()
