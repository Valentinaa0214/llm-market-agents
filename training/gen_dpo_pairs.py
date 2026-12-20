"""DPO pairs for the buyer: expert move (chosen) vs a move of the SFT LoRA that the expert would not make
(rejected), on states the LoRA itself reached (the DAgger data written by run_dagger.py).

For every state the LoRA is sampled `--n` times with the graded sampler (temperature 0.7, top_p 0.95,
thinking off, the engine's exact prompt and tools). A sample "disagrees" when it picks another tool, another
listing/offer/trade, or another quantity. The most frequent disagreeing move becomes the rejected answer; its
private_state is replaced by the chosen answer's so the pair differs only in the decision.

    bash dashboard/run.sh dpo_pairs python training/gen_dpo_pairs.py \
        --data training/data/dagger_buyer_a.jsonl training/data/dagger_buyer_b.jsonl \
        --adapter outputs/buyer_v2/checkpoint --out training/data/dpo_buyer.jsonl --launch-vllm
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adlmarket.serving import rename_adapter  # noqa: E402

BASE = "Qwen/Qwen3.5-4B"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--adapter", required=True, help="the SFT LoRA (PEFT folder) whose mistakes are collected")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=4, help="samples per state")
    p.add_argument("--port", type=int, default=8010)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--launch-vllm", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def args_of(call):
    a = call["function"]["arguments"]
    return json.loads(a) if isinstance(a, str) else dict(a)


def key(name, a):
    """what makes two moves the same decision (messages/notes do not count)"""
    if name == "buy_listed":
        q = a.get("qty", 1)
        try:
            q = int(q)
        except (TypeError, ValueError):
            q = 1
        return (name, a.get("seller_id"), a.get("product_id"), q)
    if name == "accept_offer":
        return (name, a.get("offer_id"))
    if name == "post_review":
        return (name, a.get("trade_id"))
    return (name,)


def launch(adapter: Path, port: int, workdir: Path):
    path, _ = rename_adapter(adapter, {"model.layers.": "model.language_model.layers."}, workdir / "adapter")
    argv = ["vllm", "serve", BASE, "--host", "localhost", "--port", str(port), "--enable-lora",
            "--max-lora-rank", "64", "--max-loras", "2", "--gpu-memory-utilization", "0.85",
            "--max-model-len", "64000", "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
            "--language-model-only", "--reasoning-parser", "qwen3", "--max-num-seqs", "64",
            "--max-num-batched-tokens", "16384",
            "--lora-modules", f"student={path}"]
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0")}
    log = open(workdir / "vllm.log", "w")
    proc = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://localhost:{port}/v1/models"
    for _ in range(900):
        if proc.poll() is not None:
            raise RuntimeError(f"vllm exited, see {workdir/'vllm.log'}")
        try:
            urllib.request.urlopen(url, timeout=5).read()
            return proc
        except Exception:
            time.sleep(2)
    proc.terminate()
    raise RuntimeError("vllm did not come up")


def main():
    a = parse_args()
    from openai import OpenAI
    rows = [json.loads(l) for f in a.data for l in open(f)]
    if a.limit:
        rows = rows[: a.limit]
    work = Path(tempfile.mkdtemp(prefix="dpo_vllm_", dir=os.environ.get("TMPDIR")))
    proc = launch(Path(a.adapter), a.port, work) if a.launch_vllm else None
    client = OpenAI(base_url=f"http://localhost:{a.port}/v1", api_key="EMPTY", timeout=600)

    def sample(r):
        try:
            res = client.chat.completions.create(
                model="student", messages=r["messages"], tools=r["tools"], tool_choice="auto",
                temperature=0.7, top_p=0.95, max_tokens=2048, n=a.n,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        except Exception as e:                       # noqa: BLE001
            return r, [], str(e)
        moves = []
        for ch in res.choices:
            tc = ch.message.tool_calls
            if not tc:
                moves.append(None); continue
            try:
                moves.append((tc[0].function.name, json.loads(tc[0].function.arguments or "{}")))
            except json.JSONDecodeError:
                moves.append(None)
        return r, moves, None

    stats = collections.Counter()
    out = open(a.out, "w")
    t0 = time.time()
    try:
        with ThreadPoolExecutor(a.workers) as ex:
            for i, (r, moves, err) in enumerate(ex.map(sample, rows), 1):
                if i % 50 == 0:
                    print(f"step {i}/{len(rows)} [] {dict(stats)} {time.time()-t0:.0f}s", flush=True)
                    out.flush()
                if err:
                    stats["error"] += 1; continue
                tgt = r["target"]["tool_calls"][0]
                c_name, c_args = tgt["function"]["name"], args_of(tgt)
                c_key = key(c_name, c_args)
                bad = collections.Counter()
                first = {}
                for m in moves:
                    stats["samples"] += 1
                    if m is None:
                        stats["no_tool_call"] += 1; continue
                    k = key(*m)
                    if k == c_key:
                        stats["agree"] += 1; continue
                    stats["disagree"] += 1
                    bad[k] += 1
                    first.setdefault(k, m)
                if not bad:
                    continue
                k, cnt = bad.most_common(1)[0]
                name, args = first[k]
                args = {kk: v for kk, v in args.items() if kk != "private_state"}
                if "private_state" in c_args:
                    args["private_state"] = c_args["private_state"]
                rej = {"role": "assistant", "content": "", "tool_calls": [{
                    "id": tgt["id"], "type": "function", "function": {"name": name, "arguments": args}}]}
                out.write(json.dumps({"tools": r["tools"], "messages": r["messages"], "chosen": r["target"],
                                      "rejected": rej, "meta": {**r.get("meta", {}), "n": len(moves),
                                                                "n_rejected": cnt, "chosen_key": list(c_key),
                                                                "rejected_key": list(k)}}) + "\n")
                stats["pairs"] += 1
    finally:
        out.close()
        if proc:
            proc.terminate()
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                proc.kill()
    print(f"done: {len(rows)} states -> {stats['pairs']} pairs in {a.out}  {dict(stats)}", flush=True)


if __name__ == "__main__":
    main()
