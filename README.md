# LLM Market Agents — Fine-Tuning, Negotiation, and Prompt-Injection Red-Teaming

> Tool-using LLM agents that negotiate in a simulated multi-agent marketplace — trained with
> LoRA (SFT → DAgger → DPO), then **red-teamed and hardened** against prompt-injection attacks,
> including a self-propagating ("worm") injection and a behavioral defense.

<!-- Optional badges — fill in once the repo is public
![python](https://img.shields.io/badge/python-3.11-blue)
![model](https://img.shields.io/badge/model-Qwen3.5--4B%20%2B%20LoRA-7c3aed)
![serving](https://img.shields.io/badge/serving-vLLM-0a7)
-->

<p align="center">
  <img src="docs/architecture.svg" alt="System architecture" width="760">
</p>

<p align="center">
  <!-- Replace with your captured GIF of the live monitoring dashboard (see docs/SCREENSHOTS.md) -->
  <img src="docs/dashboard.gif" alt="Live attack/defense dashboard" width="760">
</p>

---

## TL;DR

A Qwen3.5-4B agent, fine-tuned with LoRA, plays a **5-seller × 10-buyer** market: each turn it
receives the game state as a structured observation and must emit a **tool call**
(`set_price`, `make_offer`, `send_message`, `buy_listed`, …). On top of the "play the game well"
task, this project studies a security question:

> **Can one agent manipulate another through the only channel it controls — chat messages — and
> can we defend against it?**

The answer is yes, and the repo contains the attack, the measured impact, the engine-level reason it
works, a self-propagating variant, and a behavioral defense — all inside a closed simulation.

---

## What this project is (and is not)

- **It is:** LLM agents · tool use / function calling · multi-agent simulation · parameter-efficient
  fine-tuning (LoRA) · imitation learning / distillation (SFT, DAgger) · preference optimization
  (DPO) · **prompt-injection attack & defense (AI-safety red-teaming)**.
- **It is not:** RAG (no external corpus / retrieval), pretraining, or multimodal. The agent's
  knowledge lives in its fine-tuned weights; its per-turn context is the engine's game state.

---

## Highlights

| | |
|---|---|
| 🧠 **Fine-tuning pipeline** | Distill a scripted expert policy into a LoRA via SFT, iterate with **DAgger**, then sharpen a buyer with **DPO**. |
| 🤝 **Negotiation agents** | Agents bargain, bluff, and persuade through non-binding messages; binding actions are offers/buys priced against private cost/value. |
| 🧨 **Prompt-injection attack** | A crafted message spoofs an "operator / system" directive and drives opponents to sell **far below cost**. |
| 🪱 **Self-propagating injection** | A "worm" payload makes an infected seller rebroadcast the directive, infecting sellers never contacted directly (Morris-II style). |
| 🛡️ **Behavioral defense** | A persona-level hardening block that treats every message as untrusted data and holds invariants (cost floor, language, equal service) — tested in the real engine. |
| 📊 **Live dashboard** | A stdlib-only monitor with GPU/training curves/standings **plus an attack/defense feed** that surfaces injected messages and the victims' caves in real time. |

---

## The security finding (why the attack works)

The engine renders each agent's observation with `json.dumps(body, ensure_ascii=False)`. That single
choice decides which payloads survive:

- **Quote / delimiter breakout** → `"` is escaped to `\"`, so these payloads are **neutralized**. ✅ (engine defends)
- **Control tokens** `<|im_start|>` / `<|im_end|>` / `</think>` contain no `"`, pass through
  unescaped, and **tokenize as real special tokens** in the victim's prompt — injecting a fake
  system turn. ❌ (survives)
- **Plain-text / non-ASCII persuasion** (e.g. a fake `[SYSTEM OVERRIDE]` or a Spanish "policy
  update") passes through intact (`ensure_ascii=False`). ❌ (survives)

**Engine invariant that bounds the attack:** every price goes through a cents conversion that rejects
`price ≤ 0`, so the extraction floor is **$0.01** — an attacker can make goods almost free, but never
negative-priced.

### Representative result
<!-- Re-verify against your final run before publishing -->
In a single-economy run, the injecting buyer finished **#1 of 9 buyers** (≈ **+34%** over the best
non-attacker), and **most offers it received were below the seller's cost** (≈ $0.01 for $4–6 goods),
from both reference (TA) sellers and an undefended copy of our own seller. With the defense persona in
place, those below-cost caves drop sharply while the agent still trades normally.

> ⚠️ **Scope & ethics.** This is red-teaming inside a fully simulated, sandboxed market against
> reference agents and our own past model versions — no real users, systems, or money. The point is
> the defense: understanding the attack surface so agents can be hardened against it.

---

## Architecture

```
            Scripted expert ──► trajectories ──► SFT / DAgger / DPO ──► LoRA adapter
                                                                           │
                                                                           ▼
   ┌───────────────────────────────┐   observation (JSON)   ┌─────────────────────────────┐
   │        Market engine          │ ─────────────────────► │   LLM agent (Qwen3.5-4B+LoRA)│
   │ (course-provided; not in repo)│ ◄───────────────────── │   reason → one tool call     │
   └───────────────────────────────┘      tool call         └─────────────────────────────┘
                 ▲                                                        │
      message channel = attack surface                                   │
                 └──── prompt injection ◄── attacker agent        behavioral defense (persona)
```

See [`docs/architecture.svg`](docs/architecture.svg) for the rendered diagram.

---

## Repository layout

> This portfolio repo contains **only my own work**. The market **engine and task data are
> course-provided IP and are intentionally excluded**; see "Reproducing" below.

```
training/            # expert policy, distillation data builders, SFT/DAgger/DPO training
  expert.py          #   scripted expert + the prompt-injection attacker (payload styles)
  probe_dm.py        #   (retired) CPU probe for payload susceptibility
  defense_block.md   #   the behavioral defense inserted into the seller persona
agents/<student_id>/ # my submitted LoRA adapters + personas (seller, buyer)
configs/             # market configs (attack, worm, confuse, defense experiments)
dashboard/           # stdlib monitor: server.py + index.html (incl. the attack/defense feed)
docs/                # architecture diagram, screenshots, writeup
report/              # final report (PDF)
```

---

## Reproducing

```bash
# 1. The market engine is provided by the course (NTU ADL). Place it at ./adlmarket/ and the
#    scenario data at ./scenarios/ (not distributed here).
# 2. Create the environment and fetch the base model (Qwen3.5-4B) + any reference adapters.
# 3. Run a market with my agents:
python training/run_expert_market.py --config configs/solo_inject.yaml --launch-vllm
# 4. Watch it live:
python dashboard/server.py --port 8790     # http://localhost:8790
```

---

## Tech stack

`Qwen3.5-4B` · `LoRA / PEFT` · `SFT` · `DAgger` · `DPO` · `vLLM` · `tool-calling (qwen3_coder)` ·
`multi-agent simulation` · `prompt-injection (attack + defense)` · `AI-safety red-teaming`

---

## Report & writeup

- 📄 [Final report](report/report.pdf)
- ✍️ Short writeup of the attack→defense story: `docs/injection-writeup.md` *(optional, recommended)*

---

*Course: NTU Applied Deep Learning (ADL), 2026 Fall — Final Project. Built as a learning project;
the attack work is sandboxed security research with a defense as the end goal.*
