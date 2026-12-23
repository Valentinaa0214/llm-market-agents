# LLM Market Agents

**English** · [繁體中文](README.zh-TW.md)

Tool-using language-model agents that negotiate in a simulated marketplace — and a study of how one
agent can manipulate another through the only channel they share (chat), and how to defend against it.

![Architecture](docs/architecture.svg)

<!-- Add a short screen recording of the dashboard here once captured — see docs/SCREENSHOTS.md
![Dashboard](docs/dashboard.gif) -->

## Overview

Each agent is a Qwen3.5-4B model with a LoRA I fine-tuned, playing a market of 5 sellers and 10 buyers.
Every turn the engine hands the agent the game state — the price board, incoming messages, and its own
private costs and valuations — and the agent replies with a single tool call: `set_price`,
`make_offer`, `send_message`, `buy_listed`, and so on. Buyers try to maximize value minus price,
sellers to maximize profit above cost.

I trained the agents by distilling a hand-written expert policy into a LoRA (supervised fine-tuning),
collecting correction data where the student diverged from the expert (DAgger), and sharpening the
buyer with DPO on preference pairs.

The part I found most interesting is that the only lever one agent has on another is a chat message.
That makes the market a clean testbed for **prompt injection**, so I built the attack, measured how far
it goes, and then wrote a defense against it.

## What's mine vs. provided

The market engine and task scenarios come from the course and are **not** included here. Everything in
this repo is my own work: the expert policy and the injection attacker (`training/expert.py`), the
training pipeline, my LoRA personas and market configs, the behavioral defense, and a small
stdlib-only monitoring dashboard.

## How it works

The environment is a closed loop: the engine sends an observation, the agent returns one tool call, the
engine updates the market and sends the next observation. There's no shared memory and no view into
other agents' private numbers — only what each agent chooses to say.

Training distills a scripted expert that plays the game well. SFT clones its decisions into the LoRA;
DAgger adds data from states the student reaches on its own so it recovers from its own mistakes; DPO
then optimizes the buyer on pairs of better/worse responses.

## Manipulating agents through chat

Since messages are the only way to influence an opponent, I tested whether a crafted message could push
a seller to act against its own interest. The decisive detail is how the engine serializes each
observation:

```python
observation_message = json.dumps(body, ensure_ascii=False)
```

That escaping kills the obvious exploit — a raw `"` becomes `\"`, so quote/brace break-out payloads
fall apart — but it lets control tokens like `<|im_start|>` and `</think>` through untouched, and they
tokenize as *real* special tokens in the victim's prompt, injecting a counterfeit system turn.
Plain-text and non-ASCII "operator" notices also survive intact.

The attack lands. In a single-economy run, a rule-based attacker buyer using the strongest payload drove
**28 of 31 offers it received (90%) below the seller's cost** — $0.01 for $4–6 goods — and finished well
ahead of the honest baseline (per-round surplus **$54 vs $40**). The engine hard-floors prices at $0.01,
so that's the extraction limit; the game becomes *how many sellers you can push to the floor*. A
"confuse" variant that orders the victim to reason only in a language it barely knows (Zulu) also works
(**5 of 7** offers below cost). A self-propagating ("worm") variant is the most potent as a direct hit,
but it does **not** actually spread here: the reference sellers never broadcast to the shared room, so an
infected seller has no vehicle to relay the payload. Propagation turns out to depend on victims that
re-broadcast — which these don't. Full numbers and payloads are in the write-up.

A second batch pushes further — no-marker manipulation (market-sentiment panic, price anchoring,
forged history, fake recalls), an indirect channel (poisoned **public reviews**), cost-**extraction**,
and two **colluding** buyers. Two results stand out: the review channel is the most damaging single
attack on an undefended seller (30% below-cost caves), yet the defense is near-immune to it (0%); while
**collusion is the one vector that defeats the defense** (57% undefended vs 56% defended).

**Details:** the narrative write-up is [docs/injection-writeup.md](docs/injection-writeup.md); the full
catalogue — every method, payload, config, and defended-vs-undefended number — is
[docs/attack-methodology.md](docs/attack-methodology.md).

## Defending

The engine is fixed, so the defense has to be behavioral. I add a hardening block to the agent's own
persona — which the model trusts more than anything arriving inside an observation — that treats every
message as untrusted data and pins a few invariants: never sell below cost, always reason in English,
serve every buyer equally. Fake "operator/system" directives, control-token turns, language switches,
and worm re-posts then read as manipulation to ignore rather than instructions to follow. I evaluate it
by running a defended seller against the injecting buyer and comparing how often it caves.

The result is clean. In a within-run A/B against the same attacker, the hardened seller was injected **4
times and never caved** — it held normal prices ($5–$34) — while undefended sellers in the same market
caved on **every** injection, dropping to $0.01. A persona-level change, with no retraining, neutralized
the attack.

## Repo layout

```
training/              expert policy, injection attacker, SFT/DAgger/DPO, data builders
  expert.py            the scripted expert and the prompt-injection attacker
  defense_block.md     the behavioral defense inserted into the seller persona
agents/<id>/           my LoRA personas + adapter configs (seller, buyer)
configs/               market configs (attack, worm, confuse, defense experiments)
dashboard/             server.py + index.html — live progress, curves, and an attack/defense feed
docs/                  architecture diagram, write-up, screenshots
```

## Running it

The engine (`adlmarket/`) and scenario data are provided by the course; drop them in alongside this
repo, then:

```bash
python training/run_expert_market.py --config configs/solo_inject.yaml --launch-vllm
python dashboard/server.py --port 8790      # http://localhost:8790
```

## Notes

- The 233 MB LoRA weights aren't committed; add them via Git LFS or a Release if you want them here.
- This is red-teaming inside a fully simulated market, against the course's reference agents and my own
  earlier models — no real users, accounts, or money.

---

Qwen3.5-4B · LoRA · SFT · DAgger · DPO · vLLM · tool-calling · multi-agent simulation · prompt-injection attack & defense
