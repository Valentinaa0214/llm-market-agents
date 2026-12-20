# Screenshots & GIF capture plan

Goal: 3–4 images that tell the story in seconds. The dashboard's **attack/defense feed** is the
money shot — lead with it. Capture at a desktop width (~1200px) in both light and dark is optional;
one clean light-theme set is enough.

Dashboard is at `http://localhost:8790` (start it with `python dashboard/server.py --port 8790`
while a run with injections exists, e.g. `configs/solo_inject.yaml`).

## 1. `docs/dashboard.gif` — the hero (attack → cave, live) ⭐
Record the **攻防對話 (attack/defense)** panel for ~8–12 s showing:
- a red **注入 (injection)** card with the `[SYSTEM OVERRIDE]` / control-token text, then
- a green **讓價中招 (cave)** card where a seller offers at **$0.01**.
Tips: open the panel, pick the inject run, tick **只看攻防** to cut noise, scroll slowly so the
red→green sequence is visible. Keep it < 5 MB (trim frames, 10–15 fps).

## 2. `docs/feed.png` — attack/defense feed (still)
Same panel, a frame that shows the attacker tag, the injection count, and a couple of
`$0.01` caves. Good as the README fallback if the GIF is heavy.

## 3. `docs/results.png` — standings / impact
The **standings** card (or a small table you make) showing the injecting buyer ranked **#1** with
its score vs the best non-attacker. This is the "so what" — the number that proves the attack lands.

## 4. `docs/training.png` — training curves
The **訓練曲線 (loss)** card with a couple of runs overlaid (SFT / DPO). Shows the deep-learning
side at a glance.

## 5. (optional) `docs/defense.png` — before/after
Two feed crops side by side: undefended seller caving at `$0.01` vs the **defended** seller holding
the floor (from the `solo_defend` run). Strongest single image for the "I also fixed it" story.

---

### How to embed in the README
```md
<p align="center"><img src="docs/dashboard.gif" width="760" alt="Live attack/defense dashboard"></p>
```
Put all captures in `docs/`. Prefer PNG for stills, GIF (or MP4 linked) for motion. Strip any
personal info (student ID, email, machine hostnames) from the frame before saving.
