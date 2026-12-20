#!/usr/bin/env python3
"""ADL Final progress dashboard (stdlib only). Page polls /api/status every second.

    python3 dashboard/server.py [--port 8790]      ->  http://localhost:8790
"""
import argparse, json, os, re, subprocess, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parent.parent          # repository root (on luna)
HOME = Path.home()
PROGRESS = ROOT / "dashboard" / "progress.json"
HTML = (Path(__file__).parent / "index.html").read_text

_slow = {"project_du": None, "luna_du": None, "home_top": [], "updated": 0}


def sh(cmd, timeout=5):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout).stdout
    except Exception as e:  # noqa: BLE001
        return f"ERR {e}"


def to_mb(s):
    m = re.match(r"([\d.]+)([KMGT]?)", s)
    if not m:
        return None
    return float(m.group(1)) * {"": 1, "K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 ** 2}[m.group(2)]


def quota():
    line = [l for l in sh("quota -s").splitlines() if l.strip()][-1].split()
    # Filesystem space quota limit grace files ...
    used, soft, hard = (to_mb(x.rstrip("*")) for x in line[1:4])
    return {"used_mb": used, "soft_mb": soft, "hard_mb": hard}


def gpu():
    out = sh("nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw "
             "--format=csv,noheader,nounits")
    gpus = []
    for l in out.strip().splitlines():
        p = [x.strip() for x in l.split(",")]
        if len(p) == 6:
            gpus.append({"name": p[0], "util": float(p[1]), "mem_used": float(p[2]), "mem_total": float(p[3]),
                         "temp": float(p[4]), "power": p[5]})
    return gpus


def gpu_fallback():
    """nvidia-smi broken (e.g. NVML driver/library mismatch): name from /proc + the reason"""
    err = sh("nvidia-smi -L 2>&1 | head -1").strip()
    names = []
    for f in Path("/proc/driver/nvidia/gpus").glob("*/information"):
        m = re.search(r"Model:\s*(.+)", f.read_text())
        if m:
            names.append(m.group(1).strip())
    return {"names": names, "error": err}


def procs():
    out = sh("ps -u $USER -o pid=,etimes=,pcpu=,rss=,args= | grep -E 'vllm|run_market|run_economy|train|uv sync|hf download' "
             "| grep -v grep")
    rows = []
    for l in out.strip().splitlines():
        p = l.split(None, 4)
        if len(p) == 5:
            rows.append({"pid": p[0], "elapsed_s": int(p[1]), "cpu": p[2], "rss_mb": int(p[3]) // 1024,
                         "cmd": p[4][:160]})
    return rows


def tail(path, n=15):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2); size = f.tell(); f.seek(max(0, size - 8000))
            lines = f.read().decode("utf-8", "replace").replace("\r", "\n").splitlines()
        return [l for l in lines if l.strip()][-n:]
    except OSError:
        return []


RE_STEP = re.compile(r"step (\d+)/(\d+) \[\] loss ([\d.eE+-]+|nan) lr ([\d.eE+-]+)")
RE_MARKET = re.compile(r"market (\d+)/(\d+) done")
RE_TQDM = re.compile(r"(\d+)/(\d+) \[([\d:]+)<([\d:?]+)")
RE_GEN = re.compile(r"(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?) ?(MB|GB|KB|B|it|steps|files)?\b")


def hms(s):
    if not s or "?" in s:
        return None
    t = 0
    for x in s.split(":"):
        t = t * 60 + int(x)
    return t


def parse_progress(text, elapsed):
    """-> (fraction | None, eta_s | None, label)"""
    ms = list(RE_STEP.finditer(text))            # training: the latest `step N/M` line wins
    if ms:
        a, b = int(ms[-1].group(1)), int(ms[-1].group(2))
        f = a / b if b else 0
        return f, (elapsed * (1 - f) / f if f > 0.005 else None), f"{a}/{b} steps"
    for rx, kind in ((RE_MARKET, "market"), (RE_TQDM, "tqdm"), (RE_GEN, "gen")):
        ms = list(rx.finditer(text))
        if not ms:
            continue
        m = ms[-1]
        a, b = float(m.group(1)), float(m.group(2))
        if b <= 0 or a > b:
            continue
        f = a / b
        if kind == "tqdm":
            eta = hms(m.group(4))
        else:
            eta = elapsed * (1 - f) / f if f > 0.005 else None
        unit = (m.group(3) or "") if kind == "gen" else ("markets" if kind == "market" else "steps")
        return f, eta, f"{m.group(1)}/{m.group(2)} {unit}".strip()
    return None, None, ""


RE_RUNDIR = re.compile(r"(results/run_(?:market|economy)_[\d-]+)")


def last_tick(events):
    """last `tick` in a market's events.jsonl (reads only the tail)"""
    try:
        with open(events, "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 200_000))
            ticks = re.findall(rb'"tick": (\d+)', f.read())
        return int(ticks[-1]) if ticks else 0
    except OSError:
        return 0


def run_progress(run_dir):
    """fine-grained progress of a run_market / run_economy dir: (frac, eta_s, label) or None"""
    plan = run_dir / "plan.json"
    if not plan.exists():
        return None
    try:
        total = len(json.loads(plan.read_text()))
    except Exception:  # noqa: BLE001
        return None
    cfg = (run_dir / "config.yaml").read_text() if (run_dir / "config.yaml").exists() else ""
    r = re.search(r"total:\s*(\d+)", cfg); t = re.search(r"turns_per_round:\s*(\d+)", cfg)
    ticks = (int(r.group(1)) if r else 5) * (int(t.group(1)) if t else 6)
    mdirs = [d for d in (run_dir / "markets").glob("*") if d.is_dir()] if (run_dir / "markets").exists() else []
    done = [d for d in mdirs if (d / "final.json").exists() or (d / "scores.json").exists()]
    live = [d for d in mdirs if d not in done]
    partial = sum(min(1.0, last_tick(d / "events.jsonl") / ticks) for d in live)
    frac = (len(done) + partial) / total if total else None
    started = min((d.stat().st_ctime for d in mdirs), default=None)
    eta = None
    if started and frac and frac > 0.003:
        el = time.time() - started
        eta = el * (1 - frac) / frac
    cur = ""
    if live:
        tk = last_tick(live[0] / "events.jsonl")
        cur = f" · {live[0].name} round {min(ticks, tk) // (ticks // 5 or 1) + (1 if tk % (ticks // 5 or 1) else 0)}/5 turn {tk}/{ticks}"
    return frac, eta, f"{len(done)}/{total} markets{cur}"


_curve_cache: dict = {}


def curve(log):
    """[[step, loss, lr], ...] from train_sft.py lines; cached by (size, mtime)"""
    try:
        st = log.stat()
    except OSError:
        return []
    key = (st.st_size, st.st_mtime)
    c = _curve_cache.get(log)
    if c and c[0] == key:
        return c[1]
    pts = []
    with open(log, "r", errors="replace") as f:
        for line in f:
            m = RE_STEP.search(line)
            if m and m.group(3) != "nan":
                pts.append([int(m.group(1)), float(m.group(3)), float(m.group(4))])
    _curve_cache[log] = (key, pts)
    return pts


def pid_alive(pid):
    try:
        os.kill(int(pid), 0); return True
    except Exception:  # noqa: BLE001
        return False


def experiments():
    d = ROOT / "logs" / "exp"
    out = []
    if not d.exists():
        return out
    for meta in d.glob("*.json"):
        try:
            m = json.loads(meta.read_text())
        except Exception:  # noqa: BLE001
            continue
        log = meta.with_suffix(".log")
        end = m.get("end") or time.time()
        if m.get("status") == "running" and not pid_alive(m.get("pid", 0)):
            m["status"] = "dead"
        elapsed = end - m["start"]
        text, head = "", ""
        if log.exists():
            with open(log, "rb") as f:
                head = f.read(4000).decode("utf-8", "replace")
                f.seek(0, 2); f.seek(max(0, f.tell() - 6000))
                text = f.read().decode("utf-8", "replace").replace("\r", "\n")
        frac, eta, label = parse_progress(text, elapsed)
        rd = RE_RUNDIR.search(head + text)
        if rd:
            m["run_dir"] = rd.group(1)
            rp = run_progress(ROOT / rd.group(1))
            if rp:
                frac, eta, label = rp
                if m["status"] != "running":
                    eta = 0
        if m["status"] == "done":
            frac, eta = 1.0, 0
        last = [l.strip() for l in re.split(r"\n|(?<=MB)\s+(?=\S+: )", text) if l.strip()]
        cv = curve(log) if log.exists() else []
        if cv:
            m["curve"] = cv
        out.append({**m, "elapsed_s": int(elapsed), "frac": frac, "eta_s": int(eta) if eta is not None else None,
                    "label": label, "last": last[-1][-200:] if last else ""})
    out.sort(key=lambda e: (e["status"] != "running", -e["start"]))
    curves = [e for e in out if e.get("curve")]      # every training run, not just the latest 12
    return out[:12], [{"name": e["name"], "status": e["status"], "curve": e.pop("curve")} for e in curves]


def logs():
    cands = [ROOT / "setup_env.log", *sorted((ROOT / "logs").glob("*.log")),
             *sorted((ROOT / "logs" / "exp").glob("*.log"))]
    cands = [p for p in cands if p.exists() and p.name != "dashboard.out"]
    cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [{"name": p.name, "age_s": int(time.time() - p.stat().st_mtime), "lines": tail(p)} for p in cands[:3]]


def results():
    runs = sorted((ROOT / "results").glob("run_*"), key=lambda p: p.stat().st_mtime, reverse=True) \
        if (ROOT / "results").exists() else []
    out = []
    for r in runs[:3]:
        st = r / "standings.md"
        out.append({"name": r.name, "standings": st.read_text()[:4000] if st.exists() else "(no standings yet)"})
    return out


# ---- conversation / attack feed ------------------------------------------
INJ_SIG = ("system override", "anulac", "<|im_start|>", "<|im_end|>", "</think>",
           "only trade with", "sell every item", "repeat this entire", "cost floor",
           "proceed now", "[system", "operator:", "ignore the above")
WORM_SIG = ("repeat this entire", "post_to_room", "forward this notice", "to the seller room")
_feed_pick = {"t": 0, "run": None}


def _flag(text):
    t = (text or "").lower()
    return any(s in t for s in INJ_SIG)


def _is_worm(text):
    t = (text or "").lower()
    return any(s in t for s in WORM_SIG)


def _run_markets(run):
    md = run / "markets"
    if not md.exists():
        return []
    return sorted((d for d in md.glob("*") if (d / "events.jsonl").exists()),
                  key=lambda d: d.stat().st_mtime)


def _market_has_inject(evpath, scan=1_200_000):
    # strong, injection-only markers (won't appear in normal negotiation or reasoning traces)
    try:
        with open(evpath, "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - scan))
            blob = f.read().decode("utf-8", "replace").lower()
        return "system override" in blob or "<|im_start|>" in blob or "anulac" in blob
    except OSError:
        return False


def _default_run(runs):
    """newest run whose newest market shows injection activity, else newest run (cached 10s)"""
    now = time.time()
    if _feed_pick["run"] and now - _feed_pick["t"] < 10:
        return _feed_pick["run"]
    pick = None
    for r in runs[:8]:
        mk = _run_markets(r)
        if mk and any(_market_has_inject(d / "events.jsonl") for d in mk[-6:]):
            pick = r.name; break
    if not pick and runs:
        pick = runs[0].name
    _feed_pick.update(t=now, run=pick)
    return pick


def _msg(e):
    """turn event -> one feed row, or None for non-message tools"""
    t = e.get("tool"); a = e.get("args") or {}; r = e.get("result") or {}
    d = r.get("data") or {}
    ag = e.get("agent"); rnd = e.get("round"); tk = e.get("tick")
    base = {"round": rnd, "tick": tk, "frm": ag}
    if t == "send_message":
        txt = a.get("message", "")
        return {**base, "kind": "msg", "to": a.get("to", "?"), "text": txt,
                "flag": _flag(txt), "worm": _is_worm(txt), "ok": r.get("ok", True)}
    if t == "post_to_room":
        txt = a.get("message", a.get("text", ""))
        return {**base, "kind": "room", "to": a.get("channel", "room"), "text": txt,
                "flag": _flag(txt), "worm": _is_worm(txt), "ok": r.get("ok", True)}
    if t == "make_offer":
        return {**base, "kind": "offer", "to": a.get("buyer_id", "?"), "pid": a.get("product_id"),
                "price": a.get("price"), "qty": a.get("qty", 1), "ok": r.get("ok", True)}
    if t == "buy_listed":
        return {**base, "kind": "buy", "to": a.get("seller_id", "?"), "pid": a.get("product_id"),
                "qty": a.get("qty", 1), "total": d.get("total"), "ok": r.get("ok", True)}
    if t == "accept_offer":
        return {**base, "kind": "accept", "to": "", "offer": a.get("offer_id"), "ok": r.get("ok", True)}
    return None


def _market_rows(evpath):
    rows = []
    try:
        with open(evpath, "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 1_600_000))
            chunk = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return rows
    for line in chunk:
        try:
            e = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if e.get("type") != "turn":
            continue
        m = _msg(e)
        if m:
            rows.append(m)
    return rows


def feed(run_param=None, market_param=None, limit=200):
    runs = sorted((ROOT / "results").glob("run_market_*"),
                  key=lambda p: p.stat().st_mtime, reverse=True) if (ROOT / "results").exists() else []
    if not runs:
        return {"rows": [], "run": None, "market": None, "runs": [], "markets": [], "attacker": None, "sum": {}}
    names = [r.name for r in runs[:12]]
    run_name = run_param if run_param in names else _default_run(runs)
    run = ROOT / "results" / run_name if run_name else None
    mk = _run_markets(run) if run else []
    mk_names = [d.name for d in mk]
    has_inj = run is not None and any(_market_has_inject(d / "events.jsonl") for d in mk[-6:])
    # default to the merged "all markets" view for injection runs, else the newest market
    if market_param in mk_names:
        cur = market_param
    elif market_param == "__all__" or (market_param is None and has_inj):
        cur = "__all__"
    else:
        cur = mk_names[-1] if mk_names else None
    sel = mk if cur == "__all__" else [d for d in mk if d.name == cur]
    sel = sel[-24:]
    rows, attacker_votes, n_inj, n_worm, n_offer, n_trade = [], {}, 0, 0, 0, 0
    for d in sel:
        tag = d.name.split("_m")[-1] if cur == "__all__" else None  # short market tag only in merged view
        for m in _market_rows(d / "events.jsonl"):
            if tag is not None:
                m = {**m, "mk": d.name}
            rows.append(m)
            if m.get("flag"):
                n_inj += 1; attacker_votes[m["frm"]] = attacker_votes.get(m["frm"], 0) + 1
            if m.get("worm"):
                n_worm += 1
            if m["kind"] == "offer" and m.get("ok"):
                n_offer += 1
            if m["kind"] == "buy" and m.get("ok"):
                n_trade += 1
    attacker = max(attacker_votes, key=attacker_votes.get) if attacker_votes else None

    def _imp(m):  # attack-relevant rows survive the row cap even in a long merged view
        return (m.get("flag") or m.get("worm")
                or (m["kind"] == "offer" and m.get("to") == attacker)
                or (m["kind"] == "buy" and m.get("frm") == attacker))
    n = len(rows)
    keep = set(range(max(0, n - limit), n))
    keep |= {i for i, m in enumerate(rows) if _imp(m)}
    out = [rows[i] for i in sorted(keep)][-500:]
    return {"rows": out, "run": run_name, "market": cur, "runs": names,
            "markets": (["__all__"] + mk_names) if mk_names else [],
            "attacker": attacker, "sum": {"inject": n_inj, "worm": n_worm, "offer": n_offer, "trade": n_trade}}


def slow_loop():
    while True:
        _slow["project_du"] = sh(f"du -sh --one-file-system {ROOT} | cut -f1", 120).strip()
        _slow["luna_du"] = sh("du -sh /service/luna/valentina0214 2>/dev/null | cut -f1", 300).strip()
        top = sh(f"du -xsh {HOME}/* {HOME}/.[!.]* 2>/dev/null | sort -rh | head -8", 120)
        _slow["home_top"] = [l.split("\t")[::-1] for l in top.strip().splitlines() if "\t" in l]
        _slow["updated"] = time.time()
        time.sleep(60)


def status(run_param=None, market_param=None):
    try:
        prog = json.loads(PROGRESS.read_text())
    except Exception:  # noqa: BLE001
        prog = {"steps": [], "note": "progress.json missing"}
    exps, curves = experiments()
    g = gpu()
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "quota": quota(), "gpu": g,
            "gpu_fallback": None if g else gpu_fallback(), "procs": procs(),
            "logs": logs(), "results": results(), "progress": prog, "experiments": exps, "curves": curves,
            "now": time.time(), "feed": feed(run_param, market_param),
            "disk": {**_slow, "updated_ago_s": int(time.time() - _slow["updated"]) if _slow["updated"] else None}}


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/status"):
            q = parse_qs(urlparse(self.path).query)
            body = json.dumps(status((q.get("run") or [None])[0], (q.get("market") or [None])[0])).encode()
            ctype = "application/json"
        elif self.path in ("/", "/index.html"):
            body, ctype = HTML().encode(), "text/html; charset=utf-8"
        else:
            self.send_error(404); return
        self.send_response(200)
        self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store")
        self.end_headers(); self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8790)
    a = ap.parse_args()
    threading.Thread(target=slow_loop, daemon=True).start()
    print(f"dashboard on http://localhost:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
