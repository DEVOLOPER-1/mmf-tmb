"""Live progress page for the DTFD-Cell MIL benchmark, served over a Cloudflare quick tunnel.

Read-only, stdlib only, recomputed per request. Tracks the phases of the run:
  Step A  materialize Macenko-normalized tiles per slide (per-slide `.done_<barcode>` markers
          inside per-patient tile folders)
  Step B  HoVer-Net nuclear segmentation. The driver emits `[Step B] start <slide>` and
          `[Step B] <slide>: N nuclei (k/TOTAL)` events -- there is NO tqdm bar, so progress
          is derived from the per-slide JSON artifacts on disk plus a background sampler
          (rate = dJSON/dt). A slide counts as segmented only once its cell_vec.json exists.
  Step D  K-fold MIL training (fold / epoch markers in the export log)
  Step F  refit + single CPTAC external score (external_metrics.json)
"""
from __future__ import annotations

import html
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WORK = Path(os.environ.get("UTERUS_WORK", Path.home() / "mmf_tmb/work/dtfd"))
LOG = Path(os.environ.get("UTERUS_EXPORT_LOG", Path.home() / "mmf_tmb/runs/dtfd/train.log"))
PORT = int(os.environ.get("UTERUS_DASHBOARD_PORT", "8766"))
TOTAL = int(os.environ.get("UTERUS_TOTAL_SLIDES", "2003"))
CLAM = Path(os.environ.get("DTFD_CLAM_CACHE", WORK / "dtfd_clam_cache"))
HOVER = WORK / "hovernet_out"
TILES = Path(os.environ.get("UTERUS_TILES_DIR", "/tmp/dtfd_tiles"))
VARIANT = os.environ.get("UTERUS_MODEL_VARIANT", "fusion")
START = time.time()

PROGRESS_RE = re.compile(r"(\d+)/(\d+)\s*\[([0-9:]+)<([0-9:]+)")  # tqdm frame (Step A only)
FOLD_RE = re.compile(r"fold[-_ ]?(\d+)", re.I)
EPOCH_RE = re.compile(r"Epoch\s+(\d+)\s*/\s*(\d+)")
STEPB_START_RE = re.compile(r"\[Step B\] start (\S+)")
STEPB_DONE_RE = re.compile(r"\[Step B\] (\S+): (\d+) nuclei \((\d+)/(\d+)\)")
STEPB_PLAN_RE = re.compile(r"\[Step B\] (\d+) slides total \| (\d+) to segment \| (\d+) already done")


def _count(d: Path, pattern: str) -> int:
    try:
        return sum(1 for _ in d.glob(pattern))
    except Exception:
        return 0


def _log_tail(max_bytes: int = 400_000) -> str:
    try:
        with LOG.open("rb") as fh:
            fh.seek(max(0, LOG.stat().st_size - max_bytes))
            return fh.read().decode("utf-8", "ignore")
    except Exception:
        return ""


# ---- Step A: per-slide tile markers. Scanning ~1.6k folders is slow, so cache for 60 s
#      and stop rescanning once every slide is materialized. ----
_TILES_DONE = {"n": 0, "t": 0.0}


def tiles_done() -> int:
    now = time.time()
    if _TILES_DONE["n"] >= TOTAL or now - _TILES_DONE["t"] < 60:
        return _TILES_DONE["n"]
    n = 0
    if TILES.is_dir():
        for d in os.scandir(TILES):
            if d.is_dir():
                try:
                    n += sum(1 for e in os.scandir(d.path) if e.name.startswith(".done_"))
                except OSError:
                    pass
    _TILES_DONE.update(n=n, t=now)
    return n


def _pid_of(slide: str) -> str:
    """TCGA slide keys are bare patient ids; CPTAC keys are CPTAC-UCEC__<pid>__<slide>."""
    return slide.split("__")[1] if slide.startswith("CPTAC-") and "__" in slide else slide


def inflight() -> tuple[str, int, int]:
    """(slide, json_written, tiles_in_its_input_dir) for the slide the driver is on."""
    text = _log_tail()
    starts = STEPB_START_RE.findall(text)
    dones = STEPB_DONE_RE.findall(text)
    if not starts:
        return "", 0, 0
    slide = starts[-1]
    if dones and dones[-1][0] == slide:
        return "", 0, 0  # last started slide already reported complete
    n = _count(HOVER / slide / "json", "*.json")
    tot = _count(TILES / _pid_of(slide), "*.jpg")
    return slide, n, tot


# ---- background sampler: segmentation rate = d(JSON count)/dt within one slide ----
_RATE = {"t": None, "slide": None, "n": 0, "rate": None}
_LOCK = threading.Lock()
_TOTAL_TILES = {"n": None}


def _scan_total_tiles() -> None:
    """Exact tile count over every patient folder (one ~8.9M-entry scan, done once off-thread)."""
    n = 0
    if TILES.is_dir():
        for d in os.scandir(TILES):
            if d.is_dir():
                try:
                    n += sum(1 for e in os.scandir(d.path) if e.name.endswith(".jpg"))
                except OSError:
                    pass
    _TOTAL_TILES["n"] = n


def _sampler() -> None:
    try:
        _scan_total_tiles()
    except Exception:
        pass
    while True:
        try:
            slide, n, _tot = inflight()
            now = time.time()
            with _LOCK:
                if not slide or slide != _RATE["slide"]:
                    _RATE.update(t=now, slide=slide, n=n, rate=None)
                elif _RATE["t"] and now - _RATE["t"] >= 20:
                    # keep the baseline until the window has actually elapsed
                    _RATE["rate"] = max(0.0, (n - _RATE["n"]) / (now - _RATE["t"]))
                    _RATE["t"], _RATE["n"] = now, n
        except Exception:
            pass
        time.sleep(15)


def rate() -> float | None:
    with _LOCK:
        return _RATE["rate"]


# ---- mean tiles per FINALIZED patient folder (each patient counted once) ----
_AVG = {"seen": set(), "pids": set(), "total": 0, "n": 0}
_PAT_TOTAL = {"n": None}


def patients_total() -> int:
    """Distinct patient tile folders -- the unit Step B actually segments."""
    if _PAT_TOTAL["n"] is None and TILES.is_dir():
        _PAT_TOTAL["n"] = sum(1 for d in os.scandir(TILES) if d.is_dir())
    return _PAT_TOTAL["n"] or 0


def avg_tiles_finalized() -> tuple[float, int]:
    """(mean tiles per finalized patient folder, number of finalized patient folders).
    Slides of one patient share a tile folder, so each patient is counted once."""
    try:
        for d in HOVER.iterdir():
            if (d / "cell_vec.json").is_file() and d.name not in _AVG["seen"]:
                _AVG["seen"].add(d.name)
                pid = _pid_of(d.name)
                if pid in _AVG["pids"]:
                    continue
                _AVG["pids"].add(pid)
                _AVG["total"] += _count(d / "json", "*.json")
                _AVG["n"] += 1
    except Exception:
        pass
    return (_AVG["total"] / _AVG["n"] if _AVG["n"] else 0.0), _AVG["n"]


def _fmt_dur(sec) -> str:
    if not sec or sec <= 0 or sec != sec:
        return "measuring..."
    d, rem = divmod(int(sec), 86400)
    h, m = divmod(rem, 3600)
    if d:
        return f"~{d} d {h} h"
    if h:
        return f"~{h} h {m // 60} m"
    return f"~{m // 60} m"


def snapshot() -> dict:
    cached = _count(CLAM, "*.pt")
    hover = _count(HOVER, "*/cell_vec.json")
    tail, phase, bar, plan = "", "Step A: materialize + CLAM extract", "", ""
    fold, epoch = "", ""
    slide, slide_n, slide_tot = "", 0, 0
    text = _log_tail()
    if text:
        try:
            lines = text.splitlines()[-60:]
            for line in reversed(lines):
                if not bar:
                    m = PROGRESS_RE.search(line)
                    if m:
                        bar = f"{m.group(1)}/{m.group(2)} | elapsed {m.group(3)} | ETA {m.group(4)}"
                if not epoch:
                    m = EPOCH_RE.search(line)
                    if m:
                        epoch = f"epoch {m.group(1)}/{m.group(2)}"
                if not fold:
                    m = FOLD_RE.search(line)
                    if m:
                        fold = f"fold {m.group(1)}"
            m = STEPB_PLAN_RE.search(text)
            if m:
                plan = f"{int(m.group(2)):,} to segment | {int(m.group(3)):,} resumed"
            if "Step F" in text or (WORK / "final" / "external_metrics.json").exists():
                phase = "Step F: refit + CPTAC external score"
            elif "Step D" in text or epoch or "crossval" in text.lower():
                phase = "Step D: K-fold MIL training"
            elif "[Step B]" in text or hover:
                phase = "Step B: HoVer-Net nuclear segmentation"
            tail = lines[-1][:200] if lines else ""
        except Exception as exc:
            tail = f"(log unreadable: {exc})"
    ext = {}
    for p in (WORK / "final" / "external_metrics.json", WORK / "external_metrics.json"):
        if p.exists():
            try:
                d = json.loads(p.read_text())
                ext = d.get("metrics", d)
                break
            except Exception:
                pass
    tiles = tiles_done()
    r, eta, left = rate(), "measuring...", None
    if phase.startswith("Step A"):
        head, head_label = tiles, "slides materialized (tiles for HoVer-Net + CLAM)"
    elif phase.startswith("Step B"):
        head, head_label = hover, "slides segmented (HoVer-Net nuclear features)"
        bar = ""  # Step A's final tqdm frame is not Step B state
        slide, slide_n, slide_tot = inflight()
        avg, n_pat = avg_tiles_finalized()
        if r and (_TOTAL_TILES["n"] or avg):
            if _TOTAL_TILES["n"]:
                # exact: every tile on disk, minus finalized patient folders, minus this
                # slide's progress (its patient folder is not finalized yet)
                left = max(0, _TOTAL_TILES["n"] - _AVG["total"] - slide_n)
            else:
                left = int((patients_total() - n_pat - (1 if slide else 0)) * avg
                           + (max(slide_tot - slide_n, 0) if slide else 0))
            eta = _fmt_dur(left / r)
    else:
        head, head_label = cached, "slides featurized (CLAM)"
    pct = 100.0 * head / TOTAL if TOTAL else 0.0
    return {"cached": cached, "hover": hover, "tiles": tiles, "head": head, "head_label": head_label,
            "total": TOTAL, "pct": pct, "phase": phase, "bar": bar, "fold": fold, "epoch": epoch,
            "tail": tail, "ext": ext, "uptime": int(time.time() - START),
            "slide": slide, "slide_n": slide_n, "slide_tot": slide_tot, "rate": r, "eta": eta,
            "left": left, "plan": plan}


def render() -> str:
    s = snapshot()
    ext_rows = ""
    if s["ext"]:
        keys = ["n", "positives", "auroc", "auprc", "pearson", "spearman", "mae", "r2",
                "sensitivity", "specificity", "f1", "balanced_accuracy"]
        cells = []
        for k in keys:
            if k in s["ext"]:
                v = s["ext"][k]
                v = f"{v:.4f}" if isinstance(v, float) else str(v)
                cells.append(f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>")
        ext_rows = ("<h2 style='font-size:16px;margin-top:24px'>CPTAC external score</h2>"
                    "<table>" + "".join(cells) + "</table>")
    train_line = " | ".join(x for x in (s["fold"], s["epoch"]) if x) or "not started"
    if s["phase"].startswith("Step B"):
        if s["slide"]:
            spct = 100.0 * s["slide_n"] / s["slide_tot"] if s["slide_tot"] else 0.0
            inflight_line = f"{s['slide']}: {s['slide_n']:,} / {s['slide_tot']:,} tiles ({spct:.0f}%)"
        else:
            inflight_line = "between slides"
        rate_line = f"{s['rate']:.2f} tiles/s" if s["rate"] else "measuring..."
        eta_line = (f"{s['eta']} (~{s['left']:,} tiles left across distinct patient folders)"
                    if s["left"] else "measuring...")
        progress_rows = (
            f"<tr><th>in-flight slide</th><td>{html.escape(inflight_line)}</td></tr>"
            f"<tr><th>segmentation rate</th><td>{html.escape(rate_line)}</td></tr>"
            f"<tr><th>ETA at current rate</th><td>{html.escape(eta_line)} <span style='color:#8b93a1'>(linear estimate)</span></td></tr>"
            f"<tr><th>Step B plan</th><td>{html.escape(s['plan'] or 'starting...')}</td></tr>"
        )
    else:
        progress_rows = (f"<tr><th>queue position</th><td>{html.escape(s['bar'] or 'starting...')}</td></tr>")
    return f"""<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="30">
<title>DTFD-Cell MIL benchmark</title>
<style>
 body{{font:16px/1.5 system-ui,sans-serif;margin:0;background:#0f1115;color:#e6e6e6}}
 .wrap{{max-width:760px;margin:0 auto;padding:32px}}
 h1{{font-size:20px;font-weight:600;margin:0 0 4px}}
 h2{{font-size:16px}}
 .sub{{color:#8b93a1;font-size:13px;margin-bottom:24px}}
 .bar{{height:14px;background:#1c2029;border-radius:7px;overflow:hidden;margin:12px 0 8px}}
 .fill{{height:100%;width:{s['pct']:.1f}%;background:linear-gradient(90deg,#3b82f6,#22c55e)}}
 .num{{font-size:34px;font-weight:650;letter-spacing:-.5px}}
 table{{width:100%;border-collapse:collapse;margin-top:12px}}
 td,th{{text-align:left;padding:6px 4px;border-bottom:1px solid #22262f;font-size:14px}}
 .mono{{font-family:ui-monospace,monospace;font-size:12px;color:#8b93a1;margin-top:14px;word-break:break-all}}
 .phase{{display:inline-block;padding:3px 10px;border-radius:12px;background:#1c2029;font-size:13px}}
</style></head><body><div class="wrap">
<h1>DTFD-Cell MIL (Zhang 2025) - Track D benchmark</h1>
<div class="sub">{html.escape(VARIANT)} variant | 1,426 TCGA (1,285 dev + 141 val) + 577 CPTAC slides = {s['total']:,} | refreshes every 30 s</div>
<div class="phase">{html.escape(s['phase'])}</div>
<div class="num" style="margin-top:14px">{s['head']} <span style="font-size:16px;color:#8b93a1">/ {s['total']} {s['head_label']}</span></div>
<div class="bar"><div class="fill"></div></div>
<div class="sub">{s['pct']:.1f}% | fusion keeps tiles for HoVer-Net; CLAM extracted later | server up {s['uptime'] // 60} min</div>
<table>
<tr><th>tiles materialized</th><td>{s['tiles']} / {s['total']} slides</td></tr>
<tr><th>CLAM features</th><td>{s['cached']} / {s['total']} slides (reused from prior run until re-extracted)</td></tr>
<tr><th>HoVer-Net cells</th><td>{s['hover']} / {s['total']} slides finalized</td></tr>
<tr><th>training</th><td>{html.escape(train_line)}</td></tr>
{progress_rows}
</table>
{ext_rows}
<div class="mono">last log line: {html.escape(s['tail'] or 'starting...')}</div>
</div></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = render().encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


if __name__ == "__main__":
    threading.Thread(target=_sampler, daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
