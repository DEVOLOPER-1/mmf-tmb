"""Live progress page for the DTFD-Cell MIL benchmark, served over a Cloudflare quick tunnel.

Read-only, stdlib only, recomputed per request. Tracks the three phases of the run:
  Step A  materialize tiles -> extract CLAM features per slide -> prune tiles (cache grows to 2003)
  Step D  K-fold MIL training (fold / epoch markers in the export log)
  Step F  refit + single CPTAC external score (external_metrics.json)
"""
from __future__ import annotations

import html
import json
import os
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WORK = Path(os.environ.get("UTERUS_WORK", Path.home() / "mmf_tmb/work/dtfd"))
LOG = Path(os.environ.get("UTERUS_EXPORT_LOG", Path.home() / "mmf_tmb/runs/dtfd/train.log"))
PORT = int(os.environ.get("UTERUS_DASHBOARD_PORT", "8766"))
TOTAL = int(os.environ.get("UTERUS_TOTAL_SLIDES", "2003"))
CLAM = WORK / "dtfd_clam_cache"
HOVER = WORK / "hovernet_out"
TILES = Path(os.environ.get("UTERUS_TILES_DIR", "/tmp/dtfd_tiles"))
VARIANT = os.environ.get("UTERUS_MODEL_VARIANT", "fusion")
START = time.time()

PROGRESS_RE = re.compile(r"(\d+)/(\d+)\s*\[([0-9:]+)<([0-9:]+)")
FOLD_RE = re.compile(r"fold[-_ ]?(\d+)", re.I)
EPOCH_RE = re.compile(r"Epoch\s+(\d+)\s*/\s*(\d+)")


def snapshot() -> dict:
    cached = len(list(CLAM.glob("*.pt"))) if CLAM.is_dir() else 0
    hover = len(list(HOVER.glob("*/cell_vec.json"))) if HOVER.is_dir() else 0
    tail, phase, bar = "", "Step A: materialize + CLAM extract", ""
    fold, epoch = "", ""
    if LOG.exists():
        try:
            lines = LOG.read_text(errors="ignore").splitlines()[-60:]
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
            text = "\n".join(lines)
            if "Step F" in text or (WORK / "final" / "external_metrics.json").exists():
                phase = "Step F: refit + CPTAC external score"
            elif "Step D" in text or epoch or "crossval" in text.lower():
                phase = "Step D: K-fold MIL training"
            elif "Step B" in text or hover:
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
    tiles = sum(1 for d in TILES.iterdir() if d.is_dir()) if TILES.is_dir() else 0
    if phase.startswith("Step A"):
        head, head_label = tiles, "slides materialized (tiles for HoVer-Net + CLAM)"
    elif phase.startswith("Step B"):
        head, head_label = hover, "slides segmented (HoVer-Net nuclear features)"
    else:
        head, head_label = cached, "slides featurized (CLAM)"
    pct = 100.0 * head / TOTAL if TOTAL else 0.0
    return {"cached": cached, "hover": hover, "tiles": tiles, "head": head, "head_label": head_label,
            "total": TOTAL, "pct": pct, "phase": phase,
            "bar": bar, "fold": fold, "epoch": epoch, "tail": tail, "ext": ext,
            "uptime": int(time.time() - START)}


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
<div class="sub">{html.escape(VARIANT)} variant | 1,285 dev + 141 val + 577 CPTAC slides = {TOTAL:,} | refreshes every 30 s</div>
<div class="phase">{html.escape(s['phase'])}</div>
<div class="num" style="margin-top:14px">{s['head']} <span style="font-size:16px;color:#8b93a1">/ {s['total']} {s['head_label']}</span></div>
<div class="bar"><div class="fill"></div></div>
<div class="sub">{s['pct']:.1f}% | fusion keeps tiles for HoVer-Net; CLAM extracted later | server up {s['uptime'] // 60} min</div>
<table>
<tr><th>tiles materialized</th><td>{s['tiles']} / {s['total']} slides</td></tr>
<tr><th>CLAM features</th><td>{s['cached']} / {s['total']} slides (reused from prior run until re-extracted)</td></tr>
<tr><th>HoVer-Net cells</th><td>{s['hover']} / {s['total']} slides segmented</td></tr>
<tr><th>training</th><td>{html.escape(train_line)}</td></tr>
<tr><th>queue position</th><td>{html.escape(s['bar'] or 'starting...')}</td></tr>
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
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
