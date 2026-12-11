"""Live progress page for a feature-embedding stage, served over a Cloudflare quick tunnel.

The tiling notebook has ProgressTracker/dashboard.html; the RETCCL stage has no such writer, so
this server derives the numbers from the artefacts itself: how many .h5 exist in the feature
directory, which cohort they belong to, and the last progress line of the export log.

Read-only, no dependencies beyond the stdlib, and it recomputes per request so a browser left open
stays current.
"""
from __future__ import annotations

import html
import os
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WORK = Path(os.environ.get("UTERUS_WORK", Path.home() / "mmf_tmb/work/camil"))
LOG = Path(os.environ.get("UTERUS_EXPORT_LOG", Path.home() / "mmf_tmb/runs/camil/export.log"))
PORT = int(os.environ.get("UTERUS_DASHBOARD_PORT", "8765"))
DEV = int(os.environ.get("UTERUS_DEV_SLIDES", "1285"))
VAL = int(os.environ.get("UTERUS_VAL_SLIDES", "141"))
EXT = int(os.environ.get("UTERUS_EXT_SLIDES", "577"))
EXT_PAT = int(os.environ.get("UTERUS_EXT_PATIENTS", "238"))
TOTAL = int(os.environ.get("UTERUS_TOTAL_SLIDES", "0")) or (DEV + VAL + EXT)
START = time.time()

PROGRESS_RE = re.compile(r"(\d+)/(\d+)\s*\[([0-9:]+)<([0-9:]+)")


def cohort_of(stem: str) -> str:
    if stem.startswith("CPTAC"):
        return "CPTAC-UCEC"
    return "TCGA"


def snapshot() -> dict:
    feats = list((WORK / "features").glob("*.h5"))
    per = {}
    for f in feats:
        per[cohort_of(f.stem)] = per.get(cohort_of(f.stem), 0) + 1
    tail, done, speed = "", len(feats), ""
    if LOG.exists():
        try:
            lines = LOG.read_text(errors="ignore").splitlines()[-40:]
            for line in reversed(lines):
                m = PROGRESS_RE.search(line)
                if m:
                    done, total, elapsed, eta = m.group(1), m.group(2), m.group(3), m.group(4)
                    tail = f"{done}/{total} slides | elapsed {elapsed} | ETA {eta}"
                    break
        except Exception as exc:  # a half-written log must not take the page down
            tail = f"(log unreadable: {exc})"
    total = TOTAL or (int(tail.split("/")[1].split()[0]) if "/" in tail else 0)
    pct = (100.0 * len(feats) / total) if total else 0.0
    return {"features": len(feats), "total": total, "pct": pct, "per": per,
            "tail": tail, "uptime": int(time.time() - START)}


def render() -> str:
    s = snapshot()
    rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>" for k, v in sorted(s["per"].items())
    ) or "<tr><td colspan=2>none yet</td></tr>"
    return f"""<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="30">
<title>Track D embedding</title>
<style>
 body{{font:16px/1.5 system-ui,sans-serif;margin:0;background:#0f1115;color:#e6e6e6}}
 .wrap{{max-width:760px;margin:0 auto;padding:32px}}
 h1{{font-size:20px;font-weight:600;margin:0 0 4px}}
 .sub{{color:#8b93a1;font-size:13px;margin-bottom:24px}}
 .bar{{height:14px;background:#1c2029;border-radius:7px;overflow:hidden;margin:12px 0 8px}}
 .fill{{height:100%;width:{s['pct']:.1f}%;background:linear-gradient(90deg,#3b82f6,#22c55e)}}
 .num{{font-size:34px;font-weight:650;letter-spacing:-.5px}}
 table{{width:100%;border-collapse:collapse;margin-top:18px}}
 td,th{{text-align:left;padding:6px 4px;border-bottom:1px solid #22262f;font-size:14px}}
 .mono{{font-family:ui-monospace,monospace;font-size:12px;color:#8b93a1;margin-top:14px;word-break:break-all}}
</style></head><body><div class="wrap">
<h1>Track D - RetCCL feature embedding</h1>
<div class="sub">{DEV:,} development + {VAL:,} validation + {EXT:,} CPTAC slides ({EXT_PAT:,} patients) = {TOTAL:,} | refreshes every 30 s</div>
<div class="num">{s['features']} <span style="font-size:16px;color:#8b93a1">/ {s['total'] or '?'} slides</span></div>
<div class="bar"><div class="fill"></div></div>
<div class="sub">{s['pct']:.1f}% complete | server up {s['uptime'] // 60} min</div>
<table><tr><th>cohort</th><th>slides embedded</th></tr>{rows}</table>
<div class="mono">embedded so far (files on disk): {s['features']} / {s['total'] or '?'}<br>this job's queue position (includes skips of previous work): {html.escape(s['tail'] or 'starting...')}</div>
</div></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = render().encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):  # keep the job log clean
        return


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
