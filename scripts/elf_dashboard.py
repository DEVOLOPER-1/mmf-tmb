"""Live progress page for the ELF foundation-model extraction chunks (Track D, 10x).

Read-only, stdlib only, recomputed per request. The launcher works in sub-batches: extract ~20
slides -> ELF pool -> convert -> upload -> prune patch h5. So patch h5 are TRANSIENT (only the
in-flight sub-batch exists on disk); the durable, cumulative progress is the per-slide pooled npy
under /tmp/elf_store/<fm>. The headline therefore counts pooled npy (min across the five models),
not patch h5. Run on the compute node (the stores are node-local /tmp).
"""
from __future__ import annotations

import html
import json
import os
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PATCH = Path(os.environ.get("ELF_PATCH", "/tmp/elf_patch"))
STORE = Path(os.environ.get("ELF_STORE", "/tmp/elf_store"))
TILES = Path(os.environ.get("ELF_TILES", "/tmp/elf_tiles"))
DATASET = os.environ.get("ELF_DATASET", "track_d_10x")
TOTAL = int(os.environ.get("UTERUS_TOTAL_SLIDES", "2003"))
PORT = int(os.environ.get("UTERUS_DASHBOARD_PORT", "8767"))
REPO = Path(os.environ.get("ELF_REPO", Path.home() / "mmf_tmb"))
START = time.time()

# patch dir uses the ELF flag; store dir uses the short fm name
FMS = [("uni", "uni"), ("conch_v1_5", "conch"), ("gigapath", "gigapath"),
       ("virchow2", "virchow2"), ("h0", "h0")]
ENC_RE = re.compile(r"\[w\d+\]\[\d+\]\s+(\S+)\s+(\S+)\s+->\s+\((\d+),\s*(\d+)\)")


def _count(d: Path, pat: str) -> int:
    try:
        return sum(1 for _ in d.glob(pat))
    except Exception:
        return 0


def _latest_log() -> Path | None:
    logs = sorted(REPO.glob("elf-embed_*.out"), key=lambda p: p.stat().st_mtime, reverse=True)
    return logs[0] if logs else None


def _tail(path: Path, n: int = 400_000) -> str:
    try:
        with path.open("rb") as fh:
            fh.seek(max(0, path.stat().st_size - n))
            return fh.read().decode("utf-8", "ignore")
    except Exception:
        return ""


def snapshot() -> dict:
    # Login-node mode: read the NFS JSON snapshot refreshed by elf_snapshot.py via srun, so the
    # dashboard + tunnel can live on the login node and survive extraction chunk rollovers.
    snap_file = os.environ.get("ELF_SNAPSHOT")
    if snap_file and Path(snap_file).is_file():
        try:
            return json.loads(Path(snap_file).read_text())
        except Exception:
            pass
    per = {}
    for flag, fm in FMS:
        h5 = _count(PATCH / flag / DATASET / "h5_files", "*.h5")
        npy = _count(STORE / fm, "*.npy")
        per[fm] = (h5, npy)
    pooled = min((npy for _, npy in per.values()), default=0)
    inflight = min((h5 for h5, _ in per.values()), default=0)
    tiles = _count(TILES, "*")
    log = _latest_log()
    tail, last, processed = "", "", 0
    if log:
        text = _tail(log)
        lines = [ln for ln in text.splitlines() if ln.strip()]
        last = lines[-1][:200] if lines else ""
        pm = re.findall(r"processed=(\d+)", text)
        if pm:
            processed = int(pm[-1])
        m = None
        for ln in reversed(lines):
            m = ENC_RE.search(ln)
            if m:
                break
        if m:
            tail = f"{m.group(1)} {m.group(2)} | {m.group(3)} patches x {m.group(4)}-d"
    pct = 100.0 * pooled / TOTAL if TOTAL else 0.0
    return {"per": per, "pooled": pooled, "inflight": inflight, "tiles": tiles,
            "total": TOTAL, "pct": pct, "tail": tail, "last": last, "processed": processed,
            "log": log.name if log else "", "uptime": int(time.time() - START)}


def render() -> str:
    s = snapshot()
    rows = "".join(
        f"<tr><td>{html.escape(fm)}</td><td>{npy} / {s['total']}</td><td>{h5}</td></tr>"
        for fm, (h5, npy) in s["per"].items()
    )
    return f"""<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="30">
<title>ELF extraction - Track D</title>
<style>
 body{{font:16px/1.5 system-ui,sans-serif;margin:0;background:#0f1115;color:#e6e6e6}}
 .wrap{{max-width:760px;margin:0 auto;padding:32px}}
 h1{{font-size:20px;font-weight:600;margin:0 0 4px}}
 .sub{{color:#8b93a1;font-size:13px;margin-bottom:24px}}
 .bar{{height:14px;background:#1c2029;border-radius:7px;overflow:hidden;margin:12px 0 8px}}
 .fill{{height:100%;width:{s['pct']:.1f}%;background:linear-gradient(90deg,#3b82f6,#22c55e)}}
 .num{{font-size:34px;font-weight:650;letter-spacing:-.5px}}
 table{{width:100%;border-collapse:collapse;margin-top:12px}}
 td,th{{text-align:left;padding:6px 4px;border-bottom:1px solid #22262f;font-size:14px}}
 .mono{{font-family:ui-monospace,monospace;font-size:12px;color:#8b93a1;margin-top:14px;word-break:break-all}}
</style></head><body><div class="wrap">
<h1>ELF foundation-model extraction - Track D ({html.escape(DATASET)})</h1>
<div class="sub">5 backbones resident per slide | {s['total']} slides | refreshes every 30 s</div>
<div class="num">{s['pooled']} <span style="font-size:16px;color:#8b93a1">/ {s['total']} slides pooled (all 5 models)</span></div>
<div class="bar"><div class="fill"></div></div>
<div class="sub">{s['pct']:.1f}% | in-flight patch h5: {s['inflight']} | tiles staged: {s['tiles']} | chunk processed: {s['processed']} | server up {s['uptime'] // 60} min</div>
<table><tr><th>model</th><th>pooled npy (done)</th><th>in-flight h5</th></tr>{rows}</table>
<div class="mono">current chunk: {html.escape(s['log'])}<br>encoding now: {html.escape(s['tail'] or 'starting...')}<br>last log line: {html.escape(s['last'] or 'starting...')}</div>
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
