"""Live progress page for the proposed ELF+NIC benchmark (Track D).

Read-only, stdlib only, recomputed per request. Covers the two remaining stages:

  1. Assembly: the patient-level embedding parquet (work/elf/elf_patient_embeddings_10x.parquet)
     plus the per-slide npy store it is pooled from.
  2. NIC benchmark: per-arm run directories under runs/proposed_elf_nic/<arm>/ written by
     mmf_tmb/proposed/report.py (scores.json, fit_reports.json, run_manifest.json), the
     cross-arm tables (ablation_results_summary.csv), and the launcher log tail.

Run it on the compute node inside a live job (the npy store is node-local /tmp) or anywhere that
can read the runs dir (NFS home is mounted on both). Config via env: UTERUS_OUT, UTERUS_ARMS,
UTERUS_ELF_EMBEDDINGS, ELF_STORE, UTERUS_DASHBOARD_PORT (default 8768), ELF_REPO.
"""
from __future__ import annotations

import csv
import html
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

OUT = Path(os.environ.get("UTERUS_OUT", str(Path.home() / "mmf_tmb/runs/proposed_elf_nic")))
EMB = Path(os.environ.get("UTERUS_ELF_EMBEDDINGS",
                          str(Path.home() / "mmf_tmb/work/elf/elf_patient_embeddings_10x.parquet")))
STORE = Path(os.environ.get("ELF_STORE", "/tmp/elf_store"))
REPO = Path(os.environ.get("ELF_REPO", Path.home() / "mmf_tmb"))
PORT = int(os.environ.get("UTERUS_DASHBOARD_PORT", "8768"))
PLANNED = [a.strip() for a in os.environ.get(
    "UTERUS_ARMS",
    "vanilla,filter,transfer_l2sp,fs_imowoa,fs_emofs,fs_aga,fs_bgwo2,fs_agsk,fs_aco,"
    "control_fs_random,hp_pso,hp_gwo,hp_agsk,control_hp_random,bilevel_imowoa,bilevel_agsk,"
    "bilevel_bgwo2,bilevel_aco",
).split(",") if a.strip()]
FMS = ["uni", "conch", "gigapath", "virchow2", "h0"]
START = time.time()


def _tail(path: Path, n: int = 6000) -> str:
    try:
        with path.open("rb") as fh:
            fh.seek(max(0, path.stat().st_size - n))
            return fh.read().decode("utf-8", "ignore")
    except Exception:
        return ""


def _read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _arm_row(name: str) -> dict:
    d = OUT / name
    row = {"name": name, "status": "pending", "cv_rho": None, "cv_rho_sd": None,
           "cv_mae": None, "ext_rho": None, "ext_auroc": None, "ext_mae": None,
           "n_sel": None, "seconds": None}
    if not d.is_dir():
        return row
    scores = _read_json(d / "scores.json")
    rep = _read_json(d / "fit_reports.json")
    man = _read_json(d / "run_manifest.json")
    if scores:
        row["status"] = "done"
        folds = scores.get("folds") or {}
        rhos = [f["spearman"] for f in folds.values() if isinstance(f, dict) and f.get("spearman") is not None]
        maes = [f["mae"] for f in folds.values() if isinstance(f, dict) and f.get("mae") is not None]
        if rhos:
            row["cv_rho"] = sum(rhos) / len(rhos)
            if len(rhos) > 1:
                row["cv_rho_sd"] = (sum((x - row["cv_rho"]) ** 2 for x in rhos) / (len(rhos) - 1)) ** 0.5
        if maes:
            row["cv_mae"] = sum(maes) / len(maes)
        ext = (scores.get("external_test") or {}).get("metrics") or {}
        row["ext_rho"] = ext.get("spearman")
        row["ext_auroc"] = ext.get("auroc")
        row["ext_mae"] = ext.get("mae")
        if rep:
            row["n_sel"] = (rep.get("final") or {}).get("n_selected")
            row["seconds"] = round(sum((r.get("seconds") or 0) for r in rep.values()), 1)
        if man:
            row["n_patients"] = man.get("n_patients")
    else:
        files = list(d.glob("*"))
        row["status"] = "running" if files else "started"
    return row


def snapshot() -> dict:
    npy = {}
    for fm in FMS:
        try:
            npy[fm] = sum(1 for _ in (STORE / fm).glob("*.npy"))
        except Exception:
            npy[fm] = 0
    emb = {"exists": EMB.is_file(), "path": str(EMB), "size": 0, "mtime": "",
           "sha": "", "rows": None}
    if EMB.is_file():
        st = EMB.stat()
        emb.update(size=st.st_size, mtime=time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime)))
        sha_file = EMB.with_suffix(".sha256")
        if sha_file.is_file():
            emb["sha"] = _tail(sha_file, 200).strip().split()[0] if _tail(sha_file, 200).strip() else ""
        try:
            import polars as pl  # optional; absent on a stdlib-only node
            df = pl.read_parquet(EMB)
            emb["rows"] = (df.height, df.width - 1)
        except Exception:
            pass
    rows = [_arm_row(a) for a in PLANNED]
    done = [r for r in rows if r["status"] == "done"]
    running = [r for r in rows if r["status"] in ("running", "started")]
    current = running[0]["name"] if running else (rows[len(done)]["name"] if len(done) < len(rows) else "")
    summary = []
    summary_csv = OUT / "ablation_results_summary.csv"
    if summary_csv.is_file():
        try:
            with summary_csv.open(newline="", encoding="utf-8") as fh:
                summary = list(csv.reader(fh))[:25]
        except Exception:
            summary = []
    logs = {}
    for pat in ("elf-nic_*.out", "runs/proposed_elf_nic/export_*.log",
                "runs/proposed_elf_nic/upload.log", "runs/proposed_elf_nic/publish.log"):
        for p in sorted(REPO.glob(pat), key=lambda q: q.stat().st_mtime, reverse=True)[:1]:
            lines = [ln for ln in _tail(p, 4000).splitlines() if ln.strip()]
            logs[str(p.relative_to(REPO))] = lines[-1][:200] if lines else ""
    return {"npy": npy, "emb": emb, "rows": rows, "done": len(done), "total": len(rows),
            "current": current, "summary": summary, "logs": logs,
            "pct": 100.0 * len(done) / len(rows) if rows else 0.0,
            "uptime": int(time.time() - START)}


def _f(v, nd=3):
    return "" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def render() -> str:
    s = snapshot()
    emb = s["emb"]
    emb_line = (f"<b>patient parquet</b>: {emb['rows'] or '?'} patients x "
                f"{'6,144' if emb['rows'] else '?'} features | {emb['size'] / 1e6:.1f} MB | "
                f"mtime {emb['mtime'] or '-'} | sha256 <span class='mono'>{html.escape(emb['sha'][:16])}…</span>"
                if emb["exists"] else
                f"<b>patient parquet</b>: <span style='color:#f59e0b'>not assembled yet</span> ({html.escape(emb['path'])})")
    npy_line = " · ".join(f"{fm} {s['npy'][fm]}/2003" for fm in FMS)
    arm_rows = ""
    for r in s["rows"]:
        color = {"done": "#22c55e", "running": "#3b82f6", "started": "#3b82f6"}.get(r["status"], "#8b93a1")
        sd = f" ± {r['cv_rho_sd']:.3f}" if isinstance(r.get("cv_rho_sd"), float) else ""
        arm_rows += (
            f"<tr><td>{html.escape(r['name'])}</td>"
            f"<td style='color:{color}'>{r['status']}</td>"
            f"<td>{_f(r['cv_rho'])}{sd}</td><td>{_f(r['cv_mae'])}</td>"
            f"<td>{_f(r['ext_rho'])}</td><td>{_f(r['ext_auroc'])}</td><td>{_f(r['ext_mae'])}</td>"
            f"<td>{_f(r['n_sel'])}</td><td>{_f(r['seconds'], 0)}</td></tr>"
        )
    sum_html = ""
    if s["summary"]:
        head = "".join(f"<th>{html.escape(c)}</th>" for c in s["summary"][0])
        body = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>"
                       for row in s["summary"][1:])
        sum_html = (f"<h2>Cross-arm summary (ablation_results_summary.csv)</h2>"
                    f"<div style='overflow-x:auto'><table><tr>{head}</tr>{body}</table></div>")
    logs = "".join(f"<div class='mono'>{html.escape(k)}: {html.escape(v)}</div>" for k, v in s["logs"].items())
    return f"""<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="30">
<title>Proposed ELF+NIC - Track D</title>
<style>
 body{{font:15px/1.5 system-ui,sans-serif;margin:0;background:#0f1115;color:#e6e6e6}}
 .wrap{{max-width:1180px;margin:0 auto;padding:28px}}
 h1{{font-size:20px;font-weight:600;margin:0 0 4px}} h2{{font-size:15px;margin:26px 0 8px}}
 .sub{{color:#8b93a1;font-size:13px;margin-bottom:18px}}
 .bar{{height:14px;background:#1c2029;border-radius:7px;overflow:hidden;margin:10px 0 6px}}
 .fill{{height:100%;width:{s['pct']:.1f}%;background:linear-gradient(90deg,#3b82f6,#22c55e)}}
 .num{{font-size:32px;font-weight:650;letter-spacing:-.5px}}
 table{{width:100%;border-collapse:collapse;margin-top:8px}}
 td,th{{text-align:left;padding:5px 4px;border-bottom:1px solid #22262f;font-size:13px;white-space:nowrap}}
 .mono{{font-family:ui-monospace,monospace;font-size:12px;color:#8b93a1;margin-top:6px;word-break:break-all}}
 .card{{background:#141821;border:1px solid #1f2430;border-radius:10px;padding:14px 16px;margin:12px 0}}
</style></head><body><div class="wrap">
<h1>Proposed ELF+NIC benchmark - Track D (5 backbones, 6,144-d)</h1>
<div class="sub">assembly &rarr; per-arm NIC search (equal budget) &rarr; cross-arm tables &rarr; phase_2 upload | refreshes every 30 s</div>
<div class="card">{emb_line}<div class="sub" style="margin:6px 0 0">slide npy store: {html.escape(npy_line)}</div></div>
<div class="num">{s['done']} <span style="font-size:15px;color:#8b93a1">/ {s['total']} arms complete</span></div>
<div class="bar"><div class="fill"></div></div>
<div class="sub">{s['pct']:.1f}% | current arm: <b>{html.escape(s['current'] or '-')}</b> | server up {s['uptime'] // 60} min</div>
<div style="overflow-x:auto"><table><tr><th>arm</th><th>status</th><th>CV rho</th><th>CV MAE</th>
<th>CPTAC rho</th><th>CPTAC AUROC</th><th>CPTAC MAE</th><th>n_sel</th><th>s</th></tr>{arm_rows}</table></div>
{sum_html}
<h2>Activity</h2>{logs or "<div class='mono'>no logs yet</div>"}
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
