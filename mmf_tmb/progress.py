"""Progress tracking for the WSI tiling pipeline.

Kept as a module rather than a class inside the marimo notebook so it can be
unit-tested and reused by tests or other entry points.

Contract used by ``notebooks/01_wsi_tiling.py``:

    tracker = ProgressTracker(work_dir, total_jobs, total_gb, every=5,
                              cohort_totals={"TCGA-UCEC": 812, ...})
    tracker.start(key, index, size_bytes)   # key = "<COHORT>__<patient>__<id>"
    tracker.stage("tiling")
    tracker.finish(key, kept, candidates, seconds, size_bytes)
    tracker.fail(key, err)

``start``/``finish``/``fail``/``skip`` persist state themselves, so a reader
(dashboard, Drive mirror, another process) always sees the latest snapshot.
Writes are atomic and use a temp name unique per process+thread: slide workers
are forked, and a shared temp name let one worker's ``os.replace`` hit a file
another had already moved (FileNotFoundError, failing an otherwise good slide).
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

UNSPECIFIED_COHORT = "unspecified"


def cohort_of(key: str) -> str:
    """Cohort of a slide key.

    Slide keys are ``<COHORT>__<patient>__<id>``; older trees were keyed on a
    bare patient id, which carries no cohort and is reported as unspecified
    rather than silently attributed to a real cohort.
    """
    key = str(key)
    return key.split("__")[0] if "__" in key else UNSPECIFIED_COHORT


class ProgressTracker:
    """Append-only event log + atomic JSON state + per-cohort HTML dashboard."""

    def __init__(self, work_dir, total_jobs, total_gb, every=5, cohort_totals=None):
        self.dir = Path(work_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.json_path = self.dir / "progress.json"
        self.jsonl_path = self.dir / "progress.jsonl"
        self.html_path = self.dir / "dashboard.html"
        self.txt_path = self.dir / "status.txt"
        self.every = max(1, int(every))
        self._lk = threading.Lock()
        self.total_jobs = int(total_jobs)
        self.total_gb = float(total_gb)
        self.t0 = time.time()
        self.cohort_totals = dict(cohort_totals or {})
        self.state = {
            "started": self.t0,
            "updated": self.t0,
            "total_jobs": self.total_jobs,
            "total_gb": round(self.total_gb, 2),
            "done": 0,
            "failed": 0,
            "skipped": 0,
            "tiles_kept": 0,
            "bytes_downloaded": 0,
            "current": None,
            "eta_seconds": None,
            "cohorts": {
                c: {"total": int(n), "done": 0, "failed": 0, "tiles": 0, "gb": 0.0}
                for c, n in self.cohort_totals.items()
            },
            "recent": [],
        }
        self._write()

    # ---------------- events ----------------
    def _log(self, kind, **kw):
        rec = {"ts": round(time.time(), 3), "event": kind, **kw}
        with open(self.jsonl_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    @staticmethod
    def _cohort_for(key, cohort=None) -> str:
        """Explicit cohort wins: GDC jobs are keyed by bare patient id, which carries no
        cohort, so relying on key parsing alone silently collapses them into one bucket."""
        return str(cohort) if cohort else cohort_of(key)

    def _cslot(self, cohort: str) -> dict:
        cs = self.state["cohorts"]
        if cohort not in cs:
            cs[cohort] = {"total": 0, "done": 0, "failed": 0, "tiles": 0, "gb": 0.0}
        return cs[cohort]

    def start(self, key, n, size_bytes, cohort=None):
        with self._lk:
            self._start(key, n, size_bytes, cohort)

    def _start(self, key, n, size_bytes, cohort=None):
        cohort = self._cohort_for(key, cohort)
        self.state["current"] = {
            "key": key,
            "cohort": cohort,
            "index": n,
            "stage": "downloading",
            "size_gb": round(int(size_bytes) / 1e9, 2),
            "since": round(time.time(), 1),
        }
        self._cslot(cohort)
        self.state["updated"] = time.time()
        self._log("start", key=key, index=n, cohort=cohort, gb=round(int(size_bytes) / 1e9, 3))
        self._write()

    def stage(self, stage):
        if self.state["current"]:
            self.state["current"]["stage"] = stage
            self.state["current"]["since"] = round(time.time(), 1)
        self.state["updated"] = time.time()
        self._log("stage", stage=stage, key=(self.state["current"] or {}).get("key"))

    def finish(self, key, kept, cand, seconds, size_bytes, cohort=None):
        with self._lk:
            self._finish(key, kept, cand, seconds, size_bytes, cohort)

    def _finish(self, key, kept, cand, seconds, size_bytes, cohort=None):
        cohort = self._cohort_for(key, cohort)
        self.state["done"] += 1
        self.state["tiles_kept"] += int(kept)
        self.state["bytes_downloaded"] += int(size_bytes)
        cs = self._cslot(cohort)
        cs["done"] += 1
        cs["tiles"] += int(kept)
        cs["gb"] += int(size_bytes) / 1e9
        self.state["recent"] = (
            [{"key": key, "status": "ok", "kept": int(kept), "cand": int(cand),
              "seconds": round(float(seconds), 1), "gb": round(size_bytes / 1e9, 2),
              "cohort": cohort}]
            + self.state["recent"]
        )[:40]
        self._recalc()
        self._log("finish", key=key, kept=kept, cand=cand, seconds=round(float(seconds), 1), cohort=cohort)
        self._write(bump=True)

    def fail(self, key, err, cohort=None):
        with self._lk:
            self._fail(key, err, cohort)

    def _fail(self, key, err, cohort=None):
        cohort = self._cohort_for(key, cohort)
        self.state["failed"] += 1
        cs = self._cslot(cohort)
        cs["failed"] += 1
        self.state["recent"] = (
            [{"key": key, "status": "failed", "error": str(err)[:180], "cohort": cohort}]
            + self.state["recent"]
        )[:40]
        self._recalc()
        self._log("fail", key=key, error=str(err)[:300], cohort=cohort)
        self._write(bump=True)

    def skip(self, key, cohort=None):
        with self._lk:
            self._skip(key, cohort)

    def _skip(self, key, cohort=None):
        self.state["skipped"] += 1
        self.state["recent"] = (
            [{"key": key, "status": "skipped", "cohort": self._cohort_for(key, cohort)}]
            + self.state["recent"]
        )[:40]
        self.state["updated"] = time.time()
        self._write()

    # ---------------- derived numbers ----------------
    def _recalc(self):
        seen = self.state["done"] + self.state["failed"]
        elapsed = max(1e-6, time.time() - self.t0)
        self.state["elapsed_seconds"] = round(elapsed, 1)
        # Rates are meaningless in the first seconds (and shout absurd numbers on the
        # dashboard); hold them at zero until there is a usable window.
        _warm = elapsed > 10.0
        self.state["slides_per_min"] = round(seen / elapsed * 60, 2) if (seen and _warm) else 0.0
        remaining = max(0, self.total_jobs - seen)
        self.state["remaining_jobs"] = remaining
        if seen and _warm:
            self.state["eta_seconds"] = round(elapsed / seen * remaining, 0)
        gb_done = self.state["bytes_downloaded"] / 1e9
        self.state["throughput_mb_s"] = round(gb_done * 1000 / elapsed, 1) if (gb_done and _warm) else 0.0
        self.state["tiles_per_slide"] = int(self.state["tiles_kept"] / seen) if seen else 0

    # ---------------- rendering ----------------
    @staticmethod
    def _bar(frac, width=40):
        frac = min(1.0, max(0.0, frac))
        filled = int(round(frac * width))
        return "#" * filled + "." * (width - filled)

    def _eta_txt(self):
        e = self.state.get("eta_seconds")
        if not e:
            return "-"
        e = int(e)
        return f"{e // 3600}h{(e % 3600) // 60:02d}m"

    @staticmethod
    def _dur(seconds):
        s = int(max(0, seconds))
        if s < 60:
            return f"{s}s"
        if s < 3600:
            return f"{s // 60}m{s % 60:02d}s"
        return f"{s // 3600}h{(s % 3600) // 60:02d}m"

    def summary_line(self) -> str:
        cur = self.state["current"] or {}
        return (
            f"{self.state['done']}/{self.total_jobs} done | failed {self.state['failed']} | "
            f"tiles {self.state['tiles_kept']:,} | {self.state.get('slides_per_min', 0)} slides/min | "
            f"{self.state.get('throughput_mb_s', 0)} MB/s | ETA {self._eta_txt()} | "
            f"now: {cur.get('key', '-')} [{cur.get('stage', '')}]"
        )

    def cohort_line(self) -> str:
        return " | ".join(
            f"{c} {cs['done']}/{cs['total']}" + (f" ({cs['failed']} failed)" if cs["failed"] else "")
            for c, cs in self.state["cohorts"].items()
        )

    def render_html(self) -> str:
        cur = self.state["current"] or {}
        frac = (self.state["done"] + self.state["failed"]) / max(1, self.total_jobs)
        bar = self._bar(frac)

        rows = []
        for name, cs in self.state["cohorts"].items():
            seen_c = cs["done"] + cs["failed"]
            cfrac = seen_c / max(1, cs["total"])
            now = cur.get("cohort") == name
            if now:
                state_txt = "running"
            elif cs["total"] and seen_c >= cs["total"]:
                state_txt = "done"
            elif seen_c:
                state_txt = "partial"
            else:
                state_txt = "queued"
            rows.append(
                "<tr{hl}><td><b>{name}</b></td><td><code>{cbar}</code></td>"
                "<td>{done}/{total}</td><td>{pct:.0%}</td><td>{failed}</td>"
                "<td>{tiles:,}</td><td>{gb:.1f}</td><td>{state}</td></tr>".format(
                    hl=' style="background:#eef5ff"' if now else "",
                    name=name, cbar=self._bar(cfrac, 12), done=cs["done"], total=cs["total"],
                    pct=cfrac, failed=cs["failed"], tiles=cs["tiles"], gb=cs["gb"], state=state_txt,
                )
            )
        cohort_rows = "".join(rows) or '<tr><td colspan="8">no cohorts</td></tr>'

        recent_rows = "".join(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                r.get("key", "")[:52], r.get("cohort", ""), r.get("status", ""),
                r.get("kept", ""), r.get("seconds", r.get("error", "")),
            )
            for r in self.state["recent"][:25]
        )

        now_for = self._dur(time.time() - cur["since"]) if cur.get("since") else "-"
        return f"""<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="20">
<title>tiling progress</title>
<style>
 body{{font:14px/1.45 -apple-system,Segoe UI,Roboto,sans-serif;margin:24px;color:#111;background:#fafafa}}
 h1{{font-size:19px;margin:0 0 4px}} h2{{font-size:15px;margin:26px 0 8px}}
 .sub{{color:#666;font-size:12px;margin-bottom:16px}}
 .kpi{{display:flex;gap:26px;flex-wrap:wrap;margin:14px 0 6px}}
 .kpi div{{min-width:100px}} .kpi b{{display:block;font-size:20px}}
 .kpi span{{color:#666;font-size:11px;text-transform:uppercase;letter-spacing:.04em}}
 table{{border-collapse:collapse;width:100%;background:#fff;box-shadow:0 1px 2px rgba(0,0,0,.07)}}
 th,td{{padding:6px 9px;text-align:left;border-bottom:1px solid #eee;font-size:13px}}
 th{{background:#f2f4f7;font-size:11px;text-transform:uppercase;letter-spacing:.04em;color:#555}}
 code{{background:#eef1f5;padding:1px 5px;border-radius:3px;font-size:12px}}
</style></head><body>
<h1>Tiling progress &mdash; {self.state['done']}/{self.total_jobs} slides</h1>
<div class="sub">started {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.state['started']))}
 &middot; updated {time.strftime('%H:%M:%S')} &middot; auto-refresh 20 s &middot;
 {self.total_gb:.0f} GB queued</div>
<div><code>{bar}</code> {frac:.1%}</div>
<div class="kpi">
 <div><b>{self.state['done']}</b><span>done</span></div>
 <div><b>{self.state['failed']}</b><span>failed</span></div>
 <div><b>{self.state['tiles_kept']:,}</b><span>tiles kept</span></div>
 <div><b>{self.state.get('tiles_per_slide', 0):,}</b><span>tiles/slide</span></div>
 <div><b>{self.state.get('slides_per_min', 0)}</b><span>slides/min</span></div>
 <div><b>{self.state.get('throughput_mb_s', 0)} MB/s</b><span>download</span></div>
 <div><b>{self._eta_txt()}</b><span>eta</span></div>
 <div><b>{self._dur(self.state.get('elapsed_seconds', 0))}</b><span>elapsed</span></div>
</div>
<h2>By cohort</h2>
<table><tr><th>cohort</th><th>progress</th><th>done / total</th><th>%</th>
<th>failed</th><th>tiles</th><th>GB</th><th>state</th></tr>{cohort_rows}</table>
<h2>Now</h2>
<table><tr><th>slide</th><th>cohort</th><th>stage</th><th>index</th><th>for</th></tr>
<tr><td>{cur.get('key','-')}</td><td>{cur.get('cohort','-')}</td><td>{cur.get('stage','-')}</td>
<td>{cur.get('index','-')}</td><td>{now_for}</td></tr></table>
<h2>Recent slides</h2>
<table><tr><th>slide</th><th>cohort</th><th>status</th><th>tiles</th><th>s / error</th></tr>
{recent_rows}</table>
</body></html>"""

    def _write(self, bump=False):
        self.state["updated"] = time.time()
        self._recalc()  # keep elapsed/ETA live even before the first slide finishes
        _sfx = f"{os.getpid()}.{threading.get_ident()}"
        tmp = self.json_path.with_name(f".{self.json_path.name}.{_sfx}.tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        os.replace(tmp, self.json_path)

        html = self.render_html()
        _h = self.html_path.with_name(f".{self.html_path.name}.{_sfx}.tmp")
        _h.write_text(html)
        os.replace(_h, self.html_path)

        _pp = self.txt_path.with_name(f".{self.txt_path.name}.{_sfx}.tmp")
        _pp.write_text(self.summary_line() + "\n" + self.cohort_line() + "\n")
        os.replace(_pp, self.txt_path)
