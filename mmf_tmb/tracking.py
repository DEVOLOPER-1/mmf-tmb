"""Trackio wrapper: one call shape for every benchmark run.

Trackio is the tracker of record on this cluster (no slurmdbd, so job logs are the only history).
It is optional at runtime: if it is not installed, or TRACKIO_PROJECT is unset, every function
degrades to a no-op so a training script still runs.

Environment:
    TRACKIO_PROJECT    project name, e.g. "mmf-tmb-benchmarks"
    TRACKIO_SPACE_ID   optional "user/space" for the hosted dashboard
    TRACKIO_DIR        optional store dir (default ~/.cache/huggingface/trackio)
    HF_TOKEN           needed only to publish the Space

Usage:
    from mmf_tmb import tracking
    run = tracking.start("camil", fold=0, config={"lr": 1e-4})
    tracking.log({"epoch": 1, "train_loss": 0.31, "val_spearman": 0.21}, step=1)
    tracking.finish()
"""
from __future__ import annotations

import os
import subprocess
import sys
from typing import Any

_RUN = None
_ENABLED = False


def _trackio():
    try:
        import trackio  # noqa: F401
        return trackio
    except Exception:
        return None


def available() -> bool:
    return _trackio() is not None and bool(os.environ.get("TRACKIO_PROJECT"))


def start(model: str, fold: int | str | None = None, config: dict[str, Any] | None = None,
          project: str | None = None) -> Any:
    """Open one run per model-fold. Safe to call when tracking is unavailable."""
    global _RUN, _ENABLED
    tk = _trackio()
    proj = project or os.environ.get("TRACKIO_PROJECT")
    if tk is None or not proj:
        _ENABLED = False
        print(f"[tracking] disabled (trackio={tk is not None}, project={proj!r})", flush=True)
        return None

    job = os.environ.get("SLURM_JOB_ID", "local")
    name = f"{model}-f{fold}" if fold is not None else model
    cfg = {
        "model": model,
        "fold": fold,
        "slurm_job": job,
        "node": os.uname().nodename,
        "python": sys.version.split()[0],
    }
    cfg.update(config or {})
    try:
        cfg["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        cfg["git_commit"] = "unknown"

    kwargs: dict[str, Any] = {"project": proj, "name": name, "config": cfg}
    # Never pass space_id to init: a static Space is a frozen, read-only snapshot. Live training
    # writes to the local (NFS-safe) store, and publish() pushes the snapshot afterwards.
    if os.environ.get("TRACKIO_DIR"):
        kwargs["dir"] = os.environ["TRACKIO_DIR"]
    _RUN = tk.init(**kwargs)
    _ENABLED = True
    print(f"[tracking] run {name} -> project {proj}"
          + (f", space {kwargs.get('space_id')}" if kwargs.get("space_id") else ""), flush=True)
    return _RUN


def log(metrics: dict[str, Any], step: int | None = None) -> None:
    if not _ENABLED:
        return
    tk = _trackio()
    try:
        if step is None:
            tk.log(metrics)
        else:
            tk.log({**metrics, "step": step})
    except Exception as exc:  # never let telemetry kill a training run
        print(f"[tracking] log failed: {type(exc).__name__}: {exc}", flush=True)


def finish() -> None:
    global _ENABLED, _RUN
    if not _ENABLED:
        return
    try:
        _trackio().finish()
    except Exception as exc:
        print(f"[tracking] finish failed: {exc}", flush=True)
    finally:
        _ENABLED = False
        _RUN = None


def ingest() -> int:
    """Import NFS JSONL fragments so `trackio list` sees them. Returns records imported."""
    try:
        from trackio.fragments import import_inbox_dir
        return int(import_inbox_dir())
    except Exception:
        return 0


def publish(project: str | None = None, space_id: str | None = None,
            sdk: str | None = None) -> str | None:
    """Publish the local store to an HF Space. sdk='static' is free (bucket-backed snapshot).

    Gradio Spaces need a PRO account (HF answers 402 for free cpu-basic), so static is the
    default here. Re-run after more logging to refresh the snapshot.
    """
    tk = _trackio()
    proj = project or os.environ.get("TRACKIO_PROJECT")
    # publish-only variable: init() reads TRACKIO_SPACE_ID from the environment and would try
    # to stream into the frozen static Space
    space = space_id or os.environ.get("TRACKIO_PUBLISH_SPACE") or os.environ.get("TRACKIO_SPACE_ID")
    if tk is None or not proj or not space:
        print(f"[tracking] publish skipped (project={proj!r}, space={space!r})", flush=True)
        return None
    mode = sdk or os.environ.get("TRACKIO_SPACE_SDK", "static")
    try:
        ingest()
        # private=False so the snapshot is readable by a supervisor; pass TRACKIO_PRIVATE=1 to keep it closed
        private = os.environ.get("TRACKIO_PRIVATE", "0") == "1"
        url = tk.sync(project=proj, space_id=space, sdk=mode, private=private)
        print(f"[tracking] published {proj} -> {url} (sdk={mode})", flush=True)
        return url
    except Exception as exc:
        print(f"[tracking] publish failed: {type(exc).__name__}: {exc}", flush=True)
        return None


_NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
_PAIR = __import__("re").compile(rf"([A-Za-z][A-Za-z0-9_ ]{{0,40}}?)\s*[:=]\s*({_NUM})")


def parse_line(line: str) -> dict[str, float]:
    """Pull `name: number` pairs out of one trainer line (per-epoch prints)."""
    out: dict[str, float] = {}
    for name, val in _PAIR.findall(line):
        key = name.strip().lower().replace(" ", "_")
        if len(key) > 48 or not key:
            continue
        try:
            out[key] = float(val)
        except ValueError:
            continue
    return out


def stream(cmd, cwd=None, env=None, on_line=None, echo: bool = True):
    """Run a subprocess line by line, echoing output and logging any numbers it prints.

    Trainers in this repo (marugoto, DTFD main1.py) print per-epoch lines but write nothing to a
    tracker, so parsing their stdout is the only way to get a live curve without editing upstream
    code. Returns (returncode, captured_text).
    """
    import subprocess as sp

    proc = sp.Popen([str(c) for c in cmd], cwd=cwd, env=env,
                    stdout=sp.PIPE, stderr=sp.STDOUT, text=True, bufsize=1)
    lines: list[str] = []
    epoch = 0
    # marugoto/fastai print a space-separated epoch table, not "name: value" pairs. Capture the
    # header columns and parse the numeric rows so loss/AUC/accuracy actually reach the tracker.
    table_cols: list[str] = []
    _fold = 0
    _cur_fold = 0
    _arm = ""
    _skip_re = __import__("re").compile(r"fold-(\d+)")
    # DTFD main1.py prints ">>>>>>>>>>> Validation/Test Epoch: N" then a bare AUC number (roc.py).
    _dtfd_epoch_re = __import__("re").compile(r"(Validation|Test) Epoch:\s*(\d+)")
    _bare_num_re = __import__("re").compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
    _dtfd_state = None
    _dtfd_epoch = 0
    _dtfd_step = 0
    for raw in proc.stdout:  # type: ignore[union-attr]
        line = raw.rstrip("\n")
        lines.append(line)
        if echo:
            print(line, flush=True)
        if on_line is not None:
            try:
                on_line(line)
            except Exception:
                pass
        toks = line.split()
        if "Skipping" in line:
            m = _skip_re.search(line)
            if m:
                _fold = int(m.group(1)) + 1
            continue
        if "Better model found" in line:
            continue  # redundant with the table; parsing it yields mangled keys
        if toks and toks[0] == "epoch" and len(toks) >= 3:
            table_cols = toks
            _cur_fold = _fold
            _fold += 1
            _arm = ("reg" if "mean_squared_error" in toks
                    else "cls" if ("roc_auc_score" in toks or "accuracy" in toks) else "")
            continue
        if table_cols and toks and toks[0].isdigit():
            row = {}
            for col, val in zip(table_cols, toks):
                if col in ("epoch", "time"):
                    continue
                try:
                    row[col] = float(val)
                except ValueError:
                    pass
            if row:
                pfx = f"{_arm}_fold{_cur_fold}_" if _arm else f"fold{_cur_fold}_"
                log({pfx + k: v for k, v in row.items()}, step=int(toks[0]))
            continue
        _dm = _dtfd_epoch_re.search(line)
        if _dm:
            _dtfd_state = "val" if _dm.group(1) == "Validation" else "test"
            _dtfd_epoch = int(_dm.group(2))
            continue
        if _dtfd_state is not None and _bare_num_re.fullmatch(line.strip()):
            _dtfd_step += 1
            log({f"dtfd_{_dtfd_state}_auc": float(line.strip()), "epoch": _dtfd_epoch}, step=_dtfd_step)
            _dtfd_state = None
            continue
        metrics = parse_line(line)
        if metrics:
            epoch += 1
            log({**metrics, "console_line": epoch}, step=epoch)
    rc = proc.wait()
    return rc, "\n".join(lines)
