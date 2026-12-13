"""Score an arm with the shared scorer and write its run directory."""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from mmf_tmb.evaluation import (
    classification_metrics,
    evaluate,
    load_splits,
    regression_metrics,
)
from mmf_tmb.proposed.data import BACKBONES, Dataset
from mmf_tmb.proposed.pipeline import Arm, ArmOutput, RunConfig, run_arm


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def score(preds: pl.DataFrame, splits: pl.DataFrame, n_boot: int = 1000) -> dict:
    """Per-fold metrics (mean and sd are taken downstream), validation, and external with CIs."""
    out: dict = {"folds": {}}
    for src in sorted(s for s in preds["source"].unique().to_list() if s.startswith("fold_")):
        df = preds.filter(pl.col("source") == src)
        y, s = df["y_true"].to_numpy(), df["y_score"].to_numpy()
        out["folds"][src] = {**regression_metrics(y, s), **classification_metrics(y, s)}
    for role in ("validation", "external_test"):
        df = preds.filter(pl.col("source") == role)
        ev, missing = evaluate(df, splits, role, n_boot=n_boot)
        out[role] = {**ev.as_dict(), "patients_missing_predictions": missing}
    return out


def fold_summary(scores: dict) -> dict[str, tuple[float, float]]:
    metrics = next(iter(scores["folds"].values())).keys()
    return {
        m: (
            float(np.mean([f[m] for f in scores["folds"].values()])),
            float(np.std([f[m] for f in scores["folds"].values()], ddof=1)),
        )
        for m in metrics
    }


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_and_write(arm: Arm, data: Dataset, cfg: RunConfig, out_dir: str | Path,
                  split_path: str | Path, embeddings_path: str | Path,
                  n_boot: int = 1000) -> dict:  # fmt: skip
    out = Path(out_dir) / arm.name
    out.mkdir(parents=True, exist_ok=True)
    split_sha, emb_sha = sha256(split_path), sha256(embeddings_path)
    result: ArmOutput = run_arm(
        arm, data, cfg, track_meta={"split_sha256": split_sha, "embeddings_sha256": emb_sha}
    )
    result.preds.write_csv(out / "patient_preds.csv")
    scores = score(result.preds, load_splits(split_path), n_boot)
    reports = {
        k: {
            "n_selected": r.n_selected,
            "head": asdict(r.head),
            "search_evals": r.search_evals,
            "history": r.history,
            "selected": r.selected.tolist(),
            "seconds": round(r.seconds, 1),
        }
        for k, r in result.reports.items()
    }
    manifest = {
        "arm": asdict(arm),
        "config": asdict(cfg),
        "split_file": str(split_path),
        "split_sha256": split_sha,
        "embeddings_sha256": emb_sha,
        "backbones": BACKBONES,
        "n_patients": int(len(data.patient_ids)),
        "git_sha": _git_sha(),
    }
    (out / "scores.json").write_text(json.dumps(scores, indent=2))
    (out / "fit_reports.json").write_text(json.dumps(reports))
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    _log_summary(arm, cfg, scores, reports)
    return {"scores": scores, "reports": reports, "manifest": manifest}


def _log_summary(arm: Arm, cfg: RunConfig, scores: dict, reports: dict) -> None:
    """Push the finished-run table to the dashboard (no-op when tracking is disabled)."""
    from mmf_tmb import tracking

    if not tracking.available():
        return
    from mmf_tmb.proposed.stats import jaccard_stability

    summary = fold_summary(scores)
    ext = scores["external_test"]["metrics"]
    selections = [np.array(r["selected"]) for k, r in reports.items() if k.startswith("fold_")]
    tracking.start(f"proposed_elf_nic-{arm.name}-summary",
                   config={"arm": arm.name, "budget": cfg.budget, "seed": cfg.seed})
    tracking.log({
        "cv_spearman": summary["spearman"][0], "cv_spearman_sd": summary["spearman"][1],
        "cv_mae": summary["mae"][0],
        "cptac_spearman": ext["spearman"], "cptac_auroc": ext["auroc"], "cptac_mae": ext["mae"],
        "n_selected_final": reports["final"]["n_selected"],
        "jaccard_stability": jaccard_stability(selections),
    })
    tracking.finish()
