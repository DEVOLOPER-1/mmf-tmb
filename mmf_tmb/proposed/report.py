"""Score an arm with the shared scorer, write its run directory, and emit cross-arm tables."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from mmf_tmb.evaluation import (
    Evaluation,
    bootstrap_ci,
    classification_metrics,
    load_splits,
    regression_metrics,
)
from mmf_tmb.nic.citations import citations_for_keys
from mmf_tmb.proposed.data import Dataset
from mmf_tmb.proposed.head import _HIDDEN_CHOICES, DEFAULT_HEAD, encode
from mmf_tmb.proposed.pipeline import Arm, ArmOutput, RunConfig, run_arm
from mmf_tmb.proposed.stats import jaccard_stability, paired_vs_reference


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_json(obj: Any) -> Any:
    """Replace NaN/Inf floats with None so emitted JSON is strictly RFC 8259 compliant."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def score(preds: pl.DataFrame, splits: pl.DataFrame, n_boot: int = 1000) -> dict:
    """Per-fold metrics, pooled dev OOF, within-TCGA-UCEC OOF, validation, and external with CIs."""
    out: dict[str, Any] = {"folds": {}}
    fold_sources = sorted(s for s in preds["source"].unique().to_list() if s.startswith("fold_"))
    for src in fold_sources:
        df = preds.filter(pl.col("source") == src)
        y, s = df["y_true"].to_numpy(), df["y_score"].to_numpy()
        threshold_youden = float(df["threshold_youden"][0]) if "threshold_youden" in df.columns else None
        threshold_maxf1 = float(df["threshold_maxf1"][0]) if "threshold_maxf1" in df.columns else None
        out["folds"][src] = {
            **regression_metrics(
                y, s,
                df["y_true_y"].to_numpy() if "y_true_y" in df.columns else None,
                df["y_score_y"].to_numpy() if "y_score_y" in df.columns else None,
            ),
            **classification_metrics(
                y, s, probability=False,
                threshold_youden=threshold_youden, threshold_maxf1=threshold_maxf1,
            ),
            "threshold_youden": threshold_youden,
            "threshold_maxf1": threshold_maxf1,
        }

    oof = preds.filter(pl.col("source").str.starts_with("fold_"))
    if oof.height >= 3:
        y_oof, s_oof = oof["y_true"].to_numpy(), oof["y_score"].to_numpy()
        threshold_youden = float(np.median(oof["threshold_youden"].to_numpy())) if "threshold_youden" in oof.columns else None
        threshold_maxf1 = float(np.median(oof["threshold_maxf1"].to_numpy())) if "threshold_maxf1" in oof.columns else None
        development_ids = set(
            splits.filter(pl.col("role") == "development")["patient_id"].to_list()
        )
        missing_dev = len(development_ids - set(oof["patient_id"].to_list()))
        out["development"] = {
            "metrics": {
                **regression_metrics(
                    y_oof, s_oof,
                    oof["y_true_y"].to_numpy() if "y_true_y" in oof.columns else None,
                    oof["y_score_y"].to_numpy() if "y_score_y" in oof.columns else None,
                ),
                **classification_metrics(
                    y_oof,
                    s_oof,
                    probability=False,
                    threshold_youden=threshold_youden,
                    threshold_maxf1=threshold_maxf1,
                ),
            },
            "ci95": {k: list(v) for k, v in bootstrap_ci(
                y_oof, s_oof, n_boot=n_boot, probability=False
            ).items()},
            "patients_missing_predictions": missing_dev,
            "threshold_youden": threshold_youden,
            "threshold_maxf1": threshold_maxf1,
        }
        if "cohort" in splits.columns:
            ucec_ids = set(
                splits.filter(
                    (pl.col("role") == "development") & (pl.col("cohort") == "TCGA-UCEC")
                )["patient_id"].to_list()
            )
            ucec_df = oof.filter(pl.col("patient_id").is_in(list(ucec_ids)))
            if ucec_df.height >= 3:
                yu, su = ucec_df["y_true"].to_numpy(), ucec_df["y_score"].to_numpy()
                ev_u = Evaluation(
                    metrics={
                        **regression_metrics(
                            yu, su,
                            ucec_df["y_true_y"].to_numpy() if "y_true_y" in ucec_df.columns else None,
                            ucec_df["y_score_y"].to_numpy() if "y_score_y" in ucec_df.columns else None,
                        ),
                        **classification_metrics(
                            yu, su,
                            threshold_youden=threshold_youden,
                            threshold_maxf1=threshold_maxf1,
                            probability=False,
                        ),
                    },
                    ci=bootstrap_ci(yu, su, n_boot=n_boot, seed=0, probability=False),
                )
                out["development_ucec"] = {
                    **ev_u.as_dict(),
                    "patients_missing_predictions": len(ucec_ids - set(ucec_df["patient_id"].to_list())),
                }

    for role in ("validation", "external_test"):
        df = preds.filter(pl.col("source") == role)
        if df.height == 0:
            continue
        y, s = df["y_true"].to_numpy(), df["y_score"].to_numpy()
        threshold_youden = float(df["threshold_youden"][0]) if "threshold_youden" in df.columns else None
        threshold_maxf1 = float(df["threshold_maxf1"][0]) if "threshold_maxf1" in df.columns else None
        role_ids = set(splits.filter(pl.col("role") == role)["patient_id"].to_list())
        missing = len(role_ids - set(df["patient_id"].to_list()))
        ci = bootstrap_ci(y, s, n_boot=n_boot, probability=False)
        out[role] = {
            "metrics": {
                **regression_metrics(
                    y, s,
                    df["y_true_y"].to_numpy() if "y_true_y" in df.columns else None,
                    df["y_score_y"].to_numpy() if "y_score_y" in df.columns else None,
                ),
                **classification_metrics(
                    y, s, probability=False,
                    threshold_youden=threshold_youden, threshold_maxf1=threshold_maxf1,
                ),
            },
            "ci95": {k: list(v) for k, v in ci.items()},
            "patients_missing_predictions": missing,
            "threshold_youden": threshold_youden,
            "threshold_maxf1": threshold_maxf1,
        }
    return _sanitize_json(out)


def fold_summary(scores: dict) -> dict[str, tuple[float, float]]:
    if not scores.get("folds"):
        return {}
    metrics = next(iter(scores["folds"].values())).keys()
    summary: dict[str, tuple[float, float]] = {}
    for m in metrics:
        raw = [f[m] for f in scores["folds"].values() if f.get(m) is not None]
        arr = np.asarray(raw, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            summary[m] = (float("nan"), float("nan"))
        elif arr.size == 1:
            summary[m] = (float(arr[0]), 0.0)
        else:
            summary[m] = (float(np.nanmean(arr)), float(np.nanstd(arr, ddof=1)))
    return summary


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _can_resume(out: Path, expected_manifest: dict, *, require_shap: bool = False) -> bool:
    manifest_p = out / "run_manifest.json"
    scores_p = out / "scores.json"
    reports_p = out / "fit_reports.json"
    if not (manifest_p.is_file() and scores_p.is_file() and reports_p.is_file()):
        return False
    if require_shap and not (
        (out / "shap_modality_attribution.csv").is_file()
        and (out / "shap_feature_importance.csv").is_file()
    ):
        return False
    try:
        prev = json.loads(manifest_p.read_text(encoding="utf-8"))
    except Exception:
        return False
    keys = (
        "arm",
        "config",
        "split_sha256",
        "embeddings_sha256",
        "hovernet_sha256",
        "backbones",
        "n_patients",
        "phi_bounds",
    )
    return all(prev.get(k) == expected_manifest.get(k) for k in keys)


def _purge_dir(out: Path) -> None:
    for name in (
        "patient_preds.csv",
        "scores.json",
        "fit_reports.json",
        "run_manifest.json",
        "shap_modality_attribution.csv",
        "shap_feature_importance.csv",
    ):
        (out / name).unlink(missing_ok=True)


def run_and_write(
    arm: Arm,
    data: Dataset,
    cfg: RunConfig,
    out_dir: str | Path,
    split_path: str | Path,
    embeddings_path: str | Path,
    n_boot: int = 1000,
    *,
    hovernet_path: str | Path | None = None,
    overwrite: bool = False,
    collect_shap: bool = False,
) -> dict:
    out = Path(out_dir) / arm.name
    out.mkdir(parents=True, exist_ok=True)
    split_sha = sha256(split_path)
    emb_sha = sha256(embeddings_path)
    hv_sha = sha256(hovernet_path) if (hovernet_path is not None and Path(hovernet_path).is_file()) else None

    block_widths = {
        name: sl.stop - sl.start for name, sl in zip(data.block_names, data.blocks, strict=True)
    }
    head_key = ("pso" if (arm.bilevel and not arm.head_search) else arm.head_search)
    manifest = {
        "arm": asdict(arm),
        "config": asdict(cfg),
        "citations": citations_for_keys(arm.mask_search, head_key),
        "split_file": str(split_path),
        "split_sha256": split_sha,
        "embeddings_sha256": emb_sha,
        "hovernet_sha256": hv_sha,
        "backbones": block_widths,
        "n_patients": int(len(data.patient_ids)),
        "git_sha": _git_sha(),
        "target_transform": cfg.target_transform,
        "phi_bounds": {
            "hidden_choices": list(_HIDDEN_CHOICES),
            "dropout": [0.05, 0.70],
            "lr": [10.0**-4.5, 1.0e-2],
            "weight_decay": [1.0e-7, 1.0],
            "alpha_hover": [0.10, 10.0],
            "default_head": asdict(DEFAULT_HEAD),
            "default_u0": encode(DEFAULT_HEAD, has_hovernet=data.has_hovernet).tolist(),
        },
    }

    if not overwrite and _can_resume(out, manifest, require_shap=collect_shap):
        resumed_payload: dict[str, Any] = {
            "scores": json.loads((out / "scores.json").read_text(encoding="utf-8")),
            "reports": json.loads((out / "fit_reports.json").read_text(encoding="utf-8")),
            "manifest": json.loads((out / "run_manifest.json").read_text(encoding="utf-8")),
            "resumed": True,
        }
        if collect_shap:
            resumed_payload["shap_mod_df"] = pl.read_csv(out / "shap_modality_attribution.csv")
            resumed_payload["shap_feat_df"] = pl.read_csv(out / "shap_feature_importance.csv")
        return resumed_payload

    _purge_dir(out)
    result: ArmOutput = run_arm(
        arm,
        data,
        cfg,
        track_meta={
            "split_sha256": split_sha,
            "embeddings_sha256": emb_sha,
            "hovernet_sha256": hv_sha or "",
        },
        collect_shap=collect_shap,
    )
    result.preds.write_csv(out / "patient_preds.csv")
    manifest["max_cap"] = {k: r.max_cap for k, r in result.reports.items()}
    scores = score(result.preds, load_splits(split_path), n_boot)
    reports = {
        k: {
            "n_selected": r.n_selected,
            "n_selected_fm": r.n_selected_fm,
            "n_selected_hovernet": r.n_selected_hovernet,
            "n_selected_total": r.n_selected_total,
            "head": asdict(r.head),
            "search_evals": r.search_evals,
            "history": r.history,
            "selected": r.selected.tolist(),
            "seconds": round(r.seconds, 1),
            "max_cap": r.max_cap,
            "target_transform": r.target_transform,
            "threshold_youden": r.threshold_youden,
            "threshold_maxf1": r.threshold_maxf1,
        }
        for k, r in result.reports.items()
    }
    (out / "scores.json").write_text(json.dumps(scores, indent=2, allow_nan=False), encoding="utf-8")
    (out / "fit_reports.json").write_text(
        json.dumps(_sanitize_json(reports), allow_nan=False), encoding="utf-8"
    )
    (out / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
    )
    _log_summary(arm, cfg, scores, reports)
    payload: dict[str, Any] = {
        "scores": scores,
        "reports": reports,
        "manifest": manifest,
        "resumed": False,
    }
    if collect_shap:
        from mmf_tmb.proposed.explain import compute_arm_shap

        mod_df, feat_df = compute_arm_shap(arm.name, result.shap_bundles, data, seed=cfg.seed)
        mod_df.write_csv(out / "shap_modality_attribution.csv")
        feat_df.write_csv(out / "shap_feature_importance.csv")
        payload["shap_bundles"] = result.shap_bundles
        payload["shap_mod_df"] = mod_df
        payload["shap_feat_df"] = feat_df
    return payload


def _log_summary(arm: Arm, cfg: RunConfig, scores: dict, reports: dict) -> None:
    """Push the finished-run table to the dashboard (no-op when tracking is disabled)."""
    from mmf_tmb import tracking

    if not tracking.available():
        return

    summary = fold_summary(scores)
    ext = scores.get("external_test", {}).get("metrics", {})
    oof = scores.get("development", {}).get("metrics", {})
    ucec = scores.get("development_ucec", {}).get("metrics", {})
    selections = [np.array(r["selected"]) for k, r in reports.items() if k.startswith("fold_")]
    tracking.start(
        f"proposed_elf_nic-{arm.name}-summary",
        config={"arm": arm.name, "budget": cfg.budget, "seed": cfg.seed},
    )
    metrics_payload: dict[str, Any] = {
        "cv_spearman": summary.get("spearman", (float("nan"), 0.0))[0],
        "cv_spearman_sd": summary.get("spearman", (0.0, float("nan")))[1],
        "cv_mae": summary.get("mae", (float("nan"), 0.0))[0],
        "n_selected_final": reports["final"]["n_selected_total"],
        "jaccard_stability": jaccard_stability(selections),
    }
    if "spearman" in oof:
        metrics_payload["oof_spearman"] = oof["spearman"]
    if "spearman" in ucec:
        metrics_payload["ucec_oof_spearman"] = ucec["spearman"]
    if "spearman" in ext:
        metrics_payload["cptac_spearman"] = ext["spearman"]
        metrics_payload["cptac_auroc"] = ext.get("auroc")
        metrics_payload["cptac_mae"] = ext.get("mae")
    tracking.log({k: v for k, v in metrics_payload.items() if v is not None and math.isfinite(float(v))})
    tracking.finish()


def write_cross_arm_tables(
    results: dict[str, dict],
    out_dir: str | Path,
    reference: str = "transfer_l2sp",
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Write `ablation_results_summary.csv` and `paired_vs_reference.csv` under `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    per_fold_spearman: dict[str, list[float]] = {}
    for arm_name, res in results.items():
        sc = res["scores"]
        reps = res["reports"]
        fs = fold_summary(sc)
        oof = sc.get("development", {}).get("metrics", {})
        ucec = sc.get("development_ucec", {}).get("metrics", {})
        ext = sc.get("external_test", {}).get("metrics", {})
        selections = [np.array(r["selected"]) for k, r in reps.items() if k.startswith("fold_")]

        fold_vals = [f.get("spearman") for f in sc.get("folds", {}).values()]
        if fold_vals and all(v is not None and math.isfinite(float(v)) for v in fold_vals):
            per_fold_spearman[arm_name] = [float(v) for v in fold_vals]

        rows.append(
            {
                "arm": arm_name,
                "fold_mean_spearman": fs.get("spearman", (None, None))[0],
                "fold_sd_spearman": fs.get("spearman", (None, None))[1],
                "fold_mean_mae": fs.get("mae", (None, None))[0],
                "fold_sd_mae": fs.get("mae", (None, None))[1],
                "fold_mean_auroc": fs.get("auroc", (None, None))[0],
                "fold_sd_auroc": fs.get("auroc", (None, None))[1],
                "oof_spearman": oof.get("spearman"),
                "oof_auroc": oof.get("auroc"),
                "oof_mae": oof.get("mae"),
                "ucec_oof_spearman": ucec.get("spearman"),
                "ucec_oof_auroc": ucec.get("auroc"),
                "cptac_spearman": ext.get("spearman"),
                "cptac_auroc": ext.get("auroc"),
                "cptac_auprc": ext.get("auprc"),
                "cptac_mae": ext.get("mae"),
                "n_selected_final": reps["final"].get("n_selected_total", reps["final"]["n_selected"]),
                "jaccard_stability": jaccard_stability(selections),
            }
        )

    summary_df = pl.DataFrame(rows)
    summary_df.write_csv(out / "ablation_results_summary.csv")

    ref_key = reference if reference in per_fold_spearman else next(iter(per_fold_spearman), None)
    paired_rows = []
    if ref_key is not None and len(per_fold_spearman) >= 2:
        pvals = paired_vs_reference(per_fold_spearman, ref_key)
        ref_mean = float(np.mean(per_fold_spearman[ref_key]))
        for arm_name, p_adj in sorted(pvals.items()):
            delta = float(np.mean(per_fold_spearman[arm_name]) - ref_mean)
            paired_rows.append(
                {
                    "arm": arm_name,
                    "reference": ref_key,
                    "delta_fold_spearman": delta,
                    "wilcoxon_holm_p": p_adj,
                }
            )
    paired_df = (
        pl.DataFrame(paired_rows)
        if paired_rows
        else pl.DataFrame(
            schema={
                "arm": pl.Utf8,
                "reference": pl.Utf8,
                "delta_fold_spearman": pl.Float64,
                "wilcoxon_holm_p": pl.Float64,
            }
        )
    )
    paired_df.write_csv(out / "paired_vs_reference.csv")
    return summary_df, paired_df
