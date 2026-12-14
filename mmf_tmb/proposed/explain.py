"""Explainability and diagnostic exports for the proposed ELF + NIC benchmark.

Produces:
  - `selected_feature_stability.csv`: per-feature fold frequency, block name, Jaccard stability,
    and per-backbone selection share across outer folds.
  - `shap_modality_attribution.csv` + `shap_beeswarm_bar.png`: post-hoc `shap.GradientExplainer`
    `|SHAP|` attribution across ELF backbones and optional HoVer-Net features on held-out folds.
  - `bilevel_convergence.png`: best-so-far inner-CV fitness trajectories across searched arms.
  - `parity_scatter.png`: predicted vs observed TMB on held-out folds / external test.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import polars as pl

from mmf_tmb.proposed.data import Dataset
from mmf_tmb.proposed.pipeline import ShapBundle
from mmf_tmb.proposed.stats import backbone_share, jaccard_stability

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _block_for_index(idx: int, blocks: list[slice], names: list[str]) -> str:
    for sl, name in zip(blocks, names, strict=True):
        if sl.start <= idx < sl.stop:
            return name
    return "unknown"


def export_feature_stability(
    reports_by_arm: dict[str, dict],
    data: Dataset,
    out_dir: str | Path,
) -> pl.DataFrame:
    """Export per-feature selection frequency, Jaccard stability, and per-backbone share."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    for arm_name, reps in reports_by_arm.items():
        fold_keys = sorted(k for k in reps if k.startswith("fold_"))
        if not fold_keys:
            continue
        selections = [np.asarray(reps[k]["selected"], dtype=int) for k in fold_keys]
        jacc = jaccard_stability(selections)
        n_folds = len(selections)

        counts: dict[int, int] = {}
        for sel in selections:
            for idx in sel:
                counts[int(idx)] = counts.get(int(idx), 0) + 1

        pooled = np.concatenate(selections) if selections else np.empty(0, dtype=int)
        shares = backbone_share(pooled, data.blocks, data.block_names)

        for idx, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            bname = _block_for_index(idx, data.blocks, data.block_names)
            fname = data.feature_names[idx] if idx < len(data.feature_names) else f"f_{idx}"
            rows.append(
                {
                    "arm": arm_name,
                    "feature_index": idx,
                    "feature_name": fname,
                    "block": bname,
                    "fold_count": cnt,
                    "selection_freq": cnt / n_folds,
                    "arm_jaccard": jacc,
                    "block_share": shares.get(bname, 0.0),
                }
            )

    df = (
        pl.DataFrame(rows)
        if rows
        else pl.DataFrame(
            schema={
                "arm": pl.Utf8,
                "feature_index": pl.Int64,
                "feature_name": pl.Utf8,
                "block": pl.Utf8,
                "fold_count": pl.Int64,
                "selection_freq": pl.Float64,
                "arm_jaccard": pl.Float64,
                "block_share": pl.Float64,
            }
        )
    )
    df.write_csv(out / "selected_feature_stability.csv")
    return df


_SHAP_MOD_SCHEMA = {
    "arm": pl.Utf8,
    "fold": pl.Utf8,
    "block": pl.Utf8,
    "n_features": pl.Int64,
    "abs_shap_mass": pl.Float64,
    "pct_shap_mass": pl.Float64,
    "mean_abs_shap_per_feature": pl.Float64,
}

_SHAP_FEAT_SCHEMA = {
    "arm": pl.Utf8,
    "feature_name": pl.Utf8,
    "cum_abs_shap": pl.Float64,
}


def compute_arm_shap(
    arm_name: str,
    bundles: list[ShapBundle],
    data: Dataset,
    *,
    max_bg: int = 64,
    max_eval: int = 128,
    seed: int = 0,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Compute held-out `shap.GradientExplainer` modality & feature tables for a single arm."""
    import shap
    import torch

    rng = np.random.default_rng(seed)
    mod_rows = []
    feat_accum: dict[str, float] = {}

    for bundle in bundles:
        if len(bundle.x_eval) == 0 or len(bundle.x_background) == 0:
            continue
        bg = bundle.x_background
        ev = bundle.x_eval
        if len(bg) > max_bg:
            bg = bg[rng.choice(len(bg), size=max_bg, replace=False)]
        if len(ev) > max_eval:
            ev = ev[rng.choice(len(ev), size=max_eval, replace=False)]

        model = bundle.model.cpu().eval()
        bg_t = torch.from_numpy(np.asarray(bg, dtype=np.float32))
        ev_t = torch.from_numpy(np.asarray(ev, dtype=np.float32))
        explainer = shap.GradientExplainer(model, bg_t)
        sv = explainer.shap_values(ev_t)
        if isinstance(sv, list):
            sv = sv[0]
        sv = np.asarray(sv, dtype=np.float64)
        if sv.ndim == 3:
            sv = sv[..., 0]
        mean_abs = np.mean(np.abs(sv), axis=0)
        total_mass = float(mean_abs.sum())
        if total_mass <= 0.0:
            continue

        block_mass: dict[str, float] = dict.fromkeys(data.block_names, 0.0)
        block_counts: dict[str, int] = dict.fromkeys(data.block_names, 0)
        for j, feat_idx in enumerate(bundle.selected):
            bname = _block_for_index(int(feat_idx), data.blocks, data.block_names)
            val = float(mean_abs[j])
            block_mass[bname] = block_mass.get(bname, 0.0) + val
            block_counts[bname] = block_counts.get(bname, 0) + 1
            fname = (
                data.feature_names[int(feat_idx)]
                if int(feat_idx) < len(data.feature_names)
                else f"f_{int(feat_idx)}"
            )
            feat_accum[fname] = feat_accum.get(fname, 0.0) + val

        for bname in data.block_names:
            cnt = block_counts.get(bname, 0)
            mass = block_mass.get(bname, 0.0)
            mod_rows.append(
                {
                    "arm": arm_name,
                    "fold": bundle.fold,
                    "block": bname,
                    "n_features": cnt,
                    "abs_shap_mass": mass,
                    "pct_shap_mass": 100.0 * mass / total_mass,
                    "mean_abs_shap_per_feature": mass / max(1, cnt),
                }
            )

    mod_df = pl.DataFrame(mod_rows) if mod_rows else pl.DataFrame(schema=_SHAP_MOD_SCHEMA)
    feat_rows = [
        {"arm": arm_name, "feature_name": k, "cum_abs_shap": v}
        for k, v in sorted(feat_accum.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    feat_df = pl.DataFrame(feat_rows) if feat_rows else pl.DataFrame(schema=_SHAP_FEAT_SCHEMA)
    return mod_df, feat_df


def compute_shap_attribution(
    bundles_by_arm: dict[str, list[ShapBundle]],
    data: Dataset,
    out_dir: str | Path,
    *,
    cached_mod_dfs: list[pl.DataFrame] | None = None,
    cached_feat_dfs: list[pl.DataFrame] | None = None,
    max_bg: int = 64,
    max_eval: int = 128,
    seed: int = 0,
) -> pl.DataFrame:
    """Compute or aggregate held-out `shap.GradientExplainer` attribution per backbone / modality.

    Writes `shap_modality_attribution.csv` and `shap_beeswarm_bar.png` under `out_dir`.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    mod_parts: list[pl.DataFrame] = [df for df in (cached_mod_dfs or []) if df.height > 0]
    feat_parts: list[pl.DataFrame] = [df for df in (cached_feat_dfs or []) if df.height > 0]

    for arm_name, bundles in bundles_by_arm.items():
        if not bundles:
            continue
        m_df, f_df = compute_arm_shap(
            arm_name, bundles, data, max_bg=max_bg, max_eval=max_eval, seed=seed
        )
        if m_df.height > 0:
            mod_parts.append(m_df)
        if f_df.height > 0:
            feat_parts.append(f_df)

    df = pl.concat(mod_parts) if mod_parts else pl.DataFrame(schema=_SHAP_MOD_SCHEMA)
    df.write_csv(out / "shap_modality_attribution.csv")

    top_feat_accum: dict[str, float] = {}
    if feat_parts:
        f_all = pl.concat(feat_parts)
        for row in f_all.group_by("feature_name").agg(pl.col("cum_abs_shap").sum()).iter_rows(named=True):
            top_feat_accum[str(row["feature_name"])] = float(row["cum_abs_shap"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    if df.height > 0:
        agg = (
            df.group_by("block")
            .agg(pl.col("pct_shap_mass").mean().alias("mean_pct"))
            .sort("mean_pct", descending=True)
        )
        axes[0].barh(agg["block"].to_list()[::-1], agg["mean_pct"].to_list()[::-1])
        axes[0].set_xlabel("Mean % |SHAP| mass")
        axes[0].set_title("Modality / backbone attribution")
    else:
        axes[0].text(0.5, 0.5, "No SHAP data", ha="center", va="center")

    if top_feat_accum:
        top = sorted(top_feat_accum.items(), key=lambda kv: -kv[1])[:20]
        labels = [k for k, _ in top][::-1]
        vals = [v for _, v in top][::-1]
        axes[1].barh(labels, vals)
        axes[1].set_xlabel("Cumulative mean |SHAP|")
        axes[1].set_title("Top-20 features")
    else:
        axes[1].text(0.5, 0.5, "No feature data", ha="center", va="center")

    fig.tight_layout()
    fig.savefig(out / "shap_beeswarm_bar.png", dpi=150)
    plt.close(fig)
    return df


def plot_bilevel_convergence(results: dict[str, dict], out_dir: str | Path) -> Path:
    """Plot best-so-far inner-CV fitness across evaluations for all searched arms."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    plotted = False
    for arm_name, res in results.items():
        hist = res.get("reports", {}).get("final", {}).get("history", [])
        if hist:
            ax.plot(np.arange(1, len(hist) + 1), hist, label=arm_name)
            plotted = True
    ax.set_xlabel("Fitness evaluations")
    ax.set_ylabel("Best inner-CV fitness (lower is better)")
    ax.set_title("Search convergence")
    if plotted:
        ax.legend(fontsize=7, ncol=2)
    else:
        ax.text(0.5, 0.5, "No searched arms", ha="center", va="center")
    fig.tight_layout()
    path = out / "bilevel_convergence.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_parity_scatter(
    preds_by_arm: dict[str, pl.DataFrame],
    out_dir: str | Path,
    source: str = "external_test",
) -> Path:
    """Plot observed vs predicted log10(TMB + 0.001) parity scatter for each arm."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    arms = list(preds_by_arm)
    ncols = min(3, max(1, len(arms)))
    nrows = int(np.ceil(max(1, len(arms)) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows), squeeze=False)
    for idx, arm_name in enumerate(arms):
        ax = axes[idx // ncols][idx % ncols]
        df = preds_by_arm[arm_name]
        sub = df.filter(pl.col("source") == source)
        if sub.height == 0:
            sub = df.filter(pl.col("source").str.starts_with("fold_"))
        if sub.height > 0:
            yt = np.log10(sub["y_true"].to_numpy() + 1e-3)
            yp = np.log10(np.maximum(0.0, sub["y_score"].to_numpy()) + 1e-3)
            ax.scatter(yt, yp, s=12, alpha=0.65)
            lo = float(min(yt.min(), yp.min()))
            hi = float(max(yt.max(), yp.max()))
            ax.plot([lo, hi], [lo, hi], linestyle="--", color="gray", linewidth=1.0)
        ax.set_title(arm_name, fontsize=9)
        ax.set_xlabel("Observed log10(TMB)")
        ax.set_ylabel("Predicted log10(TMB)")
    for idx in range(len(arms), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    fig.tight_layout()
    path = out / "parity_scatter.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
