"""Unified evaluation for every model in this project.

One split file, one metric set, one bootstrap. Models keep their own architecture, loss,
optimizer and hyperparameters; only the data partition and the scoring are shared, so a
difference in AUROC or Spearman comes from the model rather than from the split.

Split file: a CSV with columns patient_id, role, fold (as written by scripts/make_splits.py,
track D). Predictions: a CSV with columns patient_id, y_true, y_score. `y_score` is the model's
continuous output in mut/Mb for regression models, or the positive-class probability for
classifiers; both are thresholded at 10 mut/Mb for the classification metrics.

Usage:
    python -m mmf_tmb.evaluation --preds preds.csv --splits track_d.csv --role external_test \
        --out metrics.json
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

TMB_CUTOFF = 10.0  # mut/Mb, the clinical definition; never tuned


# --------------------------------------------------------------------------- splits
def load_splits(path: str | Path) -> pl.DataFrame:
    """Load a split file and check that it is usable: one role per patient, no duplicates."""
    df = pl.read_csv(path)
    missing = {"patient_id", "role"} - set(df.columns)
    if missing:
        raise ValueError(f"split file missing columns: {sorted(missing)}")
    if "fold" not in df.columns:
        df = df.with_columns(pl.lit(-1).alias("fold"))
    dupes = (df.group_by("patient_id").agg(pl.len().alias("n")).filter(pl.col("n") > 1))
    if dupes.height:
        raise ValueError(f"{dupes.height} patients appear more than once in the split file")
    return df


def assert_disjoint(train_ids, test_ids, what: str = "train/test") -> None:
    overlap = set(map(str, train_ids)) & set(map(str, test_ids))
    if overlap:
        raise AssertionError(
            f"{len(overlap)} patients in both {what}: {sorted(overlap)[:10]}"
        )


def fold_roles(splits: pl.DataFrame, fold: int) -> tuple[list[str], list[str]]:
    """Patient ids for (train, test) in one cross-validation fold.

    A patient is test when it carries this fold number, train when it carries any other fold.
    Validation and external-test rows never enter a fold's train side.
    """
    dev = splits.filter(pl.col("role") == "development")
    test = dev.filter(pl.col("fold") == fold)["patient_id"].to_list()
    train = dev.filter(pl.col("fold") != fold)["patient_id"].to_list()
    assert_disjoint(train, test, f"fold {fold}")
    return train, test


# --------------------------------------------------------------------------- metrics
def regression_metrics(
    y_true, y_score, y_true_transformed=None, y_score_transformed=None
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    ok = np.isfinite(y) & np.isfinite(s)
    y, s = y[ok], s[ok]
    if y.size < 3:
        return {}
    out = {
        "n": int(y.size),
        "spearman": float(_spearman(y, s)),
        "pearson": float(np.corrcoef(y, s)[0, 1]) if y.std() > 0 and s.std() > 0 else float("nan"),
        "mae": float(np.abs(y - s).mean()),
        "mae_tmb": float(np.abs(y - s).mean()),
        "rmse_tmb": float(np.sqrt(np.mean((y - s) ** 2))),
    }
    ss_res = float(((y - s) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    out["r2"] = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    out["r2_tmb"] = out["r2"]
    if y_true_transformed is None or y_score_transformed is None:
        yt, ys = np.log1p(np.maximum(y, 0.0)), np.log1p(np.maximum(s, 0.0))
    else:
        yt, ys = np.asarray(y_true_transformed, dtype=float), np.asarray(y_score_transformed, dtype=float)
        valid = np.isfinite(yt) & np.isfinite(ys)
        yt, ys = yt[valid], ys[valid]
    if len(yt) >= 1:
        ss_res_y = float(((yt - ys) ** 2).sum())
        ss_tot_y = float(((yt - yt.mean()) ** 2).sum())
        out["mae_y"] = float(np.abs(yt - ys).mean())
        out["rmse_y"] = float(np.sqrt(np.mean((yt - ys) ** 2)))
        out["r2_y"] = 1.0 - ss_res_y / ss_tot_y if ss_tot_y > 0 else float("nan")
    return out


def _threshold_candidates(scores: np.ndarray) -> np.ndarray:
    unique = np.unique(scores)
    if len(unique) < 2:
        return np.array([float(unique[0])]) if len(unique) else np.array([0.0])
    return (unique[:-1] + unique[1:]) / 2.0


def youden_threshold(y_true, scores) -> float:
    """Choose the deterministic threshold maximising TPR-FPR."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    ok = np.isfinite(y) & np.isfinite(s)
    y, s = y[ok], s[ok]
    if not len(s) or np.unique(y).size < 2:
        return float(np.median(s)) if len(s) else 0.0
    thresholds = _threshold_candidates(s)
    valid = [t for t in thresholds if 0 < np.count_nonzero(s >= t) < len(s)]
    if valid:
        thresholds = np.asarray(valid)
    else:
        return float(np.nextafter(np.min(s), -np.inf))
    positive = y == 1
    tpr = np.array([(positive & (s >= t)).sum() / positive.sum() for t in thresholds])
    fpr = np.array([((~positive) & (s >= t)).sum() / (~positive).sum() for t in thresholds])
    return float(thresholds[int(np.argmax(tpr - fpr))])


def maxf1_threshold(y_true, scores) -> float:
    """Choose the deterministic threshold maximising F1."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    ok = np.isfinite(y) & np.isfinite(s)
    y, s = y[ok], s[ok]
    if not len(s) or np.unique(y).size < 2:
        return float(np.median(s)) if len(s) else 0.0
    thresholds = _threshold_candidates(s)
    valid = [t for t in thresholds if 0 < np.count_nonzero(s >= t) < len(s)]
    if valid:
        thresholds = np.asarray(valid)
    else:
        return float(np.nextafter(np.min(s), -np.inf))
    f1 = []
    for t in thresholds:
        pred = s >= t
        tp = np.count_nonzero(pred & (y == 1))
        denom = 2 * tp + np.count_nonzero(pred & (y == 0)) + np.count_nonzero(~pred & (y == 1))
        f1.append(2 * tp / denom if denom else 0.0)
    return float(thresholds[int(np.argmax(f1))])


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(1, len(x) + 1, dtype=float)
    # average ties so Spearman matches scipy
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        sums = np.zeros(len(counts))
        np.add.at(sums, inv, ranks)
        ranks = (sums / counts)[inv]
    return ranks


def _spearman(y, s) -> float:
    ry, rs = _ranks(y), _ranks(s)
    if ry.std() == 0 or rs.std() == 0:
        return float("nan")
    return float(np.corrcoef(ry, rs)[0, 1])


def _auroc(y_bin: np.ndarray, score: np.ndarray) -> float:
    """Rank-based AUROC (= Mann-Whitney U), tie-aware, no sklearn dependency."""
    pos = score[y_bin == 1]
    neg = score[y_bin == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1, dtype=float)
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        sums = np.zeros(len(counts))
        np.add.at(sums, inv, ranks)
        ranks = (sums / counts)[inv]
    r_pos = ranks[y_bin == 1].sum()
    return float((r_pos - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def _auprc(y_bin: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(-score, kind="mergesort")
    y = y_bin[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    recall = tp / max(y.sum(), 1)
    prev_recall = np.concatenate([[0.0], recall[:-1]])
    return float(((recall - prev_recall) * precision).sum())


def classification_metrics(y_true, y_score, threshold: float = TMB_CUTOFF,
                           *, probability: bool | None = None,
                           threshold_youden: float | None = None,
                           threshold_maxf1: float | None = None) -> dict[str, float]:
    """AUROC/AUPRC and thresholded metrics at the clinical TMB cutoff (10 mut/Mb).

    `y_true` is TMB in mut/Mb (binarised at `threshold`). `y_score` is either a regression
    prediction in mut/Mb (binarised at `threshold`) or a positive-class probability in [0, 1]
    (binarised at 0.5). `probability=None` picks the probability rule automatically when every
    score lies in [0, 1].
    """
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    ok = np.isfinite(y) & np.isfinite(s)
    y, s = y[ok], s[ok]
    if y.size < 3:
        return {}
    y_bin = (y >= threshold).astype(int)
    if probability is None:
        probability = bool(s.size and np.all(s >= 0.0) and np.all(s <= 1.0))
    pred = (s >= (0.5 if probability else threshold)).astype(int)
    tp = int(((pred == 1) & (y_bin == 1)).sum())
    tn = int(((pred == 0) & (y_bin == 0)).sum())
    fp = int(((pred == 1) & (y_bin == 0)).sum())
    fn = int(((pred == 0) & (y_bin == 1)).sum())
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    f1 = (
        2 * prec * sens / (prec + sens)
        if math.isfinite(prec) and math.isfinite(sens) and prec + sens > 0
        else float("nan")
    )
    out = {
        "n": int(y.size),
        "positives": int(y_bin.sum()),
        "auroc": _auroc(y_bin, s),
        "auprc": _auprc(y_bin, s),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "f1": float(f1),
        "balanced_accuracy": float((sens + spec) / 2) if math.isfinite(sens) and math.isfinite(spec) else float("nan"),
        "sensitivity_raw10": float(sens),
        "specificity_raw10": float(spec),
        "f1_raw10": float(f1),
        "ppv_raw10": float(prec),
        "npv_raw10": float(tn / (tn + fn)) if tn + fn else float("nan"),
        "threshold_raw10": float(threshold),
    }
    for suffix, cut in (
        ("youden", threshold_youden if threshold_youden is not None else youden_threshold(y_bin, s)),
        ("maxf1", threshold_maxf1 if threshold_maxf1 is not None else maxf1_threshold(y_bin, s)),
    ):
        pred_cut = (s >= (0.5 if probability else cut)).astype(int)
        tp_cut = int(((pred_cut == 1) & (y_bin == 1)).sum())
        tn_cut = int(((pred_cut == 0) & (y_bin == 0)).sum())
        fp_cut = int(((pred_cut == 1) & (y_bin == 0)).sum())
        fn_cut = int(((pred_cut == 0) & (y_bin == 1)).sum())
        se = tp_cut / (tp_cut + fn_cut) if tp_cut + fn_cut else float("nan")
        sp = tn_cut / (tn_cut + fp_cut) if tn_cut + fp_cut else float("nan")
        ppv = tp_cut / (tp_cut + fp_cut) if tp_cut + fp_cut else float("nan")
        npv = tn_cut / (tn_cut + fn_cut) if tn_cut + fn_cut else float("nan")
        f1_cut = (
            2 * ppv * se / (ppv + se)
            if math.isfinite(ppv) and math.isfinite(se) and ppv + se > 0
            else float("nan")
        )
        out.update({
            f"sensitivity_{suffix}": float(se),
            f"specificity_{suffix}": float(sp),
            f"f1_{suffix}": float(f1_cut),
            f"ppv_{suffix}": float(ppv),
            f"npv_{suffix}": float(npv),
            f"threshold_{suffix}": float(cut),
        })
    return out


# --------------------------------------------------------------------------- bootstrap
def bootstrap_ci(y_true, y_score, n_boot: int = 1000, seed: int = 0,
                 threshold: float = TMB_CUTOFF, alpha: float = 0.05,
                 probability: bool | None = None) -> dict[str, tuple[float, float]]:
    """Patient-level bootstrap CIs. Resamples patients, not slides or tiles."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y)
    stats: dict[str, list[float]] = {}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        for k, v in {**regression_metrics(y[idx], s[idx]),
                     **classification_metrics(
                         y[idx], s[idx], threshold, probability=probability
                     )}.items():
            if k in ("n", "positives"):
                continue
            if math.isfinite(v):
                stats.setdefault(k, []).append(v)
    out = {}
    for k, vals in stats.items():
        if len(vals) < n_boot // 2:
            continue
        lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        out[k] = (float(lo), float(hi))
    return out


# --------------------------------------------------------------------------- driver
@dataclass
class Evaluation:
    metrics: dict[str, float] = field(default_factory=dict)
    ci: dict[str, tuple[float, float]] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"metrics": self.metrics,
                "ci95": {k: list(v) for k, v in self.ci.items()}}


def evaluate(preds: pl.DataFrame, splits: pl.DataFrame, role: str,
             n_boot: int = 1000, seed: int = 0) -> tuple[Evaluation, int]:
    """Score one set of predictions on one role (external_test, validation, or a dev fold).

    Returns the scores and how many patients of that role had no prediction row.
    """
    want = set(splits.filter(pl.col("role") == role)["patient_id"].to_list())
    if role == "development":
        want = set(splits.filter(pl.col("role") == "development")["patient_id"].to_list())
    df = preds.filter(pl.col("patient_id").is_in(list(want)))
    if df.height == 0:
        raise ValueError(f"no predictions matched role={role}")
    missing = want - set(df["patient_id"].to_list())
    y = df["y_true"].to_numpy()
    s = df["y_score"].to_numpy()
    return Evaluation(
        metrics={**regression_metrics(y, s), **classification_metrics(y, s)},
        ci=bootstrap_ci(y, s, n_boot=n_boot, seed=seed),
    ), len(missing)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True, help="CSV: patient_id, y_true, y_score")
    ap.add_argument("--splits", required=True, help="track D split CSV")
    ap.add_argument("--role", default="external_test",
                    choices=["external_test", "validation", "development"])
    ap.add_argument("--fold", type=int, default=None, help="score one dev fold only")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    preds = pl.read_csv(args.preds)
    splits = load_splits(args.splits)

    if args.fold is None:
        ev, missing = evaluate(preds, splits, args.role, n_boot=args.n_boot)
        payload = {"role": args.role, "patients_missing_predictions": missing, **ev.as_dict()}
    else:
        train, test = fold_roles(splits, args.fold)
        df = preds.filter(pl.col("patient_id").is_in(test))
        y, s = df["y_true"].to_numpy(), df["y_score"].to_numpy()
        ev = Evaluation(metrics={**regression_metrics(y, s), **classification_metrics(y, s)},
                        ci=bootstrap_ci(y, s, n_boot=args.n_boot, seed=args.fold))
        payload = {"role": f"fold_{args.fold}", "n_test": len(test), **ev.as_dict()}

    text = json.dumps(payload, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
