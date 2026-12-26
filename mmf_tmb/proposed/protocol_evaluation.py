"""Plain-table Protocol v1 metrics, sensitivity slices, and block attribution utilities."""
from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from mmf_tmb.evaluation import _auprc, _auroc, _spearman
from mmf_tmb.protocol import TMB_HIGH_CUTOFF, assert_evaluable_binary_cohort

ESTIMATOR_METADATA = {
    "GDC recount": {
        "subset_note": "38-patient GDC recount subset",
        "territory_assumption_mb": 30,
    }
}


def _metric_values(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    score = np.asarray(y_score, dtype=float)
    valid = np.isfinite(y) & np.isfinite(score)
    y, score = y[valid], score[valid]
    if not len(y):
        return {}
    residual = score - y
    y_bin = y >= TMB_HIGH_CUTOFF
    pred_bin = score >= TMB_HIGH_CUTOFF
    tp = int(np.sum(y_bin & pred_bin))
    tn = int(np.sum(~y_bin & ~pred_bin))
    fp = int(np.sum(~y_bin & pred_bin))
    fn = int(np.sum(y_bin & ~pred_bin))
    return {
        "MAE": float(np.mean(np.abs(residual))),
        "RMSE": float(np.sqrt(np.mean(residual**2))),
        "Spearman rho": float(_spearman(y, score)),
        "Pearson r": float(np.corrcoef(y, score)[0, 1])
        if np.std(y) > 0 and np.std(score) > 0
        else float("nan"),
        "R^2": float(1.0 - np.sum(residual**2) / np.sum((y - y.mean()) ** 2))
        if np.sum((y - y.mean()) ** 2) > 0
        else float("nan"),
        "AUROC": _auroc(y_bin.astype(int), score),
        "AUPRC": _auprc(y_bin.astype(int), score),
        "Sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "Specificity": tn / (tn + fp) if tn + fp else float("nan"),
    }


def patient_grouped_bootstrap_ci(
    frame: pl.DataFrame,
    *,
    n_bootstrap: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, tuple[float, float]]:
    """Percentile confidence intervals resampling patient IDs, not individual rows."""
    required = {"patient_id", "y_true", "y_score"}
    if missing := required - set(frame.columns):
        raise ValueError(f"prediction table missing columns: {sorted(missing)}")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    patients = sorted(frame.get_column("patient_id").cast(pl.Utf8).unique().to_list())
    if not patients:
        return {}
    rows_by_patient = {
        patient: frame.filter(pl.col("patient_id").cast(pl.Utf8) == patient)
        for patient in patients
    }
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {}
    for _ in range(n_bootstrap):
        selected = rng.choice(patients, size=len(patients), replace=True)
        y = np.concatenate([rows_by_patient[p]["y_true"].to_numpy() for p in selected])
        score = np.concatenate([rows_by_patient[p]["y_score"].to_numpy() for p in selected])
        for name, value in _metric_values(y, score).items():
            if math.isfinite(value):
                samples.setdefault(name, []).append(value)
    return {
        name: (
            float(np.percentile(values, 100 * alpha / 2)),
            float(np.percentile(values, 100 * (1 - alpha / 2))),
        )
        for name, values in samples.items()
        if values
    }


def evaluate_predictions(
    frame: pl.DataFrame,
    *,
    n_bootstrap: int = 1000,
    seed: int = 0,
    per_cohort_binary: bool = False,
) -> dict[str, object]:
    """Compute all requested metrics and deterministic grouped-bootstrap intervals."""
    if per_cohort_binary:
        if "cohort" not in frame.columns:
            raise ValueError("per-cohort binary evaluation requires a cohort column")
        for cohort in frame.get_column("cohort").drop_nulls().unique().to_list():
            assert_evaluable_binary_cohort(str(cohort))
    return {
        "metrics": _metric_values(
            frame.get_column("y_true").to_numpy(), frame.get_column("y_score").to_numpy()
        ),
        "ci95": patient_grouped_bootstrap_ci(
            frame, n_bootstrap=n_bootstrap, seed=seed
        ),
    }


def evaluate_per_cohort_binary(
    predictions: pl.DataFrame,
    *,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> dict[str, dict[str, object]]:
    """Emit cohort-level classification metrics only for protocol-evaluable cohorts."""
    if "cohort" not in predictions.columns:
        raise ValueError("per-cohort binary evaluation requires a cohort column")
    output = {}
    for cohort in predictions.get_column("cohort").drop_nulls().unique().to_list():
        assert_evaluable_binary_cohort(str(cohort))
        subset = predictions.filter(pl.col("cohort") == cohort)
        report = evaluate_predictions(subset, n_bootstrap=n_bootstrap, seed=seed)
        output[str(cohort)] = {
            "metrics": {
                name: value
                for name, value in report["metrics"].items()
                if name in {"AUROC", "AUPRC", "Sensitivity", "Specificity"}
            },
            "ci95": {
                name: interval
                for name, interval in report["ci95"].items()
                if name in {"AUROC", "AUPRC", "Sensitivity", "Specificity"}
            },
        }
    return output


def evaluate_internal_external(
    predictions: pl.DataFrame,
    *,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> dict[str, object]:
    """Report TCGA-UCEC internal and CPTAC-UCEC external metrics and external-minus-internal gaps."""
    if "cohort" not in predictions.columns:
        raise ValueError("predictions must include cohort")
    internal = predictions.filter(pl.col("cohort") == "TCGA-UCEC")
    external = predictions.filter(pl.col("cohort") == "CPTAC-UCEC")
    internal_report = evaluate_predictions(internal, n_bootstrap=n_bootstrap, seed=seed)
    external_report = evaluate_predictions(
        external, n_bootstrap=n_bootstrap, seed=seed + 1
    )
    a = internal_report["metrics"]
    b = external_report["metrics"]
    gap = {
        name: float(b[name] - a[name])
        for name in a.keys() & b.keys()
        if math.isfinite(a[name]) and math.isfinite(b[name])
    }
    return {"TCGA-UCEC": internal_report, "CPTAC-UCEC": external_report,
            "generalization_gap_external_minus_internal": gap}


def protocol_sensitivity_slices(
    predictions: pl.DataFrame,
    *,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> dict[str, object]:
    """Expose the prespecified unmasked, annotated-only, and estimator-stratified slices."""
    required = {"cohort", "tmb_estimator"}
    if missing := required - set(predictions.columns):
        raise ValueError(f"predictions missing sensitivity metadata: {sorted(missing)}")
    annotated = predictions.filter(
        pl.col("cohort").is_in(["TCGA-UCEC", "TCGA-CESC", "TCGA-OV"])
    )
    unmasked_internal_external = predictions.filter(
        pl.col("cohort").is_in(["TCGA-UCEC", "CPTAC-UCEC"])
    )
    estimator_results: dict[str, object] = {}
    for estimator in ("PanCanAtlas", "GDC recount", "CPTAC recount"):
        subset = predictions.filter(pl.col("tmb_estimator") == estimator)
        estimator_results[estimator] = {
            **evaluate_predictions(subset, n_bootstrap=n_bootstrap, seed=seed),
            "metadata": ESTIMATOR_METADATA.get(estimator, {}),
        }
    return {
        "unmasked_TCGA-UCEC_vs_CPTAC-UCEC": evaluate_internal_external(
            unmasked_internal_external, n_bootstrap=n_bootstrap, seed=seed
        ),
        "annotated_only_TCGA-UCEC_TCGA-CESC_TCGA-OV": evaluate_predictions(
            annotated, n_bootstrap=n_bootstrap, seed=seed
        ),
        "by_tmb_estimator": estimator_results,
    }


def aggregate_outer_fold_predictions(
    predictions: pl.DataFrame,
    *,
    n_folds: int = 5,
) -> pl.DataFrame:
    """Aggregate continuous scores by patient median and TMB-high calls by majority vote."""
    required = {"patient_id", "y_true", "y_score"}
    if missing := required - set(predictions.columns):
        raise ValueError(f"prediction table missing columns: {sorted(missing)}")
    metadata = [name for name in ("cohort", "tmb_estimator", "subtype") if name in predictions.columns]
    rows = []
    for patient, part in predictions.group_by("patient_id", maintain_order=True):
        if isinstance(patient, tuple):
            patient = patient[0]
        score = part.get_column("y_score").to_numpy()
        actual = part.get_column("y_true").to_numpy()
        row = {
            "patient_id": patient,
            "y_true": float(np.median(actual)),
            "y_score": float(np.median(score)),
            "tmb_high_vote": int(np.sum(score >= TMB_HIGH_CUTOFF) >= math.ceil(n_folds * 3 / 5)),
            "n_outer_predictions": len(score),
        }
        for name in metadata:
            row[name] = part.get_column(name)[0]
        rows.append(row)
    return pl.DataFrame(rows)


def normalized_block_shares(
    feature_attributions: np.ndarray,
    blocks: list[slice],
    block_names: list[str],
) -> dict[str, float]:
    """Aggregate absolute feature attributions to named blocks and normalize to one."""
    values = np.asarray(feature_attributions, dtype=float)
    if values.ndim == 2:
        values = np.mean(np.abs(values), axis=0)
    elif values.ndim == 1:
        values = np.abs(values)
    else:
        raise ValueError("feature_attributions must be a vector or patient-by-feature matrix")
    if len(blocks) != len(block_names) or any(sl.stop > len(values) for sl in blocks):
        raise ValueError("block slices must align with feature attribution width")
    mass = {name: float(values[sl].sum()) for name, sl in zip(blocks, block_names, strict=True)}
    total = sum(mass.values())
    if total <= 0 or not math.isfinite(total):
        return {name: 1.0 / len(block_names) for name in block_names}
    return {name: value / total for name, value in mass.items()}


def permutation_block_attribution(
    predict: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    y: np.ndarray,
    blocks: list[slice],
    block_names: list[str],
    *,
    fold: str,
    seed: int = 0,
    n_repeats: int = 5,
) -> pl.DataFrame:
    """Estimate per-fold block |SHAP|-style importance via grouped feature permutation."""
    x = np.asarray(X)
    target = np.asarray(y, dtype=float)
    if x.ndim != 2 or x.shape[0] != len(target):
        raise ValueError("X and y dimensions do not align")
    if len(blocks) != len(block_names) or n_repeats < 1:
        raise ValueError("blocks/names must align and n_repeats must be positive")
    baseline = float(np.mean(np.abs(np.asarray(predict(x), dtype=float) - target)))
    rng = np.random.default_rng(seed)
    importance = []
    for block in blocks:
        increases = []
        for _ in range(n_repeats):
            permuted = x.copy()
            permuted[:, block] = x[rng.permutation(len(x)), block]
            increases.append(
                max(0.0, float(np.mean(np.abs(np.asarray(predict(permuted)) - target))) - baseline)
            )
        importance.append(float(np.mean(increases)))
    total = sum(importance)
    shares = (
        [value / total for value in importance]
        if total > 0
        else [1.0 / len(block_names)] * len(block_names)
    )
    return pl.DataFrame(
        {
            "fold": [fold] * len(block_names),
            "block": block_names,
            "abs_attribution": importance,
            "normalized_share": shares,
        }
    )


def aggregate_fold_block_attributions(
    fold_tables: list[pl.DataFrame],
    block_names: list[str],
) -> pl.DataFrame:
    """Return original per-fold shares plus pooled normalized shares for every named block."""
    if not block_names:
        raise ValueError("block_names must not be empty")
    if not fold_tables:
        raise ValueError("at least one fold attribution table is required")
    combined = pl.concat(fold_tables)
    if set(combined.get_column("block").to_list()) - set(block_names):
        raise ValueError("fold attribution tables contain unknown blocks")
    per_fold = combined.with_columns(pl.lit("fold").alias("aggregation"))
    pooled_mass = {
        name: float(
            combined.filter(pl.col("block") == name)
            .get_column("abs_attribution")
            .sum()
        )
        for name in block_names
    }
    total = sum(pooled_mass.values())
    pooled = pl.DataFrame(
        {
            "fold": ["pooled"] * len(block_names),
            "block": block_names,
            "abs_attribution": [pooled_mass[name] for name in block_names],
            "normalized_share": [
                pooled_mass[name] / total if total > 0 else 1.0 / len(block_names)
                for name in block_names
            ],
            "aggregation": ["pooled"] * len(block_names),
        }
    )
    return pl.concat([per_fold, pooled], how="diagonal")


def export_protocol_results(
    table: pl.DataFrame,
    dictionary: dict,
    out_dir: str | Path,
    stem: str = "protocol_v1",
) -> tuple[Path, Path, Path]:
    """Write plain CSV/Parquet tables and a plain JSON dictionary (no wrapper envelope)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path, parquet_path, json_path = (
        out / f"{stem}.csv",
        out / f"{stem}.parquet",
        out / f"{stem}.json",
    )
    table.write_csv(csv_path)
    table.write_parquet(parquet_path)
    def finite_json(value):
        if isinstance(value, dict):
            return {key: finite_json(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [finite_json(item) for item in value]
        if isinstance(value, (float, np.floating)):
            return float(value) if math.isfinite(float(value)) else None
        if isinstance(value, np.integer):
            return int(value)
        return value

    json_path.write_text(
        json.dumps(finite_json(dictionary), indent=2, allow_nan=False), encoding="utf-8"
    )
    return csv_path, parquet_path, json_path
