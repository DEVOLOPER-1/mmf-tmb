"""Bridge between the Track D split file and each replication notebook.

The notebooks were written to build their own folds. They now call these helpers instead, so the
partition is identical across models while everything inside the fold stays the paper's own.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl


def load(path: str | Path) -> pl.DataFrame:
    df = pl.read_csv(path)
    for col in ("patient_id", "role"):
        if col not in df.columns:
            raise ValueError(f"split file missing '{col}'")
    if "fold" not in df.columns:
        df = df.with_columns(pl.lit(-1).alias("fold"))
    dup = df.group_by("patient_id").agg(pl.len().alias("n")).filter(pl.col("n") > 1)
    if dup.height:
        raise ValueError(f"{dup.height} duplicated patients in the split file")
    return df


def to_patient(long_id: str) -> str:
    """'TCGA-13-1403-01Z-00-DX1' -> 'TCGA-13-1403'. CPTAC ids pass through unchanged."""
    parts = str(long_id).split("-")
    return "-".join(parts[:3]) if len(parts) >= 3 and parts[0].upper() == "TCGA" else str(long_id)


def fold_map(splits: pl.DataFrame) -> dict[str, int]:
    dev = splits.filter(pl.col("role") == "development")
    return dict(zip(dev["patient_id"].to_list(), dev["fold"].to_list()))


def role_map(splits: pl.DataFrame) -> dict[str, str]:
    return dict(zip(splits["patient_id"].to_list(), splits["role"].to_list()))


def folds_for_patients(patient_ids, splits: pl.DataFrame, k: int = 5):
    """(train_idx, test_idx) per fold, indexed against the caller's patient order.

    Patients whose role is not 'development' are excluded from every fold: the validation tier is
    for early stopping and the external cohort must never be trained on.
    """
    ids = [str(p) for p in patient_ids]
    fmap = fold_map(splits)
    keep = [i for i, p in enumerate(ids) if p in fmap]
    if not keep:
        raise ValueError(
            "none of this cohort's patients are in the development role of the split file; "
            "check that patient ids match (Track D uses bare patient ids)"
        )
    folds = []
    for fold in range(k):
        test = np.array([i for i in keep if fmap[ids[i]] == fold], dtype=int)
        train = np.array([i for i in keep if fmap[ids[i]] != fold], dtype=int)
        if len(test) == 0 or len(train) == 0:
            raise ValueError(f"fold {fold} is empty; the cohort does not cover all {k} folds")
        folds.append((train, test))
    return folds, [i for i in range(len(ids)) if i not in keep]


def describe(patient_ids, splits: pl.DataFrame) -> str:
    ids = {str(p) for p in patient_ids}
    rmap = role_map(splits)
    known = ids & set(rmap)
    counts = {}
    for p in known:
        counts[rmap[p]] = counts.get(rmap[p], 0) + 1
    unknown = len(ids - set(rmap))
    parts = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    return f"{len(ids)} patients: {parts or 'none in split file'}; not in split file: {unknown}"
