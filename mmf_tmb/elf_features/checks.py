"""Completeness and sanity checks for the per-slide ELF outputs.

Both outputs live under one folder with the layout used on Drive:

    <store>/slide_npy/<fm>/<slide_key>.npy       features_dim, width per backbone (BACKBONES)
    <store>/slide_npy_768/<fm>/<slide_key>.npy   features_768, width 768

Completeness is derived from the frozen slide index and the files on disk. Log files are not used.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from mmf_tmb.elf_features.specs import SLIDE_DIM_768
from mmf_tmb.proposed.data import BACKBONES

DIM_SUBDIR = "slide_npy"
DIM768_SUBDIR = "slide_npy_768"


def expected_slide_keys(index: pl.DataFrame, split: pl.DataFrame) -> set[str]:
    """Slide keys of every patient in the split file, from the index `slide_keys` column."""
    patients = set(split["patient_id"].to_list())
    keys: set[str] = set()
    for row in index.filter(pl.col("patient_id").is_in(list(patients))).iter_rows(named=True):
        keys.update(k for k in str(row["slide_keys"]).split(";") if k)
    return keys


def check_npy(path: Path, width: int) -> str | None:
    """Return a problem description, or None when the file has shape (width,) and is finite."""
    try:
        vec = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as err:
        return f"unreadable: {err}"
    if vec.dtype != np.float32:
        return f"dtype {vec.dtype}"
    if vec.shape != (width,):
        return f"shape {vec.shape}, expected ({width},)"
    if not np.isfinite(vec).all():
        return "non-finite values"
    return None


def audit_store(store: Path, index: pl.DataFrame, split: pl.DataFrame, fms=None) -> pl.DataFrame:
    """One row per (output, backbone): expected, present, missing, extra and invalid file counts."""
    expected = expected_slide_keys(index, split)
    rows = []
    for subdir, width_of in (
        (DIM_SUBDIR, lambda fm: BACKBONES[fm]),
        (DIM768_SUBDIR, lambda fm: SLIDE_DIM_768),
    ):
        for fm in fms or BACKBONES:
            folder = store / subdir / fm
            present = {p.stem: p for p in folder.glob("*.npy")} if folder.is_dir() else {}
            width = width_of(fm)
            invalid = {}
            for key in expected & set(present):
                problem = check_npy(present[key], width)
                if problem:
                    invalid[key] = problem
            rows.append({
                "output": subdir,
                "fm": fm,
                "expected": len(expected),
                "present": len(set(present) & expected),
                "missing": len(expected - set(present)),
                "extra": len(set(present) - expected),
                "invalid": len(invalid),
                "first_missing": ";".join(sorted(expected - set(present))[:3]),
                "first_invalid": ";".join(f"{k}:{v}" for k, v in sorted(invalid.items())[:3]),
            })
    return pl.DataFrame(rows)


def pair_sanity(dim_vec: np.ndarray, vec768: np.ndarray, *, cos_min: float = 0.99,
                cos_max: float = 0.9999, norm_min: float = 5.0, norm_max: float = 100.0) -> dict:
    """Check one slide's features_768 against its features_dim for the same backbone.

    Cosine is only defined when the two widths match, which happens for CONCH (768). For the other
    backbones the check is limited to finiteness and the norm range. Identical vectors (cosine 1)
    are rejected: after the per-tile LayerNorm the two outputs must differ.
    """
    a = np.asarray(vec768, dtype=np.float64).reshape(-1)
    b = np.asarray(dim_vec, dtype=np.float64).reshape(-1)
    finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
    norm768 = float(np.linalg.norm(a))
    normdim = float(np.linalg.norm(b))
    out = {"finite": finite, "norm_768": norm768, "norm_dim": normdim, "cosine": None,
           "max_abs_diff": None, "pass": False}
    norms_ok = norm_min <= norm768 <= norm_max and norm_min <= normdim <= norm_max
    if a.shape == b.shape:
        cos = float(a @ b / (norm768 * normdim)) if norm768 and normdim else float("nan")
        out["cosine"] = cos
        out["max_abs_diff"] = float(np.abs(a - b).max())
        cos_ok = cos_min <= cos <= cos_max
    else:
        cos_ok = True
    out["pass"] = bool(finite and norms_ok and cos_ok)
    return out
