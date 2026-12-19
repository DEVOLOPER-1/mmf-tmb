"""Patch-feature h5 IO and ELF-output conversion. Pure numpy/h5py — unit-testable without torch."""
from __future__ import annotations

import hashlib
from pathlib import Path

import h5py
import numpy as np

from mmf_tmb.elf_features.specs import ELF_SLIDE_ENCODER_SHA256


def write_patch_h5(path: str | Path, features: np.ndarray, coords: np.ndarray | None = None) -> Path:
    """Write per-slide patch features [N, C] (dataset 'features') for ELF slide pooling."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    feats = np.asarray(features, dtype=np.float32)
    if feats.ndim != 2:
        raise ValueError(f"features must be [N, C], got {feats.shape}")
    with h5py.File(path, "w") as f:
        f.create_dataset("features", data=feats)
        if coords is not None:
            f.create_dataset("coords", data=np.asarray(coords, dtype=np.int64))
    return path


def read_elf_dataset(path: str | Path, dataset: str = "features_dim") -> np.ndarray:
    """Read one ELF slide-output dataset ([1, C]) -> flat [C] float32.

    ELF's pooling script writes three datasets per slide: 'features_dim' [1, C] (native width),
    'features' [1, 768] (the same attention pooled in the interpolated 768-d space) and
    'attention_weights'.
    """
    with h5py.File(str(path), "r") as f:
        if dataset not in f:
            raise KeyError(f"{path}: no '{dataset}' (is this an ELF slide output?)")
        v = f[dataset][:]
    return np.asarray(v, dtype=np.float32).reshape(-1)


def read_elf_features_dim(path: str | Path) -> np.ndarray:
    """Read ELF slide output 'features_dim' [1, C] -> flat [C] float32 (native slide width)."""
    return read_elf_dataset(path, "features_dim")


def elf_dir_to_npy(elf_dir: str | Path, fm_key: str, out_dir: str | Path, expected_dim: int,
                   *, dataset: str = "features_dim") -> int:
    """Convert every ELF slide h5 in elf_dir to out_dir/<fm_key>/<slide_key>.npy.

    The input h5 are named <slide_key>.h5 (we name them that at extraction), so the slide key is
    preserved. fm_key is OUR key (conch, not conch_v1_5). Fails on a width mismatch.
    `dataset` selects the h5 dataset: 'features_dim' (native width) or 'features' (768-d).
    """
    elf_dir, out_dir = Path(elf_dir), Path(out_dir) / fm_key
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for h5 in sorted(elf_dir.glob("*.h5")):
        dest = out_dir / f"{h5.stem}.npy"
        if dest.exists():
            continue
        v = read_elf_dataset(h5, dataset)
        if v.size != expected_dim:
            raise ValueError(f"{h5}: expected {expected_dim} values, got {v.size}")
        if not np.isfinite(v).all():
            raise ValueError(f"{h5}: non-finite {dataset}")
        np.save(dest, v)
        n += 1
    return n


ROLE_PRIORITY = {"development": 0, "validation": 1, "external_test": 2}


def order_by_role(index, splits):
    """Order patients development -> validation -> external_test, keeping index order within a role.

    The manifest is sorted alphabetically by patient_id, which puts CPTAC (C3L-*) before TCGA.
    For training we want the TCGA development and validation slides embedded first and the CPTAC
    external-test slides last, so sort by split role (stable). Pass the loaded split frame.
    """
    import polars as pl

    df = index.join(splits.select(["patient_id", "role"]), on="patient_id", how="left")
    df = df.with_columns(pl.col("role").replace_strict(ROLE_PRIORITY, default=99).alias("_role_pri"))
    return df.sort("_role_pri", maintain_order=True).drop("_role_pri")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_elf_checkpoint(path: str | Path, expected_sha256: str = ELF_SLIDE_ENCODER_SHA256) -> str:
    """Return the sha256 of the ELF slide-encoder checkpoint, or raise if it is not the pinned file.

    A random or mismatched checkpoint still loads into ELFSlideEncoder and returns plausible
    vectors, so the check has to happen before pooling, not after."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"ELF slide-encoder checkpoint missing: {path}")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(
            f"ELF checkpoint sha256 mismatch for {path}: got {actual}, expected {expected_sha256}"
        )
    return actual
