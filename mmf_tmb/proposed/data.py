"""Join patient-level ELF embeddings to the Track D split file.

The embedding table has one row per patient: `patient_id` plus one column per feature, named
`<backbone>_<index>`. Only embedding columns reach the model. Cohort, estimator and slide ids are
metadata and stay out of `X` (SPLIT_PROTOCOL.md, leakage controls: features).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from mmf_tmb.evaluation import TMB_CUTOFF, load_splits

EPS_LOG = 1e-3  # y = log10(TMB + eps); keeps POLE ultramutators from dominating the loss
# Native ELF slide-vector width per tile backbone (docs/ELF_MODEL_ACCESS.md), in ELF's own order.
BACKBONES: dict[str, int] = {
    "uni": 1024,
    "conch": 768,
    "gigapath": 1536,
    "virchow2": 1280,
    "h0": 1536,
}


def to_log(tmb: np.ndarray) -> np.ndarray:
    return np.log10(np.asarray(tmb, dtype=np.float64) + EPS_LOG)


def from_log(y_log: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, 10.0 ** np.asarray(y_log, dtype=np.float64) - EPS_LOG)


@dataclass
class Dataset:
    patient_ids: np.ndarray  # (N,) str
    X: np.ndarray  # (N, D) float32
    tmb: np.ndarray  # (N,) mut/Mb
    role: np.ndarray  # (N,) development | validation | external_test
    fold: np.ndarray  # (N,) 0..4 for development, -1 otherwise
    blocks: list[slice]  # one slice of columns per backbone
    block_names: list[str]

    @property
    def y_log(self) -> np.ndarray:
        return to_log(self.tmb)

    @property
    def tmb_high(self) -> np.ndarray:
        return self.tmb >= TMB_CUTOFF

    def rows(self, role: str | None = None, fold: int | None = None, exclude_fold: bool = False):
        keep = np.ones(len(self.patient_ids), dtype=bool)
        if role is not None:
            keep &= self.role == role
        if fold is not None:
            keep &= (self.fold != fold) if exclude_fold else (self.fold == fold)
        return np.flatnonzero(keep)


def block_layout(widths: dict[str, int]) -> tuple[list[slice], list[str]]:
    blocks, names, start = [], [], 0
    for name, width in widths.items():
        blocks.append(slice(start, start + width))
        names.append(name)
        start += width
    return blocks, names


def load(embeddings: str | Path, splits: str | Path, widths: dict[str, int] | None = None) -> Dataset:
    """Fail closed: every patient in the split file must have an embedding row."""
    widths = widths or BACKBONES
    split_df = load_splits(splits)
    emb = pl.read_parquet(embeddings)
    if emb["patient_id"].n_unique() != emb.height:
        raise ValueError("embedding table must have one row per patient")
    cols = [f"{name}_{i}" for name, w in widths.items() for i in range(w)]
    absent = [c for c in cols if c not in emb.columns]
    if absent:
        raise ValueError(f"{len(absent)} embedding columns missing, first: {absent[:3]}")
    merged = split_df.join(emb.select(["patient_id", *cols]), on="patient_id", how="left")
    lacking = merged.filter(pl.col(cols[0]).is_null())
    if lacking.height:
        raise ValueError(
            f"{lacking.height} split-file patients have no embedding, first: "
            f"{lacking['patient_id'].head(3).to_list()}"
        )
    x = merged.select(cols).to_numpy().astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("embeddings contain NaN or inf")
    blocks, names = block_layout(widths)
    return Dataset(
        patient_ids=merged["patient_id"].to_numpy().astype(str),
        X=x,
        tmb=merged["tmb"].to_numpy().astype(np.float64),
        role=merged["role"].to_numpy().astype(str),
        fold=merged["fold"].to_numpy().astype(int),
        blocks=blocks,
        block_names=names,
    )
