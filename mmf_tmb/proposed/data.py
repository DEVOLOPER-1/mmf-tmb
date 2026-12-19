"""Join patient-level ELF embeddings (and optional HoVer-Net 20-d features) to the Track D split file.

The embedding table has one row per patient: `patient_id` plus one column per feature, named
`<backbone>_<index>`. Optional HoVer-Net nuclear features append 20 biologically named `hv_*`
columns. Only image-derived columns reach the model. Cohort, estimator and slide ids are metadata
and stay out of `X` (SPLIT_PROTOCOL.md, leakage controls: features).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from mmf_tmb.evaluation import TMB_CUTOFF, load_splits
from mmf_tmb.proposed.hovernet import HOVERNET_DIM, HOVERNET_FEATURES, load_hovernet_table

EPS_LOG = 1e-3
# Native ELF slide-vector width per tile backbone (docs/ELF_MODEL_ACCESS.md), in ELF's own order.
BACKBONES: dict[str, int] = {
    "uni": 1024,
    "conch": 768,
    "gigapath": 1536,
    "virchow2": 1280,
    "h0": 1536,
}


def to_transformed(
    tmb: np.ndarray, *, transform: str = "log1p", max_cap: float | None = None
) -> np.ndarray:
    tmb = np.maximum(np.asarray(tmb, dtype=float), 0.0)
    if transform == "log1p":
        return np.log1p(tmb)
    if transform == "log10_eps":
        return np.log10(tmb + EPS_LOG)
    raise ValueError(f"Unknown transform: {transform}")


def from_transformed(
    y: np.ndarray, *, transform: str = "log1p", max_cap: float | None = None
) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if transform == "log1p":
        clip_max = float(np.log1p(max_cap)) if max_cap is not None else None
        y = np.clip(y, 0.0, clip_max) if clip_max is not None else np.clip(y, 0.0, None)
        return np.expm1(y)
    if transform == "log10_eps":
        return np.maximum(0.0, 10.0**y - EPS_LOG)
    raise ValueError(f"Unknown transform: {transform}")


def to_log(tmb: np.ndarray, *, transform: str = "log1p", max_cap: float | None = None) -> np.ndarray:
    """Compatibility alias for callers using the older helper name."""
    return to_transformed(tmb, transform=transform, max_cap=max_cap)


def from_log(
    y_log: np.ndarray, *, transform: str = "log1p", max_cap: float | None = None
) -> np.ndarray:
    """Compatibility alias for callers using the older helper name."""
    return from_transformed(y_log, transform=transform, max_cap=max_cap)


@dataclass
class Dataset:
    patient_ids: np.ndarray  # (N,) str
    X: np.ndarray  # (N, D) float32
    tmb: np.ndarray  # (N,) mut/Mb
    role: np.ndarray  # (N,) development | validation | external_test
    fold: np.ndarray  # (N,) 0..4 for development, -1 otherwise
    blocks: list[slice]  # one slice of columns per backbone / modality
    block_names: list[str]
    cohort: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=str))
    feature_names: list[str] = field(default_factory=list)
    subtype: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=str))
    tmb_estimator: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=str))
    target_transform: str = "log1p"

    def __post_init__(self) -> None:
        if len(self.cohort) != len(self.patient_ids):
            self.cohort = np.full(len(self.patient_ids), "UNKNOWN")
        if len(self.subtype) != len(self.patient_ids):
            self.subtype = np.full(len(self.patient_ids), "UNKNOWN")
        if len(self.tmb_estimator) != len(self.patient_ids):
            self.tmb_estimator = np.full(len(self.patient_ids), "UNKNOWN")
        if len(self.feature_names) != self.X.shape[1]:
            names: list[str] = []
            for bname, sl in zip(self.block_names, self.blocks, strict=True):
                width = sl.stop - sl.start
                if bname == "hovernet" and width == HOVERNET_DIM:
                    names.extend(HOVERNET_FEATURES)
                else:
                    names.extend(f"{bname}_{i}" for i in range(width))
            self.feature_names = names

    @property
    def y_log(self) -> np.ndarray:
        return to_transformed(self.tmb, transform=self.target_transform)

    @property
    def tmb_high(self) -> np.ndarray:
        return self.tmb >= TMB_CUTOFF

    @property
    def has_hovernet(self) -> bool:
        return "hovernet" in self.block_names

    @property
    def hovernet_slice(self) -> slice | None:
        if "hovernet" not in self.block_names:
            return None
        return self.blocks[self.block_names.index("hovernet")]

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


def load(
    embeddings: str | Path,
    splits: str | Path,
    widths: dict[str, int] | None = None,
    *,
    hovernet: str | Path | pl.DataFrame | None = None,
    index_path: str | Path | None = "manifests/dataset_index.parquet",
    allow_subset: bool = False,
    ucec_only: bool = False,
) -> Dataset:
    """Load ELF embeddings joined to the split file, with optional 20-d HoVer-Net fusion.

    Fail closed by default: every patient in the split file must have an embedding row.
    When `allow_subset=True` with `hovernet`, restricts to patients present in both tables
    (for example, the 474 already-extracted TCGA-UCEC patients on Track D's exact fold ids).
    """
    widths = dict(widths or BACKBONES)
    split_df = load_splits(splits)
    if ucec_only and "cohort" in split_df.columns:
        split_df = split_df.filter(pl.col("cohort").is_in(["TCGA-UCEC", "CPTAC-UCEC"]))

    emb = pl.read_parquet(embeddings)
    if emb["patient_id"].n_unique() != emb.height:
        raise ValueError("embedding table must have one row per patient")
    elf_cols = [f"{name}_{i}" for name, w in widths.items() for i in range(w)]
    absent = [c for c in elf_cols if c not in emb.columns]
    if absent:
        raise ValueError(f"{len(absent)} embedding columns missing, first: {absent[:3]}")

    join_how = "inner" if allow_subset else "left"
    merged = split_df.join(emb.select(["patient_id", *elf_cols]), on="patient_id", how=join_how)
    if not allow_subset:
        lacking = merged.filter(pl.col(elf_cols[0]).is_null())
        if lacking.height:
            raise ValueError(
                f"{lacking.height} split-file patients have no embedding, first: "
                f"{lacking['patient_id'].head(3).to_list()}"
            )

    all_cols = list(elf_cols)
    if hovernet is not None:
        hv_df = load_hovernet_table(hovernet, index_path=index_path)
        hv_cols = list(HOVERNET_FEATURES)
        merged = merged.join(hv_df.select(["patient_id", *hv_cols]), on="patient_id", how=join_how)
        if not allow_subset:
            lacking_hv = merged.filter(pl.col(hv_cols[0]).is_null())
            if lacking_hv.height:
                raise ValueError(
                    f"{lacking_hv.height} split-file patients have no HoVer-Net features, first: "
                    f"{lacking_hv['patient_id'].head(3).to_list()}"
                )
        widths["hovernet"] = HOVERNET_DIM
        all_cols.extend(hv_cols)

    x = merged.select(all_cols).to_numpy().astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("embeddings contain NaN or inf")
    blocks, names = block_layout(widths)
    cohort = (
        merged["cohort"].cast(pl.Utf8).to_numpy().astype(str)
        if "cohort" in merged.columns
        else np.full(merged.height, "UNKNOWN")
    )
    subtype = (
        merged["subtype"].cast(pl.Utf8).to_numpy().astype(str)
        if "subtype" in merged.columns
        else np.full(merged.height, "UNKNOWN")
    )
    estimator = (
        merged["tmb_estimator"].cast(pl.Utf8).to_numpy().astype(str)
        if "tmb_estimator" in merged.columns
        else np.full(merged.height, "UNKNOWN")
    )
    return Dataset(
        patient_ids=merged["patient_id"].cast(pl.Utf8).to_numpy().astype(str),
        X=x,
        tmb=merged["tmb"].to_numpy().astype(np.float64),
        role=merged["role"].cast(pl.Utf8).to_numpy().astype(str),
        fold=merged["fold"].to_numpy().astype(int),
        blocks=blocks,
        block_names=names,
        cohort=cohort,
        feature_names=all_cols,
        subtype=subtype,
        tmb_estimator=estimator,
    )
