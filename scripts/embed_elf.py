"""Assemble patient-level ELF embeddings from per-slide vectors.

ELF's own inference scripts (lilab-stanford/ELF, GPL-3.0) run outside this repository on a GPU
node and write one vector per slide and backbone:

    <slide-vectors>/<backbone>/<slide_key>.npy        # float32, native ELF width
    <slide-vectors>/<backbone>/<slide_key>.h5         # optional: dataset 'features_dim'

This script mean-pools slides to patients with the slide keys from `manifests/dataset_index.parquet`,
checks every labelled Track D patient is present, and writes the one parquet the proposed approach
reads: `patient_id` plus `<backbone>_<i>` columns. It fails if any patient or backbone is missing.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from mmf_tmb.elf_features.io import read_elf_features_dim
from mmf_tmb.evaluation import load_splits
from mmf_tmb.proposed.data import BACKBONES


def _load_slide_vector(slide_vectors: Path, backbone: str, key: str, width: int) -> np.ndarray | None:
    npy = slide_vectors / backbone / f"{key}.npy"
    if npy.exists():
        v = np.load(npy).astype(np.float32).reshape(-1)
        if v.size != width:
            raise ValueError(f"{npy}: expected {width} values, got {v.size}")
        return v
    h5 = slide_vectors / backbone / f"{key}.h5"
    if h5.exists():
        v = read_elf_features_dim(h5)
        if v.size != width:
            raise ValueError(f"{h5}: expected {width} values, got {v.size}")
        return v
    return None


def assemble(slide_vectors: Path, index: pl.DataFrame, patients: list[str]) -> pl.DataFrame:
    keys = dict(zip(index["patient_id"].to_list(), index["slide_keys"].to_list(), strict=True))
    rows, missing = [], []
    for pid in patients:
        parts = []
        for name, width in BACKBONES.items():
            vecs = []
            for key in str(keys.get(pid, "")).split(";"):
                if not key:
                    continue
                v = _load_slide_vector(slide_vectors, name, key, width)
                if v is not None:
                    vecs.append(v)
            if not vecs:
                missing.append((pid, name))
                break
            parts.append(np.mean(vecs, axis=0))
        else:
            rows.append((pid, np.concatenate(parts)))
    if missing:
        raise SystemExit(
            f"{len(missing)} (patient, backbone) pairs have no slide vector, "
            f"first: {missing[:3]}"
        )
    cols = [f"{n}_{i}" for n, w in BACKBONES.items() for i in range(w)]
    data: dict[str, object] = {"patient_id": [r[0] for r in rows]}
    stacked = np.stack([r[1] for r in rows])
    data.update({c: stacked[:, j] for j, c in enumerate(cols)})
    return pl.DataFrame(data)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slide-vectors", required=True, type=Path)
    ap.add_argument("--index", default="manifests/dataset_index.parquet", type=Path)
    ap.add_argument("--splits", default="splits/track_d.csv", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    patients = load_splits(args.splits)["patient_id"].to_list()
    table = assemble(args.slide_vectors, pl.read_parquet(args.index), patients)
    table.write_parquet(args.out)
    print(f"{table.height} patients x {table.width - 1} features -> {args.out}")


if __name__ == "__main__":
    main()
