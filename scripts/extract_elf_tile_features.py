"""Extract per-slide patch features for one ELF foundation model from the Track A tile store.

Writes <out-root>/<elf_flag>/track_d/h5_files/<slide_key>.h5 (dataset 'features' [N, C]) — the
layout ELF's extract_multiple_model_slide_embedding.py expects. GPL-clean: only HF encoders run
here; ELF's own slide-pooling script runs separately outside the repo. Encoders need the gated
weights + HF_TOKEN and are validated on the cluster (timm for uni/gigapath/virchow2/h0, TRIDENT
for conch_v15). Tiles are 0.5 um/px (20X), matching all five FMs' native training magnification.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from mmf_tmb.elf_features.encoders import encode_slide, make_encoder
from mmf_tmb.elf_features.io import write_patch_h5
from mmf_tmb.elf_features.specs import FM_SPECS
from mmf_tmb.elf_features.tiles import iter_slide_tiles, resample_to_mpp
from mmf_tmb.evaluation import load_splits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True, type=Path, help="parent of wsi_tiles/")
    ap.add_argument("--index", default="manifests/dataset_index.parquet", type=Path)
    ap.add_argument("--splits", default="splits/track_d.csv", type=Path)
    ap.add_argument("--fm", required=True, choices=list(FM_SPECS))
    ap.add_argument("--out-root", required=True, type=Path)
    ap.add_argument("--dataset", default="track_d")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="stop after N slides (0 = all)")
    args = ap.parse_args()

    spec = FM_SPECS[args.fm]
    patients = set(load_splits(args.splits)["patient_id"].to_list())
    index = pl.read_parquet(args.index).filter(pl.col("patient_id").is_in(list(patients)))
    h5_dir = args.out_root / spec.elf_flag / args.dataset / "h5_files"
    h5_dir.mkdir(parents=True, exist_ok=True)
    enc = make_encoder(args.fm, args.device)
    done = 0
    for row in index.iter_rows(named=True):
        keys = str(row["slide_keys"]).split(";")
        dirs = str(row["slide_dirs"]).split(";")
        mpp = float(row.get("effective_mpp") or 0.5)
        for key, sdir in zip(keys, dirs, strict=False):
            if not key:
                continue
            out = h5_dir / f"{key}.h5"
            if out.exists():
                continue
            tiles, coords = [], []
            for x, y, t in iter_slide_tiles(args.data_root / sdir):
                tiles.append(resample_to_mpp(t, mpp, 0.5))
                coords.append((x, y))
            if not tiles:
                print(f"WARN no tiles for {key}", flush=True)
                continue
            feats = encode_slide(enc, tiles, args.batch_size)
            if feats.shape[1] != spec.patch_dim:
                raise ValueError(f"{key}: {args.fm} gave width {feats.shape[1]}, expected {spec.patch_dim}")
            write_patch_h5(out, feats, np.asarray(coords, dtype=np.int64))
            done += 1
            print(f"[{done}] {key} -> {feats.shape}", flush=True)
            if args.limit and done >= args.limit:
                print(f"limit reached ({done})", flush=True)
                return
    print(f"extracted {done} slides for {args.fm} -> {h5_dir}", flush=True)


if __name__ == "__main__":
    main()
