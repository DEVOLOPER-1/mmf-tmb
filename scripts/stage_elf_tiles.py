"""Stage all Track D slides' tiles.tar from Drive to a local cache (gpu1's large /tmp).

Resumable: skips slides whose tiles.tar already exists. Run ONCE; the per-FM extract then reads
--source cache, avoiding 5x redundant Drive downloads. gpu1 node-local /tmp is ~7 TB, so the
full ~150 GB tile cache fits comfortably (home NFS quota is only 30 GB).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from mmf_tmb.elf_features.drive import (
    TILE256_FOLDER,
    download_tiles_tar,
    drive_service,
    slides_folder_id,
)
from mmf_tmb.evaluation import load_splits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", required=True, type=Path)
    ap.add_argument("--index", default="manifests/dataset_index.parquet", type=Path)
    ap.add_argument("--splits", default="splits/track_d.csv", type=Path)
    ap.add_argument("--drive-tiles-folder", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    patients = set(load_splits(args.splits)["patient_id"].to_list())
    index = pl.read_parquet(args.index).filter(pl.col("patient_id").is_in(list(patients)))
    srv = drive_service()
    slides_id = slides_folder_id(srv, args.drive_tiles_folder or TILE256_FOLDER)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    for row in index.iter_rows(named=True):
        for key in str(row["slide_keys"]).split(";"):
            if not key:
                continue
            dest = args.cache_dir / key
            if (dest / "tiles.tar").exists():
                continue
            download_tiles_tar(srv, slides_id, key, dest)
            done += 1
            print(f"[{done}] staged {key}", flush=True)
            if args.limit and done >= args.limit:
                print(f"limit reached ({done})", flush=True)
                return
    print(f"staged {done} new slides -> {args.cache_dir}", flush=True)


if __name__ == "__main__":
    main()
