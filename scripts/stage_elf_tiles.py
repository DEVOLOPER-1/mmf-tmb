"""Stage all Track D slides' tiles.tar from Drive to a local cache (gpu1/gpu3 large /tmp).

Resumable: skips slides whose tiles.tar already exists. Run ONCE; the per-FM extract then reads
--source cache, avoiding 5x redundant Drive downloads. The node-local /tmp is TB-scale, so the
full ~150 GB tile cache fits comfortably (home NFS quota is only 30 GB). --workers N parallelizes
the downloads (I/O bound) with a thread-local Drive service per worker.
"""
from __future__ import annotations

import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import polars as pl

from mmf_tmb.elf_features.drive import (
    TILE256_FOLDER,
    download_tiles_tar,
    drive_service,
    slides_folder_id,
)
from mmf_tmb.elf_features.io import order_by_role
from mmf_tmb.evaluation import load_splits

_TLS = threading.local()


def _srv():
    if not hasattr(_TLS, "srv"):
        _TLS.srv = drive_service()
    return _TLS.srv


def _stage_one(key: str, slides_id: str, cache_dir: Path):
    dest = cache_dir / key
    if (dest / "tiles.tar").exists():
        return None
    t0 = time.perf_counter()
    download_tiles_tar(_srv(), slides_id, key, dest)
    return key, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", required=True, type=Path)
    ap.add_argument("--index", default="manifests/dataset_index.parquet", type=Path)
    ap.add_argument("--splits", default="splits/track_d.csv", type=Path)
    ap.add_argument("--drive-tiles-folder", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--order", choices=["role", "index"], default="role",
                    help="stage development -> validation -> external_test (TCGA first), or raw order")
    args = ap.parse_args()
    splits = load_splits(args.splits)
    patients = set(splits["patient_id"].to_list())
    index = pl.read_parquet(args.index).filter(pl.col("patient_id").is_in(list(patients)))
    if args.order == "role":
        index = order_by_role(index, splits)
    slides_id = slides_folder_id(drive_service(), args.drive_tiles_folder or TILE256_FOLDER)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    keys = []
    for row in index.iter_rows(named=True):
        for key in str(row["slide_keys"]).split(";"):
            if key and not (args.cache_dir / key / "tiles.tar").exists():
                keys.append(key)
                if args.limit and len(keys) >= args.limit:
                    break
        if args.limit and len(keys) >= args.limit:
            break

    print(f"staging {len(keys)} slides with {args.workers} workers -> {args.cache_dir}", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_stage_one, k, slides_id, args.cache_dir) for k in keys]
        for fut in as_completed(futs):
            r = fut.result()
            if r:
                done += 1
                print(f"[{done}] staged {r[0]} ({r[1]:.1f}s)", flush=True)
    print(f"staged {done} new slides -> {args.cache_dir}", flush=True)


if __name__ == "__main__":
    main()
