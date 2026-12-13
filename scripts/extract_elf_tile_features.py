"""Extract per-slide patch features for one ELF foundation model from the Track A tile store.

Writes <out-root>/<elf_flag>/track_d/h5_files/<slide_key>.h5 (dataset 'features' [N, C]) — the
layout ELF's extract_multiple_model_slide_embedding.py expects. GPL-clean: only HF encoders run
here; ELF's own slide-pooling script runs separately outside the repo.

Tile sources:
  --source local  --data-root <parent of wsi_tiles/>   (reads slide_dirs from the index)
  --source cache  --tiles-cache <dir>                  (dir of <slide_key>/tiles.tar; stage once)
  --source drive  --drive-tiles-folder <id>            (materialize one slide's tiles.tar, prune)

Multi-GPU: --workers N spawns N spawn-context processes, sharding slides round-robin; worker r
encodes on cuda:r (one MIG slice each). Request --gres=gpu:N in Slurm. Tiles are 0.5 um/px (20X),
matching all five FMs' native training magnification. Encoders need gated weights + HF_TOKEN.
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl

from mmf_tmb.elf_features.encoders import encode_slide, make_encoder
from mmf_tmb.elf_features.io import write_patch_h5
from mmf_tmb.elf_features.specs import FM_SPECS
from mmf_tmb.elf_features.tiles import iter_slide_tiles, resample_to_mpp
from mmf_tmb.evaluation import load_splits


def _collect_local(data_root: Path, sdir: str, mpp: float):
    tiles, coords = [], []
    for x, y, t in iter_slide_tiles(data_root / sdir):
        tiles.append(resample_to_mpp(t, mpp, 0.5))
        coords.append((x, y))
    return tiles, coords


def _collect_cache(tiles_cache: Path, key: str, mpp: float):
    tiles, coords = [], []
    for x, y, t in iter_slide_tiles(Path(tiles_cache) / key):
        tiles.append(resample_to_mpp(t, mpp, 0.5))
        coords.append((x, y))
    return tiles, coords


def _collect_drive(srv, slides_id: str, key: str, stage_dir: Path, mpp: float):
    from mmf_tmb.elf_features.drive import download_tiles_tar

    local = stage_dir / key
    download_tiles_tar(srv, slides_id, key, local)
    try:
        tiles, coords = [], []
        for x, y, t in iter_slide_tiles(local):
            tiles.append(resample_to_mpp(t, mpp, 0.5))
            coords.append((x, y))
        return tiles, coords
    finally:
        shutil.rmtree(local, ignore_errors=True)


def _run_shard(rank: int, tasks: list, cfg: dict, slides_id: str | None) -> None:
    """Worker: load the encoder on this rank's device and encode the shard's slides."""
    import torch

    device = cfg["device"]
    if device == "cuda":
        device = f"cuda:{rank % torch.cuda.device_count()}" if torch.cuda.is_available() else "cpu"
    spec = FM_SPECS[cfg["fm"]]
    enc = make_encoder(cfg["fm"], device)
    srv = None
    if cfg["source"] == "drive":
        from mmf_tmb.elf_features.drive import drive_service

        srv = drive_service()
    done = 0
    for key, sdir, mpp, out in tasks:
        out = Path(out)
        if out.exists():
            continue
        if cfg["source"] == "drive":
            assert srv is not None and slides_id is not None
            tiles, coords = _collect_drive(srv, slides_id, key, Path(cfg["stage_dir"]), mpp)
        elif cfg["source"] == "cache":
            tiles, coords = _collect_cache(Path(cfg["tiles_cache"]), key, mpp)
        else:
            tiles, coords = _collect_local(Path(cfg["data_root"]), sdir, mpp)
        if not tiles:
            print(f"[w{rank}] WARN no tiles for {key}", flush=True)
            continue
        t0 = time.perf_counter()
        feats = encode_slide(enc, tiles, cfg["batch_size"])
        enc_s = time.perf_counter() - t0
        if feats.shape[1] != spec.patch_dim:
            raise ValueError(f"{key}: {cfg['fm']} gave width {feats.shape[1]}, expected {spec.patch_dim}")
        write_patch_h5(out, feats, np.asarray(coords, dtype=np.int64))
        done += 1
        print(f"[w{rank}][{done}] {key} -> {feats.shape} tiles={len(tiles)} encode={enc_s:.1f}s", flush=True)
    print(f"[w{rank}] finished {done} slides on {device}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["local", "drive", "cache"], default="local")
    ap.add_argument("--data-root", type=Path, help="local: parent of wsi_tiles/")
    ap.add_argument("--drive-tiles-folder", default=None, help="drive: tile256 folder id")
    ap.add_argument("--stage-dir", type=Path, default=Path("/tmp/elf_tile_stage"))
    ap.add_argument("--tiles-cache", type=Path, help="cache: dir of <slide_key>/tiles.tar")
    ap.add_argument("--index", default="manifests/dataset_index.parquet", type=Path)
    ap.add_argument("--splits", default="splits/track_d.csv", type=Path)
    ap.add_argument("--fm", required=True, choices=list(FM_SPECS))
    ap.add_argument("--out-root", required=True, type=Path)
    ap.add_argument("--dataset", default="track_d")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=1, help="parallel GPU workers (shard slides)")
    ap.add_argument("--limit", type=int, default=0, help="stop after N slides total (0 = all)")
    args = ap.parse_args()

    spec = FM_SPECS[args.fm]
    patients = set(load_splits(args.splits)["patient_id"].to_list())
    index = pl.read_parquet(args.index).filter(pl.col("patient_id").is_in(list(patients)))
    h5_dir = args.out_root / spec.elf_flag / args.dataset / "h5_files"
    h5_dir.mkdir(parents=True, exist_ok=True)

    slides_id = None
    if args.source == "drive":
        from mmf_tmb.elf_features.drive import TILE256_FOLDER, drive_service, slides_folder_id

        slides_id = slides_folder_id(drive_service(), args.drive_tiles_folder or TILE256_FOLDER)
        args.stage_dir.mkdir(parents=True, exist_ok=True)
    elif args.source == "cache":
        if args.tiles_cache is None:
            ap.error("--source cache requires --tiles-cache")
    elif args.data_root is None:
        ap.error("--source local requires --data-root")

    tasks = []
    for row in index.iter_rows(named=True):
        keys = str(row["slide_keys"]).split(";")
        dirs = str(row["slide_dirs"]).split(";")
        mpp = float(row.get("effective_mpp") or 0.5)
        for i, key in enumerate(keys):
            if not key:
                continue
            out = h5_dir / f"{key}.h5"
            if out.exists():
                continue
            tasks.append((key, dirs[i] if i < len(dirs) else "", mpp, str(out)))
            if args.limit and len(tasks) >= args.limit:
                break
        if args.limit and len(tasks) >= args.limit:
            break

    cfg = {"fm": args.fm, "device": args.device, "batch_size": args.batch_size,
           "source": args.source, "data_root": str(args.data_root or ""),
           "tiles_cache": str(args.tiles_cache or ""), "stage_dir": str(args.stage_dir)}
    print(f"{args.fm}: {len(tasks)} pending slides, workers={args.workers}, batch={args.batch_size}", flush=True)

    if args.workers > 1:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        shards = [tasks[r :: args.workers] for r in range(args.workers)]
        procs = [ctx.Process(target=_run_shard, args=(r, shards[r], cfg, slides_id))
                 for r in range(args.workers) if shards[r]]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        bad = [p.exitcode for p in procs if p.exitcode != 0]
        if bad:
            raise SystemExit(f"{args.fm}: worker exit codes {bad}")
    else:
        _run_shard(0, tasks, cfg, slides_id)
    print(f"extracted {len(tasks)} slides for {args.fm} -> {h5_dir}", flush=True)


if __name__ == "__main__":
    main()
