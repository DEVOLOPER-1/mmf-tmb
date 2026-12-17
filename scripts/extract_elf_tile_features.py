"""Extract per-slide patch features for ELF foundation model(s) from the Track A tile store.

Writes <out-root>/<elf_flag>/<dataset>/h5_files/<slide_key>.h5 (dataset 'features' [N, C]),
matching ELF's extract_multiple_model_slide_embedding.py layout. GPL-clean: only HF encoders run
here; ELF's own slide-pooling script runs separately outside the repo.

Default FoV is `--fov 10x` (2x2 stitched 256 um FoV, dataset `track_d_10x`), matching upstream
ELF pretraining and cutting single-GPU compute ~4x vs `--fov 20x` (dataset `track_d`).
"""
from __future__ import annotations

import argparse
import shutil
import tarfile
import time
from pathlib import Path

import numpy as np
import polars as pl

from mmf_tmb.elf_features.encoders import encode_slide, encode_slide_concurrent, make_encoder
from mmf_tmb.elf_features.io import order_by_role, write_patch_h5
from mmf_tmb.elf_features.specs import FM_SPECS
from mmf_tmb.elf_features.tiles import iter_slide_tiles, resample_to_mpp, stitch_2x2_to_256um
from mmf_tmb.evaluation import load_splits


def _h5_path(out_root: str, dataset: str, fm: str, key: str) -> Path:
    return Path(out_root) / FM_SPECS[fm].elf_flag / dataset / "h5_files" / f"{key}.h5"


def _done_path(store_dir, out_root: str, dataset: str, fm: str, key: str) -> Path:
    """A slide is done once its pooled npy exists (so patch h5 can be pruned after pooling)."""
    if store_dir:
        return Path(store_dir) / fm / f"{key}.npy"
    return _h5_path(out_root, dataset, fm, key)


def _collect_from_dir(slide_dir: Path, mpp: float, fov: str):
    if fov == "10x":
        tiles_by_xy = {
            (x, y): resample_to_mpp(t, mpp, 0.5) for x, y, t in iter_slide_tiles(slide_dir)
        }
        return stitch_2x2_to_256um(tiles_by_xy)
    tiles, coords = [], []
    for x, y, t in iter_slide_tiles(slide_dir):
        tiles.append(resample_to_mpp(t, mpp, 0.5))
        coords.append((x, y))
    return tiles, coords


def _collect_drive(srv, slides_id: str, key: str, stage_dir: Path, mpp: float, fov: str):
    from mmf_tmb.elf_features.drive import download_tiles_tar

    local = stage_dir / key
    download_tiles_tar(srv, slides_id, key, local)
    try:
        return _collect_from_dir(local, mpp, fov)
    finally:
        shutil.rmtree(local, ignore_errors=True)


def _run_shard(rank: int, tasks: list, cfg: dict, slides_id: str | None) -> None:
    """Worker: load the needed encoder(s) on this rank's device; read each slide once, encode all."""
    import torch

    device = cfg["device"]
    if device == "cuda":
        device = f"cuda:{rank % torch.cuda.device_count()}" if torch.cuda.is_available() else "cpu"
    needed = sorted({fm for _, _, _, pending in tasks for fm in pending})
    encoders = {fm: make_encoder(fm, device) for fm in needed}
    print(f"[w{rank}] loaded {needed} on {device} (fov={cfg['fov']})", flush=True)
    srv = None
    if cfg["source"] == "drive":
        from mmf_tmb.elf_features.drive import drive_service

        srv = drive_service()
    done = 0
    for key, sdir, mpp, pending in tasks:
        if cfg["source"] == "drive":
            assert srv is not None and slides_id is not None
            tiles, coords = _collect_drive(
                srv, slides_id, key, Path(cfg["stage_dir"]), mpp, cfg["fov"]
            )
        elif cfg["source"] == "cache":
            cache_dir = Path(cfg["tiles_cache"]) / key
            try:
                tiles, coords = _collect_from_dir(cache_dir, mpp, cfg["fov"])
            except (tarfile.ReadError, tarfile.ExtractError, EOFError):
                # Corrupt/truncated tiles.tar from an interrupted download: re-fetch and retry once.
                from mmf_tmb.elf_features.drive import (
                    download_tiles_tar,
                    drive_service,
                    slides_folder_id,
                )
                if srv is None:
                    srv = drive_service()
                if slides_id is None:
                    slides_id = slides_folder_id(srv)
                (cache_dir / "tiles.tar").unlink(missing_ok=True)
                print(f"[w{rank}] re-downloading corrupt tiles.tar for {key}", flush=True)
                download_tiles_tar(srv, slides_id, key, cache_dir)
                tiles, coords = _collect_from_dir(cache_dir, mpp, cfg["fov"])
        else:
            tiles, coords = _collect_from_dir(Path(cfg["data_root"]) / sdir, mpp, cfg["fov"])
        if not tiles:
            print(f"[w{rank}] WARN no tiles for {key}", flush=True)
            continue
        coords_np = np.asarray(coords, dtype=np.int64)
        to_encode = [
            fm for fm in pending
            if not _h5_path(cfg["out_root"], cfg["dataset"], fm, key).exists()
        ]
        if cfg.get("concurrent") and len(to_encode) > 1:
            t0 = time.perf_counter()
            feats_by_fm = encode_slide_concurrent(
                encoders, tiles, to_encode, cfg["batch_size"]
            )
            enc_s = time.perf_counter() - t0
            for fm in to_encode:
                feats = feats_by_fm[fm]
                if feats.shape[1] != FM_SPECS[fm].patch_dim:
                    raise ValueError(f"{key}: {fm} width {feats.shape[1]} != {FM_SPECS[fm].patch_dim}")
                write_patch_h5(_h5_path(cfg["out_root"], cfg["dataset"], fm, key), feats, coords_np)
                print(
                    f"[w{rank}][{done}] {fm} {key} -> {feats.shape} patches={len(tiles)} "
                    f"encode={enc_s:.1f}s (concurrent {len(to_encode)}fm)",
                    flush=True,
                )
        else:
            for fm in to_encode:
                out = _h5_path(cfg["out_root"], cfg["dataset"], fm, key)
                t0 = time.perf_counter()
                feats = encode_slide(encoders[fm], tiles, cfg["batch_size"])
                enc_s = time.perf_counter() - t0
                if feats.shape[1] != FM_SPECS[fm].patch_dim:
                    raise ValueError(f"{key}: {fm} width {feats.shape[1]} != {FM_SPECS[fm].patch_dim}")
                write_patch_h5(out, feats, coords_np)
                print(
                    f"[w{rank}][{done}] {fm} {key} -> {feats.shape} patches={len(tiles)} encode={enc_s:.1f}s",
                    flush=True,
                )
        done += 1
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
    ap.add_argument("--fm", required=True, choices=[*FM_SPECS, "all"], help="one model, or 'all' (resident)")
    ap.add_argument("--out-root", required=True, type=Path)
    ap.add_argument("--fov", choices=["10x", "20x"], default="10x", help="10x (256 um 2x2-stitched) or 20x")
    ap.add_argument("--dataset", default=None, help="default: track_d_10x for 10x, track_d for 20x")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--concurrent", action="store_true",
                    help="encode all pending FMs per slide concurrently on separate CUDA streams "
                         "(--fm all only); per-slide time ~max(FM) instead of sum(FM). Pick "
                         "--batch-size to fit the slice VRAM (weights ~10 GB + 5x activations).")
    ap.add_argument("--drive-done", action="store_true",
                    help="skip slides whose pooled npy already exists on Drive for all FMs "
                         "(avoids re-encoding slides the Molab notebook already uploaded).")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=1, help="parallel GPU workers (shard slides)")
    ap.add_argument("--limit", type=int, default=0, help="process first N pending slides (0 = all)")
    ap.add_argument("--store-dir", default=None, type=Path,
                    help="npy store; a slide counts as done once its pooled npy exists (lets the "
                         "launcher prune patch h5 after each sub-batch without re-extracting)")
    ap.add_argument("--order", choices=["role", "index"], default="role",
                    help="process development -> validation -> external_test (TCGA training slides "
                         "first, CPTAC last), or raw manifest (alphabetical) order")
    args = ap.parse_args()

    dataset = args.dataset or ("track_d_10x" if args.fov == "10x" else "track_d")
    fm_list = list(FM_SPECS) if args.fm == "all" else [args.fm]
    splits = load_splits(args.splits)
    patients = set(splits["patient_id"].to_list())
    index = pl.read_parquet(args.index).filter(pl.col("patient_id").is_in(list(patients)))
    if args.order == "role":
        index = order_by_role(index, splits)
    for fm in fm_list:
        (args.out_root / FM_SPECS[fm].elf_flag / dataset / "h5_files").mkdir(
            parents=True, exist_ok=True
        )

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

    drive_done = set()
    if args.drive_done:
        from mmf_tmb.elf_features.drive import drive_done_keys, drive_service

        drive_done = drive_done_keys(drive_service(), fm_list)
        print(f"drive done-set: {len(drive_done)} slides already pooled on Drive (skipped)", flush=True)

    tasks = []
    for row in index.iter_rows(named=True):
        keys = str(row["slide_keys"]).split(";")
        dirs = str(row["slide_dirs"]).split(";")
        mpp = float(row.get("effective_mpp") or 0.5)
        for i, key in enumerate(keys):
            if not key or key in drive_done:
                continue
            pending = [
                fm for fm in fm_list
                if not _done_path(args.store_dir, str(args.out_root), dataset, fm, key).exists()
            ]
            if not pending:
                continue
            tasks.append((key, dirs[i] if i < len(dirs) else "", mpp, pending))
            if args.limit and len(tasks) >= args.limit:
                break
        if args.limit and len(tasks) >= args.limit:
            break

    cfg = {
        "fm": args.fm,
        "device": args.device,
        "batch_size": args.batch_size,
        "source": args.source,
        "data_root": str(args.data_root or ""),
        "tiles_cache": str(args.tiles_cache or ""),
        "stage_dir": str(args.stage_dir),
        "out_root": str(args.out_root),
        "dataset": dataset,
        "fov": args.fov,
        "concurrent": args.concurrent and args.fm == "all",
    }
    print(
        f"{args.fm}: {len(tasks)} pending slides, fov={args.fov}, dataset={dataset}, "
        f"workers={args.workers}, batch={args.batch_size}, "
        f"concurrent={args.concurrent and args.fm == 'all'}",
        flush=True,
    )

    if args.workers > 1:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        shards = [tasks[r :: args.workers] for r in range(args.workers)]
        procs = [
            ctx.Process(target=_run_shard, args=(r, shards[r], cfg, slides_id))
            for r in range(args.workers)
            if shards[r]
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        bad = [p.exitcode for p in procs if p.exitcode != 0]
        if bad:
            raise SystemExit(f"{args.fm}: worker exit codes {bad}")
    else:
        _run_shard(0, tasks, cfg, slides_id)
    print(f"extracted {len(tasks)} slides for {args.fm} ({args.fov}) -> {args.out_root}", flush=True)


if __name__ == "__main__":
    main()
