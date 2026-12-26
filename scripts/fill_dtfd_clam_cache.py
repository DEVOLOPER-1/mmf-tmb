"""Pre-compute the per-patient DTFD CLAM ResNet50 feature cache.

The DTFD notebook's load_data patch reads `<DTFD_CLAM_CACHE>/<patient>.pt` (CLAM
`resnet50_baseline` features over every tile JPEG of the patient folder, Resize(256) +
CenterCrop(224) + ImageNet normalisation) and takes that path only when EVERY patient in
the fold CSV is cached.  Training a fold otherwise re-runs ResNet50 over millions of tile
JPEGs (tens of hours over five folds).  This script fills the missing `<patient>.pt` files so
the fit runs on the cache, and is a no-op for patients that already have one.

Usage:
    python scripts/fill_dtfd_clam_cache.py --cache-dir /tmp/dtfd_clam_cache \
        --tiles-root /tmp/dtfd_tiles --dtfd-repo work/dtfd/repos/dtfd --workers 4
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

BATCH = 64
DIM = 1024
_G: dict = {}


def _init(dtfd_repo: str, tiles_root: str, cache_dir: str) -> None:
    import torch
    from torchvision import transforms as T

    sys.path.insert(0, dtfd_repo)
    from models.resnet_custom import resnet50_baseline

    _G["model"] = resnet50_baseline(pretrained=True).to("cuda").eval()
    _G["tf"] = T.Compose([
        T.Resize(256), T.CenterCrop(224), T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    _G["tiles_root"] = Path(tiles_root)
    _G["cache_dir"] = Path(cache_dir)


def _process(pid: str) -> tuple[str, int]:
    import torch
    from PIL import Image

    files = sorted((_G["tiles_root"] / pid).glob("*.jpg"))
    if not files:
        return pid, -1
    feats = []
    with torch.no_grad():
        for s in range(0, len(files), BATCH):
            batch = [_G["tf"](Image.open(f).convert("RGB")) for f in files[s:s + BATCH]]
            x = torch.stack(batch).to("cuda")
            feats.append(_G["model"](x).cpu())
    fg = torch.cat(feats, dim=0)
    if fg.shape[1] != DIM or not bool(torch.isfinite(fg).all()):
        raise ValueError(f"{pid}: bad feature tensor {tuple(fg.shape)}")
    dst = _G["cache_dir"] / f"{pid}.pt"
    tmp = dst.with_name(f".{pid}.pt.tmp")
    torch.save(fg, tmp)
    tmp.replace(dst)
    return pid, int(fg.shape[0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", default="/tmp/dtfd_clam_cache", type=Path)
    ap.add_argument("--tiles-root", default="/tmp/dtfd_tiles", type=Path)
    ap.add_argument("--dtfd-repo", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="process first N missing patients (0 = all)")
    args = ap.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    # a truncated .pt (e.g. from a job killed mid-write) makes main1.load_data die with
    # "PytorchStreamReader failed reading zip archive"; drop them so they go back into `todo`
    import zipfile
    for _p in sorted(args.cache_dir.glob("*.pt")):
        if not zipfile.is_zipfile(_p):
            print(f"[clam-cache] removing corrupt cache file {_p.name} "
                  f"({_p.stat().st_size} bytes)", flush=True)
            _p.unlink(missing_ok=True)
    todo = sorted(
        p.name for p in args.tiles_root.iterdir()
        if p.is_dir() and not (args.cache_dir / f"{p.name}.pt").is_file()
    )
    if args.limit:
        todo = todo[: args.limit]
    print(f"[clam-cache] {len(todo)} patients without a .pt "
          f"({len(list(args.cache_dir.glob('*.pt')))} cached)", flush=True)
    if not todo:
        return
    t0 = time.time()
    done = 0
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=ctx, initializer=_init,
        initargs=(str(args.dtfd_repo), str(args.tiles_root), str(args.cache_dir)),
    ) as ex:
        for pid, n in ex.map(_process, todo, chunksize=1):
            done += 1
            if n < 0:
                print(f"[clam-cache] {pid}: no tiles, skipped", flush=True)
            elif done % 25 == 0 or done == len(todo):
                el = time.time() - t0
                print(f"[clam-cache] {done}/{len(todo)} {pid} {n} tiles "
                      f"({el:.0f}s, {el / done:.1f}s/patient)", flush=True)
    print(f"[clam-cache] done {done} patients in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
