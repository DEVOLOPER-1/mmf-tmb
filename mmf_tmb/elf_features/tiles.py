"""Tile loading from the Track A per-slide store and magnification resampling.

Track A layout (docs/DATA_LAYOUT.md): slides/<COHORT>__<PATIENT>__<SLIDE>/tiles.tar holds the
kept tiles as <x>_<y>.jpg at 0.5 um/px (20X), 256 px. We read the kept tiles straight from the
tar; the FM encoder transform handles resize/normalisation. Testable with a synthetic tar.
"""
from __future__ import annotations

import io
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

NATIVE_MPP = 0.5  # Track A tiles are 0.5 um/px = 20X, which matches all five FMs' training


def parse_xy(name: str) -> tuple[int, int]:
    stem = Path(name).stem
    x, y = stem.split("_")[:2]
    return int(x), int(y)


def iter_slide_tiles(slide_dir: str | Path):
    """Yield (x, y, uint8 HxWx3 RGB) for each kept tile in slide_dir/tiles.tar."""
    slide_dir = Path(slide_dir)
    tar_path = slide_dir / "tiles.tar"
    if not tar_path.is_file():
        raise FileNotFoundError(f"no tiles.tar in {slide_dir}")
    with tarfile.open(tar_path) as tf:
        for m in tf.getmembers():
            if not m.isfile() or not m.name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            f = tf.extractfile(m)
            if f is None:
                continue
            img = Image.open(io.BytesIO(f.read())).convert("RGB")
            x, y = parse_xy(m.name)
            yield x, y, np.asarray(img, dtype=np.uint8)


def resample_to_mpp(tile: np.ndarray, src_mpp: float = NATIVE_MPP, dst_mpp: float = NATIVE_MPP) -> np.ndarray:
    """Resample a tile from src to dst microns/px. No-op at native 0.5 (matches the FMs)."""
    if abs(src_mpp - dst_mpp) < 1e-9:
        return tile
    scale = src_mpp / dst_mpp
    h, w = tile.shape[:2]
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    return np.asarray(Image.fromarray(tile).resize((nw, nh), Image.BICUBIC), dtype=np.uint8)
