"""Tile loading from the per-slide tile store, magnification resampling, and 10x FoV stitching.

Tile store layout (docs/DATA_LAYOUT.md): slides/<COHORT>__<PATIENT>__<SLIDE>/tiles.tar holds the
kept tiles as <x>_<y>.jpg at 0.5 um/px (20X), 256 px (128 um FoV). Upstream ELF pretrained
`elf_slide_encoder.pth` on 10X (256 um FoV) patches; `stitch_2x2_to_256um` groups adjacent 2x2
20X tiles into a 512x512 canvas and downsamples to 256x256 @ 1.0 um/px (256 um FoV), cutting
patch count ~4x while matching ELF's pretrained field of view.
"""
from __future__ import annotations

import io
import math
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

NATIVE_MPP = 0.5  # Source tiles are 0.5 um/px = 20X


def parse_xy(name: str) -> tuple[int, int]:
    stem = Path(name).stem
    x, y = stem.split("_")[:2]
    return int(x), int(y)


def tiles_tar_ok(path: str | Path) -> bool:
    """True if tiles.tar opens and its member table reads fully (catches truncated downloads)."""
    try:
        with tarfile.open(path) as tf:
            tf.getmembers()
        return True
    except (tarfile.ReadError, tarfile.ExtractError, EOFError, OSError, ValueError):
        return False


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


def resample_to_mpp(
    tile: np.ndarray, src_mpp: float = NATIVE_MPP, dst_mpp: float = NATIVE_MPP
) -> np.ndarray:
    """Resample a tile from src to dst microns/px. No-op at native 0.5."""
    if abs(src_mpp - dst_mpp) < 1e-9:
        return tile
    scale = src_mpp / dst_mpp
    h, w = tile.shape[:2]
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    return np.asarray(Image.fromarray(tile).resize((nw, nh), Image.BICUBIC), dtype=np.uint8)


def _infer_grid_step(coords: list[tuple[int, int]], fallback: int) -> int:
    """Infer level-0 pixel stride between adjacent tiles from their (x, y) coordinates.

    The tile store writes level-0 pixel origins (`col * step0, row * step0`), where `step0` is 256
    for 20X slides (0.50 um/px) and 512 for 40X slides (0.25 um/px). Taking the GCD of all
    positive coordinate differences across both axes recovers `step0` even with missing tiles.
    """
    diffs: list[int] = []
    for axis in (0, 1):
        vals = sorted({c[axis] for c in coords})
        for a, b in zip(vals, vals[1:], strict=False):
            if b > a:
                diffs.append(int(b - a))
    if not diffs:
        return fallback
    step = math.gcd(*diffs)
    return step if step >= max(1, fallback // 2) else fallback


def stitch_2x2_to_256um(
    tiles_by_xy: dict[tuple[int, int], np.ndarray],
    tile_px: int = 256,
    step: int | None = None,
) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    """Stitch adjacent 2x2 20X (0.5 um/px) tiles into 10X (1.0 um/px, 256 um FoV) patches.

    Tiles are grouped into non-overlapping 2x2 grid macro-cells using the level-0 tile stride
    `step` (inferred from `(x, y)` when omitted, e.g. 256 for 20X slides and 512 for 40X slides).
    Missing quadrants (edge or isolated tiles) remain white slide background (255) so every output
    patch preserves exact 1.0 um/px physical scale after bicubic downsampling to `(tile_px, tile_px)`.
    """
    if not tiles_by_xy:
        return [], []
    grid_step = int(step) if (step is not None and step > 0) else _infer_grid_step(
        list(tiles_by_xy.keys()), fallback=tile_px
    )
    cell_px = 2 * tile_px
    groups: dict[tuple[int, int], list[tuple[int, int, np.ndarray]]] = {}
    for (x, y), arr in tiles_by_xy.items():
        col = int(round(x / grid_step))
        row = int(round(y / grid_step))
        gx, gy = col // 2, row // 2
        groups.setdefault((gx, gy), []).append((col, row, arr))

    out_tiles: list[np.ndarray] = []
    out_coords: list[tuple[int, int]] = []
    for gx, gy in sorted(groups):
        canvas = np.full((cell_px, cell_px, 3), 255, dtype=np.uint8)
        for col, row, arr in groups[(gx, gy)]:
            dx = (col % 2) * tile_px
            dy = (row % 2) * tile_px
            tile = arr
            if tile.shape[0] != tile_px or tile.shape[1] != tile_px:
                tile = np.asarray(
                    Image.fromarray(tile).resize((tile_px, tile_px), Image.BICUBIC),
                    dtype=np.uint8,
                )
            canvas[dy : dy + tile_px, dx : dx + tile_px] = tile
        stitched = np.asarray(
            Image.fromarray(canvas).resize((tile_px, tile_px), Image.BICUBIC),
            dtype=np.uint8,
        )
        out_tiles.append(stitched)
        out_coords.append((gx * 2 * grid_step, gy * 2 * grid_step))
    return out_tiles, out_coords
