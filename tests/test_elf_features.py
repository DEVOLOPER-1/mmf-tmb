"""Unit tests for the ELF tile-feature data pipeline (no torch / weights needed)."""
import io
import tarfile
from pathlib import Path

import h5py
import numpy as np
import pytest
from PIL import Image

from mmf_tmb.elf_features.io import (
    elf_dir_to_npy,
    read_elf_features_dim,
    verify_elf_checkpoint,
    write_patch_h5,
)
from mmf_tmb.elf_features.specs import ELF_SLIDE_ENCODER_BYTES, ELF_SLIDE_ENCODER_SHA256, FM_SPECS
from mmf_tmb.elf_features.tiles import (
    iter_slide_tiles,
    parse_xy,
    resample_to_mpp,
    stitch_2x2_to_256um,
)
from mmf_tmb.proposed.data import BACKBONES


def test_spec_slide_dims_match_backbones():
    assert set(FM_SPECS) == set(BACKBONES)
    for key, spec in FM_SPECS.items():
        assert spec.slide_dim == BACKBONES[key]
    assert FM_SPECS["virchow2"].patch_dim == 2560  # raw; ELF reduces to 1280
    assert FM_SPECS["conch"].elf_flag == "conch_v1_5" and FM_SPECS["conch"].key == "conch"


def test_patch_h5_round_trip(tmp_path):
    feats = np.random.default_rng(0).normal(size=(7, 1024)).astype(np.float32)
    coords = np.arange(14).reshape(7, 2)
    p = write_patch_h5(tmp_path / "s.h5", feats, coords)
    with h5py.File(p, "r") as f:
        assert f["features"].shape == (7, 1024)
        assert np.array_equal(f["features"][:], feats)
        assert np.array_equal(f["coords"][:], coords)


def test_elf_dir_to_npy_and_dim_guard(tmp_path):
    elf = tmp_path / "uni_elf"
    elf.mkdir()
    for key in ("slideA", "slideB"):
        with h5py.File(elf / f"{key}.h5", "w") as f:
            f.create_dataset("features_dim", data=np.ones((1, 1024), dtype=np.float32))
            f.create_dataset("features", data=np.ones((1, 768), dtype=np.float32))
    out = tmp_path / "store"
    n = elf_dir_to_npy(elf, "uni", out, expected_dim=1024)
    assert n == 2
    v = np.load(out / "uni" / "slideA.npy")
    assert v.shape == (1024,) and v.dtype == np.float32
    # already-converted slides are skipped on re-run (resumable sub-batches)
    assert elf_dir_to_npy(elf, "uni", out, expected_dim=1024) == 0
    # the width guard still fires for a newly added slide
    with h5py.File(elf / "slideC.h5", "w") as f:
        f.create_dataset("features_dim", data=np.ones((1, 768), dtype=np.float32))
    with pytest.raises(ValueError):
        elf_dir_to_npy(elf, "uni", out, expected_dim=1024)


def test_read_elf_requires_features_dim(tmp_path):
    p = tmp_path / "patch.h5"
    write_patch_h5(p, np.zeros((3, 8), dtype=np.float32))
    with pytest.raises(KeyError):
        read_elf_features_dim(p)


def _make_slide_tar(slide_dir: Path, tiles: dict[str, np.ndarray]):
    slide_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(slide_dir / "tiles.tar", "w") as tf:
        for name, arr in tiles.items():
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="JPEG")
            data = buf.getvalue()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def test_iter_slide_tiles_and_parse_xy(tmp_path):
    slide = tmp_path / "COHORT__PAT__SLIDE"
    a = np.full((256, 256, 3), 10, dtype=np.uint8)
    b = np.full((256, 256, 3), 20, dtype=np.uint8)
    _make_slide_tar(slide, {"0_0.jpg": a, "256_512.jpg": b})
    got = {(x, y): t for x, y, t in iter_slide_tiles(slide)}
    assert set(got) == {(0, 0), (256, 512)}
    assert got[(0, 0)].shape == (256, 256, 3)
    assert parse_xy("sub/256_512.jpg") == (256, 512)


def test_resample_noop_at_native_and_scale():
    t = np.zeros((256, 256, 3), dtype=np.uint8)
    assert resample_to_mpp(t, 0.5, 0.5) is t
    out = resample_to_mpp(t, 0.5, 1.0)  # 20X -> 10X halves the pixel span
    assert out.shape == (128, 128, 3)


def test_stitch_2x2_to_256um_cuts_count_4x_and_handles_isolated():
    tiles = {}
    for gx in range(4):
        for gy in range(4):
            tiles[(gx * 256, gy * 256)] = np.full((256, 256, 3), 50, dtype=np.uint8)
    stitched, coords = stitch_2x2_to_256um(tiles, tile_px=256)
    assert len(stitched) == 4 and len(coords) == 4
    assert all(arr.shape == (256, 256, 3) for arr in stitched)
    assert coords == [(0, 0), (0, 512), (512, 0), (512, 512)]

    # Isolated single tile lands on white background without crashing
    iso_tiles, iso_coords = stitch_2x2_to_256um({(1024, 1024): np.zeros((256, 256, 3), dtype=np.uint8)})
    assert len(iso_tiles) == 1 and iso_coords == [(1024, 1024)]
    assert iso_tiles[0].shape == (256, 256, 3)
    assert iso_tiles[0][200, 200, 0] == 255  # untouched quadrant stays white background


def test_stitch_2x2_to_256um_handles_40x_level0_stride_512():
    """40X slides (0.25 um/px) store level-0 coords with step0=512; 2x2 must still stitch 4->1."""
    tiles = {}
    for col in range(4):
        for row in range(4):
            tiles[(col * 512, row * 512)] = np.full((256, 256, 3), 40, dtype=np.uint8)
    stitched, coords = stitch_2x2_to_256um(tiles, tile_px=256)
    assert len(stitched) == 4 and len(coords) == 4
    assert coords == [(0, 0), (0, 1024), (1024, 0), (1024, 1024)]
    # All 4 quadrants filled with intensity 40 (not 75% white background 255).
    assert all(float(arr.mean()) < 60.0 for arr in stitched)


def test_verify_elf_checkpoint_rejects_wrong_file(tmp_path):
    wrong = tmp_path / "elf_slide_encoder.pth"
    wrong.write_bytes(b"not the released weights")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        verify_elf_checkpoint(wrong)


def test_verify_elf_checkpoint_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        verify_elf_checkpoint(tmp_path / "absent.pth")


def test_verify_elf_checkpoint_accepts_pinned_bytes(tmp_path):
    import hashlib

    payload = b"stand-in bytes"
    good = tmp_path / "ok.pth"
    good.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    assert verify_elf_checkpoint(good, expected_sha256=digest) == digest


def test_pinned_elf_checkpoint_identity():
    assert len(ELF_SLIDE_ENCODER_SHA256) == 64
    assert int(ELF_SLIDE_ENCODER_SHA256, 16) > 0
    assert ELF_SLIDE_ENCODER_BYTES == 621629


def test_real_elf_checkpoint_if_cached():
    """Runs only where the released weights are in the local HF cache."""
    import os
    from pathlib import Path as _P

    root = _P(os.environ.get("HF_HUB_CACHE", _P.home() / ".cache/huggingface/hub"))
    cache = root / "models--luoxd96--ELF" / "snapshots"
    hits = list(cache.glob("*/elf_slide_encoder.pth")) if cache.is_dir() else []
    if not hits:
        pytest.skip("released ELF checkpoint not in the local HF cache")
    assert verify_elf_checkpoint(hits[0]) == ELF_SLIDE_ENCODER_SHA256
