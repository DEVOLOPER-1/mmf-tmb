"""Unit tests for the ELF tile-feature data pipeline (no torch / weights needed)."""
import io
import tarfile
from pathlib import Path

import h5py
import numpy as np
import pytest
from PIL import Image

from mmf_tmb.elf_features.io import elf_dir_to_npy, read_elf_features_dim, write_patch_h5
from mmf_tmb.elf_features.specs import FM_SPECS
from mmf_tmb.elf_features.tiles import iter_slide_tiles, parse_xy, resample_to_mpp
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
    with pytest.raises(ValueError):
        elf_dir_to_npy(elf, "uni", out, expected_dim=768)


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
