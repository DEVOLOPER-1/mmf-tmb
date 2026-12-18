"""Unit tests for the ELF completeness and sanity checks (numpy and polars only)."""

import numpy as np
import polars as pl

from mmf_tmb.elf_features.checks import (
    audit_store,
    check_npy,
    expected_slide_keys,
    pair_sanity,
)


def test_expected_keys_from_index_and_split():
    index = pl.DataFrame({
        "patient_id": ["P1", "P2", "P3"],
        "slide_keys": ["A;B", "C", "D"],
    })
    split = pl.DataFrame({"patient_id": ["P1", "P2"]})
    assert expected_slide_keys(index, split) == {"A", "B", "C"}


def test_check_npy_rejects_wrong_width_dtype_and_nan(tmp_path):
    good = tmp_path / "good.npy"
    np.save(good, np.ones(8, dtype=np.float32))
    assert check_npy(good, 8) is None
    assert "shape" in check_npy(good, 9)

    f64 = tmp_path / "f64.npy"
    np.save(f64, np.ones(8, dtype=np.float64))
    assert "dtype" in check_npy(f64, 8)

    nan = tmp_path / "nan.npy"
    v = np.ones(8, dtype=np.float32)
    v[3] = np.nan
    np.save(nan, v)
    assert check_npy(nan, 8) == "non-finite values"


def test_audit_store_counts_missing_and_extra(tmp_path):
    from mmf_tmb.proposed.data import BACKBONES

    index = pl.DataFrame({"patient_id": ["P1", "P2"], "slide_keys": ["A", "B"]})
    split = pl.DataFrame({"patient_id": ["P1", "P2"]})
    for fm, width in BACKBONES.items():
        folder = tmp_path / "slide_npy" / fm
        folder.mkdir(parents=True)
        np.save(folder / "A.npy", np.zeros(width, dtype=np.float32) + 1.0)
    np.save(tmp_path / "slide_npy" / "uni" / "Z.npy", np.zeros(BACKBONES["uni"], dtype=np.float32) + 1.0)
    report = audit_store(tmp_path, index, split, fms=["uni"])
    dim = report.filter(pl.col("output") == "slide_npy").row(0, named=True)
    assert dim["expected"] == 2 and dim["present"] == 1 and dim["missing"] == 1 and dim["extra"] == 1
    d768 = report.filter(pl.col("output") == "slide_npy_768").row(0, named=True)
    assert d768["present"] == 0 and d768["missing"] == 2


def test_pair_sanity_accepts_distinct_vectors_and_rejects_identical():
    rng = np.random.default_rng(0)
    dim = rng.normal(size=768).astype(np.float32) * 0.9
    other = dim + rng.normal(size=768).astype(np.float32) * 0.05  # cosine ~0.998, inside the band
    assert pair_sanity(dim, other)["pass"]
    assert not pair_sanity(dim, dim.copy())["pass"]


def test_pair_sanity_rejects_nan_and_out_of_range_norm():
    dim = np.ones(768, dtype=np.float32)
    bad = dim.copy()
    bad[0] = np.nan
    assert not pair_sanity(dim, bad)["pass"]
    tiny = np.full(768, 1e-6, dtype=np.float32)
    assert not pair_sanity(dim, tiny)["pass"]


def test_pair_sanity_skips_cosine_when_widths_differ():
    r = pair_sanity(np.ones(1024, dtype=np.float32), np.ones(768, dtype=np.float32) * 0.1)
    assert r["cosine"] is None and r["max_abs_diff"] is None
    assert r["pass"] == (5 <= r["norm_768"] <= 100 and 5 <= r["norm_dim"] <= 100)
