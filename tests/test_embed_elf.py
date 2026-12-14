import h5py
import numpy as np
import polars as pl
import pytest

from mmf_tmb.proposed.data import BACKBONES
from scripts.embed_elf import assemble


def _write(root, key, fill):
    for name, w in BACKBONES.items():
        (root / name).mkdir(parents=True, exist_ok=True)
        np.save(root / name / f"{key}.npy", np.full(w, fill, dtype=np.float32))


def test_mean_pools_slides_per_patient_and_fails_closed(tmp_path):
    index = pl.DataFrame({"patient_id": ["A", "B"], "slide_keys": ["a1;a2", "b1"]})
    _write(tmp_path, "a1", 1.0)
    _write(tmp_path, "a2", 3.0)
    _write(tmp_path, "b1", 5.0)
    out = assemble(tmp_path, index, ["A", "B"])
    assert out.width == 1 + sum(BACKBONES.values())
    assert out.filter(pl.col("patient_id") == "A")["uni_0"].item() == pytest.approx(2.0)
    with pytest.raises(SystemExit):
        assemble(tmp_path, index, ["A", "B", "C"])


def test_assemble_accepts_h5_features_dim(tmp_path):
    index = pl.DataFrame({"patient_id": ["A"], "slide_keys": ["a1"]})
    for name, w in BACKBONES.items():
        (tmp_path / name).mkdir(parents=True, exist_ok=True)
        with h5py.File(tmp_path / name / "a1.h5", "w") as fh:
            fh.create_dataset("features_dim", data=np.full((1, w), 2.5, dtype=np.float32))
    out = assemble(tmp_path, index, ["A"])
    assert out.filter(pl.col("patient_id") == "A")["uni_0"].item() == pytest.approx(2.5)
