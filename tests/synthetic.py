"""Small synthetic Track D style dataset for the proposed-approach tests."""
import numpy as np

from mmf_tmb.proposed.data import Dataset, block_layout, from_log


def make_dataset(seed: int = 0, widths=None) -> Dataset:
    widths = widths or {"a": 10, "b": 6}
    rng = np.random.default_rng(seed)
    n_dev, n_val, n_ext = 100, 20, 24
    n = n_dev + n_val + n_ext
    d = sum(widths.values())
    x = rng.normal(size=(n, d)).astype(np.float32)
    y_log = 0.8 * x[:, 0] + 0.5 * x[:, 3] + 0.2 * rng.normal(size=n) + 0.5
    role = np.array(["development"] * n_dev + ["validation"] * n_val + ["external_test"] * n_ext)
    fold = np.concatenate([np.arange(n_dev) % 5, -np.ones(n_val + n_ext, dtype=int)])
    blocks, names = block_layout(widths)
    return Dataset(
        patient_ids=np.array([f"P{i:04d}" for i in range(n)]),
        X=x,
        tmb=from_log(y_log) * 3.0,
        role=role,
        fold=fold,
        blocks=blocks,
        block_names=names,
    )
