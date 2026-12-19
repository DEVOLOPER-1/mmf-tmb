"""Small synthetic Track D style dataset for the proposed-approach tests."""
import numpy as np

from mmf_tmb.proposed.data import Dataset, block_layout, from_log


def make_dataset(seed: int = 0, widths=None, *, cohort=None, role=None) -> Dataset:
    widths = widths or {"a": 10, "b": 6}
    rng = np.random.default_rng(seed)
    n_dev, n_val, n_ext = 100, 20, 24
    n = n_dev + n_val + n_ext
    d = sum(widths.values())
    x = rng.normal(size=(n, d)).astype(np.float32)
    y_log = 0.8 * x[:, 0] + 0.5 * x[:, 3] + 0.2 * rng.normal(size=n) + 0.5
    if role is None:
        role = np.array(["development"] * n_dev + ["validation"] * n_val + ["external_test"] * n_ext)
    else:
        role = np.asarray(role, dtype=str)
    if cohort is None:
        dev_cohort = np.resize(
            np.array(["TCGA-UCEC", "TCGA-CESC", "TCGA-OV", "TCGA-UCS"]),
            n_dev,
        )
        cohort = np.concatenate([
            dev_cohort,
            np.full(n_val, "TCGA-UCEC"),
            np.full(n_ext, "CPTAC-UCEC"),
        ])
    else:
        cohort = np.asarray(cohort, dtype=str)
    fold = np.concatenate([np.arange(n_dev) % 5, -np.ones(n_val + n_ext, dtype=int)])
    blocks, names = block_layout(widths)
    cohort_offset = np.select(
        [cohort == "TCGA-CESC", cohort == "TCGA-OV", cohort == "TCGA-UCS"],
        [0.25, -0.35, 0.5],
        default=0.0,
    )
    y_log = y_log + cohort_offset
    return Dataset(
        patient_ids=np.array([f"P{i:04d}" for i in range(n)]),
        X=x,
        tmb=from_log(y_log) * 3.0,
        role=role,
        fold=fold,
        blocks=blocks,
        block_names=names,
        cohort=cohort,
    )
