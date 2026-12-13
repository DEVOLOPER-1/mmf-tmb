import numpy as np
import polars as pl
import pytest

from mmf_tmb.proposed.data import from_log, to_log
from mmf_tmb.proposed.head import PHI_DIM, decode
from mmf_tmb.proposed.pipeline import ARMS, RunConfig, run_arm
from mmf_tmb.proposed.report import fold_summary, score
from mmf_tmb.proposed.stats import (
    backbone_share,
    friedman,
    holm,
    jaccard_stability,
    paired_vs_reference,
)
from tests.synthetic import make_dataset

CFG = RunConfig(budget=12, prefilter_k=8, inner_k=3, search_epochs=15, final_epochs=30, cycles=1)


def splits_frame(data):
    return pl.DataFrame({
        "patient_id": data.patient_ids.tolist(),
        "role": data.role.tolist(),
        "fold": data.fold.tolist(),
    })  # fmt: skip


@pytest.mark.parametrize("arm", ["vanilla", "filter", "fs_aco", "fs_gsk", "hp_pso", "bilevel_gwo",
                                 "control_fs_random", "control_hp_random"])  # fmt: skip
def test_arm_covers_every_patient_once_and_scores(arm):
    data = make_dataset()
    out = run_arm(ARMS[arm], data, CFG)
    assert out.preds["patient_id"].n_unique() == len(data.patient_ids)
    assert out.preds.height == len(data.patient_ids)
    assert np.isfinite(out.preds["y_score"].to_numpy()).all()
    scores = score(out.preds, splits_frame(data), n_boot=20)
    assert set(scores["folds"]) == {f"fold_{k}" for k in range(5)}
    assert "spearman" in scores["external_test"]["metrics"] or scores["external_test"]["metrics"]
    assert len(fold_summary(scores)) > 0


def test_nic_arm_recovers_signal_better_than_noise():
    data = make_dataset()
    out = run_arm(ARMS["fs_gwo"], data, RunConfig(budget=60, prefilter_k=12, inner_k=3,
                                                   search_epochs=40, final_epochs=80))  # fmt: skip
    ext = out.preds.filter(out.preds["source"] == "external_test")
    y, s = ext["y_true"].to_numpy(), ext["y_score"].to_numpy()
    assert np.corrcoef(np.argsort(np.argsort(y)), np.argsort(np.argsort(s)))[0, 1] > 0.3


def test_log_transform_round_trip_and_decode_ranges():
    t = np.array([0.0, 1.2, 9.9, 250.0])
    assert np.allclose(from_log(to_log(t)), t, atol=1e-9)
    lo, hi = decode(np.zeros(PHI_DIM)), decode(np.ones(PHI_DIM))
    assert lo.hidden == 16 and hi.hidden == 256
    assert lo.lr == pytest.approx(1e-4) and hi.lr == pytest.approx(1e-2)
    assert hi.dropout == pytest.approx(0.5)


def test_stats_helpers():
    per_fold = {"a": [0.1, 0.2, 0.3, 0.4, 0.5], "b": [0.2, 0.3, 0.4, 0.5, 0.6],
                "c": [0.0, 0.1, 0.2, 0.3, 0.4]}  # fmt: skip
    stat, p = friedman(per_fold)
    assert stat > 0 and 0 <= p <= 1
    adj = paired_vs_reference(per_fold, "a")
    assert set(adj) == {"b", "c"} and all(0 <= v <= 1 for v in adj.values())
    assert holm({"x": 0.01, "y": 0.04})["y"] >= 0.04
    assert jaccard_stability([np.array([1, 2, 3]), np.array([1, 2, 3])]) == 1.0
    share = backbone_share(np.array([0, 1, 5]), [slice(0, 4), slice(4, 8)], ["a", "b"])
    assert share == {"a": pytest.approx(2 / 3), "b": pytest.approx(1 / 3)}
