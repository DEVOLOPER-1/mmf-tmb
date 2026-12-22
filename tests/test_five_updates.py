from __future__ import annotations

import copy

import numpy as np
import polars as pl
import pytest

from mmf_tmb.evaluation import classification_metrics, maxf1_threshold, youden_threshold
from mmf_tmb.nic import SearchSpace, make
from mmf_tmb.nic.bilevel import run_bilevel
from mmf_tmb.proposed.data import from_transformed, to_transformed
from mmf_tmb.proposed.fitness import InnerCV, make_inner_folds
from mmf_tmb.proposed.head import (
    DEFAULT_HEAD,
    _manual_loss,
    decode,
    encode,
    transfer_stage2_config,
)
from mmf_tmb.proposed.pipeline import (
    ARMS,
    Arm,
    FitReport,
    RunConfig,
    _search,
    fit_and_predict,
    run_arm,
)
from tests.synthetic import make_dataset


def _small_config(**kwargs):
    values = {
        "budget": 3,
        "prefilter_k": 8,
        "inner_k": 2,
        "search_epochs": 1,
        "final_epochs": 1,
        "cycles": 1,
    }
    values.update(kwargs)
    return RunConfig(**values)


def test_budget_enforced():
    bilevel = run_bilevel(
        lambda mask, phi: float(mask.mean() + phi.mean()),
        8,
        3,
        201,
        "gwo",
        cycles=2,
        continuous_name="pso",
    )
    assert [stage.n_evals for stage in bilevel.stages] == [51, 50, 50, 50]
    assert bilevel.n_evals == 201

    emofs = make(
        "emofs", SearchSpace("binary", 20), 201, 4, pop=10
    ).run(lambda _mask: 1.0)
    assert emofs.n_evals == 201

    cfg = _small_config()
    data = make_dataset()
    train = data.rows(role="development")
    # The guard is independent of optimiser implementation and catches a short result.
    from mmf_tmb.proposed import pipeline

    original_search = pipeline._search
    pipeline._search = lambda arm, x, ds, y, high, cohort, cols, cfg, seed: (
        np.ones(len(cols), dtype=bool), DEFAULT_HEAD, cfg.budget - 1, []
    )
    try:
        with pytest.raises(ValueError, match="search consumed"):
            fit_and_predict(ARMS["fs_gwo"], data, train, {"test": train[:2]}, cfg, 1)
    finally:
        pipeline._search = original_search


def test_objective_isolation():
    original = make_dataset(seed=3)
    dev = original.rows(role="development")
    target = dev[:5]
    poisoned = copy.deepcopy(original)
    holdout = np.flatnonzero(np.isin(poisoned.role, ["validation", "external_test"]))
    poisoned.X[holdout] = 1e6
    poisoned.tmb[holdout] = 1e9
    poisoned.cohort[holdout] = "POISON"

    for objective in ("ucec_only", "organ_centered"):
        cfg = _small_config(search_objective=objective)
        cols = np.arange(original.X.shape[1])
        search_a = _search(
            ARMS["fs_gwo"], original.X[dev], original,
            to_transformed(original.tmb[dev]), original.tmb_high[dev],
            original.cohort[dev], cols, cfg, 23,
        )
        search_b = _search(
            ARMS["fs_gwo"], poisoned.X[dev], poisoned,
            to_transformed(poisoned.tmb[dev]), poisoned.tmb_high[dev],
            poisoned.cohort[dev], cols, cfg, 23,
        )
        assert np.array_equal(search_a[0], search_b[0])
        assert search_a[1] == search_b[1]
        assert search_a[2:] == search_b[2:]
        pred_a, rep_a, _ = fit_and_predict(
            ARMS["vanilla"], original, dev, {"test": target}, cfg, 19
        )
        pred_b, rep_b, _ = fit_and_predict(
            ARMS["vanilla"], poisoned, dev, {"test": target}, cfg, 19
        )
        assert rep_a.head == rep_b.head
        assert np.allclose(pred_a["test"], pred_b["test"])
        assert rep_a.threshold_youden == rep_b.threshold_youden

    assert {"TCGA-OV", "TCGA-UCS"} <= set(original.cohort[dev])
    assert set(original.cohort[original.role == "validation"]) == {"TCGA-UCEC"}
    assert set(original.cohort[original.role == "external_test"]) == {"CPTAC-UCEC"}


def test_organ_centered_fitness_excludes_train_only_cohorts():
    from mmf_tmb.proposed.fitness import InnerFold

    cohorts = np.array(
        ["TCGA-UCEC"] * 3 + ["TCGA-CESC"] * 3 + ["TCGA-OV"] * 3 + ["TCGA-UCS"] * 3
    )
    truth = np.arange(len(cohorts), dtype=float)
    fold = InnerFold(
        x_train=np.zeros((4, 1)),
        y_train=np.zeros(4),
        x_valid=np.zeros((len(cohorts), 1)),
        y_valid=truth,
        cohort_train=np.array(["TCGA-UCEC", "TCGA-CESC", "TCGA-OV", "TCGA-UCS"]),
        cohort_valid=cohorts,
        x_es=np.zeros((4, 1)),
        y_es=np.zeros(4),
        cohort_es=np.array(["TCGA-UCEC", "TCGA-CESC", "TCGA-OV", "TCGA-UCS"]),
    )
    cv = InnerCV([fold], 0.0, 1, 0, search_objective="organ_centered")
    pred = truth + np.array([10.0] * 3 + [20.0] * 3 + [1e6] * 3 + [-1e6] * 3)

    expected_mae = np.mean([10.0, 20.0])
    expected_rho = np.mean(
        [
            np.corrcoef(np.argsort(np.argsort(pred[:3])), np.argsort(np.argsort(truth[:3])))[0, 1],
            np.corrcoef(np.argsort(np.argsort(pred[3:6])), np.argsort(np.argsort(truth[3:6])))[0, 1],
        ]
    )
    assert cv._score_preds([pred], np.ones(1)) == pytest.approx(
        expected_mae - 0.3 * expected_rho
    )


def test_repeats_sources(monkeypatch):
    data = make_dataset()
    cfg = _small_config(repeats=3)
    calls = []

    def fake_fit(arm, dataset, train, targets, config, seed, **kwargs):
        calls.append(seed)
        report = FitReport(
            1, DEFAULT_HEAD, 0, [], np.array([0]), 0.0,
            n_selected_fm=1, n_selected_total=1,
            threshold_youden=float(seed), threshold_maxf1=float(seed + 1),
        )
        return {key: np.zeros(len(idx)) for key, idx in targets.items()}, report, None

    monkeypatch.setattr("mmf_tmb.proposed.pipeline.fit_and_predict", fake_fit)
    out = run_arm(ARMS["vanilla"], data, cfg)
    assert calls[:5] == [cfg.seed + k for k in range(5)]
    assert calls[5:10] == [cfg.seed + 1000 + k for k in range(5)]
    assert calls[10:15] == [cfg.seed + 2000 + k for k in range(5)]
    assert {s for s in out.preds["source"].unique().to_list() if s.startswith("rep0_")} == {
        f"rep0_fold_{k}" for k in range(5)
    }
    assert {s for s in out.preds["source"].unique().to_list() if s.startswith("rep1_")} == {
        f"rep1_fold_{k}" for k in range(5)
    }
    assert {s for s in out.preds["source"].unique().to_list() if s.startswith("fold_")} == {
        f"fold_{k}" for k in range(5)
    }


def test_transform_log1p_and_loss():
    values = np.array([0.0, 0.5, 10.0, 100.0])
    assert to_transformed(np.array([0.0]))[0] == 0.0
    assert np.allclose(from_transformed(to_transformed(values)), values)
    assert from_transformed(np.array([-3.0]))[0] == 0.0
    legacy = to_transformed(values, transform="log10_eps")
    assert legacy[0] == pytest.approx(-3.0)
    assert np.allclose(from_transformed(legacy, transform="log10_eps"), values)

    import torch

    pred = torch.tensor([-2.0, -0.2, 0.3, 1.7])
    target = torch.tensor([0.0, 0.0, 0.0, 0.0])
    for delta in (0.5, 1.0, 2.0):
        manual = _manual_loss(pred, target, "huber", delta)
        expected = torch.nn.HuberLoss(delta=delta, reduction="none")(pred, target)
        assert torch.allclose(manual, expected)
    assert torch.allclose(_manual_loss(pred, target, "mse", 1.0), pred.square())


@pytest.mark.parametrize("target_transform", ["log1p", "log10_eps"])
def test_pipeline_target_transform_controls_fit_and_prediction(monkeypatch, target_transform):
    from mmf_tmb.proposed import pipeline

    data = make_dataset(seed=12)
    train = data.rows(role="development")
    valid = data.rows(role="validation")
    expected_target = to_transformed(data.tmb[train], transform=target_transform)
    expected_valid = to_transformed(data.tmb[valid], transform=target_transform)
    target_raw = float(np.max(data.tmb[train]) / 2.0)
    predicted_y = float(to_transformed(np.array([target_raw]), transform=target_transform)[0])
    seen = {}

    def fake_fit(x_train, y_train, x_predict, cfg, *, val=None, **kwargs):
        seen["y_train"] = np.asarray(y_train).copy()
        seen["y_valid"] = val[1].copy()
        return [np.full(len(x), predicted_y) for x in x_predict]

    monkeypatch.setattr(pipeline, "fit_predict", fake_fit)
    monkeypatch.setattr(
        pipeline, "_training_oof_scores", lambda *args: np.asarray(data.tmb[train])
    )
    cfg = _small_config(target_transform=target_transform, search_objective="pooled_stratified")
    preds, report, _ = fit_and_predict(
        ARMS["vanilla"], data, train, {"validation": valid}, cfg, 31,
        use_validation_role=True,
    )

    assert np.allclose(seen["y_train"], expected_target)
    assert np.allclose(seen["y_valid"], expected_valid)
    assert np.allclose(preds["validation"], target_raw)
    assert report.target_transform == target_transform


def test_threshold_calibration(monkeypatch):
    from mmf_tmb.proposed import pipeline

    data = make_dataset(seed=8)
    train = data.rows(role="development")
    expected_scores = np.linspace(0.0, 25.0, len(train))
    monkeypatch.setattr(pipeline, "_training_oof_scores", lambda *args: expected_scores)
    _, report, _ = fit_and_predict(
        ARMS["vanilla"], data, train, {"test": train[:4]}, _small_config(), 7
    )
    labels = data.tmb[train] >= 10.0
    assert report.threshold_youden == youden_threshold(labels, expected_scores)
    assert report.threshold_maxf1 == maxf1_threshold(labels, expected_scores)
    cls = classification_metrics(data.tmb[train], expected_scores)
    assert {"sensitivity_raw10", "specificity_raw10", "f1_raw10"} <= set(cls)
    assert cls["threshold_youden"] == youden_threshold(labels, expected_scores)

    # External inference uses the median of the outer-fold training calibrations.
    values = []

    def fake_fit(arm, dataset, fit_rows, targets, config, seed, **kwargs):
        threshold = float(seed % 7)
        values.append(threshold)
        rep = FitReport(
            1, DEFAULT_HEAD, 0, [], np.array([0]), 0.0,
            n_selected_fm=1, n_selected_total=1,
            threshold_youden=threshold, threshold_maxf1=threshold + 1,
        )
        return {k: np.zeros(len(v)) for k, v in targets.items()}, rep, None

    monkeypatch.setattr(pipeline, "fit_and_predict", fake_fit)
    repeated = run_arm(ARMS["vanilla"], data, _small_config())
    external = repeated.preds.filter(pl.col("source") == "external_test")
    assert external["threshold_youden"][0] == np.median(values[:5])


def test_transfer_report_records_applied_stage2_config(monkeypatch):
    from mmf_tmb.proposed import pipeline

    data = make_dataset()
    train = data.rows(role="development")
    applied_cfgs = []
    monkeypatch.setattr(pipeline, "_training_oof_scores", lambda *args: data.tmb[train])

    def fake_transfer(x_train, y_train, cohort_train, x_predict, cfg, **kwargs):
        applied_cfgs.append(cfg)
        return [np.zeros(len(x)) for x in x_predict]

    monkeypatch.setattr(pipeline, "fit_predict_transfer", fake_transfer)
    _, report, _ = fit_and_predict(
        ARMS["transfer_l2sp"], data, train, {"test": train[:3]}, _small_config(), 11
    )
    assert applied_cfgs == [DEFAULT_HEAD]
    assert report.head == transfer_stage2_config(DEFAULT_HEAD)
    assert report.head.lr == pytest.approx(DEFAULT_HEAD.lr * 0.5)
    assert report.head.l2sp_lambda == pytest.approx(1e-2)


def test_hovernet_mask_exempt():
    data = make_dataset(widths={"fm": 1005, "hovernet": 20})
    train = data.rows(role="development")
    cols = np.arange(data.X.shape[1])
    cfg = _small_config(budget=1)
    mask, _, evals, _ = _search(
        ARMS["control_fs_random"],
        data.X[train],
        data,
        data.y_log[train],
        data.tmb_high[train],
        data.cohort[train],
        cols,
        cfg,
        2,
    )
    assert len(cols) == 1025 and len(mask) == 1005 and evals == 1
    folds = make_inner_folds(
        data.X[train], data.y_log[train], data.tmb_high[train],
        data.blocks, 2, 2, cohort=data.cohort[train], block_names=data.block_names,
        cols=cols,
    )
    cv = InnerCV(folds, 0.05, 1, 2, hovernet_slice=slice(1005, 1025), fm_only_mask=True)
    expanded = cv._full_mask(np.zeros(1005, dtype=bool))
    assert expanded[:1005].sum() == 0 and expanded[1005:].all()

    _, report, _ = fit_and_predict(
        Arm("control_fs_random", prefilter=False, mask_search="random"),
        data,
        train,
        {"test": train[:2]},
        cfg,
        3,
    )
    assert report.n_selected_hovernet == 20
    assert report.n_selected_total == report.n_selected_fm + 20


@pytest.mark.parametrize(("arm_name", "expected_prefilter"), [("filter", True), ("fs_bgwo2", False)])
def test_only_filter_arm_prefilters_features(monkeypatch, arm_name, expected_prefilter):
    from mmf_tmb.proposed import pipeline

    data = make_dataset(widths={"embedding": 24})
    train = data.rows(role="development")
    seen = {}

    def fake_prefilter(x, y, blocks, k, *, cohort=None):
        seen["prefilter_called"] = True
        return np.arange(min(k, x.shape[1]))

    def fake_search(arm, x_full, dataset, y_log, tmb_high, cohort, cols, cfg, seed):
        seen["search_dim"] = len(cols)
        if arm.mask_search is None and arm.head_search is None:
            return np.ones(len(cols), dtype=bool), DEFAULT_HEAD, 0, []
        return np.ones(len(cols), dtype=bool), DEFAULT_HEAD, cfg.budget, []

    def fake_fit(x_train, y_train, x_predict, cfg, *, val=None, **kwargs):
        return [np.zeros(len(x)) for x in x_predict]

    monkeypatch.setattr(pipeline, "prefilter", fake_prefilter)
    monkeypatch.setattr(pipeline, "_search", fake_search)
    monkeypatch.setattr(pipeline, "fit_predict", fake_fit)
    monkeypatch.setattr(
        pipeline, "_training_oof_scores", lambda *args: np.asarray(data.tmb[train])
    )
    cfg = _small_config(prefilter_k=6)
    _, report, _ = fit_and_predict(
        ARMS[arm_name], data, train, {"test": train[:2]}, cfg, 17
    )

    assert ARMS[arm_name].prefilter is expected_prefilter
    assert seen.get("prefilter_called", False) is expected_prefilter
    assert seen["search_dim"] == (6 if expected_prefilter else data.X.shape[1])
    assert len(report.selected) == (6 if expected_prefilter else data.X.shape[1])


def test_phi_bounds_widened():
    default_u = encode(DEFAULT_HEAD, has_hovernet=True)
    assert default_u == pytest.approx((0.5, 0.2308, 0.3908, 0.7143, 0.5), abs=5e-4)
    decoded = decode(default_u, has_hovernet=True)
    assert decoded.hidden == DEFAULT_HEAD.hidden
    assert decoded.dropout == pytest.approx(DEFAULT_HEAD.dropout)
    assert decoded.lr == pytest.approx(DEFAULT_HEAD.lr)
    assert decoded.weight_decay == pytest.approx(DEFAULT_HEAD.weight_decay)
    assert decoded.alpha_hover == pytest.approx(DEFAULT_HEAD.alpha_hover)

    lo = decode(np.zeros(5), has_hovernet=True)
    hi = decode(np.ones(5), has_hovernet=True)
    assert (lo.hidden, lo.dropout, lo.lr, lo.weight_decay, lo.alpha_hover) == pytest.approx(
        (16, 0.05, 10**-4.5, 1e-7, 0.1)
    )
    assert (hi.hidden, hi.dropout, hi.lr, hi.weight_decay, hi.alpha_hover) == pytest.approx(
        (256, 0.70, 1e-2, 1.0, 10.0)
    )

