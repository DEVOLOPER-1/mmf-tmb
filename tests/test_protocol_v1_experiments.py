from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from mmf_tmb.nic.registry import BINARY, CONTINUOUS
from mmf_tmb.proposed.data import Dataset, block_layout
from mmf_tmb.proposed.experiment_matrix import experiment_matrix
from mmf_tmb.proposed.inner_cv import InnerCVObjective, band_hinge
from mmf_tmb.proposed.optimizer_adapter import OptimizerAdapter
from mmf_tmb.proposed.protocol_evaluation import (
    aggregate_fold_block_attributions,
    aggregate_outer_fold_predictions,
    evaluate_internal_external,
    evaluate_per_cohort_binary,
    patient_grouped_bootstrap_ci,
    permutation_block_attribution,
    protocol_sensitivity_slices,
)
from mmf_tmb.protocol import (
    BINARY_OPTIMIZER_KEYS,
    CONTINUOUS_OPTIMIZER_KEYS,
    MULTI_OBJECTIVE_BINARY_KEYS,
)


def _dataset(seed: int = 0, n_development: int = 90) -> Dataset:
    rng = np.random.default_rng(seed)
    n_external = 6
    names = ["uni", "conch_v1_5", "gigapath", "virchow2", "h0", "hovernet"]
    widths = dict.fromkeys(names, 8)
    blocks, block_names = block_layout(widths)
    n = n_development + n_external
    X = rng.normal(size=(n, sum(widths.values()))).astype(np.float32)
    tmb = np.exp(1.0 + X[:, 0] * 0.3 + rng.normal(size=n) * 0.1)
    role = np.asarray(["development"] * n_development + ["external_test"] * n_external)
    fold = np.concatenate([np.arange(n_development) % 5, np.full(n_external, -1)])
    cohort = np.asarray(
        ["TCGA-UCEC" if i % 2 else "TCGA-CESC" for i in range(n_development)]
        + ["CPTAC-UCEC"] * n_external
    )
    subtype = np.asarray(["POLE" if i % 4 == 0 else "MSI" for i in range(n_development)]
                         + ["POLE"] * n_external)
    return Dataset(
        patient_ids=np.asarray([f"patient-{i}" for i in range(n)]),
        X=X,
        tmb=tmb,
        role=role,
        fold=fold,
        blocks=blocks,
        block_names=block_names,
        cohort=cohort,
        subtype=subtype,
    )


class _OverBudgetOptimizer:
    def __init__(self, space, budget, seed=0, **params):
        self.space = space
        self.budget = budget

    def run(self, fitness, x0=None):
        x = np.asarray(x0).copy()
        for _ in range(self.budget + 4):
            fitness(x)
        return SimpleNamespace(best_x=x, best_fitness=0.0, n_evals=self.budget + 4, history=[])


def test_real_optimizer_registries_and_schedule_sizes():
    assert tuple(BINARY) == BINARY_OPTIMIZER_KEYS
    assert tuple(CONTINUOUS) == CONTINUOUS_OPTIMIZER_KEYS
    for key in BINARY_OPTIMIZER_KEYS:
        adapter = OptimizerAdapter(key, "binary", 24, 1, 21, registry=BINARY)
        assert adapter.optimizer_class is BINARY[key]
        result = OptimizerAdapter(key, "binary", 24, 2, 21, registry=BINARY).run(
            lambda x: float(np.mean(x))
        )
        assert result.n_evals <= 2
    for key in CONTINUOUS_OPTIMIZER_KEYS:
        adapter = OptimizerAdapter(key, "continuous", 9, 1, 21, registry=CONTINUOUS)
        assert adapter.optimizer_class is CONTINUOUS[key]
        result = OptimizerAdapter(key, "continuous", 9, 2, 21, registry=CONTINUOUS).run(
            lambda x: float(np.mean(x**2))
        )
        assert result.n_evals <= 2

    star = experiment_matrix()
    cartesian = experiment_matrix("cartesian")
    assert len(star) == 14 and sum(not row.anchor for row in star) == 13
    assert len(cartesian) == 41 and sum(not row.anchor for row in cartesian) == 40
    assert star[0].name == "M0"
    assert star[0].all_groups_active and star[0].default_mlp and star[0].log_alpha == 0.0
    assert {row.binary_key for row in star[1:11]} == set(BINARY_OPTIMIZER_KEYS)
    assert {row.continuous_key for row in star[1:11]} == {"pso"}
    assert {row.continuous_key for row in star[11:]} == {"gwo", "gsk", "agsk"}
    assert all(row.binary_key == "agsk" for row in star[11:])


def test_adapter_seed_and_hard_budget_with_standin():
    seen = []

    def fitness(x):
        seen.append(x.copy())
        return float(np.sum(x))

    a = OptimizerAdapter(
        "gwo", "binary", 4, 3, 17, registry={"gwo": _OverBudgetOptimizer}
    ).run(fitness, x0=np.ones(4))
    b = OptimizerAdapter(
        "gwo", "binary", 4, 3, 17, registry={"gwo": _OverBudgetOptimizer}
    )
    assert a.n_evals == 3
    assert len(seen) == 3
    assert a.best_x.tolist() == [1, 1, 1, 1]
    assert b.seed == OptimizerAdapter(
        "gwo", "binary", 4, 3, 17, registry={"gwo": _OverBudgetOptimizer}
    ).seed


def test_inner_budget_and_external_rows_are_excluded():
    data = _dataset()
    development = np.flatnonzero(data.role == "development")
    objective = InnerCVObjective(data, development, budget=6, seed=8)
    binary_registry = {"gwo": _OverBudgetOptimizer}
    continuous_registry = {"pso": _OverBudgetOptimizer}
    result = objective.optimize(
        "gwo", "pso", binary_registry=binary_registry,
        continuous_registry=continuous_registry,
    )
    assert result.evaluations == objective.candidate_evaluations == 6
    assert objective.inner_fit_count == 3 * 6
    assert not np.any(data.cohort[objective.train_indices] == "CPTAC-UCEC")
    with pytest.raises(ValueError, match="development rows only"):
        InnerCVObjective(data, np.arange(len(data.patient_ids)), budget=6)
    elf_only = InnerCVObjective(data, development, budget=6, modality_mode="elf_only")
    assert elf_only.dimension == 20 and elf_only.continuous_dimension == 8
    assert len(elf_only.feature_indices) == 40


def test_two_stage_promotes_top_candidates_without_spending_candidate_budget():
    data = _dataset()
    objective = InnerCVObjective(
        data,
        np.flatnonzero(data.role == "development"),
        budget=6,
        seed=3,
        fidelity_mode="two_stage",
    )
    result = objective.optimize(
        "gwo",
        "pso",
        binary_registry={"gwo": _OverBudgetOptimizer},
        continuous_registry={"pso": _OverBudgetOptimizer},
    )
    assert result.evaluations == objective.candidate_evaluations == 6
    assert len(objective._promoted) >= 1
    assert objective.inner_fit_count == 3 * len(objective._promoted)


def test_protocol_outer_fold_uses_only_iterated_development_rows():
    data = _dataset(n_development=100)
    rows = []
    for i in range(100):
        rows.append({
            "patient_id": data.patient_ids[i],
            "cohort": data.cohort[i],
            "tmb": data.tmb[i],
            "tmb_high": data.tmb[i] >= 10,
            "tmb_estimator": "PanCanAtlas",
            "subtype": data.subtype[i],
            "n_slides": 1,
            "track": "D",
            "split": "development",
            "fold": int(data.fold[i]),
            "role": "development",
        })
    for i in range(100, len(data.patient_ids)):
        rows.append({
            "patient_id": data.patient_ids[i],
            "cohort": "CPTAC-UCEC",
            "tmb": data.tmb[i],
            "tmb_high": data.tmb[i] >= 10,
            "tmb_estimator": "CPTAC recount",
            "subtype": "POLE",
            "n_slides": 1,
            "track": "D",
            "split": "external_test",
            "fold": -1,
            "role": "external_test",
        })
    split_table = pl.DataFrame(rows)
    objective = InnerCVObjective.from_protocol(data, split_table, 0, budget=6, seed=2)
    assert len(objective.train_indices) == 80
    assert not set(data.patient_ids[objective.train_indices]) & set(
        data.patient_ids[data.fold == 0]
    )
    assert not np.any(data.cohort[objective.train_indices] == "CPTAC-UCEC")


def test_band_hinge_and_deterministic_pareto_selection():
    for size, accepted in ((24, (4, 12)), (20, (3, 10))):
        for count in accepted:
            mask = np.zeros(size, dtype=bool)
            mask[:count] = True
            assert band_hinge(mask) == 0.0
        assert band_hinge(np.ones(size, dtype=bool)) > 0
        assert band_hinge(np.zeros(size, dtype=bool)) > 0
    objectives = np.asarray([
        [0.20, 0.25],
        [0.15, 0.45],
        [0.10, 0.60],
        [0.30, 0.10],
    ])
    front = np.arange(len(objectives))
    for key in MULTI_OBJECTIVE_BINARY_KEYS:
        objective = InnerCVObjective(_dataset(), np.arange(90), budget=1)
        objective._active_binary_key = key
        assert objective._multi_objective
        selected = InnerCVObjective._select_pareto(objectives, front)
        assert selected == InnerCVObjective._select_pareto(objectives, front)
        assert selected in {0, 1}


def test_patient_bootstrap_slices_and_per_cohort_guards():
    frame = pl.DataFrame({
        "patient_id": [f"p{i}" for i in range(12)],
        "y_true": [float(i + 1) for i in range(12)],
        "y_score": [float(i + 1.2) for i in range(12)],
        "cohort": ["TCGA-UCEC"] * 4 + ["CPTAC-UCEC"] * 4 + ["TCGA-OV"] * 4,
        "tmb_estimator": ["GDC recount"] * 12,
    })
    first = patient_grouped_bootstrap_ci(frame, n_bootstrap=50, seed=7)
    assert first == patient_grouped_bootstrap_ci(frame, n_bootstrap=50, seed=7)
    assert "MAE" in first and first["MAE"][0] <= first["MAE"][1]
    with pytest.raises(ValueError, match="train-only"):
        evaluate_per_cohort_binary(frame, n_bootstrap=50)
    slices = protocol_sensitivity_slices(frame, n_bootstrap=50, seed=2)
    assert "unmasked_TCGA-UCEC_vs_CPTAC-UCEC" in slices
    assert "annotated_only_TCGA-UCEC_TCGA-CESC_TCGA-OV" in slices
    assert slices["by_tmb_estimator"]["GDC recount"]["metadata"] == {
        "subset_note": "38-patient GDC recount subset",
        "territory_assumption_mb": 30,
    }
    comparison = evaluate_internal_external(frame, n_bootstrap=50)
    assert "generalization_gap_external_minus_internal" in comparison


def test_six_block_permutation_attribution_shares_sum_to_one():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(40, 12))
    y = X[:, 0] * 2.0
    blocks = [slice(i * 2, (i + 1) * 2) for i in range(6)]
    names = ["uni", "conch_v1_5", "gigapath", "virchow2", "h0", "hovernet"]
    def predict(values):
        return values[:, 0] * 2.0
    fold_a = permutation_block_attribution(
        predict, X, y, blocks, names, fold="fold_0", seed=3, n_repeats=3
    )
    fold_b = permutation_block_attribution(
        predict, X, y, blocks, names, fold="fold_1", seed=4, n_repeats=3
    )
    pooled = aggregate_fold_block_attributions([fold_a, fold_b], names)
    for _, part in pooled.group_by("fold"):
        assert np.isclose(part["normalized_share"].sum(), 1.0, atol=1e-6)
    assert set(pooled["block"].to_list()) == set(names)


def test_outer_fold_predictions_use_median_and_three_of_five_votes():
    rows = []
    for fold, score in enumerate((9.0, 11.0, 12.0, 8.0, 13.0)):
        rows.append({
            "patient_id": "p1",
            "y_true": 10.0,
            "y_score": score,
            "cohort": "CPTAC-UCEC",
            "fold": fold,
        })
    aggregated = aggregate_outer_fold_predictions(pl.DataFrame(rows))
    assert aggregated["y_score"][0] == 11.0
    assert aggregated["tmb_high_vote"][0] == 1
    assert aggregated["n_outer_predictions"][0] == 5
