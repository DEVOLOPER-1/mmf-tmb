"""Fold-isolated feature partitioning and block-gating tests."""
from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from mmf_tmb.proposed.grouping import (
    BLOCK_NAMES,
    LOG_ALPHA_BOUND,
    GroupPartitioner,
    PostMaskBlockNormalizer,
    fit_block_scalers,
    log_alpha_prior_penalty,
)
from mmf_tmb.proposed.precomputed import (
    ELF_BACKBONE_DIMS,
    ELF_BACKBONE_ORDER,
    HOVERNET_GROUPS,
)


def random_matrix(width: int, rows: int = 18, seed: int = 21) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(rows, width)).astype(np.float32)


def test_group_layout_has_exact_disjoint_coverage_and_dimensions():
    train = random_matrix(6164)
    layout = GroupPartitioner().fit(train)
    flattened = [coordinate for group in layout.groups for coordinate in group]
    assert layout.n_groups == 24
    assert sorted(flattened) == list(range(6164))
    assert len(flattened) == len(set(flattened))
    assert layout.group_blocks[:20] == tuple(
        name for name in ELF_BACKBONE_ORDER for _ in range(4)
    )
    expected_band_widths = [256, 192, 384, 320, 384]
    for block_index, backbone in enumerate(ELF_BACKBONE_ORDER):
        sizes = [len(layout.groups[block_index * 4 + band]) for band in range(4)]
        assert sizes == [expected_band_widths[block_index]] * 4
        assert layout.block_slices[backbone].stop - layout.block_slices[backbone].start == (
            ELF_BACKBONE_DIMS[backbone]
        )
    assert [len(group) for group in layout.groups[-4:]] == [8, 4, 3, 5]
    assert layout.group_names[-4:] == tuple(HOVERNET_GROUPS)
    hover_start = layout.block_slices["hovernet"].start
    for group, local_indices in zip(layout.groups[-4:], HOVERNET_GROUPS.values(), strict=True):
        assert group == tuple(hover_start + index for index in local_indices)
    assert (*ELF_BACKBONE_ORDER, "hovernet") == BLOCK_NAMES


def test_elf_only_layout_has_twenty_groups():
    layout = GroupPartitioner(elf_repr="features", modality_mode="elf_only").fit(
        random_matrix(3840)
    )
    assert layout.n_groups == 20
    assert layout.feature_count == 3840
    assert "hovernet" not in layout.block_slices
    assert all(len(group) == 192 for group in layout.groups)


def test_zero_variance_backbones_fall_back_to_coordinate_order():
    layout = GroupPartitioner().fit(np.ones((3, 6164), dtype=np.float32))
    for backbone_index, backbone in enumerate(ELF_BACKBONE_ORDER):
        block_start = layout.block_slices[backbone].start
        width = ELF_BACKBONE_DIMS[backbone]
        band_width = width // 4
        for band in range(4):
            expected = tuple(range(
                block_start + band * band_width,
                block_start + (band + 1) * band_width,
            ))
            assert layout.groups[backbone_index * 4 + band] == expected


def test_group_ordering_and_scalers_use_training_rows_only():
    train = random_matrix(6164, rows=12)
    validation = random_matrix(6164, rows=4, seed=22)
    test = random_matrix(6164, rows=3, seed=23)
    full_table = np.vstack([train, validation, test])
    train_rows = np.arange(train.shape[0])
    first_layout = GroupPartitioner().fit(full_table[train_rows])
    first_scalers = fit_block_scalers(full_table[train_rows])
    poisoned = full_table.copy()
    poisoned[train.shape[0]:] = 1e9
    second_layout = GroupPartitioner().fit(poisoned[train_rows])
    second_scalers = fit_block_scalers(poisoned[train_rows])
    assert first_layout.groups == second_layout.groups
    assert np.array_equal(first_scalers.mean, second_scalers.mean)
    assert np.array_equal(first_scalers.std, second_scalers.std)

    constant_train = train.copy()
    constant_train[:, 0] = 4.0
    scalers = fit_block_scalers(constant_train)
    assert scalers.std[0] == 1.0
    assert np.isfinite(scalers.transform(constant_train)).all()


def test_post_mask_fold_rms_equalizes_active_blocks_and_zeros_masked_block():
    raw_train = random_matrix(6164, rows=32, seed=32)
    scaler = fit_block_scalers(raw_train)
    train = scaler.transform(raw_train)
    layout = GroupPartitioner().fit(train)
    gates = np.ones(layout.n_groups, dtype=np.float64)
    giga_group = next(
        index for index, name in enumerate(layout.group_names) if name == "gigapath_band_0"
    )
    for index, block in enumerate(layout.group_blocks):
        if block == "gigapath" and index != giga_group:
            gates[index] = 0.0
        if block == "hovernet" and layout.group_names[index] == "hv_cell_proportions":
            gates[index] = 0.0
        if block == "conch_v1_5":
            gates[index] = 0.0
    normalizer = PostMaskBlockNormalizer(layout, norm_mode="fold_rms").fit(
        train, gates, np.zeros(5)
    )
    transformed = normalizer.transform(train)
    assert np.isfinite(transformed).all()
    for name, block in layout.block_slices.items():
        if name == "conch_v1_5":
            assert np.array_equal(transformed[:, block], np.zeros_like(transformed[:, block]))
            continue
        mean_squared_norm = np.mean(np.sum(transformed[:, block] ** 2, axis=1))
        assert mean_squared_norm == pytest.approx(1.0, abs=1e-6)
    assert sum(gates[i] > 0 for i, block in enumerate(layout.group_blocks)
               if block == "gigapath") == 1
    assert sum(gates[i] > 0 for i, block in enumerate(layout.group_blocks)
               if block == "hovernet") == 3


def test_row_l2_mode_and_free_log_weight_bounds():
    train = random_matrix(3840, rows=10)
    layout = GroupPartitioner("features", "elf_only").fit(train)
    gates = np.ones(layout.n_groups)
    normalizer = PostMaskBlockNormalizer(layout, norm_mode="row_l2").fit(
        train, gates, [LOG_ALPHA_BOUND, -LOG_ALPHA_BOUND, 0.0, 0.0, 0.0]
    )
    transformed = normalizer.transform(train)
    weights = dict(zip(BLOCK_NAMES, normalizer.log_alphas_, strict=True))
    for name, block in layout.block_slices.items():
        assert np.allclose(
            np.linalg.norm(transformed[:, block], axis=1), math.exp(weights[name])
        )
    assert normalizer.log_alphas_[BLOCK_NAMES.index("uni")] == 0.0

    with pytest.raises(ValueError, match="within"):
        PostMaskBlockNormalizer(layout).fit(train, gates, [LOG_ALPHA_BOUND + 1e-4] * 5)
    with pytest.raises(ValueError, match="anchor"):
        PostMaskBlockNormalizer(layout).fit(
            train, gates, [0.1, 0.0, 0.0, 0.0, 0.0, 0.0]
        )


def test_gates_validation_prior_penalty_and_immutable_layout():
    layout = GroupPartitioner("features", "elf_only").fit(random_matrix(3840, rows=5))
    assert layout.n_groups == 20
    with pytest.raises(FrozenInstanceError):
        layout.feature_count = 1
    with pytest.raises(ValueError, match="group gates"):
        PostMaskBlockNormalizer(layout).fit(random_matrix(3840, rows=5), [1.0])
    continuous_gates = np.full(layout.n_groups, 0.5)
    transformed = PostMaskBlockNormalizer(layout).fit_transform(
        random_matrix(3840, rows=5), continuous_gates
    )
    assert np.isfinite(transformed).all()

    boundary = np.full(5, math.log(2.0))
    expected = 0.001 * 5 * math.log(2.0) ** 2
    assert log_alpha_prior_penalty(boundary) == pytest.approx(0.002402, abs=1e-6)
    assert log_alpha_prior_penalty(-boundary) == pytest.approx(expected, abs=1e-12)
    assert log_alpha_prior_penalty(boundary) == pytest.approx(expected, abs=1e-12)
