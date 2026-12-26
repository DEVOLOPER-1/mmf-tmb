"""Fold-isolated inner search objective for Protocol v1 experiments."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl

from mmf_tmb.nic.pareto import non_dominated_sort
from mmf_tmb.proposed.data import EPS_LOG, Dataset
from mmf_tmb.proposed.grouping import (
    GroupLayout,
    GroupPartitioner,
    PostMaskBlockNormalizer,
    fit_block_scalers,
    log_alpha_prior_penalty,
)
from mmf_tmb.proposed.optimizer_adapter import OptimizerAdapter
from mmf_tmb.proposed.precomputed import ELF_BACKBONE_DIMS, HOVERNET_GROUPS
from mmf_tmb.protocol import (
    BINARY_OPTIMIZER_KEYS,
    CONTINUOUS_OPTIMIZER_KEYS,
    MULTI_OBJECTIVE_BINARY_KEYS,
    TMB_HIGH_CUTOFF,
    TRAIN_ONLY_COHORTS,
    iter_development_folds,
)

_BLOCKS = ("uni", "conch_v1_5", "gigapath", "virchow2", "h0", "hovernet")
_HIDDEN = (32, 64, 96, 128)
_LOG_ALPHA_BOUND = math.log(2.0)


def band_hinge(mask: np.ndarray) -> float:
    """Cardinality hinge outside the preferred 15%-50% active-group interval."""
    fraction = float(np.asarray(mask, dtype=bool).mean())
    distance = max(0.15 - fraction, 0.0, fraction - 0.50)
    return 0.01 * distance**2


def _fallback_layout(data: Dataset, mode: str, elf_repr: str) -> GroupLayout:
    """Four contiguous subgroups per feature block for small offline fixtures."""
    groups: list[tuple[int, ...]] = []
    names: list[str] = []
    blocks: list[str] = []
    for sl, block_name in zip(data.blocks, data.block_names, strict=True):
        canonical = {
            "conch": "conch_v1_5",
            "conch_v1_5": "conch_v1_5",
        }.get(block_name, block_name)
        if canonical not in _BLOCKS or (mode == "elf_only" and canonical == "hovernet"):
            continue
        indices = np.arange(sl.start, sl.stop)
        for i, part in enumerate(np.array_split(indices, 4)):
            if part.size:
                groups.append(tuple(int(index) for index in part))
                names.append(f"{canonical}_band_{i}")
                blocks.append(canonical)
    return GroupLayout(
        groups=tuple(groups),
        group_names=tuple(names),
        group_blocks=tuple(blocks),
        block_ranges=tuple(
            ("conch_v1_5" if name == "conch" else name, sl.start, sl.stop)
            for sl, name in zip(data.blocks, data.block_names, strict=True)
            if name in _BLOCKS or name == "conch"
        ),
        feature_count=data.X.shape[1],
        elf_repr=elf_repr,
        modality_mode=mode,
    )


def _fit_layout(
    data: Dataset, x_train: np.ndarray, modality_mode: str, elf_repr: str
) -> tuple[GroupLayout, Any, np.ndarray]:
    partitioner = GroupPartitioner(elf_repr=elf_repr, modality_mode=modality_mode)
    try:
        layout = partitioner.fit(x_train)
        scalers = partitioner.fit_block_scalers(x_train)
    except ValueError:
        from mmf_tmb.proposed.precomputed import ELF_SHARED_FEATURE_WIDTH

        expected_width = (
            5 * ELF_SHARED_FEATURE_WIDTH
            if elf_repr == "features"
            else sum(ELF_BACKBONE_DIMS.values())
        )
        if modality_mode != "elf_only":
            expected_width += sum(len(indices) for indices in HOVERNET_GROUPS.values())
        if x_train.shape[1] == expected_width:
            raise
        layout = _fallback_layout(data, modality_mode, elf_repr)
        scalers = fit_block_scalers(x_train)
    return layout, scalers, scalers.transform(x_train)


def _groups_for_layout(layout: GroupLayout, data: Dataset) -> tuple[tuple[int, ...], ...]:
    # GroupPartitioner is fit on the complete native feature axis. Small fixtures use the
    # equivalent local four-band layout above.
    return layout.groups


def _strata(cohort: np.ndarray, high: np.ndarray, subtype: np.ndarray) -> np.ndarray:
    labels = np.asarray(
        [f"{c}\x1f{int(h)}\x1f{s}" for c, h, s in zip(cohort, high, subtype, strict=True)],
        dtype=str,
    )
    # Rare strata fall back first to cohort/high; this retains POLE balance where possible.
    unique, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    rare = counts[inverse] < 3
    labels[rare] = np.asarray(
        [f"{cohort[i]}\x1f{int(high[i])}" for i in np.flatnonzero(rare)], dtype=str
    )
    return labels


def _stratified_group_splits(
    strata: np.ndarray, groups: np.ndarray, seed: int, n_splits: int = 3
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Greedy deterministic group-stratified split without an sklearn dependency."""
    labels = np.asarray(strata, dtype=str)
    group_values = np.asarray(groups, dtype=str)
    unique_groups = np.unique(group_values)
    rng = np.random.default_rng(seed)
    group_rows = {group: np.flatnonzero(group_values == group) for group in unique_groups}
    classes = np.unique(labels)
    class_index = {name: index for index, name in enumerate(classes)}
    counts = {
        group: np.bincount(
            [class_index[labels[row]] for row in rows], minlength=len(classes)
        )
        for group, rows in group_rows.items()
    }
    rarity = {
        group: float(np.sum(counts[group] / np.maximum(1, np.sum(list(counts.values()), axis=0))))
        for group in unique_groups
    }
    tie_order = {group: rank for rank, group in enumerate(rng.permutation(unique_groups))}
    ordered = sorted(unique_groups, key=lambda group: (-rarity[group], tie_order[group]))
    fold_class = np.zeros((n_splits, len(classes)), dtype=float)
    fold_sizes = np.zeros(n_splits, dtype=float)
    assignments: list[list[str]] = [[] for _ in range(n_splits)]
    for group in ordered:
        scores = []
        for fold in range(n_splits):
            proposed = fold_class[fold] + counts[group]
            class_cost = np.sum((proposed - fold_class.sum(axis=0) / n_splits) ** 2)
            size_cost = (fold_sizes[fold] + len(group_rows[group])) ** 2
            scores.append((class_cost + size_cost / max(1, len(labels)), fold_sizes[fold], fold))
        chosen = min(scores)[2]
        assignments[chosen].append(group)
        fold_class[chosen] += counts[group]
        fold_sizes[chosen] += len(group_rows[group])
    all_rows = np.arange(len(labels))
    splits = []
    for assigned in assignments:
        valid = np.flatnonzero(np.isin(group_values, assigned))
        train = np.setdiff1d(all_rows, valid, assume_unique=True)
        splits.append((train, valid))
    return splits


def _numpy_mlp_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    *,
    hidden: int,
    dropout: float,
    weight_decay: float,
    learning_rate: float,
    seed: int,
    epochs: int = 60,
) -> np.ndarray:
    """Small deterministic CPU-only one-hidden-layer regressor."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    xv = np.asarray(x_valid, dtype=np.float64)
    w1 = rng.normal(0.0, 1.0 / math.sqrt(max(1, x.shape[1])), (x.shape[1], hidden))
    b1 = np.zeros(hidden)
    w2 = rng.normal(0.0, 1.0 / math.sqrt(hidden), hidden)
    b2 = 0.0
    for _ in range(epochs):
        h = np.tanh(x @ w1 + b1)
        if dropout > 0:
            keep = rng.random(h.shape) >= dropout
            h_train = h * keep / (1.0 - dropout)
        else:
            keep = None
            h_train = h
        pred = h_train @ w2 + b2
        error = pred - y
        grad = np.clip(error, -1.0, 1.0) / max(1, len(y))
        gw2 = h_train.T @ grad + weight_decay * w2
        gb2 = float(grad.sum())
        gh = grad[:, None] * w2[None, :]
        if keep is not None:
            gh *= keep / (1.0 - dropout)
        gz = gh * (1.0 - h * h)
        gw1 = x.T @ gz + weight_decay * w1
        gb1 = gz.sum(axis=0)
        w1 -= learning_rate * gw1
        b1 -= learning_rate * gb1
        w2 -= learning_rate * gw2
        b2 -= learning_rate * gb2
    return np.tanh(xv @ w1 + b1) @ w2 + b2


@dataclass(frozen=True)
class InnerSearchResult:
    mask: np.ndarray
    continuous: np.ndarray
    objective: float | tuple[float, float]
    evaluations: int
    inner_fits: int
    pareto_front: np.ndarray
    modality_mode: str


class InnerCVObjective:
    """Evaluate masks and MLP settings using development-only grouped inner folds."""

    def __init__(
        self,
        data: Dataset,
        train_indices: np.ndarray,
        *,
        budget: int = 300,
        seed: int = 0,
        modality_mode: str = "fusion",
        fidelity_mode: str = "mlp",
        lambda_s: float = 0.003,
        target_transform: str = "log10",
        n_splits: int = 3,
        subtype: np.ndarray | None = None,
        elf_repr: str = "features_dim",
        inner_seeds: Sequence[int] | None = None,
    ):
        if modality_mode not in {"fusion", "elf_only"}:
            raise ValueError("modality_mode must be 'fusion' or 'elf_only'")
        if fidelity_mode not in {"mlp", "two_stage"}:
            raise ValueError("fidelity_mode must be 'mlp' or 'two_stage'")
        if not 0.002 <= lambda_s <= 0.005:
            raise ValueError("lambda_s must be within [0.002, 0.005]")
        if budget < 1 or n_splits != 3:
            raise ValueError("budget must be positive and n_splits must be 3")
        indices = np.asarray(train_indices, dtype=int)
        if np.any(indices < 0) or np.any(indices >= len(data.patient_ids)):
            raise ValueError("train_indices contain out-of-range rows")
        if np.any(data.role[indices] != "development"):
            raise ValueError("inner optimization accepts development rows only")
        if np.any(data.cohort[indices] == "CPTAC-UCEC"):
            raise ValueError("CPTAC-UCEC external-test rows cannot enter inner optimization")
        self.data = data
        self.train_indices = indices
        self.budget = budget
        self.seed = seed
        self.modality_mode = modality_mode
        self.fidelity_mode = fidelity_mode
        self.elf_repr = elf_repr
        if inner_seeds is not None and len(inner_seeds) != n_splits:
            raise ValueError(f"inner_seeds must contain exactly {n_splits} values")
        self.inner_seeds = tuple(
            int(value) for value in (inner_seeds or [seed + i for i in range(n_splits)])
        )
        self.lambda_s = float(lambda_s)
        self.target_transform = target_transform
        self.subtype = subtype
        self._configure_feature_view()
        self.groups: tuple[tuple[int, ...], ...] = ()
        self.folds: list[tuple[np.ndarray, np.ndarray, GroupLayout, np.ndarray]] = []
        self.candidate_evaluations = 0
        self.inner_fit_count = 0
        self._screened: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
        self._observed: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._promoted: set[tuple[bytes, bytes]] = set()
        self._prepare_folds()

    @classmethod
    def from_protocol(
        cls,
        data: Dataset,
        split_table: pl.DataFrame,
        outer_fold: int,
        **kwargs,
    ) -> InnerCVObjective:
        """Create an outer-fold training objective from iter_development_folds output only."""
        fold_frames = list(iter_development_folds(split_table, "D"))
        if outer_fold not in range(5) or len(fold_frames) != 5:
            raise ValueError("Track D must yield all five development folds")
        held_out = set(
            fold_frames[outer_fold].get_column("patient_id").cast(pl.Utf8).to_list()
        )
        permitted = set().union(
            *(
                set(frame.get_column("patient_id").cast(pl.Utf8).to_list())
                for fold, frame in enumerate(fold_frames)
                if fold != outer_fold
            )
        )
        if held_out & permitted:
            raise ValueError("outer train and validation patients overlap")
        indices = np.flatnonzero(
            np.isin(data.patient_ids.astype(str), list(permitted))
            & (data.role == "development")
        )
        if len(indices) != len(permitted):
            raise ValueError("development fold rows do not map one-to-one to Dataset patients")
        return cls(data, indices, **kwargs)

    @property
    def dimension(self) -> int:
        return 20 if self.modality_mode == "elf_only" else 24

    @property
    def continuous_dimension(self) -> int:
        return 8 if self.modality_mode == "elf_only" else 9

    def _target(self, tmb: np.ndarray) -> np.ndarray:
        if self.target_transform == "log10":
            return np.log10(np.maximum(np.asarray(tmb, dtype=float), 0.0) + EPS_LOG)
        if self.target_transform == "log1p":
            return np.log1p(np.maximum(np.asarray(tmb, dtype=float), 0.0))
        raise ValueError("target_transform must be 'log10' or 'log1p'")

    def _configure_feature_view(self) -> None:
        indices: list[int] = []
        blocks: list[slice] = []
        names: list[str] = []
        offset = 0
        for block, name in zip(self.data.blocks, self.data.block_names, strict=True):
            if self.modality_mode == "elf_only" and name == "hovernet":
                continue
            width = block.stop - block.start
            indices.extend(range(block.start, block.stop))
            blocks.append(slice(offset, offset + width))
            names.append("conch_v1_5" if name == "conch" else name)
            offset += width
        self.feature_indices = np.asarray(indices, dtype=int)
        self._layout_data = SimpleNamespace(
            X=self.data.X[:, self.feature_indices],
            blocks=blocks,
            block_names=names,
        )

    def _prepare_folds(self) -> None:
        idx = self.train_indices
        cohort = self.data.cohort[idx].astype(str)
        tmb = self.data.tmb[idx]
        high = tmb >= TMB_HIGH_CUTOFF
        subtype = self.subtype if self.subtype is not None else self.data.subtype
        if subtype is None:
            subtype_values = np.full(len(idx), "UNKNOWN")
        elif len(subtype) == len(self.data.patient_ids):
            subtype_values = np.asarray(subtype)[idx].astype(str)
        elif len(subtype) == len(idx):
            subtype_values = np.asarray(subtype).astype(str)
        else:
            raise ValueError("subtype must align with the full Dataset or train_indices")
        strata = _strata(cohort, high, subtype_values)
        groups = self.data.patient_ids[idx].astype(str)
        x_all = self.data.X[idx][:, self.feature_indices]
        self.folds = []
        for train_local, valid_local in _stratified_group_splits(
            strata, groups, self.inner_seeds[0]
        ):
            x_train = x_all[train_local]
            layout, scalers, x_scaled = _fit_layout(
                self._layout_data, x_train, self.modality_mode, self.elf_repr
            )
            x_valid = scalers.transform(x_all[valid_local])
            self.folds.append(
                (x_scaled, x_valid, layout, np.concatenate([train_local, valid_local]))
            )
        self.groups = _groups_for_layout(self.folds[0][2], self.data)
        if len(self.groups) != self.dimension:
            raise ValueError(
                f"expected {self.dimension} feature groups, received {len(self.groups)}"
            )

    def _decode(self, vector: np.ndarray) -> tuple[float, float, float, int, np.ndarray]:
        values = np.clip(np.asarray(vector, dtype=float), 0.0, 1.0)
        if values.shape != (self.continuous_dimension,):
            raise ValueError(f"continuous vector must have dimension {self.continuous_dimension}")
        wd = 10.0 ** (-3.0 + values[0] * 2.5)
        dropout = 0.2 + values[1] * 0.3
        lr = 10.0 ** (-4.0 + values[2] * 1.5)
        hidden = _HIDDEN[min(int(values[3] * len(_HIDDEN)), len(_HIDDEN) - 1)]
        free = -_LOG_ALPHA_BOUND + 2.0 * _LOG_ALPHA_BOUND * values[4:]
        return wd, dropout, lr, hidden, free

    def anchor_vector(self) -> np.ndarray:
        """Encoded regularized MLP defaults and zero free block weights."""
        vector = np.full(self.continuous_dimension, 0.5, dtype=float)
        vector[0] = (-2.0 + 3.0) / 2.5
        vector[1] = 0.0
        vector[2] = (-3.52287874528 + 4.0) / 1.5
        vector[3] = 1.0 / 4.0 + 1e-9
        vector[4:] = 0.5
        return np.clip(vector, 0.0, 1.0)

    def anchor_mask(self) -> np.ndarray:
        return np.ones(self.dimension, dtype=bool)

    def _repair_mask(self, mask: np.ndarray) -> np.ndarray:
        values = np.asarray(mask, dtype=bool).copy()
        if values.shape != (self.dimension,):
            raise ValueError(f"binary mask must have dimension {self.dimension}")
        if values.any():
            return values
        # Correlation is measured only on inner-training rows from the first split.
        train_scaled, _, _, local = self.folds[0]
        x = train_scaled
        y_all = self._target(self.data.tmb[self.train_indices])
        y = y_all[local[: len(x)]]
        scores = []
        for group in self.groups:
            signal = x[:, list(group)].mean(axis=1)
            if len(signal) < 2 or np.std(signal) == 0 or np.std(y) == 0:
                scores.append(0.0)
            else:
                scores.append(abs(float(np.corrcoef(signal, y)[0, 1])))
        values[int(np.argmax(scores))] = True
        return values

    def _transformed_pair(
        self,
        x_train: np.ndarray,
        x_valid: np.ndarray,
        layout: GroupLayout,
        mask: np.ndarray,
        free: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        weights = np.zeros(5, dtype=float)
        weights[: min(len(free), 5)] = free[:5]
        normalizer = PostMaskBlockNormalizer(
            layout, norm_mode="fold_rms", anchor_block="uni"
        ).fit(x_train, mask.astype(float), weights)
        return normalizer.transform(x_train), normalizer.transform(x_valid)

    @staticmethod
    def _weighted_mae(y: np.ndarray, pred: np.ndarray, cohort: np.ndarray) -> float:
        errors: list[float] = []
        weights: list[float] = []
        for name in np.unique(cohort):
            selected = cohort == name
            weight = 0.5 if name in TRAIN_ONLY_COHORTS else 1.0
            errors.append(float(np.mean(np.abs(y[selected] - pred[selected]))))
            weights.append(weight)
        return float(np.average(errors, weights=weights))

    def _ridge_score(self, mask: np.ndarray, vector: np.ndarray) -> float:
        wd, _, _, _, free = self._decode(vector)
        maes = []
        for x_train, x_valid, layout, local in self.folds:
            local_train = len(x_train)
            valid_local = local[local_train:]
            y_all = self._target(self.data.tmb[self.train_indices])
            y_train = y_all[local[:local_train]]
            y_valid = y_all[valid_local]
            xtr, xva = self._transformed_pair(x_train, x_valid, layout, mask, free)
            gram = xtr.T @ xtr + wd * np.eye(xtr.shape[1])
            coef = np.linalg.solve(gram, xtr.T @ y_train)
            pred = xva @ coef
            cohorts = self.data.cohort[self.train_indices][valid_local]
            maes.append(self._weighted_mae(y_valid, pred, cohorts))
        return float(np.mean(maes) + 0.5 * np.std(maes))

    def _mlp_score(self, mask: np.ndarray, vector: np.ndarray) -> tuple[float, float, float]:
        wd, dropout, lr, hidden, free = self._decode(vector)
        maes = []
        y_all = self._target(self.data.tmb[self.train_indices])
        for i, (x_train, x_valid, layout, local) in enumerate(self.folds):
            train_size = len(x_train)
            valid_local = local[train_size:]
            y_train = y_all[local[:train_size]]
            y_valid = y_all[valid_local]
            xtr, xva = self._transformed_pair(x_train, x_valid, layout, mask, free)
            pred = _numpy_mlp_predict(
                xtr,
                y_train,
                xva,
                hidden=hidden,
                dropout=dropout,
                weight_decay=wd,
                learning_rate=lr,
                seed=self.inner_seeds[i],
            )
            cohorts = self.data.cohort[self.train_indices][valid_local]
            maes.append(self._weighted_mae(y_valid, pred, cohorts))
            self.inner_fit_count += 1
        weighted = np.asarray(maes, dtype=float)
        mean = float(weighted.mean())
        std = float(weighted.std())
        prior_vals = np.zeros(5, dtype=float)
        prior_vals[: min(len(free), 5)] = free[:5]
        prior = log_alpha_prior_penalty(prior_vals, coeff=0.001)
        return mean, std, prior

    def evaluate_candidate(
        self, mask: np.ndarray, vector: np.ndarray, *, promote: bool = False
    ) -> float | tuple[float, float]:
        if self.candidate_evaluations >= self.budget and not promote:
            raise RuntimeError("inner candidate evaluation budget exhausted")
        repaired = self._repair_mask(mask)
        self.candidate_evaluations += int(not promote)
        wd, dropout, lr, hidden, free = self._decode(vector)
        del wd, dropout, lr, hidden
        if self.fidelity_mode == "two_stage" and not promote:
            error = self._ridge_score(repaired, vector)
            prior_values = np.zeros(5)
            prior_values[: min(5, len(free))] = free[:5]
            prior = log_alpha_prior_penalty(prior_values)
            objective = (
                (error + prior, float(repaired.mean()))
                if self._multi_objective
                else error + prior + self.lambda_s * float(repaired.mean()) + band_hinge(repaired)
            )
            self._screened.append(
                (float(error), repaired.copy(), np.asarray(vector).copy(),
                 np.asarray(objective).reshape(-1))
            )
        else:
            mean, std, prior = self._mlp_score(repaired, vector)
            error = mean + 0.5 * std
            objective = (
                (error + prior, float(repaired.mean()))
                if self._multi_objective
                else error + prior + self.lambda_s * float(repaired.mean()) + band_hinge(repaired)
            )
        obj_array = np.asarray(objective, dtype=float).reshape(-1)
        if promote:
            candidate_key = (np.packbits(repaired).tobytes(), np.asarray(vector).tobytes())
            self._promoted.add(candidate_key)
            for i, (known_mask, known_vector, _) in enumerate(self._observed):
                if np.array_equal(known_mask, repaired) and np.array_equal(known_vector, vector):
                    self._observed[i] = (known_mask, known_vector, obj_array.copy())
        else:
            self._observed.append((repaired.copy(), np.asarray(vector).copy(), obj_array.copy()))
        return objective

    @property
    def _multi_objective(self) -> bool:
        return getattr(self, "_active_binary_key", None) in MULTI_OBJECTIVE_BINARY_KEYS

    def optimize(
        self,
        binary_key: str = "agsk",
        continuous_key: str = "pso",
        *,
        binary_registry: dict[str, type] | None = None,
        continuous_registry: dict[str, type] | None = None,
    ) -> InnerSearchResult:
        if binary_key not in BINARY_OPTIMIZER_KEYS or continuous_key not in CONTINUOUS_OPTIMIZER_KEYS:
            raise ValueError("optimizer keys do not match the Protocol v1 registries")
        self._active_binary_key = binary_key
        current_mask, current_vector = self.anchor_mask(), self.anchor_vector()
        self._observed.clear()
        cycle_budgets = [self.budget // 4 + (i < self.budget % 4) for i in range(4)]
        seeds = np.random.SeedSequence(self.seed).spawn(4)
        for stage in range(4):
            if self.candidate_evaluations >= self.budget:
                break
            allowance = min(cycle_budgets[stage], self.budget - self.candidate_evaluations)
            if allowance < 1:
                continue
            if stage % 2 == 0:
                adapter = OptimizerAdapter(
                    binary_key, "binary", self.dimension, allowance,
                    int(seeds[stage].generate_state(1)[0]), registry=binary_registry,
                    params={"min_features": 1},
                )
                frozen_vector = current_vector.copy()
                result = adapter.run(
                    lambda mask, phi=frozen_vector: self.evaluate_candidate(mask, phi),
                    x0=current_mask,
                )
                current_mask = self._repair_mask(result.best_x)
            else:
                adapter = OptimizerAdapter(
                    continuous_key, "continuous", self.continuous_dimension, allowance,
                    int(seeds[stage].generate_state(1)[0]), registry=continuous_registry,
                )
                frozen_mask = current_mask.copy()
                result = adapter.run(
                    lambda vector, mask=frozen_mask: self.evaluate_candidate(mask, vector),
                    x0=current_vector,
                )
                current_vector = np.clip(result.best_x, 0.0, 1.0)

        if self.fidelity_mode == "two_stage" and self._screened:
            count = max(1, math.ceil(0.20 * len(self._screened)))
            for _, mask, vector, _ in sorted(self._screened, key=lambda row: row[0]):
                candidate_key = (np.packbits(mask).tobytes(), vector.tobytes())
                if candidate_key in self._promoted:
                    continue
                self.evaluate_candidate(mask, vector, promote=True)
                if len(self._promoted) >= count:
                    break

        if not self._observed:
            # This occurs only with an invalid optimizer budget allocation.
            self.evaluate_candidate(current_mask, current_vector)
        candidates = self._observed
        if self.fidelity_mode == "two_stage":
            candidates = [
                candidate for candidate in candidates
                if (np.packbits(candidate[0]).tobytes(), candidate[1].tobytes()) in self._promoted
            ]
            if not candidates:
                raise RuntimeError("two-stage search completed without an MLP-promoted candidate")
        pareto_front = np.empty((0, 2), dtype=float)
        if binary_key in MULTI_OBJECTIVE_BINARY_KEYS:
            objectives = np.asarray([item[2] for item in candidates], dtype=float)
            front = non_dominated_sort(objectives)[0]
            selected = self._select_pareto(objectives, front)
            current_mask, current_vector = candidates[selected][0], candidates[selected][1]
            pareto_front = objectives[front].copy()
            obj: float | tuple[float, float] = tuple(objectives[selected].tolist())
        else:
            selected = min(range(len(candidates)), key=lambda i: float(candidates[i][2][0]))
            current_mask, current_vector = candidates[selected][0], candidates[selected][1]
            obj = float(candidates[selected][2][0])
        return InnerSearchResult(
            current_mask.copy(),
            current_vector.copy(),
            obj,
            self.candidate_evaluations,
            self.inner_fit_count,
            pareto_front,
            self.modality_mode,
        )

    @staticmethod
    def _select_pareto(objectives: np.ndarray, front: np.ndarray) -> int:
        eligible = np.asarray(
            [i for i in front if 0.15 <= objectives[i, 1] <= 0.50], dtype=int
        )
        candidates = eligible if len(eligible) else np.asarray(front, dtype=int)
        if not len(eligible):
            return int(min(candidates, key=lambda i: (objectives[i, 0], objectives[i, 1], i)))
        points = objectives[candidates]
        span = np.ptp(points, axis=0)
        normalized = (points - points.min(axis=0)) / np.where(span > 0, span, 1.0)
        distance = np.linalg.norm(normalized, axis=1)
        return int(min(
            zip(candidates, distance, strict=True),
            key=lambda item: (float(item[1]), objectives[item[0], 0], objectives[item[0], 1], item[0]),
        )[0])
