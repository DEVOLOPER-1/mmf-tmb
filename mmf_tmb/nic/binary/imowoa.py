"""Improved Multi-Objective Whale Optimization Algorithm (IMOWOA) for binary feature selection.

Maintains a bi-objective Pareto archive over `(predictive_loss, selected_fraction)` partitioned
into priority fronts via fast non-dominated sorting and crowding-distance truncation. Whales
encircle or spiral around diverse Pareto leaders selected from `priority_set_1` via crowding-
weighted roulette selection rather than collapsing onto a single global incumbent.

References:
- Sharma, R., Sharma, K. & Bala, M. Efficient feature selection for histopathological image
  classification with improved multi-objective WOA. Scientific Reports 14, 25163 (2024).
  doi:10.1038/s41598-024-75842-y
- Mirjalili, S. & Lewis, A. The Whale Optimization Algorithm. Advances in Engineering Software
  95, 51-67 (2016). doi:10.1016/j.advengsoft.2016.01.008
"""
from __future__ import annotations

import numpy as np

from mmf_tmb.nic.base import (
    BudgetedFitness,
    Optimizer,
    repair_mask,
    sigmoid_binarize,
)
from mmf_tmb.nic.pareto import biobjective_from_scalar, pareto_select, roulette_leaders


def _dedup_pool(
    pos: np.ndarray, masks: np.ndarray, obj: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deduplicate identical boolean masks, retaining the copy with lowest first objective."""
    order = np.argsort(obj[:, 0])
    pos, masks, obj = pos[order], masks[order], obj[order]
    seen: set[bytes] = set()
    keep: list[int] = []
    for i, row in enumerate(masks):
        key = np.packbits(row).tobytes()
        if key not in seen:
            seen.add(key)
            keep.append(i)
    idx = np.asarray(keep, dtype=int)
    return pos[idx], masks[idx], obj[idx]


class ImprovedMultiObjectiveWOA(Optimizer):
    space_kind = "binary"

    def __init__(self, *args, heuristic: np.ndarray | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if heuristic is not None and len(heuristic) != self.space.dim:
            raise ValueError("heuristic length must equal the search dimension")
        self.heuristic = None if heuristic is None else np.clip(np.asarray(heuristic, dtype=float), 1e-6, 1.0)
        self.pos_: np.ndarray | None = None
        self.arch_pos_: np.ndarray | None = None
        self.arch_masks_: np.ndarray | None = None

    def _init_population(self, n: int, d: int, density: float, min_features: int) -> tuple[np.ndarray, np.ndarray]:
        hi = min(0.45, max(0.20, density * 1.75))
        densities = np.linspace(0.05, hi, n)
        masks = np.zeros((n, d), dtype=bool)
        for i, p_i in enumerate(densities):
            if self.heuristic is not None and i < n // 2:
                w = self.heuristic / max(1e-12, float(self.heuristic.mean()))
                probs = np.clip(p_i * w, 0.01, 0.95)
            else:
                probs = np.full(d, p_i, dtype=float)
            masks[i] = self.rng.random(d) < probs
        masks = repair_mask(masks, self.rng, min_features=min_features)
        return masks.astype(float), masks

    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        n = int(self.params.get("pop", 20))
        density = float(self.params.get("init_density", 0.2))
        b = float(self.params.get("spiral_b", 1.0))
        steepness = float(self.params.get("steepness", 10.0))
        min_features = int(self.params.get("min_features", 8))
        d = self.space.dim

        if self.pos_ is not None and self.pos_.shape == (n, d):
            pos = self.pos_.copy()
            masks = sigmoid_binarize(pos, self.rng, steepness=steepness, min_features=min_features)
        else:
            pos, masks = self._init_population(n, d, density, min_features)

        if x0 is not None:
            m0 = repair_mask(np.asarray(x0, dtype=bool), self.rng, min_features=min_features)[0]
            masks[0] = m0
            pos[0] = m0.astype(float)

        scores = fitness.evaluate_batch(masks)
        finite = np.isfinite(scores)
        if not np.any(finite):
            self.pos_ = pos.copy()
            return

        obj = biobjective_from_scalar(scores[finite], masks[finite], fitness.sparsity_weight)
        arch_pos, arch_masks, arch_obj = _dedup_pool(pos[finite], masks[finite], obj)
        sel, arch_rank, arch_crowd = pareto_select(arch_obj, n)
        arch_pos, arch_masks, arch_obj = arch_pos[sel], arch_masks[sel], arch_obj[sel]

        while not fitness.exhausted:
            progress = min(1.0, fitness.n_evals / max(1, self.budget))
            a = 2.0 * (1.0 - progress)
            a2 = -1.0 - progress

            front0_idx = np.flatnonzero(arch_rank == 0)
            if len(front0_idx) == 0:
                front0_idx = np.arange(len(arch_pos))
            pick_local = roulette_leaders(
                arch_obj[front0_idx], arch_crowd[front0_idx], n, self.rng
            )
            leader_b = arch_pos[front0_idx[pick_local]]
            rand_whale = arch_pos[self.rng.integers(0, len(arch_pos), size=n)]

            r1 = self.rng.random((n, 1))
            r2 = self.rng.random((n, 1))
            big_a = 2.0 * a * r1 - a
            big_c = 2.0 * r2

            leader = np.where(np.abs(big_a) < 1.0, leader_b, rand_whale)
            encircle = leader - big_a * np.abs(big_c * leader - pos)

            ell = (a2 - 1.0) * self.rng.random((n, 1)) + 1.0
            spiral = np.abs(leader_b - pos) * np.exp(b * ell) * np.cos(2.0 * np.pi * ell) + leader_b
            use_spiral = self.rng.random((n, 1)) >= 0.5
            pos = np.clip(np.where(use_spiral, spiral, encircle), 0.0, 1.0)

            cand_masks = sigmoid_binarize(
                pos, self.rng, steepness=steepness, min_features=min_features
            )
            arch_keys = {np.packbits(row).tobytes() for row in arch_masks}
            for i in range(n):
                if np.packbits(cand_masks[i]).tobytes() in arch_keys:
                    flip_j = int(self.rng.integers(0, d))
                    cand_masks[i, flip_j] = ~cand_masks[i, flip_j]
            cand_masks = repair_mask(cand_masks, self.rng, min_features=min_features)

            cand_scores = fitness.evaluate_batch(cand_masks)
            fin = np.isfinite(cand_scores)
            if not np.any(fin):
                break
            cand_obj = biobjective_from_scalar(
                cand_scores[fin], cand_masks[fin], fitness.sparsity_weight
            )
            pool_pos = np.vstack([arch_pos, pos[fin]])
            pool_masks = np.vstack([arch_masks, cand_masks[fin]])
            pool_obj = np.vstack([arch_obj, cand_obj])
            pool_pos, pool_masks, pool_obj = _dedup_pool(pool_pos, pool_masks, pool_obj)
            sel, arch_rank, arch_crowd = pareto_select(pool_obj, n)
            arch_pos, arch_masks, arch_obj = pool_pos[sel], pool_masks[sel], pool_obj[sel]

        self.pos_ = pos.copy()
        self.arch_pos_ = arch_pos.copy()
        self.arch_masks_ = arch_masks.copy()
