"""Vanilla Binary Whale Optimisation Algorithm (Mirjalili & Lewis 2016; sigmoid transfer).

Single-objective baseline comparator: whales encircle a single best binary phenotype, search
around a random whale (when |A| >= 1), or follow a logarithmic spiral toward the best.
For the multi-objective Pareto archive variant of Sharma, Sharma & Bala (2024), see `imowoa.py`.

References:
- Mirjalili, S. & Lewis, A. The Whale Optimization Algorithm. Advances in Engineering Software
  95, 51-67 (2016). doi:10.1016/j.advengsoft.2016.01.008
"""
from __future__ import annotations

import math

import numpy as np

from mmf_tmb.nic.base import (
    BudgetedFitness,
    Optimizer,
    random_masks,
    repair_mask,
    sigmoid_binarize,
)


class WhaleOptimization(Optimizer):
    space_kind = "binary"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pos_: np.ndarray | None = None

    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        n = int(self.params.get("pop", 20))
        density = float(self.params.get("init_density", 0.2))
        b = float(self.params.get("spiral_b", 1.0))
        min_features = int(self.params.get("min_features", 8))
        d = self.space.dim
        generations = max(1, math.ceil(max(0, self.budget - n) / n))

        if self.pos_ is not None and self.pos_.shape == (n, d):
            pos = self.pos_.copy()
            masks = sigmoid_binarize(pos, self.rng, min_features=min_features)
        else:
            masks = random_masks(n, d, density, self.rng, min_features=min_features)
            pos = masks.astype(float)
        if x0 is not None:
            m0 = repair_mask(np.asarray(x0, dtype=bool), self.rng, min_features=min_features)[0]
            masks[0] = m0
            pos[0] = m0.astype(float)

        scores = fitness.evaluate_batch(masks)
        i0 = int(np.argmin(scores))
        best, best_score = masks[i0].astype(float).copy(), float(scores[i0])

        for g in range(generations):
            if fitness.exhausted:
                break
            a = 2.0 * (1.0 - g / generations)
            r = self.rng.random((n, 1))
            big_a = 2.0 * a * r - a
            big_c = 2.0 * self.rng.random((n, 1))
            rand_whale = pos[self.rng.integers(0, n, size=n)]
            leader = np.where(np.abs(big_a) < 1.0, best, rand_whale)
            encircle = leader - big_a * np.abs(big_c * leader - pos)
            ell = self.rng.uniform(-1.0, 1.0, size=(n, 1))
            spiral = np.abs(best - pos) * np.exp(b * ell) * np.cos(2.0 * np.pi * ell) + best
            use_spiral = self.rng.random((n, 1)) >= 0.5
            pos = np.clip(np.where(use_spiral, spiral, encircle), 0.0, 1.0)
            masks = sigmoid_binarize(pos, self.rng, min_features=min_features)
            scores = fitness.evaluate_batch(masks)
            i = int(np.argmin(scores))
            if scores[i] < best_score:
                best_score = float(scores[i])
                best = masks[i].astype(float).copy()
        self.pos_ = pos.copy()
