"""Binary Whale Optimisation Algorithm (Mirjalili and Lewis 2016; sigmoid transfer).

Whales either encircle the best solution, search around a random whale (when |A| >= 1), or follow
a logarithmic spiral toward the best. Used for histopathology feature selection by Sharma et al.
2024, which is why it is in the benchmark.
"""
from __future__ import annotations

import numpy as np

from mmf_tmb.nic.base import BudgetedFitness, Optimizer, random_masks, sigmoid_binarize


class WhaleOptimization(Optimizer):
    space_kind = "binary"

    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        n = int(self.params.get("pop", 20))
        density = float(self.params.get("init_density", 0.2))
        b = float(self.params.get("spiral_b", 1.0))
        d = self.space.dim
        generations = max(1, self.budget // n)
        masks = random_masks(n, d, density, self.rng)
        if x0 is not None:
            masks[0] = x0
        pos = masks.astype(float)
        scores = np.array([fitness(m) for m in masks])
        best, best_score = pos[int(np.argmin(scores))].copy(), float(scores.min())
        for g in range(generations):
            a = 2.0 * (1.0 - g / generations)
            r = self.rng.random((n, 1))
            big_a = 2 * a * r - a
            big_c = 2 * self.rng.random((n, 1))
            rand_whale = pos[self.rng.integers(0, n, size=n)]
            leader = np.where(np.abs(big_a) < 1.0, best, rand_whale)
            encircle = leader - big_a * np.abs(big_c * leader - pos)
            ell = self.rng.uniform(-1.0, 1.0, size=(n, 1))
            spiral = np.abs(best - pos) * np.exp(b * ell) * np.cos(2 * np.pi * ell) + best
            use_spiral = self.rng.random((n, 1)) >= 0.5
            pos = np.clip(np.where(use_spiral, spiral, encircle), 0.0, 1.0)
            masks = sigmoid_binarize(pos, self.rng)
            scores = np.array([fitness(m) for m in masks])
            i = int(np.argmin(scores))
            if scores[i] < best_score:
                best_score, best = float(scores[i]), pos[i].copy()
            if fitness.exhausted:
                break
