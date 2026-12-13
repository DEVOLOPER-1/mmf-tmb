"""Binary Grey Wolf Optimiser (Mirjalili et al. 2014; binarised with a sigmoid transfer)."""
from __future__ import annotations

import numpy as np

from mmf_tmb.nic.base import BudgetedFitness, Optimizer, random_masks, sigmoid_binarize


class GreyWolf(Optimizer):
    space_kind = "binary"

    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        n = int(self.params.get("pop", 20))
        density = float(self.params.get("init_density", 0.2))
        d = self.space.dim
        generations = max(1, self.budget // n)
        masks = random_masks(n, d, density, self.rng)
        if x0 is not None:
            masks[0] = x0
        pos = masks.astype(float)
        scores = np.array([fitness(m) for m in masks])
        for g in range(generations):
            order = np.argsort(scores)
            leaders = pos[order[:3]].copy()  # alpha, beta, delta
            a = 2.0 * (1.0 - g / generations)
            new = np.zeros_like(pos)
            for leader in leaders:
                r1, r2 = self.rng.random(pos.shape), self.rng.random(pos.shape)
                big_a, big_c = 2 * a * r1 - a, 2 * r2
                new += leader - big_a * np.abs(big_c * leader - pos)
            pos = np.clip(new / 3.0, 0.0, 1.0)
            masks = sigmoid_binarize(pos, self.rng)
            scores = np.array([fitness(m) for m in masks])
            if fitness.exhausted:
                break
