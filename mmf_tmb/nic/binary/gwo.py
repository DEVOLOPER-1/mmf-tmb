"""Binary Grey Wolf Optimiser, Approach 1 (bGWO1: continuous pack averaging + sigmoid transfer).

Maintains persistent all-time top-3 binary leader masks (alpha, beta, delta) across generations
and binarises averaged pack updates with a sigmoid transfer. For the three-leader stochastic
crossover variant (bGWO2; Emary et al. 2016; Hu et al. 2020), see `bgwo2.py`.

References:
- Mirjalili, S., Mirjalili, S. M. & Lewis, A. Grey Wolf Optimizer. Advances in Engineering
  Software 69, 46-61 (2014). doi:10.1016/j.advengsoft.2013.12.007
- Emary, E., Zawbaa, H. M. & Grosan, C. Binary grey wolf optimization approaches for feature
  selection. Neurocomputing 172, 371-381 (2016). doi:10.1016/j.neucom.2015.06.083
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


def _update_top3(
    leaders_x: np.ndarray,
    leaders_f: np.ndarray,
    cand_x: np.ndarray,
    cand_f: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    all_x = np.vstack([leaders_x, cand_x])
    all_f = np.concatenate([leaders_f, cand_f])
    order = np.argsort(all_f)[:3]
    return all_x[order].copy(), all_f[order].copy()


class GreyWolf(Optimizer):
    space_kind = "binary"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pos_: np.ndarray | None = None

    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        n = int(self.params.get("pop", 20))
        density = float(self.params.get("init_density", 0.2))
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
        leaders_x = np.zeros((3, d), dtype=float)
        leaders_f = np.full(3, float("inf"), dtype=float)
        leaders_x, leaders_f = _update_top3(leaders_x, leaders_f, masks.astype(float), scores)

        for g in range(generations):
            if fitness.exhausted:
                break
            a = 2.0 * (1.0 - g / generations)
            new = np.zeros_like(pos)
            for leader in leaders_x:
                r1, r2 = self.rng.random(pos.shape), self.rng.random(pos.shape)
                big_a, big_c = 2.0 * a * r1 - a, 2.0 * r2
                new += leader - big_a * np.abs(big_c * leader - pos)
            pos = np.clip(new / 3.0, 0.0, 1.0)
            masks = sigmoid_binarize(pos, self.rng, min_features=min_features)
            scores = fitness.evaluate_batch(masks)
            leaders_x, leaders_f = _update_top3(leaders_x, leaders_f, masks.astype(float), scores)
        self.pos_ = pos.copy()
