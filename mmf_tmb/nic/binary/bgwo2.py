"""Crossover Binary Grey Wolf Optimizer (bGWO2) with cosine schedule and personal-best memory.

Computes independent binary target moves toward alpha, beta, and delta leaders, then combines
them via fitness-weighted stochastic three-leader crossover instead of averaging continuous
positions. Uses a nonlinear cosine convergence factor and greedy per-wolf survival.

References:
- Emary, E., Zawbaa, H. M. & Grosan, C. Binary grey wolf optimization approaches for feature
  selection. Neurocomputing 172, 371-381 (2016). doi:10.1016/j.neucom.2015.06.083
- Hu, P., Pan, J.-S. & Chu, S.-C. Improved binary grey wolf optimizer and its application for
  feature selection. Knowledge-Based Systems 195, 105746 (2020).
  doi:10.1016/j.knosys.2020.105746
- Mirjalili, S., Mirjalili, S. M. & Lewis, A. Grey Wolf Optimizer. Advances in Engineering
  Software 69, 46-61 (2014). doi:10.1016/j.advengsoft.2013.12.007
"""
from __future__ import annotations

import math

import numpy as np

from mmf_tmb.nic.base import BudgetedFitness, Optimizer, random_masks, repair_mask


def _update_top3(
    leaders_x: np.ndarray,
    leaders_f: np.ndarray,
    cand_x: np.ndarray,
    cand_f: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    fin = np.isfinite(cand_f)
    if not np.any(fin):
        return leaders_x, leaders_f
    all_x = np.vstack([leaders_x, cand_x[fin]])
    all_f = np.concatenate([leaders_f, cand_f[fin]])
    order = np.argsort(all_f)[:3]
    return all_x[order].copy(), all_f[order].copy()


class CrossoverBinaryGreyWolf(Optimizer):
    space_kind = "binary"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pbest_masks_: np.ndarray | None = None

    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        n = int(self.params.get("pop", 20))
        density = float(self.params.get("init_density", 0.2))
        steepness = float(self.params.get("steepness", 10.0))
        min_features = int(self.params.get("min_features", 8))
        d = self.space.dim

        if self.pbest_masks_ is not None and self.pbest_masks_.shape == (n, d):
            masks = self.pbest_masks_.copy()
        else:
            masks = random_masks(n, d, density, self.rng, min_features=min_features)
        if x0 is not None:
            masks[0] = repair_mask(np.asarray(x0, dtype=bool), self.rng, min_features=min_features)[0]

        scores = fitness.evaluate_batch(masks)
        pbest_masks = masks.copy()
        pbest_scores = scores.copy()

        leaders_x = np.zeros((3, d), dtype=float)
        leaders_f = np.full(3, float("inf"), dtype=float)
        leaders_x, leaders_f = _update_top3(leaders_x, leaders_f, masks.astype(float), scores)

        while not fitness.exhausted:
            progress = min(1.0, fitness.n_evals / max(1, self.budget))
            a = 2.0 * math.cos(0.5 * math.pi * progress)
            x_cur = pbest_masks.astype(float)

            # Independent per-leader binary target moves (Emary et al. 2016 Approach 2).
            y_leaders = []
            for leader in leaders_x:
                r1 = self.rng.random((n, d))
                r2 = self.rng.random((n, d))
                big_a = 2.0 * a * r1 - a
                big_c = 2.0 * r2
                p_k = np.clip(leader - big_a * np.abs(big_c * leader - x_cur), 0.0, 1.0)
                prob_k = 1.0 / (1.0 + np.exp(-steepness * (p_k - 0.5)))
                y_leaders.append(self.rng.random((n, d)) < prob_k)

            # Fitness-weighted stochastic three-leader crossover (alpha 0.45, beta 0.33, delta 0.22).
            u = self.rng.random((n, d))
            cand_masks = np.where(u < 0.45, y_leaders[0], np.where(u < 0.78, y_leaders[1], y_leaders[2]))
            cand_masks = repair_mask(cand_masks, self.rng, min_features=min_features)

            cand_scores = fitness.evaluate_batch(cand_masks)
            fin = np.isfinite(cand_scores)
            if not np.any(fin):
                break
            leaders_x, leaders_f = _update_top3(
                leaders_x, leaders_f, cand_masks.astype(float), cand_scores
            )
            improved = fin & (cand_scores < pbest_scores)
            pbest_masks[improved] = cand_masks[improved]
            pbest_scores[improved] = cand_scores[improved]

        self.pbest_masks_ = pbest_masks.copy()
