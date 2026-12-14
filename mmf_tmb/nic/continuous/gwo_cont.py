"""Continuous Grey Wolf Optimiser over the unit cube [0, 1]^dim (Mirjalili et al. 2014).

Maintains persistent all-time top-3 leaders (alpha, beta, delta) and persists pack positions
across bilevel cycles.

References:
- Mirjalili, S., Mirjalili, S. M. & Lewis, A. Grey Wolf Optimizer. Advances in Engineering
  Software 69, 46-61 (2014). doi:10.1016/j.advengsoft.2013.12.007
"""
from __future__ import annotations

import math

import numpy as np

from mmf_tmb.nic.base import BudgetedFitness, Optimizer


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


class ContinuousGreyWolf(Optimizer):
    space_kind = "continuous"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pos_: np.ndarray | None = None

    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        n = int(self.params.get("pop", 12))
        d = self.space.dim
        generations = max(1, math.ceil(max(0, self.budget - n) / n))

        if self.pos_ is not None and self.pos_.shape == (n, d):
            pos = self.pos_.copy()
        else:
            pos = self.rng.random((n, d))
        if x0 is not None:
            pos[0] = np.clip(np.asarray(x0, dtype=float), 0.0, 1.0)

        scores = fitness.evaluate_batch(pos)
        leaders_x = np.zeros((3, d), dtype=float)
        leaders_f = np.full(3, float("inf"), dtype=float)
        leaders_x, leaders_f = _update_top3(leaders_x, leaders_f, pos, scores)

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
            scores = fitness.evaluate_batch(pos)
            leaders_x, leaders_f = _update_top3(leaders_x, leaders_f, pos, scores)

        self.pos_ = pos.copy()
