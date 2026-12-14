"""Binary Gaining-Sharing Knowledge-based algorithm (Mohamed, Hadi & Mohamed 2020,
Int J Mach Learn Cybern 11:1501-1529, doi:10.1007/s13042-019-01053-x).

Paper-faithful vector-wise form (Fig. 7/8/9, p. 1508): each individual builds ONE candidate
vector, updating its junior dimensions (toward the ranking neighbours prev/next plus a random
peer) and its senior dimensions (toward a best-group, a middle and a worst-group individual),
gated per dimension by rand <= kr. The candidate is evaluated once and accepted whole iff it
improves. Continuous positions in [0, 1] are retained across generations and binarised
symmetrically around 0.5 via a sigmoid transfer so kf=0.5 steps can activate 0 -> 1 bits
without asymmetric zero-collapse.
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


class GainingSharingKnowledge(Optimizer):
    space_kind = "binary"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pos_: np.ndarray | None = None

    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        n = int(self.params.get("pop", 20))
        density = float(self.params.get("init_density", 0.2))
        k_exp = float(self.params.get("k", 10.0))  # knowledge rate exponent
        kf = float(self.params.get("kf", 0.5))  # knowledge factor
        kr = float(self.params.get("kr", 0.9))  # knowledge ratio
        p = float(self.params.get("p", 0.1))  # share of the population in best/worst groups
        steepness = float(self.params.get("steepness", 10.0))
        min_features = int(self.params.get("min_features", 8))
        d = self.space.dim
        generations = max(1, math.ceil(max(0, self.budget - n) / n))

        if self.pos_ is not None and self.pos_.shape == (n, d):
            pos = self.pos_.copy()
            masks = sigmoid_binarize(pos, self.rng, steepness=steepness, min_features=min_features)
        else:
            masks = random_masks(n, d, density, self.rng, min_features=min_features)
            pos = masks.astype(float)
        if x0 is not None:
            m0 = repair_mask(np.asarray(x0, dtype=bool), self.rng, min_features=min_features)[0]
            masks[0] = m0
            pos[0] = m0.astype(float)

        scores = fitness.evaluate_batch(masks)
        top = max(1, int(round(p * n)))

        for g in range(generations):
            if fitness.exhausted:
                break
            order = np.argsort(scores)
            pos, scores = pos[order], scores[order]
            d_junior = int(np.ceil(d * (1.0 - (g + 1) / generations) ** k_exp))
            idx = np.arange(n)
            # Ranking neighbours (Fig. 7 boundary rule): best gains from next two, worst from prev two.
            prev = pos[np.clip(idx - 1, 0, n - 1)]
            nxt = pos[np.clip(idx + 1, 0, n - 1)]
            if n >= 3:
                prev[0], nxt[0] = pos[1], pos[2]
                prev[-1], nxt[-1] = pos[n - 3], pos[n - 2]
            peer_idx = self.rng.integers(0, n, size=n)
            rand_peer, peer_score = pos[peer_idx], scores[peer_idx]
            better_than_peer = (scores < peer_score)[:, None]
            junior_step = np.where(
                better_than_peer,
                (prev - nxt) + (pos - rand_peer),
                (prev - nxt) + (rand_peer - pos),
            )
            best = pos[self.rng.integers(0, top, size=n)]
            worst = pos[self.rng.integers(n - top, n, size=n)]
            lo = min(top, n - top)
            mid_idx = self.rng.integers(lo, max(lo + 1, n - top), size=n)
            mid, mid_score = pos[mid_idx], scores[mid_idx]
            better_than_mid = (scores < mid_score)[:, None]
            senior_step = np.where(
                better_than_mid,
                (best - worst) + (pos - mid),
                (best - worst) + (mid - pos),
            )
            junior_dims = np.zeros((n, d), dtype=bool)
            junior_dims[:, :d_junior] = True
            junior_dims = np.take_along_axis(
                junior_dims, np.argsort(self.rng.random((n, d)), axis=1), axis=1
            )
            take = self.rng.random((n, d)) <= kr
            step = np.where(junior_dims, junior_step, senior_step)
            cand = np.where(take, np.clip(pos + kf * step, 0.0, 1.0), pos)
            cand_masks = sigmoid_binarize(
                cand, self.rng, steepness=steepness, min_features=min_features
            )
            cand_scores = fitness.evaluate_batch(cand_masks)
            improved = cand_scores < scores
            pos[improved] = cand[improved]
            scores[improved] = cand_scores[improved]
        self.pos_ = pos.copy()
