"""Binary Gaining-Sharing Knowledge-based algorithm (Mohamed, Hadi & Mohamed 2020,
Int J Mach Learn Cybern 11:1501-1529, doi:10.1007/s13042-019-01053-x).

Paper-faithful vector-wise form (Fig. 7/8/9, p. 1508): each individual builds ONE candidate
vector, updating its junior dimensions (toward the ranking neighbours prev/next plus a random
peer) and its senior dimensions (toward a best-group, a middle and a worst-group individual),
gated per dimension by rand <= kr. The candidate is evaluated once and accepted whole iff it
improves. The branch condition compares against the SAME peer / middle individual that appears
in the sharing term. The first parenthesized term is fixed in both branches; only the sharing
term flips sign. Junior dimension count shrinks over generations, D_junior = ceil(D*(1-G/GEN)^k)
(Eq. 1). Binarised by thresholding the real position at 0.5. pop=20 (paper NP=100) is a budget
choice; k=10, kf=0.5, kr=0.9, p=0.1 match Table 6.
"""
from __future__ import annotations

import numpy as np

from mmf_tmb.nic.base import BudgetedFitness, Optimizer, random_masks, repair_mask


class GainingSharingKnowledge(Optimizer):
    space_kind = "binary"

    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        n = int(self.params.get("pop", 20))
        density = float(self.params.get("init_density", 0.2))
        k_exp = float(self.params.get("k", 10.0))  # knowledge rate exponent
        kf = float(self.params.get("kf", 0.5))  # knowledge factor
        kr = float(self.params.get("kr", 0.9))  # knowledge ratio
        p = float(self.params.get("p", 0.1))  # share of the population in the best and worst groups
        d = self.space.dim
        generations = max(1, self.budget // n)

        masks = random_masks(n, d, density, self.rng)
        if x0 is not None:
            masks[0] = x0
        pos = masks.astype(float)
        scores = np.array([fitness(m) for m in masks])
        top = max(1, int(round(p * n)))

        for g in range(generations):
            order = np.argsort(scores)
            pos, scores = pos[order], scores[order]
            d_junior = int(np.ceil(d * (1.0 - (g + 1) / generations) ** k_exp))
            idx = np.arange(n)
            # Ranking neighbours. Paper boundary rule (Fig. 7 note): the global best gains from
            # the next two individuals, the global worst from the previous two.
            prev = pos[np.clip(idx - 1, 0, n - 1)]
            nxt = pos[np.clip(idx + 1, 0, n - 1)]
            if n >= 3:
                prev[0], nxt[0] = pos[1], pos[2]
                prev[-1], nxt[-1] = pos[n - 3], pos[n - 2]
            # The peer used in the sharing term and the peer used in the branch condition are the
            # SAME individual (paper: if f(x_i) > f(x_r)).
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
            cand_masks = repair_mask(cand > 0.5, self.rng)
            cand_scores = np.array([fitness(m) for m in cand_masks])
            improved = cand_scores < scores
            pos[improved] = cand[improved]
            scores[improved] = cand_scores[improved]
            if fitness.exhausted:
                break
