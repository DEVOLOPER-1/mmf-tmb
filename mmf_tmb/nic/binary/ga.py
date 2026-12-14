"""Standard Genetic Algorithm for binary feature selection: tournament selection, uniform crossover,
and fixed 1/D bit-flip mutation.

For the adaptive-mutation, filter-seeded variant (Roy et al. 2025; Do et al. 2022), see `aga.py`.

References:
- Holland, J. H. Adaptation in Natural and Artificial Systems. MIT Press (1992).
  doi:10.7551/mitpress/1090.001.0001
"""
from __future__ import annotations

import numpy as np

from mmf_tmb.nic.base import BudgetedFitness, Optimizer, random_masks, repair_mask


class GeneticAlgorithm(Optimizer):
    space_kind = "binary"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pop_: np.ndarray | None = None

    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        n = int(self.params.get("pop", 20))
        density = float(self.params.get("init_density", 0.2))
        tournament = int(self.params.get("tournament", 3))
        p_cross = float(self.params.get("p_cross", 0.9))
        min_features = int(self.params.get("min_features", 8))
        d = self.space.dim
        p_mut = float(self.params.get("p_mut", 1.0 / d))

        if self.pop_ is not None and self.pop_.shape == (n, d):
            pop = self.pop_.copy()
        else:
            pop = random_masks(n, d, density, self.rng, min_features=min_features)
        if x0 is not None:
            pop[0] = repair_mask(np.asarray(x0, dtype=bool), self.rng, min_features=min_features)[0]

        scores = fitness.evaluate_batch(pop)
        while not fitness.exhausted:
            elite_idx = int(np.argmin(scores))
            elite = pop[elite_idx].copy()
            elite_score = float(scores[elite_idx])
            picks = self.rng.integers(0, n, size=(n, tournament))
            winners = picks[np.arange(n), np.argmin(scores[picks], axis=1)]
            parents = pop[winners]
            mates = parents[self.rng.permutation(n)]
            swap = (self.rng.random((n, d)) < 0.5) & (self.rng.random((n, 1)) < p_cross)
            children = np.where(swap, mates, parents)
            flips = self.rng.random((n, d)) < p_mut
            children = repair_mask(children ^ flips, self.rng, min_features=min_features)
            children[0] = elite
            rest_scores = fitness.evaluate_batch(children[1:])
            child_scores = np.concatenate([[elite_score], rest_scores])
            pop, scores = children, child_scores
        self.pop_ = pop.copy()
