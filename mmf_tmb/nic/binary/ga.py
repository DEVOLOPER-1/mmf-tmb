"""Genetic algorithm for feature selection: tournament selection, uniform crossover, bit flips."""
from __future__ import annotations

import numpy as np

from mmf_tmb.nic.base import BudgetedFitness, Optimizer, random_masks, repair_mask


class GeneticAlgorithm(Optimizer):
    space_kind = "binary"

    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        n = int(self.params.get("pop", 20))
        density = float(self.params.get("init_density", 0.2))
        tournament = int(self.params.get("tournament", 3))
        p_cross = float(self.params.get("p_cross", 0.9))
        d = self.space.dim
        p_mut = float(self.params.get("p_mut", 1.0 / d))
        pop = random_masks(n, d, density, self.rng)
        if x0 is not None:
            pop[0] = x0
        scores = np.array([fitness(m) for m in pop])
        while not fitness.exhausted:
            elite = pop[int(np.argmin(scores))].copy()
            elite_score = float(scores.min())
            picks = self.rng.integers(0, n, size=(n, tournament))
            winners = picks[np.arange(n), np.argmin(scores[picks], axis=1)]
            parents = pop[winners]
            mates = parents[self.rng.permutation(n)]
            swap = (self.rng.random((n, d)) < 0.5) & (self.rng.random((n, 1)) < p_cross)
            children = np.where(swap, mates, parents)
            flips = self.rng.random((n, d)) < p_mut
            children = repair_mask(children ^ flips, self.rng)
            children[0] = elite
            child_scores = np.array([elite_score] + [fitness(m) for m in children[1:]])
            pop, scores = children, child_scores
