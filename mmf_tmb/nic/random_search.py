"""Random-search control. A nature-inspired claim only counts if it beats this at equal budget."""
from __future__ import annotations

import numpy as np

from mmf_tmb.nic.base import BudgetedFitness, Optimizer, SearchSpace, random_masks


class _RandomSearch(Optimizer):
    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        density = float(self.params.get("init_density", 0.2))
        min_features = int(self.params.get("min_features", 8))
        batch_size = int(self.params.get("pop", 20))
        if x0 is not None:
            fitness(x0)
        while not fitness.exhausted:
            rem = min(batch_size, fitness.budget - fitness.n_evals)
            if self.space.kind == "binary":
                xs = random_masks(rem, self.space.dim, density, self.rng, min_features=min_features)
            else:
                xs = self.rng.random((rem, self.space.dim))
            fitness.evaluate_batch(xs)


class RandomSearchBinary(_RandomSearch):
    space_kind = "binary"


class RandomSearchContinuous(_RandomSearch):
    space_kind = "continuous"


def random_search(space: SearchSpace, budget: int, seed: int = 0, **params) -> Optimizer:
    cls = RandomSearchBinary if space.kind == "binary" else RandomSearchContinuous
    return cls(space, budget, seed, **params)
