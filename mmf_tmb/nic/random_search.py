"""Random-search control. A nature-inspired claim only counts if it beats this at equal budget."""
from __future__ import annotations

import numpy as np

from mmf_tmb.nic.base import BudgetedFitness, Optimizer, SearchSpace, random_masks


class _RandomSearch(Optimizer):
    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        density = float(self.params.get("init_density", 0.2))
        if x0 is not None:
            fitness(x0)
        while not fitness.exhausted:
            if self.space.kind == "binary":
                fitness(random_masks(1, self.space.dim, density, self.rng)[0])
            else:
                fitness(self.rng.random(self.space.dim))


class RandomSearchBinary(_RandomSearch):
    space_kind = "binary"


class RandomSearchContinuous(_RandomSearch):
    space_kind = "continuous"


def random_search(space: SearchSpace, budget: int, seed: int = 0, **params) -> Optimizer:
    cls = RandomSearchBinary if space.kind == "binary" else RandomSearchContinuous
    return cls(space, budget, seed, **params)
