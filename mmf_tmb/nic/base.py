"""Shared contract for every nature-inspired optimiser.

An optimiser minimises `fitness(x) -> float` under a fixed number of fitness calls. Giving every
algorithm the same budget is what makes a benchmark between them meaningful, so the budget is
enforced here and not left to each algorithm.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Fitness = Callable[[np.ndarray], float]


@dataclass(frozen=True)
class SearchSpace:
    """Binary: a mask of `dim` bits. Continuous: a point in the unit cube [0, 1]^dim."""

    kind: Literal["binary", "continuous"]
    dim: int

    def __post_init__(self) -> None:
        if self.dim < 1:
            raise ValueError("dim must be positive")


@dataclass
class OptimizeResult:
    best_x: np.ndarray
    best_fitness: float
    history: list[float] = field(default_factory=list)  # best-so-far after each evaluation
    n_evals: int = 0


class BudgetedFitness:
    """Counts calls, tracks the incumbent, and refuses to evaluate past the budget."""

    def __init__(self, fitness: Fitness, budget: int):
        if budget < 1:
            raise ValueError("budget must be at least 1")
        self._fitness = fitness
        self.budget = budget
        self.n_evals = 0
        self.best_x: np.ndarray | None = None
        self.best_fitness = float("inf")
        self.history: list[float] = []

    @property
    def exhausted(self) -> bool:
        return self.n_evals >= self.budget

    def __call__(self, x: np.ndarray) -> float:
        if self.exhausted:
            return float("inf")
        value = float(self._fitness(x))
        self.n_evals += 1
        if value < self.best_fitness:
            self.best_fitness = value
            self.best_x = np.array(x, copy=True)
        self.history.append(self.best_fitness)
        return value

    def result(self) -> OptimizeResult:
        if self.best_x is None:
            raise RuntimeError("no evaluation was performed")
        return OptimizeResult(self.best_x, self.best_fitness, list(self.history), self.n_evals)


class Optimizer(ABC):
    """Template: subclasses implement `_search`; `run` wraps the budget and the seed."""

    space_kind: Literal["binary", "continuous"]

    def __init__(self, space: SearchSpace, budget: int, seed: int = 0, **params):
        if space.kind != self.space_kind:
            raise ValueError(f"{type(self).__name__} needs a {self.space_kind} space")
        self.space = space
        self.budget = budget
        self.rng = np.random.default_rng(seed)
        self.params = params

    def run(self, fitness: Fitness, x0: np.ndarray | None = None) -> OptimizeResult:
        """Search. `x0` seeds the first population (used to warm-start between bilevel cycles)."""
        evaluator = BudgetedFitness(fitness, self.budget)
        self._search(evaluator, x0)
        return evaluator.result()

    @abstractmethod
    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None: ...


def repair_mask(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A mask with no selected feature is not a model. Switch on one random bit."""
    mask = np.atleast_2d(mask).copy()
    empty = ~mask.any(axis=1)
    if empty.any():
        mask[empty, rng.integers(0, mask.shape[1], size=int(empty.sum()))] = True
    return mask


def random_masks(n: int, dim: int, density: float, rng: np.random.Generator) -> np.ndarray:
    return repair_mask(rng.random((n, dim)) < density, rng)


def sigmoid_binarize(x: np.ndarray, rng: np.random.Generator, steepness: float = 10.0) -> np.ndarray:
    """Stochastic transfer from a unit-interval position to bits, centred on 0.5."""
    p = 1.0 / (1.0 + np.exp(-steepness * (x - 0.5)))
    return repair_mask(rng.random(x.shape) < p, rng)
