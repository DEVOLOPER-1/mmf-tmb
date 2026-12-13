"""Alternating bilevel search: feature mask, then hyperparameters, with one level frozen at a time.

Freezing one level keeps the fitness landscape stationary for the other, the same idea as the
frozen target network in DQN. Each cycle warm-starts from the previous cycle's best.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from mmf_tmb.nic.base import OptimizeResult, SearchSpace
from mmf_tmb.nic.registry import make

JointFitness = Callable[[np.ndarray, np.ndarray], float]  # (mask, phi) -> fitness


@dataclass
class BilevelResult:
    mask: np.ndarray
    phi: np.ndarray
    fitness: float
    n_evals: int
    stages: list[OptimizeResult] = field(default_factory=list)


def run_bilevel(
    fitness: JointFitness,
    dim: int,
    phi_dim: int,
    budget: int,
    binary_name: str,
    cycles: int = 2,
    seed: int = 0,
    mask0: np.ndarray | None = None,
    phi0: np.ndarray | None = None,
    **params,
) -> BilevelResult:
    mask = np.ones(dim, dtype=bool) if mask0 is None else mask0.astype(bool)
    phi = np.full(phi_dim, 0.5) if phi0 is None else phi0
    per_stage = max(1, budget // (2 * cycles))
    stages, total, best = [], 0, float("inf")
    for c in range(cycles):
        a = make(binary_name, SearchSpace("binary", dim), per_stage, seed + 2 * c, **params)
        res_a = a.run(lambda m, p=phi: fitness(m, p), x0=mask)
        mask = res_a.best_x.astype(bool)
        b = make("pso", SearchSpace("continuous", phi_dim), per_stage, seed + 2 * c + 1)
        res_b = b.run(lambda p, m=mask: fitness(m, p), x0=phi)
        phi, best = res_b.best_x, res_b.best_fitness
        stages += [res_a, res_b]
        total += res_a.n_evals + res_b.n_evals
    return BilevelResult(mask, phi, best, total, stages)
