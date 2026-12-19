"""Alternating bilevel search: feature mask, then hyperparameters, with one level frozen at a time.

Freezing one level keeps the fitness landscape stationary for the other, the same idea as the
frozen target network in DQN. Persistent optimiser instances carry pheromone / swarm state across
cycles, and a monotonic global incumbent prevents a later cycle from regressing.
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
    history: list[float] = field(default_factory=list)


class _MaskStageFitness:
    def __init__(self, joint: JointFitness, phi: np.ndarray):
        self._joint = joint
        self._phi = phi
        self._batch = getattr(joint, "batch_mask", None)

    @property
    def sparsity_weight(self) -> float:
        return float(getattr(self._joint, "sparsity_weight", 0.0))

    def __call__(self, mask: np.ndarray) -> float:
        return float(self._joint(mask, self._phi))

    def batch(self, masks: np.ndarray) -> np.ndarray:
        if callable(self._batch):
            return np.asarray(self._batch(masks, self._phi), dtype=np.float64)
        return np.array([float(self._joint(m, self._phi)) for m in masks], dtype=np.float64)


class _HyperStageFitness:
    def __init__(self, joint: JointFitness, mask: np.ndarray):
        self._joint = joint
        self._mask = mask
        self._batch = getattr(joint, "batch_hyper", None)

    def __call__(self, phi: np.ndarray) -> float:
        return float(self._joint(self._mask, phi))

    def batch(self, phis: np.ndarray) -> np.ndarray:
        if callable(self._batch):
            return np.asarray(self._batch(self._mask, phis), dtype=np.float64)
        return np.array([float(self._joint(self._mask, p)) for p in phis], dtype=np.float64)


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
    continuous_name: str = "pso",
    binary_params: dict | None = None,
    continuous_params: dict | None = None,
    **params,
) -> BilevelResult:
    if cycles < 1:
        raise ValueError("cycles must be at least 1")
    b_params = {**params, **(binary_params or {})}
    c_params = dict(continuous_params or {})

    cur_phi = np.full(phi_dim, 0.5, dtype=float) if phi0 is None else np.asarray(phi0, dtype=float).copy()
    best_mask: np.ndarray | None = None if mask0 is None else np.asarray(mask0, dtype=bool).copy()
    best_phi = cur_phi.copy()
    best_fitness = float("inf")

    n_stages = 2 * cycles
    base = max(1, budget // n_stages)
    rem = max(0, budget - base * n_stages)
    stage_budgets = [base + (1 if i < rem else 0) for i in range(n_stages)]

    opt_a = make(binary_name, SearchSpace("binary", dim), stage_budgets[0], seed, **b_params)
    opt_b = make(continuous_name, SearchSpace("continuous", phi_dim), stage_budgets[1], seed + 1, **c_params)

    stages: list[OptimizeResult] = []
    history: list[float] = []
    running_best = float("inf")
    total = 0

    for c in range(cycles):
        opt_a.budget = stage_budgets[2 * c]
        x0_a = None if (c == 0 and mask0 is None) else best_mask
        res_a = opt_a.run(_MaskStageFitness(fitness, best_phi), x0=x0_a)
        cand_mask = res_a.best_x.astype(bool)
        if res_a.best_fitness < best_fitness:
            best_fitness = res_a.best_fitness
            best_mask = cand_mask.copy()
        elif best_mask is None:
            best_mask = cand_mask.copy()
            best_fitness = res_a.best_fitness
        for h in res_a.history:
            running_best = min(running_best, h)
            history.append(running_best)

        opt_b.budget = stage_budgets[2 * c + 1]
        res_b = opt_b.run(_HyperStageFitness(fitness, best_mask), x0=best_phi)
        if res_b.best_fitness < best_fitness:
            best_fitness = res_b.best_fitness
            best_phi = res_b.best_x.copy()
        for h in res_b.history:
            running_best = min(running_best, h)
            history.append(running_best)

        stages.extend([res_a, res_b])
        total += res_a.n_evals + res_b.n_evals

    assert best_mask is not None
    assert sum(stage_budgets) == budget, f"stage_budgets sum {sum(stage_budgets)} != {budget}"
    assert total == budget, f"bilevel consumed {total} evals, budget is {budget}"
    return BilevelResult(best_mask, best_phi, best_fitness, total, stages, history)
