"""Thin, budget-safe adapters for the repository's nature-inspired optimizers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from mmf_tmb.nic.base import SearchSpace
from mmf_tmb.protocol import (
    BINARY_OPTIMIZER_KEYS,
    CONTINUOUS_OPTIMIZER_KEYS,
    MULTI_OBJECTIVE_BINARY_KEYS,
)


def _repository_registries() -> tuple[dict[str, type], dict[str, type]]:
    try:
        from mmf_tmb.nic.registry import BINARY, CONTINUOUS
    except ImportError:
        return {}, {}
    return dict(BINARY), dict(CONTINUOUS)


@dataclass(frozen=True)
class AdapterResult:
    """Normalized optimizer output, including any native multi-objective candidates."""

    best_x: np.ndarray
    best_fitness: float
    n_evals: int
    history: list[float]
    pareto_x: np.ndarray | None = None
    pareto_objectives: np.ndarray | None = None


class _BudgetExceeded(Exception):
    pass


class OptimizerAdapter:
    """Normalize optimizer construction, deterministic seeds, and hard fitness-call caps."""

    def __init__(
        self,
        key: str,
        kind: str,
        dimension: int,
        budget: int,
        seed: int,
        *,
        registry: dict[str, type] | None = None,
        params: dict[str, Any] | None = None,
    ):
        if kind not in {"binary", "continuous"}:
            raise ValueError("kind must be 'binary' or 'continuous'")
        if dimension < 1 or budget < 1:
            raise ValueError("dimension and budget must be positive")
        binary, continuous = _repository_registries()
        table = registry if registry is not None else (binary if kind == "binary" else continuous)
        expected = BINARY_OPTIMIZER_KEYS if kind == "binary" else CONTINUOUS_OPTIMIZER_KEYS
        if key not in expected:
            raise KeyError(f"unknown {kind} optimizer {key!r}; expected one of {expected}")
        if key not in table:
            raise KeyError(f"optimizer {key!r} is unavailable in the {kind} registry")
        self.key = key
        self.kind = kind
        self.dimension = dimension
        self.budget = budget
        self.seed = int(np.random.SeedSequence(seed).generate_state(1, dtype=np.uint32)[0])
        self.optimizer_class = table[key]
        self.params = dict(params or {})
        self.optimizer = self.optimizer_class(
            SearchSpace(kind, dimension), budget, self.seed, **self.params
        )

    @property
    def is_multi_objective(self) -> bool:
        return self.kind == "binary" and self.key in MULTI_OBJECTIVE_BINARY_KEYS

    def run(self, fitness, x0: np.ndarray | None = None) -> AdapterResult:
        calls = 0
        candidates: list[np.ndarray] = []
        objectives: list[np.ndarray] = []
        best_x: np.ndarray | None = None
        best_value = float("inf")
        history: list[float] = []

        def guarded(x: np.ndarray) -> float:
            nonlocal calls, best_x, best_value
            if calls >= self.budget:
                raise _BudgetExceeded
            value = fitness(np.asarray(x).copy())
            calls += 1
            raw = np.asarray(value, dtype=np.float64)
            if raw.ndim == 0:
                objective = np.array([float(raw)], dtype=np.float64)
            else:
                objective = raw.reshape(-1)
                if objective.size < 1:
                    raise ValueError("fitness returned an empty objective")
            scalar = float(objective[0])
            if not np.isfinite(objective).all():
                scalar = float("inf")
            candidates.append(np.asarray(x).copy())
            objectives.append(objective)
            if scalar < best_value:
                best_value = scalar
                best_x = np.asarray(x).copy()
            history.append(best_value)
            # Native multi-objective optimizers use the first objective as loss; their
            # repository implementation derives the second objective from mask cardinality.
            return scalar

        try:
            result = self.optimizer.run(guarded, x0=x0)
            if best_x is None and getattr(result, "best_x", None) is not None:
                best_x = np.asarray(result.best_x).copy()
                best_value = float(result.best_fitness)
            history = list(getattr(result, "history", history))
        except _BudgetExceeded:
            # A stand-in or third-party optimizer may ignore its own nominal budget.
            # The guard prevents the over-budget objective call and returns the incumbent.
            pass
        if best_x is None:
            raise RuntimeError(f"optimizer {self.key!r} did not evaluate a candidate")

        pareto_x = pareto_objectives = None
        if self.is_multi_objective:
            archived = getattr(self.optimizer, "arch_masks_", None)
            if archived is not None and len(archived):
                pareto_x = np.asarray(archived, dtype=bool).copy()
                objective_by_mask = {
                    np.packbits(np.asarray(candidate, dtype=bool)).tobytes(): objective
                    for candidate, objective in zip(candidates, objectives, strict=True)
                }
                pareto_objectives = np.asarray([
                    objective_by_mask.get(
                        np.packbits(mask).tobytes(), np.array([best_value, mask.mean()])
                    )
                    for mask in pareto_x
                ], dtype=float)
                if pareto_objectives.shape[1] == 1:
                    pareto_objectives = np.column_stack(
                        [pareto_objectives[:, 0], pareto_x.mean(axis=1)]
                    )
            elif candidates:
                pareto_x = np.asarray(candidates, dtype=bool)
                pareto_objectives = np.asarray(objectives, dtype=np.float64)
        return AdapterResult(
            best_x=np.asarray(best_x).copy(),
            best_fitness=float(best_value),
            n_evals=min(calls, self.budget),
            history=history,
            pareto_x=pareto_x,
            pareto_objectives=pareto_objectives,
        )
