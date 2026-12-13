"""Node-wise binary Ant Colony Optimisation for feature selection.

One pheromone value per feature. An ant includes feature j with probability
    p_j = tau_j^a * eta_j^b / (tau_j^a * eta_j^b + (1 - tau_j)^a)
where eta_j is a heuristic desirability (for example |Spearman| with the target, min-max
normalised inside each backbone block so one block cannot dominate). The best-so-far ant
pulls tau toward its mask at rate rho (evaporation and reinforcement in one step), and tau stays
inside [tau_min, tau_max] as in MAX-MIN ant systems.
"""
from __future__ import annotations

import numpy as np

from mmf_tmb.nic.base import BudgetedFitness, Optimizer, repair_mask


class AntColony(Optimizer):
    space_kind = "binary"

    def __init__(self, *args, heuristic: np.ndarray | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if heuristic is not None and len(heuristic) != self.space.dim:
            raise ValueError("heuristic length must equal the search dimension")
        self.heuristic = heuristic

    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        ants = int(self.params.get("pop", 20))
        alpha = float(self.params.get("alpha", 1.0))
        beta = float(self.params.get("beta", 1.0))
        rho = float(self.params.get("rho", 0.2))
        tau_min, tau_max = float(self.params.get("tau_min", 0.02)), float(
            self.params.get("tau_max", 0.98)
        )
        density = float(self.params.get("init_density", 0.2))
        d = self.space.dim
        eta = np.full(d, 0.5) if self.heuristic is None else np.clip(self.heuristic, 1e-6, 1.0)
        tau = np.full(d, density)
        if x0 is not None:
            tau = np.where(x0, max(density, 0.5), tau)
        best_mask, best_score = None, float("inf")
        while not fitness.exhausted:
            attract = tau**alpha * eta**beta
            p = attract / (attract + (1.0 - tau) ** alpha)
            masks = repair_mask(self.rng.random((ants, d)) < p, self.rng)
            if x0 is not None and best_mask is None:
                masks[0] = x0
            scores = np.array([fitness(m) for m in masks])
            i = int(np.argmin(scores))
            if scores[i] < best_score:
                best_score, best_mask = float(scores[i]), masks[i].copy()
            tau = np.clip((1.0 - rho) * tau + rho * best_mask, tau_min, tau_max)
