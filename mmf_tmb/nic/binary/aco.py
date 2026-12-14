"""Node-wise binary MAX-MIN Ant System (MMAS-ACO) for feature selection.

One pheromone value per feature. An ant includes feature j with probability
    p_j = tau_j^a * eta_j^b / (tau_j^a * eta_j^b + (1 - tau_j)^a)
where eta_j is a heuristic desirability (for example within-cohort |Spearman| with the target,
min-max normalised inside each backbone block so one block cannot dominate). Pheromones start at
neutral tau0 = 0.5 unless warm-started across bilevel cycles, reinforce a blend of iteration-best
and global-best masks at rate rho, and stay inside [tau_min, tau_max] as in MAX-MIN ant systems.

References:
- Stutzle, T. & Hoos, H. H. MAX-MIN Ant System. Future Generation Computer Systems 16(8),
  889-914 (2000). doi:10.1016/S0167-739X(00)00043-1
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
        self.tau_: np.ndarray | None = None

    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        ants = int(self.params.get("pop", 20))
        alpha = float(self.params.get("alpha", 1.0))
        beta = float(self.params.get("beta", 1.0))
        rho = float(self.params.get("rho", 0.2))
        tau0 = float(self.params.get("tau0", 0.5))
        tau_min = float(self.params.get("tau_min", 0.02))
        tau_max = float(self.params.get("tau_max", 0.98))
        min_features = int(self.params.get("min_features", 8))
        d = self.space.dim
        eta = np.full(d, 0.5) if self.heuristic is None else np.clip(self.heuristic, 1e-6, 1.0)
        if self.tau_ is not None and len(self.tau_) == d:
            tau = self.tau_.copy()
        else:
            tau = np.full(d, tau0, dtype=float)
        if x0 is not None:
            m0 = repair_mask(np.asarray(x0, dtype=bool), self.rng, min_features=min_features)[0]
            tau = np.clip(np.where(m0, np.maximum(tau, 0.55), tau), tau_min, tau_max)
        else:
            m0 = None
        best_mask: np.ndarray | None = None
        best_score = float("inf")
        while not fitness.exhausted:
            attract = (tau**alpha) * (eta**beta)
            p = attract / (attract + (1.0 - tau) ** alpha)
            masks = repair_mask(self.rng.random((ants, d)) < p, self.rng, min_features=min_features)
            if m0 is not None and best_mask is None:
                masks[0] = m0
            scores = fitness.evaluate_batch(masks)
            i = int(np.argmin(scores))
            iter_best = masks[i].astype(float)
            if scores[i] < best_score or best_mask is None:
                best_score, best_mask = float(scores[i]), masks[i].copy()
            target = 0.5 * iter_best + 0.5 * best_mask.astype(float)
            tau = np.clip((1.0 - rho) * tau + rho * target, tau_min, tau_max)
        self.tau_ = tau.copy()
