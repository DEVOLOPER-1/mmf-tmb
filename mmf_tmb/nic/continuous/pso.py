"""Particle Swarm Optimisation over the unit cube, with velocity clamping."""
from __future__ import annotations

import numpy as np

from mmf_tmb.nic.base import BudgetedFitness, Optimizer


class ParticleSwarm(Optimizer):
    space_kind = "continuous"

    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        n = int(self.params.get("pop", 12))
        w = float(self.params.get("w", 0.7))
        c1 = float(self.params.get("c1", 1.5))
        c2 = float(self.params.get("c2", 1.5))
        vmax = float(self.params.get("vmax", 0.2))
        d = self.space.dim
        pos = self.rng.random((n, d))
        if x0 is not None:
            pos[0] = x0
        vel = self.rng.uniform(-vmax, vmax, size=(n, d))
        pbest = pos.copy()
        pbest_score = np.array([fitness(p) for p in pos])
        while not fitness.exhausted:
            g = pbest[int(np.argmin(pbest_score))]
            r1, r2 = self.rng.random((n, d)), self.rng.random((n, d))
            vel = np.clip(w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (g - pos), -vmax, vmax)
            pos = np.clip(pos + vel, 0.0, 1.0)
            scores = np.array([fitness(p) for p in pos])
            better = scores < pbest_score
            pbest[better], pbest_score[better] = pos[better], scores[better]
