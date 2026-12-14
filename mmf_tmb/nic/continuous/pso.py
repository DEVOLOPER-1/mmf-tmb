"""Inertia-weighted Particle Swarm Optimisation over the unit cube, with velocity clamping.

Persists swarm state (pos_, vel_, pbest_) across bilevel cycles so Stage B warm-starts cleanly
instead of discarding swarm momentum when the feature mask updates.

References:
- Kennedy, J. & Eberhart, R. Particle swarm optimization. Proc. ICNN'95 4, 1942-1948 (1995).
  doi:10.1109/ICNN.1995.488968
- Shi, Y. & Eberhart, R. A modified particle swarm optimizer. Proc. IEEE ICEC, 69-73 (1998).
  doi:10.1109/ICEC.1998.699146
"""
from __future__ import annotations

import numpy as np

from mmf_tmb.nic.base import BudgetedFitness, Optimizer


class ParticleSwarm(Optimizer):
    space_kind = "continuous"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pos_: np.ndarray | None = None
        self.vel_: np.ndarray | None = None
        self.pbest_: np.ndarray | None = None

    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        n = int(self.params.get("pop", 12))
        w = float(self.params.get("w", 0.7))
        c1 = float(self.params.get("c1", 1.5))
        c2 = float(self.params.get("c2", 1.5))
        vmax = float(self.params.get("vmax", 0.2))
        d = self.space.dim

        if (
            self.pos_ is not None
            and self.vel_ is not None
            and self.pbest_ is not None
            and self.pos_.shape == (n, d)
        ):
            pos = self.pos_.copy()
            vel = self.vel_.copy()
            pbest = self.pbest_.copy()
            if x0 is not None:
                x0_c = np.clip(np.asarray(x0, dtype=float), 0.0, 1.0)
                pos[0] = x0_c
                pbest[0] = x0_c
            pbest_score = fitness.evaluate_batch(pbest)
        else:
            pos = self.rng.random((n, d))
            if x0 is not None:
                pos[0] = np.clip(np.asarray(x0, dtype=float), 0.0, 1.0)
            vel = self.rng.uniform(-vmax, vmax, size=(n, d))
            pbest = pos.copy()
            pbest_score = fitness.evaluate_batch(pos)

        while not fitness.exhausted:
            g = pbest[int(np.argmin(pbest_score))]
            r1, r2 = self.rng.random((n, d)), self.rng.random((n, d))
            vel = np.clip(w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (g - pos), -vmax, vmax)
            pos = np.clip(pos + vel, 0.0, 1.0)
            scores = fitness.evaluate_batch(pos)
            better = scores < pbest_score
            pbest[better], pbest_score[better] = pos[better], scores[better]

        self.pos_ = pos.copy()
        self.vel_ = vel.copy()
        self.pbest_ = pbest.copy()
