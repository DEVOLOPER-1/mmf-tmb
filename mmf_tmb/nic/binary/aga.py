"""Adaptive Genetic Algorithm (AGA) with linearly increasing mutation and top-2 elitism.

Combines rank-scaled roulette-wheel parent selection, double-point/uniform hybrid crossover
(p_cross = 0.8), a linearly increasing mutation schedule (ramping from 0.01 to 0.04 at d <= 200
and dimension-scaled above 200 to prevent density explosion), top-2 elitism without redundant
re-evaluation, and optional filter-guided initial population seeding.

References:
- Roy, A., Saha, P., Gautam, N., Schwenker, F. & Sarkar, R. Adaptive genetic algorithm based deep
  feature selector for cancer detection in lung histopathological images. Scientific Reports 15,
  4803 (2025). doi:10.1038/s41598-025-86362-8
- Do, D. T., Yang, M.-R., Lam, L. H. T., Le, N. Q. K. & Wu, Y.-W. Improving MGMT methylation
  status prediction of glioblastoma through optimizing radiomics features using genetic algorithm-
  based machine learning approach. Scientific Reports 12, 13412 (2022).
  doi:10.1038/s41598-022-17707-w
- Almugren, N. & Alshamlan, H. A survey on hybrid feature selection methods in microarray gene
  expression data for cancer classification. IEEE Access 7, 78533-78548 (2019).
  doi:10.1109/ACCESS.2019.2922987
"""
from __future__ import annotations

import numpy as np

from mmf_tmb.nic.base import BudgetedFitness, Optimizer, random_masks, repair_mask


class AdaptiveGeneticAlgorithm(Optimizer):
    space_kind = "binary"

    def __init__(self, *args, heuristic: np.ndarray | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if heuristic is not None and len(heuristic) != self.space.dim:
            raise ValueError("heuristic length must equal the search dimension")
        self.heuristic = None if heuristic is None else np.clip(np.asarray(heuristic, dtype=float), 1e-6, 1.0)
        self.pop_: np.ndarray | None = None

    def _init_population(self, n: int, d: int, density: float, min_features: int) -> np.ndarray:
        if self.heuristic is None:
            return random_masks(n, d, density, self.rng, min_features=min_features)
        half = n // 2
        w = self.heuristic / max(1e-12, float(self.heuristic.mean()))
        probs = np.clip(density * w, 0.01, 0.95)
        guided = self.rng.random((half, d)) < probs[None, :]
        uniform = self.rng.random((n - half, d)) < density
        return repair_mask(np.vstack([guided, uniform]), self.rng, min_features=min_features)

    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        n = int(self.params.get("pop", 20))
        density = float(self.params.get("init_density", 0.2))
        p_cross = float(self.params.get("p_cross", 0.8))
        min_features = int(self.params.get("min_features", 8))
        d = self.space.dim
        p_mut_min = float(self.params.get("p_mut_min", min(0.01, 2.0 / d)))
        p_mut_max = float(self.params.get("p_mut_max", min(0.04, 8.0 / d)))
        n_elite = min(2, max(1, n - 1))

        if self.pop_ is not None and self.pop_.shape == (n, d):
            pop = self.pop_.copy()
        else:
            pop = self._init_population(n, d, density, min_features)
        if x0 is not None:
            pop[0] = repair_mask(np.asarray(x0, dtype=bool), self.rng, min_features=min_features)[0]

        scores = fitness.evaluate_batch(pop)
        col_grid = np.arange(d)[None, :]

        while not fitness.exhausted:
            order = np.argsort(scores)
            elites = pop[order[:n_elite]].copy()
            elite_scores = scores[order[:n_elite]].copy()

            # Rank-scaled roulette-wheel selection (positive probabilities for any loss scale).
            ranks = np.empty(n, dtype=np.float64)
            ranks[order] = np.arange(n, dtype=np.float64)
            weights = (n - ranks).astype(np.float64)
            probs = weights / float(weights.sum())

            n_child = n - n_elite
            p1_idx = self.rng.choice(n, size=n_child, replace=True, p=probs)
            p2_idx = self.rng.choice(n, size=n_child, replace=True, p=probs)
            p1, p2 = pop[p1_idx], pop[p2_idx]

            # Hybrid crossover: 50% double-point segment swap (Do et al. 2022), 50% uniform (Roy et al. 2025).
            do_cross = self.rng.random((n_child, 1)) < p_cross
            use_two_pt = self.rng.random((n_child, 1)) < 0.5
            pts = np.sort(self.rng.integers(0, max(1, d), size=(n_child, 2)), axis=1)
            two_pt_mask = (col_grid >= pts[:, :1]) & (col_grid < pts[:, 1:])
            unif_mask = self.rng.random((n_child, d)) < 0.5
            swap = do_cross & np.where(use_two_pt, two_pt_mask, unif_mask)
            children = np.where(swap, p2, p1)

            # Linearly increasing adaptive mutation rate (Roy et al. 2025 Table 8).
            progress = min(1.0, fitness.n_evals / max(1, self.budget))
            p_mut = p_mut_min + (p_mut_max - p_mut_min) * progress
            flips = self.rng.random((n_child, d)) < p_mut
            children = repair_mask(children ^ flips, self.rng, min_features=min_features)

            child_scores = fitness.evaluate_batch(children)
            fin = np.isfinite(child_scores)
            if not np.any(fin):
                break

            pop = np.vstack([elites, children])
            scores = np.concatenate([elite_scores, child_scores])

        self.pop_ = pop.copy()
