"""Two-stage Evolutionary Multi-Objective Feature Selection with Frequent Features Histogram (EMOFS).

Stage 1 runs `R` independent coarse multi-objective evolutionary runs under a cardinality box
constraint (`min_features <= #F <= max_features`) over `(predictive_loss, selected_fraction)`.
A Frequent Features Histogram (FFH) scores each feature by its Pareto-front survival across runs
(Eq. 4 of Asilian Bidgoli et al. 2023). Stage 2 runs fine multi-objective evolution inside the
shrunk top-`nff` prominent-feature subspace.

References:
- Asilian Bidgoli, A., Rahnamayan, S., Dehkharghanian, T., Riasatian, A. & Tizhoosh, H. R.
  Evolutionary computation in action: feature selection for deep embedding spaces of gigapixel
  pathology images. IEEE Trans. Evol. Comput. 27(1), 52-66 (2023).
  doi:10.1109/TEVC.2022.3178299
- Deb, K. & Jain, H. An evolutionary many-objective optimization algorithm using reference-point-
  based nondominated sorting approach, part I: solving problems with box constraints. IEEE Trans.
  Evol. Comput. 18(4), 577-601 (2014). doi:10.1109/TEVC.2013.2281535
"""
from __future__ import annotations

import numpy as np

from mmf_tmb.nic.base import BudgetedFitness, Optimizer, repair_mask
from mmf_tmb.nic.pareto import biobjective_from_scalar, pareto_select


def _repair_cardinality(
    masks: np.ndarray,
    active_cols: np.ndarray,
    min_features: int,
    max_features: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Enforce `min_f <= #F <= max_f` strictly within `active_cols` (Algorithm 1 repair)."""
    masks = np.atleast_2d(np.asarray(masks, dtype=bool)).copy()
    sub = masks[:, active_cols]
    d_sub = len(active_cols)
    min_f = max(1, min(int(min_features), d_sub))
    max_f = max(min_f, min(int(max_features), d_sub))

    sub = repair_mask(sub, rng, min_features=min_f)
    counts = sub.sum(axis=1)
    over = np.flatnonzero(counts > max_f)
    for row_idx in over:
        ef = int(counts[row_idx])
        lo = ef - max_f
        hi = max(lo + 1, ef - min_f + 1)
        rf = int(rng.integers(lo, hi))
        on = np.flatnonzero(sub[row_idx])
        drop = rng.choice(on, size=rf, replace=False)
        sub[row_idx, drop] = False

    out = np.zeros_like(masks, dtype=bool)
    out[:, active_cols] = sub
    return out


def _dedup_masks(masks: np.ndarray, obj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(obj[:, 0])
    masks, obj = masks[order], obj[order]
    seen: set[bytes] = set()
    keep: list[int] = []
    for i, row in enumerate(masks):
        key = np.packbits(row).tobytes()
        if key not in seen:
            seen.add(key)
            keep.append(i)
    idx = np.asarray(keep, dtype=int)
    return masks[idx], obj[idx]


class EvolutionaryMultiObjectiveFS(Optimizer):
    space_kind = "binary"

    def __init__(self, *args, heuristic: np.ndarray | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if heuristic is not None and len(heuristic) != self.space.dim:
            raise ValueError("heuristic length must equal the search dimension")
        self.heuristic = None if heuristic is None else np.clip(np.asarray(heuristic, dtype=float), 1e-6, 1.0)
        self.pop_: np.ndarray | None = None

    def _init_stage_pop(
        self,
        n: int,
        d: int,
        active_cols: np.ndarray,
        min_features: int,
        max_features: int,
        seed_mask: np.ndarray | None,
    ) -> np.ndarray:
        d_sub = len(active_cols)
        min_f = max(1, min(min_features, d_sub))
        max_f = max(min_f, min(max_features, d_sub))
        nfs = self.rng.integers(min_f, max_f + 1, size=n)

        pop = np.zeros((n, d), dtype=bool)
        if self.heuristic is not None:
            w = self.heuristic[active_cols]
            probs = w / float(w.sum())
        else:
            probs = None

        for i in range(n):
            k_i = int(nfs[i])
            if probs is not None and i < n // 2:
                picks = self.rng.choice(active_cols, size=k_i, replace=False, p=probs)
            else:
                picks = self.rng.choice(active_cols, size=k_i, replace=False)
            pop[i, picks] = True

        if seed_mask is not None:
            s0 = np.asarray(seed_mask, dtype=bool).copy()
            pop[0] = _repair_cardinality(s0[None, :], active_cols, min_f, max_f, self.rng)[0]
        return pop

    def _run_stage(
        self,
        fitness: BudgetedFitness,
        target_evals: int,
        active_cols: np.ndarray,
        n: int,
        min_features: int,
        max_features: int,
        p_cross: float,
        seed_mask: np.ndarray | None,
    ) -> np.ndarray:
        d = self.space.dim
        d_sub = len(active_cols)
        p_mut = min(0.25, 2.0 / max(1, d_sub))

        pop = self._init_stage_pop(n, d, active_cols, min_features, max_features, seed_mask)
        rem_init = min(n, max(0, target_evals - fitness.n_evals))
        if rem_init <= 0 or fitness.exhausted:
            return np.zeros((0, d), dtype=bool)
        init_batch = pop[:rem_init]
        scores = fitness.evaluate_batch(init_batch)
        fin = np.isfinite(scores)
        if not np.any(fin):
            return np.zeros((0, d), dtype=bool)

        pop = init_batch[fin]
        obj = biobjective_from_scalar(scores[fin], pop, fitness.sparsity_weight)
        pop, obj = _dedup_masks(pop, obj)
        sel, ranks, crowd = pareto_select(obj, min(n, len(pop)))
        pop, obj = pop[sel], obj[sel]

        while fitness.n_evals < target_evals and not fitness.exhausted:
            m = len(pop)
            if m == 0:
                break
            batch_size = min(n, target_evals - fitness.n_evals)
            if batch_size <= 0:
                break

            # Binary tournament on (Pareto rank asc, crowding distance desc).
            p1_a = self.rng.integers(0, m, size=batch_size)
            p1_b = self.rng.integers(0, m, size=batch_size)
            choose_a1 = (ranks[p1_a] < ranks[p1_b]) | (
                (ranks[p1_a] == ranks[p1_b]) & (crowd[p1_a] >= crowd[p1_b])
            )
            parents1 = pop[np.where(choose_a1, p1_a, p1_b)]

            p2_a = self.rng.integers(0, m, size=batch_size)
            p2_b = self.rng.integers(0, m, size=batch_size)
            choose_a2 = (ranks[p2_a] < ranks[p2_b]) | (
                (ranks[p2_a] == ranks[p2_b]) & (crowd[p2_a] >= crowd[p2_b])
            )
            parents2 = pop[np.where(choose_a2, p2_a, p2_b)]

            # One-point crossover within active_cols + bitwise mutation.
            sub1 = parents1[:, active_cols]
            sub2 = parents2[:, active_cols]
            cuts = self.rng.integers(1, max(2, d_sub), size=(batch_size, 1))
            col_idx = np.arange(d_sub)[None, :]
            do_cross = (self.rng.random((batch_size, 1)) < p_cross) & (col_idx >= cuts)
            child_sub = np.where(do_cross, sub2, sub1)
            flips = self.rng.random((batch_size, d_sub)) < p_mut
            child_sub = child_sub ^ flips

            children = np.zeros((batch_size, d), dtype=bool)
            children[:, active_cols] = child_sub
            children = _repair_cardinality(children, active_cols, min_features, max_features, self.rng)

            cand_scores = fitness.evaluate_batch(children)
            fin_c = np.isfinite(cand_scores)
            if not np.any(fin_c):
                break
            cand_obj = biobjective_from_scalar(
                cand_scores[fin_c], children[fin_c], fitness.sparsity_weight
            )
            pool_masks = np.vstack([pop, children[fin_c]])
            pool_obj = np.vstack([obj, cand_obj])
            pool_masks, pool_obj = _dedup_masks(pool_masks, pool_obj)
            sel, ranks, crowd = pareto_select(pool_obj, min(n, len(pool_masks)))
            pop, obj = pool_masks[sel], pool_obj[sel]

        self.pop_ = pop.copy()
        front0 = np.flatnonzero(ranks == 0)
        return pop[front0] if len(front0) > 0 else pop[:1]

    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        n = int(self.params.get("pop", 20))
        min_features = int(self.params.get("min_features", 8))
        p_cross = float(self.params.get("p_cross", 0.9))
        coarse_runs = int(self.params.get("coarse_runs", 3))
        d = self.space.dim
        cf = int(self.params.get("max_features", min(d, max(min_features * 2, int(round(0.30 * d))))))
        nff = int(self.params.get("nff", min(d, max(min_features * 2, int(round(0.35 * d))))))

        all_cols = np.arange(d, dtype=int)
        if self.budget < 6 * n or coarse_runs < 1 or d <= nff:
            self._run_stage(fitness, self.budget, all_cols, n, min_features, cf, p_cross, x0)
            return

        coarse_total = int(round(0.70 * self.budget))
        per_run = max(n, coarse_total // coarse_runs)
        fronts: list[np.ndarray] = []
        for r in range(coarse_runs):
            if fitness.exhausted:
                break
            target_r = min(coarse_total, (r + 1) * per_run)
            seed_r = x0 if r == 0 else None
            pf = self._run_stage(fitness, target_r, all_cols, n, min_features, cf, p_cross, seed_r)
            if len(pf) > 0:
                fronts.append(pf)

        if fitness.exhausted:
            return

        # Frequent Features Histogram (Eq. 4 of Asilian Bidgoli et al. 2023).
        r_eff = max(1, len(fronts))
        freq_score = np.zeros(d, dtype=np.float64)
        for pf in fronts:
            fr = pf.sum(axis=0).astype(np.float64)
            present = fr > 0
            freq_score[present] += 1.0 + fr[present] / float(r_eff)

        tie = 1e-4 * self.heuristic if self.heuristic is not None else 1e-6 * self.rng.random(d)
        top_cols = np.argsort(-(freq_score + tie))[: min(d, nff)]
        if fitness.best_x is not None:
            incumbent_cols = np.flatnonzero(np.asarray(fitness.best_x, dtype=bool))
            active_cols = np.unique(np.concatenate([top_cols, incumbent_cols]))
        else:
            active_cols = np.sort(top_cols)

        fine_max = len(active_cols)
        self._run_stage(
            fitness,
            self.budget,
            active_cols,
            n,
            min_features,
            fine_max,
            p_cross,
            fitness.best_x,
        )
