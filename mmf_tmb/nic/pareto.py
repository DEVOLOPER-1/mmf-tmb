"""Shared multi-objective Pareto utilities for binary feature-selection optimisers.

Implements fast non-dominated sorting (priority_set_1, priority_set_2, ...) and crowding-distance
truncation for minimisation objectives, plus zero-extra-call bi-objective decomposition from
scalarised fitness values.

References:
- Deb, K., Pratap, A., Agarwal, S. & Meyarivan, T. A fast and elitist multiobjective genetic
  algorithm: NSGA-II. IEEE Trans. Evol. Comput. 6(2), 182-197 (2002).
  doi:10.1109/4235.996017
- Sharma, R., Sharma, K. & Bala, M. Efficient feature selection for histopathological image
  classification with improved multi-objective WOA. Scientific Reports 14, 25163 (2024).
  doi:10.1038/s41598-024-75842-y
"""
from __future__ import annotations

import numpy as np


def biobjective_from_scalar(
    scores: np.ndarray,
    masks: np.ndarray,
    sparsity_weight: float = 0.0,
) -> np.ndarray:
    """Decompose scalar scores into (predictive_loss, selected_fraction) with zero extra calls."""
    scores_arr = np.asarray(scores, dtype=np.float64)
    masks_arr = np.atleast_2d(np.asarray(masks, dtype=bool))
    frac = masks_arr.mean(axis=1, dtype=np.float64)
    loss = np.where(np.isfinite(scores_arr), scores_arr - float(sparsity_weight) * frac, np.inf)
    return np.column_stack([loss, frac])


def non_dominated_sort(obj: np.ndarray) -> list[np.ndarray]:
    """Partition rows of `obj` (minimisation) into non-dominated priority fronts."""
    obj = np.atleast_2d(np.asarray(obj, dtype=np.float64))
    n = len(obj)
    if n == 0:
        return []

    finite_row = np.all(np.isfinite(obj), axis=1)
    finite_idx = np.flatnonzero(finite_row)
    inf_idx = np.flatnonzero(~finite_row)

    fronts: list[np.ndarray] = []
    if len(finite_idx) > 0:
        sub = obj[finite_idx]
        m = len(finite_idx)
        # p dominates q iff sub[p] <= sub[q] in all objectives and strictly < in at least one.
        le = sub[:, None, :] <= sub[None, :, :]
        lt = sub[:, None, :] < sub[None, :, :]
        dom_mat = np.all(le, axis=2) & np.any(lt, axis=2)
        dom_count = dom_mat.sum(axis=0).astype(int)
        dominated_by = [np.flatnonzero(dom_mat[i]) for i in range(m)]

        current = np.flatnonzero(dom_count == 0)
        while len(current) > 0:
            fronts.append(finite_idx[current])
            nxt: list[int] = []
            for p in current:
                for q in dominated_by[p]:
                    dom_count[q] -= 1
                    if dom_count[q] == 0:
                        nxt.append(int(q))
            current = np.array(nxt, dtype=int)

    if len(inf_idx) > 0:
        fronts.append(inf_idx)
    return fronts


def crowding_distance(obj: np.ndarray, front: np.ndarray) -> np.ndarray:
    """Compute crowding distance for each member of a single Pareto front."""
    front = np.asarray(front, dtype=int)
    k = len(front)
    if k == 0:
        return np.empty(0, dtype=np.float64)
    if k <= 2:
        return np.full(k, np.inf, dtype=np.float64)

    sub = np.asarray(obj[front], dtype=np.float64)
    dist = np.zeros(k, dtype=np.float64)
    for m in range(sub.shape[1]):
        order = np.argsort(sub[:, m])
        vals = sub[order, m]
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = vals[-1] - vals[0]
        if not np.isfinite(span) or span <= 0.0:
            continue
        dist[order[1:-1]] += (vals[2:] - vals[:-2]) / span
    return dist


def pareto_select(obj: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select `k` indices front-by-front, truncating the boundary front by crowding distance.

    Returns `(selected_idx, front_rank, crowding)` aligned with `selected_idx`.
    """
    obj = np.atleast_2d(np.asarray(obj, dtype=np.float64))
    n = len(obj)
    k = min(int(k), n)
    if k <= 0:
        empty_i = np.empty(0, dtype=int)
        return empty_i, empty_i, np.empty(0, dtype=np.float64)

    fronts = non_dominated_sort(obj)
    sel_idx: list[int] = []
    sel_rank: list[int] = []
    sel_crowd: list[float] = []

    for rank, front in enumerate(fronts):
        cd = crowding_distance(obj, front)
        rem = k - len(sel_idx)
        if len(front) <= rem:
            sel_idx.extend(int(i) for i in front)
            sel_rank.extend([rank] * len(front))
            sel_crowd.extend(float(c) for c in cd)
        else:
            # Prefer larger crowding distance; break ties by lower first objective (predictive loss).
            tie = np.asarray(obj[front, 0], dtype=np.float64)
            order = np.lexsort((tie, -cd))[:rem]
            sel_idx.extend(int(front[i]) for i in order)
            sel_rank.extend([rank] * rem)
            sel_crowd.extend(float(cd[i]) for i in order)
            break

    return (
        np.asarray(sel_idx, dtype=int),
        np.asarray(sel_rank, dtype=int),
        np.asarray(sel_crowd, dtype=np.float64),
    )


def roulette_leaders(
    front_obj: np.ndarray,
    crowding: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Pick `count` leader indices from a Pareto front by crowding diversity and accuracy rank.

    Boundary points receive `2 * max_finite` crowding weight, then weights are scaled by
    `1 / (1 + rank_f1)` so extreme-sparse high-error points do not dominate leader selection
    while diverse low-error non-dominated leaders stay active.
    """
    front_obj = np.atleast_2d(np.asarray(front_obj, dtype=np.float64))
    m = len(front_obj)
    if m == 0:
        raise ValueError("front_obj must be non-empty")
    if m == 1:
        return np.zeros(count, dtype=int)

    cd = np.asarray(crowding, dtype=np.float64).copy()
    finite = np.isfinite(cd)
    cap = float(2.0 * cd[finite].max()) if np.any(finite) and cd[finite].max() > 0 else 1.0
    cd = np.where(finite, np.maximum(cd, 1e-6), cap)

    order_f1 = np.argsort(front_obj[:, 0])
    rank_f1 = np.empty(m, dtype=np.float64)
    rank_f1[order_f1] = np.arange(m, dtype=np.float64)

    weights = cd / (1.0 + rank_f1)
    total = float(weights.sum())
    probs = weights / total if (np.isfinite(total) and total > 0.0) else np.full(m, 1.0 / m)
    return rng.choice(m, size=count, replace=True, p=probs).astype(int)
