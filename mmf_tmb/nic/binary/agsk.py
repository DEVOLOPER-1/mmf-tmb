"""Adaptive Binary Gaining-Sharing Knowledge-based Algorithm (AGSK) for feature selection.

Upgrades fixed-parameter GSK with the CEC-2020 four-setting adaptive `(Kf, Kr)` probability pool,
heterogeneous per-individual knowledge rates `k_i`, `p = 0.05` senior group partitioning, and
Linear Population Size Reduction (LPSR). Continuous `[0, 1]` positions persist across generations
and binarise symmetrically around 0.5 via a sigmoid transfer.

References:
- Mohamed, A. W., Hadi, A. A., Mohamed, A. K. & Awad, N. H. Evaluating the performance of adaptive
  gainingSharing knowledge based algorithm on CEC 2020 benchmark problems. 2020 IEEE Congress on
  Evolutionary Computation (CEC), 1-8 (2020). doi:10.1109/CEC48606.2020.9185901
- Agrawal, P., Ganesh, T. & Mohamed, A. W. A novel binary gaining-sharing knowledge-based
  optimization algorithm for feature selection. Neural Computing and Applications 33, 5989-6008
  (2021). doi:10.1007/s00521-020-05375-8
- Mohamed, A. W., Hadi, A. A. & Mohamed, A. K. Gaining-sharing knowledge based algorithm for
  solving optimization problems: a novel nature-inspired algorithm. Int. J. Mach. Learn. Cybern.
  11, 1501-1529 (2020). doi:10.1007/s13042-019-01053-x
"""
from __future__ import annotations

import numpy as np

from mmf_tmb.nic.base import (
    BudgetedFitness,
    Optimizer,
    random_masks,
    repair_mask,
    sigmoid_binarize,
)

_KF_POOL = np.array([0.1, 1.0, 0.5, 1.0], dtype=np.float64)
_KR_POOL = np.array([0.2, 0.1, 0.9, 0.9], dtype=np.float64)
_INIT_KW_P = np.array([0.85, 0.05, 0.05, 0.05], dtype=np.float64)


class AdaptiveGSK(Optimizer):
    space_kind = "binary"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pos_: np.ndarray | None = None
        self.kw_p_: np.ndarray = _INIT_KW_P.copy()

    def _sample_k(self, n: int) -> np.ndarray:
        half = n // 2
        low = self.rng.random(half)
        high = np.ceil(20.0 * self.rng.random(n - half))
        k_vals = np.concatenate([low, high])
        self.rng.shuffle(k_vals)
        return k_vals

    def _search(self, fitness: BudgetedFitness, x0: np.ndarray | None) -> None:
        n_init = int(self.params.get("pop", 20))
        n_min = int(self.params.get("pop_min", min(12, n_init)))
        use_lpsr = bool(self.params.get("lpsr", self.budget >= 5 * n_init))
        density = float(self.params.get("init_density", 0.2))
        p_group = float(self.params.get("p", 0.05))
        adapt_c = float(self.params.get("adapt_c", 0.05))
        steepness = float(self.params.get("steepness", 10.0))
        min_features = int(self.params.get("min_features", 8))
        d = self.space.dim

        if self.pos_ is not None and self.pos_.shape[1] == d and len(self.pos_) >= 3:
            pos = self.pos_.copy()
            if len(pos) < n_init:
                extra = random_masks(n_init - len(pos), d, density, self.rng, min_features=min_features)
                pos = np.vstack([pos, extra.astype(float)])
            else:
                pos = pos[:n_init]
            masks = sigmoid_binarize(pos, self.rng, steepness=steepness, min_features=min_features)
        else:
            masks = random_masks(n_init, d, density, self.rng, min_features=min_features)
            pos = masks.astype(float)

        if x0 is not None:
            m0 = repair_mask(np.asarray(x0, dtype=bool), self.rng, min_features=min_features)[0]
            masks[0] = m0
            pos[0] = m0.astype(float)

        scores = fitness.evaluate_batch(masks)
        fin = np.isfinite(scores)
        if not np.any(fin):
            self.pos_ = pos.copy()
            return
        pos, scores = pos[fin], scores[fin]
        k_vals = self._sample_k(len(pos))
        kw_p = self.kw_p_.copy()

        while not fitness.exhausted:
            progress = min(1.0, fitness.n_evals / max(1, self.budget))
            order = np.argsort(scores)
            pos, scores, k_vals = pos[order], scores[order], k_vals[order]

            if use_lpsr:
                n_target = max(n_min, int(round(n_init + (n_min - n_init) * progress)))
                n_target = max(3, min(len(pos), n_target))
                if n_target < len(pos):
                    pos, scores, k_vals = pos[:n_target], scores[:n_target], k_vals[:n_target]

            n_cur = len(pos)
            top = max(1, int(round(p_group * n_cur)))
            idx = np.arange(n_cur)

            prev = pos[np.clip(idx - 1, 0, n_cur - 1)]
            nxt = pos[np.clip(idx + 1, 0, n_cur - 1)]
            if n_cur >= 3:
                prev[0], nxt[0] = pos[1], pos[2]
                prev[-1], nxt[-1] = pos[n_cur - 3], pos[n_cur - 2]

            peer_idx = self.rng.integers(0, n_cur, size=n_cur)
            rand_peer, peer_score = pos[peer_idx], scores[peer_idx]
            better_than_peer = (scores < peer_score)[:, None]
            junior_step = np.where(
                better_than_peer,
                (prev - nxt) + (pos - rand_peer),
                (prev - nxt) + (rand_peer - pos),
            )

            best = pos[self.rng.integers(0, top, size=n_cur)]
            worst = pos[self.rng.integers(n_cur - top, n_cur, size=n_cur)]
            lo = min(top, n_cur - top)
            mid_idx = self.rng.integers(lo, max(lo + 1, n_cur - top), size=n_cur)
            mid, mid_score = pos[mid_idx], scores[mid_idx]
            better_than_mid = (scores < mid_score)[:, None]
            senior_step = np.where(
                better_than_mid,
                (best - worst) + (pos - mid),
                (best - worst) + (mid - pos),
            )

            # Per-individual heterogeneous junior dimension count.
            d_junior_i = np.ceil(d * np.power(max(0.0, 1.0 - progress), k_vals)).astype(int)
            d_junior_i = np.clip(d_junior_i, 0, d)
            dim_ranks = np.argsort(self.rng.random((n_cur, d)), axis=1)
            junior_dims = dim_ranks < d_junior_i[:, None]

            setting_idx = self.rng.choice(len(_KF_POOL), size=n_cur, p=kw_p)
            kf_i = _KF_POOL[setting_idx][:, None]
            kr_i = _KR_POOL[setting_idx][:, None]
            take = self.rng.random((n_cur, d)) <= kr_i
            step = np.where(junior_dims, junior_step, senior_step)
            cand = np.where(take, np.clip(pos + kf_i * step, 0.0, 1.0), pos)
            cand_masks = sigmoid_binarize(
                cand, self.rng, steepness=steepness, min_features=min_features
            )

            cand_scores = fitness.evaluate_batch(cand_masks)
            fin_c = np.isfinite(cand_scores)
            if not np.any(fin_c):
                break

            deltas = np.where(fin_c, np.maximum(0.0, scores - cand_scores), 0.0)
            improved = fin_c & (cand_scores < scores)
            pos[improved] = cand[improved]
            scores[improved] = cand_scores[improved]

            if progress >= 0.10 and float(deltas.sum()) > 0.0:
                omega = np.array(
                    [float(deltas[setting_idx == s].sum()) for s in range(len(_KF_POOL))],
                    dtype=np.float64,
                )
                omega /= float(omega.sum())
                kw_p = (1.0 - adapt_c) * kw_p + adapt_c * omega
                floor = 0.05
                excess = np.maximum(kw_p - floor, 0.0)
                ex_sum = float(excess.sum())
                kw_p = floor + (1.0 - floor * len(kw_p)) * (
                    excess / ex_sum if ex_sum > 0.0 else np.full(len(kw_p), 1.0 / len(kw_p))
                )

        self.pos_ = pos.copy()
        self.kw_p_ = kw_p.copy()
