"""Fitness for the optimisers, computed by inner cross-validation on training rows only.

Everything here receives the outer training rows and nothing else. The validation role and the
external cohort are never passed in, which `tests/test_proposed_leakage.py` checks.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold

from mmf_tmb.proposed.head import DEFAULT_HEAD, HeadConfig, decode, fit_predict
from mmf_tmb.proposed.normalize import BlockNormalizer


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def column_spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """|Spearman| of every column of x with y, vectorised."""
    rx = np.apply_along_axis(rankdata, 0, x)
    ry = rankdata(y)
    rx = rx - rx.mean(axis=0)
    ry = ry - ry.mean()
    denom = np.sqrt((rx**2).sum(axis=0) * (ry**2).sum())
    denom[denom == 0] = np.inf
    return np.abs(rx.T @ ry) / denom


def prefilter(x: np.ndarray, y: np.ndarray, blocks: list[slice], k: int) -> np.ndarray:
    """Top-k columns by |Spearman| with y, with k split across blocks in proportion to width.

    Fit on training rows only. Returns sorted column indices into x.
    """
    d = x.shape[1]
    if k >= d:
        return np.arange(d)
    score = column_spearman(x, y)
    keep = []
    for b in blocks:
        width = b.stop - b.start
        kb = max(1, int(round(k * width / d)))
        idx = np.arange(b.start, b.stop)
        keep.append(idx[np.argsort(-score[idx])[:kb]])
    return np.sort(np.concatenate(keep))


def block_heuristic(score: np.ndarray, blocks: list[slice]) -> np.ndarray:
    """Min-max |Spearman| inside each block, so no backbone dominates the ACO heuristic."""
    eta = np.zeros_like(score)
    for b in blocks:
        s = score[b]
        span = s.max() - s.min()
        eta[b] = (s - s.min()) / span if span > 0 else 0.5
    return np.clip(eta, 1e-3, 1.0)


@dataclass
class InnerFold:
    x_train: np.ndarray
    y_train: np.ndarray
    x_valid: np.ndarray
    y_valid: np.ndarray


def make_inner_folds(
    x: np.ndarray, y_log: np.ndarray, tmb_high: np.ndarray, blocks: list[slice], k: int, seed: int
) -> list[InnerFold]:
    """Patient-level stratified folds; each is normalised with its own training rows."""
    quintile = np.digitize(y_log, np.quantile(y_log, [0.2, 0.4, 0.6, 0.8]))
    strata = tmb_high.astype(int) * 5 + quintile
    counts = np.bincount(strata)
    strata = np.where(counts[strata] < k, tmb_high.astype(int), strata)  # rare strata: class only
    folds = []
    for tr, va in StratifiedKFold(k, shuffle=True, random_state=seed).split(x, strata):
        norm = BlockNormalizer(blocks).fit(x[tr])
        folds.append(InnerFold(norm.transform(x[tr]), y_log[tr], norm.transform(x[va]), y_log[va]))
    return folds


class InnerCV:
    """Scores a (mask, head config) pair by mean inner-fold MAE and Spearman in log space."""

    def __init__(self, folds: list[InnerFold], lam: float, max_epochs: int, seed: int):
        self.folds, self.lam, self.max_epochs, self.seed = folds, lam, max_epochs, seed
        self.n_calls = 0

    def score(self, mask: np.ndarray, cfg: HeadConfig = DEFAULT_HEAD) -> float:
        self.n_calls += 1
        maes, rhos = [], []
        for f in self.folds:
            (pred,) = fit_predict(
                f.x_train[:, mask], f.y_train, [f.x_valid[:, mask]], cfg,
                max_epochs=self.max_epochs, seed=self.seed,
            )  # fmt: skip
            maes.append(float(np.mean(np.abs(pred - f.y_valid))))
            rhos.append(spearman(pred, f.y_valid))
        return float(np.mean(maes) - 0.3 * np.mean(rhos) + self.lam * mask.mean())

    def mask_fitness(self, cfg: HeadConfig = DEFAULT_HEAD):
        return lambda mask: self.score(mask, cfg)

    def hyper_fitness(self, mask: np.ndarray):
        return lambda phi: self.score(mask, decode(phi))
