"""Fitness for the optimisers, computed by inner cross-validation on training rows only.

Everything here receives the outer training rows and nothing else. The validation role and the
external cohort are never passed in, which `tests/test_proposed_leakage.py` checks.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold

from mmf_tmb.proposed.head import (
    DEFAULT_HEAD,
    HeadConfig,
    _internal_val_split,
    decode,
    fit_predict,
    fit_predict_batched,
)
from mmf_tmb.proposed.normalize import BlockNormalizer

SMALL_BLOCK_EXEMPT_WIDTH = 32  # HoVer-Net (20-d) is never truncated by proportional pre-filtering
ORGAN_CENTERED_EVAL_COHORTS = frozenset({"TCGA-UCEC", "TCGA-CESC"})


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0
    value = float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
    return value if np.isfinite(value) else 0.0


def column_spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """|Spearman| of every column of x with y, fully vectorised via scipy rankdata(axis=0)."""
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    if len(y64) < 3:
        return np.zeros(x64.shape[1], dtype=np.float64)
    rx = rankdata(x64, axis=0)
    ry = rankdata(y64)
    rx = rx - rx.mean(axis=0, keepdims=True)
    ry = ry - ry.mean()
    denom = np.sqrt((rx**2).sum(axis=0) * (ry**2).sum())
    denom = np.where(denom == 0, np.inf, denom)
    return np.abs(rx.T @ ry) / denom


def within_cohort_spearman(
    x: np.ndarray, y: np.ndarray, cohort: np.ndarray | None = None
) -> np.ndarray:
    """Sample-weighted mean |Spearman| computed strictly within each cohort.

    Prevents organ-identity features (high correlation across organs, zero correlation within any
    organ) from dominating pre-filtering and ACO heuristics on multi-organ Track D.
    """
    if cohort is None:
        return column_spearman(x, y)
    cohorts = np.asarray(cohort, dtype=str)
    unique = np.unique(cohorts)
    if len(unique) <= 1:
        return column_spearman(x, y)
    num = np.zeros(x.shape[1], dtype=np.float64)
    total_w = 0.0
    for c in unique:
        idx = np.flatnonzero(cohorts == c)
        if len(idx) < 5:
            continue
        w = float(len(idx))
        num += w * column_spearman(x[idx], y[idx])
        total_w += w
    if total_w == 0.0:
        return column_spearman(x, y)
    return num / total_w


def prefilter(
    x: np.ndarray,
    y: np.ndarray,
    blocks: list[slice],
    k: int,
    cohort: np.ndarray | None = None,
) -> np.ndarray:
    """Top-k columns by within-cohort |Spearman| with y, preserving small blocks (width <= 32).

    Small blocks (e.g. HoVer-Net 20-d) are exempt from proportional truncation so all 20 nuclear
    features enter NIC search. Remaining budget is split proportionally across wide blocks.
    Fit on training rows only. Returns sorted column indices into x.
    """
    d = x.shape[1]
    if k >= d:
        return np.arange(d)
    score = within_cohort_spearman(x, y, cohort)
    small = [b for b in blocks if (b.stop - b.start) <= SMALL_BLOCK_EXEMPT_WIDTH]
    wide = [b for b in blocks if (b.stop - b.start) > SMALL_BLOCK_EXEMPT_WIDTH]
    small_total = sum(b.stop - b.start for b in small)
    wide_total = sum(b.stop - b.start for b in wide)
    k_wide = max(len(wide), k - small_total) if wide else 0

    keep = [np.arange(b.start, b.stop) for b in small]
    for b in wide:
        width = b.stop - b.start
        kb = min(width, max(1, int(round(k_wide * width / max(1, wide_total)))))
        idx = np.arange(b.start, b.stop)
        keep.append(idx[np.argsort(-score[idx])[:kb]])
    return np.sort(np.concatenate(keep))


def block_heuristic(score: np.ndarray, blocks: list[slice]) -> np.ndarray:
    """Min-max |Spearman| inside each block, so no backbone dominates the ACO heuristic."""
    eta = np.zeros_like(score, dtype=np.float64)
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
    cohort_train: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=str))
    cohort_valid: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=str))
    cohort_fit: np.ndarray | None = None
    cohort_es: np.ndarray | None = None
    train_indices: np.ndarray | None = None
    fit_indices: np.ndarray | None = None
    valid_indices: np.ndarray | None = None
    x_fit: np.ndarray | None = None
    y_fit: np.ndarray | None = None
    x_es: np.ndarray | None = None
    y_es: np.ndarray | None = None


def make_inner_folds(
    x: np.ndarray,
    y_log: np.ndarray,
    tmb_high: np.ndarray,
    blocks: list[slice],
    k: int,
    seed: int,
    *,
    cohort: np.ndarray | None = None,
    block_names: list[str] | None = None,
    cols: np.ndarray | None = None,
) -> list[InnerFold]:
    """Patient-level stratified folds; each normalises full blocks on its own training rows.

    When `cohort` has multiple organs, stratifies by `cohort x tmb_high` (falling back to
    `tmb_high x quintile` on single-cohort runs). Pre-splits each inner training fold 85/15 for
    leak-free early stopping inside `InnerCV`. If `cols` is given, `BlockNormalizer` is fit on
    the full `x` before slicing `[:, cols]` so per-feature scaling is invariant to pre-filtering.
    """
    high_int = tmb_high.astype(int)
    if cohort is not None and len(np.unique(cohort)) > 1:
        _, c_ids = np.unique(cohort, return_inverse=True)
        strata = c_ids * 2 + high_int
    else:
        quintile = np.digitize(y_log, np.quantile(y_log, [0.2, 0.4, 0.6, 0.8]))
        strata = high_int * 5 + quintile
    counts = np.bincount(strata)
    strata = np.where(counts[strata] < k, high_int, strata)
    if np.bincount(strata).min() < k:
        strata = np.zeros(len(y_log), dtype=int)

    folds = []
    for f_idx, (tr, va) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(x, strata)):
        norm = BlockNormalizer(blocks, block_names=block_names, alpha_hover=1.0).fit(x[tr])
        z_tr = norm.transform(x[tr])
        z_va = norm.transform(x[va])
        if cols is not None:
            z_tr = z_tr[:, cols]
            z_va = z_va[:, cols]
        fit_i, es_i = _internal_val_split(y_log[tr], seed + 17 * f_idx)
        folds.append(
            InnerFold(
                x_train=z_tr,
                y_train=y_log[tr],
                x_valid=z_va,
                y_valid=y_log[va],
                cohort_train=np.asarray(cohort, dtype=str)[tr] if cohort is not None else np.full(len(tr), "UNKNOWN"),
                cohort_valid=np.asarray(cohort, dtype=str)[va] if cohort is not None else np.full(len(va), "UNKNOWN"),
                cohort_fit=(np.asarray(cohort, dtype=str)[tr][fit_i] if cohort is not None else np.full(len(fit_i), "UNKNOWN")),
                cohort_es=(np.asarray(cohort, dtype=str)[tr][es_i] if cohort is not None else np.full(len(es_i), "UNKNOWN")),
                train_indices=tr,
                fit_indices=tr[fit_i],
                valid_indices=va,
                x_fit=z_tr[fit_i],
                y_fit=y_log[tr][fit_i],
                x_es=z_tr[es_i],
                y_es=y_log[tr][es_i],
            )
        )
    return folds


class _MaskFitnessObj:
    def __init__(self, cv: InnerCV, cfg: HeadConfig):
        self._cv = cv
        self._cfg = cfg

    @property
    def sparsity_weight(self) -> float:
        return float(self._cv.lam)

    def __call__(self, mask: np.ndarray) -> float:
        return self._cv.score(mask, self._cfg)

    def batch(self, masks: np.ndarray) -> np.ndarray:
        return self._cv.batch_masks(masks, self._cfg)


class _HyperFitnessObj:
    def __init__(self, cv: InnerCV, mask: np.ndarray):
        self._cv = cv
        self._mask = mask

    def __call__(self, phi: np.ndarray) -> float:
        return self._cv.score(self._mask, decode(phi, has_hovernet=self._cv.has_hovernet))

    def batch(self, phis: np.ndarray) -> np.ndarray:
        cfgs = [decode(p, has_hovernet=self._cv.has_hovernet) for p in phis]
        return self._cv.batch_cfgs(self._mask, cfgs)


class _JointFitnessObj:
    def __init__(self, cv: InnerCV):
        self._cv = cv

    @property
    def sparsity_weight(self) -> float:
        return float(self._cv.lam)

    def __call__(self, mask: np.ndarray, phi: np.ndarray) -> float:
        return self._cv.score(mask, decode(phi, has_hovernet=self._cv.has_hovernet))

    def batch_mask(self, masks: np.ndarray, phi: np.ndarray) -> np.ndarray:
        return self._cv.batch_masks(masks, decode(phi, has_hovernet=self._cv.has_hovernet))

    def batch_hyper(self, mask: np.ndarray, phis: np.ndarray) -> np.ndarray:
        cfgs = [decode(p, has_hovernet=self._cv.has_hovernet) for p in phis]
        return self._cv.batch_cfgs(mask, cfgs)


class InnerCV:
    """Scores (mask, head config) pairs by mean inner-fold MAE and Spearman in log space.

    Supports both single-candidate `score()` and GPU/CPU-batched population evaluation via
    `fit_predict_batched`.
    """

    def __init__(
        self,
        folds: list[InnerFold],
        lam: float,
        max_epochs: int,
        seed: int,
        *,
        has_hovernet: bool = False,
        hovernet_slice: slice | None = None,
        search_objective: str = "organ_centered",
        loss: str = "huber",
        huber_delta: float = 1.0,
        fm_only_mask: bool = False,
    ):
        self.folds = folds
        self.lam = lam
        self.max_epochs = max_epochs
        self.seed = seed
        self.has_hovernet = has_hovernet
        self.hovernet_slice = hovernet_slice
        if search_objective not in {"ucec_only", "organ_centered", "pooled_stratified"}:
            raise ValueError(f"Unknown search objective: {search_objective}")
        self.search_objective = search_objective
        self.loss = loss
        self.huber_delta = huber_delta
        self.fm_only_mask = fm_only_mask
        self.n_fm = folds[0].x_train.shape[1] - (20 if hovernet_slice is not None else 0)
        self.n_calls = 0

        self._cohort_means: list[dict[str, float]] = []
        self._global_means: list[float] = []
        self._x_fit = [f.x_fit if f.x_fit is not None else f.x_train for f in folds]
        self._y_fit = []
        self._y_es = []
        for f, y_fit, y_es in zip(
            folds,
            [f.y_fit if f.y_fit is not None else f.y_train for f in folds],
            [f.y_es if f.y_es is not None else f.y_valid for f in folds],
            strict=True,
        ):
            labels_fit = f.cohort_fit if f.cohort_fit is not None else f.cohort_train
            means = {
                str(c): float(np.mean(y_fit[labels_fit == c]))
                for c in np.unique(labels_fit)
                if np.any(labels_fit == c)
            }
            global_mean = float(np.mean(y_fit))
            self._cohort_means.append(means)
            self._global_means.append(global_mean)
            self._y_fit.append(
                np.asarray(y_fit) - np.array([means.get(str(c), global_mean) for c in labels_fit])
                if search_objective == "organ_centered" else np.asarray(y_fit)
            )
            labels_es = f.cohort_es if f.cohort_es is not None else f.cohort_train
            self._y_es.append(
                np.asarray(y_es) - np.array([means.get(str(c), global_mean) for c in labels_es])
                if search_objective == "organ_centered" else np.asarray(y_es)
            )
        self._x_es = [f.x_es if f.x_es is not None else f.x_valid for f in folds]
        self._x_val = [f.x_valid for f in folds]

    def _full_mask(self, mask: np.ndarray) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)
        if self.hovernet_slice is None or not self.fm_only_mask:
            return mask
        full = np.ones(self.folds[0].x_train.shape[1], dtype=bool)
        full[: self.n_fm] = mask
        return full

    def _apply_alpha(self, x: np.ndarray, alpha: float) -> np.ndarray:
        if self.hovernet_slice is None or abs(alpha - 1.0) < 1e-9:
            return x
        out = x.copy()
        out[:, self.hovernet_slice] *= float(alpha)
        return out

    def _score_preds(self, fold_preds: list[np.ndarray], mask: np.ndarray) -> float:
        maes, rhos = [], []
        for fold_idx, (pred, f) in enumerate(zip(fold_preds, self.folds, strict=True)):
            if self.search_objective == "organ_centered":
                pred = pred + np.array([
                    self._cohort_means[fold_idx].get(str(c), self._global_means[fold_idx])
                    for c in f.cohort_valid
                ])
            if self.search_objective == "ucec_only":
                valid = f.cohort_valid == "TCGA-UCEC"
                if not valid.any():
                    continue
                pred, truth = pred[valid], f.y_valid[valid]
                maes.append(float(np.mean(np.abs(pred - truth))))
                rhos.append(spearman(pred, truth))
            elif self.search_objective == "organ_centered":
                for cohort_name in np.unique(f.cohort_valid):
                    if cohort_name not in ORGAN_CENTERED_EVAL_COHORTS:
                        continue
                    idx = f.cohort_valid == cohort_name
                    truth, cohort_pred = f.y_valid[idx], pred[idx]
                    if len(truth) < 2 or np.ptp(truth) == 0:
                        continue
                    maes.append(float(np.mean(np.abs(cohort_pred - truth))))
                    if np.ptp(cohort_pred) > 0:
                        rhos.append(spearman(cohort_pred, truth))
            else:
                maes.append(float(np.mean(np.abs(pred - f.y_valid))))
                rhos.append(spearman(pred, f.y_valid))
        if not maes:
            return float("inf")
        rho = float(np.mean(rhos)) if rhos else 0.0
        return float(np.mean(maes) - 0.3 * rho + self.lam * float(np.mean(mask)))

    def score(self, mask: np.ndarray, cfg: HeadConfig = DEFAULT_HEAD) -> float:
        self.n_calls += 1
        mask = np.asarray(mask, dtype=bool)
        full_mask = self._full_mask(mask)
        maes, rhos = [], []
        for fold_idx, f in enumerate(self.folds):
            x_tr = self._apply_alpha(f.x_fit if f.x_fit is not None else f.x_train, cfg.alpha_hover)
            y_tr = self._y_fit[fold_idx]
            x_es = self._apply_alpha(f.x_es, cfg.alpha_hover) if f.x_es is not None else None
            val_arg = (x_es[:, full_mask], self._y_es[fold_idx]) if (x_es is not None and f.y_es is not None) else None
            x_va = self._apply_alpha(f.x_valid, cfg.alpha_hover)
            cfg = replace(cfg, loss=self.loss, huber_delta=self.huber_delta)
            (pred,) = fit_predict(
                x_tr[:, full_mask],
                y_tr,
                [x_va[:, full_mask]],
                cfg,
                val=val_arg,
                max_epochs=self.max_epochs,
                seed=self.seed,
            )
            if self.search_objective == "organ_centered":
                pred += np.array([
                    self._cohort_means[fold_idx].get(str(c), self._global_means[fold_idx])
                    for c in f.cohort_valid
                ])
            if self.search_objective == "ucec_only":
                valid = f.cohort_valid == "TCGA-UCEC"
                if valid.any():
                    maes.append(float(np.mean(np.abs(pred[valid] - f.y_valid[valid]))))
                    rhos.append(spearman(pred[valid], f.y_valid[valid]))
            elif self.search_objective == "organ_centered":
                for c in np.unique(f.cohort_valid):
                    if c not in ORGAN_CENTERED_EVAL_COHORTS:
                        continue
                    idx = f.cohort_valid == c
                    if idx.sum() >= 2 and np.ptp(f.y_valid[idx]) > 0:
                        maes.append(float(np.mean(np.abs(pred[idx] - f.y_valid[idx]))))
                        if np.ptp(pred[idx]) > 0:
                            rhos.append(spearman(pred[idx], f.y_valid[idx]))
            else:
                maes.append(float(np.mean(np.abs(pred - f.y_valid))))
                rhos.append(spearman(pred, f.y_valid))
        if not maes:
            return float("inf")
        if self.search_objective == "pooled_stratified":
            return float(np.mean(maes) - 0.3 * np.mean(rhos) + self.lam * float(mask.mean()))
        return float(np.mean(maes) - 0.3 * (np.mean(rhos) if rhos else 0.0) + self.lam * float(mask.mean()))
        return float(np.mean(maes) - 0.3 * np.mean(rhos) + self.lam * float(mask.mean()))

    def batch_masks(self, masks: np.ndarray, cfg: HeadConfig = DEFAULT_HEAD) -> np.ndarray:
        masks = np.asarray(masks, dtype=bool)
        self.n_calls += len(masks)
        full_masks = np.asarray([self._full_mask(mask) for mask in masks], dtype=bool)
        cfgs = [cfg] * len(masks)
        cfgs = [replace(c, loss=self.loss, huber_delta=self.huber_delta) for c in cfgs]
        all_preds = fit_predict_batched(
            self._x_fit,
            self._y_fit,
            self._x_es,
            self._y_es,
            self._x_val,
            full_masks,
            cfgs,
            max_epochs=self.max_epochs,
            seed=self.seed,
            hovernet_slice=self.hovernet_slice,
        )
        return np.array(
            [self._score_preds(fp, masks[i]) for i, fp in enumerate(all_preds)], dtype=np.float64
        )

    def batch_cfgs(self, mask: np.ndarray, cfgs: list[HeadConfig]) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)
        full_mask = self._full_mask(mask)
        self.n_calls += len(cfgs)
        masks = np.repeat(full_mask[None, :], len(cfgs), axis=0)
        cfgs = [replace(c, loss=self.loss, huber_delta=self.huber_delta) for c in cfgs]
        all_preds = fit_predict_batched(
            self._x_fit,
            self._y_fit,
            self._x_es,
            self._y_es,
            self._x_val,
            masks,
            cfgs,
            max_epochs=self.max_epochs,
            seed=self.seed,
            hovernet_slice=self.hovernet_slice,
        )
        return np.array([self._score_preds(fp, mask) for fp in all_preds], dtype=np.float64)

    def mask_fitness(self, cfg: HeadConfig = DEFAULT_HEAD):
        return _MaskFitnessObj(self, cfg)

    def hyper_fitness(self, mask: np.ndarray):
        return _HyperFitnessObj(self, np.asarray(mask, dtype=bool))

    def joint_fitness(self):
        return _JointFitnessObj(self)
