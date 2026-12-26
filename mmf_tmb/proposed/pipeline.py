"""Run one benchmark arm under Track D.

For each outer development fold: fit the pre-filter and normaliser on the fold's training rows,
search (if the arm has a search) with cohort-stratified inner-CV fitness, train the head using an
internal 85/15 early-stopping split (leaving `role == "validation"` untouched during 5-fold CV),
and predict the held-out fold. Then repeat once on all development patients, early-stopping on the
141 `validation` patients, and predict the external cohort once. CPTAC rows never enter fitting,
pre-filtering, normalisation, or search.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import polars as pl

from mmf_tmb.nic import SearchSpace, make
from mmf_tmb.nic.bilevel import run_bilevel
from mmf_tmb.proposed.data import Dataset, from_transformed, to_transformed
from mmf_tmb.proposed.fitness import (
    InnerCV,
    block_heuristic,
    make_inner_folds,
    prefilter,
    within_cohort_spearman,
)
from mmf_tmb.proposed.head import (
    DEFAULT_HEAD,
    HeadConfig,
    decode,
    encode,
    fit_predict,
    fit_predict_transfer,
    phi_dim,
    transfer_stage2_config,
)
from mmf_tmb.proposed.normalize import BlockNormalizer


@dataclass(frozen=True)
class Arm:
    name: str
    prefilter: bool = False  # restrict to the top-k columns first
    mask_search: str | None = None  # registry name of a binary optimiser, or "random"
    head_search: str | None = None  # registry name of a continuous optimiser, or "random"
    bilevel: bool = False  # mask_search and PSO alternating
    transfer: bool = False  # organ-centered warm-start + L2-SP onto TCGA-UCEC
    only_block: str | None = None  # restrict to a single named block (e.g. "hovernet")


ARMS: dict[str, Arm] = {
    "vanilla": Arm("vanilla", prefilter=False),
    "filter": Arm("filter", prefilter=True),
    "transfer_l2sp": Arm("transfer_l2sp", prefilter=False, transfer=True),
    # Literature-improved feature-selection variants (default benchmark suite)
    **{
        f"fs_{n}": Arm(f"fs_{n}", mask_search=n)
        for n in ("imowoa", "emofs", "aga", "bgwo2", "agsk", "aco")
    },
    # Base binary comparators retained for head-to-head variant switching
    **{f"fs_{n}": Arm(f"fs_{n}", mask_search=n) for n in ("gwo", "gsk", "ga", "woa")},
    "control_fs_random": Arm("control_fs_random", mask_search="random"),
    **{f"hp_{n}": Arm(f"hp_{n}", head_search=n) for n in ("pso", "gwo", "agsk", "gsk")},
    "control_hp_random": Arm("control_hp_random", head_search="random"),
    "bilevel_imowoa": Arm("bilevel_imowoa", mask_search="imowoa", bilevel=True),
    "bilevel_agsk": Arm("bilevel_agsk", mask_search="agsk", head_search="agsk", bilevel=True),
    "bilevel_bgwo2": Arm("bilevel_bgwo2", mask_search="bgwo2", bilevel=True),
    "bilevel_emofs": Arm("bilevel_emofs", mask_search="emofs", bilevel=True),
    "bilevel_aco": Arm("bilevel_aco", mask_search="aco", bilevel=True),
    "bilevel_gwo": Arm("bilevel_gwo", mask_search="gwo", bilevel=True),
    "bilevel_gsk": Arm("bilevel_gsk", mask_search="gsk", bilevel=True),
    "hovernet_only": Arm("hovernet_only", prefilter=False, only_block="hovernet"),
}

PRIMARY_ARMS: tuple[str, ...] = (
    "vanilla",
    "filter",
    "transfer_l2sp",
    "fs_imowoa",
    "fs_emofs",
    "fs_aga",
    "fs_bgwo2",
    "fs_agsk",
    "fs_aco",
    "control_fs_random",
    "hp_pso",
    "hp_gwo",
    "hp_agsk",
    "control_hp_random",
    "bilevel_imowoa",
    "bilevel_agsk",
    "bilevel_bgwo2",
    "bilevel_aco",
    "hovernet_only",
)


@dataclass(frozen=True)
class RunConfig:
    budget: int = 600
    prefilter_k: int = 1024
    inner_k: int = 5
    search_epochs: int = 120
    final_epochs: int = 400
    lam: float = 0.05
    seed: int = 20261206
    cycles: int = 2
    search_objective: str = "organ_centered"
    repeats: int = 1
    target_transform: str = "log1p"
    loss: str = "huber"
    huber_delta: float = 1.0

    def __post_init__(self) -> None:
        if self.search_objective not in {"ucec_only", "organ_centered", "pooled_stratified"}:
            raise ValueError(f"Unknown search objective: {self.search_objective}")
        if self.repeats < 1:
            raise ValueError("repeats must be at least 1")
        if self.target_transform not in {"log1p", "log10_eps"}:
            raise ValueError(f"Unknown target transform: {self.target_transform}")
        if self.loss not in {"huber", "mse"}:
            raise ValueError(f"Unknown loss: {self.loss}")
        if self.huber_delta <= 0:
            raise ValueError("huber_delta must be positive")


@dataclass
class FitReport:
    n_selected: int
    head: HeadConfig
    search_evals: int
    history: list[float]
    selected: np.ndarray  # indices into the full feature axis
    seconds: float
    n_selected_fm: int = 0
    n_selected_hovernet: int = 0
    n_selected_total: int = 0
    max_cap: float = 0.0
    target_transform: str = "log1p"
    threshold_youden: float = 0.0
    threshold_maxf1: float = 0.0


@dataclass
class ShapBundle:
    fold: str
    model: Any
    x_background: np.ndarray
    x_eval: np.ndarray
    selected: np.ndarray


@dataclass
class ArmOutput:
    preds: pl.DataFrame
    reports: dict[str, FitReport] = field(default_factory=dict)
    shap_bundles: list[ShapBundle] = field(default_factory=list)


def _sub_blocks(
    blocks: list[slice], block_names: list[str], cols: np.ndarray
) -> tuple[list[slice], list[str]]:
    """Blocks re-expressed over the selected columns (cols is sorted)."""
    out_blocks, out_names = [], []
    for b, name in zip(blocks, block_names, strict=True):
        lo, hi = int(np.searchsorted(cols, b.start)), int(np.searchsorted(cols, b.stop))
        if hi > lo:
            out_blocks.append(slice(lo, hi))
            out_names.append(name)
    return out_blocks, out_names


def _search(
    arm: Arm,
    x_full: np.ndarray,
    data: Dataset,
    y_log: np.ndarray,
    tmb_high: np.ndarray,
    cohort: np.ndarray,
    cols: np.ndarray,
    cfg: RunConfig,
    seed: int,
):
    """Return (mask over `cols`, head config, evals, history) for the training rows in x_full."""
    if arm.mask_search is None and arm.head_search is None:
        return np.ones(len(cols), dtype=bool), DEFAULT_HEAD, 0, []

    sub_blocks, sub_names = _sub_blocks(data.blocks, data.block_names, cols)
    has_hv = "hovernet" in sub_names
    hv_slice = sub_blocks[sub_names.index("hovernet")] if has_hv else None

    folds = make_inner_folds(
        x_full,
        y_log,
        tmb_high,
        data.blocks,
        cfg.inner_k,
        seed,
        cohort=cohort,
        block_names=data.block_names,
        cols=cols,
    )
    cv = InnerCV(
        folds,
        cfg.lam,
        cfg.search_epochs,
        seed,
        has_hovernet=has_hv,
        hovernet_slice=hv_slice,
        search_objective=cfg.search_objective,
        loss=cfg.loss,
        huber_delta=cfg.huber_delta,
        fm_only_mask=arm.mask_search is not None,
    )
    pdim = phi_dim(has_hv)
    phi0 = encode(DEFAULT_HEAD, has_hovernet=has_hv)

    def _mask_params() -> dict:
        if arm.mask_search not in {"aco", "aga", "imowoa", "emofs"}:
            return {}
        n_fm = len(cols) - (20 if has_hv else 0)
        fm_blocks = [b for b, name in zip(sub_blocks, sub_names, strict=True) if name != "hovernet"]
        sub = x_full[:, cols[:n_fm]]
        return {"heuristic": block_heuristic(within_cohort_spearman(sub, y_log, cohort), fm_blocks)}

    if arm.bilevel:
        assert arm.mask_search is not None
        res = run_bilevel(
            cv.joint_fitness(),
            len(cols) - (20 if has_hv else 0),
            pdim,
            cfg.budget,
            arm.mask_search,
            cycles=cfg.cycles,
            seed=seed,
            mask0=None,
            phi0=phi0,
            continuous_name=arm.head_search or "pso",
            binary_params=_mask_params(),
        )
        return res.mask, decode(res.phi, has_hovernet=has_hv), res.n_evals, res.history

    if arm.mask_search is not None:
        n_fm = len(cols) - (20 if has_hv else 0)
        opt = make(arm.mask_search, SearchSpace("binary", n_fm), cfg.budget, seed, **_mask_params())
        res = opt.run(cv.mask_fitness())
        return res.best_x.astype(bool), DEFAULT_HEAD, res.n_evals, res.history

    assert arm.head_search is not None
    mask = np.ones(len(cols), dtype=bool)
    opt = make(arm.head_search, SearchSpace("continuous", pdim), cfg.budget, seed)
    res = opt.run(cv.hyper_fitness(mask), x0=phi0)
    return mask, decode(res.best_x, has_hovernet=has_hv), res.n_evals, res.history


def _training_oof_scores(
    arm: Arm,
    x_train: np.ndarray,
    y_train: np.ndarray,
    tmb_high: np.ndarray,
    cohort: np.ndarray,
    data: Dataset,
    cols: np.ndarray,
    chosen: np.ndarray,
    head: HeadConfig,
    cfg: RunConfig,
    seed: int,
    max_cap: float,
) -> np.ndarray:
    folds = make_inner_folds(
        x_train, y_train, tmb_high, data.blocks, cfg.inner_k, seed,
        cohort=cohort, block_names=data.block_names, cols=cols,
    )
    selected = np.flatnonzero(np.isin(cols, chosen))
    selected_hv = np.flatnonzero(
        np.isin(cols[selected], np.arange(data.hovernet_slice.start, data.hovernet_slice.stop))
    ) if data.hovernet_slice is not None and arm.only_block is None else np.empty(0, dtype=int)
    y_raw = from_transformed(y_train, transform=cfg.target_transform)
    oof = np.full(len(y_train), np.nan, dtype=float)
    for fold_idx, fold in enumerate(folds):
        labels_fit = fold.cohort_fit if fold.cohort_fit is not None else fold.cohort_train
        labels_es = fold.cohort_es if fold.cohort_es is not None else fold.cohort_train
        means = {
            str(c): float(np.mean(fold.y_fit[labels_fit == c]))
            for c in np.unique(labels_fit)
            if np.any(labels_fit == c)
        }
        global_mean = float(np.mean(fold.y_fit))
        centered = cfg.search_objective == "organ_centered" and not arm.transfer
        y_fit = fold.y_fit.copy()
        y_es = fold.y_es.copy()
        if centered:
            y_fit -= np.array([means.get(str(c), global_mean) for c in labels_fit])
            y_es -= np.array([means.get(str(c), global_mean) for c in labels_es])

        x_fit = fold.x_fit[:, selected].copy()
        x_es = fold.x_es[:, selected].copy()
        x_valid = fold.x_valid[:, selected].copy()
        if len(selected_hv):
            x_fit[:, selected_hv] *= head.alpha_hover
            x_es[:, selected_hv] *= head.alpha_hover
            x_valid[:, selected_hv] *= head.alpha_hover
        val = (x_es, y_es)
        fold_head = replace(head, loss=cfg.loss, huber_delta=cfg.huber_delta)
        if arm.transfer:
            train_idx = fold.fit_indices if fold.fit_indices is not None else fold.train_indices
            train_cohort = cohort[train_idx]
            (pred,) = fit_predict_transfer(
                x_fit, fold.y_fit, train_cohort, [x_valid], fold_head,
                val=(x_es, fold.y_es), max_epochs=cfg.search_epochs, seed=seed + fold_idx,
            )
        else:
            (pred,) = fit_predict(
                x_fit, y_fit, [x_valid], fold_head, val=val,
                max_epochs=cfg.search_epochs, seed=seed + fold_idx,
            )
        if centered:
            pred += np.array([
                means.get(str(c), global_mean) for c in fold.cohort_valid
            ])
        cap = 2.0 * float(np.max(y_raw[fold.fit_indices])) if fold.fit_indices is not None else max_cap
        oof[fold.valid_indices] = from_transformed(
            pred, transform=cfg.target_transform, max_cap=cap
        )
    if not np.isfinite(oof).all():
        raise ValueError("inner OOF calibration did not produce a prediction for every training row")
    return oof


def fit_and_predict(
    arm: Arm,
    data: Dataset,
    train: np.ndarray,
    targets: dict[str, np.ndarray],
    cfg: RunConfig,
    seed: int,
    *,
    use_validation_role: bool = False,
    on_epoch: Callable[[int, float, float], None] | None = None,
    collect_shap: bool = False,
) -> tuple[dict[str, np.ndarray], FitReport, ShapBundle | None]:
    """Fit on `train` rows; return predicted TMB (mut/Mb) for each named target row set."""
    t0 = time.time()
    if np.any(data.role[train] != "development"):
        raise ValueError("fit_and_predict training rows must be development patients")
    x_tr = data.X[train]
    y_tr_raw = data.tmb[train]
    y_tr = to_transformed(y_tr_raw, transform=cfg.target_transform)
    max_cap = 2.0 * float(np.max(y_tr_raw))
    high_tr = data.tmb_high[train]
    cohort_tr = data.cohort[train]

    if arm.only_block is not None:
        if arm.only_block not in data.block_names:
            raise ValueError(f"arm '{arm.name}' requires block '{arm.only_block}', have {data.block_names}")
        b_slice = data.blocks[data.block_names.index(arm.only_block)]
        cols = np.arange(b_slice.start, b_slice.stop)
    elif arm.prefilter:
        cols = prefilter(x_tr, y_tr, data.blocks, cfg.prefilter_k, cohort=cohort_tr)
    else:
        cols = np.arange(data.X.shape[1])

    mask, head, evals, history = _search(arm, x_tr, data, y_tr, high_tr, cohort_tr, cols, cfg, seed)
    if arm.mask_search is not None and data.hovernet_slice is not None and arm.only_block is None:
        n_fm = len(cols) - 20
        if len(mask) != n_fm:
            raise ValueError(f"mask width {len(mask)} does not match FM width {n_fm}")
        chosen = np.sort(np.concatenate([cols[:n_fm][mask], cols[n_fm:]]))
    else:
        chosen = cols[mask]
    head = replace(head, loss=cfg.loss, huber_delta=cfg.huber_delta)

    # Fit normaliser on full blocks before slicing `chosen` so scaling matches InnerCV exactly.
    norm = BlockNormalizer(
        data.blocks, block_names=data.block_names, alpha_hover=head.alpha_hover
    ).fit(x_tr)
    z_tr = norm.transform(x_tr)[:, chosen]
    z_targets = [norm.transform(data.X[idx])[:, chosen] for idx in targets.values()]

    val_arg = None
    center_means = {
        str(c): float(np.mean(y_tr[cohort_tr == c]))
        for c in np.unique(cohort_tr)
        if np.any(cohort_tr == c)
    }
    global_mean = float(np.mean(y_tr))
    centered = cfg.search_objective == "organ_centered" and not arm.transfer
    y_fit = (
        y_tr - np.array([center_means.get(str(c), global_mean) for c in cohort_tr])
        if centered else y_tr
    )

    if use_validation_role:
        val_idx = data.rows(role="validation")
        if len(val_idx) > 0:
            y_val = to_transformed(data.tmb[val_idx], transform=cfg.target_transform)
            if centered:
                val_cohort = data.cohort[val_idx]
                y_val = y_val - np.array([center_means.get(str(c), global_mean) for c in val_cohort])
            val_arg = (norm.transform(data.X[val_idx])[:, chosen], y_val)

    if arm.transfer:
        fit_out = fit_predict_transfer(
            z_tr,
            y_tr,
            cohort_tr,
            z_targets,
            head,
            val=val_arg,
            max_epochs=cfg.final_epochs,
            seed=seed,
            on_epoch=on_epoch,
            return_model=collect_shap,
        )
    else:
        fit_out = fit_predict(
            z_tr,
            y_fit,
            z_targets,
            head,
            val=val_arg,
            max_epochs=cfg.final_epochs,
            seed=seed,
            on_epoch=on_epoch,
            return_model=collect_shap,
        )

    if collect_shap:
        outs, model = fit_out
        first_target = z_targets[0] if z_targets else z_tr[:0]
        bundle: ShapBundle | None = ShapBundle(
            fold="",
            model=model,
            x_background=z_tr,
            x_eval=first_target,
            selected=chosen.copy(),
        )
    else:
        outs = fit_out
        bundle = None

    if evals != cfg.budget and (arm.mask_search is not None or arm.head_search is not None):
        raise ValueError(f"search consumed {evals} evals, budget is {cfg.budget}")
    if evals != 0 and arm.mask_search is None and arm.head_search is None:
        raise ValueError(f"baseline arm {arm.name} consumed {evals} search evals")
    if evals == 0 and (arm.mask_search is not None or arm.head_search is not None):
        raise ValueError(f"search arm {arm.name} consumed 0 evals, budget is {cfg.budget}")

    # Training-side inner OOF predictions calibrate thresholds without touching held-out rows.
    oof_scores = _training_oof_scores(
        arm, x_tr, y_tr, high_tr, cohort_tr, data, cols, chosen, head, cfg, seed, max_cap
    )
    from mmf_tmb.evaluation import maxf1_threshold, youden_threshold
    threshold_youden = youden_threshold(y_tr_raw >= 10.0, oof_scores)
    threshold_maxf1 = maxf1_threshold(y_tr_raw >= 10.0, oof_scores)

    preds = {}
    for name, o, idx in zip(targets, outs, targets.values(), strict=True):
        cohort_target = data.cohort[idx]
        if centered:
            o = o + np.array([center_means.get(str(c), global_mean) for c in cohort_target])
        preds[name] = from_transformed(o, transform=cfg.target_transform, max_cap=max_cap)
    has_hovernet_selected = data.hovernet_slice is not None and (
        arm.only_block is None or arm.only_block == "hovernet"
    )
    n_selected_hovernet = (
        int(np.count_nonzero((chosen >= data.hovernet_slice.start) & (chosen < data.hovernet_slice.stop)))
        if has_hovernet_selected else 0
    )
    n_selected_fm = len(chosen) - n_selected_hovernet
    report_head = transfer_stage2_config(head) if arm.transfer else head
    report = FitReport(
        len(chosen), report_head, evals, history, chosen, time.time() - t0,
        n_selected_fm, n_selected_hovernet, len(chosen), max_cap,
        cfg.target_transform, threshold_youden, threshold_maxf1,
    )
    return preds, report, bundle


def _log_fit(rep: FitReport, metrics: dict) -> None:
    """Log the inner-CV best-so-far curve and the held-out point metrics for one fit."""
    from mmf_tmb import tracking

    for i, h in enumerate(rep.history, 1):
        tracking.log({"inner_best_fitness": h}, step=i)
    tracking.log(
        {
            "n_selected": rep.n_selected,
            "search_evals": rep.search_evals,
            "seconds": round(rep.seconds, 1),
            **metrics,
        }
    )


def _epoch_logger(live: bool) -> Callable[[int, float, float], None] | None:
    if not live:
        return None
    from mmf_tmb import tracking

    def _cb(epoch: int, train_loss: float, val_loss: float) -> None:
        tracking.log({"train_loss": train_loss, "val_loss": val_loss}, step=epoch)

    return _cb


def run_arm(
    arm: Arm,
    data: Dataset,
    cfg: RunConfig = RunConfig(),
    track_meta: dict | None = None,
    *,
    collect_shap: bool = False,
) -> ArmOutput:
    from mmf_tmb import tracking
    from mmf_tmb.evaluation import regression_metrics

    live = tracking.available()
    meta = {
        **vars(cfg),
        **(track_meta or {}),
    }
    frames: list[pl.DataFrame] = []
    reports: dict[str, FitReport] = {}
    bundles: list[ShapBundle] = []

    fold_thresholds: dict[int, tuple[float, float]] = {}
    folds = sorted({int(f) for f in data.fold if f >= 0})
    for r in range(cfg.repeats):
        for k in folds:
            train = data.rows(role="development", fold=k, exclude_fold=True)
            test = data.rows(role="development", fold=k)
            source = f"fold_{k}" if r == cfg.repeats - 1 else f"rep{r}_fold_{k}"
            if live:
                tracking.start(f"proposed_elf_nic-{arm.name}", fold=k, config=meta)
            preds, rep, bundle = fit_and_predict(
                arm, data, train, {"test": test}, cfg,
                cfg.seed + r * 1000 + k,
                use_validation_role=False,
                on_epoch=_epoch_logger(live),
                collect_shap=collect_shap,
            )
            if live:
                _log_fit(
                    rep,
                    regression_metrics(
                        data.tmb[test], preds["test"],
                        to_transformed(data.tmb[test], transform=cfg.target_transform),
                        to_transformed(preds["test"], transform=cfg.target_transform),
                    ),
                )
                tracking.finish()
            frames.append(_frame(data, test, preds["test"], source, cfg, rep))
            reports[source] = rep
            if r == cfg.repeats - 1:
                fold_thresholds[k] = (rep.threshold_youden, rep.threshold_maxf1)
            if bundle is not None:
                bundle.fold = source
                bundles.append(bundle)

    dev = data.rows(role="development")
    val_idx = data.rows(role="validation")
    ext_idx = data.rows(role="external_test")
    final_targets = {}
    if len(val_idx) > 0:
        final_targets["validation"] = val_idx
    if len(ext_idx) > 0:
        final_targets["external_test"] = ext_idx

    if live:
        tracking.start(f"proposed_elf_nic-{arm.name}-final", config=meta)
    preds, rep, _ = fit_and_predict(
        arm,
        data,
        dev,
        final_targets,
        cfg,
        cfg.seed + (cfg.repeats - 1) * 1000 + 99,
        use_validation_role=False,
        on_epoch=_epoch_logger(live),
        collect_shap=False,
    )
    if live:
        if "external_test" in final_targets:
            ext = final_targets["external_test"]
            _log_fit(
                rep,
                regression_metrics(
                    data.tmb[ext], preds["external_test"],
                    to_transformed(data.tmb[ext], transform=cfg.target_transform),
                    to_transformed(preds["external_test"], transform=cfg.target_transform),
                ),
            )
        elif "validation" in final_targets:
            val = final_targets["validation"]
            _log_fit(
                rep,
                regression_metrics(
                    data.tmb[val], preds["validation"],
                    to_transformed(data.tmb[val], transform=cfg.target_transform),
                    to_transformed(preds["validation"], transform=cfg.target_transform),
                ),
            )
        else:
            _log_fit(rep, {})
        tracking.finish()
    if fold_thresholds and "external_test" in final_targets:
        rep.threshold_youden = float(np.median([v[0] for v in fold_thresholds.values()]))
        rep.threshold_maxf1 = float(np.median([v[1] for v in fold_thresholds.values()]))
    for name, idx in final_targets.items():
        frames.append(_frame(data, idx, preds[name], name, cfg, rep))
    reports["final"] = rep
    return ArmOutput(pl.concat(frames), reports, bundles)


def _frame(
    data: Dataset, idx: np.ndarray, score: np.ndarray, source: str,
    cfg: RunConfig, report: FitReport,
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "patient_id": data.patient_ids[idx].tolist(),
            "y_true": data.tmb[idx],
            "y_score": score,
            "y_true_y": to_transformed(data.tmb[idx], transform=cfg.target_transform),
            "y_score_y": to_transformed(score, transform=cfg.target_transform),
            "threshold_youden": [report.threshold_youden] * len(idx),
            "threshold_maxf1": [report.threshold_maxf1] * len(idx),
            "source": [source] * len(idx),
        }
    )
