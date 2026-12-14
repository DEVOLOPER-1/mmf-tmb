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
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from mmf_tmb.nic import SearchSpace, make
from mmf_tmb.nic.bilevel import run_bilevel
from mmf_tmb.proposed.data import Dataset, from_log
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
)
from mmf_tmb.proposed.normalize import BlockNormalizer


@dataclass(frozen=True)
class Arm:
    name: str
    prefilter: bool = True  # restrict to the top-k columns first
    mask_search: str | None = None  # registry name of a binary optimiser, or "random"
    head_search: str | None = None  # registry name of a continuous optimiser, or "random"
    bilevel: bool = False  # mask_search and PSO alternating
    transfer: bool = False  # organ-centered warm-start + L2-SP onto TCGA-UCEC
    only_block: str | None = None  # restrict to a single named block (e.g. "hovernet")


ARMS: dict[str, Arm] = {
    "vanilla": Arm("vanilla", prefilter=False),
    "filter": Arm("filter"),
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


@dataclass
class FitReport:
    n_selected: int
    head: HeadConfig
    search_evals: int
    history: list[float]
    selected: np.ndarray  # indices into the full feature axis
    seconds: float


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
    )
    pdim = phi_dim(has_hv)
    phi0 = encode(DEFAULT_HEAD, has_hovernet=has_hv)

    def _mask_params() -> dict:
        if arm.mask_search not in {"aco", "aga", "imowoa", "emofs"}:
            return {}
        sub = x_full[:, cols]
        return {"heuristic": block_heuristic(within_cohort_spearman(sub, y_log, cohort), sub_blocks)}

    if arm.bilevel:
        assert arm.mask_search is not None
        res = run_bilevel(
            cv.joint_fitness(),
            len(cols),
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
        opt = make(arm.mask_search, SearchSpace("binary", len(cols)), cfg.budget, seed, **_mask_params())
        res = opt.run(cv.mask_fitness())
        return res.best_x.astype(bool), DEFAULT_HEAD, res.n_evals, res.history

    assert arm.head_search is not None
    mask = np.ones(len(cols), dtype=bool)
    opt = make(arm.head_search, SearchSpace("continuous", pdim), cfg.budget, seed)
    res = opt.run(cv.hyper_fitness(mask), x0=phi0)
    return mask, decode(res.best_x, has_hovernet=has_hv), res.n_evals, res.history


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
    x_tr = data.X[train]
    y_tr = data.y_log[train]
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
    chosen = cols[mask]

    # Fit normaliser on full blocks before slicing `chosen` so scaling matches InnerCV exactly.
    norm = BlockNormalizer(
        data.blocks, block_names=data.block_names, alpha_hover=head.alpha_hover
    ).fit(x_tr)
    z_tr = norm.transform(x_tr)[:, chosen]
    z_targets = [norm.transform(data.X[idx])[:, chosen] for idx in targets.values()]

    val_arg = None
    if use_validation_role:
        val_idx = data.rows(role="validation")
        if len(val_idx) > 0:
            val_arg = (norm.transform(data.X[val_idx])[:, chosen], data.y_log[val_idx])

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
            y_tr,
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

    preds = {name: from_log(o) for name, o in zip(targets, outs, strict=True)}
    report = FitReport(len(chosen), head, evals, history, chosen, time.time() - t0)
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
        "budget": cfg.budget,
        "prefilter_k": cfg.prefilter_k,
        "inner_k": cfg.inner_k,
        "search_epochs": cfg.search_epochs,
        "final_epochs": cfg.final_epochs,
        "lam": cfg.lam,
        "seed": cfg.seed,
        "cycles": cfg.cycles,
        **(track_meta or {}),
    }
    frames: list[pl.DataFrame] = []
    reports: dict[str, FitReport] = {}
    bundles: list[ShapBundle] = []

    for k in sorted({int(f) for f in data.fold if f >= 0}):
        train = data.rows(role="development", fold=k, exclude_fold=True)
        test = data.rows(role="development", fold=k)
        if live:
            tracking.start(f"proposed_elf_nic-{arm.name}", fold=k, config=meta)
        preds, rep, bundle = fit_and_predict(
            arm,
            data,
            train,
            {"test": test},
            cfg,
            cfg.seed + k,
            use_validation_role=False,
            on_epoch=_epoch_logger(live),
            collect_shap=collect_shap,
        )
        if live:
            _log_fit(rep, regression_metrics(data.tmb[test], preds["test"]))
            tracking.finish()
        frames.append(_frame(data, test, preds["test"], f"fold_{k}"))
        reports[f"fold_{k}"] = rep
        if bundle is not None:
            bundle.fold = f"fold_{k}"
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
        cfg.seed + 99,
        use_validation_role=True,
        on_epoch=_epoch_logger(live),
        collect_shap=False,
    )
    if live:
        if "external_test" in final_targets:
            ext = final_targets["external_test"]
            _log_fit(rep, regression_metrics(data.tmb[ext], preds["external_test"]))
        elif "validation" in final_targets:
            val = final_targets["validation"]
            _log_fit(rep, regression_metrics(data.tmb[val], preds["validation"]))
        else:
            _log_fit(rep, {})
        tracking.finish()
    for name, idx in final_targets.items():
        frames.append(_frame(data, idx, preds[name], name))
    reports["final"] = rep
    return ArmOutput(pl.concat(frames), reports, bundles)


def _frame(data: Dataset, idx: np.ndarray, score: np.ndarray, source: str) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "patient_id": data.patient_ids[idx].tolist(),
            "y_true": data.tmb[idx],
            "y_score": score,
            "source": [source] * len(idx),
        }
    )
