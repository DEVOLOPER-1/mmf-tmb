"""Run one benchmark arm under Track D.

For each outer development fold: fit the pre-filter and normaliser on the fold's training rows,
search (if the arm has a search) with inner-CV fitness, train the head, early-stop on the
validation role, predict the held-out fold. Then repeat once on all development patients and
predict the external cohort. CPTAC rows are never passed to any fitness call.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from mmf_tmb.nic import SearchSpace, make
from mmf_tmb.nic.bilevel import run_bilevel
from mmf_tmb.proposed.data import Dataset, from_log
from mmf_tmb.proposed.fitness import (
    InnerCV,
    block_heuristic,
    column_spearman,
    make_inner_folds,
    prefilter,
)
from mmf_tmb.proposed.head import DEFAULT_HEAD, PHI_DIM, HeadConfig, decode, fit_predict
from mmf_tmb.proposed.normalize import BlockNormalizer


@dataclass(frozen=True)
class Arm:
    name: str
    prefilter: bool = True  # restrict to the top-k columns first
    mask_search: str | None = None  # registry name of a binary optimiser, or "random"
    head_search: str | None = None  # "pso" or "random"
    bilevel: bool = False  # mask_search and PSO alternating


ARMS: dict[str, Arm] = {
    "vanilla": Arm("vanilla", prefilter=False),
    "filter": Arm("filter"),
    **{f"fs_{n}": Arm(f"fs_{n}", mask_search=n) for n in ("gwo", "gsk", "aco", "ga", "woa")},
    "hp_pso": Arm("hp_pso", head_search="pso"),
    "bilevel_gwo": Arm("bilevel_gwo", mask_search="gwo", bilevel=True),
    "control_fs_random": Arm("control_fs_random", mask_search="random"),
    "control_hp_random": Arm("control_hp_random", head_search="random"),
}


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
class ArmOutput:
    preds: pl.DataFrame
    reports: dict[str, FitReport] = field(default_factory=dict)


def _search(arm: Arm, x: np.ndarray, data: Dataset, y_log, tmb_high, cols, cfg: RunConfig, seed):
    """Return (mask over `cols`, head config, evals, history) for the training rows in x."""
    sub = x[:, cols]
    blocks = _sub_blocks(data.blocks, cols)
    if arm.mask_search is None and arm.head_search is None:
        return np.ones(len(cols), dtype=bool), DEFAULT_HEAD, 0, []
    folds = make_inner_folds(sub, y_log, tmb_high, blocks, cfg.inner_k, seed)
    cv = InnerCV(folds, cfg.lam, cfg.search_epochs, seed)
    mask, head = np.ones(len(cols), dtype=bool), DEFAULT_HEAD
    if arm.bilevel:
        res = run_bilevel(
            lambda m, p: cv.score(m, decode(p)), len(cols), PHI_DIM, cfg.budget,
            arm.mask_search, cycles=cfg.cycles, seed=seed,
        )  # fmt: skip
        return res.mask, decode(res.phi), res.n_evals, [s.best_fitness for s in res.stages]
    if arm.mask_search is not None:
        params = {}
        if arm.mask_search == "aco":
            params["heuristic"] = block_heuristic(column_spearman(sub, y_log), blocks)
        opt = make(arm.mask_search, SearchSpace("binary", len(cols)), cfg.budget, seed, **params)
        res = opt.run(cv.mask_fitness())
        return res.best_x.astype(bool), head, res.n_evals, res.history
    opt = make(arm.head_search, SearchSpace("continuous", PHI_DIM), cfg.budget, seed)
    res = opt.run(cv.hyper_fitness(mask))
    return mask, decode(res.best_x), res.n_evals, res.history


def _sub_blocks(blocks: list[slice], cols: np.ndarray) -> list[slice]:
    """Blocks re-expressed over the selected columns (cols is sorted)."""
    out = []
    for b in blocks:
        lo, hi = np.searchsorted(cols, b.start), np.searchsorted(cols, b.stop)
        if hi > lo:
            out.append(slice(int(lo), int(hi)))
    return out


def fit_and_predict(arm: Arm, data: Dataset, train: np.ndarray, targets: dict[str, np.ndarray],
                    cfg: RunConfig, seed: int) -> tuple[dict[str, np.ndarray], FitReport]:  # fmt: skip
    """Fit on `train` rows; return predicted TMB (mut/Mb) for each named target row set."""
    t0 = time.time()
    x_tr, y_tr, high_tr = data.X[train], data.y_log[train], data.tmb_high[train]
    all_cols = np.arange(data.X.shape[1])
    cols = prefilter(x_tr, y_tr, data.blocks, cfg.prefilter_k) if arm.prefilter else all_cols
    mask, head, evals, history = _search(arm, x_tr, data, y_tr, high_tr, cols, cfg, seed)
    chosen = cols[mask]
    blocks = _sub_blocks(data.blocks, chosen)
    norm = BlockNormalizer(blocks).fit(x_tr[:, chosen])
    val = data.rows(role="validation")
    outs = fit_predict(
        norm.transform(x_tr[:, chosen]), y_tr,
        [norm.transform(data.X[idx][:, chosen]) for idx in targets.values()],
        head, val=(norm.transform(data.X[val][:, chosen]), data.y_log[val]),
        max_epochs=cfg.final_epochs, seed=seed,
    )  # fmt: skip
    preds = {name: from_log(o) for name, o in zip(targets, outs, strict=True)}
    return preds, FitReport(len(chosen), head, evals, history, chosen, time.time() - t0)


def _log_fit(rep: FitReport, metrics: dict) -> None:
    """Log the inner-CV best-so-far curve and the held-out point metrics for one fit."""
    from mmf_tmb import tracking

    for i, h in enumerate(rep.history, 1):
        tracking.log({"inner_best_fitness": h}, step=i)
    tracking.log({"n_selected": rep.n_selected, "search_evals": rep.search_evals,
                  "seconds": round(rep.seconds, 1), **metrics})


def run_arm(arm: Arm, data: Dataset, cfg: RunConfig = RunConfig(),
            track_meta: dict | None = None) -> ArmOutput:
    from mmf_tmb import tracking
    from mmf_tmb.evaluation import regression_metrics

    live = tracking.available()
    meta = {"budget": cfg.budget, "prefilter_k": cfg.prefilter_k, "inner_k": cfg.inner_k,
            "search_epochs": cfg.search_epochs, "final_epochs": cfg.final_epochs,
            "lam": cfg.lam, "seed": cfg.seed, "cycles": cfg.cycles, **(track_meta or {})}
    frames, reports = [], {}
    for k in sorted({int(f) for f in data.fold if f >= 0}):
        train, test = data.rows(role="development", fold=k, exclude_fold=True), data.rows(fold=k)
        if live:
            tracking.start(f"proposed_elf_nic-{arm.name}", fold=k, config=meta)
        preds, rep = fit_and_predict(arm, data, train, {"test": test}, cfg, cfg.seed + k)
        if live:
            _log_fit(rep, regression_metrics(data.tmb[test], preds["test"]))
            tracking.finish()
        frames.append(_frame(data, test, preds["test"], f"fold_{k}"))
        reports[f"fold_{k}"] = rep
    dev = data.rows(role="development")
    final_targets = {"validation": data.rows(role="validation"),
                     "external_test": data.rows(role="external_test")}  # fmt: skip
    if live:
        tracking.start(f"proposed_elf_nic-{arm.name}-final", config=meta)
    preds, rep = fit_and_predict(arm, data, dev, final_targets, cfg, cfg.seed + 99)
    if live:
        ext = final_targets["external_test"]
        _log_fit(rep, regression_metrics(data.tmb[ext], preds["external_test"]))
        tracking.finish()
    for name, idx in final_targets.items():
        frames.append(_frame(data, idx, preds[name], name))
    reports["final"] = rep
    return ArmOutput(pl.concat(frames), reports)


def _frame(data: Dataset, idx: np.ndarray, score: np.ndarray, source: str) -> pl.DataFrame:
    return pl.DataFrame({
        "patient_id": data.patient_ids[idx].tolist(),
        "y_true": data.tmb[idx],
        "y_score": score,
        "source": [source] * len(idx),
    })  # fmt: skip
