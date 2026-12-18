# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.16.0",
#     "matplotlib>=3.8",
#     "numpy>=1.26.0",
#     "polars>=1.0.0",
#     "pyarrow>=14.0.0",
#     "scikit-learn>=1.4",
#     "scipy>=1.11",
#     "shap>=0.45",
#     "torch>=2.1",
#     "mmf-tmb @ git+https://github.com/DEVOLOPER-1/mmf-tmb@f44b90c741df7d769886a7bc446785e48d5e5112",
# ]
# ///

import marimo

__generated_with = "0.16.0"
app = marimo.App(width="medium")


with app.setup:
    import os
    from pathlib import Path

    import marimo as mo
    import polars as pl

    from mmf_tmb import tracking
    from mmf_tmb.proposed import data as proposed_data
    from mmf_tmb.proposed import explain as proposed_explain
    from mmf_tmb.proposed import stats as proposed_stats
    from mmf_tmb.proposed.pipeline import ARMS, PRIMARY_ARMS, RunConfig
    from mmf_tmb.proposed.report import run_and_write, write_cross_arm_tables

    SPLIT_FILE = Path(os.environ.get("UTERUS_SPLIT_FILE", "splits/track_d.csv"))
    EMBEDDINGS = Path(os.environ.get("UTERUS_ELF_EMBEDDINGS", "elf_patient_embeddings.parquet"))
    HOVERNET_ENV = os.environ.get("UTERUS_HOVERNET_EMBEDDINGS", "").strip()
    HOVERNET_PATH = Path(HOVERNET_ENV) if HOVERNET_ENV else None
    ALLOW_SUBSET = os.environ.get("UTERUS_ALLOW_SUBSET") == "1"
    UCEC_ONLY = os.environ.get("UTERUS_UCEC_ONLY") == "1"
    OUT_DIR = Path(os.environ.get("UTERUS_OUT", "runs/proposed_elf_nic"))
    HEADLESS = os.environ.get("UTERUS_HEADLESS") == "1"
    OVERWRITE = os.environ.get("UTERUS_OVERWRITE") == "1"
    COLLECT_SHAP = os.environ.get("UTERUS_SHAP", "1") == "1"
    DEFAULT_BUDGET = int(os.environ.get("UTERUS_BUDGET", "600"))
    DEFAULT_N_BOOT = int(os.environ.get("UTERUS_N_BOOT", "1000"))
    DEFAULT_SEARCH_EPOCHS = int(os.environ.get("UTERUS_SEARCH_EPOCHS", "120"))
    DEFAULT_FINAL_EPOCHS = int(os.environ.get("UTERUS_FINAL_EPOCHS", "400"))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # ELF embeddings, HoVer-Net fusion, and nature-inspired search on Track D

    Vanilla head against within-cohort filter, L2-SP multi-organ transfer, and nature-inspired
    feature-selection, hyperparameter, and bilevel searches at equal evaluation budget.
    Optimisers live in `mmf_tmb/nic/`, pipeline and XAI in `mmf_tmb/proposed/`.
    Method: `docs/PROPOSED_APPROACH.md`.
    """)
    return


@app.cell(hide_code=True)
def _():
    _space = (
        os.environ.get("TRACKIO_PUBLISH_SPACE")
        or os.environ.get("TRACKIO_SPACE_ID")
        or "seeker20th/mmf-tmb-trackio"
    )
    _proj = os.environ.get("TRACKIO_PROJECT", "mmf-tmb-benchmarks-live")
    _status = "live" if tracking.available() else "disabled (set TRACKIO_PROJECT to enable)"
    _hv = str(HOVERNET_PATH) if HOVERNET_PATH is not None else "none (ELF 6,144-d only)"
    mo.md(f"**Trackio:** {_status} | project `{_proj}` | space `{_space}` | HoVer-Net: `{_hv}`")
    return


@app.cell
def _():
    _avail_arms = [
        _a for _a in ARMS if (_a != "hovernet_only" or HOVERNET_PATH is not None)
    ]
    _primary_avail = [_a for _a in PRIMARY_ARMS if _a in _avail_arms]
    _default = (
        [_a.strip() for _a in os.environ["UTERUS_ARMS"].split(",") if _a.strip() in _avail_arms]
        if os.environ.get("UTERUS_ARMS")
        else (_primary_avail if HEADLESS else ["vanilla", "filter", "fs_imowoa", "fs_agsk", "fs_bgwo2"])
    )
    arm_picker = mo.ui.multiselect(options=_avail_arms, value=_default, label="arms")
    budget = mo.ui.number(
        start=10, stop=5000, step=10, value=DEFAULT_BUDGET, label="fitness calls per search"
    )
    mo.hstack([arm_picker, budget])
    return arm_picker, budget


@app.cell
def _():
    dataset = proposed_data.load(
        EMBEDDINGS,
        SPLIT_FILE,
        hovernet=HOVERNET_PATH,
        allow_subset=ALLOW_SUBSET,
        ucec_only=UCEC_ONLY,
    )
    roles = pl.Series("role", dataset.role).value_counts().sort("role")
    blocks_desc = ", ".join(
        f"{_n} ({_sl.stop - _sl.start})"
        for _n, _sl in zip(dataset.block_names, dataset.blocks, strict=True)
    )
    mo.vstack(
        [
            mo.md(f"{len(dataset.patient_ids)} patients, {dataset.X.shape[1]} features: {blocks_desc}"),
            mo.ui.table(roles, selection=None),
        ]
    )
    return (dataset,)


@app.cell
def _(arm_picker, budget, dataset):
    run_config = RunConfig(
        budget=int(budget.value),
        search_epochs=DEFAULT_SEARCH_EPOCHS,
        final_epochs=DEFAULT_FINAL_EPOCHS,
    )
    results = {
        _name: run_and_write(
            ARMS[_name],
            dataset,
            run_config,
            OUT_DIR,
            SPLIT_FILE,
            EMBEDDINGS,
            n_boot=DEFAULT_N_BOOT,
            hovernet_path=HOVERNET_PATH,
            overwrite=OVERWRITE,
            collect_shap=COLLECT_SHAP,
        )
        for _name in arm_picker.value
    }
    return (results,)


@app.cell
def _(results):
    summary_df, paired_df = write_cross_arm_tables(results, OUT_DIR, reference="filter")
    mo.vstack(
        [
            mo.md("### Cross-arm summary (`ablation_results_summary.csv`)"),
            mo.ui.table(summary_df, selection=None),
            mo.md("### Paired Holm-Wilcoxon vs reference (`paired_vs_reference.csv`)"),
            mo.ui.table(paired_df, selection=None),
        ]
    )
    return paired_df, summary_df


@app.cell
def _(results):
    _per_fold = {
        _n: [_f["spearman"] for _f in _r["scores"]["folds"].values() if _f.get("spearman") is not None]
        for _n, _r in results.items()
    }
    _per_fold = {_n: _v for _n, _v in _per_fold.items() if len(_v) >= 2}
    if len(_per_fold) >= 3:
        _stat, _p = proposed_stats.friedman(_per_fold)
        _text = f"Friedman over arms on fold Spearman: chi2 = {_stat:.2f}, p = {_p:.3f}"
    else:
        _text = "Select at least three arms for the Friedman test."
    mo.md(_text)
    return


@app.cell
def _(dataset, results):
    _reports_by_arm = {_n: _r["reports"] for _n, _r in results.items()}
    stability_df = proposed_explain.export_feature_stability(_reports_by_arm, dataset, OUT_DIR)

    _cached_mod = [
        _r["shap_mod_df"] for _r in results.values() if _r.get("shap_mod_df") is not None
    ]
    _cached_feat = [
        _r["shap_feat_df"] for _r in results.values() if _r.get("shap_feat_df") is not None
    ]
    _shap_bundles = {
        _n: _r["shap_bundles"]
        for _n, _r in results.items()
        if _r.get("shap_mod_df") is None and _r.get("shap_bundles")
    }
    shap_df = (
        proposed_explain.compute_shap_attribution(
            _shap_bundles,
            dataset,
            OUT_DIR,
            cached_mod_dfs=_cached_mod,
            cached_feat_dfs=_cached_feat,
        )
        if (_cached_mod or _shap_bundles)
        else pl.DataFrame()
    )

    conv_path = proposed_explain.plot_bilevel_convergence(results, OUT_DIR)
    _preds_by_arm = {}
    for _name in results:
        _pcsv = OUT_DIR / _name / "patient_preds.csv"
        if _pcsv.is_file():
            _preds_by_arm[_name] = pl.read_csv(_pcsv)
    parity_path = proposed_explain.plot_parity_scatter(_preds_by_arm, OUT_DIR)

    _items = [
        mo.md("### Feature stability (`selected_feature_stability.csv`, top 25)"),
        mo.ui.table(stability_df.head(25), selection=None),
        mo.md("### Search convergence"),
        mo.image(str(conv_path)),
        mo.md("### Observed vs predicted TMB parity"),
        mo.image(str(parity_path)),
    ]
    if shap_df.height > 0:
        _items.extend(
            [
                mo.md("### SHAP modality attribution (`shap_modality_attribution.csv`)"),
                mo.ui.table(shap_df.head(30), selection=None),
                mo.image(str(OUT_DIR / "shap_beeswarm_bar.png")),
            ]
        )
    mo.vstack(_items)
    return conv_path, parity_path, shap_df, stability_df


if __name__ == "__main__":
    app.run()
