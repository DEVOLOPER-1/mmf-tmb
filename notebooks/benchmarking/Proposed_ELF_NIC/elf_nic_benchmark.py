import marimo

__generated_with = "0.16.0"
app = marimo.App(width="medium")


with app.setup:
    import os
    from pathlib import Path

    import marimo as mo
    import matplotlib
    import numpy as np
    import polars as pl

    from mmf_tmb.proposed import data as proposed_data
    from mmf_tmb.proposed import stats as proposed_stats
    from mmf_tmb import tracking
    from mmf_tmb.proposed.pipeline import ARMS, RunConfig
    from mmf_tmb.proposed.report import fold_summary, run_and_write

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    SPLIT_FILE = Path(os.environ.get("UTERUS_SPLIT_FILE", "splits/track_d.csv"))
    EMBEDDINGS = Path(os.environ.get("UTERUS_ELF_EMBEDDINGS", "elf_patient_embeddings.parquet"))
    OUT_DIR = Path(os.environ.get("UTERUS_OUT", "runs/proposed_elf_nic"))
    HEADLESS = os.environ.get("UTERUS_HEADLESS") == "1"


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # ELF embeddings and nature-inspired search on Track D

    Vanilla head against feature-selection and hyperparameter searches, one algorithm per
    arm, equal evaluation budget, shared scorer. The algorithms live in `mmf_tmb/nic/`, the
    pipeline in `mmf_tmb/proposed/`. Method: `docs/PROPOSED_APPROACH.md`.
    """)
    return


@app.cell(hide_code=True)
def _():
    _space = os.environ.get("TRACKIO_SPACE_ID", "seeker20th/mmf-tmb-trackio")
    _proj = os.environ.get("TRACKIO_PROJECT", "mmf-tmb-benchmarks")
    _status = "live" if tracking.available() else "disabled (set TRACKIO_PROJECT to enable)"
    mo.md(f"**Trackio:** {_status} · project `{_proj}` · space `{_space}`")
    return


@app.cell
def _():
    _default = (
        [a.strip() for a in os.environ["UTERUS_ARMS"].split(",") if a.strip() in ARMS]
        if os.environ.get("UTERUS_ARMS")
        else (list(ARMS) if HEADLESS else ["vanilla", "filter", "fs_gwo"])
    )
    arm_picker = mo.ui.multiselect(options=list(ARMS), value=_default, label="arms")
    budget = mo.ui.number(start=20, stop=5000, step=20, value=600, label="fitness calls per search")
    mo.hstack([arm_picker, budget])
    return arm_picker, budget


@app.cell
def _():
    dataset = proposed_data.load(EMBEDDINGS, SPLIT_FILE)
    roles = pl.Series(dataset.role).value_counts().sort("role")
    mo.vstack(
        [
            mo.md(f"{len(dataset.patient_ids)} patients, {dataset.X.shape[1]} features"),
            mo.ui.table(roles, selection=None),
        ]
    )
    return (dataset,)


@app.cell
def _(arm_picker, budget, dataset):
    run_config = RunConfig(budget=int(budget.value))
    results = {
        _name: run_and_write(ARMS[_name], dataset, run_config, OUT_DIR, SPLIT_FILE, EMBEDDINGS)
        for _name in arm_picker.value
    }
    return (results,)


@app.cell
def _(results):
    _rows = []
    for _name, _res in results.items():
        _summary = fold_summary(_res["scores"])
        _ext = _res["scores"]["external_test"]["metrics"]
        _rows.append(
            {
                "arm": _name,
                "cv_spearman": round(_summary["spearman"][0], 3),
                "cv_spearman_sd": round(_summary["spearman"][1], 3),
                "cv_mae": round(_summary["mae"][0], 2),
                "cptac_spearman": round(_ext["spearman"], 3),
                "cptac_auroc": round(_ext["auroc"], 3),
                "cptac_mae": round(_ext["mae"], 2),
                "n_features": _res["reports"]["final"]["n_selected"],
            }
        )
    table = pl.DataFrame(_rows)
    mo.ui.table(table, selection=None)
    return (table,)


@app.cell
def _(results):
    _per_fold = {
        _n: [_f["spearman"] for _f in _r["scores"]["folds"].values()] for _n, _r in results.items()
    }
    if len(_per_fold) >= 3:
        _stat, _p = proposed_stats.friedman(_per_fold)
        _text = f"Friedman over arms on fold Spearman: chi2 = {_stat:.2f}, p = {_p:.3f}"
    else:
        _text = "Select at least three arms for the Friedman test."
    mo.md(_text)
    return


@app.cell
def _(results):
    _fig, _ax = plt.subplots(figsize=(7, 4))
    for _name, _res in results.items():
        _hist = _res["reports"]["final"]["history"]
        if _hist:
            _ax.plot(np.arange(1, len(_hist) + 1), _hist, label=_name)
    _ax.set_xlabel("fitness evaluations")
    _ax.set_ylabel("best inner-CV fitness (lower is better)")
    _ax.legend(fontsize=7)
    _fig.tight_layout()
    _fig
    return


if __name__ == "__main__":
    app.run()
