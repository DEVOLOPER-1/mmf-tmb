# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.16.0",
#     "numpy>=1.26.0",
#     "polars>=1.0.0",
#     "pyarrow>=14.0.0",
#     "scikit-learn>=1.4",
#     "torch>=2.1",
# ]
# ///

import marimo as mo

__generated_with = "0.26.0"
app = mo.App(width="medium")

with app.setup:
    import os
    import sys
    from pathlib import Path

    import marimo as mo

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    os.environ.setdefault("POLARS_MAX_THREADS", "2")

    repository_root = Path.cwd()
    if not (repository_root / "mmf_tmb").is_dir():
        repository_root = Path(__file__).resolve().parents[1]
    if str(repository_root) not in sys.path:
        sys.path.insert(0, str(repository_root))

    from mmf_tmb.proposed.offline_runner import run_pipeline, runtime_config


@app.cell
def _():
    run_settings = runtime_config(mo.cli_args())
    run_result = run_pipeline(run_settings)
    mo.md(
        f"Protocol v1 completed **{run_result['config_count']}** configurations "
        f"({run_result['outer_fold_units']} outer-fold units, "
        f"{run_result['refit_units']} refits). Outputs: `{run_result['out_dir']}`."
    )
    return run_result, run_settings


if __name__ == "__main__":
    if os.environ.get("UTERUS_HEADLESS") == "1":
        print(run_pipeline(runtime_config(sys.argv[1:])))
    else:
        app.run()
