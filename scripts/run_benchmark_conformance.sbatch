#!/bin/bash
#SBATCH --job-name=bench-conf
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#
# Protocol + tracking conformance for the benchmark replications:
#   1. load the Track D split file and rebuild the folds exactly as the notebooks do
#   2. score synthetic predictions through the shared harness
#   3. push a few points to Trackio so the dashboard path is proven before any long run
set -uo pipefail
echo "start $(date) on $(hostname)"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/tmp/uvcache
export PYTHONUNBUFFERED=1
# Defaults live here, not in --export: submitting with --export=ALL from the controller failed with
# "user env retrieval failed" and the job sat in PD forever.
export TRACKIO_PROJECT="${TRACKIO_PROJECT:-mmf-tmb-benchmarks}"
export TRACKIO_SPACE_ID="${TRACKIO_SPACE_ID:-seeker20th/mmf-tmb-trackio}"
cd "$HOME/mmf_tmb" || exit 1

VENV=/tmp/conf-venv
if ! $VENV/bin/python -c "import polars, numpy, trackio" 2>/dev/null; then
  uv venv --clear --python 3.12 $VENV >/dev/null 2>&1 || exit 1
  uv pip install --python $VENV/bin/python polars numpy trackio >/dev/null 2>&1 || exit 1
fi
$VENV/bin/python -c "import trackio; print('trackio', trackio.__version__)"

echo "=== phase A: split composition"
$VENV/bin/python - <<'PY'
import sys, polars as pl
sys.path.insert(0, ".")
from mmf_tmb.splits import load, folds_for_patients

splits = load("splits/track_d_all_but_cptac_external_test.csv")
print(splits.group_by(["role", "cohort"]).agg(
    pl.len().alias("n"), (pl.col("tmb") >= 10).sum().alias("tmb_high")).sort(["role", "cohort"]))
dev = splits.filter(pl.col("role") == "development")
ids = dev["patient_id"].to_list()
folds, excluded = folds_for_patients(ids, splits, k=5)
for k, (tr, te) in enumerate(folds):
    print(f"  fold {k}: train={len(tr):4d} test={len(te):3d} overlap={len(set(tr.tolist()) & set(te.tolist()))}")
print("  excluded from folds:", len(excluded))
PY

echo "=== phase B: harness on synthetic predictions"
$VENV/bin/python - <<'PY'
import json, sys, numpy as np, polars as pl
sys.path.insert(0, ".")
from mmf_tmb.evaluation import evaluate
from mmf_tmb.splits import load

splits = load("splits/track_d_all_but_cptac_external_test.csv")
dev = splits.filter(pl.col("role") == "development")["patient_id"].to_list()[:200]
rng = np.random.default_rng(0)
y = rng.uniform(0, 40, len(dev))
preds = pl.DataFrame({"patient_id": dev, "y_true": y, "y_score": y + rng.normal(0, 5, len(dev))})
ev, missing = evaluate(preds, splits, "development", n_boot=100)
print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in ev.metrics.items()}, indent=2))
print("missing predictions:", missing)
PY

echo "=== phase C: trackio round trip"
$VENV/bin/python - <<'PY'
import os, sys, math
sys.path.insert(0, ".")
os.environ.setdefault("TRACKIO_PROJECT", "mmf-tmb-benchmarks")
from mmf_tmb import tracking

run = tracking.start("conformance", fold="smoke", config={"split": "track_d", "phase": "conf"})
for step in range(5):
    tracking.log({"train_loss": 1.0 / (step + 1), "val_spearman": 0.1 * step}, step=step)
tracking.finish()
print("ingested records:", tracking.ingest())
print("store:", os.path.expanduser("~/.cache/huggingface/trackio"))
PY

rc=$?
echo "=== finished $(date) rc=$rc"
exit $rc
