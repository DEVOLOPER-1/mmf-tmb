#!/bin/bash
#SBATCH --job-name=trackio-sync
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:15:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#
# Publish the local Trackio store to a static HF Space. Gradio Spaces need a PRO account
# (HF returns 402 for free cpu-basic), so this uses sdk="static": a bucket-backed snapshot
# that is free and can be refreshed by re-running this job.
set -uo pipefail
echo "start $(date) on $(hostname)"
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR=/tmp/uvcache PYTHONUNBUFFERED=1
export TRACKIO_PROJECT="${TRACKIO_PROJECT:-mmf-tmb-benchmarks}"
export TRACKIO_SPACE_ID="${TRACKIO_SPACE_ID:-seeker20th/mmf-tmb-trackio}"
export TRACKIO_SPACE_SDK="${TRACKIO_SPACE_SDK:-static}"
cd "$HOME/mmf_tmb" || exit 1

VENV=/tmp/conf-venv
if ! $VENV/bin/python -c "import trackio, pyarrow" 2>/dev/null; then
  uv venv --clear --python 3.12 $VENV >/dev/null 2>&1 || exit 1
  # trackio[spaces] carries the parquet import/export used by the static publisher
  uv pip install --python $VENV/bin/python polars numpy "trackio[spaces]" >/dev/null 2>&1 || exit 1
fi

$VENV/bin/python - <<'PY'
import sys
sys.path.insert(0, ".")
from mmf_tmb import tracking
print("project:", __import__("os").environ.get("TRACKIO_PROJECT"))
print("space:", __import__("os").environ.get("TRACKIO_SPACE_ID"))
print("sdk:", __import__("os").environ.get("TRACKIO_SPACE_SDK"))
url = tracking.publish()
print("RESULT_URL", url)
PY
rc=$?
echo "=== finished $(date) rc=$rc"
exit $rc
