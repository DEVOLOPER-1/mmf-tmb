#!/bin/bash
#SBATCH --job-name=dtfd-embed
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=11:30:00
#SBATCH --gres=gpu:1
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#
# CAMIL (Nahhas 2024) replication on the Track D partition with Trackio telemetry.
# Dependencies come from the notebook's own PEP 723 header, so the env matches the code that
# declares it instead of a hand-maintained guess. Artifacts live on NFS, never node-local /tmp.
set -uo pipefail
echo "start $(date) on $(hostname)"
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR=/tmp/uvcache PYTHONUNBUFFERED=1
export TRACKIO_PROJECT="${TRACKIO_PROJECT:-mmf-tmb-benchmarks-live}"
# publish-only: a live init() must not see a frozen static Space in the environment
export TRACKIO_PUBLISH_SPACE="${TRACKIO_PUBLISH_SPACE:-seeker20th/mmf-tmb-trackio}"
export TRACKIO_SPACE_SDK="${TRACKIO_SPACE_SDK:-static}"
export UTERUS_HEADLESS=1
export UTERUS_STAGE="${UTERUS_STAGE:-embed}"   # Step A only: no fitting
export UTERUS_SHARD_DIR="${UTERUS_SHARD_DIR:-/tmp/mmf_shards}"
export UTERUS_INDEX_FILE="${UTERUS_INDEX_FILE:-$HOME/mmf_tmb/manifests/dataset_index.parquet}"
export UTERUS_SLIDE_LIMIT="${UTERUS_SLIDE_LIMIT:-0}"   # 0 means no limit: use every slide
export UTERUS_WORK="${UTERUS_WORK:-$HOME/mmf_tmb/work/dtfd}"
export UTERUS_SPLIT_FILE="${UTERUS_SPLIT_FILE:-$HOME/mmf_tmb/splits/track_d_all_but_cptac_external_test.csv}"
cd "$HOME/mmf_tmb" || exit 1
mkdir -p "$HOME/mmf_tmb/runs/dtfd" "$UTERUS_WORK"

NB=notebooks/benchmarking/Zhang_2025_DTFD_Cell_MIL_Replication/tcga_ucec_dtfd_cell_mil_replication_v2.py
CRED="$HOME/.config/pydata/pydata_google_credentials.json"
[ -f "$CRED" ] || { echo "FATAL: no Drive credentials at $CRED"; exit 1; }
V=/tmp/bench-venv

# the notebook's declared dependencies, extracted from its PEP 723 block
$V/bin/python - "$NB" > /tmp/reqs.txt 2>/dev/null <<'PY' || true
import re, sys
t = open(sys.argv[1]).read()
m = re.search(r"# dependencies = \[(.*?)\]", t, re.S)
print("\n".join(re.findall(r'"([^"]+)"', m.group(1))) if m else "")
PY

if ! $V/bin/python -c "import torch, marimo, spams, numba" 2>/dev/null; then
  echo "=== building env: notebook deps + torch cu128"
  printf 'torch==2.10.0+cu128\n' > /tmp/ts-constraints.txt
  uv venv --seed --clear --python 3.12 $V >/dev/null 2>&1 || exit 1
  uv pip install --python $V/bin/python \
    --index-url https://download.pytorch.org/whl/cu128 \
    --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
    --constraint /tmp/ts-constraints.txt torch torchvision >/dev/null 2>&1 || exit 1
  uv pip install --python $V/bin/python -r /tmp/reqs.txt marimo trackio "trackio[spaces]" \
    setuptools >/dev/null 2>&1 || uv pip install --python $V/bin/python -r /tmp/reqs.txt marimo trackio
  $V/bin/python -c "import numba, spams" 2>/dev/null || uv pip install --python $V/bin/python numba spams-bin >/dev/null 2>&1
fi
export GOOGLE_OAUTH_CLIENT_ID="$($V/bin/python -c "import json;print(json.load(open('$CRED'))['client_id'])")"
export GOOGLE_OAUTH_CLIENT_SECRET="$($V/bin/python -c "import json;print(json.load(open('$CRED'))['client_secret'])")"
[ -n "$GOOGLE_OAUTH_CLIENT_ID" ] && [ -n "$GOOGLE_OAUTH_CLIENT_SECRET" ] || { echo "FATAL: OAuth env empty"; exit 1; }

$V/bin/python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
echo "deps: $(wc -l < /tmp/reqs.txt) declared | slide_limit=$UTERUS_SLIDE_LIMIT | work=$UTERUS_WORK"

echo "=== dashboard + cloudflare quick tunnel"
( setsid nohup /tmp/bench-venv/bin/python "$HOME/mmf_tmb/scripts/embed_dashboard.py" \
    > "$HOME/mmf_tmb/runs/dtfd/dashboard_http.log" 2>&1 < /dev/null & )
( setsid nohup "$HOME/bin/cloudflared" tunnel --no-autoupdate --protocol http2 \
    --url http://127.0.0.1:8765 > "$HOME/mmf_tmb/runs/dtfd/dashboard_tunnel.log" 2>&1 < /dev/null & )
for _ in $(seq 1 40); do
  TUNNEL_URL=$(grep -oE "https://[a-z0-9-]+\.trycloudflare\.com" "$HOME/mmf_tmb/runs/dtfd/dashboard_tunnel.log" 2>/dev/null | head -1)
  [ -n "$TUNNEL_URL" ] && break
  sleep 2
done
echo "DASHBOARD_URL=${TUNNEL_URL:-none}"
# only record a hostname we actually observed; an empty file sent us hunting last time
[ -n "$TUNNEL_URL" ] && echo "$TUNNEL_URL" > "$HOME/mmf_tmb/runs/dtfd/dashboard_url.txt"

echo "=== stage=$UTERUS_STAGE (embed writes features only)"
$V/bin/python -m marimo export html "$NB" -o "$HOME/mmf_tmb/runs/dtfd/export.html" \
  > "$HOME/mmf_tmb/runs/dtfd/export.log" 2>&1
rc=$?
echo "=== export exit=$rc"
tail -20 "$HOME/mmf_tmb/runs/dtfd/export.log" 2>/dev/null
echo "=== publishing telemetry"
$V/bin/python -c "import sys; sys.path.insert(0,'.'); from mmf_tmb import tracking; print(tracking.publish())" || true
echo "=== finished $(date) rc=$rc"
exit $rc
