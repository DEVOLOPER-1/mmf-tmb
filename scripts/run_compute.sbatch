#!/bin/bash
#SBATCH --job-name=mmf-tmb-tile
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=2-23:00:00
#SBATCH --output=/nfs/slurm/%u/uterus_tmb/logs/tile_%j.out
#SBATCH --error=/nfs/slurm/%u/uterus_tmb/logs/tile_%j.err

# Builds its own interpreter on the node it lands on: a login-built venv resolves to a
# different Python here (3.10 vs 3.12) and its wheels stop importing.
#
# Cluster facts this script depends on (from /etc/slurm/slurm.conf and the portal guide):
#   * do NOT name a partition. The live cluster (verified 2026-12-02) reported `main`,
#     while /etc/slurm/slurm.conf on login2 declares `debug` as the only Default=YES
#     partition; naming either one risks "invalid partition" on a reconfigured controller.
#   * nodes are gpu1/gpu2/gpu3/gpu5srv, all a100 machines that also carry 128 CPUs each
#   * request within the TIGHTER of the two documented policies: the portal guide says
#     5 CPUs and 32 GB per job, the server-side Lua plugin allows 8 CPUs and 64 GB.
#     5 CPUs / 32 GB is valid under both; walltime may reach 36 h (guide) or 72 h (plugin).
#   * home + NFS quota is 30 GB, so slides and tars go to node-local /tmp, never $HOME
#   * compute work must never run on the login node: always sbatch
#   * no --gres is requested: tiling is CPU-only and GPU hours are metered (200/month)
set -uo pipefail
echo "start $(date) on $(hostname)"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/tmp/uvcache
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=2
export PYTHONUNBUFFERED=1

UV=$HOME/.local/bin/uv
ENV=/tmp/envt
WORK=/tmp/uterus_scratch

mkdir -p "$WORK" "$HOME/uterus_tmb/logs"
if [ ! -x "$ENV/bin/python" ]; then
  "$UV" venv --python 3.12 "$ENV" || exit 1
fi
"$UV" pip install --python "$ENV/bin/python" marimo polars pyarrow numpy pillow \
    opencv-python-headless openslide-python openslide-bin tqdm universal-pathlib \
    fsspec gdrive-fsspec google-api-python-client \
    wsidicom pydicom idc-index 2>&1 | tail -3
"$ENV/bin/python" -c "import marimo, cv2, openslide, gdrive_fsspec; print('env ready')" || exit 1

cd "$HOME/uterus_tmb" || exit 1
export UTERUS_CONFIG="${1:-$HOME/uterus_tmb/configs/full.json}"
echo "config: $UTERUS_CONFIG"

# Live progress from the compute node: serve the notebook's local dashboard dir and
# open a quick tunnel. The URL is written to NFS so it can be read from any login node,
# and also echoed. If Cloudflare refuses (rate limit from cluster egress), the Cloudflare
# status file the notebook pushes to Drive remains the fallback.
TUNNEL_URL=""
if [ -x "$HOME/bin/cloudflared" ]; then
  ( cd "$WORK" && setsid nohup python3 -m http.server 8765 --bind 127.0.0.1 \
      > "$WORK/dashboard_http.log" 2>&1 < /dev/null & )
  ( setsid nohup "$HOME/bin/cloudflared" tunnel --no-autoupdate --protocol http2 \
      --url http://127.0.0.1:8765 > "$WORK/dashboard_tunnel.log" 2>&1 < /dev/null & )
  for _ in $(seq 1 20); do
    TUNNEL_URL=$(grep -oE "https://[a-z0-9-]+\.trycloudflare\.com" "$WORK/dashboard_tunnel.log" 2>/dev/null | head -1)
    [ -n "$TUNNEL_URL" ] && break
    sleep 3
  done
  if [ -n "$TUNNEL_URL" ]; then
    echo "$TUNNEL_URL" > "$HOME/uterus_tmb/logs/tunnel_${SLURM_JOB_ID}.url"
    echo "DASHBOARD_URL=${TUNNEL_URL}/dashboard.html"
  else
    echo "DASHBOARD_URL=unavailable (see $WORK/dashboard_tunnel.log)"
    echo "unavailable" > "$HOME/uterus_tmb/logs/tunnel_${SLURM_JOB_ID}.url"
  fi
fi

"$ENV/bin/python" -m marimo export html notebooks/01_wsi_tiling.py -o "$WORK/report.html"
rc=$?

# Outputs are on Drive; the slide and its tars are disposable on node-local /tmp.
rm -rf "$WORK/wsi_download" "$WORK/wsi_out" 2>/dev/null
echo "finished $(date) rc=$rc"
du -sh "$WORK" 2>/dev/null || true
exit $rc
