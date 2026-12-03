#!/bin/bash
#SBATCH --job-name=mmf-tmb-tile
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=06:00:00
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
    fsspec gdrive-fsspec google-api-python-client 2>&1 | tail -3
"$ENV/bin/python" -c "import marimo, cv2, openslide, gdrive_fsspec; print('env ready')" || exit 1

cd "$HOME/uterus_tmb" || exit 1
export UTERUS_CONFIG="${1:-$HOME/uterus_tmb/configs/drive_ucs.json}"
echo "config: $UTERUS_CONFIG"
exec "$ENV/bin/python" -m marimo export html notebooks/01_wsi_tiling.py -o "$WORK/report.html"
