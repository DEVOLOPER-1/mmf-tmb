#!/bin/bash
#SBATCH --job-name=ucec_tiles
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# UCEC multi-cohort tiling on MOHESR-HPC.
#   sbatch run_pipeline.sbatch /path/to/config.json
#
# Cluster facts this script is built around:
#   * hard caps: 8 CPUs, 64 GB RAM, 72 h walltime per job (submit plugin)
#   * no `pip install` as the first token of a line (blocked) -> use the env's absolute pip, from login2
#   * $HOME is the only writable FS; /scratch is root-owned. Keep the working set small.
#   * compute-node egress measured ~33 MB/s -> ~9 h for the 1,054 GB Tier-0 slide set
#   * no cron on this cluster: long work must live inside a job

set -euo pipefail
cd "$HOME"

CONFIG="${1:-$HOME/ucec_config.json}"
NOTEBOOK="${NOTEBOOK:-$HOME/ucec/tcga_ucec_multi_cohort_tiling_v8.py}"
PY="${PY:-$HOME/envs/marimo/bin/python}"

echo "start $(date) on $(hostname)"
echo "config=$CONFIG notebook=$NOTEBOOK"
/usr/bin/nvidia-smi -L || true

mkdir -p "$HOME/uterus_tmb/scratch" logs

# The notebook reads its config from $UTERUS_CONFIG when argv cannot be forwarded.
export UTERUS_CONFIG="$CONFIG"
# Keep numeric libraries single-threaded: parallelism lives in the notebook's worker pool.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export POLARS_MAX_THREADS=2

# `marimo run` waits for a browser session, so batch execution goes through `export`,
# which runs every cell and exits when the pipeline cell finishes.
"$PY" -m marimo export html "$NOTEBOOK" -o "$HOME/uterus_tmb/scratch/run_report_${SLURM_JOB_ID:-local}.html"

echo "finished $(date)"
echo "--- status ---"
cat "$HOME/uterus_tmb/scratch/status.txt" || true
echo "--- tail of progress ---"
tail -5 "$HOME/uterus_tmb/scratch/progress.jsonl" || true
