#!/bin/bash
# Waits for the Slurm controller to answer, then submits the compute-node job.
# Runs detached on the login node; there is no working cron on this cluster.
LOG="$HOME/uterus_tmb/submit-watch.log"
echo "$(date) watcher started" >> "$LOG"
for i in $(seq 1 720); do
  if scontrol ping 2>/dev/null | grep -q "UP"; then
    echo "$(date) controller UP, submitting" >> "$LOG"
    sbatch "$HOME/uterus_tmb/scripts/run_compute.sbatch" >> "$LOG" 2>&1
    exit 0
  fi
  sleep 60
done
echo "$(date) gave up after 12h" >> "$LOG"
