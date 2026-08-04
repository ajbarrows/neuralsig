#!/bin/bash

# Job configurations
submit_job() {
    local task=$1
    local time=$2
    local mem=$3
    local cpus=$4

    sbatch --job-name="neuralsig_sensitivity_$task" \
           --time="$time" \
           --mem="$mem" \
           --cpus-per-task="$cpus" \
           --output="logs/neuralsig_sensitivity_${task}_%j.out" \
           --error="logs/neuralsig_sensitivity_${task}_%j.err" \
           --mail-type="ALL" \
           --wrap="uv run python fit_neuralsig_sensitivity.py --n_cores=$cpus $task"

}

source ${HOME}/.bashrc

# Single hyperparameter-tuned fits (no outer CV) are far cheaper than the production
# fit_neuralsig.sh runs, so resources here start modest — adjust after observing
# actual wall time from the first submission (mid has by far the most contrasts).
submit_job "mid"   "4:00:00" "16G" "8"
submit_job "sst"   "2:00:00" "8G"  "4"
# submit_job "nback" "1:00:00" "8G"  "4"
