#!/bin/bash

source ${HOME}/.bashrc

submit_job() {
    local task=$1
    local time=$2
    local mem=$3

    sbatch --partition=general \
           --nodes=1 \
           --ntasks=1 \
           --cpus-per-task=4 \
           --time="$time" \
           --mem="$mem" \
           --job-name="plot_nsig_${task}" \
           --output="logs/nsigplot_${task}_%j.out" \
           --error="logs/nsigplot_${task}_%j.err" \
           --mail-type=ALL \
           --wrap="uv run python produce_plots.py $task"
}

# MID has 37 contrasts; N-Back and SST are much smaller
submit_job "mid"   "8:00:00" "64G"
submit_job "nback" "2:00:00" "32G"
submit_job "sst"   "2:00:00" "32G"
