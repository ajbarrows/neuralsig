#!/bin/bash

# Job configurations
submit_job() {
    local task=$1
    local time=$2
    local mem=$3
    local cpus=$4
    
    sbatch --job-name="nsbeh_$task" \
           --time="$time" \
           --mem="$mem" \
           --cpus-per-task="$cpus" \
           --output="logs/nsigbehavior_${task}_%j.out" \
           --error="logs/nsigbehavior_${task}_%j.err" \
           --mail-type="ALL" \
           --wrap="python fit_behavioral.py --n_cores=$cpus $task "
}

source ${HOME}/.bashrc
conda activate brain_signature

# Submit each job
submit_job "mid" "4:00:00" "32G" "16"
submit_job "sst" "4:00:00" "32G" "16"
submit_job "nback" "2:00:00" "32G" "16"