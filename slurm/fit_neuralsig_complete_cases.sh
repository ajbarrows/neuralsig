#!/bin/bash

# Job configurations
submit_job() {
    local task=$1
    local time=$2
    local mem=$3
    local cpus=$4
    
    sbatch --job-name="neuralsig_$task" \
           --time="$time" \
           --mem="$mem" \
           --cpus-per-task="$cpus" \
           --output="logs/neuralsig_${task}_%j.out" \
           --error="logs/neuralsig_${task}_%j.err" \
           --mail-type="ALL" \
           --wrap="python fit_neuralsig.py --n_cores=$cpus --complete_cases=True $task "
}

source ${HOME}/.bashrc
conda activate brain_signature

# Submit each job
submit_job "mid" "15:00:00" "32G" "16"
submit_job "sst" "3:00:00" "32G" "16"
submit_job "nback" "2:00:00" "16G" "8"