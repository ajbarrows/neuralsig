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
           --wrap="python fit_neuralsig.py $task"
}

# Submit each job
submit_job "mid" "12:00:00" "256G" "16"
submit_job "sst" "20:00:00" "300G" "16"
submit_job "nback" "05:00:00" "200G" "8"