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
           --wrap="uv run python fit_neuralsig.py --n_cores=$cpus $task"

}
#    --wrap="python fit_neuralsig.py --n_cores=$cpus $task"


# Pooled-timepoints variant: saves to {task}_pooled.pkl (distinct from {task}.pkl)
submit_pooled_job() {
    local task=$1
    local time=$2
    local mem=$3
    local cpus=$4

    sbatch --job-name="neuralsig_pooled_$task" \
           --time="$time" \
           --mem="$mem" \
           --cpus-per-task="$cpus" \
           --output="logs/neuralsig_pooled_${task}_%j.out" \
           --error="logs/neuralsig_pooled_${task}_%j.err" \
           --mail-type="ALL" \
           --wrap="uv run python fit_neuralsig.py --n_cores=$cpus --pool_timepoints $task"

}

#    --wrap="python fit_neuralsig.py --n_cores=$cpus --pool_timepoints $task"


source ${HOME}/.bashrc
# conda activate brain_signature

# Submit per-timepoint jobs
# submit_job "mid" "20:00:00" "32G" "16"
# submit_job "sst" "6:00:00" "32G" "16"
# submit_job "nback" "3:00:00" "16G" "8"

# Submit pooled-timepoint jobs (increased memory/time for ~4x data)
# submit_pooled_job "mid" "48:00:00" "64G" "16"
submit_pooled_job "sst" "6:00:00" "64G" "16"
# submit_pooled_job "nback" "1:00:00" "32G" "8"