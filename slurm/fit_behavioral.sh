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
           --wrap="uv run python fit_behavioral.py --n_cores=$cpus $task"
}

# Pooled variant: loads {task}_pooled.pkl, saves to behavioral/{task}_pooled.pkl
submit_pooled_job() {
    local task=$1
    local time=$2
    local mem=$3
    local cpus=$4

    sbatch --job-name="nsbeh_pooled_$task" \
           --time="$time" \
           --mem="$mem" \
           --cpus-per-task="$cpus" \
           --output="logs/nsigbehavior_pooled_${task}_%j.out" \
           --error="logs/nsigbehavior_pooled_${task}_%j.err" \
           --mail-type="ALL" \
           --wrap="uv run python fit_behavioral.py --n_cores=$cpus --pool_timepoints $task"
}

source ${HOME}/.bashrc


tasks=(
    # mid
    # sst
    # nback
)

# for task in "${tasks[@]}"; do
#     submit_job "$task" "00:30:00" "32G" "8"
#     sleep 1
# done

pooled_tasks=(
    # mid
    # sst
    nback
)

for task in "${pooled_tasks[@]}"; do
    submit_pooled_job "$task" "00:30:00" "32G" "8"
    sleep 1
done

