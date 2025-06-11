#!/bin/bash

# Job configurations
submit_job() {
    local task=$1
    local timepoint=$2
    local time=$3
    local mem=$4
    local cpus=$5
    
    sbatch --job-name="nsbeh_$task" \
           --time="$time" \
           --mem="$mem" \
           --cpus-per-task="$cpus" \
           --output="logs/nsigbehavior_${task}_%j.out" \
           --error="logs/nsigbehavior_${task}_%j.err" \
           --mail-type="ALL" \
           --wrap="python fit_behavioral.py --timepoint=$timepoint --n_cores=$cpus $task"
}

source ${HOME}/.bashrc
conda activate brain_signature

timepoints=(
    # baseline_year_1_arm_1
    # 2_year_follow_up_y_arm_1
    4_year_follow_up_y_arm_1
    # 6_year_follow_up_y_arm_1
)

tasks=(
    # mid
    sst
    # nback
)

for timepoint in "${timepoints[@]}"; do
    for task in "${tasks[@]}"; do
        submit_job "$task" "$timepoint" "8:00:00" "32G" "16"
        sleep 1
    done
done
