#!/bin/bash
#SBATCH --job-name=nsbeh_all
#SBATCH --time=01:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=24
#SBATCH --output=logs/nsigbehavior_all_%j.out
#SBATCH --error=logs/nsigbehavior_all_%j.err
#SBATCH --mail-type=ALL

source ${HOME}/.bashrc

CPUS_PER_TASK=4

tasks=(mid sst nback)

for task in "${tasks[@]}"; do
    uv run python fit_behavioral.py --n_cores=$CPUS_PER_TASK "$task" \
        > logs/nsigbehavior_${task}_${SLURM_JOB_ID}.out 2>&1 &
    uv run python fit_behavioral.py --n_cores=$CPUS_PER_TASK --pool_timepoints "$task" \
        > logs/nsigbehavior_pooled_${task}_${SLURM_JOB_ID}.out 2>&1 &
done

wait
