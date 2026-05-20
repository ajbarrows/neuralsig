#!/bin/bash
#SBATCH --job-name=ns_joint
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=9
#SBATCH --output=logs/joint_%j.out
#SBATCH --error=logs/joint_%j.err
#SBATCH --mail-type=ALL

source ${HOME}/.bashrc

# 3 tasks run in parallel; each gets 3 workers for contrast-level parallelism
CPUS_PER_TASK=3

for task in mid sst nback; do
    uv run python fit_joint_model.py --n_jobs=$CPUS_PER_TASK "$task" \
        > logs/joint_${task}_${SLURM_JOB_ID}.out 2>&1 &
done

wait
