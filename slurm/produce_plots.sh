#!/bin/bash

#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=3:00:00
#SBATCH --mem=64G
#SBATCH --job-name=plot_nsig
#SBATCH --output=logs/nsigplot_%j.out
#SBATCH --error=logs/nsigplot_%j.err
#SBATCH --mail-type=ALL

# set -x

source ${HOME}/.bashrc
# conda activate brain_signature

uv run python produce_plots.py
