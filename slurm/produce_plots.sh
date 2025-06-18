#!/bin/bash

#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=2:00:00
#SBATCH --mem=128G
#SBATCH --job-name=plot_nsig
#SBATCH --output=logs/nsigplot_%j.out
#SBATCH --error=logs/nsigplot_%j.err
#SBATCH --mail-type=ALL

# set -x

source ${HOME}/.bashrc
conda activate brain_signature

python produce_plots.py
