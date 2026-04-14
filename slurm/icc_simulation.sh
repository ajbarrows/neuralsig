#!/bin/bash

#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=2:00:00
#SBATCH --mem=32G
#SBATCH --job-name=icc_simulation
#SBATCH --output=logs/icc_simulation_%j.out
#SBATCH --error=logs/icc_simulation_%j.err
#SBATCH --mail-type=ALL

source ${HOME}/.bashrc

uv run python ../notebooks/icc_simulation.py
