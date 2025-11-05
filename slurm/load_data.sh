#!/bin/bash

#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --mem=64G
#SBATCH --job-name=nsig_data
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=ajbarrow@uvm.edu


# set -x

source ${HOME}/.bashrc
conda activate brain_signature

cd ../brain_signature
python data.py
