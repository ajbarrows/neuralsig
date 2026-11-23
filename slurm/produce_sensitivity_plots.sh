#!/bin/bash

source ${HOME}/.bashrc

sbatch --partition=general \
       --nodes=1 \
       --ntasks=1 \
       --cpus-per-task=2 \
       --time="0:15:00" \
       --mem="8G" \
       --job-name="plot_sensitivity" \
       --output="logs/sensitivity_%j.out" \
       --error="logs/sensitivity_%j.err" \
       --mail-type=ALL \
       --wrap="uv run python produce_sensitivity_plots.py"
