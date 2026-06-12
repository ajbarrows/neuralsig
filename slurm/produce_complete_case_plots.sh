#!/bin/bash

source ${HOME}/.bashrc

sbatch --partition=general \
       --nodes=1 \
       --ntasks=1 \
       --cpus-per-task=4 \
       --time="2:00:00" \
       --mem="64G" \
       --job-name="plot_complete_cases" \
       --output="logs/plot_complete_cases_%j.out" \
       --error="logs/plot_complete_cases_%j.err" \
       --mail-type=ALL \
       --wrap="uv run python produce_complete_case_plots.py"
