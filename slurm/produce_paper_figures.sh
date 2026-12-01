#!/bin/bash

source ${HOME}/.bashrc

sbatch --partition=general \
       --nodes=1 \
       --ntasks=1 \
       --cpus-per-task=4 \
       --time="00:30:00" \
       --mem="128G" \
       --job-name="paper_figures" \
       --output="logs/paper_figures_%j.out" \
       --error="logs/paper_figures_%j.err" \
       --mail-type=ALL \
       --wrap="bash -lc 'module load apptainer hcp-workbench && uv run python produce_paper_figures.py'"
