#!/bin/bash

source ${HOME}/.bashrc
# conda activate brain_signature

tasks=(
    mid
    sst
    nback
)

for task in "${tasks[@]}"; do
    uv run python fit_longitudinal.py "$task"
done