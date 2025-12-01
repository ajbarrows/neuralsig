#!/bin/bash

source ${HOME}/.bashrc
conda activate brain_signature

tasks=(
    mid
    sst
    # nback
)

for task in "${tasks[@]}"; do
    python fit_longitudinal.py "$task"
done