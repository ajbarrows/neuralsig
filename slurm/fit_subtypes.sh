#!/bin/bash

source ${HOME}/.bashrc

tasks=(
    mid
    sst
    nback
)

for task in "${tasks[@]}"; do
    uv run python fit_subtypes.py "$task"
done
