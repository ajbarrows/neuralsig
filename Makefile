#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = brain_signature
PYTHON_VERSION = 3.10
PYTHON_INTERPRETER = uv run python

#################################################################################
# COMMANDS                                                                      #
#################################################################################


## Install Python dependencies
.PHONY: requirements
requirements:
	uv sync --all-groups

## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete


## Lint using ruff (use `make format` to do formatting)
.PHONY: lint
lint:
	ruff format --check
	ruff check

## Format source code with ruff
.PHONY: format
format:
	ruff check --fix
	ruff format



## Run the test suite (synthetic data only)
.PHONY: test
test:
	uv run pytest tests

## Set up Python interpreter environment
.PHONY: create_environment
create_environment:
	uv sync --all-groups
	uv run python -m ipykernel install --user --name brain_signature --display-name "Brain Signature"
	@echo ">>> uv environment created. Run commands with:\nuv run python ..."

## Register the uv venv as a Jupyter kernel for Quarto
.PHONY: register_kernel
register_kernel:
	uv run python -m ipykernel install --user --name brain_signature --display-name "Brain Signature"

## Render the Quarto website using the uv venv
.PHONY: render
render:
	QUARTO_PYTHON=$(shell pwd)/.venv/bin/python quarto render reports/quarto/

## Preview the Quarto website using the uv venv
.PHONY: preview
preview:
	QUARTO_PYTHON=$(shell pwd)/.venv/bin/python quarto preview reports/quarto/

## Render the paper companion website (two-page standalone site)
.PHONY: render_paper
render_paper:
	QUARTO_PYTHON=$(shell pwd)/.venv/bin/python quarto render quarto_paper/

## Write supplement tables as .tex files to reports/supplement/
.PHONY: supplement
supplement:
	cd slurm && uv run python produce_supplement_tables.py

## Write reports/results_summary.md and the manuscript's numbers (reports/supplement/numbers.tex)
.PHONY: summary
summary:
	cd slurm && uv run python produce_results_summary.py





#################################################################################
# PROJECT RULES                                                                 #
#################################################################################



#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
