# brain-signature

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Neural "signature" classification project.

## Setup

Use `make requirements` to configure UV venv.

Filepaths are defined in `conf/filepaths.yaml`

## Procedure

```
cd brain_signature
uv run python data.py
```
Example shell scripts are included for submission to SLURM clusters, but they are not necessary.

`cd ../slurm/`

For task in {mid, sst, nback}:

```
uv run python fit_longitudinal.py {task}
uv run python fit_behavioral.py {task}

# sensitivity analyses
uv run python fit_neuralsig.py --complete_cases=True {task}
```

For task in {mid, sst, nback}:

```
uv run python fit_subtypes.py {task}
```

```
uv run python produce_paper_figures.py

```

For reports and diagnostic plots (e.g., supplemental materials):

```
uv run produce_plots.py

cd ..
make supplement
```