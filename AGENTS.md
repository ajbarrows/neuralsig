# AGENTS.md — brain_signature

Instructions for AI coding assistants working in this repository. This is the single source of
agent guidance: `CLAUDE.md` is a symlink to this file. The project does neural signature
classification on ABCD Study task fMRI (MID, SST, N-Back); see `README.md` for the science.

## Data access policy

The rules below apply to every AI assistant working in this project. They can be relaxed on one
machine by an `AGENTS.local.md` in the project root (gitignored).
Follow it only if it exists and names you as a trusted agent; otherwise these rules apply in full.
Data-use agreements (ABCD DUA) apply to every agent, trusted or not.

## Data rules

- **Never read files in `data/` or `models/`**: refer to them through the path keys in
  `conf/filepaths.yaml` instead. Model pickles and sensitivity parquets contain participant-level
  data.
- **Never read `reports/` tables, `archive/`, or `slurm/logs/` beyond job status**: these may
  echo data. For logs, check only whether a job finished or failed.
- **Never include data file contents in responses**: describe schemas and column names only.
- **Never suggest committing data or model files**: they are gitignored by design.
- **Never read Jupyter notebooks (`notebooks/*.ipynb`)**: their outputs may contain raw data.
- **Never run notebooks**: their output can include data.
- **Tests use synthetic data only**: never point a test at `data/` or `models/`.

If uncertain whether something is sensitive, assume it is.

## Project structure

```
brain_signature/
├── brain_signature/        <- Python package
│   ├── data.py             <- Load/preprocess tabulated ABCD fMRI (Destrieux + ASEG)
│   ├── model.py            <- BaseTask (neural signatures), BehaviorModel, LongModel
│   ├── joint_model.py      <- Joint cross-task model
│   ├── subtypes.py         <- Performance-trajectory subtype analysis
│   ├── plot.py             <- Plotting primitives (ROC, ICC, behavioral, sensitivity, ...)
│   ├── figure_pipeline.py  <- Per-task figure runs used by slurm/produce_*plots.py
│   ├── brain_plots.py      <- yabplot brain maps; load_polydata_paths() reads the config
│   └── paper_figures.py    <- Manuscript figure and table builders
├── conf/
│   ├── filepaths.yaml      <- All data/model/figure/template paths (relative to slurm/)
│   ├── parameters.yaml     <- Timepoints, contrasts, active contrast_names, covariates
│   └── mappings.yaml       <- Variable renames, ROI drop lists, behavioral measures
├── slurm/                  <- Thin entry points (*.py) and sbatch wrappers (*.sh); run from here
│   └── logs/               <- Job output (gitignored)
├── tests/                  <- pytest suite (synthetic data)
├── resources/              <- Surface/atlas templates for brain plots (gitignored; local only)
├── data/                   <- raw/, interim/, processed/, external/, exported/ (gitignored)
├── models/                 <- Pickled fits: neuralsig/, behavioral/, longitudinal/, joint/, subtypes/
├── reports/figures/        <- Generated figures, by task plus paper/ (gitignored)
├── quarto/                 <- Internal progress site (gitignored; never publish)
├── quarto_paper/           <- Online supplement / paper companion site (tracked)
├── notebooks/              <- Exploratory notebooks (gitignored; never read or run)
└── archive/                <- Retired reports, notebooks and site pages (gitignored)
```

Keep new analysis logic in the package; `slurm/*.py` should only parse arguments, load config
and models, and call package functions.

## Pipeline

All pipeline scripts resolve `../conf/*.yaml` relative to the working directory, so run them
from `slurm/` (use the `.sh` wrappers on the cluster):

1. `load_data.sh`: process raw tabulated data into parquet (runs `brain_signature/data.py`
   from inside the package directory)
2. `fit_neuralsig.py {mid,sst,nback}`: neural signature models (plus `_pooled`, `_complete_cases`
   and `fit_neuralsig_sensitivity.py` variants)
3. `fit_behavioral.py`, `fit_longitudinal.py`, `fit_joint_model.py`, `fit_subtypes.py`
4. `produce_plots.py {task}`, `produce_sensitivity_plots.py`, `produce_complete_case_plots.py`,
   `produce_paper_figures.py`
5. `produce_supplement_tables.py` (or `make supplement`): supplement tables as standalone
   `.tex` files in `reports/supplement/`, `\input` into the hand-written supplement
6. From the repo root: `make render` (progress site) or `make render_paper`

`run_pipeline.sh` chains the stages with SLURM dependencies; it is a dry run unless given
`--submit`. Stage toggles can be overridden from the environment (`RUN_DATA=false ...`).
`smoke_test.py` is a quick real-data pre-flight check of the fit path (prints checks only).

Brain maps need Connectome Workbench: `module load apptainer hcp-workbench`. RHEL 9.8 nodes
lack the OpenGL library (`libglapi`) Workbench needs, so `wb_command` from the module runs
inside `containers/workbench.sif` (Rocky 9.6 runtime libraries only; rebuild with
`apptainer build containers/workbench.sif containers/workbench.def`). The image path is
`wb_container` in `filepaths.yaml`. PyVista renders off-screen; VTK's "bad X server
connection" warning in job logs is harmless.

Data flow: raw tabulated CSVs → `data.py` → processed parquet → `BaseTask.fit_all_models()` →
`models/neuralsig/*.pkl` → `BehaviorModel` / `LongModel` / joint / subtype models → figures in
`reports/figures/` → Quarto sites.

## Environment

- This runs on HPC compute nodes (SLURM), including interactive sessions; inside an allocation,
  submit jobs with `sbatch`, since `srun` would try to start a step in the current allocation.
- Python is managed only with uv (`uv run`, `uv sync`); don't use conda or pip directly.
- Non-Python tools come from `module load` (e.g. `apptainer`, `hcp-workbench`); in batch jobs
  use `bash -lc 'module load ... && uv run python ...'`. Don't hardcode tool install paths.

## Commands

```bash
make requirements   # uv sync --all-groups
make test           # pytest (synthetic data)
make format         # ruff check --fix + ruff format
make lint           # ruff format --check + ruff check
make clean          # remove caches
make render         # render quarto/ (progress site)
make render_paper   # render quarto_paper/ (online supplement)
make supplement     # supplement tables -> reports/supplement/*.tex
make supplement_preview  # preview PDF of those tables (quarto_paper/_supplement.pdf)
```

Run Python with `uv run python ...`. Ruff line length is 99.

## Architecture notes

- `BaseTask(task_name, timepoints, contrasts)` holds results as nested dicts,
  `{timepoint: {contrast: ...}}`, in `model_results`, `neural_signature` and `data`;
  `compute_neural_signature()` applies the Haufe transform to cached fold estimators (no re-fit).
- Splits are family-grouped: `_prepare_data()` adds a non-input `split_group` column holding
  each row's family ID (`mappings.yaml` → `family`; built into `family.parquet` by
  `data.load_family_ids()`; never a covariate). The test split, outer 5-fold CV and inner
  param-search CV all use `model.group_strategy()`, so siblings, and each participant's rows,
  never fall on both sides of a split. Participants without a family ID are their own family.
- Signatures (`signature_method="refit"`): CV fits estimate performance only. The Haufe map
  comes from `fit_refit_models()` (one tuned fit on the training split), and `predictions` /
  `diff` are out-of-fold (`get_oof_predictions()`; test participants get the fold-model mean).
  `prediction_source` and `refit_test_auc` are stored alongside. Pickles without the attribute
  use the legacy `"best_fold"` method.
- Sample-size sensitivity subsamples come from the training split only (`pool="train"`), so the
  largest subsample is the refit's own data. Each row records `split_fingerprint`, and
  `plot.check_sensitivity_split()` warns if it doesn't match the reference model's split.
- `BehaviorModel` and `LongModel` copy a fitted `BaseTask`'s attributes via `__dict__.update()`.
- Models save and load as pickles (`.save(filepaths, append=...)`, `Class.load(path)`); suffixes
  `_pooled` and `_complete_cases` distinguish variants, and must not collide on export.
- `parameters.yaml` defines the fitted contrasts (`{task}_contrasts`, currently 10 for MID) and,
  separately, the subset that is plotted (`contrast_names`). Plot scripts filter a loaded model's
  contrasts to `contrast_names`, so older pickles fitted on more contrasts still plot cleanly.
- Fitting scripts take `n_jobs` from `--n_cores` or `SLURM_CPUS_PER_TASK` (else the CPU count).
  Behavioral LMEs run in parallel across dependent variables (joblib); plotting stays sequential
  because statsmodels `conf_int()` deadlocks under parallel BLAS there.
- Paper figures and tables label the N-Back task "EN-Back" (emotional N-Back); keep new paper
  labels consistent with `paper_figures.TASK_NAME_MAP` and `mappings.yaml`.
- Key dependencies: BPt (forked: `tony/fix-residualizer`), abcd_tools, bp-neurotools, yabplot,
  statsmodels, scikit-learn 1.1, pandas 1.5, nilearn.

## Conventions

- Paths come from `conf/filepaths.yaml`; don't hardcode new paths in scripts.
- Haufe-transformed features and `diff` scores are oriented condition_1 − condition_0
  (class-1 probability column). `tests/test_haufe.py` guards this; keep new extraction code
  consistent.
- `BPt.Dataset` objects need a unique index of `['src_subject_id', 'eventname', 'cond']`.
- Notebooks are stripped of outputs by the `nbstripout` pre-commit hook, but they are not tracked.

## Publishing

Never publish the rendered sites (`quarto/_site/`, `quarto_paper/_site/`) anywhere unless
explicitly asked.
