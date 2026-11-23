# AGENTS.md — brain_signature

Instructions for AI coding assistants working in this repository. Neural signature
classification on ABCD Study task fMRI (MID, SST, N-Back); see `README.md` for the science.

## Data access policy

The rules below apply to every AI assistant working in this project. They can be relaxed on one
machine by an `AGENTS.local.md` in the project root (gitignored).
Follow it only if it exists and names you as a trusted agent; otherwise these rules apply in full.
Data-use agreements (ABCD DUA) apply to every agent, trusted or not.

## Data rules

- **Never read files in `data/` or `models/`** — refer to them through the path keys in
  `conf/filepaths.yaml` instead. Model pickles and sensitivity parquets contain participant-level
  data.
- **Never read `reports/` tables or `slurm/logs/` beyond job status** — logs may echo data; check
  only whether a job finished or failed.
- **Never include data file contents in responses** — describe schemas and column names only.
- **Never suggest committing data or model files** — they are gitignored by design.
- **Never read Jupyter notebooks (`notebooks/*.ipynb`)** — their outputs may contain raw data.
- **Never run notebooks** — their output can include data.

If uncertain whether something is sensitive, assume it is.

## Project structure

```
brain_signature/
├── brain_signature/      <- Python package
│   ├── data.py           <- Load/preprocess tabulated ABCD fMRI (Destrieux + ASEG)
│   ├── model.py          <- BaseTask (neural signatures), BehaviorModel, LongModel
│   ├── joint_model.py    <- Joint cross-task model
│   ├── subtypes.py       <- Sample-size / performance-trajectory subtype analysis
│   ├── plot.py           <- General plotting
│   ├── brain_plots.py    <- yabplot brain maps (needs resources/ + wb_command)
│   └── paper_figures.py  <- Manuscript figure builders
├── conf/
│   ├── filepaths.yaml    <- All data/model/figure paths (relative to slurm/)
│   ├── parameters.yaml   <- Timepoints, contrasts, covariates
│   └── mappings.yaml     <- Variable renames, ROI drop lists, behavioral measures
├── slurm/                <- Pipeline entry points (*.py) and sbatch wrappers (*.sh); run from here
│   └── logs/             <- Job output (gitignored)
├── resources/            <- Surface/atlas templates for brain plots (gitignored; local only)
├── data/                 <- raw/, interim/, processed/, external/, exported/ (gitignored)
├── models/               <- Pickled fits: neuralsig/, behavioral/, longitudinal/, joint/, subtypes/
├── reports/figures/      <- Generated figures, by task plus paper/ (gitignored)
├── quarto/               <- Internal progress site (gitignored; never publish)
├── quarto_paper/         <- Online supplement / paper companion site (tracked)
└── notebooks/            <- Exploratory notebooks (gitignored; never read or run)
```

## Pipeline

All pipeline scripts resolve `../conf/*.yaml` relative to the working directory, so run them
from `slurm/` (use the `.sh` wrappers on the cluster):

1. `load_data.sh` — process raw tabulated data into parquet (runs `brain_signature/data.py`
   from inside the package directory)
2. `fit_neuralsig.py {mid,sst,nback}` — neural signature models (plus `_pooled`, `_complete_cases`
   and `fit_neuralsig_sensitivity.py` variants)
3. `fit_behavioral.py`, `fit_longitudinal.py`, `fit_joint_model.py`, `fit_subtypes.py`
4. `produce_plots.py`, `produce_sensitivity_plots.py`, `produce_complete_case_plots.py`,
   `produce_paper_figures.py`
5. From the repo root: `make render` (progress site) or `make render_paper` / `make supplement`

`run_pipeline.sh` chains the stages with SLURM dependencies; it is a dry run unless given
`--submit`. Brain-map plotting needs Connectome Workbench
(`wb_command`) and runs PyVista off-screen; headless jobs need `pv.OFF_SCREEN = True` or `xvfb-run`.

## Commands

```bash
make requirements   # uv sync --all-groups
make format         # ruff check --fix + ruff format
make lint           # ruff format --check + ruff check
make clean          # remove caches
make render         # render quarto/ (progress site)
make render_paper   # render quarto_paper/ (online supplement)
make supplement     # supplement PDF
```

There is no test suite yet. Run Python with `uv run python ...`. Ruff line length is 99.

## Conventions

- Paths come from `conf/filepaths.yaml`; don't hardcode new data paths.
- Haufe-transformed features and `diff` scores are oriented condition_1 − condition_0
  (class-1 probability column). Keep any new extraction code consistent with that.
- `BPt.Dataset` objects need a unique index of `['src_subject_id', 'eventname', 'cond']`.
- Notebooks are stripped of outputs by the `nbstripout` pre-commit hook, but they are not tracked.

## Publishing

Never publish the rendered sites (`quarto/_site/`, `quarto_paper/_site/`) anywhere unless
explicitly asked.
