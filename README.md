# brain-signature

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Neural "signature" classification of ABCD Study task fMRI (MID, SST, emotional N-Back):
classifiers distinguish task conditions from regional activation, Haufe-transformed weights
give the signature, and per-participant signature scores are related to behavior,
development and task performance.

## Modeling design

- **One held-out set, grouped by family.** About 20% of families are held out as the test
  set, fixed by a seeded hash of the family ID, so a family is on the same side of the split
  in every task, timepoint, contrast, and pooled or complete-case model. The 5-fold
  cross-validation and the inner hyperparameter search also keep each family (and so each
  participant's conditions and visits) within one fold.
- **Cross-validation estimates performance; a refit gives the signature.** The reported AUCs
  are cross-validated. The signature (Haufe-transformed weights) comes from one model refit
  and tuned on the full training split; its test-split AUC is stored as `refit_test_auc`.
- **One model scores everyone.** Every participant's signature score (`diff`) comes from the
  same refit model, so scores are directly comparable across participants. These scores feed
  every downstream analysis: behavioral, longitudinal, concordance, joint and run-to-run
  reliability (which uses run-1 and run-2 refits). Training-split scores are in-sample, but
  supplement Table 7 shows this doesn't matter: fold models' signatures correlate with each
  other and with the refit at r ≥ 0.95, and in-sample scores are not systematically more
  spread out than out-of-fold ones (median SD ratio ≤ 1). Out-of-fold scores (each participant scored by the CV fold model that
  held them out) are kept as a sensitivity analysis (`score_source="oof"` switches to them).

## Setup

- Python environment: `make requirements` (uv). Run everything with `uv run python ...`.
- All input and output paths are defined in `conf/filepaths.yaml` (relative to `slurm/`);
  analysis settings are in `conf/parameters.yaml` and variable mappings in `conf/mappings.yaml`.
- Brain-map figures need Connectome Workbench and Apptainer:
  `module load apptainer hcp-workbench`. Workbench runs inside `containers/workbench.sif`
  (supplies OpenGL libraries the cluster no longer installs). Build it once with
  `module load apptainer && apptainer build containers/workbench.sif containers/workbench.def`.
- `resources/` holds the surface and atlas templates used for brain maps (not tracked in git).

## Running the analysis

### On SLURM (recommended)

```bash
cd slurm
bash run_pipeline.sh            # dry run: lists every job and its dependencies
bash run_pipeline.sh --submit   # submit all stages for all three tasks
```

Each job waits only on the jobs whose outputs it reads. To run part of it (stage names are
listed at the top of `run_pipeline.sh`):

```bash
bash run_pipeline.sh --submit --only=plots,paper            # re-run figures on existing models
bash run_pipeline.sh --submit --only=nsig_pooled --tasks=mid
bash run_pipeline.sh --submit --only=plots --no-brain-maps  # skip Workbench brain maps
bash run_pipeline.sh --submit --reuse-cv                    # recompute from saved CV fits
```

A dry run prints each job's command, resources and dependencies.

`slurm/smoke_test.py` is a quick real-data check of the model-fitting path (one N-Back
contrast; prints only pass/fail checks, saves nothing). Run it before a full submission:

```bash
sbatch --partition=short --time=1:00:00 --mem=32G --cpus-per-task=8 \
    --output=logs/smoke_test_%j.out --wrap="uv run python smoke_test.py"
```

### By hand

Run from `slurm/` unless noted; `{task}` is one of `mid`, `sst`, `nback`.

```bash
# 1. data: processed parquet files and family IDs (from the repo root)
cd brain_signature && uv run python data.py && cd ../slurm

# 2. neural signature models
uv run python fit_neuralsig.py {task}                       # per timepoint
uv run python fit_neuralsig.py --pool_timepoints {task}     # all timepoints pooled
uv run python fit_neuralsig.py --complete_cases {task}      # complete-case sensitivity
uv run python fit_neuralsig_sensitivity.py {task}           # sample-size sensitivity

# 3. downstream models (need step 2)
uv run python fit_behavioral.py {task}
uv run python fit_behavioral.py --pool_timepoints {task}
uv run python fit_longitudinal.py {task}
uv run python fit_concordance.py {task}
uv run python fit_joint_model.py {task}                     # needs fit_longitudinal

# 4. figures and tables
module load apptainer hcp-workbench
uv run python produce_plots.py {task}                       # --no-brain-maps to skip brain maps
uv run python produce_complete_case_plots.py
uv run python produce_paper_figures.py

# exploratory, not part of the paper (opt-in pipeline stages)
uv run python explore_reversals.py                          # backward-scoring participants
uv run python fit_activation_similarity.py                  # signature vs. average activation
uv run python produce_activation_similarity_figures.py      # -> reports/figures/exploratory/

# 5. documents (from the repo root)
make supplement      # supplement tables as .tex files in reports/supplement/
make summary         # reports/results_summary.md and the manuscript's numbers.tex
make render_paper    # online supplement website
make render          # internal progress site (reports/quarto/, local only; not in the repository)
```

## Where to find outputs

Paths below are relative to the repository root. Output folders are not cleared between
runs, so they can contain files from earlier runs (e.g. contrasts no longer fitted); check
file dates.

### Manuscript figures and tables: `reports/figures/paper/`

Written by `produce_paper_figures.py`.

| File | Contents |
|---|---|
| `fig1_classifier_performance.png` | Cross-validated classifier performance (ROC AUC) by task, contrast and timepoint |
| `fig2_phenotype_associations.png` | Signature score associations with behavioral phenotypes (baseline) |
| `fig3_example_feature_plots.png` | Brain maps of the pooled signatures for the focal contrasts |
| `fig4_developmental_trajectories.png` | Signature scores across development |
| `fig5_concordance.png` | Within- and between-person associations of task performance with signature scores |
| `table1_sample_sizes.csv` | Sample sizes, age and sex by timepoint |
| `table2_classifier_performance.csv` | ROC AUC (mean ± SD) by task, contrast and timepoint |
| `table3_icc.csv` | Run 1 vs. run 2 reliability (ICC, 95% CI) of signature scores |
| `table4_behavioral_associations.csv` | Standardized associations with behavior |

### Per-task diagnostic plots: `reports/figures/{mid,sst,nback}/`

Written by `produce_plots.py {task}`; one file per contrast (e.g. `icc_collage_ra-na.png`).

| File name | Contents |
|---|---|
| `roc_collage_pooled_{contrast}` | ROC curves for each timepoint and the pooled model |
| `probability_collage_pooled_{contrast}` | Predicted-probability distributions by condition |
| `icc_collage_{contrast}` | Reliability: run 1 vs. run 2 ICC, and stability across timepoints |
| `neuralsig_features_{contrast}` | Brain maps of the signature (Haufe-transformed weights) |
| `neuralsig_std_{contrast}` | Brain maps of the signature's variability across CV folds |
| `behavioral_performance_combined_{contrast}` | Behavioral associations, all timepoints and pooled |
| `behavioral_performance_{timepoint}_{contrast}` | Behavioral associations at one timepoint |
| `long_diffcollage_{contrast}` | Signature scores vs. age, with longitudinal model coefficients |
| `ns_scores_overtime_{contrast}` | Signature scores vs. age across all timepoints |
| `sensitivity_baseline_year_1_arm_1_sample_size` | Signature stability vs. sample size |

### Complete-case sensitivity plots: `reports/complete_cases/{mid,sst,nback}/`

Written by `produce_complete_case_plots.py` for the focal contrast of each task: ROC
(`roc_collage_*`), reliability (`icc_*`) and predicted-probability (`probability_collage_*`)
plots, fit only on participants with data at every timepoint.

### Supplement tables: `reports/supplement/`

Written by `make supplement` (`slurm/produce_supplement_tables.py`) with the same builders
and focal contrasts as the manuscript tables. Each file holds only the table (no float or
caption), ready to `\input` into the hand-written supplement; regenerate rather than edit.

| File | Contents |
|---|---|
| `preamble.tex` | `\usepackage` lines the tables need; `\input` in the preamble |
| `table1_sample_sizes.tex` | Sample sizes, age and sex by timepoint |
| `table2_auc_{nback,sst,mid}.tex` | ROC AUC (mean ± SD) by contrast and timepoint |
| `table3_icc_{nback,sst,mid}.tex` | Run 1 vs. run 2 ICC (95% CI) by contrast and timepoint |
| `table4_behavioral.tex`, `table4_behavioral_note.tex` | Behavioral associations, and the note naming the focal contrasts |
| `table6_signature_weights_{nback,sst,mid}.tex` | Neural signature weights (pooled model) for every region and plotted contrast; multi-page `longtable` |
| `table6_signature_weights_note.tex` | What the weights are, the per-column scaling, and the contrast codes |
| `table7_scoring_checks.tex`, `table7_scoring_checks_note.tex` | Signature stability across CV folds, and agreement of out-of-fold vs. refit signature scores, for every task, contrast and timepoint (multi-page) |
| `numbers.tex` | Every number quoted in the manuscript as a LaTeX macro (`\aucMidRaNaBaseline{}`), each with a comment saying what it is; written by `make summary` (`slurm/produce_results_summary.py`) |
| `signature_weights_{nback,sst,mid}.csv` | The same weights unscaled, with feature names; shown and offered for download on the online supplement's Signature Weights page |

### Results summary: `reports/results_summary.md`

Written by `make summary` from the same numbers as `numbers.tex`: sample sizes, the held-out
set, AUCs, ICCs, behavioral associations, performance vs. signature scores, and the
complete-case sensitivity analysis (sample sizes, AUC and ICC vs. the full sample).
Regenerate rather than edit.

### Websites

| Location | Contents | Built by |
|---|---|---|
| `quarto_paper/_site/` | Online supplement website, including the Signature Weights page (reads `reports/supplement/*.csv`; run `make supplement` first). Not rebuilt by the pipeline | `make render_paper` |
| `reports/quarto/_site/` | Internal progress site (local only; not in the repository) | `make render` |

### Exported signatures: `data/exported/{task}/{task}_{contrast}_{timepoint}/`

Written by `fit_neuralsig.py`. `{timepoint}` is `baseline`, `year2`, `year4`, `year6` or
`pooled`; complete-case models add a `_complete_cases` suffix. Contains participant-level data
covered by the ABCD data use agreement.

| File | Contents |
|---|---|
| `haufe_features.csv` | The neural signature: Haufe-transformed weight per region |
| `features.csv` | Raw model coefficients, averaged over CV folds |
| `predictions.csv` | Predicted probabilities per condition and the `diff` score, from the refit (used by all analyses) |
| `oof_predictions.csv` | The same from the out-of-fold CV models (sensitivity analysis) |
| `split.csv` | Whether each participant is in the training or test split |
| `metadata.csv` | Signature method, score source, and the refit model's test-set AUC |

### Fitted models: `models/`

Pickled Python objects; reload with the classes in `brain_signature/model.py`. Contain
participant-level data.

| Location | Contents |
|---|---|
| `models/neuralsig/{task}.pkl`, `{task}_pooled.pkl`, `{task}_complete_cases.pkl` | Neural signature models (`BaseTask`) |
| `models/neuralsig/sensitivity/{task}_baseline_year_1_arm_1_sensitivity.parquet` | Sample-size sensitivity results |
| `models/behavioral/{task}.pkl`, `{task}_pooled.pkl` | Behavioral association models |
| `models/longitudinal/{task}.pkl` | Longitudinal models |
| `models/joint/{task}.pkl` | Joint models |
| `models/concordance/{task}.pkl` | Performance vs. signature-score (within-between) models |

### Processed data and logs

- `data/processed/`: analysis-ready parquet files from `data.py`, including `covariates.parquet`
  and `family.parquet` (family IDs used to keep siblings in the same train/test and CV split).
- `reports/diagnostics/scoring_checks.csv`: the Table 7 statistics as a CSV (`slurm/check_scoring.py`).
- `slurm/logs/`: SLURM job output, named `{job name}_{job id}.out/.err`.

## Development

```bash
make test     # pytest on synthetic data (never reads data/ or models/)
make lint     # ruff format --check + ruff check
make format   # ruff check --fix + ruff format
```
