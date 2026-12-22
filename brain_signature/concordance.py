"""Task performance vs. neural-signature scores: within- and between-person associations.

One model per task, on every participant-visit with a signature score, the task's focal
performance measure and the covariates (within-between, or "hybrid", mixed model)::

    score ~ perf_within + perf_between
            + age_within + age_between + motion_within + motion_between
            + C(eventname) + C(sex) + C(site)
            + (1 | family) + (1 | participant within family)

``x_within`` is a visit's deviation from the participant's own mean of x across their
visits, and ``x_between`` is that mean (centered across participants). So:

* ``perf_within`` is the fixed-effects (participant-demeaned) estimate: is a participant's
  score higher at the visits where their own performance is better? Everything about a
  participant that doesn't change over time drops out of it. Visit effects (``C(eventname)``)
  remove the development shared by everyone, and ``age_within`` / ``motion_within`` adjust
  for each participant's own timing and head motion at each visit.
* ``perf_between`` asks whether participants who perform better on average have higher
  scores on average, adjusted for sex, site, mean age and mean motion.
* ``contextual`` = between - within tests whether the two differ, i.e. whether the
  between-person association carries something the within-person one doesn't (such as
  confounding by stable characteristics).

The score and performance are z-scored on the model's rows, and performance is signed so
that higher is better (response times are flipped). Coefficients are SDs of signature score
per SD of performance.

:func:`compute_concordance_data` returns a plain dict, pickled by
``slurm/fit_concordance.py`` and read by the paper figure (:func:`plot_concordance`) and
the results summary (:func:`concordance_table`).
"""

from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
import statsmodels.formula.api as smf

SUBJECT = "src_subject_id"
FAMILY = "family_id"
WAVE = "eventname"
DECOMPOSED = ("perf", "age", "motion")  # split into within- and between-person parts
TIME_INVARIANT = ("sex", "site")

FIGURE_ORDER = ["mid", "sst", "nback"]  # task order in the paper figure

# Within: slot 1 (blue), circles. Between: slot 2 (orange), squares.
COLORS = {"within": "#257de0", "between": "#f47230"}
MARKERS = {"within": "o", "between": "s"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def add_derived_phenotypes(df, derived):
    """Add difference phenotypes: ``derived`` maps name -> [a, b], giving a - b.

    Derived phenotypes whose inputs are not in ``df`` are skipped with a warning.
    """
    df = df.copy()
    for name, (a, b) in derived.items():
        missing = [c for c in (a, b) if c not in df.columns]
        if missing:
            print(f"WARNING: cannot derive {name}: missing {', '.join(missing)}")
            continue
        df[name] = df[a] - df[b]
    return df


def _zscore(x: pd.Series) -> pd.Series:
    return (x - x.mean()) / x.std(ddof=0)


def decompose(df: pd.DataFrame, col: str, subject: str = SUBJECT) -> pd.DataFrame:
    """Add ``{col}_within`` (deviation from the participant's mean) and ``{col}_between``.

    ``{col}_between`` is the participant's mean, centered on the mean of participant means
    (each participant counted once, however many visits they have).
    """
    person_mean = df.groupby(subject)[col].transform("mean")
    grand = df.groupby(subject)[col].mean().mean()
    return df.assign(
        **{f"{col}_within": df[col] - person_mean, f"{col}_between": person_mean - grand}
    )


def assemble_concordance_frame(
    scores: pd.DataFrame,
    performance: pd.Series,
    covariates: pd.DataFrame,
    family: pd.Series,
    higher_is_better: bool = True,
) -> pd.DataFrame:
    """One row per participant-visit, ready for :func:`fit_within_between`.

    Args:
        scores: Columns ``src_subject_id``, ``eventname``, ``diff`` (signature score).
        performance: The focal performance measure, indexed by (src_subject_id, eventname).
        covariates: Columns ``age``, ``motion``, ``sex``, ``site``, indexed like performance.
        family: src_subject_id -> family ID. Participants without one are their own family.
        higher_is_better: False for response times, which are flipped so higher = better.

    Rows missing the score, performance or any covariate are dropped, along with categories of
    sex and site left with no rows. The score and
    performance are then z-scored on the remaining rows, and performance, age and motion are
    split into within- and between-person parts on those same rows.
    """
    keys = [SUBJECT, WAVE]
    covar_cols = ["age", "motion", *TIME_INVARIANT]
    df = (
        scores[[*keys, "diff"]]
        .merge(performance.rename("perf_raw").reset_index(), on=keys, how="inner")
        .merge(covariates[covar_cols].reset_index(), on=keys, how="inner")
        .dropna(subset=["diff", "perf_raw", *covar_cols])
        .reset_index(drop=True)
    )
    # categories with no rows left (e.g. a site with no usable visits) would become all-zero
    # indicator columns and make the fixed-effects design singular
    for col in TIME_INVARIANT:
        if pd.api.types.is_categorical_dtype(df[col]):
            df[col] = df[col].cat.remove_unused_categories()
    df[FAMILY] = df[SUBJECT].map(family).astype(object).fillna(df[SUBJECT])
    df["score"] = _zscore(df["diff"])
    df["perf"] = (1 if higher_is_better else -1) * _zscore(df["perf_raw"])
    for col in DECOMPOSED:
        df = decompose(df, col)
    return df


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def formula(visit_effects: bool = True) -> str:
    terms = [f"{c}_{part}" for c in DECOMPOSED for part in ("within", "between")]
    if visit_effects:
        terms.append(f"C({WAVE})")
    terms += [f"C({c})" for c in TIME_INVARIANT]
    return "score ~ " + " + ".join(terms)


def _drop_constant_factors(df: pd.DataFrame) -> list[str]:
    """Time-invariant factors with one level in the data (can't be estimated)."""
    return [c for c in TIME_INVARIANT if df[c].nunique() < 2]


def fit_within_between(df: pd.DataFrame, visit_effects: bool = True) -> dict:
    """Fit the within-between mixed model; return picklable estimates.

    Random intercepts for family and for participant within family (statsmodels MixedLM:
    family groups, participant variance component), fit by REML. Most families have one
    participant, so the family variance is often near zero; L-BFGS (then Powell) converges
    there where statsmodels' default BFGS can stall.
    """
    fm = formula(visit_effects=visit_effects and df[WAVE].nunique() > 1)
    for c in _drop_constant_factors(df):
        fm = fm.replace(f" + C({c})", "")
    res = smf.mixedlm(
        fm,
        data=df,
        groups=FAMILY,
        re_formula="1",
        vc_formula={"participant": f"0 + C({SUBJECT})"},
    ).fit(reml=True, method=["lbfgs", "powell"])

    ci = res.conf_int()
    fe = res.fe_params.index
    coefs = pd.DataFrame(
        {
            "coef": res.fe_params,
            "se": res.bse[fe],
            "pvalue": res.pvalues[fe],
            "ci_low": ci.loc[fe, 0],
            "ci_high": ci.loc[fe, 1],
        }
    )

    # contextual effect: between - within, with its SE from the coefficient covariance
    cov = res.cov_params()
    w, b = "perf_within", "perf_between"
    contextual = coefs.loc[b, "coef"] - coefs.loc[w, "coef"]
    contextual_se = float(np.sqrt(cov.loc[b, b] + cov.loc[w, w] - 2 * cov.loc[b, w]))
    z = norm.ppf(0.975)

    visits = df.groupby(SUBJECT).size()
    return dict(
        formula=fm,
        coefficients=coefs,
        contextual=dict(
            coef=contextual,
            se=contextual_se,
            pvalue=float(2 * norm.sf(abs(contextual / contextual_se))),
            ci_low=contextual - z * contextual_se,
            ci_high=contextual + z * contextual_se,
        ),
        variance=dict(
            family=float(res.cov_re.iloc[0, 0]),
            participant=float(res.vcomp[0]),
            residual=float(res.scale),
        ),
        converged=bool(res.converged),
        n_obs=int(res.nobs),
        n_subjects=int(df[SUBJECT].nunique()),
        n_subjects_repeated=int((visits >= 2).sum()),
        n_families=int(df[FAMILY].nunique()),
    )


# ---------------------------------------------------------------------------
# Driver (real data; run from slurm/)
# ---------------------------------------------------------------------------


def _nsig_predictions(task, contrast, timepoints):
    """Signature scores (diff) at the given timepoints, one row per participant-visit."""
    return pd.concat(
        task.neural_signature[tpt][contrast]["predictions"]["diff"]
        for tpt in task.timepoints
        if tpt in timepoints
    ).reset_index()  # columns: src_subject_id, eventname, diff


def compute_concordance_data(
    task, contrast, phenotype, higher_is_better, parameters, filepaths, timepoints=None
) -> dict:
    """Fit the within-between model for one task's focal contrast and performance measure.

    Args:
        task: Fitted :class:`~brain_signature.model.BaseTask` (signature scores, covariates
            and family IDs come from it and the files it reads).
        contrast: Contrast key, e.g. ``'ra-na'``.
        phenotype: Task-performance column in ``task_specific_behavioral`` (or derived).
        higher_is_better: Whether a larger value of ``phenotype`` is better performance.
        parameters, filepaths: Loaded ``parameters.yaml`` / ``filepaths.yaml``.
        timepoints: Waves to include. Defaults to ``parameters['timepoints']``.
    """
    if timepoints is None:
        timepoints = parameters["timepoints"]

    behavioral = pd.read_parquet(filepaths["task_specific_behavioral"]).pipe(
        add_derived_phenotypes, parameters.get("derived_phenotypes", {})
    )
    covariates = task._load_covars(filepaths).rename(
        columns={f"{task.task_name}_motion": "motion"}
    )
    df = assemble_concordance_frame(
        scores=_nsig_predictions(task, contrast, timepoints),
        performance=behavioral[phenotype],
        covariates=covariates,
        family=task._load_family(filepaths),
        higher_is_better=higher_is_better,
    )
    print(
        f"{task.task_name}: {len(df)} visits, {df[SUBJECT].nunique()} participants, "
        f"{df[FAMILY].nunique()} families"
    )
    for wave, n in df[WAVE].value_counts().sort_index().items():
        print(f"  {wave}: {n} visits")

    fit = fit_within_between(df)
    return dict(
        task_name=task.task_name,
        contrast=contrast,
        phenotype=phenotype,
        higher_is_better=higher_is_better,
        frame=df,
        **fit,
    )


def load_concordance(filepaths: dict, tasks=FIGURE_ORDER) -> list:
    """Saved :func:`compute_concordance_data` results, one per task, in ``tasks`` order."""
    out = []
    for t in tasks:
        with open(Path(filepaths["concordance_model_path"]) / f"{t}.pkl", "rb") as f:
            out.append(pickle.load(f))
    return out


# ---------------------------------------------------------------------------
# Summary table and figure
# ---------------------------------------------------------------------------


def concordance_table(data_list: list, mappings: dict) -> pd.DataFrame:
    """One row per task: within, between and contextual coefficients, with sample sizes."""
    rows = []
    for d in data_list:
        t = d["task_name"]
        row = dict(
            task_key=t,
            task=mappings["task_name_map"].get(t, t),
            contrast=mappings["contrast_names"][t].get(d["contrast"], d["contrast"]),
            phenotype=mappings["phenotype_maps"].get(d["phenotype"], d["phenotype"]),
            n_obs=d["n_obs"],
            n_subjects=d["n_subjects"],
            n_subjects_repeated=d["n_subjects_repeated"],
            n_families=d["n_families"],
            converged=d["converged"],
        )
        effects = {
            "within": d["coefficients"].loc["perf_within"],
            "between": d["coefficients"].loc["perf_between"],
            "contextual": pd.Series(d["contextual"]),
        }
        for name, e in effects.items():
            for stat in ("coef", "se", "pvalue", "ci_low", "ci_high"):
                row[f"{name}_{stat}"] = e[stat]
        rows.append(row)
    return pd.DataFrame(rows)


TRAJECTORY_COLOR = "#3d3d3d"  # one series per panel: a neutral ink, not a category color


def wave_means(frame: pd.DataFrame, col: str, waves: list) -> pd.DataFrame:
    """Mean of ``col`` at each wave with a 95% CI (normal approximation), in ``waves`` order.

    Each participant has at most one visit per wave, so the visits at a wave are independent.
    """
    g = frame.groupby(WAVE)[col]
    out = pd.DataFrame({"mean": g.mean(), "sem": g.sem(), "n": g.size()}).reindex(waves)
    z = norm.ppf(0.975)
    return out.assign(ci_low=out["mean"] - z * out["sem"], ci_high=out["mean"] + z * out["sem"])


def _plot_trajectory(ax, frame, col, wave_labels, fontsize):
    waves = [w for w in wave_labels if w in set(frame[WAVE])]
    m = wave_means(frame, col, waves)
    x = np.arange(len(waves))
    ax.errorbar(
        x,
        m["mean"],
        yerr=[m["mean"] - m["ci_low"], m["ci_high"] - m["mean"]],
        fmt="-o",
        color=TRAJECTORY_COLOR,
        linewidth=2,
        markersize=8,
        markeredgecolor="white",
        markeredgewidth=1.5,
        elinewidth=2,
        capsize=0,
        zorder=3,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([wave_labels[w] for w in waves], fontsize=fontsize - 2)
    ax.set_xlim(-0.4, len(waves) - 0.6)
    ax.tick_params(axis="y", labelsize=fontsize - 2)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _plot_coefficients(ax, table, fontsize):
    offsets = {"within": -0.15, "between": 0.15}
    labels = {"within": "Within person", "between": "Between person"}
    y = np.arange(len(table))[::-1]  # first task at the top

    for part, dy in offsets.items():
        coef = table[f"{part}_coef"].to_numpy()
        lo, hi = table[f"{part}_ci_low"].to_numpy(), table[f"{part}_ci_high"].to_numpy()
        ax.errorbar(
            coef,
            y - dy,
            xerr=[coef - lo, hi - coef],
            fmt=MARKERS[part],
            color=COLORS[part],
            markersize=9,
            markeredgecolor="white",
            markeredgewidth=1.5,
            elinewidth=2,
            capsize=0,
            label=labels[part],
            zorder=3,
        )

    ax.axvline(0, color="#8c8c8c", linewidth=1, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"{r.task}\n{r.phenotype}" for r in table.itertuples()], fontsize=fontsize - 2
    )
    ax.set_ylim(y.min() - 0.6, y.max() + 0.6)
    ax.set_xlabel(
        "Standardized coefficient (SD signature score per SD better performance)",
        fontsize=fontsize,
    )
    ax.tick_params(axis="x", labelsize=fontsize - 2)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=fontsize - 2
    )


def plot_concordance(data_list, mappings, wave_labels, figsize=None, fontsize=14, save_path=None):
    """Performance and signature-score trajectories, and the model's coefficients.

    One column per task, in the order given. Row 1: mean task performance at each wave;
    row 2: mean signature score at each wave (both +/- 95% CI, raw units, on the model's
    visits). Row 3, across all columns: within- and between-person coefficients of
    performance (+/- 95% CI) from the within-between model.

    Args:
        data_list: :func:`compute_concordance_data` results (with ``frame``).
        mappings: Loaded ``mappings.yaml`` (task, contrast and phenotype labels).
        wave_labels: eventname -> display label, in wave order
            (``parameters['timepoint_names']``).
    """
    n = len(data_list)
    if figsize is None:
        figsize = (4.6 * n, 12)
    table = concordance_table(data_list, mappings)

    fig = plt.figure(figsize=figsize)
    grid = fig.add_gridspec(3, n, height_ratios=[1, 1, 0.9], hspace=0.45, wspace=0.35)
    for j, (d, row) in enumerate(zip(data_list, table.itertuples())):
        frame = d["frame"]
        better = "↑ better" if d["higher_is_better"] else "↓ faster"

        ax_perf = fig.add_subplot(grid[0, j])
        _plot_trajectory(ax_perf, frame, "perf_raw", wave_labels, fontsize)
        ax_perf.set_title(f"{row.task}\n{row.phenotype} ({better})", fontsize=fontsize)
        ax_perf.set_ylabel("Task performance" if j == 0 else "", fontsize=fontsize)

        ax_score = fig.add_subplot(grid[1, j])
        _plot_trajectory(ax_score, frame, "diff", wave_labels, fontsize)
        ax_score.set_title(row.contrast, fontsize=fontsize)
        ax_score.set_ylabel("Neural signature score" if j == 0 else "", fontsize=fontsize)

    _plot_coefficients(fig.add_subplot(grid[2, :]), table, fontsize)

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
    return fig
