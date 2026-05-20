"""Joint model: correlated neural signature and behavioral growth trajectories.

Fits random-slope LMEs for both neural signature diff scores and task-related
behavioral performance, using each subject's age at measurement as the time
axis. Per-subject BLUP slopes (fixed slope + random deviation) are then
correlated across subjects to test whether faster neural signature development
co-occurs with faster behavioral change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import pearsonr
import statsmodels.formula.api as smf

from brain_signature.model import LongModel


TASK_CONTRASTS_BEHAVIORS: dict[str, dict[str, list[str]]] = {
    'nback': {
        '2b-0b': ['2b_mrt', '2b_sdrt'],
    },
    'sst': {
        'cs-cg': ['issrt', 'correct_go_mrt', 'correct_go_sdrt'],
        'is-cg': ['issrt', 'correct_go_mrt'],
        'cs-is': ['issrt'],
    },
    'mid': {
        'ra-na':   ['reward_mrt', 'reward_sdrt'],
        'lra-na':  ['reward_mrt', 'reward_sdrt'],
        'sra-na':  ['reward_mrt'],
        'lra-sra': ['reward_mrt'],
        'rpf-rnf': ['reward_mrt', 'reward_sdrt'],
        'la-na':   ['loss_mrt',   'loss_sdrt'],
        'lla-na':  ['loss_mrt',   'loss_sdrt'],
        'sla-na':  ['loss_mrt'],
        'lla-sla': ['loss_mrt'],
        'lpf-lnf': ['loss_mrt',   'loss_sdrt'],
    },
}


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def get_nsig_long(model: LongModel, contrast: str) -> pd.DataFrame:
    """Extract neural signature diff scores; age is used as the time axis."""
    motion_col = f'{model.task_name}_motion'
    df = model.data[contrast]['ind'].copy()
    df['sex'] = pd.to_numeric(df['sex'], errors='coerce')
    cols = ['src_subject_id', 'eventname', 'age', 'diff', 'sex', motion_col]
    return df[cols].rename(columns={'diff': 'nsig_diff'})


def assemble_joint(model: LongModel, contrast: str, behavioral: pd.DataFrame,
                   targets: list[str]) -> pd.DataFrame:
    """Merge neural signature scores with behavioral measures on subject × wave."""
    nsig = get_nsig_long(model, contrast)
    available = [t for t in targets if t in behavioral.columns]
    behav = behavioral[['src_subject_id', 'eventname'] + available]
    return nsig.merge(behav, on=['src_subject_id', 'eventname'], how='inner')


# ---------------------------------------------------------------------------
# Slope estimation
# ---------------------------------------------------------------------------

def _ols_slopes_fallback(df: pd.DataFrame, min_timepoints: int = 2) -> pd.Series:
    """Within-subject OLS slope on age_c. Used when LME fails to converge."""
    def _slope(grp):
        grp = grp.dropna(subset=['age_c', '_y_'])
        if grp['age_c'].nunique() < min_timepoints:
            return np.nan
        return float(np.polyfit(grp['age_c'], grp['_y_'], 1)[0])

    return df.groupby('src_subject_id').apply(_slope).dropna().rename('slope')


def fit_blup_slopes(df: pd.DataFrame, outcome: str, motion_col: str,
                    min_timepoints: int = 2) -> dict:
    """
    Fit a random-slope LME and return per-subject BLUP total slopes.

    Model:  outcome_z ~ age_c + sex + motion  +  (age_c | subject)

    Age is mean-centered (age_c) for numerical stability. It is the time axis,
    not a nuisance covariate — sex and motion are the only fixed-effect
    covariates partialled out. The BLUP slope for subject i equals the
    group-level fixed slope plus their estimated random deviation.

    Parameters
    ----------
    df : DataFrame with columns [outcome, 'age', 'sex', motion_col,
         'src_subject_id']
    outcome : column name of the outcome to model
    motion_col : task-specific motion column name
    min_timepoints : minimum distinct age values required per subject

    Returns
    -------
    dict with keys:
        slopes  : pd.Series (src_subject_id → slope in SD per age unit)
        model   : fitted MixedLMResults, or None on OLS fallback
        method  : 'lme' | 'ols_fallback' | 'failed'
    """
    df = df.dropna(subset=[outcome, 'age', 'sex', motion_col]).copy()

    mu, sd = df[outcome].mean(), df[outcome].std()
    if sd == 0:
        return {'slopes': pd.Series(dtype=float), 'model': None, 'method': 'failed'}

    # _y_ avoids patsy errors on digit-prefixed column names (e.g. '2b_mrt')
    df['_y_']  = (df[outcome] - mu) / sd
    df['age_c'] = df['age'] - df['age'].mean()

    n_tpts = df.groupby('src_subject_id')['age_c'].transform('nunique')
    df = df[n_tpts >= min_timepoints].copy()

    formula = f"_y_ ~ age_c + sex + {motion_col}"

    try:
        mod = smf.mixedlm(formula, data=df, groups='src_subject_id',
                          re_formula='~age_c')
        result = mod.fit(reml=False, method='lbfgs', maxiter=500)

        if not result.converged:
            raise RuntimeError("LME did not converge")

        re_df = pd.DataFrame(result.random_effects).T
        re_df.index.name = 'src_subject_id'

        slope_cols = [c for c in re_df.columns if 'age_c' in str(c)]
        if not slope_cols:
            raise RuntimeError(
                f"No slope column found in random effects: {re_df.columns.tolist()}"
            )

        fixed_slope = result.fe_params['age_c']
        slopes = (re_df[slope_cols[0]] + fixed_slope).rename('slope')
        return {'slopes': slopes, 'model': result, 'method': 'lme'}

    except Exception as exc:
        print(f"    [{outcome}] LME failed ({type(exc).__name__}: {exc}) — OLS fallback")
        slopes = _ols_slopes_fallback(df, min_timepoints)
        return {'slopes': slopes, 'model': None, 'method': 'ols_fallback'}


# ---------------------------------------------------------------------------
# Contrast-level fitting (unit of parallelism)
# ---------------------------------------------------------------------------

def fit_contrast(contrast: str, df: pd.DataFrame, behaviors: list[str],
                 motion_col: str) -> dict:
    """
    Fit joint model for one contrast across all paired behavioral measures.

    Returns a dict keyed by behavioral target, each value containing BLUP
    slopes, model objects, and the slope correlation (r, p, n).
    """
    print(f"  [{contrast}] fitting nsig slopes")
    nsig_fit = fit_blup_slopes(df, 'nsig_diff', motion_col)

    results = {}
    for beh in [b for b in behaviors if b in df.columns]:
        print(f"  [{contrast}] fitting {beh} slopes")
        beh_fit = fit_blup_slopes(df, beh, motion_col)

        joint = (
            nsig_fit['slopes'].to_frame('nsig_slope')
            .join(beh_fit['slopes'].to_frame('beh_slope'), how='inner')
            .dropna()
        )
        r, p = (pearsonr(joint['nsig_slope'], joint['beh_slope'])
                if len(joint) >= 10 else (np.nan, np.nan))

        results[beh] = {
            'nsig_model':  nsig_fit['model'],
            'nsig_blups':  nsig_fit['slopes'],
            'nsig_method': nsig_fit['method'],
            'beh_model':   beh_fit['model'],
            'beh_blups':   beh_fit['slopes'],
            'beh_method':  beh_fit['method'],
            'joint_blups': joint,
            'r': r, 'p': p, 'n': len(joint),
        }
        print(f"  [{contrast}] {beh:22s}  r={r:+.3f}  p={p:.3e}  n={len(joint)}")

    return results


# ---------------------------------------------------------------------------
# Task-level entry point
# ---------------------------------------------------------------------------

def fit_task(task_name: str, filepaths: dict, n_jobs: int = 1) -> dict:
    """
    Fit joint model for all contrasts of one task, parallelizing over contrasts.

    Loads the fitted LongModel and behavioral data, pre-assembles joint
    DataFrames in the main process (avoiding large-object serialization to
    workers), then dispatches contrast fitting in parallel.

    Parameters
    ----------
    task_name : 'mid', 'sst', or 'nback'
    filepaths : config dict from filepaths.yaml
    n_jobs    : number of joblib workers

    Returns
    -------
    dict with one key per contrast (each a dict of behavioral-target results)
    plus a 'summary' DataFrame with columns [task, contrast, behavioral_target,
    r, p, n, nsig_method, beh_method].
    """
    task_model = LongModel.load(
        f"{filepaths['longitudinal_model_path']}{task_name}.pkl"
    )
    behavioral = pd.read_parquet(filepaths['task_specific_behavioral']).reset_index()
    motion_col = f'{task_name}_motion'

    contrasts_behaviors = {
        k: v for k, v in TASK_CONTRASTS_BEHAVIORS[task_name].items()
        if k in task_model.contrasts
    }

    print(f"[{task_name}] Assembling joint datasets...")
    joint_dfs: dict[str, tuple[pd.DataFrame, list[str]]] = {}
    for contrast, behaviors in contrasts_behaviors.items():
        df = assemble_joint(task_model, contrast, behavioral, behaviors)
        if not df.empty:
            joint_dfs[contrast] = (df, behaviors)

    print(f"[{task_name}] Fitting {len(joint_dfs)} contrasts with {n_jobs} workers...")
    contrast_results = Parallel(n_jobs=n_jobs, backend='loky', verbose=5)(
        delayed(fit_contrast)(contrast, df, behaviors, motion_col)
        for contrast, (df, behaviors) in joint_dfs.items()
    )

    output = {
        contrast: result
        for (contrast, _), result in zip(joint_dfs.items(), contrast_results)
    }

    output['summary'] = pd.DataFrame([
        {
            'task':              task_name,
            'contrast':          contrast,
            'behavioral_target': beh,
            'r':                 res['r'],
            'p':                 res['p'],
            'n':                 res['n'],
            'nsig_method':       res['nsig_method'],
            'beh_method':        res['beh_method'],
        }
        for contrast, beh_results in output.items()
        for beh, res in beh_results.items()
    ])

    return output
