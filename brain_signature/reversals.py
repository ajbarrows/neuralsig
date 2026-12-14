"""Exploratory: brain maps for participants whose neural signature score points backward.

A participant-visit is "backward" when its diff score is < 0 (the model gives condition_1 a
lower P(condition_1) than condition_0). plot.label_prediction_reversals() splits those into
three groups by which predictions cross 0.5; everyone else is "forward". For each group this
module computes, from the saved models (no refitting):

- activation: Cohen's d of the condition_1 - condition_0 feature contrast within the group,
  i.e. what the group's brain data look like;
- haufe: the refit's Haufe map computed on the group's rows only, i.e. which features
  covary with the model's output within the group.

Both maps use the same feature names as the full-sample signature, oriented
condition_1 - condition_0. Groups are selected on the model's output, so the within-group
Haufe map is a range-restricted covariance: read it next to the activation map, not alone.
"""

import numpy as np
import pandas as pd

from brain_signature.model import BaseTask
from brain_signature.plot import _label_reversal_combo, label_prediction_reversals

FORWARD = "forward (score >= 0)"
GROUPS = [
    FORWARD,
    "both high (predictions > 0.5)",
    "both low (predictions <= 0.5)",
    "reversed: condition_0 high, condition_1 low",
]
BACKWARD_GROUPS = GROUPS[1:]
# Maps from fewer participant-visits than this are left as NaN.
MIN_GROUP_N = 10
VISIT = ["src_subject_id", "eventname"]


def label_reversal_groups(
    task: BaseTask, timepoint: str, contrast: str, split: str = "all"
) -> pd.DataFrame:
    """One row per participant-visit: diff, group (one of GROUPS) and split (train/test).

    split="test" keeps only held-out participants, whose scores the refit never saw;
    "train" keeps only the refit's own (in-sample) participants.
    """
    labeled = label_prediction_reversals(task, contrast, timepoint)
    group = labeled.apply(_label_reversal_combo, axis=1).where(labeled["backward"], FORWARD)
    out = labeled[["diff"]].assign(group=pd.Categorical(group, categories=GROUPS))

    nsig = task.neural_signature[timepoint][contrast]
    if "split" in nsig:  # indexed (src_subject_id, eventname), like predictions
        out["split"] = nsig["split"].reindex(out.index).to_numpy()
    else:
        out["split"] = "unknown"

    if split != "all":
        out = out[out["split"] == split]
    return out


def _in_group(index: pd.MultiIndex, visits: pd.Index) -> np.ndarray:
    """Rows of a (src_subject_id, eventname[, cond]) index whose visit is in `visits`."""
    return pd.MultiIndex.from_arrays([index.get_level_values(v) for v in VISIT], names=VISIT).isin(
        visits
    )


def group_activation(
    task: BaseTask,
    timepoint: str,
    contrast: str,
    groups: pd.DataFrame,
    scope: str = "both",
    min_n: int = MIN_GROUP_N,
) -> pd.DataFrame:
    """Cohen's d of the condition_1 - condition_0 contrast per group (features x GROUPS)."""
    contrast_df = task.get_avg_activation(timepoint, contrast, scope=scope, return_avg=False)
    maps = {}
    for g in GROUPS:
        rows = contrast_df[_in_group(contrast_df.index, groups.index[groups["group"] == g])]
        d = rows.mean() / rows.std()
        maps[g] = d if len(rows) >= min_n else d * np.nan
    return pd.DataFrame(maps, columns=GROUPS)


def group_haufe(
    task: BaseTask,
    timepoint: str,
    contrast: str,
    groups: pd.DataFrame,
    min_n: int = MIN_GROUP_N,
) -> pd.DataFrame:
    """Haufe map of the "both" refit, computed on each group's rows (features x GROUPS).

    min_n counts participant-visits; each contributes a condition_0 and a condition_1 row.
    """
    tag = task.contrasts[contrast]
    condition_1, condition_0 = f"{task.task_name}_{tag[0]}", f"{task.task_name}_{tag[1]}"
    estimator = task.refit_estimator(timepoint, contrast, "both")
    X, _ = task.data[timepoint][contrast]["dataset"][["both", "target"]].get_Xy()

    maps = {}
    for g in GROUPS:
        visits = groups.index[groups["group"] == g]
        if len(visits) < min_n:
            maps[g] = None
            continue
        maps[g] = task.get_haufe_features_single_fit(
            estimator, X[_in_group(X.index, visits)], condition_1, condition_0
        )
    features = next((m.index for m in maps.values() if m is not None), None)
    if features is None:
        return pd.DataFrame(columns=GROUPS, dtype=float)
    return pd.DataFrame(
        {g: m if m is not None else pd.Series(np.nan, index=features) for g, m in maps.items()},
        columns=GROUPS,
    )


def _corr(a: pd.Series, b: pd.Series) -> float:
    a, b = a.align(b, join="inner")
    ok = a.notna() & b.notna()
    return a[ok].corr(b[ok]) if ok.sum() > 2 else np.nan


def explore_reversals(
    task: BaseTask,
    timepoint: str,
    contrast: str,
    split: str = "all",
    min_n: int = MIN_GROUP_N,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group sizes with map similarities, and the long-format group maps.

    Returns:
        summary: one row per group with n, proportions (of all scored participant-visits
            and, for backward groups, of backward ones), n_test, and Pearson r of each
            group map with the full-sample signature and full-sample activation.
        maps: long table [feature, group, map ('activation'/'haufe'), value], ROI-level
            group summaries only.
    """
    groups = label_reversal_groups(task, timepoint, contrast, split=split)
    activation = group_activation(task, timepoint, contrast, groups, min_n=min_n)
    haufe = group_haufe(task, timepoint, contrast, groups, min_n=min_n)

    signature = task.neural_signature[timepoint][contrast]["haufe_features"]
    full_activation = task.get_avg_activation(timepoint, contrast)

    counts = groups["group"].value_counts().reindex(GROUPS, fill_value=0)
    n_backward = counts[BACKWARD_GROUPS].sum()
    n_test = (
        groups[groups["split"] == "test"]["group"].value_counts().reindex(GROUPS, fill_value=0)
    )
    summary = pd.DataFrame(
        {
            "group": GROUPS,
            "n": counts.values,
            "n_test": n_test.values,
            "prop_of_all": counts.values / max(len(groups), 1),
            "prop_of_backward": [
                counts[g] / n_backward if g in BACKWARD_GROUPS and n_backward else np.nan
                for g in GROUPS
            ],
            "r_haufe_vs_signature": [_corr(haufe[g], signature) for g in GROUPS],
            "r_activation_vs_activation": [_corr(activation[g], full_activation) for g in GROUPS],
            "r_activation_vs_signature": [_corr(activation[g], signature) for g in GROUPS],
        }
    ).assign(task=task.task_name, timepoint=timepoint, contrast=contrast, split=split)

    maps = pd.concat(
        [
            df.rename_axis("feature")
            .reset_index()
            .melt(id_vars="feature", var_name="group", value_name="value")
            .assign(map=name)
            for name, df in [("activation", activation), ("haufe", haufe)]
        ],
        ignore_index=True,
    ).assign(task=task.task_name, timepoint=timepoint, contrast=contrast, split=split)

    return summary, maps
