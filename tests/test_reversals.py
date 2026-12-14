"""Reversal-group maps on the synthetic fitted task from test_refit_signature."""

import copy

import numpy as np
import pandas as pd
import pytest
from tests.test_refit_signature import COND0, COND1, CONTRAST, TIMEPOINT, task  # noqa: F401

from brain_signature.model import haufe_transform
from brain_signature.reversals import (
    BACKWARD_GROUPS,
    FORWARD,
    GROUPS,
    explore_reversals,
    group_activation,
    group_haufe,
    label_reversal_groups,
)


@pytest.fixture(scope="module")
def groups(task):  # noqa: F811
    return label_reversal_groups(task, TIMEPOINT, CONTRAST)


def test_groups_partition_scores(task, groups):  # noqa: F811
    preds = task.neural_signature[TIMEPOINT][CONTRAST]["predictions"]
    assert groups.index.equals(preds.index)
    assert set(groups["group"].dropna()) <= set(GROUPS)
    assert groups["group"].notna().all()
    assert ((groups["group"] == FORWARD) == (groups["diff"] >= 0)).all()

    reversed_ = groups["group"] == BACKWARD_GROUPS[2]
    assert (preds.loc[reversed_, COND0] > 0.5).all()
    assert (preds.loc[reversed_, COND1] <= 0.5).all()
    assert set(groups["split"]) <= {"train", "test"}


def test_split_filter(task, groups):  # noqa: F811
    test = label_reversal_groups(task, TIMEPOINT, CONTRAST, split="test")
    assert len(test) == (groups["split"] == "test").sum()
    assert (test["split"] == "test").all()


def test_group_activation_matches_manual(task, groups):  # noqa: F811
    act = group_activation(task, TIMEPOINT, CONTRAST, groups, min_n=1)
    contrast_df = task.get_avg_activation(TIMEPOINT, CONTRAST, return_avg=False)
    fwd = contrast_df.loc[groups.index[groups["group"] == FORWARD]]
    pd.testing.assert_series_equal(act[FORWARD], fwd.mean() / fwd.std(), check_names=False)


def test_group_haufe_matches_manual(task, groups):  # noqa: F811
    haufe = group_haufe(task, TIMEPOINT, CONTRAST, groups, min_n=1)
    est = task.refit_estimator(TIMEPOINT, CONTRAST, "both")
    X, _ = task.data[TIMEPOINT][CONTRAST]["dataset"][["both", "target"]].get_Xy()
    visits = groups.index[groups["group"] == FORWARD]
    X_fwd = X[X.index.droplevel("cond").isin(visits)]
    expected = haufe_transform(np.asarray(X_fwd), est.predict_proba(X_fwd)[:, 1])
    np.testing.assert_allclose(haufe[FORWARD].to_numpy(), expected)
    # the planted roi0 effect points toward condition_1 in the forward group
    assert haufe[FORWARD].idxmax().endswith("roi0")


def test_small_groups_are_nan(task, groups):  # noqa: F811
    big = len(groups) + 1
    assert group_activation(task, TIMEPOINT, CONTRAST, groups, min_n=big).isna().all().all()
    assert group_haufe(task, TIMEPOINT, CONTRAST, groups, min_n=big).isna().all().all()


def test_explore_reversals_tables(task, groups):  # noqa: F811
    summary, maps = explore_reversals(task, TIMEPOINT, CONTRAST, min_n=1)
    assert list(summary["group"]) == GROUPS
    assert summary["n"].sum() == len(groups)
    np.testing.assert_allclose(summary["prop_of_all"].sum(), 1.0)
    backward = summary.set_index("group").loc[BACKWARD_GROUPS, "prop_of_backward"]
    if summary.set_index("group").loc[BACKWARD_GROUPS, "n"].sum():
        np.testing.assert_allclose(backward.sum(), 1.0)
    assert set(maps["map"]) == {"activation", "haufe"}
    assert set(maps["group"]) == set(GROUPS)
    # forward-group Haufe map tracks the full-sample signature
    assert summary.set_index("group").loc[FORWARD, "r_haufe_vs_signature"] > 0.5


def test_backward_groups_with_planted_scores(task):  # noqa: F811
    """The fixture separates perfectly, so plant one participant per backward pattern."""
    view = copy.copy(task)
    nsig = dict(task.neural_signature[TIMEPOINT][CONTRAST])
    preds = nsig["predictions"].copy()
    planted = {  # (P(cond_1), P(cond_0)) -> expected group
        (0.7, 0.9): BACKWARD_GROUPS[0],
        (0.1, 0.3): BACKWARD_GROUPS[1],
        (0.2, 0.8): BACKWARD_GROUPS[2],
    }
    for visit, (p1, p0) in zip(preds.index[:3], planted):
        preds.loc[visit, [COND1, COND0]] = [p1, p0]
    preds["diff"] = preds[COND1] - preds[COND0]
    nsig["predictions"] = preds
    view.neural_signature = {TIMEPOINT: {CONTRAST: nsig}}

    groups = label_reversal_groups(view, TIMEPOINT, CONTRAST)
    assert list(groups["group"].iloc[:3]) == list(planted.values())

    summary, maps = explore_reversals(view, TIMEPOINT, CONTRAST, min_n=1)
    s = summary.set_index("group")
    assert (s.loc[BACKWARD_GROUPS, "n"] == 1).all()
    np.testing.assert_allclose(s.loc[BACKWARD_GROUPS, "prop_of_backward"], 1 / 3)
    # one visit -> a Haufe map (two condition rows) but no SD, so no Cohen's d
    hauf = maps[(maps["map"] == "haufe") & maps["group"].isin(BACKWARD_GROUPS)]
    assert hauf["value"].notna().all()
