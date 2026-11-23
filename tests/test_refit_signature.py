"""End-to-end check of grouped splits, the refit signature and out-of-fold scores.

Runs the real BPt pipeline (residualizer, elastic net, param search) on a small
synthetic dataset shaped like the task data: one row per participant x condition.
"""

import numpy as np
import pandas as pd
import pytest

from brain_signature.model import GROUP_COL, BaseTask, class_1_index

TASK = "sst"
TIMEPOINT = "baseline_year_1_arm_1"
CONTRAST = "cs-cg"
COND1, COND0 = f"{TASK}_cs", f"{TASK}_cg"
N_SUBJECTS = 60
N_ROIS = 4


def _synthetic_frame(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(N_SUBJECTS):
        subject_offset = rng.normal(size=N_ROIS)  # participant-specific pattern
        covs = dict(
            age=rng.normal(10, 1),
            scanner=rng.choice(["A", "B"]),
            site=rng.choice(["s1", "s2", "s3"]),
        )
        for cond, label in [(COND1, 1), (COND0, 0)]:
            row = dict(src_subject_id=f"S{s:03d}", eventname=TIMEPOINT, cond=cond, **covs)
            for scope in ["all", "run1", "run2"]:
                signal = subject_offset + rng.normal(scale=0.5, size=N_ROIS)
                signal[0] += 1.5 * label  # roi0 higher in condition_1
                for i in range(N_ROIS):
                    row[f"tfmri_x_{scope}_roi{i}"] = signal[i]
            row["condition"] = label
            rows.append(row)
    df = pd.DataFrame(rows).set_index(["src_subject_id", "eventname", "cond"])
    df["condition"] = df["condition"].astype("category")
    return df


@pytest.fixture(scope="module")
def task():
    t = BaseTask.__new__(BaseTask)
    t.task_name = TASK
    t.timepoints, t.contrasts = [], {}
    t.data, t.model_results, t.neural_signature, t.icc = {}, {}, {}, {}
    t.refit_models = {}
    t.signature_method = "refit"
    t.complete_cases = t.pool_timepoints = False
    t.add_timepoint(TIMEPOINT)
    t.add_contrast(["cs", "cg"])

    df = _synthetic_frame()
    covars = df[["age", "scanner", "site"]]
    t.data[TIMEPOINT] = {CONTRAST: t._prepare_data(df, covars)}
    t.set_test_split()

    t.fit_all_models(filepaths=None, n_jobs=1)
    t.fit_refit_models(n_jobs=1)
    t.compute_neural_signature()
    return t


def _participants(index):
    return {i[0] for i in index}


def test_group_column_is_not_a_feature(task):
    ds = task.data[TIMEPOINT][CONTRAST]["dataset"]
    X, _ = ds[["both", "target"]].get_Xy()
    assert GROUP_COL in list(ds)
    assert GROUP_COL not in X.columns


def test_test_split_keeps_participants_together(task):
    ds = task.data[TIMEPOINT][CONTRAST]["dataset"]
    assert not _participants(ds.train_subjects) & _participants(ds.test_subjects)


def test_cv_folds_keep_participants_together(task):
    for scope in ["both", "run1", "run2"]:
        res = task.model_results[TIMEPOINT][CONTRAST][scope]
        for train, val in zip(res.train_subjects, res.val_subjects):
            assert not _participants(train) & _participants(val)


def test_refit_uses_training_participants_only(task):
    _, X = task.fit_single_model(TIMEPOINT, CONTRAST, subjects="train")
    ds = task.data[TIMEPOINT][CONTRAST]["dataset"]
    assert set(X.index) == set(ds.train_subjects)


def test_signature_points_toward_condition_1(task):
    sig = task.neural_signature[TIMEPOINT][CONTRAST]
    haufe = sig["haufe_features"]
    assert sig["method"] == "refit"
    assert haufe.idxmax() == "tfmri_x_roi0"
    assert haufe["tfmri_x_roi0"] > 0
    assert 0.5 < sig["refit_test_auc"] <= 1.0


def test_every_participant_scored_out_of_sample(task):
    sig = task.neural_signature[TIMEPOINT][CONTRAST]
    preds, source = sig["predictions"], sig["prediction_source"]
    ds = task.data[TIMEPOINT][CONTRAST]["dataset"]

    assert list(preds.columns) == [COND0, COND1, "diff"]
    assert len(preds) == N_SUBJECTS
    assert set(source[source == "test"].index.get_level_values(0)) == _participants(
        ds.test_subjects
    )
    assert (source == "oof").sum() == len(_participants(ds.train_subjects))


def test_oof_score_comes_from_the_fold_that_held_the_participant_out(task):
    res = task.model_results[TIMEPOINT][CONTRAST]["both"]
    preds = task.neural_signature[TIMEPOINT][CONTRAST]["predictions"]
    X, _ = res._dataset[["both", "target"]].get_Xy()

    estimator, val = res.estimators[0], list(res.val_subjects[0])
    subject, eventname, _ = val[0]
    rows = X.loc[[(subject, eventname, COND1), (subject, eventname, COND0)]]
    p1, p0 = estimator.predict_proba(rows)[:, class_1_index(estimator)]

    assert preds.loc[(subject, eventname), "diff"] == pytest.approx(p1 - p0)


def test_icc_inputs_use_oof_scores(task):
    ns_df, _ = task._get_icc_data(CONTRAST, mode="run", timepoint=TIMEPOINT)
    assert set(ns_df["session"]) == {"run1", "run2"}
    assert ns_df["src_subject_id"].nunique() == N_SUBJECTS


def test_best_fold_method_still_available(task):
    task.compute_neural_signature(method="best_fold")
    try:
        sig = task.neural_signature[TIMEPOINT][CONTRAST]
        assert sig["method"] == "best_fold"
        assert "prediction_source" not in sig
    finally:
        task.compute_neural_signature()


def _find_search(obj, seen=None):
    """Locate BPt's inner param-search object inside a fitted pipeline."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return None
    seen.add(id(obj))
    if hasattr(obj, "cv_subjects"):
        return obj
    for value in getattr(obj, "__dict__", {}).values():
        for item in value if isinstance(value, (list, tuple)) else [value]:
            if hasattr(item, "__dict__"):
                found = _find_search(item, seen)
                if found is not None:
                    return found
    return None


def test_inner_param_search_keeps_participants_together(task):
    search = _find_search(task.refit_models[TIMEPOINT][CONTRAST]["estimator"])
    assert search is not None and len(search.cv_subjects) == 3
    for train, val in search.cv_subjects:
        assert not _participants(train) & _participants(val)


# --- sample-size sensitivity: same training split as the refit reference -------------


def test_train_pool_subsamples_stay_in_training_split(task):
    from brain_signature.model import subsample_participants, train_participants

    ds = task.data[TIMEPOINT][CONTRAST]["dataset"]
    train = set(train_participants(ds))
    assert train == _participants(ds.train_subjects)

    sub = subsample_participants(ds, 10, random_state=0, pool="train")
    assert set(sub.index.get_level_values("src_subject_id")) <= train

    full = subsample_participants(ds, len(train), random_state=0, pool="train")
    assert set(full.index.get_level_values("src_subject_id")) == train


def test_split_check_flags_mismatched_splits(task):
    from brain_signature.model import split_fingerprint
    from brain_signature.plot import check_sensitivity_split

    fp = split_fingerprint(task.data[TIMEPOINT][CONTRAST]["dataset"])
    matching = pd.DataFrame({"contrast": [CONTRAST], "split_fingerprint": [fp]})
    assert check_sensitivity_split(task, TIMEPOINT, matching)

    other = matching.assign(split_fingerprint="0" * 12)
    with pytest.warns(UserWarning, match="different training split"):
        assert not check_sensitivity_split(task, TIMEPOINT, other)

    with pytest.warns(UserWarning, match="no split_fingerprint"):
        assert not check_sensitivity_split(
            task, TIMEPOINT, matching.drop(columns="split_fingerprint")
        )


def test_sensitivity_seeds_are_reproducible_across_processes():
    import os
    from pathlib import Path
    import subprocess
    import sys

    slurm = Path(__file__).resolve().parent.parent / "slurm"
    code = (
        f"import sys; sys.path.insert(0, {str(slurm)!r}); "
        "from fit_neuralsig_sensitivity import derive_seed; print(derive_seed('cs-cg', 100, 3))"
    )
    seeds = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONHASHSEED": salt},
        ).stdout.strip()
        for salt in ["1", "2"]
    }
    assert len(seeds) == 1
