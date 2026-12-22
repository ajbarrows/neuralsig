"""End-to-end check of family-grouped splits, the refit signature and out-of-fold scores.

Runs the real BPt pipeline (residualizer, elastic net, param search) on a small
synthetic dataset shaped like the task data: one row per participant x condition,
with participants in sibling pairs, singleton families, or no recorded family.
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

# S000-S039: 20 sibling pairs; S040-S054: singleton families; S055-S059: no family ID
FAMILY = pd.Series(
    {f"S{s:03d}": f"F{s // 2:03d}" if s < 40 else f"F{s:03d}" for s in range(55)},
    name="family_id",
)


def _synthetic_frame(seed=0, eventnames=(TIMEPOINT,)):
    rng = np.random.default_rng(seed)
    rows = []
    for s, eventname in ((s, e) for s in range(N_SUBJECTS) for e in eventnames):
        subject_offset = rng.normal(size=N_ROIS)  # participant-specific pattern
        covs = dict(
            age=rng.normal(10, 1),
            scanner=rng.choice(["A", "B"]),
            site=rng.choice(["s1", "s2", "s3"]),
        )
        for cond, label in [(COND1, 1), (COND0, 0)]:
            row = dict(src_subject_id=f"S{s:03d}", eventname=eventname, cond=cond, **covs)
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
    t.data[TIMEPOINT] = {CONTRAST: t._prepare_data(df, covars, family=FAMILY)}
    t.set_test_split()

    t.fit_all_models(filepaths=None, n_jobs=1)
    t.fit_refit_models(n_jobs=1)
    t.compute_neural_signature()
    return t


def _participants(index):
    return {i[0] for i in index}


def _families(index):
    """Family of each row's participant; participants without one are their own family."""
    return {FAMILY.get(i[0], f"solo_{i[0]}") for i in index}


def test_group_column_holds_family_ids(task):
    ds = task.data[TIMEPOINT][CONTRAST]["dataset"]
    groups = ds[GROUP_COL]
    subjects = ds.index.get_level_values("src_subject_id")
    # sibling pair shares a group; a participant without a family ID gets their own
    assert groups[subjects == "S000"].iloc[0] == groups[subjects == "S001"].iloc[0]
    assert groups[subjects == "S002"].iloc[0] != groups[subjects == "S000"].iloc[0]
    assert groups.nunique() == 20 + 15 + 5


def test_group_column_is_not_a_feature(task):
    ds = task.data[TIMEPOINT][CONTRAST]["dataset"]
    X, _ = ds[["both", "target"]].get_Xy()
    assert GROUP_COL in list(ds)
    assert GROUP_COL not in X.columns


def test_test_split_keeps_families_together(task):
    ds = task.data[TIMEPOINT][CONTRAST]["dataset"]
    assert not _families(ds.train_subjects) & _families(ds.test_subjects)
    assert not _participants(ds.train_subjects) & _participants(ds.test_subjects)


def test_one_held_out_set_across_datasets(task):
    """Datasets with different participants still hold out the same families."""
    from brain_signature.model import is_test_family

    ds = task.data[TIMEPOINT][CONTRAST]["dataset"]
    other = BaseTask.__new__(BaseTask)
    other.timepoints, other.contrasts = [TIMEPOINT], {CONTRAST: ["cs", "cg"]}
    # a different dataset: every third participant dropped, as if missing at another visit
    df = _synthetic_frame(seed=1)
    df = df[
        ~df.index.get_level_values("src_subject_id").isin([f"S{i:03d}" for i in range(0, 60, 3)])
    ]
    other.data = {
        TIMEPOINT: {CONTRAST: other._prepare_data(df, df[["age", "scanner", "site"]], FAMILY)}
    }
    other.set_test_split()
    ods = other.data[TIMEPOINT][CONTRAST]["dataset"]

    shared = _participants(ods.index) & _participants(ds.index)
    assert _participants(ods.test_subjects) == _participants(ds.test_subjects) & shared
    assert _participants(ods.train_subjects) == _participants(ds.train_subjects) & shared
    # the assignment is a fixed function of the family ID
    fams = pd.Series(["7", "7", "solo_S059"])
    assert is_test_family(fams)[0] == is_test_family(fams)[1]
    assert (is_test_family(fams, seed=42) == is_test_family(fams, seed=42)).all()


def test_cv_folds_keep_families_together(task):
    for scope in ["both", "run1", "run2"]:
        res = task.model_results[TIMEPOINT][CONTRAST][scope]
        for train, val in zip(res.train_subjects, res.val_subjects):
            assert not _families(train) & _families(val)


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


def test_scores_come_from_the_refit_by_default(task):
    sig = task.neural_signature[TIMEPOINT][CONTRAST]
    preds, split = sig["predictions"], sig["split"]
    ds = task.data[TIMEPOINT][CONTRAST]["dataset"]

    assert sig["score_source"] == "refit"
    assert list(preds.columns) == [COND0, COND1, "diff"]
    assert len(preds) == N_SUBJECTS
    assert set(split[split == "test"].index.get_level_values(0)) == _participants(ds.test_subjects)
    assert (split == "train").sum() == len(_participants(ds.train_subjects))

    # every participant's diff is the refit's, and the out-of-fold version is kept
    est = task.refit_estimator(TIMEPOINT, CONTRAST, "both")
    X, _ = ds[["both", "target"]].get_Xy()
    subject = preds.index[0]
    rows = X.loc[[(*subject, COND1), (*subject, COND0)]]
    p1, p0 = est.predict_proba(rows)[:, class_1_index(est)]
    assert preds.loc[subject, "diff"] == pytest.approx(p1 - p0)
    assert sig["oof_predictions"].index.equals(preds.index)
    assert "refit_predictions" not in sig


def test_score_source_oof_switches_every_score(task):
    task.score_source = "oof"
    try:
        task.compute_neural_signature()
        sig = task.neural_signature[TIMEPOINT][CONTRAST]
        assert sig["score_source"] == "oof"
        assert "refit_predictions" in sig and "oof_predictions" not in sig
    finally:
        task.score_source = "refit"
        task.compute_neural_signature()


def test_oof_score_comes_from_the_fold_that_held_the_participant_out(task):
    res = task.model_results[TIMEPOINT][CONTRAST]["both"]
    preds = task.neural_signature[TIMEPOINT][CONTRAST]["oof_predictions"]
    X, _ = res._dataset[["both", "target"]].get_Xy()

    estimator, val = res.estimators[0], list(res.val_subjects[0])
    subject, eventname, _ = val[0]
    rows = X.loc[[(subject, eventname, COND1), (subject, eventname, COND0)]]
    p1, p0 = estimator.predict_proba(rows)[:, class_1_index(estimator)]

    assert preds.loc[(subject, eventname), "diff"] == pytest.approx(p1 - p0)


def test_icc_scores_runs_with_run_specific_refits(task):
    ns_df, _ = task._get_icc_data(CONTRAST, mode="run", timepoint=TIMEPOINT)
    assert set(ns_df["session"]) == {"run1", "run2"}
    assert ns_df["src_subject_id"].nunique() == N_SUBJECTS

    run1 = task.get_refit_predictions(TIMEPOINT, CONTRAST, COND1, COND0, scope="run1")
    icc_run1 = ns_df[ns_df["session"] == "run1"].set_index(["src_subject_id", "eventname"])
    pd.testing.assert_series_equal(
        icc_run1["value"].sort_index(), run1["diff"].sort_index(), check_names=False
    )


def test_refits_exist_for_every_scope(task):
    for scope in ["both", "run1", "run2"]:
        assert task.refit_estimator(TIMEPOINT, CONTRAST, scope) is not None


def test_old_single_refit_layout_is_extended_without_refitting(task):
    both = task.refit_estimator(TIMEPOINT, CONTRAST, "both")
    saved = task.refit_models
    task.refit_models = {TIMEPOINT: {CONTRAST: {"estimator": both, "scope": "both"}}}
    try:
        task.fit_refit_models(scopes=("both", "run1"), n_jobs=1)
        fits = task.refit_models[TIMEPOINT][CONTRAST]
        assert fits["both"] is both  # kept, not refit
        assert set(fits) == {"both", "run1"}
    finally:
        task.refit_models = saved


def test_best_fold_method_still_available(task):
    task.compute_neural_signature(method="best_fold")
    try:
        sig = task.neural_signature[TIMEPOINT][CONTRAST]
        assert sig["method"] == "best_fold"
        assert "split" not in sig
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


def test_inner_param_search_keeps_families_together(task):
    search = _find_search(task.refit_estimator(TIMEPOINT, CONTRAST, "both"))
    assert search is not None and len(search.cv_subjects) == 3
    for train, val in search.cv_subjects:
        assert not _families(train) & _families(val)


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


# --- family ID loading -----------------------------------------------------------------


def test_missing_family_file_stops_loading(tmp_path):
    t = BaseTask.__new__(BaseTask)
    with pytest.raises(FileNotFoundError, match="grouped by family"):
        t._load_family({"family": str(tmp_path / "nope.parquet")})


def _write_family_source(path, rows):
    pd.DataFrame(rows, columns=["participant_id", "session_id", "fam"]).to_parquet(path)


def test_load_family_ids_collapses_sessions(tmp_path):
    from brain_signature.data import load_family_ids

    src, out = tmp_path / "src.parquet", tmp_path / "family.parquet"
    _write_family_source(
        src,
        [
            ("sub-A", "ses-00A", 7),
            ("sub-A", "ses-02A", 7),
            ("sub-B", "ses-00A", 7),
            ("sub-C", "ses-00A", None),
        ],
    )
    family = load_family_ids(str(src), str(out), {"fam": "family_id"})

    assert family.to_dict() == {"NDAR_INVA": "7", "NDAR_INVB": "7"}
    assert pd.read_parquet(out)["family_id"].to_dict() == family.to_dict()


def test_load_family_ids_rejects_conflicting_ids(tmp_path):
    from brain_signature.data import load_family_ids

    src = tmp_path / "src.parquet"
    _write_family_source(src, [("sub-A", "ses-00A", 1), ("sub-A", "ses-02A", 2)])
    with pytest.raises(ValueError, match="more than one family ID"):
        load_family_ids(str(src), str(tmp_path / "out.parquet"), {"fam": "family_id"})


# --- end of fit_neuralsig.py: export and pickle ---------------------------------------


def test_write_neural_signature_exports_tables_and_metadata(task, tmp_path):
    task.write_neural_signature(savepath=str(tmp_path))
    out = tmp_path / TASK / f"{TASK}_{CONTRAST}_baseline"
    written = {p.name for p in out.iterdir()}
    assert {"features.csv", "haufe_features.csv", "predictions.csv"} <= written
    assert {"split.csv", "oof_predictions.csv", "metadata.csv"} <= written

    meta = pd.read_csv(out / "metadata.csv", index_col=0)["value"]
    assert meta["method"] == "refit"
    assert 0.5 < float(meta["refit_test_auc"]) <= 1.0


def test_fitted_task_pickles_round_trip(task, tmp_path):
    task.save({"nsig_model_path": f"{tmp_path}/"}, append="_roundtrip")
    loaded = BaseTask.load(tmp_path / f"{TASK}_roundtrip.pkl")
    assert loaded.signature_method == "refit"
    assert loaded.refit_estimator(TIMEPOINT, CONTRAST, "run2") is not None
    pd.testing.assert_series_equal(
        loaded.neural_signature[TIMEPOINT][CONTRAST]["haufe_features"],
        task.neural_signature[TIMEPOINT][CONTRAST]["haufe_features"],
    )


# --- pooled models: each participant has rows at several timepoints -------------------


def test_pooled_model_runs_end_to_end(tmp_path):
    t = BaseTask.__new__(BaseTask)
    t.task_name = TASK
    t.timepoints, t.contrasts = [], {}
    t.data, t.model_results, t.neural_signature, t.icc = {}, {}, {}, {}
    t.refit_models = {}
    t.signature_method = "refit"
    t.complete_cases, t.pool_timepoints = False, True
    t.add_timepoint("pooled")
    t.add_contrast(["cs", "cg"])

    df = _synthetic_frame(eventnames=(TIMEPOINT, "2_year_follow_up_y_arm_1"))
    t.data["pooled"] = {CONTRAST: t._prepare_data(df, df[["age", "scanner", "site"]], FAMILY)}
    t.set_test_split()
    t.fit_all_models(filepaths=None, n_jobs=1)
    t.fit_refit_models(n_jobs=1)
    t.compute_neural_signature()

    ds = t.data["pooled"][CONTRAST]["dataset"]
    assert not _families(ds.train_subjects) & _families(ds.test_subjects)
    res = t.model_results["pooled"][CONTRAST]["both"]
    for train, val in zip(res.train_subjects, res.val_subjects):
        assert not _families(train) & _families(val)

    sig = t.neural_signature["pooled"][CONTRAST]
    assert len(sig["predictions"]) == 2 * N_SUBJECTS  # one row per participant-visit
    # a participant's visits share one split: never one visit in training, one held out
    by_subject = sig["split"].groupby(level="src_subject_id").nunique()
    assert (by_subject == 1).all()

    t.write_neural_signature(savepath=str(tmp_path))
    t.save({"nsig_model_path": f"{tmp_path}/"}, append="_pooled")
    assert (tmp_path / f"{TASK}_pooled.pkl").exists()


# --- out-of-fold vs. refit scoring checks -------------------------------------------------


def test_oof_predictions_kept_for_sensitivity(task):
    sig = task.neural_signature[TIMEPOINT][CONTRAST]
    oof = sig["oof_predictions"]
    assert list(oof.columns) == list(sig["predictions"].columns)
    assert oof.index.equals(sig["predictions"].index)


def test_scoring_checks_summarize_stability_and_agreement(task):
    checks = task.compute_scoring_checks()
    row = checks.iloc[0]
    ds = task.data[TIMEPOINT][CONTRAST]["dataset"]

    assert len(checks) == 1
    assert row["n_train"] == len(_participants(ds.train_subjects))
    assert row["n_test"] == len(_participants(ds.test_subjects))
    for col in ["fold_map_r_min", "fold_map_r_mean", "fold_refit_map_r_min", "score_r_train"]:
        assert -1 <= row[col] <= 1
    assert row["fold_map_r_min"] <= row["fold_map_r_mean"]
    # strong synthetic signal: fold maps agree with the refit map. With only 60 synthetic
    # participants the refit's in-sample scores do overfit, so agreement is high, not ~1
    assert row["fold_refit_map_r_mean"] > 0.9
    assert row["score_r_train"] > 0.5
    assert row["score_sd_ratio_train"] > 0
