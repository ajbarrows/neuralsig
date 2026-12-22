"""Behavioral association models: one predictor per model, family random intercept."""

from types import SimpleNamespace
import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from brain_signature.family_lme import fit_family_lme
from brain_signature.model import BehaviorModel, behavioral_covariates, fit_association


def test_family_lme_matches_statsmodels_mixedlm():
    rng = np.random.default_rng(1)
    n, n_fam = 600, 400
    fam = rng.choice(n_fam, n)
    X = sm.add_constant(pd.DataFrame({"age": rng.normal(size=n), "roi": rng.normal(size=n)}))
    y = 0.2 * X["roi"] + rng.normal(0, 0.7, n_fam)[fam] + rng.normal(size=n)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = sm.MixedLM(y, X, groups=fam).fit(reml=False)
    fit = fit_family_lme(y, X, fam)

    np.testing.assert_allclose(fit.params, ref.fe_params, atol=1e-5)
    np.testing.assert_allclose(fit.bse, ref.bse[X.columns], rtol=1e-2)
    assert abs(fit.llf - ref.llf) < 1e-4


def test_family_lme_without_siblings_is_ols():
    rng = np.random.default_rng(2)
    X = sm.add_constant(pd.DataFrame({"x": rng.normal(size=200)}))
    y = X["x"] + rng.normal(size=200)
    fit = fit_family_lme(y, X, np.arange(200))
    assert fit.lam == 0
    np.testing.assert_allclose(fit.params, sm.OLS(y, X).fit().params)


def _scopes(n=800, seed=0):
    """Two near-duplicate ROIs that both track the outcome; one outcome half missing."""
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_arrays(
        [[f"s{i}" for i in range(n)], ["baseline_year_1_arm_1"] * n],
        names=["src_subject_id", "eventname"],
    )
    roi_a = rng.normal(size=n)
    roi_b = roi_a + rng.normal(0, 0.1, n)
    family = pd.Series([f"f{i // 2}" for i in range(n)], index=idx)  # sibling pairs
    score = roi_a + rng.normal(size=n)
    sparse = pd.Series(roi_a + rng.normal(size=n), index=idx)
    sparse[rng.random(n) < 0.5] = np.nan
    ksads = pd.Series((score + rng.normal(size=n) > 0.5).astype(int), index=idx)
    return {
        "contrast_rois": pd.DataFrame({"roi_a": roi_a, "roi_b": roi_b}, index=idx),
        "nsig_diff": pd.DataFrame({"diff": roi_a + rng.normal(0, 0.5, n)}, index=idx),
        "covariates": pd.DataFrame(
            {
                "age": rng.normal(10, 0.5, n),
                "sex": pd.Categorical(rng.choice(["1", "2"], n)),
                "site": pd.Categorical(rng.choice(["a", "b", "c"], n)),
            },
            index=idx,
        ),
        "dependent_vars": pd.DataFrame(
            {"score": score, "sparse": sparse, "ksads": ksads.astype("category")}, index=idx
        ),
        "family": family,
    }


def _fit(scopes):
    model = SimpleNamespace(data={"t": {"c": scopes}}, model_results={"t": {"c": {}}})
    BehaviorModel.fit_lme(model, "t", "c", n_jobs=1)
    return model.model_results["t"]["c"]


def _coefs(results, scope):
    return pd.concat([r["coefs"] for r in results[scope]]).set_index(["dep_var", "predictor"])


def test_each_roi_gets_its_own_model():
    scopes = _scopes()
    rois = _coefs(_fit(scopes), "contrast_rois")

    # Near-duplicates: jointly they would split the effect (or flip signs); separately
    # each carries it in full.
    assert rois.loc[("score", "roi_a"), "coef"] > 0.5
    assert rois.loc[("score", "roi_b"), "coef"] > 0.5

    alone = fit_association(
        scopes["dependent_vars"]["score"],
        scopes["contrast_rois"]["roi_b"],
        scopes["covariates"],
        scopes["family"],
    )
    assert np.isclose(rois.loc[("score", "roi_b"), "coef"], alone["coef"])


def test_missing_outcome_only_drops_rows_from_its_own_models():
    scopes = _scopes()
    nsig = _coefs(_fit(scopes), "nsig_diff")
    n_sparse = scopes["dependent_vars"]["sparse"].notna().sum()

    assert nsig.loc[("score", "diff"), "n"] == 800
    assert nsig.loc[("sparse", "diff"), "n"] == n_sparse


def test_binary_outcome_is_logistic():
    nsig = _coefs(_fit(_scopes()), "nsig_diff")
    row = nsig.loc[("ksads", "diff")]
    assert row["coef"] > 0 and row["ci_low"] < row["coef"] < row["ci_high"]


def test_behavioral_covariates_use_the_tasks_own_motion():
    covars = pd.DataFrame(
        {"age": [10.0], "sex": ["F"], "site": ["s1"], "sst_motion": [0.1], "mid_motion": [0.9]}
    )
    out = behavioral_covariates(covars, ["age", "sex", "site", "motion"], "sst")
    assert list(out) == ["age", "sex", "site", "motion"]
    assert out["motion"].iloc[0] == 0.1


def test_missing_behavioral_covariate_raises():
    covars = pd.DataFrame({"age": [10.0], "sex": ["F"], "site": ["s1"]})
    with pytest.raises(KeyError, match="nback_motion"):
        behavioral_covariates(covars, ["age", "motion"], "nback")
