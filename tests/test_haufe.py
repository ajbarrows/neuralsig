"""Haufe transform and the sign convention: features point condition_1 - condition_0."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from brain_signature.model import BaseTask, haufe_transform


def _synthetic(n=400, p=5, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, p))
    X[:, 0] += 1.5 * y   # higher in condition_1 (y == 1)
    X[:, 1] -= 1.5 * y   # lower in condition_1
    return X, y


def test_haufe_is_feature_prediction_covariance():
    X, _ = _synthetic()
    y_pred = np.random.default_rng(1).normal(size=len(X))
    expected = ((X - X.mean(0)) * (y_pred - y_pred.mean())[:, None]).mean(0)
    np.testing.assert_allclose(haufe_transform(X, y_pred), expected)


def test_haufe_chunked_matches_unchunked():
    X, _ = _synthetic(p=7)
    y_pred = np.random.default_rng(2).normal(size=len(X))
    np.testing.assert_allclose(
        haufe_transform(X, y_pred, chunk_size=3),
        haufe_transform(X, y_pred, chunk_size=10_000),
    )


def test_single_fit_haufe_points_toward_condition_1():
    X, y = _synthetic()
    cols = [f"roi{i}_all" for i in range(X.shape[1])]
    X = pd.DataFrame(X, columns=cols)
    est = LogisticRegression().fit(X, y)

    feats = BaseTask.get_haufe_features_single_fit(None, est, X, "c1", "c0")

    assert list(feats.index) == [c.replace("_all", "") for c in cols]
    assert feats["roi0"] > 0
    assert feats["roi1"] < 0
