"""Linear mixed model with a family random intercept, fit exactly and fast.

The model is y = X b + u_family + e, with u ~ N(0, tau^2) and e ~ N(0, sigma^2), fit by
maximum likelihood (the same model as ``statsmodels.MixedLM(y, X, groups=family)`` with
``reml=False``).

Within a family of size m, the covariance is sigma^2 (I + lam 11'), lam = tau^2 / sigma^2.
Its inverse square root is I - theta (11'/m), with theta = 1 - 1/sqrt(1 + m lam). So for a
given lam, subtracting theta times the family mean from y and from each column of X turns
the model into ordinary least squares. The likelihood profiled over b and sigma^2 then
depends on lam alone, which is found by a bounded one-dimensional search; the needed
cross-products are computed once per family size, so each step of the search is cheap. This takes
milliseconds where statsmodels' general MixedLM takes seconds with thousands of families,
which matters when every ROI is fit on its own.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm


@dataclass
class FamilyLMEResult:
    params: pd.Series
    bse: pd.Series
    llf: float
    lam: float  # tau^2 / sigma^2
    scale: float  # sigma^2
    nobs: int
    n_groups: int

    @property
    def pvalues(self) -> pd.Series:
        return pd.Series(2 * norm.sf(np.abs(self.params / self.bse)), index=self.params.index)

    def conf_int(self, alpha: float = 0.05) -> pd.DataFrame:
        z = norm.ppf(1 - alpha / 2)
        return pd.DataFrame(
            {0: self.params - z * self.bse, 1: self.params + z * self.bse},
            index=self.params.index,
        )

    @property
    def n_params(self) -> int:
        return len(self.params) + 2  # fixed effects, sigma^2, tau^2

    @property
    def aic(self) -> float:
        return -2 * self.llf + 2 * self.n_params

    @property
    def bic(self) -> float:
        return -2 * self.llf + np.log(self.nobs) * self.n_params

    @property
    def family_icc(self) -> float:
        """Share of residual variance between families: tau^2 / (tau^2 + sigma^2)."""
        return self.lam / (1 + self.lam)


def fit_family_lme(y, X: pd.DataFrame, groups) -> FamilyLMEResult:
    """Fit y ~ X + (1 | groups) by maximum likelihood.

    Args:
        y: Outcome, length n, no missing values.
        X: Fixed-effect design (n x p), including an intercept column; full column rank.
        groups: Family label per row, length n.
    """
    yv = np.asarray(y, dtype=float)
    Xv = np.asarray(X, dtype=float)
    n, p = Xv.shape

    codes, uniques = pd.factorize(np.asarray(groups))
    sizes = np.bincount(codes)
    size_row = sizes[codes]
    y_mean = (np.bincount(codes, weights=yv) / sizes)[codes]
    X_mean = np.column_stack(
        [(np.bincount(codes, weights=Xv[:, j]) / sizes)[codes] for j in range(p)]
    )

    # Family means are a projection, so after the transform
    #   Xt'Xt = X'X - c M'M,  Xt'yt = X'y - c M'y,  yt'yt = y'y - c ybar'ybar,
    # with c = 1 - 1/(1 + m lam) for a family of size m. Precompute these per family size
    # so each likelihood evaluation is a p x p solve, not a pass over the data.
    classes = []
    for m in np.unique(sizes):
        r = size_row == m
        Xr, Mr, yr, ybr = Xv[r], X_mean[r], yv[r], y_mean[r]
        classes.append((m, Xr.T @ Xr, Mr.T @ Mr, Xr.T @ yr, Mr.T @ yr, yr @ yr, ybr @ ybr))
    n_fam_of_size = {m: np.sum(sizes == m) for m in np.unique(sizes)}

    def profile(lam):
        XtX, Xty, yty, logdet = np.zeros((p, p)), np.zeros(p), 0.0, 0.0
        for m, XX, MM, Xy, My, yy, bb in classes:
            c = 1 - 1 / (1 + m * lam)
            XtX += XX - c * MM
            Xty += Xy - c * My
            yty += yy - c * bb
            logdet += n_fam_of_size[m] * np.log1p(m * lam)
        beta = np.linalg.solve(XtX, Xty)
        scale = (yty - beta @ Xty) / n
        llf = -0.5 * n * (np.log(2 * np.pi * scale) + 1) - 0.5 * logdet
        return llf, beta, scale, XtX

    if sizes.max() == 1:
        lam = 0.0  # no family has two members: the random intercept is not identified
    else:
        # search rho = lam / (1 + lam), the between-family share, on [0, 0.99]
        opt = minimize_scalar(
            lambda rho: -profile(rho / (1 - rho))[0],
            bounds=(0.0, 0.99),
            method="bounded",
            options={"xatol": 1e-6},
        )
        rho = opt.x if -opt.fun > profile(0.0)[0] else 0.0
        lam = rho / (1 - rho)

    llf, beta, scale, XtX = profile(lam)
    cov = scale * np.linalg.inv(XtX)

    index = X.columns if isinstance(X, pd.DataFrame) else range(Xv.shape[1])
    return FamilyLMEResult(
        params=pd.Series(beta, index=index),
        bse=pd.Series(np.sqrt(np.diag(cov)), index=index),
        llf=float(llf),
        lam=float(lam),
        scale=float(scale),
        nobs=n,
        n_groups=len(uniques),
    )
