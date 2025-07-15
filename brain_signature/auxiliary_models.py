import pandas as pd
import numpy as np

from brain_signature.model import BaseTask

from scipy.stats import zscore
import statsmodels.api as sm

def smri_diff_lm(struct: pd.DataFrame, icv, covars, preds):

    coefs = pd.DataFrame()

    tmp = (
        struct
        .apply(zscore, nan_policy='omit')
        .join(
            icv.apply(zscore, nan_policy='omit')
        )
        .join(preds)
        .join(covars)
        .dropna()
    )

    for var in struct.columns:
        X = tmp.filter(items = list(icv.columns) + list(covars.columns) + [var])
        X = sm.add_constant(X)
        y = tmp.filter(items = ['diff'])

        model = sm.OLS(y, X)
        res = model.fit()
        coefs = pd.concat([
            pd.DataFrame(
                {
                    'coef': res.params,
                    'pvalue': res.pvalues,
                    'model': model
                }
            )
            .filter(items=[var], axis=0),
            coefs
            ]
        )
    return coefs.assign(
        p_fdr=sm.stats.fdrcorrection(coefs['pvalue'])[1]
    )

def load_smri_diff_lm_data(filepaths: dict):

    covars = (
        pd.read_parquet(filepaths['covariates'])
        .filter(items=['age', 'sex', 'site'])
        .astype('float')
    )

    area = pd.read_parquet(filepaths['area'])
    thickness = pd.read_parquet(filepaths['thickness'])
    icv = pd.read_parquet(filepaths['icv'])

    return {
        'covars': covars,
        'area': area,
        'thickness': thickness,
        'icv': icv
    }