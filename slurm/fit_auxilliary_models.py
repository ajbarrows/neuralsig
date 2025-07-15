import pandas as pd
import numpy as np

from brain_signature.model import BaseTask
from abcd_tools.utils.ConfigLoader import load_yaml

from scipy.stats import zscore
import statsmodels.api as sm

def load_smri_diff_lm_data(filepaths):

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

def fit_structural_correlation_model(task: BaseTask, filepaths):

    covars, area, thickness, icv = load_smri_diff_lm_data(filepaths).values()

    for timepoint in task.timepoints:

        for contrast in task.contrasts:

            preds = task.neural_signature[timepoint][contrast]['predictions']['diff']
                        
            fpath = filepaths['structural_model_path']
            fname = f'{task.task_name}_{timepoint}_{contrast}.pkl'

            thickness_models = smri_diff_lm(thickness, icv, covars, preds)
            area_models = smri_diff_lm(area, icv, covars, preds)

            thickness_models.to_pickle(fpath + 'thickness/' + fname)
            area_models.to_pickle(fpath + 'area/' + fname)


if __name__ == "__main__":

    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")

    mid = BaseTask.load(filepaths['nsig_model_path'] + 'mid.pkl')
    nback = BaseTask.load(filepaths['nsig_model_path'] + 'nback.pkl')
    sst = BaseTask.load(filepaths['nsig_model_path'] + 'sst.pkl')

    fit_structural_correlation_model(nback, filepaths)
    fit_structural_correlation_model(mid, filepaths)
    fit_structural_correlation_model(sst, filepaths)
