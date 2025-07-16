import pandas as pd
import numpy as np

from brain_signature.model import BaseTask, BehaviorModel

from scipy.stats import zscore
import statsmodels.api as sm

# diff score correrlation with sMRI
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


# diff score association with subsequent psychopathology

def fit_predictive_lm(task: BehaviorModel, contrast: str, parameters: dict) -> pd.DataFrame:

    def fit_lm(X, y):
        mod = sm.OLS(y, X).fit()

        return (
            pd.concat(
                [
                    (
                        mod
                        .conf_int()
                        .set_axis(['lower', 'upper'], axis=1)
                    ),
                    mod.params.rename('coef'),
                    mod.pvalues.rename('pvalue')
                ],
                axis=1
            )
            .reset_index(names='predictor')
            .query("predictor == 'baseline_diff'")
            .assign(mod=mod)
        )

    model_timepoints = parameters['timepoints'][1:]

    baseline = task.data['baseline_year_1_arm_1'][contrast]
    psych_vars = list(baseline['dependent_vars'].columns)

    mod_results = pd.DataFrame()

    for var in psych_vars:

        pred = pd.concat(
            [
                baseline['nsig_diff'],
                baseline['covariates'].drop(columns=['age']).astype('float'),
                baseline['dependent_vars'].filter(items=[var])
            ],
            axis=1
        )
        pred.columns = [f'baseline_{col}' for col in pred.columns]

        for timepoint in model_timepoints:

            tpt = task.data[timepoint][contrast]
            
            Y = (
                tpt['dependent_vars']
                .filter(items=[var])
                .droplevel('eventname')
            )
            
            # add age from dependent variable timepoint
            X = pd.concat(
                [
                    pred.droplevel('eventname'), 
                    (
                        tpt['covariates']
                        .droplevel('eventname')
                        .filter(items=['age'])
                    )
                ],
                axis=1
            )
            X = X.apply(zscore, nan_policy='omit')
            X = sm.add_constant(X)

            model_df = pd.concat([X, Y], axis=1).dropna().reset_index()

            try:
                mod = fit_lm(
                    X=model_df.drop(columns=['src_subject_id', var]),
                    y=model_df.filter(items=[var])
                )
            except KeyError:
                pass
                
            mod_results = pd.concat(
                [
                    mod.assign(
                        timepoint=timepoint,
                        contrast=contrast,
                        var=var
                    ),
                    mod_results
                ]
            )

    return mod_results

def fit_predictive_lm_models(task: BehaviorModel, parameters: dict, filepaths: dict):

    results = pd.DataFrame()

    for contrast in task.contrasts:

        results = pd.concat(
            [
                fit_predictive_lm(task, contrast, parameters),
                results
            ]
        )

    fpath = filepaths['predictive_lm_model_path']
    fname = f'{task.task_name}.pkl'

    results.to_pickle(fpath + fname)
