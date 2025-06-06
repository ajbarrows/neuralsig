import pandas as pd
import numpy as np

import BPt as bp
from sklearn.metrics import RocCurveDisplay

import matplotlib.pyplot as plt
import seaborn as sns

import neurotools.plotting as ntp
from neurotools.plotting.ref import SurfRef, VolRef

from brain_signature.model import BaseTask, LongModel


def get_best_model(res: bp.EvalResults, metric='roc_auc'):
    """Return single model with best performance on validation set.

    Args:
        res (bp.EvalResults): Fitted model results.
        metric (str, optional): Metric to maximize. Defaults to 'roc_auc'.

    Returns:
        single model
    """
    best_model_idx = np.argmax(res.scores[metric])
    best_model = res.estimators[best_model_idx]
    return best_model, best_model_idx
    
def test_predict_best_cv(res: bp.EvalResults, scope: str, metric='roc_auc'):
    """Return test set ROC curve and accuracy for best model from CV.

    Args:
        res (bp.EvalResults): Fitted model results.
        metric (str, optional): Metric to maximize. Defaults to 'roc_auc'.
    """
    best_model, _ = get_best_model(res, metric)

    ds = res._dataset[[scope, 'target']]
    test_idx = ds.get_subjects('test')

    X, y = ds.get_Xy()
    X_test, y_test = X.loc[test_idx], y.loc[test_idx]

    # get predicted probabilities using best model from CV
    y_pred_prob = best_model.predict_proba(X_test)[:, 1] # predicted 1`s`

    return y_test, y_pred_prob

def plot_rocs(mod: bp.EvalResults, ax=None):

    if ax is None:
        fig, ax = plt.subplots()

    dfs = mod.get_preds_dfs()
    for i, df in enumerate(dfs):

        # label = f'CV Fold {i}'
        label = f''
        RocCurveDisplay.from_predictions(
            df['y_true'], df['predict_proba_1'],
            name=label,
            ax=ax)
        
    RocCurveDisplay.from_predictions(
        *test_predict_best_cv(mod, 'both'),
        name='Test',
        ax=ax
    )

    sns.despine()

def plot_roc_collage(model: BaseTask, contrast: str):

    n_tpts = len(model.timepoints)

    fig, axs = plt.subplots(ncols=n_tpts, figsize=(13, 4), sharey=True)

    for ax, timepoint in zip(axs, model.timepoints): 

        mod = model.model_results[timepoint][contrast]['both']

        plot_rocs(mod, ax=ax)
        ax.set_title('_'.join(timepoint.split("_")[:2]))
        ax.set_aspect('equal', 'box')
    
    plt.show()

def plot_prediction_probability(df, ax_top, ax_bottom, legend_off=False):
    
    sns.histplot(
        data=df.drop(columns='diff').melt(),
        x='value',
        hue='cond',
        ax=ax_top
    )
    sns.histplot(
        data=df.filter(items=['diff']).melt(),
        x='value',
        hue='cond',
        palette='Set2',
        ax=ax_bottom
    )

    ax_bottom.set_xlabel("Prediction Probability")
    sns.despine()

    if legend_off:
        ax_top.get_legend().remove()
        ax_bottom.get_legend().remove()

def plot_probability_collage(model: BaseTask, contrast: str):

        n_tpts = len(model.timepoints)
        
        fig, axs = plt.subplots(ncols=n_tpts, nrows=2, figsize=(13, 4), sharey=True, sharex=True)

        for i, timepoint in enumerate(model.timepoints):
            mod = model.neural_signature[timepoint][contrast]['predictions']
            axs[0, i].set_title('_'.join(timepoint.split("_")[:2]))

            legend_off = F  alse if i == 0 else True
            plot_prediction_probability(mod, axs[0, i], axs[1, i], legend_off)
        
        plt.show()


def plot_long_feature_lines(model: LongModel, contrast: str):

    df = model.data[contrast]['group']

    fig, ax = plt.subplots()

    sns.lineplot(
        data=df,
        x='eventname',
        y='haufe_transform',
        hue='feature',
        alpha=0.25,
        ax=ax
    )

    ax.set_xlabel('')
    ax.set_ylabel('Feature Importance')
    plt.legend([], [], frameon=False)
    plt.xticks(rotation=30)
    plt.show()

def plot_long_feature_maps(model: LongModel, contrast: str)

    df = (
        model.long_group_models[contrast]
        .drop(columns=['models'])
        .set_index('feature')
    )

    surf_ref = SurfRef(space='fsaverage5', parc='destr')
    vol_ref = VolRef(space='mni_1mm', parc='aseg')

    to_plot = surf_ref.get_hemis_plot_vals(df, i_keys=['.destrieux'])
    to_plot['vol'] = vol_ref.get_plot_vals(df, i_keys=['.aseg'])

    ntp.plot(to_plot, threshold=.1)
    plt.show()