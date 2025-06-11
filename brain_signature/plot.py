import pandas as pd
import numpy as np

import BPt as bp
from sklearn.metrics import RocCurveDisplay

import matplotlib.pyplot as plt
import seaborn as sns

import statistics
import matplotlib

import neurotools.plotting as ntp
from neurotools.plotting.ref import SurfRef, VolRef

from brain_signature.model import BaseTask, LongModel, BehaviorModel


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
    
    # plt.show()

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

            legend_off = False if i == 0 else True
            plot_prediction_probability(mod, axs[0, i], axs[1, i], legend_off)
        
        # plt.show()

def plot_long_feature_lines(model: LongModel, contrast: str, ax):

    df = (
        model.data[contrast]['group']
        .assign(eventname=lambda x: 
            x['eventname'].replace(parameters['timepoint_names']))
    )

    sns.lineplot(
        data=df,
        x='eventname',
        y='haufe_transform',
        hue='feature',
        alpha=0.25,
        ax=ax,
        legend=False
    )

    ax.tick_params(axis='x', labelrotation=30)
    ax.set_xlabel('')
    ax.set_ylabel('Feature Importance')
    ax.set_title("Haufe-Transformed Features Over Time")

def plot_long_feature_maps(model: LongModel, contrast: str, ax):

    df = (
        model.long_group_models[contrast]
        .drop(columns=['models'])
        .set_index('feature')
    )

    plot_features(df, title='Slopes of Features', ax=ax)
    # plt.show()

def plot_long_feature_collage(model: LongModel, contrast: str):

    fig, axs = plt.subplots(ncols=2, figsize=(13, 6))

    plot_long_feature_lines(model, contrast, axs[0])
    plot_long_feature_maps(model, contrast, axs[1])


def extract_diff_gee(model: LongModel, contrast: str):

    labels = [
        'intercept',
        'year_2 - baseline',
        'year_4 - baseline',
        'year_6 - baseline',
        'female - male',
        'year_2 by female',
        'year_4 by female',
        'year_6 by female'
    ]
    grouping = [
        'Timepoint',
        'Timepoint',
        'Timepoint',
        'Timepoint',
        'Sex',
        'Sex by Timepoint',
        'Sex by Timepoint',
        'Sex by Timepoint',
    ]

    mod = model.long_individual_models[contrast]
    return (
        mod
            .conf_int()
            .set_axis(['ci_low', 'ci_high'], axis=1)
            .join(mod.params.rename('coef'))
            .join(mod.pvalues.rename('pvalue'))
            .assign(
                grouping=grouping,
                labels=labels,
                ci_width=lambda x: x['ci_high'] - x['ci_low']
            )
            .query("labels != 'intercept'")
    )

def plot_gee_coef(mod_extract: pd.DataFrame, ax):

    # fig, ax = plt.subplots()

    sns.pointplot(
        data=mod_extract,
        x='coef',
        y='labels',
        hue='grouping',
        orient='h',
        linestyle='',
        palette="Set2",
        ax=ax
    )

    ax.errorbar(mod_extract['coef'], range(len(mod_extract)), 
                xerr=mod_extract['ci_width']/2, fmt='none', alpha=0.5, color='black')


    ax.axvline(x=0, linestyle='dashed', color='lightgrey')
    ax.set_ylabel("")
    ax.set_xlabel("Coefficient (95% CI)")
    ax.yaxis.tick_right()
    ax.set_title("GEE Group-by-Time Model")

def plot_long_diff_collage(model: LongModel, contrast: str, parameters: dict):

    fig, axs = plt.subplots(ncols=2, figsize=(13, 5))

    diff_data = (model.data[contrast]['ind']
        .assign(
            predicted=model.long_individual_models[contrast].resid,
            sex=lambda x: x['sex'].replace({'2': 'female', '1': 'male'}),
            eventname=lambda x: x['eventname'].replace(parameters['timepoint_names'])
            )
    )

    sns.violinplot(
            diff_data,
            x='eventname',
            y='diff',
            hue='sex', 
            inner='quart',
            split=True,
            ax=axs[0]
        )
    axs[0].set_ylabel('Neuralsig Difference Score')
    axs[0].set_xlabel('')
    axs[0].set_title("Group Differences Over Time")

    extract_diff_gee(model, contrast).pipe(plot_gee_coef, ax=axs[1])


def plot_features(features: pd.Series, threshold=0, title=None, ax=None):

    surf_ref = SurfRef(space='fsaverage5', parc='destr')
    vol_ref = VolRef(space='mni_1mm', parc='aseg')

    to_plot = surf_ref.get_hemis_plot_vals(features, i_keys=['.destrieux'])
    to_plot['vol'] = vol_ref.get_plot_vals(features, i_keys=['.aseg'])

    ntp.plot(to_plot, threshold=threshold, title=title, ax=ax)

def plot_neuralsig_features(model: BaseTask, contrast: str,
        parameters: dict, featureset='haufe_features'):

    timepoints = model.timepoints
    
    fig, axs = plt.subplots(ncols=2, nrows=2, figsize=(13, 12))

    for timepoint, ax in zip(timepoints, axs.flat):

        plot_features(
            model.neural_signature[timepoint][contrast][featureset],
            title=parameters['timepoint_names'][timepoint],
            ax=ax
        ) 




def reshape_behavioral_plot_summary(task: BehaviorModel, mod: bp.CompareDict, mappings: dict) -> pd.DataFrame:

    groups = mappings['behavioral']

    if task.task_name in mappings['task_specific_behavioral']:
        groups['performance'] = mappings['task_specific_behavioral'][task.task_name]

    group_map = {}

    for k, v in groups.items():

        for value in v.values():

            group_map[value] = k    
    
    return (
        mod
            .summary()
            .reset_index()
            .assign(
                grouping=lambda x: pd.Categorical(
                    x['target'].replace(group_map),
                    categories=set(group_map.values())
                )
            )
            .query("scope != 'covariates'")
    )

def make_behavioral_plot(plot_summary: pd.DataFrame, hue_order: list=None) -> matplotlib.figure.Figure:

    # sub = plot_summary[plot_summary['scope'].isin(hue_order)]
    sub = plot_summary
    groups = pd.unique(sub['grouping'])

    n_groups = len(groups)

    # gridspec_kw = {'height_ratios': [1, 2, 1]}


    # fig, axs = plt.subplots(n_groups, 1, figsize=(6, 10), sharex=True, gridspec_kw=gridspec_kw)
    fig, axs = plt.subplots(n_groups, 1, figsize=(6, 10), sharex=True)

    for (i,group), ax in zip(enumerate(groups), axs):
        sub_group = sub[sub['grouping'] == group]

        if i == int(statistics.median(range(n_groups))):
            legend = True
        else:
            legend = False

        sns.pointplot(data=sub_group, 
                    y='target', 
                    x='mean_scores_r2', 
                    hue='scope', 
                    markers=['o', 's', 'D', 'X', '^', 'v'],
                    orient='h', 
                    palette="Set2",
                    linestyles='',
                    markersize=4,
                    # hue_order=hue_order,
                    legend=legend,
                    ax=ax)
        ax.set_ylabel('')
        ax.yaxis.grid(True)
        ax.set_xlabel(r'Mean CV $R^2$ (validation sets)')
        ax.axvline(x=0, linestyle='dashed', color='lightgrey', alpha=0.5)

        if legend:
            # sns.move_legend(ax, "upper right")
            leg_handles = ax.get_legend_handles_labels()[0]
            # ax.legend(leg_handles, hue_order, loc='upper right',  title='', fontsize=8)
    sns.despine(left=True, bottom=True)

    return fig

def plot_behavioral_performance(task: BehaviorModel, contrast: str, timepoint: str, mappings: dict):

    mod = task.model_results[timepoint][contrast]
    (
        reshape_behavioral_plot_summary(task, mod, mappings)
            .pipe(make_behavioral_plot)
    )