import matplotlib
matplotlib.use('Agg')

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
from abcd_tools.utils.config_loader import load_yaml

from brain_signature.model import BaseTask, BehaviorModel, LongModel
from brain_signature.plot import *

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import copy
import os

def save_plot(name: str, task_name: str, contrast: str, timepoint= None,
    fpath=None):
    
    if timepoint is not None:
        timepoint = timepoint + '_'
    else:
        timepoint = ''

    fstem = Path(f'{fpath}{task_name}')
    fstem.mkdir(parents=True, exist_ok=True)

    fname = fstem.joinpath(f'{name}_{timepoint}{contrast}.png')

    plt.savefig(fname, format='png', dpi=300, bbox_inches='tight')

def _single_timepoint_view(model, timepoint):
    """Return a shallow copy of model restricted to a single timepoint."""
    view = copy.copy(model)
    view.timepoints = [timepoint]
    return view


def _combined_with_pooled_view(model, pooled_model):
    """Shallow copy of model with the pooled timepoint appended."""
    view = copy.copy(model)
    view.timepoints = list(model.timepoints) + ['pooled']
    view.model_results = {**model.model_results,
                          'pooled': pooled_model.model_results['pooled']}
    view.neural_signature = {**model.neural_signature,
                              'pooled': pooled_model.neural_signature['pooled']}
    return view


def process_combined_collages(task_name, task_data, contrast, figure_path, parameters,
                               pooled_nsig=None):
    """Generate ROC and probability collages across all timepoints.

    When pooled_nsig is provided the collage includes a pooled column,
    producing a 5-column figure; otherwise it covers the regular timepoints only.
    """
    nsig = (_combined_with_pooled_view(task_data['nsig'], pooled_nsig)
            if pooled_nsig is not None else task_data['nsig'])
    suffix = "_pooled" if pooled_nsig is not None else ""

    plot_roc_collage(nsig, contrast, parameters)
    save_plot(f"roc_collage{suffix}", nsig.task_name, contrast, fpath=figure_path)
    plt.close()

    plot_probability_collage(nsig, contrast, parameters)
    save_plot(f"probability_collage{suffix}", nsig.task_name, contrast, fpath=figure_path)
    plt.close()


def process_single_timepoint_contrast(task_name, task_data, contrast,
                                      timepoint, figure_path, parameters, mappings):
    """Generate per-timepoint non-brain-map plots (ICC and behavioral)."""
    view = _single_timepoint_view(task_data['nsig'], timepoint)

    if timepoint != 'pooled':
        plot_iccs(view, contrast, parameters)
        save_plot("icc", view.task_name, contrast,
                  timepoint=timepoint, fpath=figure_path)
        plt.close()

    if task_data.get('behavior') is not None:
        plot_behavioral_performance(task_data['behavior'], contrast, timepoint, mappings)
        save_plot("behavioral_performance", view.task_name, contrast,
                  timepoint=timepoint, fpath=figure_path)
        plt.close()


def process_single_timepoint_brainmaps(task_name, task_data, contrast,
                                        timepoint, figure_path, parameters):
    """Generate brain map plot (neuralsig features) for a single timepoint."""
    view = _single_timepoint_view(task_data['nsig'], timepoint)
    plot_neuralsig_features(view, contrast, parameters)
    save_plot("neuralsig_features", view.task_name, contrast,
              timepoint=timepoint, fpath=figure_path)
    plt.close()


def process_task_contrast_brainmaps(task_name, task_data, contrast, figure_path,
                                    parameters):

    plot_neuralsig_features(task_data['nsig'], contrast, parameters)
    save_plot("neuralsig_features", task_data['nsig'].task_name, contrast,
              fpath=figure_path)
    plt.close()

    plot_long_feature_collage(task_data['long'], contrast, parameters)
    save_plot("long_features", task_data['nsig'].task_name, contrast,
              fpath=figure_path)
    plt.close()

    # plot_structural_correlation(task_data['nsig'], contrast, 'area')
    # save_plot("surface_area_correlation", task_data['nsig'].task_name, contrast,
    #           fpath=figure_path)
    # plt.close()

    # plot_structural_correlation(task_data['nsig'], contrast, 'thickness')
    # save_plot("cortical_thickness_correlation", task_data['nsig'].task_name, contrast,
    #           fpath=figure_path)
    # plt.close()


def process_task_contrast(task_name, task_data, contrast, figure_path, parameters,
                          pooled_nsig=None):
    """Process a single task-contrast combination"""

    # ICCs
    if not task_data['nsig'].icc:
        task_data['nsig'].icc = {}
        task_data['nsig'].compute_iccs()

    if pooled_nsig is not None:
        plot_icc_collage(task_data['nsig'], pooled_nsig, contrast, parameters)
        save_plot("icc_collage", task_data['nsig'].task_name, contrast, fpath=figure_path)
    else:
        plot_iccs(task_data['nsig'], contrast, parameters)
        save_plot("icc", task_data['nsig'].task_name, contrast, fpath=figure_path)
    plt.close()

    # Longitudinal feature lines
    # plot_long_feature_lines(task_data['long'], contrast, parameters)
    # save_plot("long_featurelines", task_data['nsig'].task_name, contrast,
    #         fpath=figure_path)
    # plt.close()

    # # Long diff collage
    plot_long_diff_collage(task_data['long'], contrast, parameters)
    save_plot("long_diffcollage", task_data['nsig'].task_name, contrast,
                fpath=figure_path)

    plt.close()

    # # # Psychopathology linear model
    # plot_predictive_lm(task_data['behavior'], contrast, parameters)
    # save_plot("predictive_lm", task_data['behavior'].task_name, contrast,
    #           fpath=figure_path)
    # plt.close()



def process_combined_behavioral(task_name, task_data, pooled_task_data, contrast,
                                figure_path, mappings, parameters):
    make_behavioral_plot_combined(
        task_data['behavior'], pooled_task_data['behavior'],
        contrast, mappings, parameters,
    )
    save_plot("behavioral_performance_combined", task_data['nsig'].task_name,
              contrast, fpath=figure_path)
    plt.close()


def process_task_timepoint_contrast(task_name, task_data, contrast, timepoint, figure_path, parameters, mappings):

    plot_behavioral_performance(task_data['behavior'], contrast, timepoint, mappings)
    save_plot(
        "behavioral_performance",
        task_data['nsig'].task_name,
        contrast,
        timepoint,
        fpath=figure_path
    )

    plt.close()


def plot_crosstask_correlations(tasks, figure_path):

    nback = tasks['N-Back']['nsig']
    sst = tasks['SST']['nsig']
    mid = tasks['MID']['nsig']

    contrasts = {
        "mid": ['ra-na', 'rpf-npf', 'la-na', 'lnf-nnf'],
        "sst": sst.contrasts.keys(),
        "nback": nback.contrasts.keys()
    }

    predictions = assemble_task_predictions(nback, sst, mid, contrasts)

    for timepoint in nback.timepoints:

        plot_neuralsig_correlations(predictions, timepoint)
        save_plot(
            "crosstask",
            task_name="general",
            contrast="correlation",
            timepoint=timepoint,
            fpath=figure_path
        )
        plt.close()
    


def run_linear_processing(tasks, figure_path, parameters, mappings,
                          pooled_tasks=None, brain_maps=True, n_jobs=None):

    # Pre-compute ICCs in the main process so pickled copies sent to workers
    # already contain the data (avoids redundant computation and race conditions).
    for task in tasks.values():
        if not task['nsig'].icc:
            task['nsig'].icc = {}
            task['nsig'].compute_iccs()

    # --- Phase 1a: LME-heavy jobs (sequential — conf_int() deadlocks under parallel BLAS) ---
    for name, task in tasks.items():
        pooled_task = (pooled_tasks[name] if pooled_tasks and name in pooled_tasks else None)
        pooled_nsig = pooled_task['nsig'] if pooled_task is not None else None

        for contrast in task['nsig'].contrasts:
            try:
                process_task_contrast(name, task, contrast, figure_path, parameters,
                                      pooled_nsig=pooled_nsig)
                print(f"finished ('process_task_contrast', '{name}', '{contrast}')")
            except Exception as e:
                print(f"error ('process_task_contrast', '{name}', '{contrast}'): {e}")

    # --- Phase 1b: lightweight jobs (parallelise) ---
    light_jobs = []

    for name, task in tasks.items():
        pooled_task = (pooled_tasks[name] if pooled_tasks and name in pooled_tasks else None)
        pooled_nsig = pooled_task['nsig'] if pooled_task is not None else None

        for contrast in task['nsig'].contrasts:
            light_jobs.append((process_combined_collages,
                               (name, task, contrast, figure_path, parameters),
                               {'pooled_nsig': pooled_nsig}))
            if pooled_task is not None:
                light_jobs.append((process_combined_behavioral,
                                   (name, task, pooled_task, contrast,
                                    figure_path, mappings, parameters),
                                   {}))

        for contrast in task['nsig'].contrasts:
            for timepoint in task['nsig'].timepoints:
                light_jobs.append((process_single_timepoint_contrast,
                                   (name, task, contrast, timepoint, figure_path,
                                    parameters, mappings),
                                   {}))

    if pooled_tasks is not None:
        for name, pooled_task in pooled_tasks.items():
            for contrast in pooled_task['nsig'].contrasts:
                light_jobs.append((process_single_timepoint_contrast,
                                   (name, pooled_task, contrast, 'pooled', figure_path,
                                    parameters, mappings),
                                   {}))

    with ProcessPoolExecutor(max_workers=n_jobs) as executor:
        futures = {executor.submit(fn, *args, **kwargs): (fn.__name__, args[0], args[2])
                   for fn, args, kwargs in light_jobs}
        for future in as_completed(futures):
            label = futures[future]
            try:
                future.result()
                print(f"finished {label}")
            except Exception as e:
                print(f"error {label}: {e}")

    # --- Phase 2: brain-map jobs (sequential — LongModel LME calls deadlock under parallel BLAS) ---
    if brain_maps:
        for name, task in tasks.items():
            for contrast in task['nsig'].contrasts:
                try:
                    process_task_contrast_brainmaps(name, task, contrast,
                                                    figure_path, parameters)
                    print(f"finished brain maps {name} - {contrast}")
                except Exception as e:
                    print(f"error brain maps {name} - {contrast}: {e}")

        for name, task in tasks.items():
            for contrast in task['nsig'].contrasts:
                for timepoint in task['nsig'].timepoints:
                    try:
                        process_single_timepoint_brainmaps(
                            name, task, contrast, timepoint, figure_path, parameters)
                        print(f"finished brain maps {name} - {timepoint} - {contrast}")
                    except Exception as e:
                        print(f"error brain maps {name} - {timepoint} - {contrast}: {e}")

        if pooled_tasks is not None:
            for name, pooled_task in pooled_tasks.items():
                for contrast in pooled_task['nsig'].contrasts:
                    try:
                        process_single_timepoint_brainmaps(
                            name, pooled_task, contrast, 'pooled', figure_path, parameters)
                        print(f"finished pooled brain maps {name} - {contrast}")
                    except Exception as e:
                        print(f"error pooled brain maps {name} - {contrast}: {e}")

    # plot_crosstask_correlations(tasks, figure_path)

def run_complete_plots(tasks, figure_path, parameters):

    for name, task_data in tasks.items():

        for contrast in task_data['nsig'].contrasts:

            # ROC collage
            plot_roc_collage(task_data['nsig'], contrast, parameters)
            save_plot("roc_collage", task_data['nsig'].task_name, contrast, 
                        fpath=figure_path)
            
            plt.close()

            # ICCs
            if not task_data['nsig'].icc:
                task_data['nsig'].icc = {}
                task_data['nsig'].compute_iccs()
            
            plot_iccs(task_data['nsig'], contrast, parameters)
            save_plot("icc", task_data['nsig'].task_name, contrast,
                    fpath=figure_path)
            plt.close()

            # # Probability collage
            plot_probability_collage(task_data['nsig'], contrast)
            save_plot("probability_collage", task_data['nsig'].task_name, contrast,
                        fpath=figure_path)
            plt.close()

            plot_neuralsig_features(task_data['nsig'], contrast, parameters)
            save_plot("neuralsig_features", task_data['nsig'].task_name, contrast,
                        fpath=figure_path)
            plt.close()




if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(description="Produce plots for neural signature models.")
    parser.add_argument(
        "--no-brain-maps",
        dest="brain_maps",
        action="store_false",
        default=True,
        help="Skip computationally intensive brain map plots (neuralsig features, structural correlations).",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=None,
        help="Workers for parallel (non-brain-map) plots. Default: number of CPUs.",
    )
    args = parser.parse_args()

    sns.set_context("paper")

    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")
    mappings = load_yaml("../conf/mappings.yaml")

    # load task objects
    mid = BaseTask.load(filepaths['nsig_model_path'] + 'mid.pkl')
    nback = BaseTask.load(filepaths['nsig_model_path'] + 'nback.pkl')
    sst = BaseTask.load(filepaths['nsig_model_path'] + 'sst.pkl')

    # load behavioral objects
    mid_behavior = BehaviorModel.load(filepaths['behavioral_model_path'] + 'mid.pkl')
    nback_behavior = BehaviorModel.load(filepaths['behavioral_model_path'] + 'nback.pkl')
    sst_behavior = BehaviorModel.load(filepaths['behavioral_model_path'] + 'sst.pkl')

    # load longitudinal objects
    mid_long = LongModel.load(filepaths['longitudinal_model_path'] + 'mid.pkl')
    nback_long = LongModel.load(filepaths['longitudinal_model_path'] + 'nback.pkl')
    sst_long = LongModel.load(filepaths['longitudinal_model_path'] + 'sst.pkl')

    # load pooled neural signature models
    mid_pooled = BaseTask.load(filepaths['nsig_model_path'] + 'mid_pooled.pkl')
    nback_pooled = BaseTask.load(filepaths['nsig_model_path'] + 'nback_pooled.pkl')
    sst_pooled = BaseTask.load(filepaths['nsig_model_path'] + 'sst_pooled.pkl')

    # load pooled behavioral models
    mid_behavior_pooled = BehaviorModel.load(filepaths['behavioral_model_path'] + 'mid_pooled.pkl')
    nback_behavior_pooled = BehaviorModel.load(filepaths['behavioral_model_path'] + 'nback_pooled.pkl')
    sst_behavior_pooled = BehaviorModel.load(filepaths['behavioral_model_path'] + 'sst_pooled.pkl')

    tasks = {
        'N-Back': {'nsig': nback, 'behavior': nback_behavior, 'long': nback_long},
        'MID': {'nsig': mid, 'behavior': mid_behavior, 'long': mid_long},
        'SST': {'nsig': sst, 'behavior': sst_behavior, 'long': sst_long}
    }

    pooled_tasks = {
        'N-Back': {'nsig': nback_pooled, 'behavior': nback_behavior_pooled},
        'MID': {'nsig': mid_pooled, 'behavior': mid_behavior_pooled},
        'SST': {'nsig': sst_pooled, 'behavior': sst_behavior_pooled},
    }

    run_linear_processing(tasks, filepaths['figure_path'], parameters, mappings,
                          pooled_tasks=pooled_tasks, brain_maps=args.brain_maps,
                          n_jobs=args.n_jobs)

    # load complete cases

    # mid_complete = BaseTask.load(filepaths['nsig_model_path'] + 'mid_complete_cases.pkl')
    # nback_complete = BaseTask.load(filepaths['nsig_model_path'] + 'nback_complete_cases.pkl')
    # sst_complete = BaseTask.load(filepaths['nsig_model_path'] + 'sst_complete_cases.pkl')

    # tasks = {
    #     'N-Back': {'nsig': nback_complete},
    #     'MID': {'nsig': mid_complete},
    #     'SST': {'nsig': sst_complete}
    # }

    # run_complete_plots(tasks, filepaths['complete_case_figure_path'], parameters)





