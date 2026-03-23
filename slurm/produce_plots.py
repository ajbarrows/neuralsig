import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
from abcd_tools.utils.config_loader import load_yaml

from brain_signature.model import BaseTask, BehaviorModel, LongModel
from brain_signature.plot import *

from pathlib import Path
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

    plot_structural_correlation(task_data['nsig'], contrast, 'area')
    save_plot("surface_area_correlation", task_data['nsig'].task_name, contrast,
              fpath=figure_path)
    plt.close()

    plot_structural_correlation(task_data['nsig'], contrast, 'thickness')
    save_plot("cortical_thickness_correlation", task_data['nsig'].task_name, contrast,
              fpath=figure_path)
    plt.close()


def process_task_contrast(task_name, task_data, contrast, figure_path, parameters):
    """Process a single task-contrast combination"""

    # ROC collage
    plot_roc_collage(task_data['nsig'], contrast)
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

    # # Long feature lines
    plot_long_feature_collage(task_data['long'], contrast, parameters)
    save_plot("long_featurelines", task_data['nsig'].task_name, contrast,
                fpath=figure_path)
    
    plt.close()

    # # Long diff collage
    plot_long_diff_collage(task_data['long'], contrast, parameters)
    save_plot("long_diffcollage", task_data['nsig'].task_name, contrast,
                fpath=figure_path)

    plt.close()

    # # Psychopathology linear model
    plot_predictive_lm(task_data['behavior'], contrast, parameters)
    save_plot("predictive_lm", task_data['behavior'].task_name, contrast,
              fpath=figure_path)
    plt.close()

    plot_ns_scores_overtime(task_data['nsig'], contrast, parameters)
    save_plot("scores_age", task_data['nsig'].task_name, contrast, fpath=figure_path)

        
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
    


def run_linear_processing(tasks, figure_path, parameters):

    for name, task in tasks.items():
         
         for contrast in task['nsig'].contrasts:
            try:
                # process_task_contrast_brainmaps(name, task, contrast, figure_path, parameters)
                process_task_contrast(name, task, contrast, figure_path, parameters)
                
                # for timepoint in task['nsig'].timepoints:

                #     process_task_timepoint_contrast(name, task, contrast, timepoint, 
                #         figure_path, parameters)

                print(f"finished task {name} - {contrast}")
            except:
                print(f"error with task {name} - {contrast}")

    plot_crosstask_correlations(tasks, figure_path)

def run_complete_plots(tasks, figure_path, parameters):

    for name, task_data in tasks.items():

        for contrast in task_data['nsig'].contrasts:

            # ROC collage
            plot_roc_collage(task_data['nsig'], contrast)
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

    sns.set_context("paper")

    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")
    mappings = load_yaml("../conf/mappings.yaml")

    # load task objects
    mid = BaseTask.load(filepaths['nsig_model_path'] + 'mid.pkl')
    nback = BaseTask.load(filepaths['nsig_model_path'] + 'nback.pkl')
    sst = BaseTask.load(filepaths['nsig_model_path'] + 'sst.pkl')

    # # load behavioral objects
    mid_behavior = BehaviorModel.load(filepaths['behavioral_model_path'] + 'mid.pkl')
    nback_behavior = BehaviorModel.load(filepaths['behavioral_model_path'] + 'nback.pkl')
    sst_behavior = BehaviorModel.load(filepaths['behavioral_model_path'] + 'sst.pkl')

    # load longitudinal objects
    mid_long = LongModel.load(filepaths['longitudinal_model_path'] + 'mid.pkl')
    nback_long = LongModel.load(filepaths['longitudinal_model_path'] + 'nback.pkl')
    sst_long = LongModel.load(filepaths['longitudinal_model_path'] + 'sst.pkl')

    tasks = {
        'N-Back': {'nsig': nback, 'behavior': nback_behavior, 'long': nback_long},
        'MID': {'nsig': mid, 'behavior': mid_behavior, 'long': mid_long},
        'SST': {'nsig': sst, 'behavior': sst_behavior, 'long': sst_long}
    }

    run_linear_processing(tasks, filepaths['figure_path'], parameters)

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





