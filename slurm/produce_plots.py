import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
from abcd_tools.utils.ConfigLoader import load_yaml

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

def process_task_contrast_brainmaps(task_name, task_data, contrast, filepaths, parameters):
    try:

        plot_neuralsig_features(task_data['nsig'], contrast, parameters)
        save_plot("neuralsig_features", task_data['nsig'].task_name, contrast,
                 fpath=filepaths['figure_path'])
        plt.clf()

        plot_long_feature_collage(task_data['long'], contrast)
        save_plot("long_features", task_data['nsig'].task_name, contrast,
                fpath=filepaths['figure_path'])
        plt.clf()
        return f"Completed: {task_name} - {contrast}"
    except Exception as e:
        return f"Error in {task_name} - {contrast}: {str(e)}"


def process_task_contrast(task_name, task_data, contrast, filepaths, parameters):
    """Process a single task-contrast combination"""
    try:
        # ROC collage
        plot_roc_collage(task_data['nsig'], contrast)
        save_plot("roc_collage", task_data['nsig'].task_name, contrast, 
                 fpath=filepaths['figure_path'])
        
        # plt.clf()
        # # Probability collage
        plot_probability_collage(task_data['nsig'], contrast)
        save_plot("probability_collage", task_data['nsig'].task_name, contrast,
                 fpath=filepaths['figure_path'])
        
        
        # plt.clf()
        # Long feature lines
        plot_long_feature_lines(task_data['long'], contrast)
        save_plot("long_featurelines", task_data['nsig'].task_name, contrast,
                 fpath=filepaths['figure_path'])
        
        plt.clf()

        # Long diff collage
        plot_long_diff_collage(task_data['long'], contrast, parameters)
        save_plot("long_diffcollage", task_data['nsig'].task_name, contrast,
                 fpath=filepaths['figure_path'])

        plt.clf()
        
        return f"Completed: {task_name} - {contrast}"
    except Exception as e:
        return f"Error in {task_name} - {contrast}: {str(e)}"

def process_task_timepoint_contrast(task_name, task_data, contrast, timepoint, filepaths, parameters):

    try:
        # Behavioral performance
        plot_behavioral_performance(task_data['behavior'], contrast, timepoint, mappings)
        save_plot(
            "behavioral_performance",
            task['nsig'].task_name,
            contrast,
            timepoint,
            fpath=filepaths['figure_path']
        )

        plt.clf()

        return f"Completed: {task_name} - {contrast} - {timepoint}"
    except Exception as exc:
        return f"Error in {task_name} - {contrast} - {timepoint}: {str(exc)}"

def run_linear_processing():

    for name, task in tasks.items():
         
         for contrast in task['nsig'].contrasts:

            process_task_contrast_brainmaps(name, task, contrast, filepaths, parameters)
            process_task_contrast(name, task, contrast, filepaths, parameters)
            
            for timepoint in task['nsig'].timepoints:

                process_task_timepoint_contrast(name, task, contrast, timepoint, 
                    filepaths, parameters)

            print(f"finished task {name} - {contrast}")


if __name__ == "__main__":


    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")
    mappings = load_yaml("../conf/mappings.yaml")

    # load task objects
    mid = BaseTask.load(filepaths['nsig_model_path'] + 'mid.pkl')
    nback = BaseTask.load(filepaths['nsig_model_path'] + 'nback.pkl')
    sst = BaseTask.load(filepaths['nsig_model_path'] + 'sst.pkl')

    # load behavioral objects
    mid_behavior = BehaviorModel(mid)
    nback_behavior = BehaviorModel(nback)
    sst_behavior = BehaviorModel(sst)

    mid_behavior._load_models(filepaths, safeload=False)
    nback_behavior._load_models(filepaths, safeload=False)
    sst_behavior._load_models(filepaths, safeload=False)

    # load longitudinal objects
    mid_long = LongModel.load(filepaths['longitudinal_model_path'] + 'mid.pkl')
    nback_long = LongModel.load(filepaths['longitudinal_model_path'] + 'nback.pkl')
    sst_long = LongModel.load(filepaths['longitudinal_model_path'] + 'sst.pkl')

    tasks = {
        'N-Back': {'nsig': nback, 'behavior': nback_behavior, 'long': nback_long},
        'MID': {'nsig': mid, 'behavior': mid_behavior, 'long': mid_long},
        'SST': {'nsig': sst, 'behavior': sst_behavior, 'long': sst_long}
    }

    run_linear_processing()