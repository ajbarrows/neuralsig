import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
from abcd_tools.utils.ConfigLoader import load_yaml

from IPython.display import display, Markdown

from brain_signature.model import BaseTask, BehaviorModel, LongModel
from brain_signature.plot import *

def display_model_diag(model: BaseTask, contrast: str, parameters: dict, plot_path: str):

    # plot_roc_collage(model, contrast)
    fstem = f'{plot_path}{model.task_name}/'

    display(Markdown("### Model Fit"))
    display(Markdown(f"![]({fstem}roc_collage_{contrast}.png)"))
    display(Markdown("<br>"))
    display(Markdown("<br>"))
    display(Markdown("<br>"))
    display(Markdown("  "))

    display(Markdown(f"![]({fstem}probability_collage_{contrast}.png)"))
    display(Markdown("<br>"))
    display(Markdown("<br>"))
    display(Markdown("<br>"))
    display(Markdown("  "))

    display(Markdown("### Haufe-Transformed Feature Importance"))
    display(Markdown(f"![]({fstem}neuralsig_features_{contrast}.png)"))
    display(Markdown("<br>"))
    display(Markdown("<br>"))
    display(Markdown("<br>"))
    display(Markdown("  "))

    display(Markdown("### Run1-Run2 Reliability (ICC)"))
    display(Markdown(f"![]({fstem}icc_{contrast}.png){{width=70%}}"))


def display_behavioral_model(model: BehaviorModel, contrast: str, timepoint: str,
                            mappings: dict, plot_path: str):
    fstem = f'{plot_path}{model.task_name}/'
    
    display(Markdown(f"![]({fstem}behavioral_performance_{timepoint}_{contrast}.png)"))
    display(Markdown("<br>"))


def display_longitudinal_feature_results(model: LongModel, contrast: str, parameters: dict, plot_path: str):
    fstem = f'{plot_path}{model.task_name}/'

    display(Markdown(f"![]({fstem}long_features_{contrast}.png)"))

def display_longitudinal_diff_results(model: LongModel, contrast: str, paramters: dict, plot_path: str):
    fstem = f'{plot_path}{model.task_name}/'
    
    display(Markdown("### Neural Signature Difference Scores Over Time"))
    display(Markdown(f"![]({fstem}long_diffcollage_{contrast}.png)"))
    display(Markdown("<br>"))

def display_crosstask_correlation(timepoint: str, parameters: dict, plot_path: str):

    fstem = f'{plot_path}general/'

    # display(Markdown("### Cross-Task Difference Score Correlations"))
    display(Markdown(f"![]({fstem}crosstask_{timepoint}_correlation.png)"))
    display(Markdown("<br>"))

def display_structural_correlation(model: BaseTask, contrast: str, parameters: dict, plot_path: str):

    fstem = f'{plot_path}{model.task_name}/'

    display(Markdown("### Cortical Thickness"))
    display(Markdown(f"![]({fstem}cortical_thickness_correlation_{contrast}.png)"))
    display(Markdown("<br>"))
    display(Markdown("<br>"))
    display(Markdown("<br>"))
    display(Markdown("  "))

    display(Markdown("### Surface Area"))
    display(Markdown(f"![]({fstem}surface_area_correlation_{contrast}.png)"))
    display(Markdown("<br>"))
    display(Markdown("<br>"))
    display(Markdown("<br>"))
    display(Markdown("  "))

def display_predictive_lm(model: BehaviorModel, contrast: str, parameters: dict, plot_path: str):

    fstem = f'{plot_path}{model.task_name}/'
    display(Markdown(f"![]({fstem}predictive_lm_{contrast}.png)"))


def produce_timepoint_tab_group(fn, tasks: dict, key: str, parameters: dict, 
                mappings: dict, plot_path):

    display(Markdown("::: {.panel-tabset group='task'}"))
    contrast_names = parameters['contrast_names']
    timepoint_names = parameters['timepoint_names']

    for name, task in tasks.items():

        display(Markdown(f'# {name}'))

        display(Markdown(":::: {.panel-tabset group='contrast'}"))

        for contrast in task['nsig'].contrasts:

            display(Markdown(f'## {contrast_names[contrast]}'))

            display(Markdown("::::: {.panel-tabset group='timepoint'}"))

            for timepoint in task['nsig'].timepoints:

                display(Markdown(f'### {timepoint_names[timepoint]}'))

                fn(task[key], contrast, timepoint, mappings, plot_path)
                
                display(Markdown(f" "))
            
            display(Markdown(":::::"))
        
        display(Markdown("::::"))

    display(Markdown(":::"))

def produce_tab_group(fn, tasks: dict, key: str, parameters: dict, plot_path, ncol=1):

    display(Markdown("::: {.panel-tabset group='task'}"))
    contrast_names = parameters['contrast_names']

    for name, task in tasks.items():

        display(Markdown(f'# {name}'))

        display(Markdown(f":::: {{.panel-tabset group='contrast' layout-ncol={ncol}}}"))

        for contrast in task['nsig'].contrasts:

            display(Markdown(f'## {contrast_names[contrast]}'))

            fn(task[key], contrast, parameters, plot_path)
            
            display(Markdown(f" "))
        
        display(Markdown("::::"))

    display(Markdown(":::"))

def produce_timepoint_notask_group(fn, parameters: dict, plot_path):
    timepoint_names = parameters['timepoint_names']

    display(Markdown("::: {.panel-tabset group='timepoint'}"))

    for timepoint in parameters['timepoints']:

        display(Markdown(f'## {timepoint_names[timepoint]}'))

        fn(timepoint, parameters, plot_path)

        display(Markdown(f" "))

    display(Markdown(":::"))
    


filepaths = load_yaml("../conf/filepaths.yaml")
parameters = load_yaml("../conf/parameters.yaml")
mappings = load_yaml("../conf/mappings.yaml")

# # load task objects
mid = BaseTask.load(filepaths['nsig_model_path'] + 'mid.pkl')
nback = BaseTask.load(filepaths['nsig_model_path'] + 'nback.pkl')
sst = BaseTask.load(filepaths['nsig_model_path'] + 'sst.pkl')

plot_path = "/reports/figures/"

tasks = {
    'N-Back': {'nsig': nback},
    'MID': {'nsig': mid},
    'SST': {'nsig': sst}
}