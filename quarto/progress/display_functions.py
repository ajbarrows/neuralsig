import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
from abcd_tools.utils.config_loader import load_yaml

from IPython.display import display, Markdown

from brain_signature.model import BaseTask, BehaviorModel, LongModel
from brain_signature.plot import *


def display_collage(task_name: str, contrast: str, parameters:dict, plot_path: str):
    """Show the combined ROC and probability collage (all timepoints + pooled)."""
    fstem = f'{plot_path}{task_name}/'

    display(Markdown("#### Model Fit"))
    display(Markdown(f"![]({fstem}roc_collage_{contrast}.png)"))
    display(Markdown("<br>"))
    display(Markdown("  "))

    display(Markdown(f"![]({fstem}probability_collage_{contrast}.png)"))
    display(Markdown("<br>"))
    display(Markdown("  "))

    display(Markdown("#### Haufe-Transformed Feature Importance"))
    display(Markdown(f"![]({fstem}neuralsig_features_{contrast}.png)"))
    display(Markdown("<br>"))
    display(Markdown("<br>"))
    display(Markdown("<br>"))
    display(Markdown("  "))

    display(Markdown("#### Run1-Run2 Reliability (ICC)"))
    display(Markdown(f"![]({fstem}icc_{contrast}.png){{width=50%}}"))
    display(Markdown("<br>"))
    display(Markdown("  "))

    display(Markdown("#### Neural Signature Difference Scores Over Time"))
    display(Markdown(f"![]({fstem}long_diffcollage_{contrast}.png)"))
    display(Markdown("<br>"))
    display(Markdown("  "))

    display(Markdown("#### Neural Signature Feature Weights Over Time"))
    display(Markdown(f"![]({fstem}long_features_{contrast}.png)"))
    display(Markdown("<br>"))
    display(Markdown("  "))

    display(Markdown("#### Associations with Behavior"))
    display(Markdown(f"![]({fstem}behavioral_performance_combined_{contrast}.png)"))
    display(Markdown("<br>"))
    display(Markdown("  "))


def display_model_diag(task_name: str, contrast: str, timepoint: str = None, 
                    parameters: dict = None, plot_path: str = None):

    prefix = f'{timepoint}_' if timepoint else ''
    fstem = f'{plot_path}{task_name}/'

    display(Markdown("#### Haufe-Transformed Feature Importance"))
    display(Markdown(f"![]({fstem}neuralsig_features_{prefix}{contrast}.png)"))
    display(Markdown("<br>"))
    display(Markdown("<br>"))
    display(Markdown("<br>"))
    display(Markdown("  "))

    if timepoint != 'pooled':
        display(Markdown("#### Run1-Run2 Reliability (ICC)"))
        display(Markdown(f"![]({fstem}icc_{prefix}{contrast}.png){{width=50%}}"))
        display(Markdown("<br>"))
        display(Markdown("  "))

def produce_model_diagnostic(tasks: dict, parameters: dict, plot_path: str):

    display(Markdown("::: {.panel-tabset group='task'}"))
    contrast_names = parameters['contrast_names']
    timepoint_names = parameters['timepoint_names']

    for name, task in tasks.items():

        display(Markdown(f'# {name}'))

        display(Markdown(":::: {.panel-tabset group='contrast'}"))

        for contrast_key, contrast_value in contrast_names[task].items():

            display(Markdown(f'## {contrast_value}'))

            display_collage(task, contrast_key, parameters, plot_path)
        
        display(Markdown("::::"))

    display(Markdown(":::"))


def produce_model_diagnostic_supplement(tasks: dict, parameters: dict, plot_path: str):

    contrast_names = parameters['contrast_names']

    for name, task in tasks.items():

        display(Markdown(f'## {name}'))

        for contrast_key, contrast_value in contrast_names[task].items():

            display(Markdown(f'### {contrast_value}'))

            display_collage(task, contrast_key, parameters, plot_path)

      





def display_behavioral_model(task_name:str, contrast: str, timepoint: str,
                            mappings: dict, plot_path: str):
    fstem = f'{plot_path}{task_name}/'
    
    display(Markdown(f"![]({fstem}behavioral_performance_{timepoint}_{contrast}.png)"))
    display(Markdown("<br>"))


def display_longitudinal_feature_results(task_name, contrast: str, parameters: dict, plot_path: str):
    fstem = f'{plot_path}{task_name}/'

    display(Markdown(f"![]({fstem}long_features_{contrast}.png)"))

def display_longitudinal_diff_results(task_name, contrast: str, parameters: dict, plot_path: str):
    fstem = f'{plot_path}{task_name}/'
    
    display(Markdown("### Neural Signature Difference Scores Over Time"))
    display(Markdown(f"![]({fstem}long_diffcollage_{contrast}.png)"))
    display(Markdown("<br>"))

def display_diff_by_age(task_name, contrast: str, parameters: dict, plot_path: str):
    fstem = f'{plot_path}{task_name}/'

    display(Markdown("### Neural Signature Difference Scores by Age"))
    display(Markdown(f"![]({fstem}scores_age_{contrast}.png){{width=70%}}"))
    display(Markdown("<br>"))


def display_crosstask_correlation(timepoint: str, parameters: dict, plot_path: str):

    fstem = f'{plot_path}general/'

    # display(Markdown("### Cross-Task Difference Score Correlations"))
    display(Markdown(f"![]({fstem}crosstask_{timepoint}_correlation.png)"))
    display(Markdown("<br>"))

def display_structural_correlation(task_name, contrast: str, parameters: dict, plot_path: str):

    fstem = f'{plot_path}{task_name}/'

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

def display_predictive_lm(task_name, contrast: str, parameters: dict, plot_path: str):

    fstem = f'{plot_path}{task_name}/'
    display(Markdown(f"![]({fstem}predictive_lm_{contrast}.png)"))


def produce_timepoint_tab_group(fn, tasks: dict, key: str, parameters: dict, 
                mappings: dict, plot_path):

    display(Markdown("::: {.panel-tabset group='task'}"))
    contrast_names = parameters['contrast_names']
    timepoint_names = parameters['timepoint_names']

    for name, task in tasks.items():

        display(Markdown(f'# {name}'))

        display(Markdown(":::: {.panel-tabset group='contrast'}"))

        # for contrast in task['nsig'].contrasts:
        for contrast_key, contrast_value in contrast_names[task].items():

            display(Markdown(f'## {contrast_value}'))

            display(Markdown("::::: {.panel-tabset group='timepoint'}"))

            # for timepoint in task['nsig'].timepoints:
            for timepoint_key, timepoint_value in timepoint_names.items():

                display(Markdown(f'### {timepoint_value}'))

                fn(task, contrast_key, timepoint_key, mappings, plot_path)
                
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

        # for contrast in task['nsig'].contrasts:
        for contrast_key, contrast_value in contrast_names[task].items():

            display(Markdown(f'## {contrast_value}'))

            fn(task, contrast_key, parameters, plot_path)
            
            display(Markdown(f" "))
        
        display(Markdown("::::"))

    display(Markdown(":::"))

# def produce_tab_group_with_timepoints(fn, tasks: dict, key: str, parameters: dict,
#                                       plot_path):
#     """Like produce_tab_group but adds a timepoint tab level (including Pooled)."""

#     contrast_names = parameters['contrast_names']
#     timepoint_names = parameters['timepoint_names']
#     all_timepoints = parameters['timepoints'] + ['pooled']

#     display(Markdown("::: {.panel-tabset group='task'}"))

#     for name, task in tasks.items():

#         display(Markdown(f'# {name}'))

#         display(Markdown(":::: {.panel-tabset group='contrast'}"))

#         for contrast_key, contrast_value in contrast_names[task].items():

#             display(Markdown(f'## {contrast_value}'))

#             display_collage(task, contrast_key, plot_path)

#             display(Markdown("::::: {.panel-tabset group='timepoint'}"))

#             for tpt in all_timepoints:

#                 display(Markdown(f'### {timepoint_names[tpt]}'))

#                 fn(task, contrast_key, parameters, plot_path, timepoint=tpt)

#                 display(Markdown(' '))

#             display(Markdown(':::::'))

#         display(Markdown('::::'))

#     display(Markdown(':::'))


def produce_timepoint_notask_group(fn, parameters: dict, plot_path):
    timepoint_names = parameters['timepoint_names']

    display(Markdown("::: {.panel-tabset group='timepoint'}"))

    for timepoint in parameters['timepoints']:

        display(Markdown(f'## {timepoint_names[timepoint]}'))

        fn(timepoint, parameters, plot_path)

        display(Markdown(f" "))

    display(Markdown(":::"))
    


filepaths = load_yaml("../../conf/filepaths.yaml")
parameters = load_yaml("../../conf/parameters.yaml")
mappings = load_yaml("../../conf/mappings.yaml")

# # load task objects
# mid = BaseTask.load(filepaths['nsig_model_path'] + 'mid.pkl')
# nback = BaseTask.load(filepaths['nsig_model_path'] + 'nback.pkl')
# sst = BaseTask.load(filepaths['nsig_model_path'] + 'sst.pkl')

plot_path = "../reports/figures/"


# tasks = {
#     'N-Back': {'nsig': nback},
#     'MID': {'nsig': mid},
#     'SST': {'nsig': sst}
# }

tasks = parameters['task_names']