import pandas as pd
import numpy as np
from pathlib import Path

import matplotlib.pyplot as plt
from abcd_tools.utils.config_loader import load_yaml

from IPython.display import display, Markdown

from brain_signature.model import BaseTask, BehaviorModel, LongModel
from brain_signature.plot import *


def _img(path: str, attrs: str = "width='100%' height='300px'") -> None:
    """Display an image if the file exists, otherwise show a placeholder note."""
    if Path(path).exists():
        display(Markdown(f"![]({path}){'{' + attrs + '}' if attrs else ''}"))
    else:
        display(Markdown(f"*Figure not yet generated: `{Path(path).name}`*"))


def display_collage(task_name: str, contrast: str, parameters:dict, plot_path: str):
    """Show the combined ROC and probability collage (all timepoints + pooled)."""
    fstem = f'{plot_path}{task_name}/'

    display(Markdown("#### Model Fit"))
    _img(f"{fstem}roc_collage_pooled_{contrast}.png")
    display(Markdown("  "))
    _img(f"{fstem}probability_collage_pooled_{contrast}.png")
    display(Markdown("  "))

    display(Markdown("#### Haufe-Transformed Feature Importance"))
    _img(f"{fstem}neuralsig_features_{contrast}.png")
    display(Markdown("  "))

    display(Markdown("#### Neural Signature Stability Across Folds"))
    _img(f"{fstem}neuralsig_std_{contrast}.png")
    display(Markdown("  "))

    display(Markdown("#### Run1-Run2 Reliability (ICC)"))
    _img(f"{fstem}icc_collage_{contrast}.png", "width='100%' height='500px'")
    display(Markdown("  "))

    display(Markdown("#### Neural Signature Difference Scores Over Time"))
    _img(f"{fstem}long_diffcollage_{contrast}.png", "width='100%' height='500px'")
    display(Markdown("  "))

    display(Markdown("#### Associations with Behavior"))
    _img(f"{fstem}behavioral_performance_combined_{contrast}.png", "width='100%' height='1000px'")
    display(Markdown("  "))


def display_model_diag(task_name: str, contrast: str, timepoint: str = None,
                    parameters: dict = None, plot_path: str = None):

    prefix = f'{timepoint}_' if timepoint else ''
    fstem = f'{plot_path}{task_name}/'

    display(Markdown("#### Haufe-Transformed Feature Importance"))
    _img(f"{fstem}neuralsig_features_{prefix}{contrast}.png")
    display(Markdown("  "))

    if timepoint != 'pooled':
        display(Markdown("#### Run1-Run2 Reliability (ICC)"))
        _img(f"{fstem}icc_{prefix}{contrast}.png", "width=50%")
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
    _img(f"{fstem}behavioral_performance_{timepoint}_{contrast}.png")
    display(Markdown("  "))


def display_longitudinal_feature_results(task_name, contrast: str, parameters: dict, plot_path: str):
    fstem = f'{plot_path}{task_name}/'
    _img(f"{fstem}long_features_{contrast}.png")

def display_longitudinal_diff_results(task_name, contrast: str, parameters: dict, plot_path: str):
    fstem = f'{plot_path}{task_name}/'
    display(Markdown("### Neural Signature Difference Scores Over Time"))
    _img(f"{fstem}long_diffcollage_{contrast}.png")
    display(Markdown("  "))

def display_diff_by_age(task_name, contrast: str, parameters: dict, plot_path: str):
    fstem = f'{plot_path}{task_name}/'
    display(Markdown("### Neural Signature Difference Scores by Age"))
    _img(f"{fstem}scores_age_{contrast}.png", "width=70%")
    display(Markdown("  "))


def display_crosstask_correlation(timepoint: str, parameters: dict, plot_path: str):
    fstem = f'{plot_path}general/'
    _img(f"{fstem}crosstask_{timepoint}_correlation.png")
    display(Markdown("  "))

def display_structural_correlation(task_name, contrast: str, parameters: dict, plot_path: str):
    fstem = f'{plot_path}{task_name}/'
    display(Markdown("### Cortical Thickness"))
    _img(f"{fstem}cortical_thickness_correlation_{contrast}.png")
    display(Markdown("  "))
    display(Markdown("### Surface Area"))
    _img(f"{fstem}surface_area_correlation_{contrast}.png")
    display(Markdown("  "))

def display_predictive_lm(task_name, contrast: str, parameters: dict, plot_path: str):
    fstem = f'{plot_path}{task_name}/'
    _img(f"{fstem}predictive_lm_{contrast}.png")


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

plot_path = "reports/figures/"

tasks = parameters['task_names']


# ---------------------------------------------------------------------------
# Signature weights page
# ---------------------------------------------------------------------------

from brain_signature.paper_figures import build_contrast_names, scale_weight_columns  # noqa: E402

_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def display_signature_weights(task: str, csv_dir: str = "reports/supplement/") -> None:
    """Show one task's pooled-model signature weights, scaled per contrast like the PDF.

    Reads signature_weights_{task}.csv, written by slurm/produce_supplement_tables.py.
    """
    raw = pd.read_csv(f"{csv_dir}signature_weights_{task}.csv")
    contrasts = [c for c in raw.columns if c not in ("Feature", "Structure", "Region")]
    scaled, exponents = scale_weight_columns(raw, contrasts)

    names = build_contrast_names(parameters)
    headers = {
        c: f"{names.get(c, c)} ({c})" + (f" ×10{str(e).translate(_SUPERSCRIPT)}" if e else "")
        for c, e in zip(contrasts, exponents)
    }
    table = scaled.drop(columns="Feature").rename(columns=headers)
    display(
        table.style.hide(axis="index").set_table_attributes(
            'class="table table-sm table-striped table-hover"'
        )
    )

