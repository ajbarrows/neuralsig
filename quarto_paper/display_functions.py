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
    


from brain_signature.paper_figures import (
    GROUPINGS_MAP,
    TASK_NAME_MAP,
    build_contrast_names,
    compute_sample_size_table,
    format_logistic_table,
    get_behavior_summary,
    latex_table,
    make_auc_table,
    make_behavioral_table,
    make_icc_table,
    prepare_performance_summary,
    reshape_behavioral_summary,
)

filepaths = load_yaml("../conf/filepaths.yaml")
parameters = load_yaml("../conf/parameters.yaml")
mappings = load_yaml("../conf/mappings.yaml")

plot_path = "reports/figures/"

tasks = parameters['task_names']


# ---------------------------------------------------------------------------
# Paper tables (PDF supplement)
# ---------------------------------------------------------------------------
# Tables are built by the same functions as slurm/produce_paper_figures.py, so the
# supplement and the manuscript tables cannot drift apart, and rendered with
# latex_table() so they always fit the page width.

TASK_ORDER = ["nback", "sst", "mid"]


def _load_paper_models():
    """Load all model objects needed for the paper tables."""
    nsig_path = filepaths["nsig_model_path"]
    nsig = {task: BaseTask.load(f"{nsig_path}{task}.pkl") for task in TASK_ORDER}
    nsig_pooled = {task: BaseTask.load(f"{nsig_path}{task}_pooled.pkl") for task in TASK_ORDER}
    behavioral = {
        task: BehaviorModel.load(f"{filepaths['behavioral_model_path']}{task}.pkl")
        for task in TASK_ORDER
    }
    return nsig, nsig_pooled, behavioral


def _show_table(df: pd.DataFrame, **kwargs) -> None:
    """Emit a table as raw LaTeX (PDF output only)."""
    display(Markdown("```{=latex}\n" + latex_table(df, **kwargs) + "\n```"))


def produce_paper_tables():
    """Load models and display all paper tables for the supplement."""
    nsig, nsig_pooled, behavioral = _load_paper_models()

    contrast_names = build_contrast_names(parameters)
    CONTRASTS_INCLUDE = ["2b-0b", "is-cg", "ra-na"]
    BASELINE = "baseline_year_1_arm_1"

    summary = prepare_performance_summary(
        *nsig.values(), *nsig_pooled.values(),
        contrast_names=contrast_names,
    )

    _full_behavior = (
        get_behavior_summary(*behavioral.values())
        .query("contrast in @CONTRASTS_INCLUDE")
        .pipe(reshape_behavioral_summary, mappings)
        .query("timepoint == @BASELINE")
        .dropna(subset=["grouping"])
        .replace(mappings["phenotype_maps"])
        .replace(GROUPINGS_MAP)
    )
    behavior_summary = _full_behavior.query("grouping != 'KSADS'")
    ksads_summary    = _full_behavior.query("grouping == 'KSADS'")

    # Table 1
    display(Markdown("## Table 1 – Sample Sizes"))
    task_objects = {TASK_NAME_MAP[t]: nsig[t] for t in TASK_ORDER}
    _show_table(compute_sample_size_table(task_objects))

    # Table 2
    display(Markdown("## Table 2 – Classifier Performance (AUC ± SD)"))
    for task_name in TASK_ORDER:
        display(Markdown(f"### {TASK_NAME_MAP[task_name]}"))
        _show_table(make_auc_table(summary, task_name), rename={"contrast": "Contrast"})

    # Table 3
    display(Markdown("## Table 3 – Neural Signature ICC (95% CI)"))
    for task_name in TASK_ORDER:
        display(Markdown(f"### {TASK_NAME_MAP[task_name]}"))
        _show_table(
            make_icc_table(nsig[task_name], nsig_pooled[task_name], summary, contrast_names),
            rename={"contrast": "Contrast"},
        )

    # Table 4
    display(Markdown(
        "## Table 4 – Behavioral Associations at Baseline\n\n"
        "*Focal contrasts: EN-Back 2-back vs. 0-back, SST Incorrect Stop vs. Correct Go, "
        "MID Reward Ant. vs. Neutral. "
        "Mixed effects linear models; site, age, sex as covariates. "
        "\\*p<0.05; \\*\\*p<0.01; \\*\\*\\*p<0.001.*"
    ))
    _show_table(make_behavioral_table(behavior_summary), rename={"dep_var": "Measure"})

    # Table 5
    display(Markdown("## Table 5 – KSADS Anhedonia Logistic Regression"))
    _show_table(
        format_logistic_table(ksads_summary).replace(contrast_names),
        label_cols=["Task", "Contrast", "Outcome"],
        rename={"p_fdr": "p (FDR)"},
        pvalue_cols=("p", "p_fdr"),
    )
