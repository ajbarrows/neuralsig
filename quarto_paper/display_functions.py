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
    _img(f"{fstem}roc_collage_pooled_{contrast}.pdf")
    display(Markdown("  "))
    _img(f"{fstem}probability_collage_pooled_{contrast}.pdf")
    display(Markdown("  "))

    display(Markdown("#### Haufe-Transformed Feature Importance"))
    _img(f"{fstem}neuralsig_features_{contrast}.png")
    display(Markdown("  "))

    display(Markdown("#### Neural Signature Stability Across Folds"))
    _img(f"{fstem}neuralsig_std_{contrast}.png")
    display(Markdown("  "))

    display(Markdown("#### Run1-Run2 Reliability (ICC)"))
    _img(f"{fstem}icc_collage_{contrast}.pdf", "width='100%' height='500px'")
    display(Markdown("  "))

    display(Markdown("#### Neural Signature Difference Scores Over Time"))
    _img(f"{fstem}long_diffcollage_{contrast}.pdf", "width='100%' height='500px'")
    display(Markdown("  "))

    display(Markdown("#### Neural Signature Feature Weights Over Time"))
    _img(f"{fstem}long_features_{contrast}.png")
    display(Markdown("  "))

    display(Markdown("#### Associations with Behavior"))
    _img(f"{fstem}behavioral_performance_combined_{contrast}.pdf", "width='100%' height='1000px'")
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
        _img(f"{fstem}icc_{prefix}{contrast}.pdf", "width=50%")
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
    _img(f"{fstem}behavioral_performance_{timepoint}_{contrast}.pdf")
    display(Markdown("  "))


def display_longitudinal_feature_results(task_name, contrast: str, parameters: dict, plot_path: str):
    fstem = f'{plot_path}{task_name}/'
    _img(f"{fstem}long_features_{contrast}.png")

def display_longitudinal_diff_results(task_name, contrast: str, parameters: dict, plot_path: str):
    fstem = f'{plot_path}{task_name}/'
    display(Markdown("### Neural Signature Difference Scores Over Time"))
    _img(f"{fstem}long_diffcollage_{contrast}.pdf")
    display(Markdown("  "))

def display_diff_by_age(task_name, contrast: str, parameters: dict, plot_path: str):
    fstem = f'{plot_path}{task_name}/'
    display(Markdown("### Neural Signature Difference Scores by Age"))
    _img(f"{fstem}scores_age_{contrast}.pdf", "width=70%")
    display(Markdown("  "))


def display_crosstask_correlation(timepoint: str, parameters: dict, plot_path: str):
    fstem = f'{plot_path}general/'
    _img(f"{fstem}crosstask_{timepoint}_correlation.pdf")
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
    _img(f"{fstem}predictive_lm_{contrast}.pdf")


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
    


from brain_signature.paper_figures import (
    build_contrast_names,
    prepare_performance_summary,
    get_behavior_summary,
    reshape_behavioral_summary,
    format_logistic_table,
    GROUPINGS_MAP,
)

filepaths = load_yaml("../conf/filepaths.yaml")
parameters = load_yaml("../conf/parameters.yaml")
mappings = load_yaml("../conf/mappings.yaml")

# # load task objects
# mid = BaseTask.load(filepaths['nsig_model_path'] + 'mid.pkl')
# nback = BaseTask.load(filepaths['nsig_model_path'] + 'nback.pkl')
# sst = BaseTask.load(filepaths['nsig_model_path'] + 'sst.pkl')

plot_path = "reports/figures/"


# tasks = {
#     'N-Back': {'nsig': nback},
#     'MID': {'nsig': mid},
#     'SST': {'nsig': sst}
# }

tasks = parameters['task_names']


# ---------------------------------------------------------------------------
# Paper tables
# ---------------------------------------------------------------------------

_TIMEPOINT_LABELS = {
    "baseline_year_1_arm_1":       "Baseline",
    "2_year_follow_up_y_arm_1":    "Year 2",
    "4_year_follow_up_y_arm_1":    "Year 4",
    "6_year_follow_up_y_arm_1":    "Year 6",
}
_COL_ORDER = ["Baseline", "Year 2", "Year 4", "Year 6", "Pooled"]
_COL_MAP   = {**_TIMEPOINT_LABELS, "pooled": "Pooled"}


def _load_paper_models():
    """Load all model objects needed for the paper tables."""
    nsig = {
        task: BaseTask.load("../models/neuralsig/" + f"{task}.pkl")
        for task in ["nback", "sst", "mid"]
    }
    nsig_pooled = {
        task: BaseTask.load("../models/neuralsig/" + f"{task}_pooled.pkl")
        for task in ["nback", "sst", "mid"]
    }
    behavioral = {
        task: BehaviorModel.load("../models/behavioral/" + f"{task}.pkl")
        for task in ["nback", "sst", "mid"]
    }
    return nsig, nsig_pooled, behavioral


def _wave_stats(task, timepoint):
    c0 = list(task.contrasts.keys())[0]
    subs = (
        task.data[timepoint][c0]["dataset"][["sex", "age"]]
        .reset_index()
        .drop_duplicates(subset=["src_subject_id", "eventname"])
        .dropna(subset=["sex", "age"])
    )
    n = len(subs)
    n_female = (subs["sex"].astype(str) == "2").sum()
    return n, subs["age"].mean(), subs["age"].std(), int(n_female), 100 * n_female / n


def _stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return ""


def make_table1(nsig: dict) -> pd.DataFrame:
    """Sample sizes per timepoint, unique per task, and overall unique."""
    task_display = {"nback": "N-Back", "sst": "SST", "mid": "MID"}
    rows = []
    for tp_key, tp_label in _TIMEPOINT_LABELS.items():
        stats = {name: _wave_stats(task, tp_key) for name, task in nsig.items()}
        ages = [s[1] for s in stats.values()]
        sds  = [s[2] for s in stats.values()]
        pcts = [s[4] for s in stats.values()]
        age_str = (
            f"{np.mean(ages):.2f} ± {np.mean(sds):.2f}"
            if max(ages) - min(ages) < 0.02
            else f"{min(ages):.2f}–{max(ages):.2f} ± {np.mean(sds):.2f}"
        )
        rows.append({
            "Timepoint":  tp_label,
            "N-Back N":   f"{stats['nback'][0]:,}",
            "SST N":      f"{stats['sst'][0]:,}",
            "MID N":      f"{stats['mid'][0]:,}",
            "Age (M±SD)": age_str,
            "Female (%)": f"{min(pcts):.1f}–{max(pcts):.1f}%",
        })

    unique_per_task = {}
    for name, task in nsig.items():
        c0 = list(task.contrasts.keys())[0]
        subs = set()
        for tp in task.timepoints:
            subs.update(task.data[tp][c0]["dataset"].reset_index()["src_subject_id"].unique())
        unique_per_task[name] = subs

    overall = set.union(*unique_per_task.values())
    rows.append({
        "Timepoint":  "Total unique",
        "N-Back N":   f"{len(unique_per_task['nback']):,}",
        "SST N":      f"{len(unique_per_task['sst']):,}",
        "MID N":      f"{len(unique_per_task['mid']):,}",
        "Age (M±SD)": "", "Female (%)": "",
    })
    rows.append({
        "Timepoint":  "Overall unique",
        "N-Back N":   f"{len(overall):,}",
        "SST N": "", "MID N": "", "Age (M±SD)": "", "Female (%)": "",
    })
    return pd.DataFrame(rows).set_index("Timepoint")


def make_table2(summary: pd.DataFrame, task_name: str) -> pd.DataFrame:
    """AUC ± SD, pivoted by contrast × timepoint."""
    pooled_order = (
        summary
        .query("task == @task_name and scope == 'both' and timepoint == 'pooled'")
        .set_index("contrast")["mean_scores_roc_auc"]
        .sort_values(ascending=False)
        .index
    )
    return (
        summary
        .query("task == @task_name and scope == 'both'")
        .assign(col=lambda x: x["timepoint"].map(_COL_MAP))
        .assign(cell=lambda x:
            x["mean_scores_roc_auc"].map("{:.3f}".format)
            + " ± "
            + x["std_scores_roc_auc"].map("{:.3f}".format)
        )
        .pivot(index="contrast", columns="col", values="cell")
        [_COL_ORDER]
        .reindex(pooled_order)
    )


def make_table3(task, pooled_task, summary: pd.DataFrame,
                contrast_names: dict) -> pd.DataFrame:
    """NS run1–run2 ICC [95% CI], pivoted by contrast × timepoint."""
    pooled_order = (
        summary
        .query("task == @task.task_name and scope == 'both' and timepoint == 'pooled'")
        .set_index("contrast")["mean_scores_roc_auc"]
        .sort_values(ascending=False)
        .index
    )
    return (
        pd.concat([task.icc["ns_iccs"], pooled_task.icc["ns_iccs"]])
        .assign(col=lambda x: x["timepoint"].map(_COL_MAP))
        .assign(cell=lambda x:
            x["icc"].map("{:.2f}".format)
            + " ["
            + x["lower"].map("{:.2f}".format)
            + ", "
            + x["upper"].map("{:.2f}".format)
            + "]"
        )
        .replace(contrast_names)
        .pivot(index="contrast", columns="col", values="cell")
        [_COL_ORDER]
        .reindex(pooled_order)
    )


def make_table4(behavior_summary: pd.DataFrame) -> pd.DataFrame:
    """Behavioral associations (β + stars), grouped by domain."""
    ns = (
        behavior_summary
        .query("scope == 'nsig_diff'")
        .assign(cell=lambda x:
            x["coef"].map("{:+.3f}".format) + x["pvalue"].apply(_stars)
        )
        .pivot(index="dep_var", columns="task_name", values="cell")
        [["nback", "sst", "mid"]]
        .rename(columns={"nback": "N-Back (β)", "sst": "SST (β)", "mid": "MID (β)"})
    )
    grouping = (
        behavior_summary
        .query("scope == 'nsig_diff'")
        [["dep_var", "grouping"]]
        .drop_duplicates()
        .set_index("dep_var")["grouping"]
    )
    return ns.assign(Domain=grouping).set_index("Domain", append=True).swaplevel()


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
        .query("timepoint == @BASELINE and grouping != 'performance'")
        .dropna(subset=["grouping"])
        .replace(mappings["phenotype_maps"])
        .replace(GROUPINGS_MAP)
    )
    behavior_summary = _full_behavior.query("grouping != 'KSADS'")
    ksads_summary    = _full_behavior.query("grouping == 'KSADS'")

    # Table 1
    display(Markdown("## Table 1 – Sample Sizes"))
    display(make_table1(nsig))

    # Table 2
    display(Markdown("## Table 2 – Classifier Performance (AUC ± SD)"))
    for label, task_name in [("N-Back", "nback"), ("SST", "sst"), ("MID", "mid")]:
        display(Markdown(f"### {label}"))
        display(make_table2(summary, task_name))

    # Table 3
    display(Markdown("## Table 3 – Neural Signature ICC (95% CI)"))
    for label, task_name in [("N-Back", "nback"), ("SST", "sst"), ("MID", "mid")]:
        display(Markdown(f"### {label}"))
        display(make_table3(
            nsig[task_name], nsig_pooled[task_name],
            summary, contrast_names,
        ))

    # Table 4
    display(Markdown(
        "## Table 4 – Behavioral Associations at Baseline\n\n"
        "*Focal contrasts: N-Back 2-back vs. 0-back, SST Incorrect Stop vs. Correct Go, "
        "MID Reward Ant. vs. Neutral. "
        "Mixed effects linear models; site, age, sex as covariates. "
        "\\*p<0.05; \\*\\*p<0.01; \\*\\*\\*p<0.001.*"
    ))
    display(make_table4(behavior_summary))

    # Table 5
    display(Markdown("## Table 5 – KSADS Anhedonia Logistic Regression"))
    display(format_logistic_table(ksads_summary).replace(contrast_names))