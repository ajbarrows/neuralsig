import matplotlib
matplotlib.use('Agg')

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
import pyvista as pv
import yabplot as yab
from abcd_tools.utils.config_loader import load_yaml

from brain_signature.model import BaseTask, BehaviorModel, LongModel
from brain_signature.plot import *
from brain_signature.brain_plots import PolydataPaths

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import copy
import os

pv.OFF_SCREEN = True

BRAIN_PLOT_NAMES = {'neuralsig_features', 'neuralsig_std', 'long_features',
                    'surface_area_correlation', 'cortical_thickness_correlation'}


def save_plot(name: str, task_name: str, contrast: str, timepoint=None,
    fpath=None):
    # fmt = 'png' if name in BRAIN_PLOT_NAMES else 'pdf'
    fmt = 'png'

    if timepoint is not None:
        timepoint = timepoint + '_'
    else:
        timepoint = ''

    fstem = Path(f'{fpath}{task_name}')
    fstem.mkdir(parents=True, exist_ok=True)

    fname = fstem.joinpath(f'{name}_{timepoint}{contrast}.{fmt}')

    kwargs = dict(format=fmt, bbox_inches='tight')
    if fmt == 'png':
        kwargs['dpi'] = 300
    plt.savefig(fname, **kwargs)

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

    # if timepoint != 'pooled':
    #     plot_iccs(view, contrast, parameters)
    #     save_plot("icc", view.task_name, contrast,
    #               timepoint=timepoint, fpath=figure_path)
    #     plt.close()

    if task_data.get('behavior') is not None:
        plot_behavioral_performance(task_data['behavior'], contrast, timepoint, mappings)
        save_plot("behavioral_performance", view.task_name, contrast,
                  timepoint=timepoint, fpath=figure_path)
        plt.close()


def process_single_timepoint_brainmaps(task_name, task_data, contrast,
                                        timepoint, figure_path, parameters,
                                        datapaths, aseg_atlas_path):
    """Generate brain map plot (neuralsig features) for a single timepoint."""
    view = _single_timepoint_view(task_data['nsig'], timepoint)
    plot_neuralsig_features(view, contrast, parameters, datapaths, aseg_atlas_path)
    save_plot("neuralsig_features", view.task_name, contrast,
              timepoint=timepoint, fpath=figure_path)
    plt.close()


def process_task_contrast_brainmaps(task_name, task_data, contrast, figure_path,
                                    parameters, datapaths, aseg_atlas_path):

    plot_neuralsig_features(task_data['nsig'], contrast, parameters,
                             datapaths, aseg_atlas_path)
    save_plot("neuralsig_features", task_data['nsig'].task_name, contrast,
              fpath=figure_path)
    plt.close()

    plot_neuralsig_std(task_data['nsig'], contrast, parameters,
                        datapaths, aseg_atlas_path)
    save_plot("neuralsig_std", task_data['nsig'].task_name, contrast,
              fpath=figure_path)
    plt.close()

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

    # # Long diff collage
    plot_long_diff_collage(task_data['long'], contrast, parameters)
    save_plot("long_diffcollage", task_data['nsig'].task_name, contrast,
                fpath=figure_path)

    plt.close()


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


def process_sensitivity(task_data, figure_path, parameters, mappings,
                        sensitivity_path, timepoint):
    """Sample-size sensitivity plot: subsample-vs-full-sample signature correlation."""
    sensitivity = pd.read_parquet(sensitivity_path)
    sens_plot = compute_sensitivity_correlation(task_data['nsig'], timepoint, sensitivity)

    plot_sensitivity_correlation(sens_plot.query("n<3000"), task_data['nsig'].task_name, parameters, mappings)
    save_plot("sensitivity", task_data['nsig'].task_name, "sample_size",
              timepoint=timepoint, fpath=figure_path)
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
                          datapaths, aseg_atlas_path,
                          pooled_tasks=None, brain_maps=True, n_jobs=None,
                          sensitivity_paths=None, sensitivity_timepoint=None):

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

    # --- Phase 1b: lightweight jobs (sequential — large MID objects OOM parallel workers) ---
    for name, task in tasks.items():
        pooled_task = (pooled_tasks[name] if pooled_tasks and name in pooled_tasks else None)
        pooled_nsig = pooled_task['nsig'] if pooled_task is not None else None

        for contrast in task['nsig'].contrasts:
            if pooled_nsig is not None:
                try:
                    process_combined_collages(name, task, contrast, figure_path, parameters,
                                              pooled_nsig=pooled_nsig)
                    print(f"finished ('process_combined_collages', '{name}', '{contrast}')")
                except Exception as e:
                    print(f"error ('process_combined_collages', '{name}', '{contrast}'): {e}")

            if pooled_task is not None:
                try:
                    process_combined_behavioral(name, task, pooled_task, contrast,
                                                figure_path, mappings, parameters)
                    print(f"finished ('process_combined_behavioral', '{name}', '{contrast}')")
                except Exception as e:
                    print(f"error ('process_combined_behavioral', '{name}', '{contrast}'): {e}")

        for contrast in task['nsig'].contrasts:
            for timepoint in task['nsig'].timepoints:
                try:
                    process_single_timepoint_contrast(name, task, contrast, timepoint,
                                                      figure_path, parameters, mappings)
                    print(f"finished ('process_single_timepoint_contrast', '{name}', '{contrast}')")
                except Exception as e:
                    print(f"error ('process_single_timepoint_contrast', '{name}', '{contrast}'): {e}")

        for contrast in task['nsig'].contrasts:
            try:
                plot_ns_scores_overtime(task['nsig'], contrast, parameters)
                save_plot("ns_scores_overtime", task['nsig'].task_name, contrast,
                          fpath=figure_path)
                plt.close()
                print(f"finished ('ns_scores_overtime', '{name}', '{contrast}')")
            except Exception as e:
                print(f"error ('ns_scores_overtime', '{name}', '{contrast}'): {e}")

    # --- Phase 1c: sample-size sensitivity (lightweight, one plot per task) ---
    if sensitivity_paths is not None:
        for name, task in tasks.items():
            sens_path = sensitivity_paths.get(name)
            if sens_path is None or not Path(sens_path).exists():
                continue
            try:
                process_sensitivity(task, figure_path, parameters, mappings,
                                    sens_path, timepoint=sensitivity_timepoint)
                print(f"finished ('process_sensitivity', '{name}')")
            except Exception as e:
                print(f"error ('process_sensitivity', '{name}'): {e}")

    if pooled_tasks is not None:
        for name, pooled_task in pooled_tasks.items():
            for contrast in pooled_task['nsig'].contrasts:
                try:
                    process_single_timepoint_contrast(name, pooled_task, contrast, 'pooled',
                                                      figure_path, parameters, mappings)
                    print(f"finished ('process_single_timepoint_contrast', '{name}', 'pooled')")
                except Exception as e:
                    print(f"error ('process_single_timepoint_contrast', '{name}', 'pooled'): {e}")

    # --- Phase 2: brain-map jobs (sequential — LongModel LME calls deadlock under parallel BLAS) ---
    if brain_maps:
        for name, task in tasks.items():
            for contrast in task['nsig'].contrasts:
                try:
                    process_task_contrast_brainmaps(name, task, contrast,
                                                    figure_path, parameters,
                                                    datapaths, aseg_atlas_path)
                    print(f"finished brain maps {name} - {contrast}")
                except Exception as e:
                    print(f"error brain maps {name} - {contrast}: {e}")

    # plot_crosstask_correlations(tasks, figure_path)

def run_complete_plots(tasks, figure_path, parameters, datapaths, aseg_atlas_path):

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
            plot_probability_collage(task_data['nsig'], contrast, parameters)
            save_plot("probability_collage", task_data['nsig'].task_name, contrast,
                        fpath=figure_path)
            plt.close()

            plot_neuralsig_features(task_data['nsig'], contrast, parameters,
                                     datapaths, aseg_atlas_path)
            save_plot("neuralsig_features", task_data['nsig'].task_name, contrast,
                        fpath=figure_path)
            plt.close()




if __name__ == "__main__":

    import argparse

    TASK_KEYS = {
        'mid':   'MID',
        'nback': 'N-Back',
        'sst':   'SST',
    }

    # Sensitivity fits (slurm/fit_neuralsig_sensitivity.py) are currently only
    # run at baseline.
    SENSITIVITY_TIMEPOINT = 'baseline_year_1_arm_1'

    parser = argparse.ArgumentParser(description="Produce plots for neural signature models.")
    parser.add_argument(
        "task",
        choices=list(TASK_KEYS.keys()),
        help="Which task to process (mid, nback, sst).",
    )
    parser.add_argument(
        "--no-brain-maps",
        dest="brain_maps",
        action="store_false",
        default=True,
        help="Skip computationally intensive brain map plots.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=None,
        help="Workers for parallel plots. Default: number of CPUs.",
    )
    args = parser.parse_args()
    task_key = args.task
    task_name = TASK_KEYS[task_key]

    sns.set_context("paper")

    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")
    mappings = load_yaml("../conf/mappings.yaml")

    # connectome workbench paths, needed by the yabplot-based brain map plots
    SLURM_DIR = Path(__file__).resolve().parent
    RESOURCES = SLURM_DIR.parent / "notebooks" / "resources"

    WB_COMMAND  = "/gpfs1/sw/rh9/pkgs/hcp-workbench/2.0.1/bin_rh_linux64/wb_command"
    ANNOT_PATH  = str(RESOURCES / "lh.aparc.a2009s.annot")
    LH_SPHERE_FSAVG = str(RESOURCES / "lh.sphere.reg.surf.gii")
    RH_SPHERE_FSAVG = str(RESOURCES / "rh.sphere.reg.surf.gii")
    LH_SPHERE_FSLR  = str(RESOURCES / "fs_LR-deformed_to-fsaverage.L.sphere.32k_fs_LR.surf.gii")
    RH_SPHERE_FSLR  = str(RESOURCES / "fs_LR-deformed_to-fsaverage.R.sphere.32k_fs_LR.surf.gii")
    ASEG_ATLAS      = str(RESOURCES / "aseg_custom" / "aseg")
    LH_SURF, RH_SURF = yab.data.get_surface_paths('midthickness', 'bmesh')

    datapaths = PolydataPaths(
        annot_path=ANNOT_PATH,
        lh_sphere_fsavg=LH_SPHERE_FSAVG,
        rh_sphere_fsavg=RH_SPHERE_FSAVG,
        lh_sphere_fslr=LH_SPHERE_FSLR,
        rh_sphere_fslr=RH_SPHERE_FSLR,
        lh_surf=LH_SURF,
        rh_surf=RH_SURF,
        wb_command=WB_COMMAND,
    )

    nsig    = BaseTask.load(filepaths['nsig_model_path'] + f'{task_key}.pkl')
    behavior = BehaviorModel.load(filepaths['behavioral_model_path'] + f'{task_key}.pkl')
    long    = LongModel.load(filepaths['longitudinal_model_path'] + f'{task_key}.pkl')
    nsig_pooled     = BaseTask.load(filepaths['nsig_model_path'] + f'{task_key}_pooled.pkl')
    behavior_pooled = BehaviorModel.load(filepaths['behavioral_model_path'] + f'{task_key}_pooled.pkl')

    # Restrict plotting to the contrasts defined in parameters['contrast_names'],
    # which may be a subset of what the model was fitted with (e.g. MID has 10, not 37).
    active_contrasts = parameters['contrast_names'][task_key]
    for obj in (nsig, nsig_pooled):
        obj.contrasts = {k: v for k, v in obj.contrasts.items() if k in active_contrasts}

    tasks = {task_name: {'nsig': nsig, 'behavior': behavior, 'long': long}}
    pooled_tasks = {task_name: {'nsig': nsig_pooled, 'behavior': behavior_pooled}}

    sensitivity_paths = {
        task_name: str(Path(filepaths['nsig_model_path']) / "sensitivity"
                       / f"{task_key}_{SENSITIVITY_TIMEPOINT}_sensitivity.parquet")
    }

    run_linear_processing(tasks, filepaths['figure_path'], parameters, mappings,
                          datapaths, ASEG_ATLAS,
                          pooled_tasks=pooled_tasks, brain_maps=args.brain_maps,
                          n_jobs=args.n_jobs,
                          sensitivity_paths=sensitivity_paths,
                          sensitivity_timepoint=SENSITIVITY_TIMEPOINT)

    # load complete cases

    # mid_complete = BaseTask.load(filepaths['nsig_model_path'] + 'mid_complete_cases.pkl')
    # nback_complete = BaseTask.load(filepaths['nsig_model_path'] + 'nback_complete_cases.pkl')
    # sst_complete = BaseTask.load(filepaths['nsig_model_path'] + 'sst_complete_cases.pkl')

    # tasks = {
    #     'N-Back': {'nsig': nback_complete},
    #     'MID': {'nsig': mid_complete},
    #     'SST': {'nsig': sst_complete}
    # }

    # run_complete_plots(tasks, filepaths['complete_case_figure_path'], parameters,
    #                     datapaths, ASEG_ATLAS)





