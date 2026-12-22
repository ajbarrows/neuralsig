"""Produce per-task neural signature figures. Run from slurm/: python produce_plots.py {task}"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from abcd_tools.utils.config_loader import load_yaml  # noqa: E402
import pyvista as pv  # noqa: E402
import seaborn as sns  # noqa: E402

from brain_signature.brain_plots import load_polydata_paths  # noqa: E402
from brain_signature.figure_pipeline import (  # noqa: E402
    SENSITIVITY_TIMEPOINT,
    TASK_KEYS,
    run_linear_processing,
)
from brain_signature.model import BaseTask, BehaviorModel, LongModel  # noqa: E402

pv.OFF_SCREEN = True


def main():
    parser = argparse.ArgumentParser(description="Produce plots for neural signature models.")
    parser.add_argument("task", choices=list(TASK_KEYS), help="Which task to process.")
    parser.add_argument(
        "--no-brain-maps",
        dest="brain_maps",
        action="store_false",
        default=True,
        help="Skip computationally intensive brain map plots.",
    )
    parser.add_argument(
        "--n-jobs", type=int, default=None, help="Workers for parallel plots (currently unused)."
    )
    args = parser.parse_args()
    task_key = args.task
    task_name = TASK_KEYS[task_key]

    sns.set_context("paper")

    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")
    mappings = load_yaml("../conf/mappings.yaml")

    # brain maps need Workbench (module load apptainer hcp-workbench); skip when not drawing them
    datapaths, aseg_atlas = load_polydata_paths(filepaths) if args.brain_maps else (None, None)

    nsig_path = filepaths["nsig_model_path"]
    behavior_path = filepaths["behavioral_model_path"]
    nsig = BaseTask.load(nsig_path + f"{task_key}.pkl")
    behavior = BehaviorModel.load(behavior_path + f"{task_key}.pkl")
    long = LongModel.load(filepaths["longitudinal_model_path"] + f"{task_key}.pkl")
    nsig_pooled = BaseTask.load(nsig_path + f"{task_key}_pooled.pkl")
    behavior_pooled = BehaviorModel.load(behavior_path + f"{task_key}_pooled.pkl")

    # Restrict plotting to the contrasts defined in parameters['contrast_names'],
    # which may be a subset of what the model was fitted with (e.g. MID has 10, not 37).
    active_contrasts = parameters["contrast_names"][task_key]
    for obj in (nsig, nsig_pooled):
        obj.contrasts = {k: v for k, v in obj.contrasts.items() if k in active_contrasts}

    tasks = {task_name: {"nsig": nsig, "behavior": behavior, "long": long}}
    pooled_tasks = {task_name: {"nsig": nsig_pooled, "behavior": behavior_pooled}}

    sensitivity_paths = {
        task_name: str(
            Path(nsig_path)
            / "sensitivity"
            / f"{task_key}_{SENSITIVITY_TIMEPOINT}_sensitivity.parquet"
        )
    }

    run_linear_processing(
        tasks,
        filepaths["figure_path"],
        parameters,
        mappings,
        datapaths,
        aseg_atlas,
        pooled_tasks=pooled_tasks,
        brain_maps=args.brain_maps,
        n_jobs=args.n_jobs,
        sensitivity_paths=sensitivity_paths,
        sensitivity_timepoint=SENSITIVITY_TIMEPOINT,
    )


if __name__ == "__main__":
    main()
