"""Fit behavioral association models for one task (all timepoints). Run from slurm/."""

import argparse

from abcd_tools.utils.config_loader import load_yaml

from brain_signature.model import BaseTask, BehaviorModel
from brain_signature.runtime import resolve_n_jobs


def load_model(task_name: str, filepaths: dict, pool_timepoints: bool = False):
    suffix = "_pooled" if pool_timepoints else ""
    return BaseTask.load(f"{filepaths['nsig_model_path']}{task_name}{suffix}.pkl")


def fit_model(task: BaseTask, filepaths: dict, parameters: dict, n_cores: int = -1) -> None:
    behavior_model = BehaviorModel(task)
    behavior_model._load_data(filepaths, parameters)
    behavior_model.fit_behavioral_models(n_jobs=resolve_n_jobs(n_cores))
    behavior_model.save(filepaths)


def main():
    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")

    parser = argparse.ArgumentParser(description="Fit neural signature behavior associations.")
    parser.add_argument("task_name", choices=["mid", "sst", "nback"])
    parser.add_argument("--n_cores", type=int, default=-1, help="Default: SLURM allocation")
    parser.add_argument(
        "--pool_timepoints",
        action="store_true",
        help="Load pooled neural signature model and relate to final-timepoint behavior",
    )
    args = parser.parse_args()

    model = load_model(args.task_name, filepaths, pool_timepoints=args.pool_timepoints)
    fit_model(model, filepaths=filepaths, parameters=parameters, n_cores=args.n_cores)


if __name__ == "__main__":
    main()
