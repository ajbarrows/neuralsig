import argparse
import os

from abcd_tools.utils.config_loader import load_yaml

from brain_signature.model import BaseTask, BehaviorModel


def load_model(task_name: str, filepaths: dict, pool_timepoints: bool = False):
    suffix = "_pooled" if pool_timepoints else ""
    return BaseTask.load(f"{filepaths['nsig_model_path']}{task_name}{suffix}.pkl")


def fit_model(
    task: BaseTask,
    filepaths: dict,
    timepoint: str,
    parameters: dict,
    n_cores: int = -1,
    pool_timepoints: bool = False,
) -> None:

    if n_cores < 0:
        try:
            n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
        except (TypeError, ValueError):
            n_jobs = os.cpu_count()
    else:
        n_jobs = n_cores  # noqa: F841 TODO: never passed to fit_behavioral_models()

    behavior_model = BehaviorModel(task)
    behavior_model._load_data(filepaths, parameters)
    behavior_model.fit_behavioral_models()
    behavior_model.save(filepaths)


def main():

    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")

    parser = argparse.ArgumentParser(
        description="Define neural signature behavior association model."
    )

    parser.add_argument("task_name", type=str, help="Options: mid, sst, nback")
    parser.add_argument("--timepoint", type=str, default="all")
    parser.add_argument("--filepaths", type=dict, default=filepaths)
    parser.add_argument("--parameters", type=dict, default=parameters)
    parser.add_argument("--n_cores", type=int, default=-1, help="Default: all")
    parser.add_argument(
        "--pool_timepoints",
        action="store_true",
        default=False,
        help="Load pooled neural signature model and relate to final-timepoint behavior",
    )

    args = parser.parse_args()

    model = load_model(args.task_name, args.filepaths, pool_timepoints=args.pool_timepoints)

    fit_model(
        model,
        filepaths=args.filepaths,
        timepoint=args.timepoint,
        parameters=args.parameters,
        n_cores=args.n_cores,
        pool_timepoints=args.pool_timepoints,
    )


if __name__ == "__main__":
    main()
