import argparse
import os

from abcd_tools.utils.config_loader import load_yaml

from brain_signature.model import BaseTask


def fit_model(
    task_name: str,
    timepoints: list,
    contrasts: list,
    filepaths: dict,
    n_cores: int = -1,
    complete_cases: bool = False,
    pool_timepoints: bool = False,
) -> None:

    if n_cores < 0:
        try:
            n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
        except (TypeError, ValueError):
            n_jobs = os.cpu_count()
    else:
        n_jobs = n_cores

    task = BaseTask(
        task_name,
        timepoints=timepoints,
        contrasts=contrasts,
        filepaths=filepaths,
        complete_cases=complete_cases,
        pool_timepoints=pool_timepoints,
    )

    task.fit_all_models(filepaths, n_jobs)
    task.fit_refit_models(n_jobs=n_jobs)
    task.compute_neural_signature()
    if not pool_timepoints:
        task.compute_iccs()
    task.write_neural_signature()

    append = ""
    if complete_cases:
        append += "_complete_cases"
    if pool_timepoints:
        append += "_pooled"

    task.save(filepaths, append=append)


def main():

    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")

    parser = argparse.ArgumentParser(description="Define Neural Signature model.")

    parser.add_argument("task_name", type=str, help="Options: mid, sst, nback")
    parser.add_argument("--timepoints", type=list, default=parameters["timepoints"])
    parser.add_argument("--contrasts", type=list, default=None)
    parser.add_argument("--filepaths", type=dict, default=filepaths)
    parser.add_argument("--n_cores", type=int, default=-1, help="Default: all")
    parser.add_argument("--complete_cases", type=bool, default=False)
    parser.add_argument(
        "--pool_timepoints",
        action="store_true",
        default=False,
        help="Concatenate all timepoints and fit a pooled model",
    )

    args = parser.parse_args()

    if args.contrasts is None:
        contrasts = parameters[f"{args.task_name}_contrasts"]
    else:
        contrasts = args.contrasts

    fit_model(
        args.task_name,
        timepoints=args.timepoints,
        contrasts=contrasts,
        filepaths=args.filepaths,
        n_cores=args.n_cores,
        complete_cases=args.complete_cases,
        pool_timepoints=args.pool_timepoints,
    )


if __name__ == "__main__":
    main()
