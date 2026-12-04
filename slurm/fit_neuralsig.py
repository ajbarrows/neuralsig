"""Fit neural signature models for one task. Run from slurm/.

python fit_neuralsig.py mid                     # per-timepoint models
python fit_neuralsig.py --pool_timepoints mid   # all timepoints pooled
python fit_neuralsig.py --complete_cases mid    # complete-case sensitivity
python fit_neuralsig.py --timepoints baseline_year_1_arm_1 --contrasts ra-na mid
python fit_neuralsig.py --from_saved mid        # reuse saved CV fits (see below)

--from_saved loads the saved model instead of re-running cross-validation, adds any missing
refits (e.g. run1/run2), then recomputes signatures, scores, ICCs and exports as usual.
"""

import argparse

from abcd_tools.utils.config_loader import load_yaml

from brain_signature.model import BaseTask
from brain_signature.runtime import resolve_n_jobs


def fit_model(
    task_name: str,
    timepoints: list,
    contrasts: list,
    filepaths: dict,
    n_cores: int = -1,
    complete_cases: bool = False,
    pool_timepoints: bool = False,
    from_saved: bool = False,
) -> None:
    n_jobs = resolve_n_jobs(n_cores)

    append = ""
    if complete_cases:
        append += "_complete_cases"
    if pool_timepoints:
        append += "_pooled"

    if from_saved:
        task = BaseTask.load(f"{filepaths['nsig_model_path']}{task_name}{append}.pkl")
    else:
        task = BaseTask(
            task_name,
            timepoints=timepoints,
            contrasts=contrasts,
            filepaths=filepaths,
            complete_cases=complete_cases,
            pool_timepoints=pool_timepoints,
        )
        task.fit_all_models(filepaths, n_jobs)

    task.fit_refit_models(n_jobs=n_jobs)  # only refits not already present
    task.compute_neural_signature()
    if not pool_timepoints:
        task.compute_iccs()
    task.write_neural_signature()

    task.save(filepaths, append=append)


def select_contrasts(task_name: str, requested: list | None, parameters: dict) -> list:
    """Contrast pairs from parameters.yaml, optionally limited to names like 'ra-na'."""
    defined = parameters[f"{task_name}_contrasts"]
    if not requested:
        return defined
    by_name = {f"{c1}-{c0}": [c1, c0] for c1, c0 in defined}
    unknown = sorted(set(requested) - set(by_name))
    if unknown:
        raise SystemExit(f"Unknown {task_name} contrasts {unknown}; defined: {sorted(by_name)}")
    return [by_name[name] for name in requested]


def main():
    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")

    parser = argparse.ArgumentParser(description="Fit neural signature models.")
    parser.add_argument("task_name", choices=["mid", "sst", "nback"])
    parser.add_argument(
        "--timepoints",
        nargs="+",
        default=parameters["timepoints"],
        help="Default: all timepoints in parameters.yaml",
    )
    parser.add_argument(
        "--contrasts",
        nargs="+",
        default=None,
        help="Contrast names, e.g. ra-na. Default: all in parameters.yaml",
    )
    parser.add_argument("--n_cores", type=int, default=-1, help="Default: SLURM allocation")
    parser.add_argument(
        "--complete_cases",
        action="store_true",
        help="Only participants with data at every timepoint",
    )
    parser.add_argument(
        "--pool_timepoints",
        action="store_true",
        help="Concatenate all timepoints and fit a pooled model",
    )
    parser.add_argument(
        "--from_saved",
        action="store_true",
        help="Reuse the saved model's CV fits; --timepoints/--contrasts are then ignored",
    )
    args = parser.parse_args()

    fit_model(
        args.task_name,
        timepoints=args.timepoints,
        contrasts=select_contrasts(args.task_name, args.contrasts, parameters),
        filepaths=filepaths,
        n_cores=args.n_cores,
        complete_cases=args.complete_cases,
        pool_timepoints=args.pool_timepoints,
        from_saved=args.from_saved,
    )


if __name__ == "__main__":
    main()
