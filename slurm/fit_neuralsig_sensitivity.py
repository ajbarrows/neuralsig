import argparse
import os
from pathlib import Path
import zlib

from abcd_tools.utils.config_loader import load_yaml
from joblib import Parallel, delayed
import numpy as np
import pandas as pd

from brain_signature.model import (
    BaseTask,
    split_fingerprint,
    subsample_participants,
    train_participants,
)


def derive_seed(contrast: str, n: int, repeat: int) -> int:
    """Deterministic, reproducible seed for a given (contrast, n, repeat) draw.

    Uses crc32 rather than hash(), which is salted per process for strings.
    """
    return zlib.crc32(f"{contrast}|{n}|{repeat}".encode()) % (2**31)


def sample_sizes_for(full_n: int, n_sizes: int, min_n: int) -> list:
    sizes = np.geomspace(min_n, full_n, num=n_sizes).round().astype(int)
    return sorted(set(sizes.tolist()) | {full_n})


def run_sensitivity(
    task_name: str,
    filepaths: dict,
    parameters: dict,
    n_sizes: int = 10,
    n_repeats: int = 5,
    min_n: int = 100,
    timepoint: str = None,
    n_jobs: int = 8,
) -> pd.DataFrame:

    timepoint = timepoint or parameters["timepoints"][0]
    contrasts = parameters[f"{task_name}_contrasts"]

    task = BaseTask(task_name, timepoints=[timepoint], contrasts=contrasts, filepaths=filepaths)

    records = []
    for contrast_key, tag in task.contrasts.items():
        dataset, _ = task.data[timepoint][contrast_key].values()
        # Subsample from the training split only, like the refit signature these are
        # compared against; the largest subsample is the full training split.
        full_n = len(train_participants(dataset))
        fingerprint = split_fingerprint(dataset)
        sizes = sample_sizes_for(full_n, n_sizes, min_n)

        condition_1 = f"{task_name}_{tag[0]}"
        condition_0 = f"{task_name}_{tag[1]}"

        def _fit_one(n, repeat):
            rs = derive_seed(contrast_key, n, repeat)
            sub_ds = subsample_participants(dataset, n, random_state=rs, pool="train")
            estimator, X = task.fit_single_model(
                timepoint, contrast_key, dataset=sub_ds, scope="both", random_state=rs
            )
            haufe = task.get_haufe_features_single_fit(estimator, X, condition_1, condition_0)
            return pd.DataFrame(
                {
                    "task": task_name,
                    "timepoint": timepoint,
                    "contrast": contrast_key,
                    "n": n,
                    "repeat": repeat,
                    "feature": haufe.index,
                    "haufe_value": haufe.values,
                    "split_fingerprint": fingerprint,
                }
            )

        jobs = [(n, r) for n in sizes for r in range(n_repeats)]
        print(
            f"Fitting {task_name}/{timepoint}/{contrast_key}: "
            f"{len(sizes)} sizes x {n_repeats} repeats = {len(jobs)} fits "
            f"(training N = {full_n})"
        )

        results = Parallel(n_jobs=n_jobs)(delayed(_fit_one)(n, r) for n, r in jobs)
        records.extend(results)

    return pd.concat(records, ignore_index=True)


def main():

    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")

    parser = argparse.ArgumentParser(
        description="Sample-size sensitivity analysis for neural signature feature "
        "stability: fit single hyperparameter-tuned models (no outer CV) "
        "across increasing random subsamples of participants."
    )

    parser.add_argument("task_name", type=str, help="Options: mid, sst, nback")
    parser.add_argument(
        "--timepoint",
        type=str,
        default=None,
        help="Default: first entry in parameters['timepoints'] (baseline)",
    )
    parser.add_argument("--n_sizes", type=int, default=100)
    parser.add_argument("--n_repeats", type=int, default=5)
    parser.add_argument("--min_n", type=int, default=25)
    parser.add_argument("--n_cores", type=int, default=-1, help="Default: all")

    args = parser.parse_args()

    if args.n_cores < 0:
        try:
            n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
        except (TypeError, ValueError):
            n_jobs = os.cpu_count()
    else:
        n_jobs = args.n_cores

    out = run_sensitivity(
        args.task_name,
        filepaths,
        parameters,
        n_sizes=args.n_sizes,
        n_repeats=args.n_repeats,
        min_n=args.min_n,
        timepoint=args.timepoint,
        n_jobs=n_jobs,
    )

    timepoint = args.timepoint or parameters["timepoints"][0]
    out_path = (
        Path(filepaths["nsig_model_path"])
        / "sensitivity"
        / f"{args.task_name}_{timepoint}_sensitivity.parquet"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path)
    print(f"Saved sensitivity results to {out_path}")


if __name__ == "__main__":
    main()
