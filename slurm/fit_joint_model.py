import argparse
from pathlib import Path
import pickle

from abcd_tools.utils.config_loader import load_yaml

from brain_signature.joint_model import fit_task
from brain_signature.runtime import resolve_n_jobs


def main():
    filepaths = load_yaml("../conf/filepaths.yaml")

    parser = argparse.ArgumentParser(
        description="Fit joint neural signature / behavior growth model."
    )
    parser.add_argument("task_name", type=str, help="mid, sst, or nback")
    parser.add_argument(
        "--n_cores",
        type=int,
        default=-1,
        help="Parallel workers for contrast-level fitting (default: SLURM allocation)",
    )
    args = parser.parse_args()
    n_jobs = resolve_n_jobs(args.n_cores)

    print(f"Task: {args.task_name}  |  n_jobs: {n_jobs}")

    output = fit_task(args.task_name, filepaths, n_jobs=n_jobs)

    save_dir = Path(filepaths["joint_model_path"])
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{args.task_name}.pkl"

    with open(save_path, "wb") as f:
        pickle.dump(output, f)

    print(f"\nSaved to {save_path}")
    print(output["summary"].to_string())


if __name__ == "__main__":
    main()
