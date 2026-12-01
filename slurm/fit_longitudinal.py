"""Fit longitudinal models for one task. Run from slurm/."""

import argparse

from abcd_tools.utils.config_loader import load_yaml

from brain_signature.model import BaseTask, LongModel


def main():
    filepaths = load_yaml("../conf/filepaths.yaml")

    parser = argparse.ArgumentParser(description="Fit neural signature longitudinal models.")
    parser.add_argument("task_name", choices=["mid", "sst", "nback"])
    args = parser.parse_args()

    task = BaseTask.load(f"{filepaths['nsig_model_path']}{args.task_name}.pkl")
    long_model = LongModel(task, filepaths)
    long_model.fit_all_models()
    long_model.save(filepaths)


if __name__ == "__main__":
    main()
