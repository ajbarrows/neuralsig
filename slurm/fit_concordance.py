"""Fit the within-between model of task performance vs. signature scores for one task.

For the focal contrast and performance measure in ``parameters['concordance_config']``,
fit ``brain_signature.concordance.fit_within_between`` on every participant-visit and
pickle the estimates to ``filepaths['concordance_model_path']{task}.pkl``, for
``produce_paper_figures.py`` and ``produce_results_summary.py``.

Usage:
    uv run python fit_concordance.py {mid|sst|nback}
"""

import argparse
from pathlib import Path
import pickle

from abcd_tools.utils.config_loader import load_yaml

from brain_signature.concordance import compute_concordance_data
from brain_signature.model import BaseTask


def main():
    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")

    parser = argparse.ArgumentParser(
        description="Fit the performance vs. signature-score model for one task."
    )
    parser.add_argument("task_name", type=str, help="Options: mid, sst, nback")
    args = parser.parse_args()

    cfg = parameters["concordance_config"][args.task_name]
    task = BaseTask.load(f"{filepaths['nsig_model_path']}{args.task_name}.pkl")
    data = compute_concordance_data(
        task=task,
        contrast=cfg["contrast"],
        phenotype=cfg["phenotype"],
        higher_is_better=cfg["higher_is_better"],
        parameters=parameters,
        filepaths=filepaths,
    )
    print(f"model: {data['formula']}")
    print(f"converged: {data['converged']}")

    out_dir = Path(filepaths["concordance_model_path"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.task_name}.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(data, f)
    print(f"Saved concordance model -> {out_path}")


if __name__ == "__main__":
    main()
