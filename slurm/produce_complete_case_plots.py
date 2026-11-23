"""Regenerate ICC and ROC figures for the complete-cases sensitivity analysis.

Loads the pre-fitted complete-cases models and runs run_complete_plots restricted
to the one focal contrast per task used in the report. Brain maps are skipped.
"""

import matplotlib

matplotlib.use("Agg")

from abcd_tools.utils.config_loader import load_yaml  # noqa: E402
import seaborn as sns  # noqa: E402

from brain_signature.figure_pipeline import TASK_KEYS, run_complete_plots  # noqa: E402
from brain_signature.model import BaseTask  # noqa: E402

FOCAL_CONTRASTS = {
    "mid": "ra-na",
    "nback": "2b-0b",
    "sst": "cs-cg",
}


def main():
    sns.set_context("paper")

    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")

    tasks = {}
    for task_key, task_name in TASK_KEYS.items():
        model = BaseTask.load(filepaths["nsig_model_path"] + f"{task_key}_complete_cases.pkl")
        focal = FOCAL_CONTRASTS[task_key]
        model.contrasts = {k: v for k, v in model.contrasts.items() if k == focal}
        tasks[task_name] = {"nsig": model}

    run_complete_plots(tasks, filepaths["complete_case_figure_path"], parameters)


if __name__ == "__main__":
    main()
