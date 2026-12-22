"""Regenerate ICC and ROC figures for the complete-cases sensitivity analysis.

Loads the pre-fitted complete-cases models and runs run_complete_plots restricted
to the one focal contrast per task used in the report. Brain maps are skipped.
Also writes each focal contrast's complete-case sample size to complete_case_n.csv in the
figure directory, which quarto_paper/complete_cases.qmd reads for its headings.
"""

import matplotlib

matplotlib.use("Agg")

from abcd_tools.utils.config_loader import load_yaml  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from brain_signature.figure_pipeline import TASK_KEYS, run_complete_plots  # noqa: E402
from brain_signature.model import BaseTask  # noqa: E402
from brain_signature.paper_figures import (  # noqa: E402
    FOCAL_CONTRASTS,
    get_complete_case_subjects,
)


def main():
    sns.set_context("paper")

    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")

    tasks, sample_sizes = {}, []
    for task_key, task_name in TASK_KEYS.items():
        model = BaseTask.load(filepaths["nsig_model_path"] + f"{task_key}_complete_cases.pkl")
        focal = FOCAL_CONTRASTS[task_key]
        model.contrasts = {k: v for k, v in model.contrasts.items() if k == focal}
        tasks[task_name] = {"nsig": model}
        n = len(get_complete_case_subjects(model, focal))
        sample_sizes.append({"task": task_key, "contrast": focal, "n": n})

    figure_path = filepaths["complete_case_figure_path"]
    run_complete_plots(tasks, figure_path, parameters)
    pd.DataFrame(sample_sizes).to_csv(f"{figure_path}complete_case_n.csv", index=False)


if __name__ == "__main__":
    main()
