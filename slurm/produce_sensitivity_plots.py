"""Generate sample-size sensitivity plots for all tasks.

Unlike produce_plots.py, this only needs the fitted BaseTask (nsig) model and
the sensitivity parquet per task — no behavioral/longitudinal/pooled models,
and none of the brain-map plotting machinery (pyvista, connectome workbench).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from abcd_tools.utils.config_loader import load_yaml  # noqa: E402
import seaborn as sns  # noqa: E402

from brain_signature.figure_pipeline import (  # noqa: E402
    SENSITIVITY_TIMEPOINT,
    TASK_KEYS,
    process_sensitivity,
)
from brain_signature.model import BaseTask  # noqa: E402


def main():
    sns.set_context("paper")

    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")
    mappings = load_yaml("../conf/mappings.yaml")

    for task_key in TASK_KEYS:
        sens_path = (
            Path(filepaths["nsig_model_path"])
            / "sensitivity"
            / f"{task_key}_{SENSITIVITY_TIMEPOINT}_sensitivity.parquet"
        )
        if not sens_path.exists():
            print(f"skipping ('{task_key}'): no sensitivity parquet at {sens_path}")
            continue

        try:
            nsig = BaseTask.load(filepaths["nsig_model_path"] + f"{task_key}.pkl")
            active_contrasts = parameters["contrast_names"][task_key]
            nsig.contrasts = {k: v for k, v in nsig.contrasts.items() if k in active_contrasts}

            # Same output name as before: {figure_path}{task}/sensitivity_{tp}_sample_size.png
            process_sensitivity(
                {"nsig": nsig},
                filepaths["figure_path"],
                parameters,
                mappings,
                sens_path,
                timepoint=SENSITIVITY_TIMEPOINT,
            )
            print(f"finished ('{task_key}')")
        except Exception as e:
            print(f"error ('{task_key}'): {e}")


if __name__ == "__main__":
    main()
