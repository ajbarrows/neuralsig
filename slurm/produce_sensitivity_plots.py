"""Generate sample-size sensitivity plots for all tasks.

Unlike produce_plots.py, this only needs the fitted BaseTask (nsig) model and
the sensitivity parquet per task — no behavioral/longitudinal/pooled models,
and none of the brain-map plotting machinery (pyvista, connectome workbench).
"""
import matplotlib
matplotlib.use('Agg')

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from abcd_tools.utils.config_loader import load_yaml

from brain_signature.model import BaseTask
from brain_signature.plot import compute_sensitivity_correlation, plot_sensitivity_correlation

from pathlib import Path

TASK_KEYS = ['mid', 'nback', 'sst']

# Sensitivity fits (fit_neuralsig_sensitivity.py) are currently only run at baseline.
SENSITIVITY_TIMEPOINT = 'baseline_year_1_arm_1'


def save_plot(task_name: str, timepoint: str, fpath: str):
    fstem = Path(f'{fpath}{task_name}')
    fstem.mkdir(parents=True, exist_ok=True)
    fname = fstem.joinpath(f'sensitivity_{timepoint}_sample_size.png')
    plt.savefig(fname, format='png', dpi=300, bbox_inches='tight')


if __name__ == "__main__":

    sns.set_context("paper")

    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")
    mappings = load_yaml("../conf/mappings.yaml")

    for task_key in TASK_KEYS:
        sens_path = (Path(filepaths['nsig_model_path']) / "sensitivity"
                     / f"{task_key}_{SENSITIVITY_TIMEPOINT}_sensitivity.parquet")
        if not sens_path.exists():
            print(f"skipping ('{task_key}'): no sensitivity parquet at {sens_path}")
            continue

        try:
            nsig = BaseTask.load(filepaths['nsig_model_path'] + f'{task_key}.pkl')

            active_contrasts = parameters['contrast_names'][task_key]
            nsig.contrasts = {k: v for k, v in nsig.contrasts.items() if k in active_contrasts}

            sensitivity = pd.read_parquet(sens_path)
            sens_plot = compute_sensitivity_correlation(nsig, SENSITIVITY_TIMEPOINT, sensitivity)

            plot_sensitivity_correlation(sens_plot.query("n<3000"), task_key, parameters, mappings)
            save_plot(task_key, SENSITIVITY_TIMEPOINT, filepaths['figure_path'])
            plt.close()

            print(f"finished ('{task_key}')")
        except Exception as e:
            print(f"error ('{task_key}'): {e}")
