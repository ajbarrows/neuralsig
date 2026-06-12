"""Regenerate ICC and ROC figures for the complete-cases sensitivity analysis.

Loads the pre-fitted complete-cases models and runs run_complete_plots restricted
to the one focal contrast per task used in the report.
"""

import matplotlib
matplotlib.use('Agg')

import seaborn as sns
from abcd_tools.utils.config_loader import load_yaml

from brain_signature.model import BaseTask
from produce_plots import run_complete_plots

FOCAL_CONTRASTS = {
    'mid':   'ra-na',
    'nback': '2b-0b',
    'sst':   'cs-cg',
}

TASK_DISPLAY = {
    'mid':   'MID',
    'nback': 'N-Back',
    'sst':   'SST',
}

if __name__ == '__main__':
    sns.set_context('paper')

    filepaths  = load_yaml('../conf/filepaths.yaml')
    parameters = load_yaml('../conf/parameters.yaml')

    tasks = {}
    for task_key, task_name in TASK_DISPLAY.items():
        model = BaseTask.load(filepaths['nsig_model_path'] + f'{task_key}_complete_cases.pkl')
        focal = FOCAL_CONTRASTS[task_key]
        model.contrasts = {k: v for k, v in model.contrasts.items() if k == focal}
        tasks[task_name] = {'nsig': model}

    run_complete_plots(tasks, filepaths['complete_case_figure_path'], parameters)
