import pickle
import numpy as np
import pandas as pd

from abcd_tools.utils.config_loader import load_yaml

from brain_signature.model import BaseTask, BehaviorModel, LongModel
from pyrelimri.icc import sumsq_icc, sumsq_btwn, sumsq_within, sumsq_total


def simulate_stability(model, subjects, contrast, step=10):

    icc_res = {}
    
    columns = ['icc', 'lower', 'upper', 'between', 'within', '_']

    for i in np.arange(10, len(subjects), step):

        sub = np.random.choice(subjects, i)
        ns_df_sub, brain_df_sub = model._get_icc_data(
            contrast, mode='timepoint',
            timepoints=model.timepoints,
            subjects=sub
        )

        complete = (
            ns_df_sub
            .groupby('src_subject_id')
            .filter(lambda x: x['eventname'].nunique() == ns_df_sub['eventname'].nunique())
        )

        res = {i: sumsq_icc(
                complete,
                sub_var='src_subject_id',
                sess_var='session',
                value_var='value',
                icc_type='icc_3'
            )
        }
        res_df = (
            pd.DataFrame(res)
            .T
            .set_axis(columns, axis=1)
            .reset_index(names=['sample_size'])
        )

        icc_res[i] = {
            'icc': res_df,
            'ns_df': complete
        }

    return icc_res


def save_stability(stability, path):
    with open(path, 'wb') as f:
        pickle.dump(stability, f)


if __name__ == "__main__":

    filepaths = load_yaml("../conf/filepaths.yaml")
    nback = BaseTask.load(filepaths['nsig_model_path'] + 'nback.pkl')

    subjects = (
        nback.data['baseline_year_1_arm_1']['2b-0b']['dataset'].index
        .get_level_values('src_subject_id')
        .unique()
    )

    stability = simulate_stability(nback, subjects, "2b-0b")
    save_stability(stability, "../notebooks/misc/nback_2b-0b_icc_simulation.pkl")
