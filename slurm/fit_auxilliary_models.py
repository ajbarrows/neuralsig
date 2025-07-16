import pandas as pd
import numpy as np

from brain_signature.model import BaseTask
from brain_signature.auxiliary_models import *
from abcd_tools.utils.ConfigLoader import load_yaml

from scipy.stats import zscore
import statsmodels.api as sm






if __name__ == "__main__":

    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")

    mid = BaseTask.load(filepaths['nsig_model_path'] + 'mid.pkl')
    nback = BaseTask.load(filepaths['nsig_model_path'] + 'nback.pkl')
    sst = BaseTask.load(filepaths['nsig_model_path'] + 'sst.pkl')

    fit_structural_correlation_model(nback, filepaths)
    fit_structural_correlation_model(mid, filepaths)
    fit_structural_correlation_model(sst, filepaths)

    mid_behavior = BehaviorModel(mid).load(filepaths['behavioral_model_path'] + 'mid.pkl')
    nback_behavior = BehaviorModel(nback).load(filepaths['behavioral_model_path'] + 'nback.pkl')
    sst_behavior = BehaviorModel(sst).load(filepaths['behavioral_model_path'] + 'sst.pkl')

    fit_predictive_lm_models(nback_behavior, parameters, filepaths)
    fit_predictive_lm_models(mid_behavior, parameters, filepaths)
    fit_predictive_lm_models(sst_behavior, parameters, filepaths)