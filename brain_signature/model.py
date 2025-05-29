from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
import pickle

import BPt as bp
from BPt.extensions import LinearResidualizer
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


class BaseTask:
    def __init__(
        self,
        task_name: str,
        timepoints: list = None,
        contrasts: list = None,
        filepaths: dict = None,
    ):
        self.task_name = task_name
        self.timepoints = []
        self.contrasts = {}
        self.data = {}
        self.model_results = {}  # {timepoint: {model_paradigm: results}}

        [self.add_timepoint(tpt) for tpt in timepoints]
        [self.add_contrast(ctst) for ctst in contrasts]

        self._load_data(filepaths)

    @classmethod
    def load(cls, file):
        return pickle.load(open(file, "rb"))

    def save(self, filepaths):
        fname = f"{filepaths['nsig_model_path']}{self.task_name}.pkl"

        with open(fname, "wb") as handle:
            pickle.dump(self, handle)

    def add_timepoint(self, timepoint):
        if timepoint not in self.timepoints:
            self.timepoints.append(timepoint)
            self.model_results[timepoint] = {}

    def add_contrast(self, contrast):
        key = contrast[0] + "-" + contrast[1]

        if key not in self.contrasts:
            self.contrasts[key] = contrast
            for timepoint in self.timepoints:
                self.model_results[timepoint].update({key: None})

    def _load_covars(self, filepaths):
        covars = pd.read_parquet(filepaths["covariates"]).fillna(np.nan)

        task = covars.filter(regex="include|motion").astype("float")
        other = covars.drop(columns=task.columns)
        task = task.filter(like=self.task_name)

        return pd.concat([task, other], axis=1)

    def _filter_include(self, covars):
        include_var = "include" + "_" + self.task_name
        covars = covars[covars[include_var] == 1]

        return covars.drop(columns=include_var)

    def _get_scopes(self, df, covars):
        scope_keys = {"both": "_all_", "run1": "_run1_", "run2": "_run2_"}

        scopes = {}
        for k, v in scope_keys.items():
            scopes[k] = [c for c in df.columns if v in c]

            scopes["covariates"] = list(covars)

        return scopes

    def _prepare_data(self, df, covars, targets=["condition"]):
        # need to uniquely index a `bp.Dataset` object
        idx = ["src_subject_id", "eventname", "cond"]
        df = df.reset_index().assign(cond=lambda x: x["condition"]).set_index(idx)

        ds = bp.Dataset(df, targets=targets)
        ds = ds.drop_duplicates(keep="first")

        scopes = self._get_scopes(df, covars)
        for k, v in scopes.items():
            ds.add_scope(v, k, inplace=True)

        ds.to_binary(targets, inplace=True)
        ds.ordinalize(["scanner", "site"], inplace=True)

        ds = ds.set_test_split(0.2, random_state=42)

        return {"dataset": ds.dropna(), "scopes": scopes}

    def _load_data(self, filepaths):
        covars = self._load_covars(filepaths)
        covars = self._filter_include(covars)

        for timepoint in self.timepoints:
            self.data[timepoint] = {}

            for key, value in self.contrasts.items():
                cond1 = self.task_name + "_" + value[0]
                cond2 = self.task_name + "_" + value[1]

                df = pd.concat(
                    [
                        (
                            pd.read_parquet(filepaths[cond1])
                            .assign(condition=cond1)
                            .join(covars, how="right")
                        ),
                        (
                            pd.read_parquet(filepaths[cond2])
                            .assign(condition=cond2)
                            .join(covars, how="right")
                        ),
                    ]
                )

                self.data[timepoint][key] = self._prepare_data(df, covars)

    def get_model_data(self):
        return self.data

    def _define_regression_pipeline(self, ds: bp.Dataset, scopes: dict) -> bp.Pipeline:
        """Define ElasticNet Regression pipeline.

        Args:
            ds (bp.Dataset): BPt dataset object.

        Returns:
            bp.Pipeline
        """

        # Just scale float type features
        scaler = bp.Scaler("robust", scope="float")

        # One hot encode categorical features
        ohe = OneHotEncoder(
            categories="auto", drop="if_binary", sparse=False, handle_unknown="infrequent_if_exist"
        )
        ohe_tr = bp.Transformer(ohe, scope="category")

        # Define residulalizer
        resid = LinearResidualizer(to_resid_df=ds["covariates"], fit_intercept=True)
        resid_tr = bp.Scaler(resid, scope=list(scopes.keys()))

        # Define ElasticNet model
        enet = bp.Model("elastic", params=1)
        param_search = bp.ParamSearch(
            "HammersleySearch", n_iter=100, cv=bp.CV(splits=5, n_repeats=5)
        )

        # Then define full pipeline
        pipe = bp.Pipeline([scaler, ohe_tr, resid_tr, enet], param_search=param_search)
        # pipe = bp.Pipeline([scaler, ohe_tr, enet], param_search=param_search)

        return pipe

    def fit_model(
        self, timepoint: str, contrast: str, n_jobs=1, random_state=42, dry_run=False
    ) -> bp.CompareDict:
        """Fit Elastic Net Model

        Args:
            dataset (bp.Dataset): BPt dataset object.
            scopes (dict): Scopes dictionary

        Returns:
            bp.CompareDict: Results
        """

        dataset, scopes = self.data[timepoint][contrast].values()
        pipe = self._define_regression_pipeline(dataset, scopes)
        cv = bp.CV(splits=5, n_repeats=1)
        ps = bp.ProblemSpec(n_jobs=n_jobs, random_state=random_state)

        compare_scopes = []
        for key in scopes.keys():
            if key != "covariates":
                compare_scopes.append(bp.Option(key))
        compare_scopes = bp.Compare(scopes.keys())

        if dry_run:
            results = None
        else:
            results = bp.evaluate(
                pipeline=pipe,
                dataset=dataset,
                problem_spec=ps,
                scope=compare_scopes,
                mute_warnings=True,
                verbose=0,
                progress_bar=False,
                cv=cv,
            )
        return results

    def _save_model(self, timepoint, contrast, filepaths):
        fname = f"{filepaths['nsig_model_path']}{self.task_name}_{timepoint}_{contrast}.pkl"

        with open(fname, "wb") as handle:
            pickle.dump(self.model_results[timepoint][contrast], handle)

    def fit_all_models(self, filepaths, n_jobs=8):
        tasks = list(product(self.timepoints, self.contrasts))

        def fit_and_save(timepoint, contrast):
            result = self.fit_model(timepoint=timepoint, contrast=contrast)
            self._save_model(timepoint, contrast, filepaths)
            return (timepoint, contrast, result)

        with ThreadPoolExecutor(max_workers=n_jobs) as executor:
            futures = [executor.submit(fit_and_save, tp, contrast) for tp, contrast in tasks]

            for future in as_completed(futures):
                timepoint, contrast, result = future.result()
                self.model_results[timepoint][contrast] = result
