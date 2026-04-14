import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

import pickle
from itertools import product
from pathlib import Path
from typing import Tuple, Union, List, Literal

from joblib import Parallel, delayed
from multiprocessing import Pool

import numpy as np
import pandas as pd

import BPt as bp
from BPt.extensions import LinearResidualizer

from sklearn.preprocessing import OneHotEncoder

import statsmodels.api as sm
import statsmodels.formula.api as smf

from scipy.stats import zscore
from pyrelimri.icc import sumsq_icc

# from abcd_tools.image.transform import haufe_transform

from brain_signature.data import strip_names

class BaseTask:
    def __init__(
        self,
        task_name: str,
        timepoints: list = None,
        contrasts: list = None,
        filepaths: dict = None,
        complete_cases: bool=False,
        pool_timepoints: bool=False
    ):
        self.task_name = task_name
        self.timepoints = []
        self.contrasts = {}
        self.data = {}
        self.model_results = {}  # {timepoint: {contrast: results}}
        self.neural_signature = {}
        self.icc = {}
        self.complete_cases = complete_cases
        self.pool_timepoints = pool_timepoints

        effective_timepoints = ["pooled"] if pool_timepoints else timepoints
        [self.add_timepoint(tpt) for tpt in effective_timepoints]
        [self.add_contrast(ctst) for ctst in contrasts]

        self._load_data(filepaths, self.complete_cases, self.pool_timepoints)

    @classmethod
    def load(cls, file):
        return pickle.load(open(file, "rb"))

    def save(self, filepaths, append: str=""):
        fname = f"{filepaths['nsig_model_path']}{self.task_name}{append}.pkl"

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
        # covars = pd.read_parquet(filepaths['covariates'])

        task = covars.filter(regex="include|motion").astype("float")
        other = covars.drop(columns=task.columns)
        task = task.filter(like=self.task_name)

        return pd.concat([task, other], axis=1)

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
        df = df.reset_index().set_index(idx)

        ds = bp.Dataset(df, targets=targets)
        ds = ds.drop_duplicates(keep="first")

        scopes = self._get_scopes(df, covars)
        for k, v in scopes.items():
            ds.add_scope(v, k, inplace=True)

        ds.ordinalize(["scanner", "site"], inplace=True)

        return {'dataset': ds.dropna(), 'scopes': scopes}
    

    def find_complete_cases(self):
        ids = {}
        for contrast in self.contrasts.keys():
            print(f"Processing contrast: {contrast}")
            for timepoint in self.timepoints:
                ds = self.data[timepoint][contrast]['dataset']
                subjects = set(ds.index.get_level_values("src_subject_id"))
                print(f"  Timepoint {timepoint}: {len(subjects)} subjects")
                try:
                    ids[contrast] = ids[contrast].intersection(subjects)
                    print(f"  After intersection: {len(ids[contrast])} subjects")
                except KeyError:
                    ids[contrast] = subjects
                    print(f"  First timepoint, setting to: {len(subjects)} subjects")
        self.ids = ids

    
    def set_test_split(self, test_prop=0.2, random_state=42):

        for timepoint in self.timepoints:

            for contrast in self.contrasts.keys():

                print(f'Splitting {timepoint}/{contrast}')

                self.data[timepoint][contrast]['dataset'].set_test_split(
                    test_prop,
                    random_state=random_state,
                    inplace=True
                )

    def _load(self, condition, filepaths, timepoint=None):

        df = pd.read_parquet(filepaths[condition]).assign(cond=condition)
        if timepoint is not None:
            df = df.query("eventname == @timepoint")
        return df
    
        
    def _filter_complete(self):

        for contrast in self.contrasts.keys():

            subjects = self.ids[contrast]

            for timepoint in self.timepoints:

                ds = self.data[timepoint][contrast]['dataset']

                self.data[timepoint][contrast]['dataset'] = ds.query(
                    "src_subject_id in @subjects"
                    )


    def _load_data(self, filepaths, complete_cases=False, pool_timepoints=False):
        covars = self._load_covars(filepaths)
    
        image = f'imgincl_{self.task_name}_include' # includes behavior
        # behavior = f'include_{self.task_name}_behavior'
    

        # join covars, filter for recommended image inclusion
        def prep(df, covars, include_image, include_behavior=None):
            return (
                df
                    .join(covars)
                    # .query(f"{include_image} == 1 and {include_behavior} == 1")
                    .query(f"{include_image} == 1")
                    # .drop(columns=[include_image, include_behavior])
                    .drop(columns=include_image)
            )
        
        def ensure_unique(df, cond1, cond0):
            subject = 'src_subject_id'

            def get_unique_subs(df, condition):
            
                return set(
                    df
                    .query("cond == @condition")
                    .index.get_level_values('src_subject_id')
                )

            cond0_subs = get_unique_subs(df, cond0)
            cond1_subs = get_unique_subs(df, cond1)

            unique_subs = cond0_subs.intersection(cond1_subs)

            return (
                df
                .query("src_subject_id in @unique_subs")
            )


        # binarize condition (predictably)
        def binarize(df, cond1, cond0):
            mapping = {cond1: 1, cond0: 0}
            return (
                df.assign(
                    condition=lambda x: (x['cond'].replace(mapping)).astype('category')
                )
            )


        if not pool_timepoints:
            for timepoint in self.timepoints:
                self.data[timepoint] = {}

                for key, value in self.contrasts.items():
                    cond1 = self.task_name + "_" + value[0]
                    cond0 = self.task_name + "_" + value[1]

                    df = (
                        pd.concat(
                            [
                                self._load(cond1, filepaths, timepoint=timepoint),
                                self._load(cond0, filepaths, timepoint=timepoint)
                            ]
                        )
                            # .pipe(prep, covars, image, behavior)
                            .pipe(prep, covars, image)
                            .pipe(ensure_unique, cond1, cond0)
                            .pipe(binarize, cond1, cond0)
                    )

                    self.data[timepoint][key] = self._prepare_data(df, covars)

            if complete_cases:
                self.find_complete_cases()
                self._filter_complete()

        if pool_timepoints:
            if complete_cases:
                raise ValueError("complete_cases and pool_timepoints cannot be used together")
            self.data["pooled"] = {}
            for key, value in self.contrasts.items():
                cond1 = self.task_name + "_" + value[0]
                cond0 = self.task_name + "_" + value[1]
                df = (
                    pd.concat(
                        [
                            self._load(cond1, filepaths),
                            self._load(cond0, filepaths)
                        ]
                    )
                        .pipe(prep, covars, image)
                        .pipe(ensure_unique, cond1, cond0)
                        .pipe(binarize, cond1, cond0)
                )
                self.data["pooled"][key] = self._prepare_data(df, covars)
                self.model_results["pooled"][key] = None

        self.set_test_split()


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
        # param_search = bp.ParamSearch(
        #     "HammersleySearch", n_iter=100, cv=bp.CV(splits=5, n_repeats=5)
        # )
        param_search = bp.ParamSearch()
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
        compare_scopes = bp.Compare(compare_scopes)

        print(f"Fitting {self.task_name}/{timepoint}/{contrast} model with {n_jobs} cores")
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
        
        print(f"Saved model to {fname}")

    def fit_all_models(self, filepaths, n_jobs=8, save_intermediate=False):
        tasks = list(product(self.timepoints, self.contrasts))

        for (timepoint, contrast) in tasks:
            result = self.fit_model(timepoint=timepoint, contrast=contrast, n_jobs=n_jobs)
            self.model_results[timepoint][contrast] = result

            if save_intermediate:
                self._save_model(timepoint, contrast, filepaths)

    def strip_index_names(self, 
                    data: Union[pd.DataFrame, pd.Series], 
                    names: List[str]) -> Union[pd.DataFrame, pd.Series]:
        """Remove strings from index names."""
    
        def _remove_substrings(text: str, substrings: List[str]) -> str:
            """Remove all occurrences of substrings from text."""
            for substring in substrings:
                text = text.replace(substring, '')
            return text

        data.index = [_remove_substrings(str(idx), names) for idx in data.index]
        return data

    def get_best_model(self, res, metric: str = 'roc_auc') -> Tuple:
        """Return single model with best performance on validation set.
        
        Args:
            res: Fitted model results with scores and estimators attributes.
            metric: Metric to maximize. Defaults to 'roc_auc'.
            
        Returns:
            Tuple of (best_model, best_model_idx)
        """
        best_model_idx = np.argmax(res.scores[metric])
        best_model = res.estimators[best_model_idx]
        return best_model, best_model_idx


    def _get_predictions(self, best_model, X: pd.DataFrame, y: np.ndarray, 
                         condition_1: str, condition_0: str) -> pd.DataFrame:
        """Generate and format predictions from the best model."""
        colname = f"pred_{condition_1}"
        preds = best_model.predict_proba(X)[:, 1]
        preds_df = pd.DataFrame(preds, columns=[colname], index=X.index)
        
        # Pivot predictions and calculate difference
        preds_pivot = (preds_df
                    .reset_index()
                    .pivot(index=['src_subject_id', 'eventname'], 
                            columns='cond', values=colname))
        preds_pivot['diff'] = preds_pivot[condition_1] - preds_pivot[condition_0]
        
        return preds_pivot


    def _process_feature_importance(self, coefs: pd.DataFrame, X: pd.DataFrame, 
                                train_subjects: List, scopes_values: List[str],
                                return_avg: bool) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Process feature importance using Haufe transformation."""
        # Filter for relevant columns
        coef_cols = [c for c in coefs.columns if 'tfmri' in c]
        coefs_filtered = coefs[coef_cols]
        
        # # Apply Haufe transformation across folds
        # haufe_features = pd.Series(dtype='float64', name=-1)
        
        # for fold_idx in range(len(coefs_filtered)):
        #     features = coefs_filtered.iloc[fold_idx]
        #     fold_X = X[X.index.isin(train_subjects[fold_idx])]
            
        #     haufe = pd.Series(
        #         haufe_transform(features, fold_X), 
        #         index=fold_X.columns, 
        #         name=fold_idx
        #     )
        #     haufe = self.strip_index_names(haufe, scopes_values)
        #     haufe_features = pd.concat([haufe_features, haufe], axis=1)
        
        # Remove the initial empty series
        # haufe_features = haufe_features.drop(columns=[-1])

        def _pivot_results(df: pd.DataFrame, 
                    idx: str = 'cv_fold', 
                    id_var: str = 'cv_fold', 
                    var_name: str = 'variable') -> pd.DataFrame:
            """Pivot dataframe for cross-validation results."""
            return (df
                    .reset_index(names=idx)
                    .dropna(axis=1, how='all')
                    .melt(id_vars=[id_var], var_name=var_name)
                    .sort_values('variable')
                    .set_index(['cv_fold', 'variable']))
        
        if return_avg:
            # haufe_avg = haufe_features.mean(axis=1)
            coefs_avg = coefs_filtered.mean(axis=0)
            coefs_avg = self.strip_index_names(coefs_avg, scopes_values)
            # return coefs_avg, haufe_avg
            return coefs_avg
        else:
            coefs_pivot = _pivot_results(coefs_filtered)
            # haufe_pivot = _pivot_results(
            #     haufe_features, 
            #     idx='variable', 
            #     id_var='variable', 
            #     var_name='cv_fold'
            # )
        # return coefs_pivot, haufe_pivot
        return coefs_pivot


    def get_neural_signature(self, res,
                            scope: str,
                            condition_1: str,
                            condition_0: str,
                            metric: str = 'roc_auc',
                            return_avg: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Return feature importance score from fitted BPt object.
        
        Args:
            res: Fitted neural signature model with _dataset, train_subjects, 
                scores, estimators, and get_fis() method.
            scope: Scope for data extraction.
            condition_0: 
            condition_1: 
            metric: Scoring metric to maximize for model selection. Defaults to 'roc_auc'.
            return_avg: Whether to return averaged results. Defaults to True.
            
        Returns:
            Tuple of (coefficients, haufe_features, predictions)
        """
        # Define scope mappings
        scopes = {
            'both': 'all_',
            'run1': 'run1_',
            'run2': 'run2_'
        }
        
        # Extract and prepare data
        ds = res._dataset[[scope, 'target']]
        X, y = ds.get_Xy()
        y = np.where(y > 0, condition_1, condition_0)
        train_subjects = res.train_subjects
        
        # Get best model
        best_model, best_model_idx = self.get_best_model(res, metric)
        
        # Generate predictions
        predictions = self._get_predictions(best_model, X, y, condition_1, condition_0)

        def haufe_transform(X, y_pred, chunk_size=10000):
            """Ultra-fast chunked version for huge feature matrices"""
            n = len(X)
            X_mean = X.mean(axis=0)
            y_mean = y_pred.mean()
            y_centered = y_pred - y_mean

            if chunk_size >= n:
                X_centered = X - X_mean
                return (X_centered.T @ y_centered) / len(X)
            else:
                result = np.zeros(X.shape[1])
                for i in range(0, X.shape[1], chunk_size):
                    end = min(i + chunk_size, X.shape[1])
                    X_chunk = X[:, i:end] - X_mean[i:end]
                    result[i:end] = X_chunk.T @ y_centered

                return result / n
   
        
        # best model Haufe-transformed FIS
        y_pred = best_model.predict_proba(X)[:, 0]
        haufe_features = haufe_transform(np.asarray(X), y_pred)
        haufe_features = pd.Series(
            haufe_features, 
            index=[x.replace('_all', '') for x in X.columns]
            )
        
        # Process feature importance
        coefs = res.get_fis()
        # processed_coefs, haufe_features = self._process_feature_importance(
        #     coefs, X, train_subjects, list(scopes.values()), return_avg
        # )

        processed_coefs = self._process_feature_importance(
            coefs, X, train_subjects, list(scopes.values()), return_avg
        )
        
        
        return processed_coefs, haufe_features, predictions


    def compute_neural_signature(self, scope='both'):

        if not hasattr(self, 'neural_signature'):
            setattr(self, 'neural_signature', {})

        for timepoint in self.timepoints:
            self.neural_signature[timepoint] = {}

            for contrast, tag in self.contrasts.items():
                
                # first in tag is "1"
                condition_0 = f'{self.task_name}_{tag[1]}'
                condition_1 = f'{self.task_name}_{tag[0]}'

                comp_res = self.model_results[timepoint][contrast][scope]

                features, haufe_features, predictions = self.get_neural_signature(
                    comp_res, scope, condition_1, condition_0
                )

                self.neural_signature[timepoint][contrast] = {
                    'features': features,
                    'haufe_features': haufe_features,
                    'predictions': predictions
                }
    
    
    def write_neural_signature(self, savepath: str="../data/exported/"):

        fpath = Path(savepath).joinpath(self.task_name)

        for timepoint in self.timepoints:

            # clean timepoint underscores
            split = timepoint.split('_')
            if len(split) > 1:
                tpt = split[0]
                if len(tpt) == 1:
                    tpt = f'year{tpt}'
            else:
                tpt = timepoint

            for contrast in self.contrasts:
                
                fstem = fpath.joinpath(f'{self.task_name}_{contrast}_{tpt}')
                fstem.mkdir(parents=True, exist_ok=True)

                res = self.neural_signature[timepoint][contrast]

                for key, value in res.items():
                    value.to_csv(fstem.joinpath(f'{key}.csv'))

    def get_avg_activation(self, timepoint: str, contrast: str,
                       scope='both', return_avg=True) -> pd.Series:
    
        # Define scope mappings
        scopes = {
            'both': 'all_',
            'run1': 'run1_',
            'run2': 'run2_'
        }

        contrasts = self.contrasts[contrast]
        cond1 = f'{self.task_name}_{contrasts[0]}'
        cond0 = f'{self.task_name}_{contrasts[1]}'
        df = self.data[timepoint][contrast]['dataset'][scope]

        def subset_condition(df, cond: str):
            return (
                df
                .reset_index()
                .query("cond == @cond")
                .drop(columns=['cond'])
                .set_index(['src_subject_id', 'eventname'])
                
            )

        def cohen_d(df):
            return df.mean() / df.std()
        
        df1, df2 = (
            df
            .pipe(subset_condition, cond1)
            .align(df.pipe(subset_condition, cond0))
        )

        contrast = (
            df1
            .subtract(df2)
            .pipe(strip_names, [scopes[scope]], set_index=False, reset_index=False)
        )

        if return_avg:
            return(
                contrast.pipe(cohen_d)
            )
        else:
            return contrast
        
    # def _get_icc(self, timepoint: str, contrast: str):

    #     def sumsq_single(df: pd.DataFrame):
    #         return(
    #             sumsq_icc(
    #                 df,
    #                 sub_var='src_subject_id',
    #                 sess_var='run',
    #                 value_var='value'
    #             )[0]
    #         )

    #     tag = self.contrasts[contrast]
    #     condition_0 = f'{self.task_name}_{tag[1]}'
    #     condition_1 = f'{self.task_name}_{tag[0]}'

    #     ns_df = pd.DataFrame()
    #     brain_df = pd.DataFrame()

    #     idx = ['src_subject_id', 'eventname']

    #     for run in ['run1', 'run2']:

    #         _, _, predictions = self.get_neural_signature(
    #             scope=run,
    #             res=self.model_results[timepoint][contrast][run],
    #             condition_1=condition_1,
    #             condition_0=condition_0
    #         )

    #         ns_df = pd.concat([
    #             ns_df,
    #             (predictions
    #                 .reset_index()
    #                 .melt(id_vars=idx, value_vars='diff')
    #                 .assign(run=run)
    #             )
    #         ])

    #         brain_df = pd.concat([
    #             brain_df,
    #             (
    #                 self.get_avg_activation(
    #                     timepoint,
    #                     contrast,
    #                     run,
    #                     return_avg=False
    #                 )
    #                 .reset_index()
    #                 .melt(id_vars=idx)
    #                 .assign(run=run)
    #             )
    #         ])

    #     # Filter to subjects with data in BOTH runs for valid ICC calculation
    #     subjects_run1 = ns_df[ns_df['run'] == 'run1']['src_subject_id'].unique()
    #     subjects_run2 = ns_df[ns_df['run'] == 'run2']['src_subject_id'].unique()
    #     complete_subjects = set(subjects_run1) & set(subjects_run2)

    #     print(f"{timepoint}/{contrast}: {len(subjects_run1)} in run1, {len(subjects_run2)} in run2, {len(complete_subjects)} in both")

    #     ns_df = ns_df[ns_df['src_subject_id'].isin(complete_subjects)]

    #     # Do the same for brain_df
    #     subjects_run1_brain = brain_df[brain_df['run'] == 'run1']['src_subject_id'].unique()
    #     subjects_run2_brain = brain_df[brain_df['run'] == 'run2']['src_subject_id'].unique()
    #     complete_subjects_brain = set(subjects_run1_brain) & set(subjects_run2_brain)
    #     brain_df = brain_df[brain_df['src_subject_id'].isin(complete_subjects_brain)]

    #     icc, lower, upper, _, _, _ = sumsq_icc(
    #         ns_df,
    #         sub_var='src_subject_id',
    #         sess_var='run',
    #         value_var='value'
    #     )

    #     ns_icc = (
    #         pd.DataFrame({'icc': icc, 'lower': lower, 'upper': upper}, index=[0])
    #         .assign(
    #             timepoint=timepoint,
    #             contrast=contrast
    #             )
    #     )
    #     brain_icc = (
    #         brain_df
    #         .groupby('variable')
    #         .apply(sumsq_single)
    #         .pipe(pd.DataFrame)
    #         .set_axis(['icc'], axis=1)
    #         .assign(
    #             timepoint=timepoint,
    #             contrast=contrast
    #         )
    #     )

    #     return {'ns_icc': ns_icc, 'brain_icc': brain_icc}
    def _get_icc_data(
        self,
        contrast: str,
        mode: Literal["run", "timepoint"] = "run",
        timepoint: str | None = None,          # required if mode="run"
        timepoints: tuple[str, ...] | list[str] = None,  # required if mode="timepoint"
        subjects: list[str] | None = None,     # optional: restrict to a subset of subjects
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Build the long-form ns_df and brain_df DataFrames used for ICC computation."""
        tag = self.contrasts[contrast]
        condition_0 = f'{self.task_name}_{tag[1]}'
        condition_1 = f'{self.task_name}_{tag[0]}'

        # Define the two sessions to compare
        if mode == "run":
            sessions = [("run1", timepoint, "run1"), ("run2", timepoint, "run2")]
        else:
            sessions = [(tp, tp, "both") for tp in timepoints]

        ns_df, brain_df = pd.DataFrame(), pd.DataFrame()
        idx = ['src_subject_id', 'eventname']

        for sess_id, tp, run in sessions:
            _, _, predictions = self.get_neural_signature(
                scope=run,
                res=self.model_results[tp][contrast][run],
                condition_1=condition_1,
                condition_0=condition_0,
            )
            ns_df = pd.concat([
                ns_df,
                predictions.reset_index().melt(id_vars=idx, value_vars='diff').assign(session=sess_id)
            ])
            brain_df = pd.concat([
                brain_df,
                self.get_avg_activation(tp, contrast, run, return_avg=False)
                    .reset_index().melt(id_vars=idx).assign(session=sess_id)
            ])

        if subjects is not None:
            ns_df = ns_df[ns_df['src_subject_id'].isin(subjects)]
            brain_df = brain_df[brain_df['src_subject_id'].isin(subjects)]

        # Filter to subjects with complete data across all sessions
        session_ids = [s[0] for s in sessions]
        for df_name, df in [("ns", ns_df), ("brain", brain_df)]:
            complete = set.intersection(*[
                set(df[df['session'] == s]['src_subject_id']) for s in session_ids
            ])
            if df_name == "ns":
                ns_df = ns_df[ns_df['src_subject_id'].isin(complete)]
            else:
                brain_df = brain_df[brain_df['src_subject_id'].isin(complete)]

        return ns_df, brain_df

    def _get_icc(
        self,
        contrast: str,
        mode: Literal["run", "timepoint"] = "run",
        timepoint: str | None = None,          # required if mode="run"
        timepoints: tuple[str, ...] | list[str] = None,  # required if mode="timepoint"
        subjects: list[str] | None = None,     # optional: restrict to a subset of subjects
    ):
        def sumsq_single(df: pd.DataFrame):
            return sumsq_icc(df, sub_var='src_subject_id', sess_var='session', value_var='value')[0]

        ns_df, brain_df = self._get_icc_data(
            contrast=contrast,
            mode=mode,
            timepoint=timepoint,
            timepoints=timepoints,
            subjects=subjects,
        )

        icc, lower, upper, *_ = sumsq_icc(ns_df, sub_var='src_subject_id', sess_var='session', value_var='value')
        meta = dict(contrast=contrast, timepoint=timepoint or "all_timepoints")

        ns_icc = pd.DataFrame({'icc': icc, 'lower': lower, 'upper': upper}, index=[0]).assign(**meta)
        brain_icc = (
            brain_df.groupby('variable').apply(sumsq_single)
            .pipe(pd.DataFrame).set_axis(['icc'], axis=1).assign(**meta)
        )
        return {'ns_icc': ns_icc, 'brain_icc': brain_icc}

    def compute_iccs(self, mode: Literal["run", "timepoint"] = "run",
                     subjects: list[str] | None = None):

        ns_iccs = pd.DataFrame()
        brain_iccs = pd.DataFrame()

        if mode == "run":
            for timepoint in self.timepoints:
                for contrast in self.contrasts:
                    iccs = self._get_icc(contrast=contrast, mode="run", timepoint=timepoint,
                                         subjects=subjects)
                    ns_iccs = pd.concat([ns_iccs, iccs['ns_icc']])
                    brain_iccs = pd.concat([brain_iccs, iccs['brain_icc']])
        else:
            for contrast in self.contrasts:
                iccs = self._get_icc(contrast=contrast, mode="timepoint", timepoints=self.timepoints,
                                     subjects=subjects)
                ns_iccs = pd.concat([ns_iccs, iccs['ns_icc']])
                brain_iccs = pd.concat([brain_iccs, iccs['brain_icc']])

        self.icc['ns_iccs'] = ns_iccs
        self.icc['brain_iccs'] = brain_iccs

class BehaviorModel:
    def __init__(self, BaseTask, filepaths: dict=None, parameters: dict=None):
        self.__dict__.update(vars(BaseTask))
        self.pool_timepoints = getattr(self, 'pool_timepoints', False)
        self.model_results = {}
        self.model_summary = {}

    @classmethod
    def load(cls, file):
        return pickle.load(open(file, "rb"))

    def save(self, filepaths):
        suffix = "_pooled" if self.pool_timepoints else ""
        fname = f"{filepaths['behavioral_model_path']}{self.task_name}{suffix}.pkl"

        with open(fname, "wb") as handle:
            pickle.dump(self, handle)

    def _load_data(self, filepaths, parameters, dump_original=True):
        self.model_data = self.data.copy()
        self.model_data['behavioral'] = pd.read_parquet(filepaths['behavioral'])

        try:
            task_targets = parameters[f'{self.task_name}_behavioral_targets']
            self.model_data['behavioral'] = (
                self.model_data['behavioral']
                    .join(pd.read_parquet(filepaths['task_specific_behavioral'])
                )
            )
        except KeyError:
            pass

        def convert_binary_to_categorical(df):
            numeric_cols = df.select_dtypes(include=['number']).columns
            binary_cols = numeric_cols[(df[numeric_cols].min() == 0) & (df[numeric_cols].max() == 1)]
            return df.assign(**{col: df[col].astype('category') for col in binary_cols})

        # ensure numeric, categorical as scategorical
        self.model_data['behavioral'] = (
            self.model_data['behavioral']
            .astype('float')
            .pipe(convert_binary_to_categorical)
        )

        self.data = {}
        for timepoint in self.timepoints:
            self.data[timepoint] = {}

            for contrast in self.contrasts.items():

                self.data[timepoint][contrast[0]] = self._prepare_data(
                    timepoint, contrast, parameters)
        
        self.model_data = {}

    def _prepare_data(self, timepoint, contrast, parameters, na_thresh=0.95):

        def filter_timepoint(df, timepoint):
            return (df
                .reset_index()
                .query("eventname == @timepoint")
                .set_index(['src_subject_id', 'eventname'])
            )

        # For pooled models, brain data spans all timepoints; anchor behavioral
        # outcomes and brain predictors to the final available timepoint.
        behavioral_timepoint = parameters['timepoints'][-1] if timepoint == "pooled" else timepoint

        model_data = self.model_data[timepoint][contrast[0]]['dataset']

        # nuisance covariates
        covars_df, _ = self._split_df(model_data['covariates'], contrast)
        covars_df = covars_df.filter(items=parameters['behavioral_covars'])

        # neural signature
        nsig = self.neural_signature[timepoint][contrast[0]]
        nsig_diff = nsig['predictions'].filter(items=['diff']) # "difference" score
        nsig_haufe_weights = nsig['haufe_features']

        # ROI Beta weights
        contrast_df = self._make_contrast(*self._split_df(model_data[['both']], contrast))

        # ROI Betas weighted by neural signature
        weighted_contrast_df = self._weight_rois(contrast_df, nsig_haufe_weights)

        # For pooled: filter all brain/neural DataFrames to behavioral_timepoint
        # so each subject contributes exactly one row before joining with behavior.
        if timepoint == "pooled":
            covars_df            = filter_timepoint(covars_df, behavioral_timepoint)
            contrast_df          = filter_timepoint(contrast_df, behavioral_timepoint)
            weighted_contrast_df = filter_timepoint(weighted_contrast_df, behavioral_timepoint)
            nsig_diff            = filter_timepoint(nsig_diff, behavioral_timepoint)

        # behavioral targets (always from behavioral_timepoint)
        behavioral_df = self.model_data['behavioral'].pipe(filter_timepoint, behavioral_timepoint)

        scopes = {
            'contrast_rois': list(contrast_df),
            'weighted_contrast_rois': list(weighted_contrast_df),
            'nsig_diff': list(nsig_diff),
            'covariates': list(covars_df),
            'dependent_vars': list(behavioral_df)
        }


        # apply missing threshold just to behavioral data
        min_rows = na_thresh * len(behavioral_df)
        behavioral_df = behavioral_df.dropna(thresh=min_rows, axis=1)


        return (
            contrast_df
                .join(weighted_contrast_df)
                .join(behavioral_df)
                .join(covars_df)
                .join(nsig_diff)
                .pipe(pd.DataFrame) # may still be bp.Dataset object
                .apply(self.clean_categorical)
                .pipe(self._drop_duplicates)
                .dropna()
                .pipe(self._assemble_predictors, scopes)
        )

    def _assemble_predictors(self, df: pd.DataFrame, scopes: dict):
        collection = {}

        for scope, data in scopes.items():

            data = [d for d in data if d in list(df)]    

            collection[scope] = df[data]

        return collection
    
    def _split_df(self, df, contrast):
        
        key1 = f'{self.task_name}_{contrast[1][0]}'
        key0 = f'{self.task_name}_{contrast[1][1]}'

        c1 = df.loc[slice(None), slice(None), key1, :]
        c0 = df.loc[slice(None), slice(None), key0, :]

        return c1, c0
    

    def _drop_duplicates(self, df: pd.DataFrame, idx=['src_subject_id', 'eventname']):
        return (
            df
                .reset_index()
                .drop_duplicates(subset=idx)
                .set_index(idx)
        )
        
    
    def _make_contrast(self, c1, c0):

        def _strip_names(df):
            df.columns = [c.replace('_all_', '_') for c in df.columns]
            return df

        return _strip_names(c1) - _strip_names(c0)

    def _weight_rois(self, rois: pd.DataFrame, nsig_features: pd.Series):

        return (
            (rois * nsig_features)
                .set_axis([c + '_weighted' for c in rois.columns], axis=1)  
        )

    def clean_categorical(self, x: pd.Series, categories=['555', '888']):

        if pd.api.types.is_categorical_dtype(x):

            for category in categories:
                if category in x.cat.categories:
                    x = x.remove_categories(category)
        return x

    def fit_behavioral_models(self):

        for timepoint in self.timepoints:

            self.model_results[timepoint] = {}

            for contrast in self.contrasts:

                self.model_results[timepoint][contrast] = {}

                self.fit_gee(timepoint, contrast)
        
        _ = self.get_model_summary()

    def fit_gee(self, timepoint: str, contrast: str, n_jobs=-1):

        data_scopes = self.data[timepoint][contrast]

        def prepare_predictors(data_scopes: dict, scope: str):
            
            is_num = pd.api.types.is_numeric_dtype #alias

            return (
                data_scopes['covariates']
                    .join(data_scopes[scope])
                    .apply(lambda x: zscore(x) if is_num(x) else x)
                    .pipe(pd.get_dummies, drop_first=True)
                )


        def extract_relevant_coefficients(mod, scope_vars, dep_var, scope):
            return (pd.DataFrame()
                        .assign(
                            coef=mod.params,
                            pvalue=mod.pvalues,
                            aic=mod.aic,
                            bic=mod.bic,
                            pseudo_r2=mod.pseudo_rsquared(),
                            dep_var=dep_var,
                            scope=scope
                            )
                        .join(mod.conf_int().set_axis(['ci_low', 'ci_high'], axis=1))
                        .reset_index(names='predictor')
                        .query("predictor in @scope_vars")
                    )

        def fit_model(dep_var, X, groups, scope):

                y = data_scopes['dependent_vars'][dep_var]

                scope_vars = list(data_scopes[scope])

                if pd.api.types.is_categorical_dtype(y):
                    family = sm.families.Binomial()
                else:
                    family = sm.families.Gaussian()
                    y = zscore(y)
                
                mod = sm.GEE(
                    endog=y,
                    exog=X,
                    groups=groups,
                    family=family,
                    cov_struct=sm.cov_struct.Exchangeable()
                )

                mod = mod.fit()

                coefs = extract_relevant_coefficients(mod, scope_vars, dep_var, scope)

                # return {'coefs': coefs, 'mod': mod}
                return {'coefs': coefs}

        groups = data_scopes['covariates'].reset_index()['src_subject_id']
        dep_vars = list(data_scopes['dependent_vars'])

        for scope, data in data_scopes.items():
            
            if not scope in ['covariates', 'dependent_vars']:

                X = prepare_predictors(data_scopes, scope)

                res = Parallel(n_jobs=n_jobs)(
                    delayed(fit_model)(y, X, groups, scope) 
                    for y in dep_vars
                )
        
                # res = [fit_model(y, X, groups, scope) for y in dep_vars]
                self.model_results[timepoint][contrast][scope] = res
        
    def get_model_summary(self):
    
        for timepoint in self.timepoints:

            self.model_summary[timepoint] = {}
            
            for contrast in self.contrasts:

                self.model_summary[timepoint][contrast] = {}
                
                res = pd.DataFrame()
                tpt_cont = self.model_results[timepoint][contrast]
                
                for scope in tpt_cont.keys():
                    for item in tpt_cont[scope]:
                        res = pd.concat([
                            res,
                            item['coefs']
                        ])
                self.model_summary[timepoint][contrast] = res

        return self.model_summary


class LongModel:
    def __init__(self, BaseTask, filepaths: dict=None):
        self.__dict__.update(vars(BaseTask))
        self.long_individual_models = {}
        self.long_group_models = {}
        
        self._load_data()

    @classmethod
    def load(cls, file):
        return pickle.load(open(file, "rb"))

    def save(self, filepaths):
        fname = f"{filepaths['longitudinal_model_path']}{self.task_name}.pkl"

        with open(fname, "wb") as handle:
            pickle.dump(self, handle)

    def _load_data(self):
        self.model_data = self.data.copy()
        self.data = {}

        def reshape_features(features: pd.Series, timepoint: str):
            return (
                pd.DataFrame(features)
                    .set_axis(['haufe_transform'], axis=1)
                    .reset_index(names=['feature'])
                    .assign(eventname=timepoint)
                )

        for contrast in self.contrasts:
            self.data[contrast] = {'ind': pd.DataFrame(), 'group': pd.DataFrame()}

            for timepoint in self.timepoints:
                
                covars = self.model_data[timepoint][contrast]['dataset']['covariates']
                covars = covars.drop_duplicates()

                nsig = self.neural_signature[timepoint][contrast]
                ind = nsig['predictions']
                group = reshape_features(nsig['haufe_features'], timepoint)
      
                self.data[contrast]['ind'] = pd.concat([
                    self.data[contrast]['ind'],
                    ind.join(covars)
                ])

                self.data[contrast]['group'] = pd.concat([
                    self.data[contrast]['group'],
                    group
                ])

            self.data[contrast]['ind'].reset_index(inplace=True)
    
    def fit_all_models(self):
        for contrast in self.contrasts:
            self.fit_ind_lme(contrast)
            self.fit_group_slope_model(contrast)

    def fit_ind_lme(self, contrast: str, tpt_ref='baseline_year_1_arm_1',
            sex_ref=1, re_struct='subject'):
        """
        re_struct: 'subject' | 'nested' | 'slopes'
        """
        def _define_baseline_age(df):
            df = df.set_index('src_subject_id')
            return (
                df
                .query("eventname == 'baseline_year_1_arm_1'")
                .filter(['age'])
                .rename(columns={'age': 'baseline_age'})
                .join(df)
                .reset_index()
            )

        df = self.data[contrast]['ind'].pipe(_define_baseline_age)

        sex_var = f"C(sex, Treatment(reference='{sex_ref}'))"
        tpt_var = f"C(eventname, Treatment(reference='{tpt_ref}'))"
        motion_var = f"{self.task_name}_motion"

        fm = f"diff ~ {tpt_var} + {sex_var} + {motion_var}"

        if re_struct == 'subject':
            mod = smf.mixedlm(fm, data=df, groups='src_subject_id', re_formula="1")

        elif re_struct == 'nested':
            # site-level random intercepts, subject nested within
            mod = smf.mixedlm(fm, data=df, groups='site', re_formula="1",
                            vc_formula={'src_subject_id': '0+C(src_subject_id)'})

        elif re_struct == 'slopes':
            mod = smf.mixedlm(fm, data=df, groups='src_subject_id',
                            vc_formula={'src_subject_id': '0+C(src_subject_id)'},
                            re_formula='~eventname')

        self.long_individual_models[contrast] = mod.fit(reml=False)

    def fit_group_slope_model(self, contrast: str):

        def fit_ols(df):
            ref = 'baseline_year_1_arm_1'
            fm = f"haufe_transform ~ C(eventname, Treatment('{ref}'))"

            return smf.ols(fm, data=df).fit()

        self.long_group_models[contrast] = (
            self.data[contrast]['group']
                .groupby('feature')
                .apply(fit_ols)
                .reset_index()
                .set_axis(['feature', 'models'], axis=1)
                .assign(
                    slope=lambda x: x['models'].apply(lambda m: m.params[-1])
                    # p_slope=lambda x: x['models'].apply(lambda m: m.pvalues[-1])
                )
        )
