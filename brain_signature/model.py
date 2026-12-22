import warnings

warnings.simplefilter(action="ignore", category=FutureWarning)

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

import hashlib
from itertools import product
from pathlib import Path
import pickle
from typing import List, Literal, Tuple, Union

import BPt as bp
from BPt.extensions import LinearResidualizer
from BPt.main.funcs import get_pipeline, pipeline_check, problem_spec_check
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from pyrelimri.icc import sumsq_icc
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder
import statsmodels.api as sm
import statsmodels.formula.api as smf

from brain_signature.data import strip_names
from brain_signature.family_lme import fit_family_lme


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


# Every split (train/test, outer CV, inner param-search CV) keeps whole families
# together, and so each participant's rows too. BPt treats each index row
# (src_subject_id, eventname, cond) as its own "subject"; without grouping, a
# participant's condition rows (and pooled timepoints), or siblings, can land on
# opposite sides of a split.
GROUP_COL = "split_group"


def group_strategy() -> bp.CVStrategy:
    """CV strategy that keeps each GROUP_COL value (a family) within one fold."""
    return bp.CVStrategy(groups=GROUP_COL)


def add_split_groups(ds: bp.Dataset, family: pd.Series | None = None) -> bp.Dataset:
    """Add GROUP_COL as a categorical non-input column: each row's family ID.

    family maps src_subject_id -> family_id. Participants missing from it become
    their own family. Without family (older pickles), groups are participants.
    Does nothing if the column already exists.
    """
    if GROUP_COL in list(ds):
        return ds

    subjects = pd.Series(ds.index.get_level_values("src_subject_id"), index=ds.index)
    if family is None:
        groups = subjects
    else:
        groups = subjects.map(family)
        missing = groups.isna()
        if missing.any():
            logger.info(
                f"{subjects[missing].nunique()} participants have no family ID; "
                "each is treated as its own family"
            )
        groups = groups.where(~missing, "solo_" + subjects)

    ds[GROUP_COL] = groups.astype(str).to_numpy()
    ds.set_role(GROUP_COL, "non input", inplace=True)
    ds.ordinalize(GROUP_COL, inplace=True)
    return ds


def split_group_labels(ds: bp.Dataset) -> pd.Series:
    """Each row's family ID as a string (GROUP_COL is stored ordinalized)."""
    codes = ds[GROUP_COL]
    encoder = ds.encoders.get(GROUP_COL) if ds.encoders else None
    labels = codes.map(encoder) if encoder else codes
    return labels.astype(str)


def is_test_family(families: pd.Series, test_prop: float = 0.2, seed: int = 42) -> np.ndarray:
    """Fixed train/test assignment of families, shared by every dataset.

    Each family ID is hashed (with the seed) to a number in [0, 1); families below
    test_prop are test families. The assignment depends only on the family ID, so a
    family is on the same side of the split for every task, timepoint, contrast and
    pooled or complete-case model: there is one held-out set for the whole study.
    """

    def unit(family: str) -> float:
        digest = hashlib.sha256(f"{seed}:{family}".encode()).digest()
        return int.from_bytes(digest[:8], "big") / 2**64

    return np.array([unit(f) < test_prop for f in families.astype(str)])


def class_1_index(estimator) -> int:
    """Column of predict_proba for condition_1 (binarize() maps condition_1 -> 1)."""
    return list(estimator.classes_).index(1)


def train_participants(dataset: bp.Dataset) -> pd.Index:
    """Unique src_subject_id values in the dataset's training split (all, if no split)."""
    if dataset._get_test_subjects() is None:
        return dataset.index.get_level_values("src_subject_id").unique()
    return pd.Index(sorted({i[0] for i in dataset.train_subjects}), name="src_subject_id")


def split_fingerprint(dataset: bp.Dataset) -> str:
    """Short, stable hash of the training participants; identifies a train/test split."""
    ids = "\n".join(sorted(map(str, train_participants(dataset))))
    return hashlib.sha1(ids.encode()).hexdigest()[:12]


def subsample_participants(
    dataset: bp.Dataset, n: int, random_state, pool: str = "all"
) -> bp.Dataset:
    """Restrict a bp.Dataset to a random subset of n unique src_subject_id values.

    pool="train" draws only from the training split, matching the refit signature,
    which is fit on the training split; pool="all" draws from every participant.
    """
    rng = np.random.default_rng(random_state)
    if pool == "train":
        subjects = train_participants(dataset)
    elif pool == "all":
        subjects = dataset.index.get_level_values("src_subject_id").unique()
    else:
        raise ValueError(f"pool must be 'train' or 'all', not {pool!r}")
    chosen = rng.choice(subjects, size=n, replace=False)  # noqa: F841 (used in .query string)
    return dataset.query("src_subject_id in @chosen")


class BaseTask:
    def __init__(
        self,
        task_name: str,
        timepoints: list = None,
        contrasts: list = None,
        filepaths: dict = None,
        complete_cases: bool = False,
        pool_timepoints: bool = False,
    ):
        self.task_name = task_name
        self.timepoints = []
        self.contrasts = {}
        self.data = {}
        self.model_results = {}  # {timepoint: {contrast: results}}
        self.neural_signature = {}
        self.icc = {}
        self.refit_models = {}  # {timepoint: {contrast: {"estimator", "scope"}}}
        # "refit": Haufe map from a model refit on the full training set, out-of-fold
        # prediction scores. "best_fold": legacy (best CV fold for both). Pickles made
        # before this attribute existed fall back to "best_fold".
        self.signature_method = "refit"
        # which diff scores every downstream analysis uses: "refit" (the training-split
        # refit; see compute_scoring_checks for why) or "oof" (out-of-fold CV models)
        self.score_source = "refit"
        self.complete_cases = complete_cases
        self.pool_timepoints = pool_timepoints

        effective_timepoints = ["pooled"] if pool_timepoints else timepoints
        [self.add_timepoint(tpt) for tpt in effective_timepoints]
        [self.add_contrast(ctst) for ctst in contrasts]

        self._load_data(filepaths, self.complete_cases, self.pool_timepoints)

    @classmethod
    def load(cls, file):
        return pickle.load(open(file, "rb"))

    def save(self, filepaths, append: str = ""):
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

    def _load_family(self, filepaths) -> pd.Series:
        """src_subject_id -> family_id, written by data.load_family_ids()."""
        path = filepaths.get("family")
        if path is None or not Path(path).exists():
            raise FileNotFoundError(
                f"Family IDs not found at {path!r}. Run brain_signature/data.py "
                "(load_family_ids) first: splits are grouped by family so siblings never "
                "fall on both sides of a split."
            )
        return pd.read_parquet(path)["family_id"]

    def _prepare_data(self, df, covars, family=None, targets=["condition"]):
        # need to uniquely index a `bp.Dataset` object
        idx = ["src_subject_id", "eventname", "cond"]
        df = df.reset_index().set_index(idx)

        ds = bp.Dataset(df, targets=targets)
        ds = ds.drop_duplicates(keep="first")

        scopes = self._get_scopes(df, covars)
        for k, v in scopes.items():
            ds.add_scope(v, k, inplace=True)

        ds.ordinalize(["scanner", "site"], inplace=True)
        add_split_groups(ds, family)

        return {"dataset": ds.dropna(), "scopes": scopes}

    def find_complete_cases(self):
        ids = {}
        for contrast in self.contrasts.keys():
            print(f"Processing contrast: {contrast}")
            for timepoint in self.timepoints:
                ds = self.data[timepoint][contrast]["dataset"]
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
        """Hold out the same families in every dataset (see is_test_family)."""
        for timepoint in self.timepoints:
            for contrast in self.contrasts.keys():
                print(f"Splitting {timepoint}/{contrast}")

                ds = add_split_groups(self.data[timepoint][contrast]["dataset"])
                test = is_test_family(split_group_labels(ds), test_prop, random_state)
                if not test.any() or test.all():
                    raise ValueError(
                        f"{timepoint}/{contrast}: the fixed family split leaves no "
                        f"{'test' if not test.any() else 'training'} participants"
                    )
                ds.set_test_split(subjects=ds.index[test], inplace=True)

    def _load(self, condition, filepaths, timepoint=None):

        df = pd.read_parquet(filepaths[condition]).assign(cond=condition)
        if timepoint is not None:
            df = df.query("eventname == @timepoint")
        return df

    def _filter_complete(self):

        for contrast in self.contrasts.keys():
            subjects = self.ids[contrast]  # noqa: F841 (used in .query string)

            for timepoint in self.timepoints:
                ds = self.data[timepoint][contrast]["dataset"]

                self.data[timepoint][contrast]["dataset"] = ds.query("src_subject_id in @subjects")

    def _load_data(self, filepaths, complete_cases=False, pool_timepoints=False):
        covars = self._load_covars(filepaths)
        family = self._load_family(filepaths)

        image = f"imgincl_{self.task_name}_include"  # includes behavior
        # behavior = f'include_{self.task_name}_behavior'

        # join covars, filter for recommended image inclusion
        def prep(df, covars, include_image, include_behavior=None):
            return (
                df.join(covars)
                # .query(f"{include_image} == 1 and {include_behavior} == 1")
                .query(f"{include_image} == 1")
                # .drop(columns=[include_image, include_behavior])
                .drop(columns=include_image)
            )

        def ensure_unique(df, cond1, cond0):
            # Require both conditions to be present within the same wave (eventname),
            # not just anywhere across all waves. This prevents subjects who have
            # cond1 at one wave and cond0 at a different wave from leaking into a
            # given wave's training/evaluation set.
            df_reset = df.reset_index()

            cond1_pairs = set(
                zip(
                    df_reset.query("cond == @cond1")["src_subject_id"],
                    df_reset.query("cond == @cond1")["eventname"],
                )
            )
            cond0_pairs = set(
                zip(
                    df_reset.query("cond == @cond0")["src_subject_id"],
                    df_reset.query("cond == @cond0")["eventname"],
                )
            )
            valid_pairs = cond1_pairs & cond0_pairs

            mask = [
                (s, e) in valid_pairs
                for s, e in zip(df_reset["src_subject_id"], df_reset["eventname"])
            ]
            result = df_reset[mask]

            index_cols = [c for c in df.index.names if c is not None]
            return result.set_index(index_cols) if index_cols else result

        # binarize condition (predictably)
        def binarize(df, cond1, cond0):
            mapping = {cond1: 1, cond0: 0}
            return df.assign(condition=lambda x: (x["cond"].replace(mapping)).astype("category"))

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
                                self._load(cond0, filepaths, timepoint=timepoint),
                            ]
                        )
                        # .pipe(prep, covars, image, behavior)
                        .pipe(prep, covars, image)
                        .pipe(ensure_unique, cond1, cond0)
                        .pipe(binarize, cond1, cond0)
                    )

                    self.data[timepoint][key] = self._prepare_data(df, covars, family=family)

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
                    pd.concat([self._load(cond1, filepaths), self._load(cond0, filepaths)])
                    .pipe(prep, covars, image)
                    .pipe(ensure_unique, cond1, cond0)
                    .pipe(binarize, cond1, cond0)
                )
                self.data["pooled"][key] = self._prepare_data(df, covars, family=family)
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
        param_search = bp.ParamSearch(cv=bp.CV(splits=3, cv_strategy=group_strategy()))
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
        cv = bp.CV(splits=5, n_repeats=1, cv_strategy=group_strategy())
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

        for timepoint, contrast in tasks:
            result = self.fit_model(timepoint=timepoint, contrast=contrast, n_jobs=n_jobs)
            self.model_results[timepoint][contrast] = result

            if save_intermediate:
                self._save_model(timepoint, contrast, filepaths)

    def fit_refit_models(
        self,
        scopes: tuple = ("both", "run1", "run2"),
        n_jobs: int = 1,
        random_state: int = 42,
        overwrite: bool = False,
    ):
        """Refit each timepoint x contrast x scope pipeline once on all training participants.

        The cross-validated fits (fit_all_models) estimate out-of-sample performance;
        this single refit, tuned by the same grouped inner CV, gives the neural signature
        (Haufe map, "both" scope) and, by default, every participant's diff score. The
        run1/run2 refits score the runs separately for the run-to-run ICCs. The test split
        is held out. Existing refits are kept unless overwrite=True.
        """
        self.refit_models = getattr(self, "refit_models", {}) or {}
        for timepoint, contrast in product(self.timepoints, self.contrasts):
            fits = self._refit_scopes(timepoint, contrast)
            for scope in scopes:
                if scope in fits and not overwrite:
                    continue
                print(f"Refitting {self.task_name}/{timepoint}/{contrast}/{scope} on training set")
                fits[scope], _ = self.fit_single_model(
                    timepoint,
                    contrast,
                    scope=scope,
                    n_jobs=n_jobs,
                    random_state=random_state,
                    subjects="train",
                )
            self.refit_models.setdefault(timepoint, {})[contrast] = fits

    def _refit_scopes(self, timepoint: str, contrast: str) -> dict:
        """{scope: estimator} of existing refits; reads the older single-refit layout too."""
        entry = (getattr(self, "refit_models", {}) or {}).get(timepoint, {}).get(contrast, {})
        if "estimator" in entry:  # pickles from before per-scope refits
            return {entry["scope"]: entry["estimator"]}
        return dict(entry)

    def refit_estimator(self, timepoint: str, contrast: str, scope: str = "both"):
        """The training-split refit for one timepoint x contrast x scope."""
        try:
            return self._refit_scopes(timepoint, contrast)[scope]
        except KeyError as e:
            raise RuntimeError(
                f"No {scope} refit for {timepoint}/{contrast}; run fit_refit_models() first."
            ) from e

    def fit_single_model(
        self,
        timepoint: str,
        contrast: str,
        dataset: bp.Dataset = None,
        scope: str = "both",
        n_jobs: int = 1,
        random_state: int = 42,
        subjects: str = "all",
    ):
        """Fit a single hyperparameter-tuned model on the whole (sub-sampled) dataset.

        Unlike fit_model(), this skips the outer bp.evaluate/bp.CV loop entirely: it
        builds the same regression pipeline, then fits it once on 100% of `dataset`
        (BPt's internal ParamSearch still tunes alpha/l1_ratio via its own inner CV).
        Used for sensitivity analyses where only a single point-estimate fit per
        (sample size, repeat) is needed, not a cross-validated evaluation.

        Args:
            timepoint: Timepoint key (used to look up scopes / the default dataset).
            contrast: Contrast key (used to look up scopes / the default dataset).
            dataset: Optional bp.Dataset to fit on instead of self.data[timepoint][contrast]
                (e.g. a subsample produced by subsample_participants()). Must share the
                same scopes as the task's own dataset for this timepoint/contrast.
            scope: Data scope to fit on. Defaults to 'both'.
            n_jobs: Passed to bp.ProblemSpec.
            random_state: Passed to bp.ProblemSpec and used to seed the inner param search.
            subjects: BPt subjects to fit on: "all" (default, used by the sensitivity
                analysis) or "train" (the refit signature; excludes the test split).

        Returns:
            Tuple of (fitted estimator, X) where X is the feature matrix fit on.
        """
        default_dataset, scopes = self.data[timepoint][contrast].values()
        dataset = default_dataset if dataset is None else dataset
        add_split_groups(dataset)  # older pickled datasets predate the group column

        pipe_spec = self._define_regression_pipeline(dataset, scopes)
        # ps.scope must match the columns we actually extract below (dataset[[scope,
        # 'target']]), since get_pipeline() resolves each transformer's column indices
        # against `dataset` restricted to ps.scope (BPt/main/funcs.py:_preproc_pipeline).
        # Leaving ps.scope at its 'all' default resolves indices against every scope
        # (both/run1/run2/covariates) while X below only has the `scope` columns,
        # causing a KeyError inside BPt's internal ScopeObjs index mapping.
        ps = bp.ProblemSpec(n_jobs=n_jobs, random_state=random_state, scope=scope)

        # bp.evaluate() normally resolves these (problem_type, target, scorer, and
        # pipeline internal checks) internally before ever reaching get_pipeline();
        # since we're calling get_pipeline() directly we have to do it ourselves.
        ps = problem_spec_check(problem_spec=ps, dataset=dataset)
        pipe_spec = pipeline_check(pipe_spec)

        estimator = get_pipeline(pipe_spec, ps, dataset)

        ds = dataset[[scope, "target"]]
        X, y = ds.get_Xy(subjects=subjects)

        estimator.fit(X, y)
        return estimator, X

    def get_haufe_features_single_fit(
        self, estimator, X, condition_1: str, condition_0: str
    ) -> pd.Series:
        """Haufe-transformed feature importances for a single fitted estimator.

        Mirrors the Haufe-feature computation in get_neural_signature(), but for a
        single fit_single_model() estimator instead of picking a fold from a
        bp.evaluate() CompareDict.
        """
        # binarize() maps condition_1 -> 1, condition_0 -> 0, so look up the
        # column for class 1 (condition_1) explicitly rather than assuming
        # column order, keeping this oriented condition_1 - condition_0 like
        # _get_predictions() and get_avg_activation().
        y_pred = estimator.predict_proba(X)[:, class_1_index(estimator)]
        haufe_features = haufe_transform(np.asarray(X), y_pred)
        return pd.Series(haufe_features, index=[x.replace("_all", "") for x in X.columns])

    def strip_index_names(
        self, data: Union[pd.DataFrame, pd.Series], names: List[str]
    ) -> Union[pd.DataFrame, pd.Series]:
        """Remove strings from index names."""

        def _remove_substrings(text: str, substrings: List[str]) -> str:
            """Remove all occurrences of substrings from text."""
            for substring in substrings:
                text = text.replace(substring, "")
            return text

        data.index = [_remove_substrings(str(idx), names) for idx in data.index]
        return data

    def get_best_model(self, res, metric: str = "roc_auc") -> Tuple:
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

    def _get_predictions(
        self, best_model, X: pd.DataFrame, y: np.ndarray, condition_1: str, condition_0: str
    ) -> pd.DataFrame:
        """Generate and format predictions from the best model."""
        colname = f"pred_{condition_1}"
        preds = best_model.predict_proba(X)[:, 1]
        preds_df = pd.DataFrame(preds, columns=[colname], index=X.index)

        # Pivot predictions and calculate difference
        preds_pivot = preds_df.reset_index().pivot(
            index=["src_subject_id", "eventname"], columns="cond", values=colname
        )
        preds_pivot["diff"] = preds_pivot[condition_1] - preds_pivot[condition_0]

        return preds_pivot

    def _process_feature_importance(
        self,
        coefs: pd.DataFrame,
        X: pd.DataFrame,
        train_subjects: List,
        scopes_values: List[str],
        return_avg: bool,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Process feature importance using Haufe transformation."""
        # Filter for relevant columns
        coef_cols = [c for c in coefs.columns if "tfmri" in c]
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

        def _pivot_results(
            df: pd.DataFrame,
            idx: str = "cv_fold",
            id_var: str = "cv_fold",
            var_name: str = "variable",
        ) -> pd.DataFrame:
            """Pivot dataframe for cross-validation results."""
            return (
                df.reset_index(names=idx)
                .dropna(axis=1, how="all")
                .melt(id_vars=[id_var], var_name=var_name)
                .sort_values("variable")
                .set_index(["cv_fold", "variable"])
            )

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

    def get_neural_signature(
        self,
        res,
        scope: str,
        condition_1: str,
        condition_0: str,
        model_idx="best",
        metric: str = "roc_auc",
        return_avg: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Return feature importance score from fitted BPt object.

        Args:
            res: Fitted neural signature model with _dataset, train_subjects,
                scores, estimators, and get_fis() method.
            scope: Scope for data extraction.
            condition_0:
            condition_1:
            model_idx: "best" or integer index for validation fold
            metric: Scoring metric to maximize for model selection. Defaults to 'roc_auc'.
            return_avg: Whether to return averaged results. Defaults to True.

        Returns:
            Tuple of (coefficients, haufe_features, predictions)
        """
        # Define scope mappings
        scopes = {"both": "all_", "run1": "run1_", "run2": "run2_"}

        # Extract and prepare data
        ds = res._dataset[[scope, "target"]]
        X, y = ds.get_Xy()
        y = np.where(y > 0, condition_1, condition_0)
        train_subjects = res.train_subjects

        # model switching logic
        if isinstance(model_idx, int):
            eval_model = res.estimators[model_idx]

        elif isinstance(model_idx, str):
            if model_idx != "best":
                logger.warning("`model_idx` value not recognized. defaulting to 'best'")
            eval_model, eval_model_idx = self.get_best_model(res, metric)

        # Generate predictions
        predictions = self._get_predictions(eval_model, X, y, condition_1, condition_0)

        # best model Haufe-transformed FIS
        # binarize() maps condition_1 -> 1, condition_0 -> 0, so look up the
        # column for class 1 (condition_1) explicitly rather than assuming
        # column order, keeping this oriented condition_1 - condition_0 like
        # _get_predictions() and get_avg_activation().
        y_pred = eval_model.predict_proba(X)[:, class_1_index(eval_model)]
        haufe_features = haufe_transform(np.asarray(X), y_pred)
        haufe_features = pd.Series(
            haufe_features, index=[x.replace("_all", "") for x in X.columns]
        )

        # Process feature importance

        if return_avg:
            coefs = res.get_fis()
        else:
            if isinstance(model_idx, int):
                fis_idx = model_idx + 1
            else:
                fis_idx = eval_model_idx + 1
            coefs = pd.DataFrame(res.get_fis(fis_idx)).T

        processed_coefs = self._process_feature_importance(
            coefs, X, train_subjects, list(scopes.values()), return_avg
        )

        return processed_coefs, haufe_features, predictions

    def get_oof_predictions(
        self, res, scope: str, condition_1: str, condition_0: str
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Prediction scores where no participant is scored by a model that saw them.

        Training participants are scored by the CV fold model that held them out
        (averaged over folds if CV is repeated). Participants outside every
        validation fold (the test split) are scored by the mean of all fold models.
        Requires participant-grouped CV, so both of a participant's condition rows
        are held out by the same fold.

        Returns:
            (predictions, source): predictions has the same shape as
            _get_predictions() (one column per condition plus "diff");
            source maps (src_subject_id, eventname) -> "oof" or "test".
        """
        X, _ = res._dataset[[scope, "target"]].get_Xy()
        total = pd.Series(0.0, index=X.index)
        count = pd.Series(0, index=X.index)

        for estimator, val in zip(res.estimators, res.val_subjects):
            mask = X.index.isin(list(val))
            if mask.any():
                proba = estimator.predict_proba(X[mask])[:, class_1_index(estimator)]
                total[mask] += proba
                count[mask] += 1

        unseen = (count == 0).to_numpy()
        if unseen.any():
            total[unseen] = np.mean(
                [est.predict_proba(X[unseen])[:, class_1_index(est)] for est in res.estimators],
                axis=0,
            )
            count[unseen] = 1

        preds = self._pivot_diff(total / count, condition_1, condition_0)

        source = (
            pd.Series(unseen, index=X.index)
            .groupby(["src_subject_id", "eventname"])
            .max()
            .map({True: "test", False: "oof"})
            .rename("source")
        )
        return preds, source

    @staticmethod
    def _pivot_diff(proba: pd.Series, condition_1: str, condition_0: str) -> pd.DataFrame:
        """Row-level P(condition_1) -> one row per participant-visit, plus diff = c1 - c0."""
        colname = f"pred_{condition_1}"
        preds = (
            proba.rename(colname)
            .reset_index()
            .pivot(index=["src_subject_id", "eventname"], columns="cond", values=colname)
        )
        preds["diff"] = preds[condition_1] - preds[condition_0]
        return preds

    def get_refit_predictions(
        self,
        timepoint: str,
        contrast: str,
        condition_1: str,
        condition_0: str,
        scope: str = "both",
    ) -> pd.DataFrame:
        """Every participant scored by the training-split refit (in-sample for training).

        Same shape as get_oof_predictions(). compute_scoring_checks() shows how closely
        these agree with out-of-fold scores.
        """
        estimator = self.refit_estimator(timepoint, contrast, scope)
        X, _ = self.data[timepoint][contrast]["dataset"][[scope, "target"]].get_Xy()
        proba = pd.Series(estimator.predict_proba(X)[:, class_1_index(estimator)], index=X.index)
        return self._pivot_diff(proba, condition_1, condition_0)

    def get_refit_neural_signature(
        self, timepoint: str, contrast: str, condition_1: str, condition_0: str
    ) -> Tuple[pd.Series, float]:
        """Haufe map from the training-set refit, and the refit's test-set ROC AUC."""
        scope = "both"
        estimator = self.refit_estimator(timepoint, contrast, scope)
        ds = self.data[timepoint][contrast]["dataset"][[scope, "target"]]

        X_train, _ = ds.get_Xy(subjects="train")
        haufe_features = self.get_haufe_features_single_fit(
            estimator, X_train, condition_1, condition_0
        )

        test_auc = np.nan
        if ds._get_test_subjects() is not None and len(ds.test_subjects) > 0:
            X_test, y_test = ds.get_Xy(subjects="test")
            if len(np.unique(y_test)) == 2:
                proba = estimator.predict_proba(X_test)[:, class_1_index(estimator)]
                test_auc = roc_auc_score(y_test.astype(float), proba)

        return haufe_features, test_auc

    def compute_scoring_checks(self, scope: str = "both") -> pd.DataFrame:
        """How much it matters that diff scores are out-of-fold rather than from the refit.

        Per timepoint x contrast:
          - weight stability: correlations among the CV fold models' Haufe maps (each on its
            own training rows), and of each fold map with the refit map;
          - score agreement: correlation of out-of-fold and refit diff scores, and the SD
            ratio refit/out-of-fold (above 1 = refit's in-sample scores more spread out),
            on the training split (refit in-sample) and the test split (both held out).
        Summary statistics only. Needs fitted CV models and fit_refit_models().
        """
        rows = []
        for timepoint, (contrast, tag) in product(self.timepoints, self.contrasts.items()):
            condition_0 = f"{self.task_name}_{tag[1]}"
            condition_1 = f"{self.task_name}_{tag[0]}"
            res = self.model_results[timepoint][contrast][scope]
            X, _ = res._dataset[[scope, "target"]].get_Xy()

            fold_maps = [
                self.get_haufe_features_single_fit(
                    est, X[X.index.isin(list(train))], condition_1, condition_0
                )
                for est, train in zip(res.estimators, res.train_subjects)
            ]
            refit_map, _ = self.get_refit_neural_signature(
                timepoint, contrast, condition_1, condition_0
            )
            fold_r = [a.corr(b) for i, a in enumerate(fold_maps) for b in fold_maps[i + 1 :]]
            refit_r = [m.corr(refit_map) for m in fold_maps]

            oof, source = self.get_oof_predictions(res, scope, condition_1, condition_0)
            refit = self.get_refit_predictions(timepoint, contrast, condition_1, condition_0)
            both = pd.DataFrame(
                {"oof": oof["diff"], "refit": refit["diff"], "source": source}
            ).dropna()
            train, test = both[both["source"] == "oof"], both[both["source"] == "test"]

            rows.append(
                {
                    "task": self.task_name,
                    "timepoint": timepoint,
                    "contrast": contrast,
                    "fold_map_r_min": min(fold_r),
                    "fold_map_r_mean": float(np.mean(fold_r)),
                    "fold_refit_map_r_min": min(refit_r),
                    "fold_refit_map_r_mean": float(np.mean(refit_r)),
                    "score_r_train": train["oof"].corr(train["refit"]),
                    "score_sd_ratio_train": train["refit"].std() / train["oof"].std(),
                    "score_r_test": test["oof"].corr(test["refit"]),
                    "n_train": len(train),
                    "n_test": len(test),
                }
            )
        self.scoring_checks = pd.DataFrame(rows)
        return self.scoring_checks

    def _score_source(self) -> str:
        source = getattr(self, "score_source", "refit")
        if source not in ("refit", "oof"):
            raise ValueError(f"Unknown score source {source!r}")
        return source

    def _signature_method(self, method: str | None = None) -> str:
        method = method or getattr(self, "signature_method", "best_fold")
        if method not in ("refit", "best_fold"):
            raise ValueError(f"Unknown signature method {method!r}")
        return method

    def compute_neural_signature(self, scope="both", method: str | None = None):
        """Neural signature, prediction scores and feature weights per timepoint x contrast.

        method="refit" (default for new models): Haufe map from fit_refit_models(); diff
        scores in "predictions" come from the refit (score_source="refit", default) or the
        out-of-fold CV models ("oof"), with the other kept as "{source}_predictions" for
        sensitivity analyses, and "split" marking train/test participants.
        method="best_fold": legacy behavior, where the best CV fold supplies both.
        """
        method = self._signature_method(method)
        source = self._score_source()

        if not hasattr(self, "neural_signature"):
            setattr(self, "neural_signature", {})

        for timepoint in self.timepoints:
            self.neural_signature[timepoint] = {}

            for contrast, tag in self.contrasts.items():
                # first in tag is "1"
                condition_0 = f"{self.task_name}_{tag[1]}"
                condition_1 = f"{self.task_name}_{tag[0]}"

                comp_res = self.model_results[timepoint][contrast][scope]

                features, haufe_features, predictions = self.get_neural_signature(
                    comp_res, scope, condition_1, condition_0
                )
                entry = {"method": method, "features": features}

                if method == "refit":
                    haufe_features, entry["refit_test_auc"] = self.get_refit_neural_signature(
                        timepoint, contrast, condition_1, condition_0
                    )
                    oof, split = self.get_oof_predictions(
                        comp_res, scope, condition_1, condition_0
                    )
                    refit = self.get_refit_predictions(
                        timepoint, contrast, condition_1, condition_0, scope
                    )
                    predictions = refit if source == "refit" else oof
                    other = "oof" if source == "refit" else "refit"
                    entry[f"{other}_predictions"] = oof if other == "oof" else refit
                    entry["score_source"] = source
                    entry["split"] = split.map({"oof": "train", "test": "test"}).rename("split")

                entry["haufe_features"] = haufe_features
                entry["predictions"] = predictions
                self.neural_signature[timepoint][contrast] = entry

    def get_signature_std(self, timepoint: str, contrast: str, scope: str = "both") -> pd.Series:
        """Per-feature SD of the Haufe signature across CV folds."""
        tag = self.contrasts[contrast]

        # first in tag is "1"
        condition_0 = f"{self.task_name}_{tag[1]}"
        condition_1 = f"{self.task_name}_{tag[0]}"

        res = self.model_results[timepoint][contrast][scope]

        coefs = pd.DataFrame()
        for i in range(len(res.estimators)):
            _, haufe_features, _ = self.get_neural_signature(
                res, scope, condition_1, condition_0, model_idx=i
            )
            coefs = pd.concat([coefs, haufe_features.rename(i)], axis=1)

        return coefs.agg("std", axis=1)

    def write_neural_signature(self, savepath: str = "../data/exported/"):

        fpath = Path(savepath).joinpath(self.task_name)

        # Complete-case models share timepoint/contrast names with the full-sample
        # models; without a distinct suffix they overwrite the full-sample exports.
        suffix = "_complete_cases" if getattr(self, "complete_cases", False) else ""

        for timepoint in self.timepoints:
            # clean timepoint underscores
            split = timepoint.split("_")
            if len(split) > 1:
                tpt = split[0]
                if len(tpt) == 1:
                    tpt = f"year{tpt}"
            else:
                tpt = timepoint

            for contrast in self.contrasts:
                fstem = fpath.joinpath(f"{self.task_name}_{contrast}_{tpt}{suffix}")
                fstem.mkdir(parents=True, exist_ok=True)

                res = self.neural_signature[timepoint][contrast]

                # tables (features, haufe_features, predictions, prediction_source) get a
                # CSV each; scalars (method, refit_test_auc) go together in metadata.csv
                metadata = {}
                for key, value in res.items():
                    if hasattr(value, "to_csv"):
                        value.to_csv(fstem.joinpath(f"{key}.csv"))
                    else:
                        metadata[key] = value
                if metadata:
                    pd.Series(metadata, name="value").to_csv(fstem.joinpath("metadata.csv"))

    def get_avg_activation(
        self,
        timepoint: str,
        contrast: str,
        scope="both",
        return_avg=True,
        subjects: list[str] | None = None,
    ) -> pd.Series:

        # Define scope mappings
        scopes = {"both": "all_", "run1": "run1_", "run2": "run2_"}

        contrasts = self.contrasts[contrast]
        cond1 = f"{self.task_name}_{contrasts[0]}"
        cond0 = f"{self.task_name}_{contrasts[1]}"
        df = self.data[timepoint][contrast]["dataset"][scope]

        if subjects is not None:
            df = df[df.index.get_level_values("src_subject_id").isin(subjects)]

        def subset_condition(df, cond: str):
            return (
                df.reset_index()
                .query("cond == @cond")
                .drop(columns=["cond"])
                .set_index(["src_subject_id", "eventname"])
            )

        def cohen_d(df):
            return df.mean() / df.std()

        df1, df2 = df.pipe(subset_condition, cond1).align(df.pipe(subset_condition, cond0))

        contrast = df1.subtract(df2).pipe(
            strip_names, [scopes[scope]], set_index=False, reset_index=False
        )

        if return_avg:
            return contrast.pipe(cohen_d)
        else:
            return contrast

    def _get_icc_data(
        self,
        contrast: str,
        mode: Literal["run", "timepoint"] = "run",
        timepoint: str | None = None,  # required if mode="run"
        timepoints: tuple[str, ...] | list[str] = None,  # required if mode="timepoint"
        subjects: list[str] | None = None,  # optional: restrict to a subset of subjects
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Build the long-form ns_df and brain_df DataFrames used for ICC computation."""
        tag = self.contrasts[contrast]
        condition_0 = f"{self.task_name}_{tag[1]}"
        condition_1 = f"{self.task_name}_{tag[0]}"

        # Define the two sessions to compare
        if mode == "run":
            sessions = [("run1", timepoint, "run1"), ("run2", timepoint, "run2")]
        else:
            sessions = [(tp, tp, "both") for tp in timepoints]

        ns_df, brain_df = pd.DataFrame(), pd.DataFrame()
        idx = ["src_subject_id", "eventname"]

        # score each session the same way as the signature's own diff scores
        legacy = self._signature_method() != "refit"
        source = self._score_source()

        for sess_id, tp, run in sessions:
            res = self.model_results[tp][contrast][run]
            if not legacy and source == "refit":
                predictions = self.get_refit_predictions(
                    tp, contrast, condition_1, condition_0, scope=run
                )
            elif not legacy:
                predictions, _ = self.get_oof_predictions(res, run, condition_1, condition_0)
            else:
                _, _, predictions = self.get_neural_signature(
                    scope=run, res=res, condition_1=condition_1, condition_0=condition_0
                )
            ns_df = pd.concat(
                [
                    ns_df,
                    predictions.reset_index()
                    .melt(id_vars=idx, value_vars="diff")
                    .assign(session=sess_id),
                ]
            )
            brain_df = pd.concat(
                [
                    brain_df,
                    self.get_avg_activation(tp, contrast, run, return_avg=False)
                    .reset_index()
                    .melt(id_vars=idx)
                    .assign(session=sess_id),
                ]
            )

        if subjects is not None:
            ns_df = ns_df[ns_df["src_subject_id"].isin(subjects)]
            brain_df = brain_df[brain_df["src_subject_id"].isin(subjects)]

        # Filter to subjects with complete data across all sessions
        session_ids = [s[0] for s in sessions]
        for df_name, df in [("ns", ns_df), ("brain", brain_df)]:
            complete = set.intersection(
                *[set(df[df["session"] == s]["src_subject_id"]) for s in session_ids]
            )
            if df_name == "ns":
                ns_df = ns_df[ns_df["src_subject_id"].isin(complete)]
            else:
                brain_df = brain_df[brain_df["src_subject_id"].isin(complete)]

        return ns_df, brain_df

    def _get_icc(
        self,
        contrast: str,
        mode: Literal["run", "timepoint"] = "run",
        timepoint: str | None = None,  # required if mode="run"
        timepoints: tuple[str, ...] | list[str] = None,  # required if mode="timepoint"
        subjects: list[str] | None = None,  # optional: restrict to a subset of subjects
    ):
        ns_df, brain_df = self._get_icc_data(
            contrast=contrast,
            mode=mode,
            timepoint=timepoint,
            timepoints=timepoints,
            subjects=subjects,
        )

        # When data contains multiple timepoints per subject (pooled models), each
        # subject×session cell has >1 row — one per eventname. sumsq_icc expects
        # exactly one observation per (subject, session) pair, so we use a composite
        # key to treat each (subject, timepoint) as an independent unit.
        multi_tpt = (ns_df.groupby(["src_subject_id", "session"]).size() > 1).any()
        if multi_tpt:
            ns_df = ns_df.copy()
            brain_df = brain_df.copy()
            ns_df["_subject_key"] = ns_df["src_subject_id"] + "_" + ns_df["eventname"]
            brain_df["_subject_key"] = brain_df["src_subject_id"] + "_" + brain_df["eventname"]
            sub_var = "_subject_key"
        else:
            sub_var = "src_subject_id"

        def sumsq_single(df: pd.DataFrame):
            return sumsq_icc(df, sub_var=sub_var, sess_var="session", value_var="value")[0]

        icc, lower, upper, *_ = sumsq_icc(
            ns_df, sub_var=sub_var, sess_var="session", value_var="value"
        )
        meta = dict(contrast=contrast, timepoint=timepoint or "all_timepoints")

        ns_icc = pd.DataFrame({"icc": icc, "lower": lower, "upper": upper}, index=[0]).assign(
            **meta
        )
        brain_icc = (
            brain_df.groupby("variable")
            .apply(sumsq_single)
            .pipe(pd.DataFrame)
            .set_axis(["icc"], axis=1)
            .assign(**meta)
        )
        return {"ns_icc": ns_icc, "brain_icc": brain_icc}

    def compute_iccs(
        self, mode: Literal["run", "timepoint"] = "run", subjects: list[str] | None = None
    ):

        ns_iccs = pd.DataFrame()
        brain_iccs = pd.DataFrame()

        if mode == "run":
            for timepoint in self.timepoints:
                for contrast in self.contrasts:
                    iccs = self._get_icc(
                        contrast=contrast, mode="run", timepoint=timepoint, subjects=subjects
                    )
                    ns_iccs = pd.concat([ns_iccs, iccs["ns_icc"]])
                    brain_iccs = pd.concat([brain_iccs, iccs["brain_icc"]])
        else:
            for contrast in self.contrasts:
                iccs = self._get_icc(
                    contrast=contrast,
                    mode="timepoint",
                    timepoints=self.timepoints,
                    subjects=subjects,
                )
                ns_iccs = pd.concat([ns_iccs, iccs["ns_icc"]])
                brain_iccs = pd.concat([brain_iccs, iccs["brain_icc"]])

        self.icc["ns_iccs"] = ns_iccs
        self.icc["brain_iccs"] = brain_iccs


BEHAVIOR_NON_PREDICTOR_SCOPES = ("covariates", "dependent_vars", "family")


def behavioral_covariates(covariates: pd.DataFrame, names: list, task_name: str) -> pd.DataFrame:
    """The behavioral models' covariate columns, in the order given by ``names``.

    "motion" means the task's own mean head motion column (``{task_name}_motion``) and
    is returned under the name "motion". Raises if a named covariate is missing, so a
    covariate can't drop out of the models unnoticed.
    """
    columns = {n: f"{task_name}_motion" if n == "motion" else n for n in names}
    missing = [c for c in columns.values() if c not in covariates.columns]
    if missing:
        raise KeyError(f"behavioral covariates not found: {', '.join(missing)}")
    return covariates[list(columns.values())].set_axis(list(columns), axis=1)


def _standardize(x: pd.Series) -> pd.Series:
    return (x - x.mean()) / x.std(ddof=0)


def fit_association(
    y: pd.Series,
    x: pd.Series,
    covariates: pd.DataFrame,
    groups: pd.Series,
    min_n: int = 30,
    label: str = "",
) -> dict | None:
    """Coefficient of one predictor for one outcome, adjusted for covariates and family.

    Uses only rows with the outcome, the predictor and every covariate present. The
    outcome (if continuous) and the predictor are z-scored on those rows; categorical
    covariates become indicators (first level dropped), and indicators with no variation
    in those rows are dropped. Continuous outcome: linear mixed model with a family random
    intercept. Binary (categorical) outcome: logistic regression with family-clustered
    standard errors; the coefficient is a log-odds ratio. Returns None (with a warning) if
    there are too few rows or the fit fails.
    """
    keep = y.notna() & x.notna() & covariates.notna().all(axis=1) & groups.notna()
    if keep.sum() < min_n:
        print(f"WARNING: skipping fit [{label}]: {keep.sum()} complete rows")
        return None

    binary = pd.api.types.is_categorical_dtype(y)
    y_fit = y[keep].cat.codes.astype(float) if binary else _standardize(y[keep])
    predictor = _standardize(x[keep]).rename("predictor")

    design = pd.get_dummies(covariates[keep], drop_first=True, dtype=float)
    design = design.loc[:, design.std(ddof=0) > 0]
    design = sm.add_constant(predictor.to_frame().join(design), has_constant="add")

    try:
        if binary:
            mod = sm.Logit(y_fit, design).fit(
                disp=False,
                cov_type="cluster",
                cov_kwds={"groups": pd.factorize(groups[keep])[0]},
            )
        else:
            mod = fit_family_lme(y_fit, design, groups[keep])
    except Exception as e:  # singular design, separation, ...
        print(f"WARNING: skipping fit [{label}]: {e}")
        return None

    ci_low, ci_high = mod.conf_int().loc["predictor"]
    return {
        "predictor": x.name,
        "coef": mod.params["predictor"],
        "se": mod.bse["predictor"],
        "pvalue": mod.pvalues["predictor"],
        "ci_low": ci_low,
        "ci_high": ci_high,
        "aic": mod.aic,
        "bic": mod.bic,
        "n": int(keep.sum()),
    }


class BehaviorModel:
    def __init__(self, BaseTask, filepaths: dict = None, parameters: dict = None):
        self.__dict__.update(vars(BaseTask))
        self.pool_timepoints = getattr(self, "pool_timepoints", False)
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
        self.model_data["behavioral"] = pd.read_parquet(filepaths["behavioral"])

        # add task-related behavior
        task_targets = parameters[f"{self.task_name}_behavioral_targets"]
        task_specific_behavioral = (
            pd.read_parquet(filepaths["task_specific_behavioral"])
            .filter(task_targets)
            .reset_index()
        )
        absent = [t for t in task_targets if t not in task_specific_behavioral.columns]
        if absent:
            print(f"WARNING: task outcomes not in task_specific_behavioral: {', '.join(absent)}")

        idx = ["src_subject_id", "eventname"]
        self.model_data["behavioral"] = (
            self.model_data["behavioral"]
            .reset_index()
            .merge(
                task_specific_behavioral, on=idx, how="right"
            )  # limit to pts with task-related data
            .set_index(idx)
        )

        def convert_binary_to_categorical(df):
            # min==0/max==1 alone also matches continuous proportions (e.g. accuracy
            # rates) that happen to include a subject at 0% or 100% -- require exactly
            # two distinct values so only genuinely binary variables get recoded.
            numeric_cols = df.select_dtypes(include=["number"]).columns
            binary_cols = numeric_cols[df[numeric_cols].nunique() == 2]
            return df.assign(**{col: df[col].astype("category") for col in binary_cols})

        # ensure numeric, categorical as scategorical
        self.model_data["behavioral"] = (
            self.model_data["behavioral"].astype("float").pipe(convert_binary_to_categorical)
        )

        family = BaseTask._load_family(self, filepaths)

        self.data = {}
        for timepoint in self.timepoints:
            self.data[timepoint] = {}

            for contrast in self.contrasts.items():
                self.data[timepoint][contrast[0]] = self._prepare_data(
                    timepoint, contrast, parameters, family
                )

        self.model_data = {}

    def _prepare_data(self, timepoint, contrast, parameters, family, na_thresh=0.85):
        """One participant-visit per row; brain, behavior and covariates for one contrast.

        Rows are not dropped here: each association model drops only the rows missing its
        own outcome, predictor or covariates (see fit_lme). Brain and covariate columns
        missing in more than 1 - na_thresh of rows are dropped; outcomes are kept however
        sparse, since each outcome's models use only its own rows. The "family" scope holds
        each row's family ID (participants without one are their own family).
        """

        def filter_timepoint(df, timepoint):
            return (
                df.reset_index()
                .query("eventname == @timepoint")
                .set_index(["src_subject_id", "eventname"])
            )

        # For pooled models, brain data spans all timepoints; anchor behavioral
        # outcomes and brain predictors to the final available timepoint.
        behavioral_timepoint = parameters["timepoints"][-1] if timepoint == "pooled" else timepoint

        model_data = self.model_data[timepoint][contrast[0]]["dataset"]

        # nuisance covariates
        covars_df, _ = self._split_df(model_data["covariates"], contrast)
        covars_df = behavioral_covariates(
            covars_df, parameters["behavioral_covars"], self.task_name
        )

        # neural signature
        nsig = self.neural_signature[timepoint][contrast[0]]
        nsig_diff = nsig["predictions"].filter(items=["diff"])  # "difference" score

        # ROI Beta weights
        contrast_df = self._make_contrast(*self._split_df(model_data[["both"]], contrast))

        # For pooled: filter all brain/neural DataFrames to behavioral_timepoint
        # so each subject contributes exactly one row before joining with behavior.
        if timepoint == "pooled":
            covars_df = filter_timepoint(covars_df, behavioral_timepoint)
            contrast_df = filter_timepoint(contrast_df, behavioral_timepoint)
            nsig_diff = filter_timepoint(nsig_diff, behavioral_timepoint)

        # behavioral targets (always from behavioral_timepoint)
        behavioral_df = self.model_data["behavioral"].pipe(filter_timepoint, behavioral_timepoint)

        scopes = {
            "contrast_rois": list(contrast_df),
            "nsig_diff": list(nsig_diff),
            "covariates": list(covars_df),
            "dependent_vars": list(behavioral_df),
        }

        df = (
            contrast_df.join(behavioral_df)
            .join(covars_df)
            .join(nsig_diff)
            .pipe(pd.DataFrame)  # may still be bp.Dataset object
            .apply(self.clean_categorical)
            .pipe(self._drop_duplicates)
        )
        sparse = [
            c
            for c in df.columns[df.notna().mean() < na_thresh]
            if c not in scopes["dependent_vars"]
        ]
        if sparse:
            print(
                f"{timepoint}/{contrast[0]}: dropping {len(sparse)} brain/covariate columns "
                f"missing in more than {1 - na_thresh:.0%} of rows: {', '.join(sparse)}"
            )
        collection = self._assemble_predictors(df.drop(columns=sparse), scopes)
        subjects = collection["covariates"].index.get_level_values("src_subject_id")
        families = pd.Series(subjects.map(family), index=collection["covariates"].index)
        own = pd.Series(subjects, index=families.index)  # no family ID: own family
        collection["family"] = families.astype(object).fillna(own)
        return collection

    def _assemble_predictors(self, df: pd.DataFrame, scopes: dict):
        collection = {}

        for scope, data in scopes.items():
            data = [d for d in data if d in list(df)]

            collection[scope] = df[data]

        return collection

    def _split_df(self, df, contrast):

        key1 = f"{self.task_name}_{contrast[1][0]}"
        key0 = f"{self.task_name}_{contrast[1][1]}"

        c1 = df.loc[slice(None), slice(None), key1, :]
        c0 = df.loc[slice(None), slice(None), key0, :]

        return c1, c0

    def _drop_duplicates(self, df: pd.DataFrame, idx=["src_subject_id", "eventname"]):
        return df.reset_index().drop_duplicates(subset=idx).set_index(idx)

    def _make_contrast(self, c1, c0):

        def _strip_names(df):
            df.columns = [c.replace("_all_", "_") for c in df.columns]
            return df

        return _strip_names(c1) - _strip_names(c0)

    def clean_categorical(self, x: pd.Series, categories=["555", "888"]):

        if pd.api.types.is_categorical_dtype(x):
            for category in categories:
                if category in x.cat.categories:
                    x = x.remove_categories(category)
        return x

    def fit_behavioral_models(self, n_jobs: int = -1):
        """Fit every timepoint x contrast; dependent variables run in parallel via joblib."""

        for timepoint in self.timepoints:
            self.model_results[timepoint] = {}

            for contrast in self.contrasts:
                self.model_results[timepoint][contrast] = {}

                self.fit_lme(timepoint, contrast, n_jobs=n_jobs)

        _ = self.get_model_summary()

    def fit_lme(self, timepoint: str, contrast: str, n_jobs=-1):
        """Associations of each predictor with each outcome, one model per pair.

        For every outcome and every predictor column of every predictor scope
        (``nsig_diff``: the signature score; ``contrast_rois``: one ROI at a time), fit

            z(outcome) ~ z(predictor) + covariates + (1 | family)

        on the rows that have that outcome, that predictor and the covariates. Continuous
        outcomes use a linear mixed model with a family random intercept (maximum
        likelihood; brain_signature.family_lme). Binary outcomes use logistic
        regression with family-clustered standard errors. Only the predictor's coefficient
        is kept: results[scope] is a list, one {"coefs": DataFrame} per outcome, with one
        row per predictor.
        """
        data_scopes = self.data[timepoint][contrast]
        groups = data_scopes["family"]
        outcomes = data_scopes["dependent_vars"]
        predictor_scopes = {
            k: v for k, v in data_scopes.items() if k not in BEHAVIOR_NON_PREDICTOR_SCOPES
        }

        def fit_outcome(dep_var, scope):
            label = f"{timepoint} / {contrast} / {scope} / {dep_var}"
            if outcomes[dep_var].notna().sum() < 30:
                print(f"WARNING: skipping [{label}]: outcome has fewer than 30 values")
                return {"coefs": pd.DataFrame()}
            rows = [
                fit_association(
                    outcomes[dep_var],
                    predictor_scopes[scope][predictor],
                    data_scopes["covariates"],
                    groups,
                    label=f"{label} / {predictor}",
                )
                for predictor in predictor_scopes[scope]
            ]
            coefs = pd.DataFrame([r for r in rows if r is not None])
            return {"coefs": coefs.assign(dep_var=dep_var, scope=scope) if len(coefs) else coefs}

        for scope in predictor_scopes:
            self.model_results[timepoint][contrast][scope] = Parallel(n_jobs=n_jobs)(
                delayed(fit_outcome)(dep_var, scope) for dep_var in outcomes
            )

    def get_model_summary(self):

        for timepoint in self.timepoints:
            self.model_summary[timepoint] = {}

            for contrast in self.contrasts:
                self.model_summary[timepoint][contrast] = {}

                res = pd.DataFrame()
                tpt_cont = self.model_results[timepoint][contrast]

                for scope in tpt_cont.keys():
                    for item in tpt_cont[scope]:
                        res = pd.concat([res, item["coefs"]])
                self.model_summary[timepoint][contrast] = res

        return self.model_summary


class LongModel:
    def __init__(self, BaseTask, filepaths: dict = None):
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
                .set_axis(["haufe_transform"], axis=1)
                .reset_index(names=["feature"])
                .assign(eventname=timepoint)
            )

        for contrast in self.contrasts:
            self.data[contrast] = {"ind": pd.DataFrame(), "group": pd.DataFrame()}

            for timepoint in self.timepoints:
                covars = self.model_data[timepoint][contrast]["dataset"]["covariates"]
                covars = covars.drop_duplicates()

                nsig = self.neural_signature[timepoint][contrast]
                ind = nsig["predictions"]
                group = reshape_features(nsig["haufe_features"], timepoint)

                self.data[contrast]["ind"] = pd.concat(
                    [self.data[contrast]["ind"], ind.join(covars)]
                )

                self.data[contrast]["group"] = pd.concat([self.data[contrast]["group"], group])

            self.data[contrast]["ind"].reset_index(inplace=True)

    def fit_all_models(self):
        for contrast in self.contrasts:
            self.fit_ind_lme(contrast)
            self.fit_group_slope_model(contrast)

    def fit_ind_lme(
        self, contrast: str, tpt_ref="baseline_year_1_arm_1", sex_ref=1, re_struct="subject"
    ):
        """
        re_struct: 'subject' | 'nested' | 'slopes'
        """

        def _define_baseline_age(df):
            df = df.set_index("src_subject_id")
            return (
                df.query("eventname == 'baseline_year_1_arm_1'")
                .filter(["age"])
                .rename(columns={"age": "baseline_age"})
                .join(df)
                .reset_index()
            )

        sex_var = f"C(sex, Treatment(reference='{sex_ref}'))"
        tpt_var = f"C(eventname, Treatment(reference='{tpt_ref}'))"
        motion_var = f"{self.task_name}_motion"

        df = (
            self.data[contrast]["ind"]
            .pipe(_define_baseline_age)
            .dropna(subset=["diff", motion_var, "sex", "eventname", "baseline_age"])
            .reset_index(drop=True)
        )
        # Mean-centered, so the intercept is the score at the average baseline age.
        df["baseline_age"] = df["baseline_age"] - df["baseline_age"].mean()

        fm = f"diff ~ {tpt_var} + baseline_age + {sex_var} + {motion_var}"

        if re_struct == "subject":
            mod = smf.mixedlm(fm, data=df, groups="src_subject_id", re_formula="1")

        elif re_struct == "nested":
            # site-level random intercepts, subject nested within
            mod = smf.mixedlm(
                fm,
                data=df,
                groups="site",
                re_formula="1",
                vc_formula={"src_subject_id": "0+C(src_subject_id)"},
            )

        elif re_struct == "slopes":
            mod = smf.mixedlm(
                fm,
                data=df,
                groups="src_subject_id",
                vc_formula={"src_subject_id": "0+C(src_subject_id)"},
                re_formula="~eventname",
            )

        self.long_individual_models[contrast] = mod.fit(reml=False)

    def fit_group_slope_model(self, contrast: str):

        def fit_ols(df):
            ref = "baseline_year_1_arm_1"
            fm = f"haufe_transform ~ C(eventname, Treatment('{ref}'))"

            return smf.ols(fm, data=df).fit()

        self.long_group_models[contrast] = (
            self.data[contrast]["group"]
            .groupby("feature")
            .apply(fit_ols)
            .reset_index()
            .set_axis(["feature", "models"], axis=1)
            .assign(
                slope=lambda x: x["models"].apply(lambda m: m.params[-1])
                # p_slope=lambda x: x['models'].apply(lambda m: m.pvalues[-1])
            )
        )
