import textwrap
import warnings

import BPt as bp
import matplotlib
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import make_axes
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import neurotools.plotting as ntp
from neurotools.plotting.ref import SurfRef, VolRef
import numpy as np
import pandas as pd
from pyrelimri.icc import sumsq_icc
from scipy.stats import gaussian_kde, pearsonr
import seaborn as sns
from sklearn.metrics import RocCurveDisplay, auc, roc_curve

from brain_signature.brain_plots import (
    PolydataPaths,
    add_col_colorbar,
    format_yabplot_data,
    generate_yabplot_collage,
    power_of_ten,
    render_yabplot_images,
    stack_images,
)
from brain_signature.model import BaseTask, BehaviorModel, LongModel, split_fingerprint


def get_best_model(res: bp.EvalResults, metric="roc_auc"):
    """Return single model with best performance on validation set.

    Args:
        res (bp.EvalResults): Fitted model results.
        metric (str, optional): Metric to maximize. Defaults to 'roc_auc'.

    Returns:
        single model
    """
    best_model_idx = np.argmax(res.scores[metric])
    best_model = res.estimators[best_model_idx]
    return best_model, best_model_idx


def test_predict_best_cv(res: bp.EvalResults, scope: str, metric="roc_auc"):
    """Return test set ROC curve and accuracy for best model from CV.

    Args:
        res (bp.EvalResults): Fitted model results.
        metric (str, optional): Metric to maximize. Defaults to 'roc_auc'.
    """
    best_model, _ = get_best_model(res, metric)

    ds = res._dataset[[scope, "target"]]
    test_idx = ds.get_subjects("test")

    X, y = ds.get_Xy()
    X_test, y_test = X.loc[test_idx], y.loc[test_idx]

    # get predicted probabilities using best model from CV
    y_pred_prob = best_model.predict_proba(X_test)[:, 1]  # predicted 1`s`

    return y_test, y_pred_prob


def plot_rocs(mod: bp.EvalResults, ax=None):

    if ax is None:
        fig, ax = plt.subplots()

    mean_fpr = np.linspace(0, 1, 200)

    # interpolate each fold's TPR onto the shared FPR grid
    tprs = []
    aucs = []
    for df in mod.get_preds_dfs():
        fpr, tpr, _ = roc_curve(df["y_true"], df["predict_proba_1"])
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        tprs[-1][0] = 0.0
        aucs.append(auc(fpr, tpr))

    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    std_tpr = np.std(tprs, axis=0)
    mean_auc = np.mean(aucs)
    std_auc = np.std(aucs)

    ax.plot(
        mean_fpr,
        mean_tpr,
        color="steelblue",
        label=f"CV Mean (AUC = {mean_auc:.2f} ± {std_auc:.2f})",
        lw=1.5,
    )
    ax.fill_between(
        mean_fpr,
        mean_tpr - std_tpr,
        mean_tpr + std_tpr,
        color="steelblue",
        alpha=0.2,
        label="± 1 SD",
    )

    RocCurveDisplay.from_predictions(
        *test_predict_best_cv(mod, "both"),
        name="Test",
        ax=ax,
        color="tomato",
    )

    ax.set_xlabel("False Pos. Rate")
    ax.set_ylabel("True Pos. Rate")
    ax.legend(fontsize=7, loc="lower right")

    sns.despine()


def plot_roc_collage(model: BaseTask, contrast: str, parameters: dict):

    n_tpts = len(model.timepoints)

    fig, axs = plt.subplots(ncols=n_tpts, figsize=(n_tpts * 3, 4), sharey=True)

    if n_tpts > 1:
        for ax, timepoint in zip(axs, model.timepoints):
            mod = model.model_results[timepoint][contrast]["both"]
            # ax.set_title('_'.join(timepoint.split("_")[:2]))
            ax.set_title(parameters["timepoint_names"][timepoint])
            plot_rocs(mod, ax=ax)
            ax.set_aspect("equal", "box")
    else:
        ax = axs
        timepoint = model.timepoints[0]
        mod = model.model_results[timepoint][contrast]["both"]
        plot_rocs(mod, ax=ax)
        ax.set_aspect("equal", "box")


def plot_prediction_probability(df, ax_top, ax_bottom, legend_off=False):

    sns.histplot(
        data=df.drop(columns="Neural Sig. Score").melt(), x="value", hue="cond", ax=ax_top
    )
    sns.histplot(
        data=df.filter(items=["Neural Sig. Score"]).melt(),
        x="value",
        hue="cond",
        palette="Set2",
        ax=ax_bottom,
    )

    ax_bottom.set_xlabel("Prediction Probability")
    sns.despine()

    for ax in (ax_top, ax_bottom):
        legend = ax.get_legend()
        if legend is not None:
            legend.set_title(None)

    if legend_off:
        ax_top.get_legend().remove()
        ax_bottom.get_legend().remove()


def plot_probability_collage(model: BaseTask, contrast: str, parameters: dict):

    rename_map = parameters["condition_names"][model.task_name]
    rename_map = {f"{model.task_name}_{k}": v for k, v in rename_map.items()}
    rename_map["diff"] = "Neural Sig. Score"

    n_tpts = len(model.timepoints)

    fig, axs = plt.subplots(
        ncols=n_tpts, nrows=2, figsize=(n_tpts * 3, 4), sharey=True, sharex=True
    )

    for i, timepoint in enumerate(model.timepoints):
        top = axs[0] if n_tpts == 1 else axs[0, i]
        bottom = axs[1] if n_tpts == 1 else axs[1, i]

        mod = model.neural_signature[timepoint][contrast]["predictions"].rename(columns=rename_map)
        top.set_title(parameters["timepoint_names"][timepoint])

        legend_off = False if i == 0 else True
        plot_prediction_probability(mod, top, bottom, legend_off)


def plot_long_feature_lines(model: LongModel, contrast: str, parameters=None, ax=None):

    df = model.data[contrast]["group"].assign(
        eventname=lambda x: x["eventname"].replace(parameters["timepoint_names"])
    )

    if ax is not None:
        ax = ax
    else:
        fig, ax = plt.subplots()

    sns.lineplot(
        data=df, x="eventname", y="haufe_transform", hue="feature", alpha=0.25, ax=ax, legend=False
    )

    ax.tick_params(axis="x", labelrotation=30)
    ax.set_xlabel("")
    ax.set_ylabel("Feature Importance")
    ax.set_title("Haufe-Transformed Features Over Time")


def plot_long_feature_maps(model: LongModel, contrast: str, ax):

    df = model.long_group_models[contrast].drop(columns=["models"]).set_index("feature")

    plot_features(df, title="Slopes of Features", ax=ax)
    # plt.show()


def plot_long_feature_collage(model: LongModel, contrast: str, parameters: dict):

    fig, axs = plt.subplots(ncols=2, figsize=(13, 6))

    plot_long_feature_lines(model, contrast, parameters, axs[0])
    plot_long_feature_maps(model, contrast, axs[1])


def extract_diff_lme(model: LongModel, contrast: str):
    """Extract fixed-effect coefficients from the fitted LME model.

    Uses fe_params so that random-effect variance rows in conf_int() are excluded,
    and derives human-readable labels dynamically from parameter names.
    """
    _tpt_map = {
        "2_year_follow_up_y_arm_1": "Year 2 - Baseline",
        "4_year_follow_up_y_arm_1": "Year 4 - Baseline",
        "6_year_follow_up_y_arm_1": "Year 6 - Baseline",
    }

    def _label(p):
        for tpt, lbl in _tpt_map.items():
            if tpt in p:
                return lbl
        if "sex" in p.lower():
            return "Female - Male"
        return p

    def _group(p):
        for tpt in _tpt_map:
            if tpt in p:
                return "Timepoint"
        if "sex" in p.lower():
            return "Sex"
        return "Other"

    mod = model.long_individual_models[contrast]
    fe_idx = mod.fe_params.index

    return (
        mod.conf_int()
        .loc[fe_idx]
        .set_axis(["ci_low", "ci_high"], axis=1)
        .join(mod.fe_params.rename("coef"))
        .join(mod.pvalues.rename("pvalue"))
        .assign(
            labels=lambda x: [_label(p) for p in x.index],
            grouping=lambda x: [_group(p) for p in x.index],
            ci_width=lambda x: x["ci_high"] - x["ci_low"],
        )
        .loc[lambda x: x["labels"] != "Intercept"]
    )


def plot_gee_coef(mod_extract: pd.DataFrame, ax):

    # fig, ax = plt.subplots()

    mod_extract = mod_extract.query("labels.str.contains('Year')")

    sns.pointplot(
        data=mod_extract,
        x="coef",
        y="labels",
        hue="grouping",
        orient="h",
        linestyles="",
        palette="Set2",
        ax=ax,
    )

    ax.errorbar(
        mod_extract["coef"],
        range(len(mod_extract)),
        xerr=mod_extract["ci_width"] / 2,
        fmt="none",
        alpha=0.5,
        color="black",
    )

    ax.axvline(x=0, linestyle="dashed", color="lightgrey")
    ax.set_ylabel("")
    ax.set_xlabel("Coefficient (95% CI)")
    ax.yaxis.tick_right()
    ax.set_title("Longitudinal Linear Mixed-Effects Model")


def plot_long_diff_collage(model: LongModel, contrast: str, parameters: dict):

    fig, axs = plt.subplots(ncols=2, figsize=(13, 5))

    diff_data = model.data[contrast]["ind"].dropna(subset=["age", "diff"])
    corr, p = pearsonr(diff_data["age"], diff_data["diff"])

    sns.regplot(data=diff_data, x="age", y="diff", scatter_kws={"alpha": 0.05}, ax=axs[0])
    axs[0].text(0.05, 0.95, f"r={corr:.2f}, p={p:.2g}", transform=axs[0].transAxes, va="top")
    axs[0].set_xlabel("Age")
    axs[0].set_ylabel("Neural Signature Score")

    extract_diff_lme(model, contrast).pipe(plot_gee_coef, ax=axs[1])
    axs[1].get_legend().remove()

    sns.despine()


def plot_features(
    features: pd.Series, threshold=0, title=None, vmin=None, vmax=None, colorbar=False, ax=None
):

    surf_ref = SurfRef(space="fsaverage5", parc="destr")
    vol_ref = VolRef(space="mni_1mm", parc="aseg")

    to_plot = surf_ref.get_hemis_plot_vals(features, i_keys=[".destrieux"])
    to_plot["vol"] = vol_ref.get_plot_vals(features, i_keys=[".aseg"])

    ntp.plot(
        to_plot, threshold=threshold, vmin=vmin, vmax=vmax, colorbar=colorbar, title=title, ax=ax
    )


def get_global_minmax(model: BaseTask, contrast: str, featureset: str):
    mod_vmins = []
    mod_vmaxes = []

    activation_vmins = []
    activation_vmaxes = []

    for timepoint in model.timepoints:
        mod = model.neural_signature[timepoint][contrast][featureset]
        activation = model.get_avg_activation(timepoint, contrast)

        mod_vmins.append(min(mod))
        mod_vmaxes.append(max(mod))

        activation_vmins.append(min(activation))
        activation_vmaxes.append(max(activation))

    mod_absmax = abs(max(mod_vmaxes + mod_vmins, key=abs))
    activation_absmax = abs(max(activation_vmaxes + activation_vmins, key=abs))

    return {
        "mod": (-mod_absmax, mod_absmax),
        "activation": (-activation_absmax, activation_absmax),
    }


def make_colorbar(
    vmin, vmax, fig, ax, cmap="cold_white_hot", fraction=0.75, ticklocation="left", label=None
):

    norm = Normalize(vmin=vmin, vmax=vmax)
    proxy_mappable = ScalarMappable(norm=norm, cmap=cmap)
    ticks = np.linspace(vmin, vmax, 5)

    try:
        ax.set_axis_off()
    except AttributeError:
        for a in ax:
            a.set_axis_off()

    cax, kw = make_axes(ax, fraction=fraction, shrink=0.75)
    fig.colorbar(
        proxy_mappable,
        cax=cax,
        ticks=ticks,
        orientation="vertical",
        format="%.2g",
        ticklocation=ticklocation,
    )

    if label is not None:
        cax.set_ylabel(label)


def plot_neuralsig_features(
    model: BaseTask,
    contrast: str,
    parameters: dict,
    datapaths: PolydataPaths,
    aseg_atlas_path: str,
    featureset="haufe_features",
    scale=3,
):

    timepoints = model.timepoints
    n_tpts = len(timepoints)

    modmax, activationmax = get_global_minmax(model, contrast, featureset).values()

    fig = plt.figure(figsize=(4 * n_tpts + 1, 10))
    outer = GridSpec(2, n_tpts + 1, hspace=-0.6, wspace=0.3, width_ratios=[1] * n_tpts + [0.08])

    def make_pair(col, row):
        inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[row, col], hspace=-0.8)
        return fig.add_subplot(inner[0]), fig.add_subplot(inner[1])

    for i, timepoint in enumerate(timepoints):
        tpt_label = parameters["timepoint_names"][timepoint]

        features = model.neural_signature[timepoint][contrast][featureset]
        lh, rh, aseg_map, _ = format_yabplot_data(features, datapaths)
        cortical_ax, subcort_ax = make_pair(i, 0)
        cortical_ax.set_title(f"Neural Signature: {tpt_label}", fontsize=16)
        generate_yabplot_collage(
            lh,
            rh,
            aseg_map,
            modmax,
            cortical_ax,
            subcort_ax,
            scale=scale,
            aseg_atlas_path=aseg_atlas_path,
            surpress_scalar_bar=True,
        )

        activation = model.get_avg_activation(timepoint, contrast)
        lh, rh, aseg_map, _ = format_yabplot_data(activation, datapaths)
        cortical_ax, subcort_ax = make_pair(i, 1)
        cortical_ax.set_title(f"Avg. Activation: {tpt_label}", fontsize=16)
        generate_yabplot_collage(
            lh,
            rh,
            aseg_map,
            activationmax,
            cortical_ax,
            subcort_ax,
            scale=scale,
            aseg_atlas_path=aseg_atlas_path,
            surpress_scalar_bar=True,
        )

    add_col_colorbar(
        fig,
        fig.add_subplot(outer[0, n_tpts]),
        modmax,
        "coolwarm",
        label="Haufe-Transformed Feat. Imp.",
    )
    add_col_colorbar(
        fig,
        fig.add_subplot(outer[1, n_tpts]),
        activationmax,
        "coolwarm",
        label="Avg. Activation (Cohen's d)",
    )

    return fig


def plot_neuralsig_std(
    model: BaseTask,
    contrast: str,
    parameters: dict,
    datapaths: PolydataPaths,
    aseg_atlas_path: str,
    scope="both",
    scale=3,
    cmap="Reds",
):

    timepoints = model.timepoints
    n_tpts = len(timepoints)

    # Per-timepoint SD of the Haufe signature across CV folds, with a single
    # color scale shared across all timepoints. SDs are non-negative, so the
    # range runs from 0 to the global max (not the symmetric default).
    stds = {tpt: model.get_signature_std(tpt, contrast, scope) for tpt in timepoints}
    vlim = [0, max(std.max() for std in stds.values())]

    fig = plt.figure(figsize=(6 * n_tpts + 1, 8))
    outer = GridSpec(1, n_tpts + 1, wspace=0.3, width_ratios=[1] * n_tpts + [0.08])

    def make_pair(col):
        inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, col], hspace=-0.8)
        return fig.add_subplot(inner[0]), fig.add_subplot(inner[1])

    for i, timepoint in enumerate(timepoints):
        tpt_label = parameters["timepoint_names"][timepoint]

        lh, rh, aseg_map, _ = format_yabplot_data(stds[timepoint], datapaths)
        cortical_ax, subcort_ax = make_pair(i)
        cortical_ax.set_title(f"Signature SD: {tpt_label}", fontsize=16)
        generate_yabplot_collage(
            lh,
            rh,
            aseg_map,
            vlim,
            cortical_ax,
            subcort_ax,
            scale=scale,
            aseg_atlas_path=aseg_atlas_path,
            surpress_scalar_bar=True,
            vertexwise_kwargs={"cmap": cmap},
            subcortical_kwargs={"cmap": cmap},
        )

    add_col_colorbar(
        fig,
        fig.add_subplot(outer[0, n_tpts]),
        vlim,
        cmap,
        label="Neural Signature SD (across folds)",
        fmt="%.4f",
    )

    return fig


def reshape_behavioral_plot_summary(
    task: BehaviorModel, mod: bp.CompareDict, mappings: dict
) -> pd.DataFrame:

    groups = mappings["behavioral"]

    if task.task_name in mappings["task_specific_behavioral"]:
        groups["performance"] = mappings["task_specific_behavioral"][task.task_name]

    group_map = {}

    for k, v in groups.items():
        for value in v.values():
            group_map[value] = k

    return (
        mod.summary()
        .reset_index()
        .assign(
            grouping=lambda x: pd.Categorical(
                x["target"].replace(group_map), categories=set(group_map.values())
            )
        )
        .query("scope != 'covariates'")
    )


def make_behavioral_plot(model: BehaviorModel, summary: pd.DataFrame, mappings: dict):

    groups = dict(mappings["behavioral"])

    # look for task-specific behavioral
    task_groups = mappings["task_specific_behavioral"]
    if model.task_name in task_groups.keys():
        groups["task_behavior"] = task_groups[model.task_name]

    group_map = {}

    for k, v in groups.items():
        for value in v.values():
            group_map[value] = k

    group_map["cbcl_dp_sum"] = "cbcl"

    query_list = ["contrast_rois", "nsig_diff"]  # noqa: F841 (used in .query string)
    summary = (
        summary.query("scope in @query_list")
        .assign(
            grouping=lambda x: pd.Categorical(
                x["dep_var"].replace(group_map), categories=set(group_map.values())
            )
        )
        .replace(mappings["phenotype_maps"])
        .dropna()
    )

    groups = pd.unique(summary["grouping"])
    n_groups = len(groups)

    n_rows = int(np.ceil(n_groups / 2))
    n_cols = 2

    fig, axs = plt.subplots(
        nrows=n_rows, ncols=n_cols, sharex=True, figsize=(13, 8), tight_layout=True
    )

    # handle uneven numbers of groups

    axs = axs.flatten()
    n_panels = n_rows * n_cols

    if n_groups < n_panels:
        remainder = n_panels - n_groups

        for ax in axs[-remainder:]:
            ax.set_visible(False)

        axs = axs[:-remainder]

    for (i, group), ax in zip(enumerate(groups), axs):
        sub_group = summary[summary["grouping"] == group]

        sns.violinplot(
            data=sub_group.query("scope == 'contrast_rois'"),
            y="dep_var",
            x="coef",
            inner=None,
            split=True,
            ax=ax,
        )

        nsig_df = sub_group.query("scope == 'nsig_diff'")
        sns.pointplot(
            data=nsig_df,
            y="dep_var",
            x="coef",
            linestyles="none",
            markersize=4,
            color="tomato",
            ax=ax,
        )

        x_positions = range(len(nsig_df))
        error_low = abs(nsig_df["ci_low"])
        error_high = abs(nsig_df["ci_high"])

        ax.errorbar(
            nsig_df["coef"],
            x_positions,
            xerr=[error_low, error_high],
            fmt="none",
            color="black",
            capsize=3,
            elinewidth=0.5,
        )

        ax.axvline(x=0, linestyle="dashed", color="lightgrey")
        ax.set_ylabel("")

        # make right-hand column have yaxis ticks on the right
        if i % 2 > 0:
            ax.yaxis.tick_right()

        # make sure the bottom-most plots have labels and ticks
        bottom_axes = []

        for col in range(n_cols):
            col_axes = [ax for i, ax in enumerate(axs) if i % n_cols == col]
            if col_axes:
                bottom_axes.append(col_axes[-1])

        for i, ax in enumerate(axs):
            if ax in bottom_axes:
                # This is a bottom axis - show x-axis elements
                ax.tick_params(axis="x", labelbottom=True)
                ax.set_xlabel("Standardized Beta")

            else:
                # This is not a bottom axis - hide x-axis elements
                ax.tick_params(axis="x", labelbottom=False)
                ax.set_xlabel("")

        sns.despine()


def make_behavioral_plot_combined(
    model: BehaviorModel,
    pooled_model: BehaviorModel,
    contrast: str,
    mappings: dict,
    parameters: dict,
):
    """One column per timepoint (Baseline → Year 6 → Pooled) version of make_behavioral_plot."""

    groups = dict(mappings["behavioral"])
    task_groups = mappings["task_specific_behavioral"]
    if model.task_name in task_groups:
        groups["task_behavior"] = task_groups[model.task_name]

    group_map = {}
    for k, v in groups.items():
        for value in v.values():
            group_map[value] = k
    group_map["cbcl_dp_sum"] = "cbcl"

    _scope_filter = ["contrast_rois", "nsig_diff"]

    def process_summary(summary):
        if summary.empty or "scope" not in summary.columns:
            return pd.DataFrame(columns=["scope", "dep_var", "coef", "ci_low", "ci_high"])
        return (
            summary.loc[summary["scope"].isin(_scope_filter)]
            .assign(
                grouping=lambda x: pd.Categorical(
                    x["dep_var"].replace(group_map), categories=set(group_map.values())
                )
            )
            .replace(mappings["phenotype_maps"])
            .dropna()
        )

    timepoints = list(model.model_summary.keys()) + ["pooled"]
    summaries = {
        tp: process_summary(model.model_summary[tp][contrast]) for tp in model.model_summary
    }
    summaries["pooled"] = process_summary(pooled_model.model_summary["pooled"][contrast])

    # derive behavioral groups from whichever timepoint has the most data
    non_empty = [s for s in summaries.values() if not s.empty and "grouping" in s.columns]
    behavioral_groups = pd.unique(non_empty[0]["grouping"]) if non_empty else np.array([])
    n_groups = len(behavioral_groups)
    n_cols = len(timepoints)

    # build the canonical dep_var order per group (from the most-complete timepoint)
    # so pointplot and errorbar use consistent y positions even when a timepoint is missing vars
    group_dep_var_order = {}
    for group in behavioral_groups:
        best_order: list = []
        for s in summaries.values():
            if s.empty or "grouping" not in s.columns:
                continue
            rows = s.loc[(s["grouping"] == group) & (s["scope"] == "nsig_diff"), "dep_var"]
            if len(rows) > len(best_order):
                best_order = list(rows)
        group_dep_var_order[group] = best_order

    if n_groups == 0:
        return

    tpt_display = parameters.get("timepoint_names", {})
    col_labels = [tpt_display.get(tp, tp) for tp in timepoints]

    fig, axs = plt.subplots(
        nrows=n_groups,
        ncols=n_cols,
        sharex="row",
        sharey="row",
        figsize=(3 * n_cols, 2.5 * n_groups),
        tight_layout=True,
    )

    if n_groups == 1:
        axs = axs[np.newaxis, :]

    for j, label in enumerate(col_labels):
        axs[0, j].set_title(label)

    for i, group in enumerate(behavioral_groups):
        for j, tp in enumerate(timepoints):
            ax = axs[i, j]
            sub = summaries[tp]
            if sub.empty or "grouping" not in sub.columns:
                ax.set_visible(False)
                continue
            sub = sub.loc[sub["grouping"] == group]

            contrast_df = sub.loc[sub["scope"] == "contrast_rois"]
            nsig_df = sub.loc[sub["scope"] == "nsig_diff"]

            if not contrast_df.empty:
                sns.violinplot(
                    data=contrast_df,
                    y="dep_var",
                    x="coef",
                    inner=None,
                    split=True,
                    ax=ax,
                )

            if not nsig_df.empty:
                dep_var_order = group_dep_var_order.get(group, [])
                sns.pointplot(
                    data=nsig_df,
                    y="dep_var",
                    x="coef",
                    order=dep_var_order if dep_var_order else None,
                    linestyles="none",
                    markersize=4,
                    color="tomato",
                    ax=ax,
                )
                # y position = index in the canonical order so errorbars align with points
                pos_map = {v: i for i, v in enumerate(dep_var_order)}
                y_pos = [pos_map[d] for d in nsig_df["dep_var"] if d in pos_map]
                present = nsig_df[nsig_df["dep_var"].isin(pos_map)]
                ax.errorbar(
                    present["coef"],
                    y_pos,
                    xerr=[abs(present["ci_low"]), abs(present["ci_high"])],
                    fmt="none",
                    color="black",
                    capsize=3,
                    elinewidth=0.5,
                )

            ax.axvline(x=0, linestyle="dashed", color="lightgrey")

            # y labels and ticks only on leftmost column
            if j > 0:
                ax.set_ylabel("")
                ax.tick_params(axis="y", labelleft=False)
            else:
                ax.set_ylabel("")

            # x labels only on bottom row
            if i < n_groups - 1:
                ax.set_xlabel("")
                ax.tick_params(axis="x", labelbottom=False)
            else:
                ax.set_xlabel("Standardized Beta")

    sns.despine()


def plot_behavioral_performance(
    task: BehaviorModel, contrast: str, timepoint: str, mappings: dict
):

    mod = task.model_summary[timepoint][contrast]
    make_behavioral_plot(task, mod, mappings)


# def plot_iccs(task, contrast: str, parameters: dict):

#     brain = (
#         task.icc['brain_iccs']
#         .query("contrast == @contrast")
#         .replace(parameters['timepoint_names'])
#     )
#     ns = (
#         task.icc['ns_iccs']
#         .query("contrast == @contrast")
#         .replace(parameters['timepoint_names'])
#     )

#     fig, ax = plt.subplots()

#     # Calculate error bar amounts (deltas from central value)
#     lower_err = ns['icc'] - ns['lower']
#     upper_err = ns['upper'] - ns['icc']

#     # Plot neural signature ICC with custom error bars
#     ax.errorbar(
#         x=ns['icc'],
#         y=ns['timepoint'],
#         xerr=[lower_err, upper_err],
#         fmt='o',
#         color='black',
#         capsize=5,
#         markersize=6,
#         linewidth=2,
#         zorder=10
#     )

#     sns.violinplot(
#         data=brain,
#         x='icc',
#         y='timepoint',
#         inner=None,
#         palette='Set2',
#         split=True,
#         ax=ax
#     )

#     ax.set_xlabel('ICC')
#     ax.set_ylabel('')

#     ax.set_title("Run 1 - Run 2 ICC")
#     sns.despine()


def plot_iccs(task, contrast: str, parameters: dict, ax=None, palette="Set2"):
    scale = 0.05
    brain = (
        task.icc["brain_iccs"]
        .query("contrast == @contrast")
        .replace(parameters["timepoint_names"])
    )
    ns = task.icc["ns_iccs"].query("contrast == @contrast").replace(parameters["timepoint_names"])
    if ax is None:
        fig, ax = plt.subplots()

    timepoints = brain["timepoint"].unique()
    colors = sns.color_palette(palette, len(timepoints))

    for i, (tp, color) in enumerate(zip(timepoints, colors)):
        vals = brain.loc[brain["timepoint"] == tp, "icc"].dropna()
        kde = gaussian_kde(vals)
        x = np.linspace(vals.min(), vals.max(), 200)
        y = kde(x)
        ax.fill_between(x, i, i + y * scale, alpha=0.7, color=color)
        ax.plot(x, i + y * scale, color=color)

    ax.set_yticks(range(len(timepoints)))
    ax.set_yticklabels(timepoints)

    lower_err = ns["icc"] - ns["lower"]
    upper_err = ns["upper"] - ns["icc"]
    ax.errorbar(
        x=ns["icc"],
        y=ns["timepoint"],
        xerr=[lower_err, upper_err],
        fmt="o",
        color="black",
        capsize=5,
        markersize=6,
        linewidth=2,
        zorder=10,
    )

    ax.set_xlabel("ICC")
    ax.set_ylabel("")
    ax.set_title("Run 1 - Run 2 ICC")
    sns.despine(ax=ax)


def plot_stability_iccs(
    task: BaseTask, pooled_task: BaseTask, contrast: str, parameters: dict, ax=None
):
    """Temporal stability ICC: NS scores from individual vs pooled models across timepoints.

    Only complete cases (subjects present at every timepoint) are used.
    Brain ROI ICC distributions are shown as KDE ridges; NS stability ICCs
    are overlaid as error bars for each model type.
    """
    scale = 0.05

    # --- Individual timepoint models: _get_icc handles complete-case filtering ---
    ind_result = task._get_icc(contrast, mode="timepoint", timepoints=task.timepoints)
    ns_ind = ind_result["ns_icc"]
    brain_icc = ind_result["brain_icc"]  # brain stability is model-independent

    # --- Pooled model: extract NS scores, use eventname as session ---
    pred = pooled_task.neural_signature["pooled"][contrast]["predictions"]
    ns_pooled_long = pred.reset_index()[["src_subject_id", "eventname", "diff"]].rename(
        columns={"eventname": "session", "diff": "value"}
    )
    n_tpts = len(task.timepoints)
    complete_subs = (
        ns_pooled_long.groupby("src_subject_id")["session"]
        .nunique()
        .pipe(lambda s: s[s >= n_tpts].index)
    )
    ns_pooled_long = ns_pooled_long[ns_pooled_long["src_subject_id"].isin(complete_subs)]
    icc_p, lower_p, upper_p, *_ = sumsq_icc(
        ns_pooled_long, sub_var="src_subject_id", sess_var="session", value_var="value"
    )
    ns_pool = pd.DataFrame({"icc": [icc_p], "lower": [lower_p], "upper": [upper_p]})

    if ax is None:
        fig, ax = plt.subplots()

    # one grey KDE ridge for the shared brain ROI distribution
    vals = brain_icc["icc"].dropna()
    kde = gaussian_kde(vals)
    x_grid = np.linspace(vals.min(), vals.max(), 200)
    kde_y = kde(x_grid)
    ax.fill_between(x_grid, 0, kde_y * scale, alpha=0.3, color="grey", label="Individual ROIs")
    ax.plot(x_grid, kde_y * scale, color="grey", linewidth=0.8)

    # both NS points overlaid on the same distribution
    for ns_row, color, label in zip(
        [ns_ind, ns_pool],
        ["steelblue", "tomato"],
        ["NS Scores: Timepoint Models", "NS Scores: Pooled Model"],
    ):
        icc_val = float(ns_row["icc"].iloc[0])
        lower_val = float(ns_row["lower"].iloc[0])
        upper_val = float(ns_row["upper"].iloc[0])
        ax.errorbar(
            x=icc_val,
            y=0,
            xerr=[[icc_val - lower_val], [upper_val - icc_val]],
            fmt="o",
            color=color,
            capsize=5,
            markersize=4,
            linewidth=2,
            zorder=10,
            label=label,
        )

    ax.set_yticks([])
    # ax.legend(fontsize=7, loc='upper left')
    ax.legend(fontsize=8)
    ax.set_xlabel("ICC")
    ax.set_ylabel("")
    ax.set_title("Temporal Stability ICC")
    sns.despine(ax=ax)


def plot_icc_collage(task: BaseTask, pooled_task: BaseTask, contrast: str, parameters: dict):
    """Side-by-side figure: run ICC (plot_iccs) and temporal stability ICC."""
    fig, (ax_run, ax_stab) = plt.subplots(1, 2, figsize=(10, 4), tight_layout=True, sharex=True)
    plot_iccs(task, contrast, parameters, ax=ax_run, palette="Set2")
    plot_stability_iccs(task, pooled_task, contrast, parameters, ax=ax_stab)


# cross-task neuralsignature correlation
def gather_predictions(task: BaseTask, contrasts: dict):

    predictions = pd.DataFrame()

    contrast_list = contrasts[task.task_name]

    for timepoint in task.timepoints:
        tpt = pd.DataFrame()

        for contrast in contrast_list:
            tmp = task.neural_signature[timepoint][contrast]["predictions"]
            tmp = tmp.filter(items=["diff"]).rename(
                columns={"diff": f"{task.task_name}_{contrast}"}
            )
            tpt = pd.concat([tpt, tmp], axis=1)

        predictions = pd.concat([predictions, tpt])

    return predictions


def assemble_task_predictions(nback, sst, mid, contrasts):
    return (
        gather_predictions(nback, contrasts)
        .join(gather_predictions(sst, contrasts), how="left")
        .join(gather_predictions(mid, contrasts), how="left")
        .reset_index()
        .set_index(["src_subject_id"])
    )


def corrfunc(x, y, ax=None, **kws):
    """Plot the correlation coefficient in the bottom right hand corner of a plot."""
    r, _ = pearsonr(x, y)
    ax = ax or plt.gca()
    ax.annotate(f"r = {r:.2f}", xy=(0.1, 0.1), xycoords=ax.transAxes, fontsize=15)


def plot_neuralsig_correlations(predictions: pd.DataFrame, timepoint: str):

    df = predictions.query("eventname == @timepoint").drop(columns=["eventname"]).dropna()

    g = sns.pairplot(
        df,
        kind="reg",
        plot_kws={"line_kws": {"color": "red"}, "scatter_kws": {"alpha": 0.25}},
        corner=True,
    )

    g.map_lower(corrfunc)


# sample-size sensitivity correlation
def assemble_neuralsig(model: BaseTask, timepoint: str) -> pd.DataFrame:
    """Tidy long-format full-sample neural signature for every contrast.

    Reshapes model.neural_signature[timepoint][contrast]['haufe_features']
    (a Series indexed by feature) into rows of
    ['feature', 'neural_signature', 'task', 'timepoint', 'contrast'],
    concatenated across all of model.contrasts.
    """
    nsig = pd.DataFrame()

    for contrast in model.contrasts:
        tmp = pd.DataFrame(model.neural_signature[timepoint][contrast]["haufe_features"])
        tmp = (
            tmp.reset_index()
            .set_axis(["feature", "neural_signature"], axis=1)
            .assign(task=model.task_name, timepoint=timepoint, contrast=contrast)
        )

        nsig = pd.concat([nsig, tmp])

    return nsig


def check_sensitivity_split(model: BaseTask, timepoint: str, sensitivity: pd.DataFrame) -> bool:
    """Warn unless every contrast's subsamples came from the reference model's training split."""
    if "split_fingerprint" not in sensitivity:
        warnings.warn(
            "Sensitivity results have no split_fingerprint (made before subsampling was "
            "restricted to the training split); re-run fit_neuralsig_sensitivity.py.",
            stacklevel=2,
        )
        return False

    ok = True
    for contrast, fps in sensitivity.groupby("contrast")["split_fingerprint"]:
        if contrast not in model.contrasts:
            continue
        expected = split_fingerprint(model.data[timepoint][contrast]["dataset"])
        if set(fps.unique()) != {expected}:
            warnings.warn(
                f"{model.task_name}/{contrast}: sensitivity subsamples were drawn from a "
                "different training split than the reference signature.",
                stacklevel=2,
            )
            ok = False
    return ok


def compute_sensitivity_correlation(
    model: BaseTask, timepoint: str, sensitivity: pd.DataFrame
) -> pd.DataFrame:
    """Correlate subsampled neural signatures against the full-sample signature.

    For the sample-size sensitivity analysis (see
    slurm/fit_neuralsig_sensitivity.py), `sensitivity` holds per-(contrast, n,
    repeat) Haufe feature values fit on random subsamples of `n` participants.
    This joins those against model's full-sample neural signature and, per
    (contrast, n, repeat), computes the Pearson correlation between the
    subsample's features and the full-sample reference. The resulting
    correlation trend as a function of `n` is a convergence/stability curve,
    distinct from the across-run/across-timepoint reliability in
    BaseTask.compute_iccs().

    Subsamples should be drawn from the same training split the reference
    signature was refit on; a warning is raised if the recorded split differs.

    Returns a DataFrame with columns ['contrast', 'n', 'repeat', 'r'].
    """
    check_sensitivity_split(model, timepoint, sensitivity)
    idx = ["feature", "timepoint", "task", "contrast"]

    joined = (
        assemble_neuralsig(model, timepoint)
        .set_index(idx)
        .join(sensitivity.set_index(idx))
        .reset_index()
    )

    return (
        joined.groupby(["contrast", "n", "repeat"])
        .apply(lambda x: x["haufe_value"].corr(x["neural_signature"]))
        .rename("r")
        .reset_index()
    )


def plot_sensitivity_correlation(
    sens_plot: pd.DataFrame, task_name: str, parameters: dict, mappings: dict
):
    """Sample-size sensitivity/convergence curves, one facet per contrast.

    Args:
        sens_plot: Output of compute_sensitivity_correlation() for a single
            task — columns ['contrast', 'n', 'repeat', 'r'].
        task_name: Task key (e.g. 'nback'), used to look up display labels.
        parameters: Loaded parameters.yaml (contrast_names[task_name]).
        mappings: Loaded mappings.yaml (task_name_map[task_name]).
    """
    # sized for legibility: larger facets, fonts and lines than seaborn's defaults
    with sns.plotting_context("notebook", font_scale=1.4):
        g = sns.FacetGrid(data=sens_plot, col="contrast", col_wrap=4, height=4, aspect=1.15)
        g.map_dataframe(sns.lineplot, x="n", y="r", linewidth=2.5)

        label_map = parameters["contrast_names"][task_name]
        for col_val, ax in g.axes_dict.items():
            title = label_map.get(col_val, col_val)
            ax.set_title("\n".join(textwrap.wrap(title, 28)), fontsize=16, fontweight="bold")
            ax.tick_params(labelsize=13)
            ax.grid(axis="y", alpha=0.3)

            sub = sens_plot[sens_plot["contrast"] == col_val]
            zoom = sub[sub["n"].between(0, 1100)]

            axins = inset_axes(
                ax,
                width="45%",
                height="45%",
                bbox_to_anchor=(0, 0.15, 1, 1),
                bbox_transform=ax.transAxes,
                loc="lower right",
            )
            sns.lineplot(data=zoom, x="n", y="r", ax=axins, linewidth=2)
            axins.set_ylim(0.8, 1.0)
            axins.set_xlabel("")
            axins.set_ylabel("")
            axins.tick_params(labelsize=10)

            sub = sub.sort_values("n")
            cross = sub[sub["r"] >= 0.9]
            if not cross.empty:
                n_cross = cross["n"].iloc[0]
                ax.axvline(n_cross, color="dimgray", linestyle="--", linewidth=1.5)
                ax.text(
                    n_cross,
                    0.02,
                    f" n={n_cross:.0f}",
                    transform=ax.get_xaxis_transform(),
                    ha="left",
                    va="bottom",
                    fontsize=13,
                    fontweight="bold",
                    color="dimgray",
                )
                axins.axvline(n_cross, color="dimgray", linestyle="--", linewidth=1.5)

        g.set_axis_labels("Number of participants", "Correlation with full signature (r)")
        for ax in g.axes.flat:
            ax.xaxis.label.set_size(15)
            ax.yaxis.label.set_size(15)
        with warnings.catch_warnings():  # the insets aren't tight_layout-compatible; harmless
            warnings.simplefilter("ignore", UserWarning)
            g.tight_layout()

    return g


# prediction reversal diagnostics
def label_prediction_reversals(task: BaseTask, contrast: str, timepoint: str) -> pd.DataFrame:
    """Predictions for (task, contrast, timepoint) with reversal flags.

    A "backward" subject is one whose diff score points the wrong way (diff <
    0, i.e. condition_1's predicted probability is lower than condition_0's,
    where condition_1/condition_0 are the higher-/lower-tag conditions per
    task.contrasts[contrast] — see BaseTask.get_neural_signature). Among those,
    high_wrong/high_both/low_both describe which condition(s) crossed 0.5.

    Args:
        task: Fitted BaseTask with computed neural_signature.
        contrast: Contrast key, e.g. '2b-0b'.
        timepoint: Timepoint key, e.g. 'baseline_year_1_arm_1'.
    """
    tag = task.contrasts[contrast]
    condition_1 = f"{task.task_name}_{tag[0]}"
    condition_0 = f"{task.task_name}_{tag[1]}"

    predictions = task.neural_signature[timepoint][contrast]["predictions"]

    return predictions.assign(
        backward=lambda x: x["diff"] < 0,
        high_wrong=lambda x: x[condition_0] > 0.5,
        high_both=lambda x: (x[condition_0] > 0.5) & (x[condition_1] > 0.5),
        low_both=lambda x: (x[condition_0] <= 0.5) & (x[condition_1] <= 0.5),
    )


def _label_reversal_combo(row) -> str:
    if row["high_both"]:
        return "both high (predictions > 0.5)"
    if row["low_both"]:
        return "both low (predictions <= 0.5)"
    if row["high_wrong"]:
        return "reversed: condition_0 high, condition_1 low"
    return "other"


def summarize_reversal_proportions(task: BaseTask, contrast: str, timepoint: str) -> pd.DataFrame:
    """Proportion of backward subjects in each reversal combo, tagged by task/contrast.

    Returns a tidy DataFrame with columns
    ['high_wrong', 'high_both', 'low_both', 'proportion', 'combo', 'task', 'contrast'],
    suitable for concatenating across any number of (task, contrast) pairs and
    passing to plot_reversal_proportions().
    """
    backward = label_prediction_reversals(task, contrast, timepoint).query("backward")

    return (
        backward.value_counts(["high_wrong", "high_both", "low_both"], normalize=True)
        .reset_index(name="proportion")
        .assign(
            combo=lambda x: x.apply(_label_reversal_combo, axis=1),
            task=task.task_name,
            contrast=contrast,
        )
    )


def plot_reversal_proportions(props: pd.DataFrame, cmap=plt.cm.tab10):
    tasks = props["task"].unique()
    combos = props["combo"].unique()
    colors = dict(zip(combos, cmap(np.linspace(0, 1, len(combos)))))

    fig, axes = plt.subplots(1, len(tasks), figsize=(4 * len(tasks), 5), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, task in zip(axes, tasks):
        pivot = (
            props[props["task"] == task]
            .pivot(index="contrast", columns="combo", values="proportion")
            .fillna(0)
        )

        bottom = pd.Series(0.0, index=pivot.index)
        for combo in pivot.columns:
            ax.bar(pivot.index, pivot[combo], bottom=bottom, label=combo, color=colors[combo])
            bottom += pivot[combo]

        ax.set_title(task)
        ax.tick_params(axis="x", rotation=45)

    axes[0].set_ylabel("Proportion of backward-scoring subjects")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=len(labels))
    sns.despine()

    fig.subplots_adjust(top=0.85)
    fig.suptitle("Participants with Neural Signature Scores < 0")
    return fig, axes


def plot_reversal_group_maps(
    maps: pd.DataFrame,
    summary: pd.DataFrame,
    datapaths: PolydataPaths,
    aseg_atlas_path: str,
    title: str | None = None,
    scale=3,
    panel_width: float = 4.0,
):
    """Brain maps per reversal group: Haufe (top row) and activation (bottom row).

    maps and summary are one (task, timepoint, contrast) slice of
    reversals.explore_reversals(). Each row shares a symmetric color scale; the Haufe row is
    shown in a power of ten, named on its color bar. Each panel is one image (cortical views
    over subcortical), so every panel has the same shape; groups too small to map (all-NaN)
    get a blank panel of that shape, keeping titles and rows aligned.
    """
    groups = list(summary["group"])
    n_by_group = summary.set_index("group")["n"]
    rows = [("haufe", "Within-group Haufe"), ("activation", "Avg. Activation (Cohen's d)")]

    # render every panel first: the figure is sized from the images' shape
    panels, scales = {}, {}
    for name, label in rows:
        wide = maps[maps["map"] == name].pivot(index="feature", columns="group", values="value")
        exp = power_of_ten(wide.to_numpy()) if name == "haufe" and wide.notna().any().any() else 0
        wide = wide / 10.0**exp
        absmax = np.nanmax(np.abs(wide.to_numpy())) if wide.notna().any().any() else 1.0
        vlim = (-absmax, absmax)
        unit = rf" ($\times 10^{{{exp}}}$)" if exp else ""
        scales[name] = (vlim, label + unit)
        for group in groups:
            features = wide[group].dropna() if group in wide else pd.Series(dtype=float)
            if features.empty:
                panels[name, group] = None
                continue
            lh, rh, aseg_map, _ = format_yabplot_data(features, datapaths)
            panels[name, group] = stack_images(
                render_yabplot_images(
                    lh,
                    rh,
                    aseg_map,
                    vlim,
                    scale=scale,
                    aseg_atlas_path=aseg_atlas_path,
                    surpress_scalar_bar=True,
                )
            )

    drawn = [img for img in panels.values() if img is not None]
    shape = (
        (max(i.shape[0] for i in drawn), max(i.shape[1] for i in drawn), drawn[0].shape[2])
        if drawn
        else (400, 1000, 3)
    )
    panel_height = panel_width * shape[0] / shape[1]

    title_space = 1.3 if title is not None else 0.8  # group titles (+ suptitle), inches
    fig_height = 2 * panel_height + 0.4 + title_space
    fig = plt.figure(figsize=(panel_width * len(groups) + 1.2, fig_height))
    outer = GridSpec(
        2,
        len(groups) + 1,
        figure=fig,
        hspace=0.4 / panel_height,
        wspace=0.08,
        width_ratios=[1] * len(groups) + [0.12],
        top=1 - title_space / fig_height,
        bottom=0.02,
        left=0.04,
        right=0.98,
    )

    for r, (name, label) in enumerate(rows):
        vlim, cbar_label = scales[name]
        for c, group in enumerate(groups):
            ax = fig.add_subplot(outer[r, c])
            img = panels[name, group]
            if img is None:
                ax.imshow(np.full(shape, 255, dtype=np.uint8))
                ax.text(
                    0.5,
                    0.5,
                    "too few participant-visits to map",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="grey",
                    transform=ax.transAxes,
                )
            else:
                # pad to the common panel shape, so every axes gets the same box
                pad = np.full(shape, 255, dtype=img.dtype)
                top, left = (shape[0] - img.shape[0]) // 2, (shape[1] - img.shape[1]) // 2
                pad[top : top + img.shape[0], left : left + img.shape[1]] = img[..., : shape[2]]
                ax.imshow(pad)
            ax.set_axis_off()
            if r == 0:
                ax.set_title(f"{group}\nn = {n_by_group[group]}", fontsize=11)
            if c == 0:
                ax.text(
                    -0.04,
                    0.5,
                    label,
                    rotation=90,
                    ha="right",
                    va="center",
                    fontsize=12,
                    fontweight="semibold",
                    transform=ax.transAxes,
                )

        add_col_colorbar(
            fig,
            fig.add_subplot(outer[r, len(groups)]),
            vlim,
            "coolwarm",
            cbar_label,
            shrink=0.8,
            width_scale=0.35,
        )

    if title is not None:
        fig.suptitle(title, fontsize=16, y=1 - 0.25 / fig_height, va="top")
    return fig


def plot_structural_correlation(
    model: BaseTask, contrast: str, structure: str, filepath: str = "../models/structural/"
):

    timepoints = model.timepoints
    n_tpts = len(timepoints)

    def load_model(fstem, timepoint, contrast):
        return pd.read_pickle(f"{fstem}_{timepoint}_{contrast}.pkl").assign(timepoint=timepoint)

    fstem = f"{filepath}{structure}/{model.task_name}"

    correlation = pd.concat([load_model(fstem, timepoint, contrast) for timepoint in timepoints])

    absmax = max([correlation["coef"].min(), correlation["coef"].max()], key=abs)

    gridspec_kw = {"width_ratios": [0.5] + list(np.repeat(1, n_tpts)) + [0.5]}

    fig, axs = plt.subplots(ncols=n_tpts + 2, nrows=2, figsize=(13, 3.5), gridspec_kw=gridspec_kw)

    # pad timepoints for plotting
    timepoints = [""] + timepoints
    for i, timepoint in enumerate(timepoints):
        if i == 0:
            axs[0, i].text(0.5, 0.5, "Unthresholded", ha="center", va="center")
            axs[0, i].set_axis_off()

            axs[1, i].text(0.5, 0.5, "FDR\nCorrected", ha="center", va="center")
            axs[1, i].set_axis_off()

        else:
            df = correlation.query("timepoint == @timepoint")

            unthresholded = df["coef"]
            p_fdr_mask = df.where(df["p_fdr"] < 0.05)["coef"]

            ntp.plot(
                unthresholded, threshold=0, vmin=-absmax, vmax=absmax, colorbar=False, ax=axs[0, i]
            )

            ntp.plot(
                p_fdr_mask, threshold=0, vmin=-absmax, vmax=absmax, colorbar=False, ax=axs[1, i]
            )

    make_colorbar(
        -absmax, absmax, fig, axs[:, n_tpts + 1], ticklocation="right", label="Standardized Beta"
    )


# diff score association with subsequent psychopathology
def make_predictive_lm_plot(mod_results: pd.DataFrame, parameters: dict):

    sns.set_theme(style="whitegrid")

    df = mod_results.replace(parameters["timepoint_names"])

    # Sort by mean coefficient value (equivalent to sorting by "total" in original)
    var_means = df.groupby("var")["coef"].mean().sort_values(ascending=False)
    df["var"] = pd.Categorical(df["var"], categories=var_means.index, ordered=True)
    df = df.sort_values("var")

    # Get unique timepoints for the grid
    timepoints_unique = df["timepoint"].sort_values().unique()

    significant_vars = df[df["pvalue"] < 0.05]["var"].unique()

    # Make the PairGrid
    g = sns.PairGrid(df, x_vars=timepoints_unique, y_vars=["var"], height=10, aspect=0.5)

    # Custom function to draw points with error bars
    def draw_errorbar_strip(x, y, **kwargs):
        # Get the current subplot data
        ax = plt.gca()

        # Get the timepoint for this subplot (from the column name)
        timepoint = ax.get_xlabel() if ax.get_xlabel() else x.name

        # Filter data for this timepoint
        plot_data = df[df["timepoint"] == timepoint]

        # Calculate error bar values
        lower_err = plot_data["coef"] - plot_data["lower"]
        upper_err = plot_data["upper"] - plot_data["coef"]

        # Create stripplot
        sns.stripplot(
            x=plot_data["coef"],
            y=plot_data["var"],
            size=10,
            orient="h",
            jitter=False,
            palette="flare_r",
            linewidth=1,
            edgecolor="w",
            ax=ax,
        )

        # Add error bars
        ax.errorbar(
            plot_data["coef"],
            range(len(plot_data)),
            xerr=[lower_err, upper_err],
            fmt="none",
            capsize=3,
            alpha=0.7,
            color="black",
        )

    # Apply the custom function to each subplot
    for i, timepoint in enumerate(timepoints_unique):
        tp_data = df[df["timepoint"] == timepoint]
        ax = g.axes[0, i]

        # Draw stripplot
        sns.stripplot(
            x=tp_data["coef"],
            y=tp_data["var"],
            size=8,
            orient="h",
            jitter=False,
            palette="flare_r",
            linewidth=1,
            edgecolor="w",
            ax=ax,
        )

        # Add error bars
        lower_err = tp_data["coef"] - tp_data["lower"]
        upper_err = tp_data["upper"] - tp_data["coef"]

        ax.errorbar(
            tp_data["coef"],
            range(len(tp_data)),
            xerr=[lower_err, upper_err],
            fmt="none",
            capsize=3,
            alpha=0.7,
            color="black",
        )

        # Add asterisks for significant points
        asterisk_x = -4  # Fixed x-position for all asterisks
        for j, (idx, row) in enumerate(tp_data.iterrows()):
            if row["pvalue"] < 0.05:
                ax.text(
                    asterisk_x,
                    j,
                    "*",
                    ha="center",
                    va="center_baseline",
                    fontsize=16,
                    fontweight="bold",
                    color="red",
                )

        ax.axvline(x=0, linestyle="dashed")

    # Use the same x axis limits on all columns and add better labels
    g.set(xlim=(-5, 5), xlabel="", ylabel="")

    for ax, timepoint in zip(g.axes.flat, timepoints_unique):
        ax.set_title(timepoint)
        # Make the grid horizontal instead of vertical
        ax.xaxis.grid(False)
        ax.yaxis.grid(True)

        # Bold the y-axis labels for variables with significant p-values
        yticklabels = ax.get_yticklabels()
        for label in yticklabels:
            if label.get_text() in significant_vars:
                label.set_weight("bold")

    sns.despine(left=True, bottom=True)

    plt.tight_layout()

    plt.subplots_adjust(bottom=0.1)
    g.fig.text(0.65, 0.02, "Standardized Beta", ha="center", va="bottom", fontsize=12)

    matplotlib.rcdefaults()


def plot_predictive_lm(task: BehaviorModel, contrast: str, parameters: dict):

    fstem = "../models/auxiliary/predictive_lm/"
    mod_results = pd.read_pickle(f"{fstem}{task.task_name}.pkl").query("contrast == @contrast")

    make_predictive_lm_plot(mod_results, parameters)


def plot_ns_scores_overtime(model: BaseTask, contrast: str, parameters):

    def r(x, y):
        return pearsonr(x, y)

    timepoints = model.timepoints
    diff = pd.DataFrame()
    covars = pd.DataFrame()

    for timepoint in timepoints:
        diff = pd.concat([diff, model.neural_signature[timepoint][contrast]["predictions"]])
        covars = pd.concat(
            [
                covars,
                (
                    model.data[timepoint][contrast]["dataset"]
                    .reset_index()
                    .filter(items=["src_subject_id", "eventname", "age"])
                    .drop_duplicates()
                    .set_index(["src_subject_id", "eventname"])
                ),
            ]
        )
    diff = diff.join(covars).reset_index()

    corr, p = r(diff["age"], diff["diff"])

    g = sns.jointplot(data=diff, x="age", y="diff", kind="reg", scatter_kws={"alpha": 0.05})
    g.ax_joint.text(9, 1, "r={:.2f}, p={:.2g}".format(corr, p))
    g.set_axis_labels("Age", "Neural Signature Score")
