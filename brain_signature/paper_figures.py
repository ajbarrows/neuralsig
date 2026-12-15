"""Publication-ready figure functions for the neural signature paper."""

from typing import Optional

from matplotlib.font_manager import FontProperties
import matplotlib.pyplot as plt
from matplotlib.textpath import TextPath
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from pandas.api.types import CategoricalDtype
from scipy.stats import false_discovery_control, gaussian_kde
import seaborn as sns
import yabplot as yab

from brain_signature.brain_plots import (
    PolydataPaths,
    crop_whitespace,
    format_yabplot_data,
    power_of_ten,
)

TASK_NAME_MAP = {
    "nback": "EN-Back",
    "sst": "SST",
    "mid": "MID",
}

_TIMEPOINT_LABELS = {
    "baseline_year_1_arm_1": "Baseline",
    "2_year_follow_up_y_arm_1": "Year 2",
    "4_year_follow_up_y_arm_1": "Year 4",
    "6_year_follow_up_y_arm_1": "Year 6",
}

GROUPINGS_MAP = {
    "upps": "UPPS",
    "nihtbx": "NIH Toolbox",
    "cbcl": "CBCL",
    "bisbas": "BIS/BAS",
    "ksads": "KSADS",
    "task_performance": "Task Performance",
}


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------


# The contrast reported for each task throughout the paper and supplement
FOCAL_CONTRASTS = {"nback": "2b-0b", "sst": "cs-cg", "mid": "ra-na"}
BASELINE = "baseline_year_1_arm_1"


def build_contrast_names(parameters: dict) -> dict:
    """Flatten parameters['contrast_names'] into a single {key: display} dict."""
    return {
        contrast_key: display_name
        for task_contrasts in parameters["contrast_names"].values()
        for contrast_key, display_name in task_contrasts.items()
    }


def get_mid_contrasts(parameters: dict) -> list:
    """Return the ordered list of MID contrast keys from parameters."""
    return list(parameters["contrast_names"]["mid"].keys())


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


def get_performance_summary(*tasks) -> pd.DataFrame:
    """Build AUC summary DataFrame across tasks, timepoints, and contrasts."""
    rows = []
    for task in tasks:
        for timepoint in task.timepoints:
            for contrast in task.contrasts:
                rows.append(
                    task.model_results[timepoint][contrast]
                    .summary()
                    .filter(items=["mean_scores_roc_auc", "std_scores_roc_auc"])
                    .assign(task=task.task_name, timepoint=timepoint, contrast=contrast)
                    .reset_index()
                    .query("scope != 'covariates'")
                )
    return pd.concat(rows, ignore_index=True)


def prepare_performance_summary(*tasks, contrast_names: dict) -> pd.DataFrame:
    """get_performance_summary + sort + CI columns + contrast name replacement.

    Args:
        *tasks: BaseTask objects (per-timepoint or pooled).
        contrast_names: Flat {key: display_name} dict, e.g. from build_contrast_names().
    """
    summary = get_performance_summary(*tasks)
    return (
        summary.sort_values(["task", "timepoint", "mean_scores_roc_auc"], ascending=False)
        .assign(
            lower=lambda x: x["mean_scores_roc_auc"] - x["std_scores_roc_auc"],
            upper=lambda x: x["mean_scores_roc_auc"] + x["std_scores_roc_auc"],
        )
        .replace(contrast_names)
    )


def get_behavior_summary(*behavior_tasks) -> pd.DataFrame:
    """Concatenate model summaries across behavioral tasks, timepoints, contrasts."""
    rows = []
    for task in behavior_tasks:
        for timepoint in task.timepoints:
            for contrast in task.contrasts:
                rows.append(
                    task.model_summary[timepoint][contrast].assign(
                        contrast=contrast, timepoint=timepoint, task_name=task.task_name
                    )
                )
    return pd.concat(rows, ignore_index=True)


def focal_behavior_summaries(
    behavior_models, mappings: dict, timepoint: str = BASELINE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Behavioral associations of the focal contrasts at one timepoint.

    Shared by Figure 2, Table 4 and the KSADS table, in the manuscript and supplement.

    Returns:
        (behavior_summary, ksads_summary): non-KSADS outcomes, and KSADS outcomes.
    """
    focal = list(FOCAL_CONTRASTS.values())  # noqa: F841 (used in .query string)
    full = (
        get_behavior_summary(*behavior_models)
        .query("contrast in @focal")
        .pipe(reshape_behavioral_summary, mappings)
        .query("timepoint == @timepoint")
        .dropna(subset=["grouping"])
        .replace(mappings["phenotype_maps"])
        .replace(GROUPINGS_MAP)
    )
    return full.query("grouping != 'KSADS'"), full.query("grouping == 'KSADS'")


def reshape_behavioral_summary(summary: pd.DataFrame, mappings: dict) -> pd.DataFrame:
    """Add a `grouping` column mapping dep_var to its behavioral category."""
    group_map = {value: k for k, v in mappings["behavioral"].items() for value in v.values()}
    return summary.assign(
        grouping=lambda x: pd.Categorical(
            x["dep_var"].replace(group_map),
            categories=set(group_map.values()),
        )
    ).query("scope != 'covariates'")


# ---------------------------------------------------------------------------
# Figure 1 – Classifier performance (AUC + run ICC)
# ---------------------------------------------------------------------------

_DEFAULT_TASK_PALETTES = {"mid": "Blues", "sst": "Oranges", "nback": "Greens"}


def _max_text_width_inches(strings: list, fontsize: float, weight: str = "normal") -> float:
    """Max rendered width (inches) of a list of strings at a given font size."""
    if not strings:
        return 0.0
    prop = FontProperties(size=fontsize, weight=weight)
    widths_pt = [TextPath((0, 0), s, prop=prop).get_extents().width for s in strings]
    return max(widths_pt) / 72.0


def plot_classifier_performance(
    tasks: list,
    pooled_tasks: dict,
    summary: pd.DataFrame,
    contrast_names: dict,
    mid_contrasts: list,
    col_labels: Optional[list] = None,
    fig_height: Optional[float] = None,
    row_height_per_contrast: float = 0.35,
    spacer_height: float = 0.9,
    header_height: float = 1.5,
    task_palettes: Optional[dict] = None,
    fontsize: float = 22,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Combined AUC + ICC figure across all tasks and timepoints.

    Args:
        tasks: List of BaseTask objects (per-timepoint models).
        pooled_tasks: Dict mapping task_name -> BaseTask (pooled models).
        summary: Output of prepare_performance_summary() — already has human-readable
            contrast names and lower/upper CI columns.
        contrast_names: Flat {key: display_name} dict from build_contrast_names().
        mid_contrasts: Ordered list of MID contrast keys from get_mid_contrasts().
        col_labels: Display labels for each timepoint column (excluding pooled).
            Defaults to ["Baseline", "Year 2", "Year 4", "Year 6"].
        fig_height: Total figure height in inches. If None, computed automatically
            from row_height_per_contrast and spacer_height.
        row_height_per_contrast: Inches allocated per contrast in each AUC/ICC row.
            Only used when fig_height is None. Default 0.35.
        spacer_height: Height of the spacer rows between tasks, in single-contrast
            rows. The next task's top AUC axis labels sit in this space. Default 0.9.
        header_height: Height of the column-header row, in single-contrast rows.
        task_palettes: Dict mapping task_name to a seaborn palette name used for
            the ICC violin plots. Defaults to
            {"mid": "Blues", "sst": "Oranges", "nback": "Greens"}.
        fontsize: Base font size (points) for axis labels, tick labels, column
            headers, and task name labels. Default 22.
        save_path: If provided, save the figure here.
    """
    if task_palettes is None:
        task_palettes = _DEFAULT_TASK_PALETTES
    if col_labels is None:
        col_labels = ["Baseline", "Year 2", "Year 4", "Year 6"]

    def _order_contrasts(task_name, contrasts):
        auc_order = summary.query(
            f"task == '{task_name}' and timepoint == 'pooled' and scope == 'both'"
        ).set_index("contrast")["mean_scores_roc_auc"]
        return sorted(
            [contrast_names[c] for c in contrasts],
            key=lambda name: auc_order.get(name, 0),
            reverse=True,
        )

    task_contrasts_named = {
        task.task_name: _order_contrasts(
            task.task_name,
            mid_contrasts if task.task_name == "mid" else task.contrasts,
        )
        for task in tasks
    }

    n_tasks = len(tasks)
    timepoints = tasks[0].timepoints
    all_col_labels = [""] + col_labels + ["Pooled"]
    n_cols = len(all_col_labels)

    # number of contrasts per task (drives row heights)
    task_n_contrasts = []
    for task in tasks:
        if task.task_name == "mid":
            task_n_contrasts.append(len(mid_contrasts))
        else:
            task_n_contrasts.append(
                int(summary.query("task == @task.task_name")["contrast"].nunique())
            )

    # header row + per-task (auc, icc) rows, with spacers between tasks
    # row heights proportional to each task's contrast count
    height_ratios = [header_height]
    spacer_rows = {0}  # header row also hides label axes, tracked separately
    for i, nc in enumerate(task_n_contrasts):
        height_ratios += [nc, nc]
        if i < n_tasks - 1:
            spacer_rows.add(len(height_ratios))
            height_ratios += [spacer_height]
    n_rows = len(height_ratios)

    if fig_height is None:
        # every height-ratio unit is one contrast row
        fig_height = sum(height_ratios) * row_height_per_contrast

    # Reserve enough width in the leftmost (label) column that the task-name row
    # labels don't collide with the y-tick contrast labels bled left from column 1
    # (tick labels are drawn outside their axes and aren't clipped to the column's
    # gridspec width, so a too-narrow label column lets the two overlap).
    data_col_width = 20 / n_cols  # width each timepoint/pooled column had before
    all_contrast_labels = [c for contrasts in task_contrasts_named.values() for c in contrasts]
    tick_label_width = _max_text_width_inches(all_contrast_labels, fontsize)
    task_label_width = _max_text_width_inches(
        [TASK_NAME_MAP.get(t.task_name, t.task_name) for t in tasks],
        fontsize,
        weight="semibold",
    )
    label_col_width = task_label_width + tick_label_width + 0.75
    fig_width = label_col_width + (n_cols - 1) * data_col_width

    fig, axs = plt.subplots(
        nrows=n_rows,
        ncols=n_cols,
        figsize=(fig_width, fig_height),
        gridspec_kw={
            "height_ratios": height_ratios,
            "width_ratios": [label_col_width] + [data_col_width] * (n_cols - 1),
        },
    )

    # hide inter-task spacer rows (skip header row 0 — handled below)
    for r in spacer_rows:
        if r > 0:
            for j in range(n_cols):
                axs[r, j].set_visible(False)

    # share x-axes across all AUC panels and across all ICC panels
    auc_rows = [1 + i * 3 for i in range(n_tasks)]
    icc_rows = [2 + i * 3 for i in range(n_tasks)]
    ref_auc = axs[auc_rows[0], 1]
    ref_icc = axs[icc_rows[0], 1]
    for r in auc_rows:
        for j in range(1, n_cols):
            axs[r, j].sharex(ref_auc)
    for r in icc_rows:
        for j in range(1, n_cols):
            axs[r, j].sharex(ref_icc)
    # fewer x ticks, so the larger tick labels don't crowd
    for ref in (ref_auc, ref_icc):
        ref.xaxis.set_major_locator(MaxNLocator(nbins=3))

    # column headers
    axs[0, 0].set_axis_off()
    for j, label in enumerate(all_col_labels[1:], start=1):
        axs[0, j].text(
            0.5,
            0.75,
            label,
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontstyle="normal",
            weight="semibold",
        )
        axs[0, j].set_axis_off()

    for i, task in enumerate(tasks):
        row_offset = 1 + i * 3
        pooled_task = pooled_tasks.get(task.task_name)
        ordered_contrasts = task_contrasts_named[task.task_name]
        cat_dtype = CategoricalDtype(categories=ordered_contrasts, ordered=True)

        for partition_idx, partition in enumerate(["auc", "icc"]):
            row = row_offset + partition_idx
            axs[row, 0].set_axis_off()

            for j, timepoint in enumerate(timepoints + ["pooled"]):
                ax = axs[row, j + 1]

                if partition == "auc":
                    sub = summary.query(
                        "task == @task.task_name and timepoint == @timepoint and scope == 'both'"
                    ).assign(
                        lower_err=lambda x: x["mean_scores_roc_auc"] - x["lower"],
                        upper_err=lambda x: x["upper"] - x["mean_scores_roc_auc"],
                    )
                    sub = sub.query("contrast in @ordered_contrasts")
                    sub = sub.assign(contrast=lambda x: x["contrast"].astype(cat_dtype))

                    ax.errorbar(
                        x=sub["mean_scores_roc_auc"],
                        y=sub["contrast"].cat.codes,
                        xerr=[sub["lower_err"], sub["upper_err"]],
                        fmt="o",
                    )
                    sns.pointplot(
                        data=sub,
                        x="mean_scores_roc_auc",
                        y="contrast",
                        linestyles="none",
                        scale=0.25,
                        ax=ax,
                    )
                    ax.axvline(x=0.5, linestyle="--", color="lightgrey")
                    ax.xaxis.tick_top()
                    ax.xaxis.set_label_position("top")
                    ax.set_xlabel("Avg. ROC AUC", fontsize=fontsize)

                else:  # icc
                    icc_source = pooled_task if timepoint == "pooled" else task
                    icc_timepoint = "pooled" if timepoint == "pooled" else timepoint  # noqa: F841 (used in .query string)

                    brain = (
                        icc_source.icc["brain_iccs"]
                        .query("timepoint == @icc_timepoint")
                        .replace(contrast_names)
                    )
                    ns = (
                        icc_source.icc["ns_iccs"]
                        .query("timepoint == @icc_timepoint")
                        .replace(contrast_names)
                    )

                    brain = brain.query("contrast in @ordered_contrasts").assign(
                        contrast=lambda x: x["contrast"].astype(cat_dtype)
                    )
                    ns = ns.query("contrast in @ordered_contrasts").assign(
                        contrast=lambda x: x["contrast"].astype(cat_dtype)
                    )

                    # signature ICC: large black points with a white edge, drawn over
                    # lightened ROI violins so they stand out
                    ax.errorbar(
                        x=ns["icc"],
                        y=ns["contrast"].cat.codes,
                        xerr=[ns["icc"] - ns["lower"], ns["upper"] - ns["icc"]],
                        fmt="o",
                        color="black",
                        markeredgecolor="white",
                        markeredgewidth=1.2,
                        capsize=4,
                        markersize=9,
                        linewidth=2.2,
                        zorder=10,
                    )
                    sns.violinplot(
                        data=brain,
                        x="icc",
                        y="contrast",
                        inner=None,
                        palette=task_palettes.get(task.task_name, "Set2"),
                        alpha=0.5,
                        linewidth=0.5,
                        ax=ax,
                    )
                    ax.set_xlabel("Run1-Run2 ICC", fontsize=fontsize)

                ax.set_ylabel("")
                ax.tick_params(axis="both", labelsize=fontsize)
                if j > 0:
                    ax.set_yticklabels([])

    # Replace the individual col-0 axes for each task's AUC+ICC rows with a single
    # merged axis spanning both rows, so the task name sits in its own column and
    # is vertically centered across the full task block.
    gs = axs[0, 0].get_gridspec()
    for i, task in enumerate(tasks):
        auc_row = 1 + i * 3
        icc_row = 2 + i * 3
        axs[auc_row, 0].remove()
        axs[icc_row, 0].remove()
        ax_name = fig.add_subplot(gs[auc_row : icc_row + 1, 0])
        ax_name.set_axis_off()
        ax_name.text(
            0.15 / label_col_width,
            0.5,
            TASK_NAME_MAP.get(task.task_name, task.task_name),
            ha="left",
            va="center",
            fontsize=fontsize,
            fontweight="semibold",
        )

    sns.despine()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=300)

    return fig


# ---------------------------------------------------------------------------
# Figure 2 – Phenotype associations (ridge plot)
# ---------------------------------------------------------------------------


def _ridge_cell(
    ax,
    summary_cell: pd.DataFrame,
    dep_vars: list,
    scale: float = 0.6,
    normalize_ridges: bool = True,
    fontsize: float = 16,
    labels_inside: bool = False,
    n_slots: Optional[int] = None,
) -> None:
    """Draw one (task x outcome group) panel: a ridge per outcome plus the NS estimate.

    For each outcome in ``dep_vars`` (bottom to top in reverse order, so the list reads
    top-down):
      - a KDE ridge of the single-ROI coefficients (one model per ROI)
      - a point and 95% CI for the neural signature score's coefficient

    Args:
        dep_vars: Outcome order, shared across the tasks in a row.
        scale: Ridge height in units of the spacing between outcomes.
        normalize_ridges: Scale every ridge to the same peak height, so only its shape
            (spread) differs; otherwise height is proportional to density.
        labels_inside: Write each outcome's name above its ridge instead of as a y tick
            label (for rows whose outcomes differ between tasks).
        n_slots: Vertical slots in the panel (default len(dep_vars)); outcomes fill them
            from the top, so panels with fewer outcomes keep the same spacing.
    """
    n_slots = n_slots or len(dep_vars)
    pos = {dv: n_slots - 1 - k for k, dv in enumerate(dep_vars)}
    rois = summary_cell.query("scope == 'contrast_rois'")
    effective_scale = scale * len(dep_vars)

    for dv, k in pos.items():
        vals = rois.loc[rois["dep_var"] == dv, "coef"].dropna()
        if len(vals) >= 2 and vals.std() > 0:
            x_grid = np.linspace(vals.min(), vals.max(), 200)
            y_kde = gaussian_kde(vals)(x_grid)
            y_kde = y_kde / y_kde.max() * scale if normalize_ridges else y_kde * effective_scale
            ax.fill_between(x_grid, k, k + y_kde, alpha=0.45, color=ROI_COLOR, linewidth=0)
            ax.plot(x_grid, k + y_kde, color=ROI_COLOR, linewidth=1.2)

    for row in summary_cell.query("scope == 'nsig_diff'").itertuples():
        if row.dep_var not in pos:
            continue
        ax.errorbar(
            x=row.coef,
            y=pos[row.dep_var],
            xerr=[[row.coef - row.ci_low], [row.ci_high - row.coef]],
            fmt="o",
            color=NS_COLOR,
            markeredgecolor="white",
            markeredgewidth=1,
            capsize=4,
            markersize=9,
            linewidth=2.2,
            zorder=5,
        )

    ax.axvline(x=0, linestyle="dashed", color="0.6", linewidth=1, zorder=0)
    ax.set_ylim(-0.3, n_slots - 1 + (1.0 if labels_inside else scale + 0.15))
    ax.set_yticks(list(pos.values()))
    if labels_inside:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        for dv, k in pos.items():
            ax.text(
                0.02,
                k + scale + 0.08,
                dv,
                transform=ax.get_yaxis_transform(),
                fontsize=fontsize,
                va="bottom",
            )
    else:
        ax.set_yticklabels(list(pos), fontsize=fontsize)
    ax.tick_params(axis="x", labelsize=fontsize - 2)


ROI_COLOR = "steelblue"
NS_COLOR = "tomato"
_GROUP_ORDER = ["UPPS", "NIH Toolbox", "CBCL", "BIS/BAS", "Task Performance"]


def plot_phenotype_associations(
    summary: pd.DataFrame,
    task_labels: Optional[list] = None,
    task_order: Optional[list] = None,
    ridge_scale: float = 0.6,
    normalize_ridges: bool = True,
    fontsize: float = 18,
    width: float = 15,
    height_per_outcome: float = 0.42,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Behavioral phenotype associations: tasks in columns, outcome groups in rows.

    Each panel shows, per outcome, the distribution of single-ROI coefficients (ridge)
    and the neural signature score's coefficient with its 95% CI (point). Rows share the
    x axis across tasks and, where every task has the same outcomes, the outcome labels.
    Task performance outcomes differ by task, so that row labels each panel's ridges in
    place and does not share the x axis.

    Args:
        summary: Output of focal_behavior_summaries() (non-KSADS): columns dep_var, coef,
            ci_low, ci_high, scope, grouping, task_name.
        task_labels: Column titles, in task_order.
        task_order: Task names, left to right. Defaults to ["nback", "sst", "mid"].
        ridge_scale: Ridge height, in units of the spacing between outcomes.
        fontsize: Base font size (outcome labels); titles are larger, ticks smaller.
        width: Figure width in inches; the height follows from the number of outcomes.
    """
    task_order = task_order or ["nback", "sst", "mid"]
    task_labels = task_labels or [TASK_NAME_MAP.get(t, t) for t in task_order]
    present = set(summary["grouping"].dropna())
    groups = [g for g in _GROUP_ORDER if g in present]
    groups += sorted(present - set(groups))

    def outcomes(group, task=None):
        sub = summary[summary["grouping"] == group]
        if task is not None:
            sub = sub[sub["task_name"] == task]
        return list(dict.fromkeys(sub.loc[sub["scope"] == "nsig_diff", "dep_var"]))

    per_task = {
        g: len({tuple(outcomes(g, t)) for t in task_order if outcomes(g, t)}) > 1 for g in groups
    }
    n_slots = {g: max(len(outcomes(g, t)) for t in task_order) for g in groups}
    row_units = [n_slots[g] * (1.8 if per_task[g] else 1) + 1.5 for g in groups]

    fig_height = sum(row_units) * height_per_outcome + 2.5
    fig = plt.figure(figsize=(width, fig_height))
    outer = fig.add_gridspec(
        len(groups),
        1,
        height_ratios=row_units,
        hspace=0.12,
        top=1 - 2.2 / fig_height,  # room for the column titles and the legend
        bottom=0.6 / fig_height,
    )

    for i, group in enumerate(groups):
        cells = outer[i].subgridspec(1, len(task_order), wspace=0.06)
        shared = outcomes(group)
        axes = []
        for j, task in enumerate(task_order):
            ax = fig.add_subplot(
                cells[j], sharex=axes[0] if axes and not per_task[group] else None
            )
            axes.append(ax)
            sub = summary[(summary["grouping"] == group) & (summary["task_name"] == task)]
            dep_vars = outcomes(group, task) if per_task[group] else shared
            if sub.empty:
                ax.set_axis_off()
                continue
            _ridge_cell(
                ax,
                sub,
                dep_vars,
                scale=ridge_scale * (0.75 if per_task[group] else 1),
                normalize_ridges=normalize_ridges,
                fontsize=fontsize - 2,
                labels_inside=per_task[group],
                n_slots=n_slots[group] if per_task[group] else None,
            )
            if j > 0 and not per_task[group]:
                ax.tick_params(axis="y", labelleft=False)
            if i == 0:
                ax.set_title(task_labels[j], fontsize=fontsize + 1, weight="bold", pad=12)
            if i == len(groups) - 1:
                ax.set_xlabel("Standardized \N{GREEK SMALL LETTER BETA}", fontsize=fontsize)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            sns.despine(ax=ax)
        axes[0].set_ylabel(group, fontsize=fontsize + 1, weight="bold", labelpad=10)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=ROI_COLOR, alpha=0.45),
        plt.Line2D([], [], color=NS_COLOR, marker="o", markersize=9, linewidth=2.2),
    ]
    fig.legend(
        handles,
        ["Single-ROI associations (one model per ROI)", "Neural signature score (95% CI)"],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
        fontsize=fontsize,
    )

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=300)

    return fig


# ---------------------------------------------------------------------------
# Logistic regression table (binary outcomes)
# ---------------------------------------------------------------------------


def format_logistic_table(
    summary: pd.DataFrame,
    scope: str = "nsig_diff",
    fdr: bool = True,
) -> pd.DataFrame:
    """Format logistic regression results as a publication-ready table.

    Expects a behavior_summary slice already filtered to binary/KSADS outcomes.
    Coefficients are log-odds; the table reports odds ratios with 95% CIs.

    Args:
        summary: Rows from get_behavior_summary() (after reshape and name
            replacement) for the binary outcomes of interest.
        scope: Which predictor scope to report. Default 'nsig_diff' (NS score).
        fdr: If True, add a Benjamini-Hochberg FDR-corrected p-value column.

    Returns:
        DataFrame with columns: Task, Contrast, Outcome, OR (95% CI), p,
        and optionally p_fdr.
    """
    sub = summary.query("scope == @scope").copy()

    sub["OR"] = np.exp(sub["coef"])
    sub["CI_low"] = np.exp(sub["ci_low"])
    sub["CI_high"] = np.exp(sub["ci_high"])
    sub["OR (95% CI)"] = (
        sub["OR"].map("{:.2f}".format)
        + " ("
        + sub["CI_low"].map("{:.2f}".format)
        + "–"
        + sub["CI_high"].map("{:.2f}".format)
        + ")"
    )

    if fdr and len(sub) > 1:
        sub["p_fdr"] = false_discovery_control(sub["pvalue"])

    return (
        sub.rename(
            columns={
                "task_name": "Task",
                "contrast": "Contrast",
                "dep_var": "Outcome",
                "pvalue": "p",
            }
        )
        .filter(
            items=[
                "Task",
                "Contrast",
                "Outcome",
                "OR (95% CI)",
                "p",
                *(["p_fdr"] if fdr and len(sub) > 1 else []),
            ]
        )
        .replace(TASK_NAME_MAP)
        .sort_values(["Task", "Contrast", "Outcome"])
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Figure 3 – Example neural signature feature maps
# ---------------------------------------------------------------------------


def plot_neural_signatures(
    tasks: dict,
    paths: PolydataPaths,
    aseg_atlas_path: str,
    out_path: str,
    labels: Optional[list] = None,
    figsize: tuple = (2000, 800),
) -> None:
    """Figure 3 – example Haufe feature maps, one column per task.

    Renders cortical (top row) and subcortical (bottom row) feature maps for
    each task in `tasks` via yabplot, using brain_plots.format_yabplot_data
    to build the polydata/vlim shared by both rows.

    Args:
        tasks: Dict mapping task_name -> Haufe feature Series, e.g.
            {"nback": nback_features, "sst": sst_features, "mid": mid_features}.
        paths: Surface/sphere file paths shared across tasks
            (see brain_signature.brain_plots.PolydataPaths).
        aseg_atlas_path: Custom subcortical atlas path passed to
            yab.plot_subcortical.
        out_path: Where to save the combined figure (png).
        labels: Column titles, one per task, in the same order as `tasks`.
            Defaults to TASK_NAME_MAP-derived names.
        figsize: Render size passed to yab.plot_vertexwise / yab.plot_subcortical.
    """
    if labels is None:
        labels = [TASK_NAME_MAP.get(name, name) for name in tasks]

    cortical_imgs, subcort_imgs = [], []

    for features in tasks.values():
        lh, rh, aseg_map, vlim = format_yabplot_data(features, paths)

        cortical_pl = yab.plot_vertexwise(
            lh,
            rh,
            views=["left_lateral", "superior", "left_medial"],
            scalars="values",
            display_type="object",
            figsize=figsize,
            vminmax=vlim,
        )

        subcort_pl = yab.plot_subcortical(
            aseg_map,
            views=["left_lateral", "superior", "left_medial"],
            custom_atlas_path=aseg_atlas_path,
            display_type="object",
            figsize=figsize,
            vminmax=vlim,
        )
        subcort_pl.remove_scalar_bar()
        subcort_pl.reset_camera()

        cortical_imgs.append(crop_whitespace(cortical_pl.screenshot(return_img=True, scale=3)))
        subcort_imgs.append(crop_whitespace(subcort_pl.screenshot(return_img=True, scale=3)))
        cortical_pl.close()  # free the render windows (see brain_plots.generate_yabplot_collage)
        subcort_pl.close()

    n_tasks = len(tasks)
    fig, axes = plt.subplots(2, n_tasks, figsize=(6 * n_tasks, 8))

    for i, (label, cortical_img, subcort_img) in enumerate(
        zip(labels, cortical_imgs, subcort_imgs)
    ):
        axes[0, i].imshow(cortical_img)
        axes[0, i].axis("off")
        axes[0, i].set_title(label, fontsize=14, fontweight="bold")
        axes[1, i].imshow(subcort_img)
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.subplots_adjust(hspace=-0.5)
    plt.savefig(out_path, dpi=400, bbox_inches="tight")


# ---------------------------------------------------------------------------
# Table 1 – Sample sizes
# ---------------------------------------------------------------------------


def wave_participants(task, timepoint: str) -> pd.DataFrame:
    """Participants at one wave of a task: one row per participant, with sex and age.

    Counted on the task's first contrast.
    """
    c0 = list(task.contrasts.keys())[0]
    return (
        task.data[timepoint][c0]["dataset"][["sex", "age"]]
        .reset_index()
        .drop_duplicates(subset=["src_subject_id", "eventname"])
        .dropna(subset=["sex", "age"])
        .set_index("src_subject_id")[["sex", "age"]]
    )


def _demographics(subs: pd.DataFrame) -> dict:
    n = len(subs)
    n_female = int((subs["sex"].astype(str) == "2").sum())
    return {
        "n": n,
        "age_mean": subs["age"].mean(),
        "age_sd": subs["age"].std(),
        "n_female": n_female,
        "pct_female": 100 * n_female / n,
    }


def wave_stats(task, timepoint: str) -> dict:
    """Participants at one wave of a task (Table 1): N, age mean/SD, number and % female."""
    return _demographics(wave_participants(task, timepoint))


def pooled_wave_stats(tasks, timepoint: str) -> dict:
    """Table 1's age and sex columns: every participant scanned at a wave, in any task.

    Each participant counts once, however many tasks they contributed to.
    """
    subs = pd.concat([wave_participants(task, timepoint) for task in tasks])
    return _demographics(subs[~subs.index.duplicated(keep="first")])


def compute_sample_size_table(
    task_objects: dict,
    timepoint_labels: Optional[dict] = None,
) -> pd.DataFrame:
    """Table 1 – per-wave and overall unique sample sizes, age, and sex.

    Args:
        task_objects: Dict mapping display name -> BaseTask (per-timepoint
            model), e.g. {"EN-Back": nback, "SST": sst, "MID": mid}.
        timepoint_labels: Dict mapping timepoint key -> display label.
            Defaults to _TIMEPOINT_LABELS.
    """
    if timepoint_labels is None:
        timepoint_labels = _TIMEPOINT_LABELS

    # --- per-timepoint rows ---
    rows = []
    for label, tp in timepoint_labels.items():
        stats_by_task = {
            name: tuple(wave_stats(task, label).values()) for name, task in task_objects.items()
        }

        # Age and sex: one value over every participant at this wave, in any task
        wave = pooled_wave_stats(task_objects.values(), label)
        age_str = f"{wave['age_mean']:.2f} ± {wave['age_sd']:.2f}"
        pct_str = f"{wave['pct_female']:.1f}%"

        row = {"Timepoint": tp}
        for name, stats in stats_by_task.items():
            row[f"{name} N"] = f"{stats[0]:,}"
        row["Age (M±SD)"] = age_str
        row["Female (%)"] = pct_str
        rows.append(row)

    # --- unique participants ---
    unique_per_task = {}
    for name, task in task_objects.items():
        c0 = list(task.contrasts.keys())[0]
        subs = set()
        for tp in task.timepoints:
            subs.update(task.data[tp][c0]["dataset"].reset_index()["src_subject_id"].unique())
        unique_per_task[name] = subs

    overall_unique = set.union(*unique_per_task.values())
    task_names = list(task_objects)

    total_row = {"Timepoint": "Total unique"}
    for name in task_names:
        total_row[f"{name} N"] = f"{len(unique_per_task[name]):,}"
    total_row["Age (M±SD)"] = ""
    total_row["Female (%)"] = ""
    rows.append(total_row)

    overall_row = {"Timepoint": "Overall unique", f"{task_names[0]} N": f"{len(overall_unique):,}"}
    for name in task_names[1:]:
        overall_row[f"{name} N"] = ""
    overall_row["Age (M±SD)"] = ""
    overall_row["Female (%)"] = ""
    rows.append(overall_row)

    return pd.DataFrame(rows).set_index("Timepoint")


# ---------------------------------------------------------------------------
# Table 2/3 – Classifier performance (AUC) and run1-run2 ICC tables
# ---------------------------------------------------------------------------

_COL_MAP = {**_TIMEPOINT_LABELS, "pooled": "Pooled"}
_COL_ORDER = list(_COL_MAP.values())


def make_auc_table(summary: pd.DataFrame, task_name: str) -> pd.DataFrame:
    """Table 2 – one task's AUC (mean ± SD), pivoted to timepoint columns.

    Args:
        summary: Output of prepare_performance_summary().
        task_name: Task key to filter to, e.g. "nback".
    """
    sub = (
        summary.query("task == @task_name and scope == 'both'")
        .assign(col=lambda x: x["timepoint"].map(_COL_MAP))
        .assign(
            cell=lambda x: (
                x["mean_scores_roc_auc"].map("{:.3f}".format)
                + " ± "
                + x["std_scores_roc_auc"].map("{:.3f}".format)
            )
        )
        .pivot(index="contrast", columns="col", values="cell")[_COL_ORDER]
    )
    # order rows by pooled AUC descending
    pooled_order = (
        summary.query("task == @task_name and scope == 'both' and timepoint == 'pooled'")
        .set_index("contrast")["mean_scores_roc_auc"]
        .sort_values(ascending=False)
        .index
    )
    return sub.reindex(pooled_order)


def make_icc_table(task, pooled_task, summary: pd.DataFrame, contrast_names: dict) -> pd.DataFrame:
    """Table 3 – neural signature run1-run2 ICC (95% CI), pivoted to timepoint columns.

    Args:
        task: BaseTask (per-timepoint model) with computed ICCs (task.icc).
        pooled_task: BaseTask (pooled model) with computed ICCs.
        summary: Output of prepare_performance_summary() (used only to order
            rows by pooled AUC, matching make_auc_table's row order).
        contrast_names: Flat {key: display_name} dict from build_contrast_names().
    """
    ns_iccs = pd.concat([task.icc["ns_iccs"], pooled_task.icc["ns_iccs"]])
    sub = (
        ns_iccs.assign(col=lambda x: x["timepoint"].map(_COL_MAP))
        .assign(
            cell=lambda x: (
                x["icc"].map("{:.2f}".format)
                + " ["
                + x["lower"].map("{:.2f}".format)
                + ", "
                + x["upper"].map("{:.2f}".format)
                + "]"
            )
        )
        .replace(contrast_names)
        .pivot(index="contrast", columns="col", values="cell")[_COL_ORDER]
    )
    # order rows to match AUC table (pooled AUC descending)
    pooled_order = (
        summary.query("task == @task.task_name and scope == 'both' and timepoint == 'pooled'")
        .set_index("contrast")["mean_scores_roc_auc"]
        .sort_values(ascending=False)
        .index
    )
    return sub.reindex(pooled_order)


# ---------------------------------------------------------------------------
# Table 4 – Behavioral associations
# ---------------------------------------------------------------------------


def stars(p: float) -> str:
    """Significance stars for a p-value: * <.05, ** <.01, *** <.001."""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def make_behavioral_table(behavior_summary: pd.DataFrame) -> pd.DataFrame:
    """Table 4 – behavioral associations (NS diff-score, standardized beta) by task.

    Args:
        behavior_summary: Output of reshape_behavioral_summary(), filtered to
            the desired contrasts/grouping (see notebooks/4.01 for the KSADS
            exclusion + phenotype/grouping name replacement applied upstream).
    """
    ns = (
        behavior_summary.query("scope == 'nsig_diff'")
        .assign(cell=lambda x: x["coef"].map("{:+.3f}".format) + x["pvalue"].apply(stars))
        .pivot(index="dep_var", columns="task_name", values="cell")[["nback", "sst", "mid"]]
        .rename(columns={"nback": "EN-Back (β)", "sst": "SST (β)", "mid": "MID (β)"})
    )

    # group rows by behavioral domain
    grouping = (
        behavior_summary.query("scope == 'nsig_diff'")[["dep_var", "grouping"]]
        .drop_duplicates()
        .set_index("dep_var")["grouping"]
    )
    return ns.assign(Domain=grouping).set_index("Domain", append=True).swaplevel()


# ---------------------------------------------------------------------------
# LaTeX rendering for the PDF supplement
# ---------------------------------------------------------------------------

_LATEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\^{}",
}


def latex_escape(text) -> str:
    """Escape LaTeX special characters in a cell or header."""
    return "".join(_LATEX_SPECIAL.get(c, c) for c in str(text))


def latex_table(
    df: pd.DataFrame,
    label_cols: Optional[list] = None,
    rename: Optional[dict] = None,
    pvalue_cols: tuple = (),
    na_rep: str = "—",
    font: str = "footnotesize",
) -> str:
    """Render a table as LaTeX that always fits the text width.

    Label columns (the index, or label_cols) wrap and share the width left over by
    the value columns (tabularx X columns); a max-width box shrinks the table only if
    the value columns alone are too wide. Needs booktabs, tabularx, array and adjustbox.

    Args:
        df: Table; a named index (or MultiIndex) becomes leading label columns, and
            repeated values in all but the last label column are blanked.
        label_cols: Columns to treat as wrapping labels when the index is a plain
            RangeIndex. Defaults to the index columns.
        rename: Header renames applied after moving the index into columns.
        pvalue_cols: Numeric columns shown as p-values (3 decimals; below .001 as
            \\textless{}0.001, since a bare "<" prints as "¡" in LaTeX text mode).
        na_rep: Shown for missing values.
        font: LaTeX font-size command name for the table body.
    """
    out = df.copy()
    out.columns.name = None
    if isinstance(out.index, pd.RangeIndex) and out.index.name is None:
        labels = list(label_cols or [])
    else:
        names = [n if n is not None else f"__index{i}" for i, n in enumerate(out.index.names)]
        out = out.rename_axis(index=names).reset_index()
        labels = names
    out = out.rename(
        columns={**{n: "" for n in labels if n.startswith("__index")}, **(rename or {})}
    )
    labels = [(rename or {}).get(n, "" if n.startswith("__index") else n) for n in labels]

    # blank repeated group labels (e.g. Domain) like pandas' sparsified MultiIndex
    # (as plain objects: categorical labels, e.g. ordered domains, can't take "")
    for col in labels[:-1]:
        out[col] = out[col].astype(object)
        repeated = out[col].eq(out[col].shift())
        out[col] = out[col].where(~repeated, "")

    def fmt(value, col):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return na_rep
        if col in pvalue_cols:
            return r"\textless{}0.001" if value < 0.001 else f"{value:.3f}"
        if isinstance(value, (int, np.integer)):
            return f"{value:,}"
        if isinstance(value, (float, np.floating)):
            return f"{value:.3f}"
        return latex_escape(value)

    label_spec = r">{\raggedright\arraybackslash}X"
    spec = "".join(label_spec if c in labels else "c" for c in out.columns)
    header = " & ".join(latex_escape(c) for c in out.columns) + r" \\"
    body = [" & ".join(fmt(v, c) for c, v in row.items()) + r" \\" for _, row in out.iterrows()]
    return "\n".join(
        [
            r"\begin{center}",
            f"\\{font}",
            r"\begin{adjustbox}{max width=\linewidth}",
            f"\\begin{{tabularx}}{{\\linewidth}}{{{spec}}}",
            r"\toprule",
            header,
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabularx}",
            r"\end{adjustbox}",
            r"\end{center}",
        ]
    )


def latex_longtable(
    df: pd.DataFrame,
    label_col: str,
    group_col: Optional[str] = None,
    subheader: Optional[list] = None,
    label_width: str = "0.3\\linewidth",
    font: str = "scriptsize",
) -> str:
    """Render a long table (many rows) as a page-breaking LaTeX longtable.

    The header repeats on every page. Unlike latex_table(), the table can't be shrunk to
    fit, so the label column has a fixed wrapping width and value columns are compact.
    Needs booktabs, array and longtable.

    Args:
        df: Rows to show; values are written as given (format them beforehand).
        label_col: Column of row labels (wraps within label_width).
        group_col: Optional column whose values become italic section rows; it is not
            shown as a column. Rows should already be sorted by it.
        subheader: Optional second header row, one raw-LaTeX entry per shown column
            (e.g. scale factors); not escaped.
        label_width: Width of the label column.
        font: LaTeX font-size command name for the table body.
    """
    cols = [c for c in df.columns if c != group_col]
    n = len(cols)
    spec = "".join(
        f">{{\\raggedright\\arraybackslash}}p{{{label_width}}}" if c == label_col else "r"
        for c in cols
    )
    header = [" & ".join(latex_escape(c) for c in cols) + r" \\"]
    if subheader:
        header.append(" & ".join(subheader) + r" \\")

    body, current = [], None
    for _, row in df.iterrows():
        if group_col is not None and row[group_col] != current:
            current = row[group_col]
            if body:
                body.append(r"\addlinespace")
            body.append(f"\\multicolumn{{{n}}}{{l}}{{\\emph{{{latex_escape(current)}}}}} \\\\")
        body.append(" & ".join(latex_escape(row[c]) for c in cols) + r" \\")

    return "\n".join(
        [
            r"\begingroup",
            f"\\{font}",
            r"\setlength{\LTleft}{0pt}",
            r"\setlength{\LTright}{0pt}",
            r"\setlength{\tabcolsep}{3pt}",  # many value columns (MID has 10)
            f"\\begin{{longtable}}{{@{{\\extracolsep{{\\fill}}}}{spec}}}",
            r"\toprule",
            *header,
            r"\midrule",
            r"\endfirsthead",
            r"\toprule",
            *header,
            r"\midrule",
            r"\endhead",
            r"\midrule",
            f"\\multicolumn{{{n}}}{{r}}{{\\emph{{continued on next page}}}} \\\\",
            r"\endfoot",
            r"\bottomrule",
            r"\endlastfoot",
            *body,
            r"\end{longtable}",
            r"\endgroup",
        ]
    )


def signature_region_labels(features) -> pd.DataFrame:
    """Readable atlas, region and hemisphere for ABCD ROI feature names.

    Destrieux names follow the atlas annotation labels (as in the brain maps); ASEG names
    are title-cased. Returns columns Structure and Region ("<label> (L|R)"), indexed by
    feature name.
    """
    rows = []
    for name in features:
        stem, _, hemi = name.rpartition(".")
        side = {"lh": "L", "rh": "R"}.get(hemi)
        if side is None:
            stem, side = name, None
        if "destrieux_" in stem:
            prefix, *rest = stem.split("destrieux_")[1].replace("_", ".").split(".")
            region, structure = prefix.upper() + "_" + "_".join(rest), "Cortical (Destrieux)"
        elif "aseg_" in stem:
            region = stem.split("aseg_")[1].replace("_", " ").replace(".", " ").title()
            structure = "Subcortical (ASEG)"
        else:
            region, structure = stem, "Other"
        rows.append({"Structure": structure, "Region": f"{region} ({side})" if side else region})
    return pd.DataFrame(rows, index=list(features))


def signature_weights(task, contrasts: list, timepoint: str = "pooled") -> pd.DataFrame:
    """Raw Haufe signature weights: Feature, Structure, Region, then one column per contrast.

    Rows are sorted cortical then subcortical, by region. Values are unscaled.
    """
    weights = pd.DataFrame(
        {c: task.neural_signature[timepoint][c]["haufe_features"] for c in contrasts}
    )
    labels = signature_region_labels(weights.index)
    order = labels["Structure"].map({"Cortical (Destrieux)": 0, "Subcortical (ASEG)": 1})
    table = pd.concat([labels, weights], axis=1).assign(_order=order.fillna(2))
    return (
        table.sort_values(["_order", "Region"])
        .drop(columns="_order")
        .rename_axis("Feature")
        .reset_index()
    )


def scale_weight_columns(weights: pd.DataFrame, columns: list) -> tuple[pd.DataFrame, list]:
    """Scale each column by its own power of ten (largest |value| in [1, 10)), 2 decimals.

    Returns:
        (formatted, exponents): a copy with those columns as strings, and the power of
        ten each was divided by.
    """
    out, exponents = weights.copy(), []
    for c in columns:
        exp = power_of_ten(weights[c])
        out[c] = (weights[c] / 10.0**exp).map("{:.2f}".format)
        exponents.append(exp)
    return out, exponents


def signature_weight_table(task, contrasts: list, timepoint: str = "pooled"):
    """Signature weights by region and contrast, scaled for display in LaTeX.

    Returns:
        (table, scale_headers): Structure, Region and one scaled column per contrast; and
        one raw-LaTeX "×10^k" entry per contrast ("" when k is 0).
    """
    raw = signature_weights(task, contrasts, timepoint).drop(columns="Feature")
    table, exponents = scale_weight_columns(raw, contrasts)
    scale_headers = [f"$\\times 10^{{{e}}}$" if e else "" for e in exponents]
    return table, scale_headers


# short headers (the value columns can't wrap); the Table 7 note defines each
SCORING_CHECK_COLUMNS = {
    "fold_map_r_min": "Fold r",
    "fold_refit_map_r_min": "Refit r",
    "score_r_train": "Train r",
    "score_sd_ratio_train": "SD ratio",
    "score_r_test": "Test r",
}


def scoring_checks_table(checks: pd.DataFrame, contrast_names: dict) -> pd.DataFrame:
    """Display version of BaseTask.compute_scoring_checks() output for the supplement.

    Rows ordered by task (EN-Back, SST, MID), contrast as configured, then timepoint
    (Baseline ... Year 6, Pooled); statistics to three decimals.
    """
    timepoint_order = list(_COL_MAP)
    table = (
        checks.assign(
            Task=checks["task"].map(TASK_NAME_MAP),
            _task=checks["task"].map({t: i for i, t in enumerate(_TASK_ORDER)}),
            _contrast=checks["contrast"].map({c: i for i, c in enumerate(contrast_names)}),
            _tp=checks["timepoint"].map({t: i for i, t in enumerate(timepoint_order)}),
            Contrast=checks["contrast"].map(lambda c: contrast_names.get(c, c)),
            Timepoint=checks["timepoint"].map(_COL_MAP),
        )
        .sort_values(["_task", "_contrast", "_tp"])
        .reset_index(drop=True)
    )
    for col in SCORING_CHECK_COLUMNS:
        table[col] = table[col].map("{:.3f}".format)
    # name each contrast once per block of timepoints
    table["Contrast"] = table["Contrast"].where(
        table["Contrast"].ne(table["Contrast"].shift()) | table["Task"].ne(table["Task"].shift()),
        "",
    )
    return table[["Task", "Contrast", "Timepoint", *SCORING_CHECK_COLUMNS]].rename(
        columns=SCORING_CHECK_COLUMNS
    )


def write_signature_weight_csvs(nsig_pooled: dict, parameters: dict, outdir) -> list:
    """Write raw pooled-model signature weights to {outdir}/signature_weights_{task}.csv."""
    from pathlib import Path

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written = []
    for t in _TASK_ORDER:
        path = outdir / f"signature_weights_{t}.csv"
        signature_weights(nsig_pooled[t], list(parameters["contrast_names"][t])).to_csv(
            path, index=False
        )
        written.append(path)
    return written


# ---------------------------------------------------------------------------
# Supplement tables as standalone .tex files
# ---------------------------------------------------------------------------

SUPPLEMENT_PACKAGES = ["booktabs", "array", "tabularx", "adjustbox", "longtable"]
_TASK_ORDER = ["nback", "sst", "mid"]


def supplement_tables(
    nsig: dict, nsig_pooled: dict, behavioral: dict, parameters: dict, mappings: dict
) -> dict:
    """Every supplement table as LaTeX, built like the manuscript tables.

    Args:
        nsig, nsig_pooled, behavioral: {task: model} for "nback", "sst" and "mid"
            (per-timepoint BaseTask, pooled BaseTask, BehaviorModel). Models need ICCs.

    Returns:
        {file stem: (description, LaTeX)}, in reading order. Table 4's note (which
        names the focal contrasts) is its own entry so it can be placed freely.
    """
    contrast_names = build_contrast_names(parameters)
    summary = prepare_performance_summary(
        *[nsig[t] for t in _TASK_ORDER],
        *[nsig_pooled[t] for t in _TASK_ORDER],
        contrast_names=contrast_names,
    )
    behavior_summary, ksads_summary = focal_behavior_summaries(
        [behavioral[t] for t in _TASK_ORDER], mappings
    )
    focal = ", ".join(
        f"{TASK_NAME_MAP[t]} {contrast_names[FOCAL_CONTRASTS[t]]}" for t in _TASK_ORDER
    )

    tables = {
        "table1_sample_sizes": (
            "Table 1 - Sample sizes, age and sex by timepoint",
            latex_table(
                compute_sample_size_table({TASK_NAME_MAP[t]: nsig[t] for t in _TASK_ORDER})
            ),
        )
    }
    for t in _TASK_ORDER:
        tables[f"table2_auc_{t}"] = (
            f"Table 2 - Classifier performance (ROC AUC, mean ± SD): {TASK_NAME_MAP[t]}",
            latex_table(make_auc_table(summary, t), rename={"contrast": "Contrast"}),
        )
    for t in _TASK_ORDER:
        tables[f"table3_icc_{t}"] = (
            f"Table 3 - Neural signature run 1 vs. run 2 ICC (95% CI): {TASK_NAME_MAP[t]}",
            latex_table(
                make_icc_table(nsig[t], nsig_pooled[t], summary, contrast_names),
                rename={"contrast": "Contrast"},
            ),
        )
    tables["table4_behavioral"] = (
        "Table 4 - Behavioral associations of signature scores at baseline (beta)",
        latex_table(make_behavioral_table(behavior_summary), rename={"dep_var": "Measure"}),
    )
    tables["table4_behavioral_note"] = (
        "Table 4 note - focal contrasts and model (generated from FOCAL_CONTRASTS)",
        "\\emph{Focal contrasts: "
        + latex_escape(focal)
        + ". Mixed effects linear models; site, age, sex as covariates. "
        + "*p\\textless0.05; **p\\textless0.01; ***p\\textless0.001.}",
    )
    tables["table5_ksads_logistic"] = (
        "Table 5 - KSADS anhedonia logistic regression",
        latex_table(
            format_logistic_table(ksads_summary).replace(contrast_names),
            label_cols=["Task", "Contrast", "Outcome"],
            rename={"p_fdr": "p (FDR)"},
            pvalue_cols=("p", "p_fdr"),
        ),
    )

    # Table 6: pooled-model signature weights for every plotted contrast, one table per task
    legend = []
    for t in _TASK_ORDER:
        contrasts = list(parameters["contrast_names"][t])
        weights, scales = signature_weight_table(nsig_pooled[t], contrasts)
        tables[f"table6_signature_weights_{t}"] = (
            f"Table 6 - Neural signature weights (pooled model) by region: {TASK_NAME_MAP[t]}",
            latex_longtable(
                weights, label_col="Region", group_col="Structure", subheader=["", *scales]
            ),
        )
        legend += [f"{TASK_NAME_MAP[t]} {c} = {contrast_names[c]}" for c in contrasts]
    tables["table6_signature_weights_note"] = (
        "Table 6 note - what the weights are, scaling, and contrast codes",
        "\\emph{Haufe-transformed neural signature weights from the pooled model (all "
        "timepoints), fit on the training split. Positive weights indicate greater "
        "activation in the first condition of the contrast. Each column is scaled by the "
        "power of ten shown beneath its contrast code. Contrasts: "
        + latex_escape("; ".join(legend))
        + ".}",
    )

    # Table 7: does scoring with out-of-fold models vs. the refit matter?
    checks = pd.concat(
        [m.compute_scoring_checks() for t in _TASK_ORDER for m in (nsig[t], nsig_pooled[t])],
        ignore_index=True,
    )
    tables["table7_scoring_checks"] = (
        "Table 7 - Signature stability across CV folds and out-of-fold vs. refit score agreement",
        latex_longtable(
            scoring_checks_table(checks, contrast_names),
            label_col="Contrast",
            group_col="Task",
            label_width="0.28\\linewidth",
        ),
    )
    tables["table7_scoring_checks_note"] = (
        "Table 7 note - what each column means",
        "\\emph{Fold r: lowest correlation between the Haufe maps of any two of the five "
        "cross-validation fold models. Refit r: lowest correlation of a fold model's map "
        "with the map of the model refit on the full training split. Train r and Test r: "
        "correlation between participants' signature scores (diff) from the out-of-fold "
        "models and from the refit model, on the training split (refit scores in-sample) "
        "and the held-out test split (both out-of-sample). SD ratio: SD of refit scores "
        "divided by SD of out-of-fold scores on the training split; values above 1 would "
        "indicate overfitting of in-sample scores.}",
    )
    return tables


def write_supplement_tables(tables: dict, outdir) -> list:
    """Write each table to {outdir}/{stem}.tex, plus preamble.tex with the packages.

    Files hold only the table (no float or caption) so they can be \\input into a
    hand-written supplement. Returns the paths written.
    """
    from pathlib import Path

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    banner = "% Generated by slurm/produce_supplement_tables.py; regenerate rather than edit.\n"

    written = []
    for stem, (description, tex) in tables.items():
        path = outdir / f"{stem}.tex"
        path.write_text(f"% {description}\n{banner}{tex}\n")
        written.append(path)

    preamble = outdir / "preamble.tex"
    preamble.write_text(
        "% Packages needed by the generated supplement tables; \\input in the preamble.\n"
        + banner
        + "".join(f"\\usepackage{{{pkg}}}\n" for pkg in SUPPLEMENT_PACKAGES)
    )
    written.append(preamble)
    return written


# ---------------------------------------------------------------------------
# Figure 4 – Developmental trajectories
# ---------------------------------------------------------------------------


def get_complete_case_subjects(task, contrast: str) -> list:
    """Return subjects with neural signature predictions at every timepoint."""
    sets = [
        set(task.neural_signature[tp][contrast]["predictions"].reset_index()["src_subject_id"])
        for tp in task.timepoints
    ]
    return list(set.intersection(*sets))


def compute_timepoint_icc(task, contrast: str) -> dict:
    """Compute NS and brain-ROI ICC across all timepoints for complete cases."""
    subjects = get_complete_case_subjects(task, contrast)
    return task._get_icc(
        contrast=contrast,
        mode="timepoint",
        timepoints=task.timepoints,
        subjects=subjects,
    )


def plot_developmental_figure(
    tasks: list,
    focal_contrasts: dict,
    col_labels: Optional[list] = None,
    task_palettes: Optional[dict] = None,
    fontsize: float = 18,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Three-row developmental figure.

    Row 1 — Feature pattern correlation heatmap across timepoints.
    Row 2 — Violin plots of NS diff scores at each timepoint (all participants).
    Row 3 — Timepoint ICC for complete cases: ridge (KDE) plot of brain-ROI
             ICCs with NS score ICC overlaid as a vertical line + shaded CI.

    Args:
        tasks: List of BaseTask objects (per-timepoint models), e.g. [nback, sst, mid].
        focal_contrasts: Dict mapping task_name -> contrast key, e.g.
            {"nback": "2b-0b", "sst": "cs-ig", "mid": "ra-na"}.
        col_labels: Column header strings. Defaults to task name + contrast.
        task_palettes: Dict mapping task_name -> seaborn palette name.
        fontsize: Font size (points) of axis labels; titles are 2 pt larger, tick
            labels and legend 2 pt smaller, heatmap cell values 5 pt smaller.
        save_path: If provided, save figure here.
    """
    if task_palettes is None:
        task_palettes = {"mid": "Blues", "sst": "Oranges", "nback": "Greens"}
    tick_size = fontsize - 2

    tp_keys = list(_TIMEPOINT_LABELS.keys())
    tp_labels = list(_TIMEPOINT_LABELS.values())
    n_tasks = len(tasks)

    if col_labels is None:
        col_labels = [
            f"{TASK_NAME_MAP.get(t.task_name, t.task_name)}\n{focal_contrasts[t.task_name]}"
            for t in tasks
        ]

    # Pre-compute correlation matrices and derive a shared vmin for Row 1
    corr_matrices = []
    for task in tasks:
        contrast_key = focal_contrasts[task.task_name]
        fm = pd.concat(
            {
                tp_labels[i]: task.neural_signature[tp][contrast_key]["haufe_features"]
                for i, tp in enumerate(tp_keys)
            },
            axis=1,
        )
        corr_matrices.append(fm.corr())
    all_off_diag = np.concatenate([c.values[~np.eye(len(c), dtype=bool)] for c in corr_matrices])
    shared_vmin = np.floor(all_off_diag.min() * 10) / 10

    fig, axs = plt.subplots(
        nrows=3,
        ncols=n_tasks,
        figsize=(5 * n_tasks, 13),
        gridspec_kw={"height_ratios": [1.1, 1.4, 1.0]},
    )

    for j, (task, corr) in enumerate(zip(tasks, corr_matrices)):
        contrast = focal_contrasts[task.task_name]
        palette = task_palettes.get(task.task_name, "Blues")
        colors = sns.color_palette(palette, n_colors=6)

        # ------------------------------------------------------------------ #
        # Row 1 – feature pattern correlation heatmap
        # ------------------------------------------------------------------ #
        ax = axs[0, j]
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)  # hide upper triangle
        show_cbar = j == n_tasks - 1

        sns.heatmap(
            corr,
            mask=mask,
            ax=ax,
            vmin=shared_vmin,
            vmax=1,
            cmap="viridis",
            annot=True,
            fmt=".3f",
            annot_kws={"size": fontsize - 5},
            square=True,
            linewidths=0.5,
            cbar=show_cbar,
            cbar_kws={"shrink": 0.75} if show_cbar else {},
        )
        if show_cbar:
            cbar = ax.collections[0].colorbar
            cbar.set_label("Pearson r", fontsize=fontsize)
            cbar.ax.tick_params(labelsize=tick_size)
        ax.set_title(col_labels[j], fontsize=fontsize + 2, fontweight="semibold")
        ax.set_xlabel("")
        ax.set_ylabel("Feature Importance Correlation" if j == 0 else "", fontsize=fontsize)
        ax.tick_params(axis="x", rotation=30, labelsize=tick_size)
        ax.tick_params(axis="y", rotation=0, labelsize=tick_size)

        # ------------------------------------------------------------------ #
        # Row 2 – score development violins
        # ------------------------------------------------------------------ #
        ax = axs[1, j]
        score_df = pd.concat(
            [
                task.neural_signature[tp][contrast]["predictions"][["diff"]]
                .reset_index(level="src_subject_id", drop=True)
                .reset_index(drop=True)
                .assign(Timepoint=tp_labels[i])
                for i, tp in enumerate(tp_keys)
            ],
            ignore_index=True,
        )

        sns.violinplot(
            data=score_df,
            x="Timepoint",
            y="diff",
            order=tp_labels,
            ax=ax,
            palette=palette,
            inner=None,
            alpha=0.7,
        )
        means = (
            score_df.groupby("Timepoint", sort=False)["diff"]
            .agg(["mean", "sem"])
            .reindex(tp_labels)
        )
        ax.errorbar(
            range(len(tp_labels)),
            means["mean"],
            yerr=means["sem"],
            fmt="o-",
            color="black",
            capsize=4,
            linewidth=1.5,
            markersize=5,
            zorder=5,
        )
        ax.axhline(0, linestyle="--", color="lightgrey", zorder=0)
        ax.set_xlabel("")
        ax.set_ylabel("Neural Signature Score" if j == 0 else "", fontsize=fontsize)
        ax.tick_params(axis="x", rotation=30, labelsize=tick_size)
        ax.tick_params(axis="y", labelsize=tick_size)
        if j > 0:
            ax.set_yticklabels([])

        # ------------------------------------------------------------------ #
        # Row 3 – timepoint ICC (complete cases): ridge plot + NS vline+CI
        # ------------------------------------------------------------------ #
        ax = axs[2, j]
        icc_result = compute_timepoint_icc(task, contrast)
        ns_icc = icc_result["ns_icc"]
        brain_icc = icc_result["brain_icc"]

        vals = brain_icc["icc"].dropna().values
        if len(vals) >= 2:
            x_grid = np.linspace(-0.15, 1.0, 300)
            y_kde = gaussian_kde(vals)(x_grid)
            ax.fill_between(x_grid, 0, y_kde, alpha=0.6, color=colors[3])
            ax.plot(x_grid, y_kde, color=colors[3], linewidth=1.0)

        # NS score ICC as vertical line + shaded CI
        ns_val = ns_icc["icc"].values[0]
        ns_lo = ns_icc["lower"].values[0]
        ns_hi = ns_icc["upper"].values[0]
        ax.axvspan(ns_lo, ns_hi, alpha=0.25, color="black", zorder=4, label="NS score ICC 95% CI")
        ax.axvline(ns_val, color="black", linewidth=1.5, zorder=5, label="NS score ICC")

        ax.axvline(0, linestyle="--", color="lightgrey", zorder=0)
        ax.set_xlim(-0.15, 1.0)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Timepoint ICC", fontsize=fontsize)
        ax.set_ylabel("Density (Complete Cases)" if j == 0 else "", fontsize=fontsize)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=tick_size)
        if j == 0:
            ax.legend(loc="upper right", fontsize=tick_size)

    sns.despine()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=300)

    return fig


# ---------------------------------------------------------------------------
# Table 6 – Developmental trajectories (all contrasts)
# ---------------------------------------------------------------------------


def make_developmental_table(
    tasks: list,
    contrast_names: Optional[dict] = None,
    compute_icc: bool = True,
) -> pd.DataFrame:
    """Tabulate Figure-4 metrics for every task x contrast combination.

    Args:
        tasks: List of BaseTask objects (per-timepoint models).
        contrast_names: Flat {key: display_name} dict from build_contrast_names().
            If None, raw contrast keys are used.
        compute_icc: If True (default), compute timepoint ICCs for all contrasts.
            Set False to skip ICC columns for a faster preview.
    """
    tp_keys = list(_TIMEPOINT_LABELS.keys())
    tp_labels = list(_TIMEPOINT_LABELS.values())
    tp_abbrev = ["BL", "Y2", "Y4", "Y6"]
    adj_pairs = [(0, 1), (1, 2), (2, 3)]

    rows = []
    for task in tasks:
        task_label = TASK_NAME_MAP.get(task.task_name, task.task_name)
        for contrast in task.contrasts:
            contrast_label = contrast_names.get(contrast, contrast) if contrast_names else contrast
            row = {"Task": task_label, "Contrast": contrast_label}

            # --- complete cases ---
            subjects = get_complete_case_subjects(task, contrast)
            row["N (complete)"] = len(subjects)

            # --- feature pattern correlation (adjacent timepoints) ---
            fm = pd.concat(
                {
                    tp_labels[i]: task.neural_signature[tp][contrast]["haufe_features"]
                    for i, tp in enumerate(tp_keys)
                },
                axis=1,
            )
            corr = fm.corr()
            for i, j in adj_pairs:
                col = f"Feature r ({tp_abbrev[i]}–{tp_abbrev[j]})"
                row[col] = round(corr.iloc[i, j], 3)

            # --- NS diff score mean ± SE per timepoint ---
            for i, tp in enumerate(tp_keys):
                scores = task.neural_signature[tp][contrast]["predictions"]["diff"]
                mean = scores.mean()
                se = scores.sem()
                row[f"NS {tp_labels[i]}"] = f"{mean:.2f} ± {se:.2f}"

            # --- timepoint ICC ---
            if compute_icc:
                icc_result = compute_timepoint_icc(task, contrast)
                ns_icc = icc_result["ns_icc"]
                brain_icc = icc_result["brain_icc"]

                row["NS Timepoint ICC"] = (
                    f"{ns_icc['icc'].iloc[0]:.2f}"
                    f" [{ns_icc['lower'].iloc[0]:.2f}"
                    f"–{ns_icc['upper'].iloc[0]:.2f}]"
                )
                med = brain_icc["icc"].median()
                q1 = brain_icc["icc"].quantile(0.25)
                q3 = brain_icc["icc"].quantile(0.75)
                row["Brain ROI ICC (Median [IQR])"] = f"{med:.2f} [{q1:.2f}–{q3:.2f}]"

            rows.append(row)

    return pd.DataFrame(rows)
