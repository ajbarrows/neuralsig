"""Publication-ready figure functions for the neural signature paper."""

from typing import Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pandas.api.types import CategoricalDtype
from scipy.stats import gaussian_kde, false_discovery_control

TASK_NAME_MAP = {
    "nback": "EN-Back",
    "sst": "SST",
    "mid": "MID",
}

_TIMEPOINT_LABELS = {
    "baseline_year_1_arm_1":       "Baseline",
    "2_year_follow_up_y_arm_1":    "Year 2",
    "4_year_follow_up_y_arm_1":    "Year 4",
    "6_year_follow_up_y_arm_1":    "Year 6",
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
        summary
        .sort_values(["task", "timepoint", "mean_scores_roc_auc"], ascending=False)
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
                    task.model_summary[timepoint][contrast]
                    .assign(contrast=contrast, timepoint=timepoint, task_name=task.task_name)
                )
    return pd.concat(rows, ignore_index=True)


def reshape_behavioral_summary(summary: pd.DataFrame, mappings: dict) -> pd.DataFrame:
    """Add a `grouping` column mapping dep_var to its behavioral category."""
    group_map = {
        value: k
        for k, v in mappings["behavioral"].items()
        for value in v.values()
    }
    return (
        summary
        .assign(
            grouping=lambda x: pd.Categorical(
                x["dep_var"].replace(group_map),
                categories=set(group_map.values()),
            )
        )
        .query("scope != 'covariates'")
    )


# ---------------------------------------------------------------------------
# Figure 1 – Classifier performance (AUC + run ICC)
# ---------------------------------------------------------------------------

_DEFAULT_TASK_PALETTES = {"mid": "Blues", "sst": "Oranges", "nback": "Greens"}


def plot_classifier_performance(
    tasks: list,
    pooled_tasks: dict,
    summary: pd.DataFrame,
    contrast_names: dict,
    mid_contrasts: list,
    col_labels: Optional[list] = None,
    fig_height: Optional[float] = None,
    row_height_per_contrast: float = 0.35,
    spacer_height: float = 0.75,
    task_palettes: Optional[dict] = None,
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
        spacer_height: Relative height of header and inter-task spacer rows as a
            fraction of a single-contrast row. Default 0.75.
        task_palettes: Dict mapping task_name to a seaborn palette name used for
            the ICC violin plots. Defaults to
            {"mid": "Blues", "sst": "Oranges", "nback": "Greens"}.
        save_path: If provided, save the figure here.
    """
    if task_palettes is None:
        task_palettes = _DEFAULT_TASK_PALETTES
    if col_labels is None:
        col_labels = ["Baseline", "Year 2", "Year 4", "Year 6"]

    def _order_contrasts(task_name, contrasts):
        auc_order = (
            summary
            .query(f"task == '{task_name}' and timepoint == 'pooled' and scope == 'both'")
            .set_index("contrast")["mean_scores_roc_auc"]
        )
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
    height_ratios = [spacer_height]
    spacer_rows = {0}  # header row also hides label axes, tracked separately
    for i, nc in enumerate(task_n_contrasts):
        height_ratios += [nc, nc]
        if i < n_tasks - 1:
            spacer_rows.add(len(height_ratios))
            height_ratios += [spacer_height]
    n_rows = len(height_ratios)

    if fig_height is None:
        total_contrast_rows = sum(task_n_contrasts) * 2
        n_spacers = n_tasks  # header + inter-task spacers
        fig_height = total_contrast_rows * row_height_per_contrast + n_spacers * 0.4

    fig, axs = plt.subplots(
        nrows=n_rows, ncols=n_cols, figsize=(20, fig_height),
        gridspec_kw={"height_ratios": height_ratios},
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

    # column headers
    axs[0, 0].set_axis_off()
    for j, label in enumerate(all_col_labels[1:], start=1):
        axs[0, j].text(
            0.5, 0.75, label, ha="center", va="bottom",
            fontsize=14, fontstyle="normal", weight="semibold"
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
                    sub = (
                        summary
                        .query(
                            "task == @task.task_name"
                            " and timepoint == @timepoint"
                            " and scope == 'both'"
                        )
                        .assign(
                            lower_err=lambda x: x["mean_scores_roc_auc"] - x["lower"],
                            upper_err=lambda x: x["upper"] - x["mean_scores_roc_auc"],
                        )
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
                        data=sub, x="mean_scores_roc_auc", y="contrast",
                        linestyles="none", scale=0.25, ax=ax,
                    )
                    ax.axvline(x=0.5, linestyle="--", color="lightgrey")
                    ax.xaxis.tick_top()
                    ax.xaxis.set_label_position("top")
                    ax.set_xlabel("Avg. ROC AUC")

                else:  # icc
                    icc_source = pooled_task if timepoint == "pooled" else task
                    icc_timepoint = "pooled" if timepoint == "pooled" else timepoint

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

                    ax.errorbar(
                        x=ns["icc"], y=ns["contrast"].cat.codes,
                        xerr=[ns["icc"] - ns["lower"], ns["upper"] - ns["icc"]],
                        fmt="o", color="black", capsize=2, markersize=3, linewidth=1,
                    )
                    sns.violinplot(
                        data=brain, x="icc", y="contrast",
                        inner=None,
                        palette=task_palettes.get(task.task_name, "Set2"),
                        ax=ax,
                    )
                    ax.set_xlabel("Run1-Run2 ICC")

                ax.set_ylabel("")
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
        ax_name = fig.add_subplot(gs[auc_row:icc_row + 1, 0])
        ax_name.set_axis_off()
        ax_name.text(
            0.1, 0.5,
            TASK_NAME_MAP.get(task.task_name, task.task_name),
            ha="left", va="center",
            fontsize=14, fontweight="semibold",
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
    scale: float = 0.4,
    normalize_ridges: bool = True,
) -> None:
    """Draw one (task × group) panel as a ridgeline + NS errorbar overlay.

    For each dep_var:
      - KDE ridge showing the distribution of contrast-ROI betas
      - Point + errorbar for the NS diff-score beta

    Args:
        scale: Controls ridge height as a fraction of inter-item spacing.
            With normalize_ridges=True (default), each ridge's peak is set to
            ``scale`` data units, so all ridges are the same height and only
            their shape (spread) differs.  With normalize_ridges=False, heights
            are proportional to absolute KDE density — useful for within-panel
            comparisons but can produce runaway ridges for near-zero distributions
            (e.g. binary KSADS variables).
        normalize_ridges: If True (default), normalize each KDE to unit peak
            before scaling.  This is standard ridgeline convention and avoids
            very tall ridges for narrow distributions.
    """
    dep_vars = (
        summary_cell.query("scope == 'contrast_rois'")["dep_var"]
        .unique()
        .tolist()
    )
    if not dep_vars:
        ax.set_visible(False)
        return

    color = "steelblue"
    pos = {dv: k for k, dv in enumerate(dep_vars)}
    # Scale by n so density→figure-height is panel-invariant across panels with
    # different numbers of dep_vars (only matters when normalize_ridges=False).
    effective_scale = scale * len(dep_vars)

    for k, dv in enumerate(dep_vars):
        vals = summary_cell.query(
            "scope == 'contrast_rois' and dep_var == @dv"
        )["coef"].dropna()

        if len(vals) >= 2:
            kde = gaussian_kde(vals)
            x_grid = np.linspace(vals.min(), vals.max(), 200)
            y_kde = kde(x_grid)
            if normalize_ridges:
                peak = y_kde.max()
                if peak > 0:
                    y_kde = y_kde / peak * scale
            else:
                y_kde = y_kde * effective_scale
            ax.fill_between(x_grid, k, k + y_kde, alpha=0.55, color=color)
            ax.plot(x_grid, k + y_kde, color=color, linewidth=0.8)

    # NS diff-score overlay
    ns = summary_cell.query("scope == 'nsig_diff'")
    for _, row in ns.iterrows():
        if row["dep_var"] not in pos:
            continue
        k = pos[row["dep_var"]]
        ax.errorbar(
            x=row["coef"], y=k,
            xerr=[[row["coef"] - row["ci_low"]], [row["ci_high"] - row["coef"]]],
            fmt="o", color="tomato", capsize=3, markersize=4,
            linewidth=1, zorder=5,
        )

    ax.set_yticks(range(len(dep_vars)))
    ax.set_yticklabels(dep_vars, fontsize=12)
    ax.axvline(x=0, linestyle="dashed", color="lightgrey", zorder=0)
def plot_phenotype_associations(
    summary: pd.DataFrame,
    row_labels: Optional[list] = None,
    task_order: Optional[list] = None,
    ridge_scale: float = 0.4,
    normalize_ridges: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Behavioral phenotype associations figure (ridgeline version).

    Each cell shows the distribution of ROI betas (KDE ridge) and the NS
    diff-score coefficient (point + errorbar) for one task × behavioral-group
    combination.

    Args:
        summary: Output of reshape_behavioral_summary(), already filtered to the
            desired timepoint(s) and contrasts, with variable names replaced via
            mappings['phenotype_maps'] and groupings replaced via GROUPINGS_MAP.
            Must have columns: dep_var, coef, ci_low, ci_high, scope, grouping, task_name.
        row_labels: Display strings for each task row.
        task_order: Task name strings defining row order.
            Defaults to ["nback", "sst", "mid"].
        ridge_scale: Vertical scale factor for KDE ridges. Default 0.4.
        save_path: If provided, save the figure here.
    """
    if task_order is None:
        task_order = ["nback", "sst", "mid"]
    if row_labels is None:
        row_labels = [TASK_NAME_MAP.get(t, t) for t in task_order]

    groupings = [g for g in summary["grouping"].dropna().unique() if pd.notna(g)]
    col_labels = [""] + list(groupings)
    row_display = [""] + row_labels

    n_rows = len(row_display)
    n_cols = len(col_labels)

    fig, axs = plt.subplots(
        ncols=n_cols, nrows=n_rows, figsize=(22, 10),
        gridspec_kw={
            "wspace": 1.25, "hspace": 0.25,
            "height_ratios": [0.2] + [1] * (n_rows - 1),
            "width_ratios": [0.5] + [1] * (n_cols - 1),
        },
    )

    # share x-axes within each column across task rows
    for j in range(1, n_cols):
        for i in range(2, n_rows):
            axs[i, j].sharex(axs[1, j])

    for i, task in enumerate([""] + task_order):
        for j, group in enumerate(col_labels):
            ax = axs[i, j]

            if j == 0:
                ax.text(0.01, 0.5, row_display[i], fontsize=12,fontstyle="normal", weight="semibold")
                ax.set_axis_off()

            elif i == 0:
                ax.text(
                    0.25, 0.5, group,
                    fontsize=12,fontstyle="normal", weight="semibold"
                )
                ax.set_axis_off()

            else:
                sub = summary.query("grouping == @group and task_name == @task")
                _ridge_cell(ax, sub, scale=ridge_scale, normalize_ridges=normalize_ridges)

                if i < n_rows - 1:
                    ax.set_xlabel("")
                    ax.tick_params(axis="x", labelbottom=False)
                else:
                    ax.set_xlabel("Standardized Beta")

    sns.despine()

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

    sub["OR"]      = np.exp(sub["coef"])
    sub["CI_low"]  = np.exp(sub["ci_low"])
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
        sub
        .rename(columns={
            "task_name": "Task",
            "contrast":  "Contrast",
            "dep_var":   "Outcome",
            "pvalue":    "p",
        })
        .filter(items=[
            "Task", "Contrast", "Outcome",
            "OR (95% CI)", "p",
            *(["p_fdr"] if fdr and len(sub) > 1 else []),
        ])
        .replace(TASK_NAME_MAP)
        .sort_values(["Task", "Contrast", "Outcome"])
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Figure 4 – Developmental trajectories
# ---------------------------------------------------------------------------

def get_complete_case_subjects(task, contrast: str) -> list:
    """Return subjects with neural signature predictions at every timepoint."""
    sets = [
        set(task.neural_signature[tp][contrast]["predictions"]
            .reset_index()["src_subject_id"])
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
        save_path: If provided, save figure here.
    """
    if task_palettes is None:
        task_palettes = {"mid": "Blues", "sst": "Oranges", "nback": "Greens"}

    tp_keys   = list(_TIMEPOINT_LABELS.keys())
    tp_labels = list(_TIMEPOINT_LABELS.values())
    n_tasks   = len(tasks)

    if col_labels is None:
        col_labels = [
            f"{TASK_NAME_MAP.get(t.task_name, t.task_name)}\n"
            f"{focal_contrasts[t.task_name]}"
            for t in tasks
        ]

    # Pre-compute correlation matrices and derive a shared vmin for Row 1
    corr_matrices = []
    for task in tasks:
        contrast_key = focal_contrasts[task.task_name]
        fm = pd.concat(
            {tp_labels[i]: task.neural_signature[tp][contrast_key]["haufe_features"]
             for i, tp in enumerate(tp_keys)},
            axis=1,
        )
        corr_matrices.append(fm.corr())
    all_off_diag = np.concatenate([
        c.values[~np.eye(len(c), dtype=bool)] for c in corr_matrices
    ])
    shared_vmin = np.floor(all_off_diag.min() * 10) / 10

    fig, axs = plt.subplots(
        nrows=3, ncols=n_tasks,
        figsize=(5 * n_tasks, 13),
        gridspec_kw={"height_ratios": [1.1, 1.4, 1.0]},
    )

    for j, (task, corr) in enumerate(zip(tasks, corr_matrices)):
        contrast = focal_contrasts[task.task_name]
        palette  = task_palettes.get(task.task_name, "Blues")
        colors   = sns.color_palette(palette, n_colors=6)

        # ------------------------------------------------------------------ #
        # Row 1 – feature pattern correlation heatmap
        # ------------------------------------------------------------------ #
        ax   = axs[0, j]
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)  # hide upper triangle
        show_cbar = (j == n_tasks - 1)

        sns.heatmap(
            corr, mask=mask, ax=ax,
            vmin=shared_vmin, vmax=1, cmap="viridis",
            annot=True, fmt=".3f", annot_kws={"size": 9},
            square=True, linewidths=0.5,
            cbar=show_cbar,
            cbar_kws={"shrink": 0.75, "label": "Pearson r"} if show_cbar else {},
        )
        ax.set_title(col_labels[j], fontsize=11, fontweight="semibold")
        ax.set_xlabel("")
        ax.set_ylabel("Feature Importance Correlation" if j == 0 else "")
        ax.tick_params(axis="x", rotation=30)
        ax.tick_params(axis="y", rotation=0)

        # ------------------------------------------------------------------ #
        # Row 2 – score development violins
        # ------------------------------------------------------------------ #
        ax = axs[1, j]
        score_df = pd.concat([
            task.neural_signature[tp][contrast]["predictions"][["diff"]]
            .reset_index(level="src_subject_id", drop=True)
            .reset_index(drop=True)
            .assign(Timepoint=tp_labels[i])
            for i, tp in enumerate(tp_keys)
        ], ignore_index=True)

        sns.violinplot(
            data=score_df, x="Timepoint", y="diff",
            order=tp_labels, ax=ax,
            palette=palette, inner=None, alpha=0.7,
        )
        means = (
            score_df.groupby("Timepoint", sort=False)["diff"]
            .agg(["mean", "sem"])
            .reindex(tp_labels)
        )
        ax.errorbar(
            range(len(tp_labels)), means["mean"], yerr=means["sem"],
            fmt="o-", color="black", capsize=4, linewidth=1.5, markersize=5, zorder=5,
        )
        ax.axhline(0, linestyle="--", color="lightgrey", zorder=0)
        ax.set_xlabel("")
        ax.set_ylabel("Neural Siganture Score" if j == 0 else "")
        ax.tick_params(axis="x", rotation=30)
        if j > 0:
            ax.set_yticklabels([])

        # ------------------------------------------------------------------ #
        # Row 3 – timepoint ICC (complete cases): ridge plot + NS vline+CI
        # ------------------------------------------------------------------ #
        ax = axs[2, j]
        icc_result = compute_timepoint_icc(task, contrast)
        ns_icc     = icc_result["ns_icc"]
        brain_icc  = icc_result["brain_icc"]

        vals = brain_icc["icc"].dropna().values
        if len(vals) >= 2:
            x_grid = np.linspace(-0.15, 1.0, 300)
            y_kde  = gaussian_kde(vals)(x_grid)
            ax.fill_between(x_grid, 0, y_kde, alpha=0.6, color=colors[3])
            ax.plot(x_grid, y_kde, color=colors[3], linewidth=1.0)

        # NS score ICC as vertical line + shaded CI
        ns_val = ns_icc["icc"].values[0]
        ns_lo  = ns_icc["lower"].values[0]
        ns_hi  = ns_icc["upper"].values[0]
        ax.axvspan(ns_lo, ns_hi, alpha=0.25, color="black", zorder=4, label="NS score ICC 95% CI")
        ax.axvline(ns_val, color="black", linewidth=1.5, zorder=5, label="NS score ICC")

        ax.axvline(0, linestyle="--", color="lightgrey", zorder=0)
        ax.set_xlim(-0.15, 1.0)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Timepoint ICC")
        ax.set_ylabel("Density (Complete Cases)" if j == 0 else "")
        ax.set_yticks([])
        if j == 0:
            ax.legend(loc="upper right", fontsize=8)

    sns.despine()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=300)

    return fig
