"""Task-performance subtype / neural-signature concordance analysis.

Promoted from ``notebooks/5.04-ajb-performance-trajectories.ipynb``. Participants
are clustered (KMeans) on their longitudinal task-performance trajectories, and
the resulting subtypes are then examined against neural-signature scores.

Two figures are produced:

* :func:`plot_concordance` — the main multi-task 2xN concordance figure
  (task-performance trajectories over neural-signature trajectories, per task).
* :func:`plot_subtype_diagnostics` — a supplement figure showing the KMeans
  cluster-selection diagnostics (elbow / silhouette / ARI stability) for each
  task's model.

The fitting driver :func:`compute_phenotype_subtype_data` returns a plain dict
so it can be pickled by ``slurm/fit_subtypes.py`` and re-read at figure time.
Config (``parameters``/``mappings``/``filepaths``) is passed in explicitly
rather than read from module globals.
"""

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
import statsmodels.formula.api as smf

# ---------------------------------------------------------------------------
# Fitting helpers
# ---------------------------------------------------------------------------


def _compute_diagnostics(X, k_range=range(2, 9)):
    """Inertia (elbow) and silhouette score across a range of k."""
    inertias, silhouettes = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(X)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X, km.labels_))
    return list(k_range), inertias, silhouettes


def _compute_ari_distribution(X, n_clusters, n_runs=50):
    """Pairwise adjusted Rand index across KMeans runs with different seeds."""
    all_labels = [
        KMeans(n_clusters=n_clusters, n_init=20, random_state=i).fit_predict(X)
        for i in range(n_runs)
    ]
    return [
        adjusted_rand_score(all_labels[i], all_labels[j])
        for i in range(n_runs)
        for j in range(i + 1, n_runs)
    ]


def fit_clusters(X, index, n_clusters, random_state=42):
    """Assign KMeans cluster labels, returned as a Series indexed by subject."""
    km = KMeans(n_clusters=n_clusters, n_init=20, random_state=random_state)
    return pd.Series(km.fit_predict(X), index=index, name="cluster")


def _safe_colname(col):
    s = re.sub(r"[^a-zA-Z0-9_]", "_", col)
    return ("x_" + s) if s[0].isdigit() else s


def _lme_by_phenotype(df, outcome_col):
    """Mixed model: ``outcome ~ cluster * eventname`` with subject random intercept."""
    safe = _safe_colname(outcome_col)
    data = (df.rename(columns={outcome_col: safe}) if safe != outcome_col else df.copy()).dropna(
        subset=[safe, "cluster", "eventname", "src_subject_id"]
    )
    return smf.mixedlm(
        f"{safe} ~ cluster * eventname", data=data, groups=data["src_subject_id"]
    ).fit(reml=True)


def pivot_phenotypes_wide(behavioral_long, phenotypes):
    """Pivot behavioral data wide: subjects x (phenotype x timepoint)."""
    cols = [c for c in phenotypes if c in behavioral_long.columns]
    subset = (
        behavioral_long.reset_index()[["src_subject_id", "eventname"] + cols]
        .pivot(index="src_subject_id", columns="eventname")
        .sort_index(axis=1)
    )
    subset.columns = [f"{pheno}_{tp}" for pheno, tp in subset.columns]
    return subset.dropna()


def _nsig_predictions(task, contrast):
    """Neural-signature scores (diff) across all timepoints as a flat DataFrame."""
    return pd.concat(
        task.neural_signature[tpt][contrast]["predictions"]["diff"] for tpt in task.timepoints
    ).reset_index()  # columns: src_subject_id, eventname, diff


def _coverage_report(task, contrast, behavioral_long, phenotypes, timepoints):
    """Print per-timepoint subject counts for phenotypes and predictions."""
    cols = [c for c in phenotypes if c in behavioral_long.columns]
    pheno_df = behavioral_long.reset_index()[["src_subject_id", "eventname"] + cols]
    pheno_df = pheno_df[pheno_df["eventname"].isin(timepoints)]

    print("Phenotype coverage per timepoint:")
    for tp, grp in pheno_df.groupby("eventname"):
        n = grp[cols].dropna().shape[0]
        print(f"  {tp}: {n} subjects with complete phenotype data")

    print("\nNeural sig prediction coverage per timepoint:")
    for tpt in timepoints:
        try:
            preds = task.neural_signature[tpt][contrast]["predictions"]["diff"]
            n = preds.reset_index()["src_subject_id"].nunique()
            print(f"  {tpt}: {n} subjects")
        except Exception as e:  # noqa: BLE001
            print(f"  {tpt}: ERROR - {e}")


def compute_phenotype_subtype_data(
    task,
    contrast,
    phenotypes,
    parameters,
    filepaths,
    n_clusters=3,
    k_range=range(2, 9),
    ari_ks=None,
    timepoints=None,
    verbose=False,
):
    """Cluster participants on phenotype trajectories and attach NS scores.

    Only subjects complete in BOTH the phenotype data AND the neural-signature
    predictions across all requested timepoints are included.

    Parameters
    ----------
    task : BaseTask
        Fitted neural-signature model (provides ``neural_signature`` and
        ``timepoints``).
    contrast : str
        Contrast key, e.g. ``'ra-na'``.
    phenotypes : list[str]
        Task-performance column(s) in the behavioral parquet to cluster on.
    parameters, filepaths : dict
        Loaded ``parameters.yaml`` / ``filepaths.yaml``.
    timepoints : list[str], optional
        Timepoints to include. Defaults to ``parameters['timepoints']``.

    Returns
    -------
    dict
        Serializable results: cluster assignments (``clusters``), the KMeans
        selection diagnostics, and the per-outcome mixed-model fits.
    """
    if ari_ks is None:
        ari_ks = []
    if timepoints is None:
        timepoints = parameters["timepoints"]

    behavioral_long = pd.read_parquet(filepaths["task_specific_behavioral"])

    if verbose:
        _coverage_report(task, contrast, behavioral_long, phenotypes, timepoints)

    # subjects with neural sig predictions at all requested timepoints
    nsig_long = _nsig_predictions(task, contrast)
    nsig_long = nsig_long[nsig_long["eventname"].isin(timepoints)]
    nsig_complete_subs = (
        nsig_long.pivot_table(index="src_subject_id", columns="eventname", values="diff")
        .dropna()
        .index
    )
    print(f"{len(nsig_complete_subs)} subjects with complete neural sig predictions")

    # subjects with complete phenotype data at all requested timepoints
    wide_pheno = pivot_phenotypes_wide(
        behavioral_long[behavioral_long.index.get_level_values("eventname").isin(timepoints)],
        phenotypes,
    )
    print(f"{len(wide_pheno)} subjects with complete phenotype data")

    # keep only the intersection: complete in both domains
    complete_subs = wide_pheno.index.intersection(nsig_complete_subs)
    wide_pheno = wide_pheno.loc[complete_subs]
    nsig_long = nsig_long[nsig_long["src_subject_id"].isin(complete_subs)]
    print(f"{len(complete_subs)} subjects complete in both domains")

    X = wide_pheno
    k_vals, inertias, silhouettes = _compute_diagnostics(X, k_range)
    ari_distributions = {k: _compute_ari_distribution(X, k) for k in ari_ks}

    labels = fit_clusters(X, wide_pheno.index, n_clusters=n_clusters)
    labels_df = labels.astype(str).reset_index()

    clusters = (
        nsig_long.merge(labels_df, on="src_subject_id", how="inner")
        .merge(
            behavioral_long.reset_index(),
            on=["src_subject_id", "eventname"],
            how="left",
        )
        .replace(parameters["timepoint_names"])
    )

    outcome_cols = ["diff"] + [p for p in phenotypes if p in clusters.columns]
    lme_results = {}
    for col in outcome_cols:
        try:
            lme_results[col] = _lme_by_phenotype(clusters, col)
        except Exception as e:  # noqa: BLE001
            print(f"LME failed for {col}: {e}")
            lme_results[col] = None

    return dict(
        task_name=task.task_name,
        contrast=contrast,
        phenotypes=phenotypes,
        n_clusters=n_clusters,
        k_vals=k_vals,
        inertias=inertias,
        silhouettes=silhouettes,
        ari_distributions=ari_distributions,
        clusters=clusters,
        lme_results=lme_results,
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

DEFAULT_HIGHER_IS_BETTER = {"mid": False, "sst": False, "nback": True}


def _prepare_subtype_frame(data, mappings, higher_is_better):
    """Order/relabel subtypes by ability (0=worst, n-1=best) for one task's data.

    Shared by :func:`plot_concordance` and :func:`compute_subtype_correlation_table`
    so the subtype ordering/labeling is identical between the figure and the table.

    Returns
    -------
    tuple
        ``(clusters, task_label, contrast_label, pheno, pheno_label, sign, n_clusters)``
        where ``clusters`` is ``data["clusters"]`` with an added ``subtype`` column.
    """
    task_name = data["task_name"]
    contrast_label = mappings["contrast_names"][task_name][data["contrast"]]
    pheno = data["phenotypes"][0]
    n_clusters = data["n_clusters"]
    clusters = data["clusters"].copy()

    task_label = mappings["task_name_map"].get(task_name, task_name)
    pheno_label = mappings["phenotype_maps"].get(pheno, pheno)
    sign = 1 if higher_is_better.get(task_name, True) else -1

    # order subtypes by ability (0 = worst, n-1 = best) and relabel
    ability = sign * clusters.groupby("cluster")[pheno].mean()
    order = ability.sort_values().index
    remap = {c: i for i, c in enumerate(order)}
    clusters["subtype"] = clusters["cluster"].map(remap)

    return clusters, task_label, contrast_label, pheno, pheno_label, sign, n_clusters


def _within_subtype_rho(clusters, pheno, sign):
    """Per-subtype Spearman correlation of (sign-adjusted) performance with NS score."""

    def _rho(g):
        g = g[[pheno, "diff"]].dropna()
        return spearmanr(sign * g[pheno], g["diff"]).statistic if len(g) > 2 else np.nan

    return clusters.groupby("subtype").apply(_rho)


def plot_concordance(
    data_list,
    mappings,
    parameters,
    higher_is_better=None,
    palette="colorblind",
    subtype_labels=("Low", "Mid", "High"),
    figsize=(15, 8),
    save_path=None,
):
    """Combine per-task subtype data dicts into one 2xN concordance figure.

    Row 0 (top) : task-performance trajectories by subtype.
    Row 1       : neural-signature score trajectories by subtype.

    Subtypes are reordered by performance *ability* (RT metrics inverted) so
    "High" always denotes the best performers, making the concordance
    comparable across tasks.

    Parameters
    ----------
    data_list : list of dict
        Outputs of :func:`compute_phenotype_subtype_data`, in plotting order.
    higher_is_better : dict, optional
        Maps ``task_name`` -> bool (accuracy True, reaction time / SSRT False).
        Defaults to :data:`DEFAULT_HIGHER_IS_BETTER`.
    save_path : str, optional
        If given, save the figure (``bbox_inches='tight'``, dpi=300).
    """
    if higher_is_better is None:
        higher_is_better = DEFAULT_HIGHER_IS_BETTER

    n_tasks = len(data_list)
    tp_order_all = list(parameters["timepoint_names"].values())

    fig, axs = plt.subplots(
        nrows=2,
        ncols=n_tasks,
        figsize=figsize,
        gridspec_kw={"height_ratios": [1, 1], "hspace": 0.32, "wspace": 0.28},
    )

    for j, data in enumerate(data_list):
        clusters, task_label, contrast, pheno, pheno_label, sign, n_clusters = (
            _prepare_subtype_frame(data, mappings, higher_is_better)
        )

        tp_order = [t for t in tp_order_all if t in set(clusters["eventname"])]
        hue_order = list(range(n_clusters))
        labels = (
            list(subtype_labels)
            if len(subtype_labels) == n_clusters
            else [f"S{i}" for i in range(n_clusters)]
        )

        # individual-level (within-subtype) correlation of performance with NS
        rho = _within_subtype_rho(clusters, pheno, sign).mean()

        # row 0 - task-performance trajectories by subtype
        ax1 = axs[0, j] if n_tasks > 1 else axs[0]
        sns.pointplot(
            clusters,
            x="eventname",
            y=pheno,
            hue="subtype",
            hue_order=hue_order,
            order=tp_order,
            palette=palette,
            ax=ax1,
            legend=False,
        )
        arrow = "↑ better" if sign == 1 else "↓ better"
        ax1.set_title(f"{pheno_label}  ({arrow})", fontsize=10)
        ax1.set_xlabel("")
        ax1.set_ylabel("Task Performance" if j == 0 else "")

        # row 1 - neural signature trajectories by subtype
        ax0 = axs[1, j] if n_tasks > 1 else axs[1]
        sns.pointplot(
            clusters,
            x="eventname",
            y="diff",
            hue="subtype",
            hue_order=hue_order,
            order=tp_order,
            palette=palette,
            ax=ax0,
            legend=(j == 0),
        )
        ax0.set_title(f"{task_label} {contrast}\nNeural Signature Scores", fontsize=11)
        ax0.set_xlabel("")
        ax0.set_ylabel("Neural Signature Score" if j == 0 else "")

        # headroom at the top so lines clear the annotation
        ymin, ymax = ax0.get_ylim()
        ax0.set_ylim(ymin, ymax + 0.18 * (ymax - ymin))
        ax0.annotate(
            f"individual-level correlation\nwith task performance ρ={rho:.2f}",
            xy=(0.03, 0.94),
            xycoords="axes fraction",
            fontsize=9,
            va="top",
            style="italic",
        )
        if j == 0 and ax0.get_legend():
            h, _ = ax0.get_legend_handles_labels()
            ax0.legend(
                h,
                labels,
                title="Performance\nsubtype",
                fontsize=8,
                title_fontsize=8,
                loc="lower right",
            )
            ax1.legend(
                h,
                labels,
                title="Performance\nsubtype",
                fontsize=8,
                title_fontsize=8,
                loc="upper right",
            )

    sns.despine()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
    return fig


def compute_subtype_correlation_table(data_list, mappings, higher_is_better=None):
    """Between- vs. within-subtype concordance of task performance and NS score.

    Two correlations per task, both Spearman and both sign-adjusted so that
    higher values consistently mean "better performance, higher NS score"
    (matching the sign convention used in :func:`plot_concordance`):

    * ``between_subtype_r`` — correlates the subtype-by-timepoint *group means*
      of performance against the group means of the neural-signature score.
      This is the group-level concordance visible when comparing the top
      (performance) and bottom (NS score) trajectory lines in
      :func:`plot_concordance` — one point per (subtype, timepoint) cell.
    * ``within_subtype_rho`` — mean, across subtypes, of the individual-level
      correlation between a subject's performance and their NS score. This is
      the same value annotated on each panel of :func:`plot_concordance`.

    Parameters
    ----------
    data_list : list of dict
        Outputs of :func:`compute_phenotype_subtype_data`, in the same order
        as passed to :func:`plot_concordance`.
    higher_is_better : dict, optional
        Maps ``task_name`` -> bool. Defaults to :data:`DEFAULT_HIGHER_IS_BETTER`.

    Returns
    -------
    pd.DataFrame
        One row per task, columns: task, contrast, phenotype, n_subtypes,
        n_group_points, between_subtype_r, between_subtype_p,
        within_subtype_rho.
    """
    if higher_is_better is None:
        higher_is_better = DEFAULT_HIGHER_IS_BETTER

    rows = []
    for data in data_list:
        clusters, task_label, contrast_label, pheno, pheno_label, sign, n_clusters = (
            _prepare_subtype_frame(data, mappings, higher_is_better)
        )

        group_means = clusters.groupby(["subtype", "eventname"])[[pheno, "diff"]].mean().dropna()
        between_r, between_p = spearmanr(sign * group_means[pheno], group_means["diff"])

        within = _within_subtype_rho(clusters, pheno, sign)

        rows.append(
            dict(
                task=task_label,
                contrast=contrast_label,
                phenotype=pheno_label,
                n_subtypes=n_clusters,
                n_group_points=len(group_means),
                between_subtype_r=between_r,
                between_subtype_p=between_p,
                within_subtype_rho=within.mean(),
            )
        )

    return pd.DataFrame(rows)


def plot_subtype_diagnostics(
    data_list,
    mappings,
    palette="colorblind",
    figsize=None,
    save_path=None,
):
    """KMeans cluster-selection diagnostics for each task (supplement figure).

    One row per task; columns are elbow (inertia vs k), silhouette vs k, and the
    per-k adjusted Rand index (ARI) stability distributions. The selected k is
    marked in red.

    Parameters
    ----------
    data_list : list of dict
        Outputs of :func:`compute_phenotype_subtype_data` (must include the
        ``ari_distributions`` computed via ``ari_ks``).
    save_path : str, optional
        If given, save the figure (``bbox_inches='tight'``, dpi=300).
    """
    n_tasks = len(data_list)
    if figsize is None:
        figsize = (12, 3 * n_tasks)

    fig, axs = plt.subplots(
        nrows=n_tasks,
        ncols=3,
        figsize=figsize,
        gridspec_kw={"hspace": 0.45, "wspace": 0.3},
        squeeze=False,
    )

    for i, data in enumerate(data_list):
        task_label = mappings["task_name_map"].get(data["task_name"], data["task_name"])
        k_vals = data["k_vals"]
        n_clusters = data["n_clusters"]
        ari_dists = data["ari_distributions"]

        # elbow
        ax_elbow = axs[i, 0]
        ax_elbow.plot(k_vals, data["inertias"], marker="o", color="lightblue")
        ax_elbow.axvline(n_clusters, color="red", linestyle="--", alpha=0.6)
        ax_elbow.set(xlabel="k", ylabel="Inertia", title=f"{task_label} — Elbow")

        # silhouette
        ax_sil = axs[i, 1]
        ax_sil.plot(k_vals, data["silhouettes"], marker="o", color="lightblue")
        ax_sil.axvline(n_clusters, color="red", linestyle="--", alpha=0.6)
        ax_sil.set(xlabel="k", ylabel="Silhouette", title=f"{task_label} — Silhouette")

        # ARI stability distributions per k (boxplot)
        ax_ari = axs[i, 2]
        if ari_dists:
            ks = sorted(ari_dists)
            ax_ari.boxplot(
                [ari_dists[k] for k in ks],
                positions=range(len(ks)),
                widths=0.6,
                showfliers=False,
            )
            ax_ari.set_xticks(range(len(ks)))
            ax_ari.set_xticklabels([str(k) for k in ks])
            if n_clusters in ks:
                ax_ari.axvline(ks.index(n_clusters), color="red", linestyle="--", alpha=0.6)
        else:
            ax_ari.text(
                0.5, 0.5, "no ARI runs", ha="center", va="center", transform=ax_ari.transAxes
            )
        ax_ari.set(xlabel="k", ylabel="ARI", title=f"{task_label} — Stability (ARI)")

    sns.despine()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)
    return fig
