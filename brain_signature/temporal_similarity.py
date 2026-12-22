"""Neural signatures vs. average activation across waves.

Works on the ROI maps saved by slurm/fit_activation_similarity.py. For each contrast and pair
of waves, over cortical ROIs and with the same spins as brain_signature/activation_similarity.py:

- stability: correlation of a map with itself between the two waves, for the signature
  (r_signature) and for activation (r_activation). Compare them with activation from the
  "train" sample: the signature's own participants, so both maps rest on the same data. The
  smaller "test" sample makes activation look less stable just by being noisier.
- change: correlation of the signature's change with activation's change, later - earlier wave
  (r_change). Use the "test" sample here, so noise shared by the two maps isn't counted as shared
  change. Haufe weights scale with how strongly each wave's model is regularized, so every map
  is z-scored across ROIs first: change means change in spatial pattern, not overall size.

Spin p values test each correlation against 0. They don't test whether r_signature differs from
r_activation; that needs resampling participants.
"""

from itertools import combinations

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from brain_signature.activation_similarity import (
    METHOD_LABELS,
    METHODS,
    METRIC_LABELS,
    METRICS,
    SAMPLE_LABELS,
    ActivationSimilarity,
    _select,
    draw_similarity_scatter,
    plot_block_heatmap,
    spin_test,
)

QUANTITIES = ("signature", "activation", "change")


def _zscore(maps: pd.DataFrame) -> pd.DataFrame:
    return (maps - maps.mean()) / maps.std(ddof=0)


def compare_waves(
    maps: pd.DataFrame, analysis: ActivationSimilarity, timepoints: list
) -> pd.DataFrame:
    """One row per task x contrast x sample x metric x method x pair of waves.

    maps: long ROI maps from ActivationSimilarity.compare(). timepoints: waves in order.
    """
    rows = []
    for (task, contrast, sample), data in maps.groupby(["task", "contrast", "sample"], sort=False):
        waves = [t for t in timepoints if t in set(data["timepoint"])]
        wide = {
            v: data.pivot(index="feature", columns="timepoint", values=v)[waves].dropna()
            for v in ("haufe", *METRICS)
        }
        shared = wide["haufe"].index
        for metric in METRICS:
            shared = shared.intersection(wide[metric].index)
        cortical = analysis.cortical_rois(shared)
        spins = analysis.spins_for(pd.MultiIndex.from_tuples(cortical, names=["hemi", "roi"]))
        wide = {v: _zscore(df.loc[cortical.index]) for v, df in wide.items()}
        signature = wide["haufe"]

        for earlier, later in combinations(waves, 2):
            for metric in METRICS:
                activation = wide[metric]
                pairs = {
                    "signature": (signature[earlier], signature[later]),
                    "activation": (activation[earlier], activation[later]),
                    "change": (
                        signature[later] - signature[earlier],
                        activation[later] - activation[earlier],
                    ),
                }
                for method in METHODS:
                    row = {
                        "task": task,
                        "contrast": contrast,
                        "sample": sample,
                        "metric": metric,
                        "method": method,
                        "earlier": earlier,
                        "later": later,
                        "n_cortical": len(cortical),
                    }
                    for name, (x, y) in pairs.items():
                        row[f"r_{name}"], row[f"p_spin_{name}"], _ = spin_test(x, y, spins, method)
                    rows.append(row)

    results = pd.DataFrame(rows)
    variant = results.groupby(["sample", "metric", "method"])
    for name in QUANTITIES:
        results[f"p_fdr_{name}"] = variant[f"p_spin_{name}"].transform(
            lambda p: multipletests(p, method="fdr_bh")[1]
        )
    return results


def _add_pair_labels(results: pd.DataFrame, parameters: dict) -> tuple:
    """(results with a `pair` label column, labels ordered by gap between waves, then start)."""
    names, order = parameters["timepoint_names"], parameters["timepoints"]

    def label(earlier, later):
        return f"{names[earlier]} \N{RIGHTWARDS ARROW} {names[later]}"

    seen = set(zip(results["earlier"], results["later"]))
    pairs = sorted(
        (p for p in combinations(order, 2) if p in seen),
        key=lambda p: (order.index(p[1]) - order.index(p[0]), order.index(p[0])),
    )
    column = [label(a, b) for a, b in zip(results["earlier"], results["later"])]
    return results.assign(pair=column), [label(*p) for p in pairs]


def plot_change_heatmap(
    results: pd.DataFrame,
    parameters: dict,
    task_order: list,
    task_labels: dict,
    sample: str = "test",
    metric: str = "cohens_d",
    method: str = "pearson",
    alpha: float = 0.05,
    save_path: str | None = None,
):
    """Signature change vs. activation change, contrast x pair of waves (* = p_fdr < alpha)."""
    chosen = _select(results, sample=sample, metric=metric, method=method)
    chosen, pairs = _add_pair_labels(chosen, parameters)
    return plot_block_heatmap(
        chosen,
        parameters,
        task_order,
        task_labels,
        column="pair",
        columns=pairs,
        column_labels=[
            p.replace(" \N{RIGHTWARDS ARROW} ", " \N{RIGHTWARDS ARROW}\n") for p in pairs
        ],
        value="r_change",
        p_value="p_fdr_change",
        value_label=f"{METHOD_LABELS[method]}, signature change vs. activation change",
        note=f"Change in z-scored cortical maps.  Activation: {METRIC_LABELS[metric]}, "
        f"{SAMPLE_LABELS[sample]}.\n* spin test, FDR-adjusted p < {alpha:g}",
        alpha=alpha,
        save_path=save_path,
    )


def draw_stability(ax, rows: pd.DataFrame, pairs: list):
    """Between-wave correlation of the signature and of activation, one line per wave pair."""
    series = {  # label -> (column, color, marker)
        "Neural signature": ("r_signature", "#257de0", "o"),
        "Average activation": ("r_activation", "#f47230", "D"),
    }
    rows = rows.set_index("pair").reindex(pairs)
    y = np.arange(len(pairs))
    ax.hlines(y, rows["r_signature"], rows["r_activation"], color="#c4c4c4", lw=2, zorder=1)
    for label, (column, color, marker) in series.items():
        ax.scatter(
            rows[column],
            y,
            s=54,
            color=color,
            marker=marker,
            edgecolor="white",
            linewidth=0.8,
            label=label,
            zorder=2,
        )
    ax.set_yticks(y, pairs)
    ax.set_ylim(len(pairs) - 0.5, -0.5)
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def plot_focal_similarity(
    results: pd.DataFrame,
    maps: pd.DataFrame,
    waves: pd.DataFrame,
    parameters: dict,
    focal_contrasts: dict,
    task_order: list,
    task_labels: dict,
    timepoint: str = "baseline_year_1_arm_1",
    metric: str = "cohens_d",
    method: str = "pearson",
    fontsize: int = 11,
    save_path: str | None = None,
):
    """Supplement figure: signature vs. activation for each task's focal contrast.

    A: signature weights vs. activation across regions at `timepoint`, with activation from
    held-out ("test") participants. B: between-wave correlation of each map, with activation
    from the signature's own ("train") participants; see the module docstring for why the two
    panels use different samples.
    """
    import matplotlib.pyplot as plt

    n = len(task_order)
    size = {
        "font.size": fontsize,
        "axes.labelsize": fontsize,
        "axes.titlesize": fontsize,
        "xtick.labelsize": fontsize - 1,
        "ytick.labelsize": fontsize - 1,
        "legend.fontsize": fontsize,
    }
    with plt.rc_context(size):
        fig = plt.figure(figsize=(10, 8))
        # placed by hand so both rows' columns line up, with room for each row's legend
        grid = {"left": 0.15, "right": 0.99, "wspace": 0.36}
        top = fig.add_gridspec(1, n, bottom=0.59, top=0.90, **grid).subplots(squeeze=False)[0]
        bottom = fig.add_gridspec(1, n, bottom=0.12, top=0.42, **grid).subplots(
            sharex=True, sharey=True, squeeze=False
        )[0]

        chosen, pairs = _add_pair_labels(
            _select(waves, sample="train", metric=metric, method=method), parameters
        )
        for ax_a, ax_b, task in zip(top, bottom, task_order):
            where = {"task": task, "contrast": focal_contrasts[task]}
            at = {**where, "timepoint": timepoint, "sample": "test"}
            stats = _select(results, **at, metric=metric, method=method)
            if len(stats) != 1:
                raise ValueError(f"Expected one result for {at}, found {len(stats)}")
            text = draw_similarity_scatter(
                ax_a, _select(maps, **at), stats.iloc[0], metric, method
            )
            name = parameters["contrast_names"][task][focal_contrasts[task]]
            ax_a.set_title(f"{task_labels.get(task, task)}\n{name}\n{text}", loc="left")
            draw_stability(ax_b, _select(chosen, **where), pairs)
        bottom[n // 2].set_xlabel(f"{METHOD_LABELS[method]} between waves (cortical regions)")

        wave = parameters["timepoint_names"][timepoint]
        for letter, heading, axes, y in [
            ("A", f"Signature vs. activation, {wave.lower()} (held-out participants)", top, 1.03),
            ("B", "Stability between waves (training participants)", bottom, 0.475),
        ]:
            fig.text(0.01, y, letter, fontsize=fontsize + 4, fontweight="bold", va="top")
            fig.text(0.045, y - 0.003, heading, fontweight="semibold", va="top")
            box = axes[0].get_position()
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=((grid["left"] + grid["right"]) / 2, box.y0 - 0.06),
                ncol=2,
                frameon=False,
            )
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig
