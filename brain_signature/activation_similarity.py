"""Spatial similarity of neural signatures (Haufe maps) and average activation.

For each timepoint x contrast, correlates the signature's Haufe map with the group-average
condition_1 - condition_0 activation across ROIs. ROIs are spatially autocorrelated, so
parametric p values are anticonservative; significance comes from a spin test instead
(Alexander-Bloch et al., 2018): parcel centroids are randomly rotated on the spherical
surface, with the right hemisphere mirroring the left, and rotated parcels are matched
one-to-one to the originals (Hungarian assignment; Markello & Misic, 2021), so every null map
holds exactly the observed values.

The spin test needs a spherical surface, so it covers cortical (Destrieux) ROIs only. The
all-ROI and ASEG-only correlations are reported without a p value.

Reading the result: a Haufe map is cov(X, model output), and the output is trained to track the
condition. With balanced conditions, a perfect classifier's Haufe map is exactly proportional to
the raw mean difference. A positive correlation is therefore expected by construction, and the
size of r says more than its rejection of zero. Two choices speak to this:

- metric: "cohens_d" (paired d, as in the published maps) or "mean_diff" (raw units, as in the
  Haufe map; its correlation has the ceiling of 1 described above);
- sample: activation in "all" participants, in the signature's own "train" participants (both
  share noise with the signature) or only in the held-out "test" families, which the refit never saw.
"""

import re

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

from brain_signature.data import roi_key
from brain_signature.model import BaseTask

METHODS = ("pearson", "spearman")
METRICS = ("cohens_d", "mean_diff")
SAMPLES = ("all", "train", "test")
NOT_CORTEX = ("unknown", "medial.wall")


def parse_cortical_feature(feature: str) -> tuple | None:
    """(hemisphere, roi_key) of a Destrieux feature name; None for other features."""
    match = re.search(r"destrieux_(.+)\.(lh|rh)$", feature)
    return (match[2], roi_key(match[1])) if match else None


def parcel_centroids(vertices: np.ndarray, vertex_labels: np.ndarray, names: list) -> pd.DataFrame:
    """Unit-sphere centroid of each cortical parcel, indexed by roi_key."""
    unit = vertices / np.linalg.norm(vertices, axis=1, keepdims=True)
    centroids = {}
    for i, name in enumerate(names):
        key = roi_key(name.decode() if isinstance(name, bytes) else name)
        inside = vertex_labels == i
        if key in NOT_CORTEX or not inside.any():
            continue
        center = unit[inside].mean(axis=0)
        centroids[key] = center / np.linalg.norm(center)
    return pd.DataFrame(centroids, index=["x", "y", "z"]).T


def load_destrieux_centroids(filepaths: dict) -> pd.DataFrame:
    """Centroids of both hemispheres' Destrieux parcels, indexed by (hemi, roi_key).

    Labels are nilearn's fsaverage5 annotations. fsaverage5 is the first 10,242 vertices of
    the fsaverage spheres in resources/, so those give the matching coordinates.
    """
    from pathlib import Path

    from nilearn.datasets import fetch_atlas_surf_destrieux

    atlas = fetch_atlas_surf_destrieux(verbose=0)
    root = Path(filepaths["resources_path"])
    out = {}
    for hemi, vertex_labels in [("lh", atlas["map_left"]), ("rh", atlas["map_right"])]:
        sphere = nib.load(root / filepaths["brain_plot_resources"][f"{hemi}_sphere_fsavg"])
        vertices = sphere.darrays[0].data[: len(vertex_labels)]
        out[hemi] = parcel_centroids(vertices, vertex_labels, atlas["labels"])
    return pd.concat(out, names=["hemi", "roi"])


def generate_spins(centroids: pd.DataFrame, n_spins: int = 10000, seed: int = 42) -> np.ndarray:
    """Spun ROI order: an (n_spins, n_rois) array of row positions in `centroids`.

    values[spins[k]] is the k-th null map. Values stay within their hemisphere, and each spin
    is a permutation. Both hemispheres get the same rotation, mirrored across the midline.
    """
    hemis = centroids.index.get_level_values("hemi").to_numpy()
    xyz = centroids.to_numpy()
    left = Rotation.random(n_spins, random_state=np.random.RandomState(seed)).as_matrix()
    mirror = np.diag([-1.0, 1.0, 1.0])
    rotations = {"lh": left, "rh": mirror @ left @ mirror}

    spins = np.empty((n_spins, len(centroids)), dtype=np.int32)
    for hemi in np.unique(hemis):
        rows = np.flatnonzero(hemis == hemi)
        points = xyz[rows]
        for k, rotation in enumerate(rotations[hemi]):
            # maximizing cosine similarity to the rotated parcels minimizes total chord^2
            _, match = linear_sum_assignment(points @ (points @ rotation.T).T, maximize=True)
            spins[k, rows] = rows[match]
    return spins


def spin_test(x: np.ndarray, y: np.ndarray, spins: np.ndarray, method: str = "pearson") -> tuple:
    """Correlation of x and y, its two-sided spin p value, and the null correlations (x spun)."""
    if method not in METHODS:
        raise ValueError(f"Unknown correlation method {method!r}")
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("spin_test needs finite values for every ROI")
    if method == "spearman":
        x, y = rankdata(x), rankdata(y)
    x, y = (x - x.mean()) / x.std(), (y - y.mean()) / y.std()
    r = float(x @ y / len(x))
    null = x[spins] @ y / len(x)
    # tolerance: an identity spin must count as a tie despite rounding
    exceed = np.sum(np.abs(null) >= abs(r) - 1e-12)
    return r, float((1 + exceed) / (1 + len(null))), null


def activation_maps(task: BaseTask, timepoint: str, contrast: str) -> dict:
    """{sample: (DataFrame features x METRICS, n participant-visits)} of average activation."""
    diff = task.get_avg_activation(timepoint, contrast, return_avg=False)
    held_out = {row[0] for row in task.data[timepoint][contrast]["dataset"].test_subjects}
    in_test = diff.index.get_level_values("src_subject_id").isin(held_out)
    maps = {}
    for sample, rows in {"all": diff, "train": diff[~in_test], "test": diff[in_test]}.items():
        mean = rows.mean()
        maps[sample] = (
            pd.DataFrame({"cohens_d": mean / rows.std(), "mean_diff": mean}),
            len(rows),
        )
    return maps


class ActivationSimilarity:
    """Signature-activation correlations with spin tests; spins are shared across all maps."""

    def __init__(self, centroids: pd.DataFrame, n_spins: int = 10000, seed: int = 42):
        self.centroids = centroids
        self.n_spins = n_spins
        self.seed = seed
        self._spins = {}

    def spins_for(self, rois: pd.MultiIndex) -> np.ndarray:
        """Spins for one ROI set, generated once (tasks can differ in available ROIs)."""
        key = tuple(rois)
        if key not in self._spins:
            self._spins[key] = generate_spins(self.centroids.loc[rois], self.n_spins, self.seed)
        return self._spins[key]

    def cortical_rois(self, features: pd.Index) -> pd.Series:
        """feature -> (hemi, roi_key) for cortical features; error if one has no centroid."""
        parsed = {f: parse_cortical_feature(f) for f in features}
        parsed = {f: p for f, p in parsed.items() if p and p[1] not in NOT_CORTEX}
        missing = sorted(f for f, p in parsed.items() if p not in self.centroids.index)
        if missing:
            raise ValueError(f"No Destrieux parcel for cortical features: {missing}")
        if len(set(parsed.values())) != len(parsed):
            raise ValueError("Several features map to the same Destrieux parcel")
        if not parsed:
            raise ValueError("No cortical Destrieux features found")
        # fixed ROI order, so the spins don't depend on a task's column order
        return pd.Series(parsed, dtype=object).sort_values()

    def compare(self, task: BaseTask, timepoint: str, contrast: str) -> tuple:
        """Results table, long ROI maps and null distributions for one timepoint x contrast."""
        signature = task.neural_signature[timepoint][contrast]["haufe_features"]
        labels = {"task": task.task_name, "timepoint": timepoint, "contrast": contrast}
        rows, maps, nulls = [], [], []

        for sample, (activation, n) in activation_maps(task, timepoint, contrast).items():
            if set(activation.index) != set(signature.index):
                raise ValueError(f"{contrast}: signature and activation features differ")
            data = activation.assign(haufe=signature).dropna()
            cortical = self.cortical_rois(data.index)
            is_medial_wall = data.index.str.contains(r"destrieux_medial.wall", regex=True)
            data = data[~is_medial_wall]
            subcortical = data.index.difference(cortical.index)
            spins = self.spins_for(pd.MultiIndex.from_tuples(cortical, names=["hemi", "roi"]))
            cort = data.loc[cortical.index]
            maps.append(
                data.rename_axis("feature").reset_index().assign(sample=sample, n=n, **labels)
            )

            for metric in METRICS:
                for method in METHODS:
                    r, p, null = spin_test(cort["haufe"], cort[metric], spins, method)
                    sub = data.loc[subcortical]
                    ids = {**labels, "sample": sample, "metric": metric, "method": method}
                    rows.append(
                        {
                            **ids,
                            "n_participant_visits": n,
                            "n_cortical": len(cort),
                            "r_cortical": r,
                            "p_spin": p,
                            "null_sd": null.std(),
                            "null_abs_q95": np.quantile(np.abs(null), 0.95),
                            "n_spins": len(null),
                            "n_aseg": len(sub),
                            "r_aseg": sub["haufe"].corr(sub[metric], method=method)
                            if len(sub) > 2
                            else np.nan,
                            "r_all_rois": data["haufe"].corr(data[metric], method=method),
                        }
                    )
                    nulls.append(pd.DataFrame({"r_null": null.astype("float32")}).assign(**ids))
        return (
            pd.DataFrame(rows),
            pd.concat(maps, ignore_index=True),
            pd.concat(nulls, ignore_index=True),
        )


def add_fdr(results: pd.DataFrame) -> pd.DataFrame:
    """Benjamini-Hochberg p_fdr across every task, timepoint and contrast of one analysis variant."""
    variant = results.groupby(["sample", "metric", "method"])["p_spin"]
    return results.assign(p_fdr=variant.transform(lambda p: multipletests(p, method="fdr_bh")[1]))


def load_similarity(filepaths: dict) -> tuple:
    """(results, ROI maps) saved by slurm/fit_activation_similarity.py."""
    from pathlib import Path

    root = Path(filepaths["activation_similarity_path"])
    return (
        pd.read_csv(root / "activation_similarity.csv"),
        pd.read_parquet(root / "activation_similarity_maps.parquet"),
    )


METRIC_LABELS = {"cohens_d": "Cohen's d", "mean_diff": "mean difference"}
SAMPLE_LABELS = {
    "all": "all participants",
    "train": "training participants",
    "test": "held-out participants",
}
METHOD_LABELS = {"pearson": "Pearson r", "spearman": r"Spearman $\rho$"}


def _select(df: pd.DataFrame, **where) -> pd.DataFrame:
    for column, value in where.items():
        df = df[df[column] == value]
    return df


def plot_block_heatmap(
    results: pd.DataFrame,
    parameters: dict,
    task_order: list,
    task_labels: dict,
    column: str,
    columns: list,
    column_labels: list,
    value: str,
    p_value: str,
    value_label: str,
    note: str,
    alpha: float = 0.05,
    save_path: str | None = None,
):
    """Heatmap of correlations, contrasts x `columns`, one block per task.

    Cells print r; an asterisk marks p_value < alpha. `results` holds one analysis variant.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    blocks = {}
    for task in task_order:
        rows = results[results["task"] == task]
        names = parameters["contrast_names"][task]
        order = [c for c in names if c in set(rows["contrast"])]
        if order:
            r, p = (
                rows.pivot(index="contrast", columns=column, values=v).reindex(
                    index=order, columns=columns
                )
                for v in (value, p_value)
            )
            blocks[task] = (r, p, [names[c] for c in order])

    heights = [len(r) for r, _, _ in blocks.values()]
    fig, axes = plt.subplots(
        len(blocks),
        1,
        figsize=(4 + max(4, 1.05 * len(columns)), 0.42 * sum(heights) + 0.5 * len(blocks) + 1),
        gridspec_kw={"height_ratios": heights},
        squeeze=False,
        layout="constrained",
    )
    axes = axes[:, 0]
    for ax, (task, (r, p, names)) in zip(axes, blocks.items()):
        text = r.applymap(lambda v: "" if pd.isna(v) else f"{v:.2f}") + (p < alpha).replace(
            {True: "*", False: ""}
        )
        sns.heatmap(
            r,
            ax=ax,
            vmin=-1,
            vmax=1,
            cmap="coolwarm",
            annot=text,
            fmt="",
            annot_kws={"size": 11},
            linewidths=2,
            linecolor="white",
            cbar=False,
        )
        ax.set_title(task_labels.get(task, task), loc="left", fontsize=12, fontweight="semibold")
        ax.set_yticklabels(names, rotation=0, fontsize=11)
        ax.set(xlabel="", ylabel="")
        last = ax is axes[-1]
        ax.set_xticklabels(column_labels if last else [], rotation=0, fontsize=11)
        ax.tick_params(length=0)
    colorbar = fig.colorbar(axes[0].collections[0], ax=list(axes), shrink=0.6, pad=0.02)
    colorbar.set_label(value_label, fontsize=11)
    colorbar.outline.set_visible(False)
    fig.supxlabel(note, fontsize=10)
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_similarity_heatmap(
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
    """Cortical signature-activation correlation, contrast x timepoint (* = p_fdr < alpha)."""
    chosen = _select(results, sample=sample, metric=metric, method=method)
    timepoints = [t for t in parameters["timepoints"] if t in set(chosen["timepoint"])]
    return plot_block_heatmap(
        chosen,
        parameters,
        task_order,
        task_labels,
        column="timepoint",
        columns=timepoints,
        column_labels=[parameters["timepoint_names"][t] for t in timepoints],
        value="r_cortical",
        p_value="p_fdr",
        value_label=f"{METHOD_LABELS[method]} (cortical ROIs)",
        note=f"Activation: {METRIC_LABELS[metric]}, {SAMPLE_LABELS[sample]}.  "
        f"* spin test, FDR-adjusted p < {alpha:g}",
        alpha=alpha,
        save_path=save_path,
    )


def draw_similarity_scatter(ax, data: pd.DataFrame, stats: pd.Series, metric: str, method: str):
    """Haufe weight vs. average activation per ROI, for one task x contrast x timepoint.

    data: that slice of the ROI maps; stats: its row of the results. r, p and the
    least-squares line use cortical ROIs only, as in the spin test; ASEG (volumetric) ROIs
    are drawn for reference. Returns the text of r and p.
    """
    from matplotlib.ticker import MaxNLocator

    from brain_signature.brain_plots import power_of_ten

    exponent = power_of_ten(data["haufe"])
    x, y = data[metric], data["haufe"] / 10.0**exponent
    cortical = data["feature"].map(lambda f: parse_cortical_feature(f) is not None)
    ax.axhline(0, color="#d0d0d0", lw=0.8, zorder=0)
    ax.axvline(0, color="#d0d0d0", lw=0.8, zorder=0)
    # neutral inks: the colors belong to signature vs. activation in the stability panels
    ax.scatter(
        x[cortical],
        y[cortical],
        s=26,
        color="#5f6b7a",
        edgecolor="white",
        linewidth=0.5,
        label="Cortical region",
    )
    ax.scatter(
        x[~cortical],
        y[~cortical],
        s=34,
        facecolor="white",
        edgecolor="#191919",
        linewidth=1,
        marker="^",
        label="Subcortical region (not in correlation)",
    )
    ends = np.array([x[cortical].min(), x[cortical].max()])
    slope, intercept = np.polyfit(x[cortical], y[cortical], 1)
    ax.plot(ends, intercept + slope * ends, color="#191919", lw=1.5)

    unit = rf" ($\times 10^{{{exponent}}}$)" if exponent else ""
    ax.set_ylabel(f"Haufe weight{unit}")
    ax.set_xlabel(f"Average activation ({METRIC_LABELS[metric]})")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.spines[["top", "right"]].set_visible(False)

    p = stats["p_spin"]
    p_text = "< 0.001" if p < 0.001 else f"= {p:.3f}"
    return (
        f"{METHOD_LABELS[method]} = {stats['r_cortical']:.2f}, "
        rf"$p_{{\mathrm{{spin}}}}$ {p_text}"
    )
