"""Signature vs. activation across waves, on synthetic ROI maps with planted change."""

import numpy as np
import pandas as pd
import pytest
from tests.test_activation_similarity import centroids  # noqa: F401

from brain_signature.activation_similarity import METHODS, METRICS, ActivationSimilarity
from brain_signature.paper_figures import FOCAL_CONTRASTS
from brain_signature.temporal_similarity import (
    compare_waves,
    plot_change_heatmap,
    plot_focal_similarity,
)

TASKS = ["nback", "sst", "mid"]


def _maps(centroids, timepoints, contrasts, coupled=True):  # noqa: F811
    """Signature and activation share a stable base; changes are shared only if `coupled`.

    Each wave's signature is on its own arbitrary scale, as Haufe weights are.
    """
    rng = np.random.default_rng(0)
    features = [f"tfmri_x.destrieux_{roi}.{h}" for h, roi in centroids.index]
    out = []
    for task, contrast in contrasts:
        base = rng.normal(size=80)
        for wave, timepoint in enumerate(timepoints):
            change = rng.normal(size=80)
            other = change if coupled else rng.normal(size=80)
            haufe = (base + 0.5 * change) * 10.0**-wave
            activation = base + 0.5 * other + rng.normal(scale=0.05, size=80)
            for sample in ("all", "train", "test"):
                out.append(
                    pd.DataFrame(
                        {
                            "feature": features,
                            "haufe": haufe,
                            "cohens_d": activation,
                            "mean_diff": 2 * activation,
                        }
                    ).assign(task=task, contrast=contrast, timepoint=timepoint, sample=sample)
                )
    # row order must not matter
    return pd.concat(out).sample(frac=1, random_state=0)


@pytest.fixture(scope="module")
def analysis(centroids):  # noqa: F811
    return ActivationSimilarity(centroids, n_spins=200)


def test_shared_change_is_recovered_despite_wave_specific_scale(
    centroids,  # noqa: F811
    analysis,
    parameters,
):
    maps = _maps(centroids, parameters["timepoints"], [("sst", "cs-cg")])
    out = compare_waves(maps, analysis, parameters["timepoints"])
    assert len(out) == 6 * 3 * 2 * 2  # wave pairs x samples x metrics x methods
    order = parameters["timepoints"].index
    assert all(order(a) < order(b) for a, b in zip(out["earlier"], out["later"]))
    assert (out["r_change"] > 0.9).all()
    assert (out["p_spin_change"] < 0.02).all()


def test_unshared_change_is_not_reported_as_coupled(centroids, analysis, parameters):  # noqa: F811
    """Maps that agree at every wave can still change independently."""
    maps = _maps(centroids, parameters["timepoints"], [("sst", "cs-cg")], coupled=False)
    out = compare_waves(maps, analysis, parameters["timepoints"])
    assert (out["r_signature"] > 0.5).all()
    assert (out["r_activation"] > 0.5).all()
    assert out["r_change"].abs().mean() < 0.25


def test_stability_matches_direct_correlation(centroids, analysis, parameters):  # noqa: F811
    maps = _maps(centroids, parameters["timepoints"], [("sst", "cs-cg")])
    out = compare_waves(maps, analysis, parameters["timepoints"])
    row = out.query("sample == 'train' and metric == 'cohens_d' and method == 'pearson'").iloc[0]
    wide = maps[maps["sample"] == "train"].pivot(index="feature", columns="timepoint")
    for column, name in [("haufe", "r_signature"), ("cohens_d", "r_activation")]:
        expected = wide[column][row["earlier"]].corr(wide[column][row["later"]])
        np.testing.assert_allclose(row[name], expected)


def test_change_heatmap(centroids, analysis, parameters):  # noqa: F811
    contrasts = [(t, c) for t in TASKS for c in parameters["contrast_names"][t]]
    maps = _maps(centroids, parameters["timepoints"], contrasts)
    out = compare_waves(maps, analysis, parameters["timepoints"])
    fig = plot_change_heatmap(out, parameters, TASKS, {})
    assert len([t for ax in fig.axes for t in ax.texts]) == 6 * 15


def test_focal_figure_uses_the_right_sample_in_each_panel(
    centroids,  # noqa: F811
    analysis,
    parameters,
):
    maps = _maps(centroids, parameters["timepoints"], list(FOCAL_CONTRASTS.items()))
    waves = compare_waves(maps, analysis, parameters["timepoints"])
    # a distinct r per sample, and distinct stability per sample
    r = {"all": 0.11, "train": 0.22, "test": 0.33}
    keys = ["task", "contrast", "timepoint", "sample"]
    results = pd.concat(
        [
            maps[keys].drop_duplicates().assign(metric=metric, method=method, p_spin=0.0004)
            for metric in METRICS
            for method in METHODS
        ]
    ).assign(r_cortical=lambda x: x["sample"].map(r))
    waves["r_activation"] = waves["sample"].map({k: v + 0.5 for k, v in r.items()})

    fig = plot_focal_similarity(results, maps, waves, parameters, FOCAL_CONTRASTS, TASKS, {})
    assert len(fig.axes) == 6
    title = fig.axes[2].get_title(loc="left")
    assert "0.33" in title and "< 0.001" in title
    assert len(fig.axes[2].collections[0].get_offsets()) == 80

    stability = fig.axes[5]
    np.testing.assert_allclose(stability.collections[2].get_offsets()[:, 0], 0.72)
    labels = [t.get_text() for t in fig.axes[3].get_yticklabels()]
    # shortest gaps first
    assert labels[0] == "Baseline \N{RIGHTWARDS ARROW} Year 2"
    assert labels[-1] == "Baseline \N{RIGHTWARDS ARROW} Year 6"
