"""Signature-activation correlations and the spin test, on synthetic maps."""

import numpy as np
import pandas as pd
import pytest
from tests.test_refit_signature import CONTRAST, TIMEPOINT, task  # noqa: F401

from brain_signature import activation_similarity as asim


def _sphere(n, seed=0):
    xyz = np.random.default_rng(seed).normal(size=(n, 3))
    return xyz / np.linalg.norm(xyz, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def centroids():
    """40 parcels per hemisphere; the right hemisphere mirrors the left."""
    left = pd.DataFrame(_sphere(40), columns=list("xyz"), index=[f"roi{i}" for i in range(40)])
    return pd.concat({"lh": left, "rh": left * [-1, 1, 1]}, names=["hemi", "roi"])


@pytest.fixture(scope="module")
def spins(centroids):
    return asim.generate_spins(centroids, n_spins=300, seed=1)


def test_feature_names_match_atlas_labels():
    parse = asim.parse_cortical_feature
    label = asim.roi_key("G_and_S_cingul-Mid-Ant")
    assert parse("tfmri_mid_beta_cort.destrieux_g_and_s_cingul.mid.ant.lh") == ("lh", label)
    assert parse("tfmri_sst_beta_cort.destrieux_g.and.s.cingul.mid.ant.rh") == ("rh", label)
    assert parse("tfmri_mid_beta_subcort.aseg_putamen.lh") is None


def test_spins_permute_within_hemisphere(spins):
    assert (np.sort(spins[:, :40], axis=1) == np.arange(40)).all()
    assert (np.sort(spins[:, 40:], axis=1) == np.arange(40, 80)).all()


def test_hemispheres_are_mirrored(spins):
    np.testing.assert_array_equal(spins[:, :40], spins[:, 40:] - 40)


def test_spins_are_reproducible_and_seeded(centroids, spins):
    np.testing.assert_array_equal(spins, asim.generate_spins(centroids, 300, seed=1))
    assert (spins != asim.generate_spins(centroids, 300, seed=2)).any()


def test_spins_preserve_neighborhoods(centroids, spins):
    """A smooth map stays smooth when spun, unlike when shuffled."""
    xyz = centroids.to_numpy()[:40]
    near = (xyz @ xyz.T - 2 * np.eye(40)).argmax(axis=1)
    smooth = xyz[:, 2]

    def neighbor_r(order):
        return np.corrcoef(smooth[order], smooth[order][near])[0, 1]

    rng = np.random.default_rng(0)
    spun = np.mean([neighbor_r(s[:40]) for s in spins])
    shuffled = np.mean([neighbor_r(rng.permutation(40)) for _ in spins])
    assert spun > 0.7
    assert abs(shuffled) < 0.2


@pytest.mark.parametrize("method", asim.METHODS)
def test_spin_test_matches_direct_correlation(spins, method):
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=80), rng.normal(size=80)
    r, p, null = asim.spin_test(x, y, spins, method)
    np.testing.assert_allclose(r, pd.Series(x).corr(pd.Series(y), method=method))
    expected = [pd.Series(x[s]).corr(pd.Series(y), method=method) for s in spins[:5]]
    np.testing.assert_allclose(null[:5], expected)
    assert p == (1 + (np.abs(null) >= abs(r)).sum()) / 301


def test_spin_test_detects_identity_and_never_returns_zero(centroids, spins):
    x = np.random.default_rng(4).normal(size=80)
    r, p, _ = asim.spin_test(x, 2 * x + 1, spins)
    np.testing.assert_allclose(r, 1)
    # a small enough rotation returns every parcel to itself, which is a legitimate tie
    identity = (spins == np.arange(80)).all(axis=1).sum()
    np.testing.assert_allclose(p, (1 + identity) / 301)
    # an identity spin is a tie, not an exceedance lost to rounding
    assert asim.spin_test(x, x, np.arange(80)[None])[1] == 1
    with pytest.raises(ValueError, match="finite"):
        asim.spin_test(np.r_[np.nan, x[1:]], x, spins)


def test_spin_test_controls_false_positives_for_smooth_maps(centroids, spins):
    """Independent smooth maps: spins hold the error rate that shuffling inflates."""
    rng = np.random.default_rng(5)
    xyz = centroids.to_numpy()
    kernel = np.exp(4 * (xyz @ xyz.T - 1))
    kernel[:40, 40:] = kernel[40:, :40] = 0
    shuffles = np.array([rng.permutation(80) for _ in range(300)])
    draws = np.linalg.cholesky(kernel + 1e-8 * np.eye(80)) @ rng.normal(size=(80, 400))
    p_spin = [asim.spin_test(draws[:, i], draws[:, i + 1], spins)[1] for i in range(0, 400, 2)]
    p_perm = [asim.spin_test(draws[:, i], draws[:, i + 1], shuffles)[1] for i in range(0, 400, 2)]
    assert np.mean(np.array(p_spin) < 0.05) < 0.12
    assert np.mean(np.array(p_perm) < 0.05) > 0.2


def test_activation_maps_split_and_metrics(task):  # noqa: F811
    maps = asim.activation_maps(task, TIMEPOINT, CONTRAST)
    diff = task.get_avg_activation(TIMEPOINT, CONTRAST, return_avg=False)
    split = task.neural_signature[TIMEPOINT][CONTRAST]["split"]
    all_map, n_all = maps["all"]
    test_map, n_test = maps["test"]
    assert n_all == len(diff)
    assert n_test == (split == "test").sum() > 0
    assert maps["train"][1] == n_all - n_test
    pd.testing.assert_series_equal(
        all_map["cohens_d"], task.get_avg_activation(TIMEPOINT, CONTRAST), check_names=False
    )
    held_out = diff[diff.index.isin(split.index[split == "test"])]
    pd.testing.assert_series_equal(test_map["mean_diff"], held_out.mean(), check_names=False)


class FakeTask:
    """80 cortical + 4 subcortical ROIs + medial wall; activation proportional to the signature."""

    task_name = "sst"

    def __init__(self, centroids):
        rng = np.random.default_rng(6)
        cortical = [f"tfmri_sst_beta_cort.destrieux_{roi}.{h}" for h, roi in centroids.index]
        self.features = [
            *rng.permutation(cortical),
            *[f"tfmri_sst_beta_subcort.aseg_x{i}.lh" for i in range(4)],
            "tfmri_sst_beta_cort.destrieux_medial_wall.lh",
        ]
        signal = pd.Series(rng.normal(size=85), index=self.features)
        # the signature's own order differs from the activation's
        self.neural_signature = {
            TIMEPOINT: {CONTRAST: {"haufe_features": signal.sample(frac=1, random_state=0)}}
        }
        index = pd.MultiIndex.from_product(
            [[f"S{i}" for i in range(50)], [TIMEPOINT]], names=["src_subject_id", "eventname"]
        )
        self.diff = pd.DataFrame(
            signal.to_numpy() + rng.normal(scale=0.5, size=(50, 85)),
            index=index,
            columns=self.features,
        )

        class Dataset:
            test_subjects = [(f"S{i}", TIMEPOINT, "sst_cs") for i in range(10)]

        self.data = {TIMEPOINT: {CONTRAST: {"dataset": Dataset}}}

    def get_avg_activation(self, timepoint, contrast, return_avg=True):
        return self.diff


def test_compare_recovers_planted_similarity(centroids):
    analysis = asim.ActivationSimilarity(centroids, n_spins=200)
    results, maps, nulls = analysis.compare(FakeTask(centroids), TIMEPOINT, CONTRAST)
    assert len(results) == 12  # 3 samples x 2 metrics x 2 methods
    assert (results["n_cortical"] == 80).all()
    assert (results["n_aseg"] == 4).all()  # medial wall in neither
    assert (results["r_cortical"] > 0.8).all()
    assert np.allclose(results["p_spin"], 1 / 201)
    assert set(results.groupby("sample")["n_participant_visits"].first()) == {50, 40, 10}
    assert len(nulls) == 12 * 200
    assert len(maps) == 3 * 84
    assert "src_subject_id" not in maps

    fdr = asim.add_fdr(results)
    assert (fdr["p_fdr"] >= fdr["p_spin"]).all()


def test_unknown_parcel_is_an_error(centroids):
    analysis = asim.ActivationSimilarity(centroids, n_spins=2)
    with pytest.raises(ValueError, match="No Destrieux parcel"):
        analysis.cortical_rois(pd.Index(["tfmri_x.destrieux_nonsense.lh"]))


@pytest.fixture(scope="module")
def synthetic_results(centroids, parameters):
    """Results and maps for every task, timepoint and active contrast, from fake tasks."""
    analysis = asim.ActivationSimilarity(centroids, n_spins=50)
    results, maps = [], []
    for name, contrasts in parameters["contrast_names"].items():
        for timepoint in parameters["timepoints"]:
            for contrast in contrasts:
                result, roi_maps, _ = analysis.compare(FakeTask(centroids), TIMEPOINT, CONTRAST)
                ids = {"task": name, "timepoint": timepoint, "contrast": contrast}
                results.append(result.assign(**ids))
                maps.append(roi_maps.assign(**ids))
    return asim.add_fdr(pd.concat(results, ignore_index=True)), pd.concat(maps, ignore_index=True)


def test_heatmap_marks_only_fdr_significant_cells(synthetic_results, parameters):
    results, _ = synthetic_results
    results = results.assign(p_fdr=0.5)
    hit = (results["task"] == "sst") & (results["contrast"] == "cs-cg")
    results.loc[hit & (results["timepoint"] == TIMEPOINT), "p_fdr"] = 0.01
    fig = asim.plot_similarity_heatmap(results, parameters, ["nback", "sst", "mid"], {})
    cells = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert len(cells) == 4 * (2 + 3 + 10)
    assert sum(c.endswith("*") for c in cells) == 1
