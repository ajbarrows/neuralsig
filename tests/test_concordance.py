"""Within-between model of task performance vs. signature scores (synthetic data)."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from brain_signature.concordance import (
    add_derived_phenotypes,
    assemble_concordance_frame,
    concordance_table,
    decompose,
    fit_within_between,
    plot_concordance,
    wave_means,
)

WAVES = ["w0", "w2", "w4", "w6"]


def _cohort(n=300, within=0.2, between=0.6, age_effect=0.5, seed=0):
    """Signature score and performance for n participants over four waves.

    Performance and score both rise with age (shared development). A stable trait moves a
    participant's average performance and score together (the between-person effect), and
    visit-to-visit performance moves the score by ``within``. Siblings share families.
    """
    rng = np.random.default_rng(seed)
    scores, perf, covars, family = [], [], [], {}
    for i in range(n):
        sid = f"s{i}"
        family[sid] = f"f{i // 2}" if i % 10 == 0 else f"f{i}"  # some sibling pairs
        trait, sex, site = rng.normal(), rng.integers(0, 2), rng.integers(0, 4)
        age0 = rng.uniform(9, 10.5)
        for k, wave in enumerate(WAVES):
            age = age0 + 2 * k + rng.normal(0, 0.3)
            dev = rng.normal()
            p = trait + 0.5 * (age - 13) + dev
            s = between * trait + age_effect * (age - 13) + within * dev + rng.normal(0, 0.5)
            scores.append({"src_subject_id": sid, "eventname": wave, "diff": s})
            perf.append({"src_subject_id": sid, "eventname": wave, "perf": p})
            covars.append(
                {
                    "src_subject_id": sid,
                    "eventname": wave,
                    "age": age,
                    "motion": rng.gamma(2, 0.1),
                    "sex": sex,
                    "site": site,
                }
            )
    idx = ["src_subject_id", "eventname"]
    return (
        pd.DataFrame(scores),
        pd.DataFrame(perf).set_index(idx)["perf"],
        pd.DataFrame(covars).set_index(idx),
        pd.Series(family),
    )


def test_decompose_splits_each_visit_into_person_mean_and_deviation():
    df = pd.DataFrame({"src_subject_id": ["a", "a", "a", "b"], "x": [1.0, 2.0, 3.0, 10.0]})
    out = decompose(df, "x")
    assert out["x_within"].tolist() == [-1.0, 0.0, 1.0, 0.0]
    # person means 2 and 10, centered on their mean (6), each participant counted once
    assert out["x_between"].tolist() == [-4.0, -4.0, -4.0, 4.0]


def test_assemble_flips_lower_is_better_and_drops_incomplete_rows():
    scores, perf, covars, family = _cohort(n=20)
    covars.iloc[0, covars.columns.get_loc("motion")] = np.nan
    family = family.drop("s3")

    up = assemble_concordance_frame(scores, perf, covars, family, higher_is_better=True)
    down = assemble_concordance_frame(scores, perf, covars, family, higher_is_better=False)

    assert len(up) == 20 * 4 - 1
    assert np.allclose(up["perf"], -down["perf"])
    assert np.isclose(up["score"].mean(), 0) and np.isclose(up["score"].std(ddof=0), 1)
    # participant without a family ID is their own family
    assert (up.loc[up["src_subject_id"] == "s3", "family_id"] == "s3").all()
    assert np.allclose(up.groupby("src_subject_id")["perf_within"].sum(), 0)


def test_unused_site_category_does_not_make_the_design_singular():
    """Categorical site with a level no row uses (as in the real covariates)."""
    scores, perf, covars, family = _cohort(n=120, seed=7)
    covars["site"] = pd.Categorical(covars["site"], categories=[0, 1, 2, 3, 99])
    covars["sex"] = pd.Categorical(covars["sex"])
    df = assemble_concordance_frame(scores, perf, covars, family)

    assert list(df["site"].cat.categories) == [0, 1, 2, 3]
    assert np.isfinite(fit_within_between(df)["coefficients"]["coef"]).all()


def test_recovers_separate_within_and_between_effects():
    df = assemble_concordance_frame(*_cohort(within=0.2, between=0.8))
    fit = fit_within_between(df)
    coef = fit["coefficients"]["coef"]

    assert coef["perf_within"] > 0
    assert coef["perf_between"] > 2 * coef["perf_within"]
    assert fit["contextual"]["coef"] == pytest.approx(coef["perf_between"] - coef["perf_within"])
    assert fit["contextual"]["pvalue"] < 0.05
    assert fit["n_obs"] == 1200 and fit["n_subjects"] == 300 and fit["n_subjects_repeated"] == 300


def test_shared_development_is_not_mistaken_for_a_within_person_effect():
    """Both measures rise with age; the person-centered correlation alone would see that."""
    df = assemble_concordance_frame(*_cohort(within=0.0, age_effect=0.5, seed=3))
    centered = np.corrcoef(
        df["perf_within"], df.groupby("src_subject_id")["score"].transform(lambda s: s - s.mean())
    )[0, 1]
    fit = fit_within_between(df)
    w = fit["coefficients"].loc["perf_within"]

    assert centered > 0.3  # unadjusted within-person association: development
    assert w["ci_low"] < 0 < w["ci_high"]  # adjusted for visit and age: none


def test_table_and_figure():
    df = assemble_concordance_frame(*_cohort(n=120, seed=5))
    fit = fit_within_between(df)
    data = [
        dict(task_name=t, contrast="c", phenotype="p", higher_is_better=True, frame=df, **fit)
        for t in ("mid", "sst")
    ]
    mappings = {
        "task_name_map": {"mid": "MID", "sst": "SST"},
        "contrast_names": {"mid": {"c": "Contrast"}, "sst": {"c": "Contrast"}},
        "phenotype_maps": {"p": "Performance"},
    }
    table = concordance_table(data, mappings)
    assert table["task"].tolist() == ["MID", "SST"]
    assert table.loc[0, "within_coef"] == fit["coefficients"].loc["perf_within", "coef"]
    assert {"between_pvalue", "contextual_ci_high", "n_families"} <= set(table.columns)

    fig = plot_concordance(data, mappings, wave_labels={w: w.upper() for w in WAVES})
    assert len(fig.axes) == 2 * 2 + 1  # performance and score per task, then coefficients
    assert fig.axes[0].get_title().startswith("MID") and fig.axes[2].get_title().startswith("SST")
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == ["W0", "W2", "W4", "W6"]
    ax = fig.axes[-1]
    top = max(zip(ax.get_yticks(), ax.get_yticklabels()), key=lambda tl: tl[0])[1]
    assert top.get_text().startswith("MID")  # first task at the top


def test_wave_means_follow_wave_order_with_normal_ci():
    frame = pd.DataFrame({"eventname": ["b", "b", "a", "a", "a"], "y": [1.0, 3.0, 0.0, 1.0, 2.0]})
    m = wave_means(frame, "y", ["a", "b"])
    assert m.index.tolist() == ["a", "b"] and m["mean"].tolist() == [1.0, 2.0]
    assert m["n"].tolist() == [3, 2]
    assert np.allclose(m["ci_high"] - m["mean"], 1.959964 * m["sem"])


def test_derived_phenotype_is_a_minus_b_and_skips_missing_inputs(capsys):
    df = pd.DataFrame({"reward": [300.0, 280.0], "neutral": [320.0, 270.0]})
    out = add_derived_phenotypes(
        df, {"speedup": ["reward", "neutral"], "other": ["reward", "absent"]}
    )
    assert out["speedup"].tolist() == [-20.0, 10.0]
    assert "other" not in out and "cannot derive other" in capsys.readouterr().out
