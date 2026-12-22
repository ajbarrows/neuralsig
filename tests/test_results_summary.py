"""numbers.tex macros and the generated results summary (synthetic data only)."""

import pandas as pd
import pytest
from test_refit_signature import CONTRAST, TIMEPOINT, task  # noqa: F401 (fixture)

from brain_signature.latex import Macros, latex_macros, macro_name
from brain_signature.results_summary import (
    PaperResults,
    auc_table,
    icc_table,
    paper_macros,
    results_markdown,
    split_counts,
)

# --- LaTeX macros: the rules from reports/papers/README.md --------------------------------


def test_macro_names_are_letters_only():
    assert macro_name("auc", "nback", "2b-0b", "Year 2") == "aucNbackTwoBZeroBYearTwo"
    assert macro_name("beta", "mid", "Lacks Perserverence") == "betaMidLacksPerserverence"
    assert macro_name("nOverall") == "nOverall"


def test_integers_get_separators_and_floats_are_refused():
    tex = latex_macros({"nSubjects": 11868, "meanAge": "9.92"})
    assert "\\newcommand{\\nSubjects}{11,868}" in tex
    assert "\\newcommand{\\meanAge}{9.92}" in tex
    with pytest.raises(TypeError, match="format"):
        latex_macros({"meanAge": 9.92})
    with pytest.raises(ValueError, match="letters only"):
        latex_macros({"n_subjects": 1})


def test_a_name_used_twice_is_refused():
    m = Macros()
    m.add(["auc", "mid", "ra-na"], "0.700", "x")
    with pytest.raises(ValueError, match="twice"):
        m.add(["auc", "Mid", "RaNa"], "0.700", "y")


# --- numbers from a fitted (synthetic) model -----------------------------------------------


def test_split_counts_add_up(task):  # noqa: F811
    c = split_counts(task.data[TIMEPOINT][CONTRAST]["dataset"])
    assert c["n"] == c["n_train"] + c["n_test"] == 60
    assert c["n_families"] == c["n_train_families"] + c["n_test_families"]
    assert 0 < c["n_test"] < c["n_train"]


def test_auc_and_icc_tables_read_the_model(task):  # noqa: F811
    auc = auc_table([task], {"sst": [CONTRAST]})
    assert len(auc) == 1 and auc.loc[0, "timepoint"] == TIMEPOINT
    assert 0.5 < auc.loc[0, "auc"] <= 1 and 0.5 < auc.loc[0, "refit_test_auc"] <= 1
    icc = icc_table([task], {"sst": [CONTRAST]})
    assert set(icc.columns) == {"task", "contrast", "timepoint", "icc", "lower", "upper"}
    assert len(icc) == 1


# --- formatting: macros and summary from one set of numbers --------------------------------

TASKS = ["nback", "sst", "mid"]
FOCAL = {"nback": "2b-0b", "sst": "cs-cg", "mid": "ra-na"}


def _concordance() -> pd.DataFrame:
    """concordance.concordance_table() output, one row per task."""
    names = {"mid": "MID", "sst": "SST", "nback": "EN-Back"}
    row = dict(
        contrast="Contrast",
        phenotype="Performance",
        n_obs=4000,
        n_subjects=1500,
        n_subjects_repeated=1200,
        n_families=1300,
        converged=True,
    )
    for e, b in {"within": 0.05, "between": -0.12, "contextual": -0.17}.items():
        row.update(
            {
                f"{e}_coef": b,
                f"{e}_se": 0.02,
                f"{e}_pvalue": 0.0004,
                f"{e}_ci_low": b - 0.04,
                f"{e}_ci_high": b + 0.04,
            }
        )
    return pd.DataFrame([dict(task_key=t, task=n, **row) for t, n in names.items()])


def _results(with_cc=True) -> PaperResults:
    tps = ["baseline_year_1_arm_1", "2_year_follow_up_y_arm_1"]
    sample = pd.DataFrame(
        [
            dict(
                task=t,
                timepoint=tp,
                n=1200,
                age_mean=10.0,
                age_sd=0.6,
                n_female=600,
                pct_female=50.0,
            )
            for t in TASKS
            for tp in tps
        ]
    )
    split = pd.DataFrame(
        [
            dict(
                task=t,
                timepoint=tp,
                n=1000,
                n_families=900,
                n_train=800,
                n_test=200,
                n_train_families=720,
                n_test_families=180,
            )
            for t in TASKS
            for tp in [*tps, "pooled"]
        ]
    )
    auc = pd.DataFrame(
        [
            dict(
                task=t, contrast=FOCAL[t], timepoint=tp, auc=0.8, auc_sd=0.01, refit_test_auc=0.79
            )
            for t in TASKS
            for tp in [*tps, "pooled"]
        ]
    )
    icc = pd.DataFrame(
        [
            dict(task=t, contrast=FOCAL[t], timepoint=tp, icc=0.5, lower=0.45, upper=0.55)
            for t in TASKS
            for tp in [*tps, "pooled"]
        ]
    )
    behavior = pd.DataFrame(
        [
            dict(
                task=t,
                contrast=FOCAL[t],
                grouping="UPPS",
                measure="Negative Urgency",
                beta=-0.05,
                pvalue=0.0004,
            )
            for t in TASKS
        ]
    )
    cc = None
    if with_cc:
        cc = {
            "split": split.query("timepoint != 'pooled'").assign(n=500, n_families=480),
            "auc": auc.query("timepoint != 'pooled'").assign(auc=0.78),
            "icc": icc.query("timepoint != 'pooled'"),
        }
    return PaperResults(
        sample=sample,
        unique={"nback": 1500, "sst": 1500, "mid": 1500, "overall": 1600},
        split=split,
        held_out={"n_families": 1000, "n_test_families": 200},
        auc=auc,
        icc=icc,
        behavior=behavior,
        concordance=_concordance(),
        complete_cases=cc,
        stability=pd.DataFrame(
            [
                dict(task=t, contrast=FOCAL[t], icc=0.3, lower=0.25, upper=0.35, n=900)
                for t in TASKS
            ]
        ),
        weight_correlations=pd.DataFrame([dict(task=t, r_min=0.9, r_max=0.99) for t in TASKS]),
        waves=pd.DataFrame(
            [
                dict(
                    timepoint=tp, n=1300, age_mean=10.0, age_sd=0.6, n_female=650, pct_female=50.0
                )
                for tp in tps
            ]
        ),
        contrast_names={
            "2b-0b": "2-back vs. 0-back",
            "cs-cg": "Correct Stop vs. Correct Go",
            "ra-na": "Reward Ant. vs. Neutral",
        },
    )


def test_macros_cover_the_paper_including_complete_cases():
    m = paper_macros(_results())
    v = m.values
    assert v["nOverall"] == 1600
    assert v["aucNbackTwoBZeroBBaseline"] == "0.800"
    assert v["aucTestMidRaNaPooled"] == "0.790"
    assert v["iccCiSstCsCgYearTwo"] == "[0.45, 0.55]"
    assert v["betaMidNegativeUrgency"] == "\\ensuremath{-}0.050"
    assert v["pMidNegativeUrgency"] == "\\ensuremath{p < .001}"
    assert v["ageBaseline"] == "10.00 \\ensuremath{\\pm} 0.60"
    assert v["pctFemaleYearTwo"] == "50.0" and v["nWaveBaseline"] == 1300
    assert v["aucMinNbackTwoBZeroB"] == v["aucMaxNback"] == "0.800"
    assert v["iccLowerSstCsCgPooled"] == "0.45" and v["iccMaxMid"] == "0.50"
    assert v["iccTimeNback"] == "0.30" and v["nTimeMid"] == 900
    assert v["rWeightsMin"] == "0.900" and v["rWeightsMaxSst"] == "0.990"
    assert v["pctTestFamilies"] == "20.0"
    assert v["nCompleteNback"] == 500 and v["aucCompleteSstBaseline"] == "0.780"
    tex = latex_macros(v, m.descriptions)  # every value is writable
    assert "% \\nCompleteNback: EN-Back complete cases" in tex


def test_summary_has_a_complete_case_section_with_sample_sizes():
    md = results_markdown(_results(), "abc1234")
    assert "## Complete-Case Sensitivity Analysis" in md
    section = md.split("## Complete-Case Sensitivity Analysis")[1]
    assert "| EN-Back | 500 | 480 | 800 | 200 |" in section
    assert "Complete cases" in section and "Full sample" in section
    assert "from code abc1234" in md
    assert "Complete-Case" not in results_markdown(_results(with_cc=False))
    assert "## Stability Across Waves" in md and "| EN-Back | 900 | 0.30 [0.25, 0.35] |" in md


def test_table1_age_and_sex_count_each_participant_once():
    """A participant scanned in two tasks at a wave counts once in Table 1's age and sex."""
    from types import SimpleNamespace

    from brain_signature.paper_figures import pooled_wave_stats

    tp = "baseline_year_1_arm_1"

    def stub(rows):
        df = pd.DataFrame(rows, columns=["src_subject_id", "cond", "sex", "age"]).assign(
            eventname=tp
        )
        ds = df.set_index(["src_subject_id", "eventname", "cond"])
        return SimpleNamespace(contrasts={"a-b": ["a", "b"]}, data={tp: {"a-b": {"dataset": ds}}})

    task1 = stub([("s1", "a", "2", 9.0), ("s1", "b", "2", 9.0), ("s2", "a", "1", 10.0)])
    task2 = stub([("s1", "a", "2", 9.0), ("s3", "a", "1", 11.0)])

    stats = pooled_wave_stats([task1, task2], tp)
    assert stats["n"] == 3 and stats["n_female"] == 1
    assert stats["age_mean"] == pytest.approx(10.0)


def test_test_auc_range_spans_waves_but_not_pooled():
    res = _results()
    test_auc = {"pooled": 0.99, "baseline_year_1_arm_1": 0.70}
    res.auc["refit_test_auc"] = res.auc["timepoint"].map(test_auc).fillna(0.75)

    v = paper_macros(res).values
    assert v["aucTestMinMidRaNa"] == "0.700"
    assert v["aucTestMaxMidRaNa"] == "0.750"
    assert v["aucTestMinMid"] == "0.700" and v["aucTestMaxMid"] == "0.750"


def test_concordance_macros_and_section():
    v = paper_macros(_results()).values
    assert v["bWithinMid"] == "0.050" and v["bBetweenSst"] == "\\ensuremath{-}0.120"
    assert v["ciContextualNback"] == "[\\ensuremath{-}0.21, \\ensuremath{-}0.13]"
    assert v["pWithinMid"] == "\\ensuremath{p < .001}"
    assert v["nObsConcordanceSst"] == 4000 and v["nSubjRepeatedConcordanceMid"] == 1200

    md = results_markdown(_results())
    section = md.split("## Task Performance vs. Signature Scores")[1]
    assert "| MID | Performance | 4000 | 1500 | +0.050 [+0.01, +0.09] | <.001 |" in section
    assert "did not converge" not in section
