"""Paper table builders and figure naming, on synthetic summaries."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from brain_signature.figure_pipeline import save_plot
from brain_signature.paper_figures import make_auc_table, make_behavioral_table, stars


@pytest.mark.parametrize("p,expected", [(0.0001, "***"), (0.005, "**"), (0.04, "*"), (0.2, "")])
def test_stars(p, expected):
    assert stars(p) == expected


def test_auc_table_orders_rows_by_pooled_auc():
    tps = [
        "baseline_year_1_arm_1",
        "2_year_follow_up_y_arm_1",
        "4_year_follow_up_y_arm_1",
        "6_year_follow_up_y_arm_1",
        "pooled",
    ]
    rows = []
    for contrast, pooled_auc in [("a-b", 0.6), ("c-d", 0.8)]:
        for tp in tps:
            auc = pooled_auc if tp == "pooled" else 0.5
            rows.append(
                dict(
                    task="sst",
                    scope="both",
                    contrast=contrast,
                    timepoint=tp,
                    mean_scores_roc_auc=auc,
                    std_scores_roc_auc=0.01,
                )
            )
    table = make_auc_table(pd.DataFrame(rows), "sst")

    assert list(table.index) == ["c-d", "a-b"]
    assert list(table.columns) == ["Baseline", "Year 2", "Year 4", "Year 6", "Pooled"]
    assert table.loc["c-d", "Pooled"] == "0.800 ± 0.010"


def test_behavioral_table_uses_en_back_label():
    summary = pd.DataFrame(
        [
            dict(
                scope="nsig_diff", dep_var="dv", task_name=t, coef=0.1, pvalue=0.005, grouping="G"
            )
            for t in ["nback", "sst", "mid"]
        ]
    )
    table = make_behavioral_table(summary)
    assert list(table.columns) == ["EN-Back (β)", "SST (β)", "MID (β)"]
    assert table.loc[("G", "dv"), "SST (β)"] == "+0.100**"


def test_save_plot_naming(tmp_path):
    plt.plot([0, 1])
    save_plot("icc", "sst", "cs-cg", timepoint="baseline", fpath=f"{tmp_path}/")
    plt.close()
    assert Path(tmp_path, "sst", "icc_baseline_cs-cg.png").exists()


# --- LaTeX tables for the PDF supplement ------------------------------------------------


def _body_rows(tex):
    lines = tex.splitlines()
    return lines[lines.index(r"\midrule") + 1 : lines.index(r"\bottomrule")]


def test_latex_table_index_becomes_wrapping_label_column():
    from brain_signature.paper_figures import latex_table

    df = pd.DataFrame(
        {"Baseline": ["0.712 ± 0.010"], "Pooled": ["0.800 ± 0.020"]},
        index=pd.Index(["Reward Anticipation vs. Neutral"], name="contrast"),
    )
    df.columns.name = "col"  # pivot leftovers must not appear in the header
    tex = latex_table(df, rename={"contrast": "Contrast"})

    assert r"\begin{tabularx}{\linewidth}{>{\raggedright\arraybackslash}Xcc}" in tex
    assert r"\begin{adjustbox}{max width=\linewidth}" in tex
    assert r"Contrast & Baseline & Pooled \\" in tex
    assert "col" not in tex.replace(r"\raggedright", "")


def test_latex_table_escapes_and_fills_missing():
    from brain_signature.paper_figures import latex_table

    df = pd.DataFrame({"Measure": ["UPPS_neg & 50%"], "SST (β)": [np.nan]})
    tex = latex_table(df, label_cols=["Measure"])
    assert _body_rows(tex) == [r"UPPS\_neg \& 50\% & — \\"]


@pytest.mark.parametrize("categorical", [False, True])
def test_latex_table_blanks_repeated_group_labels(categorical):
    from brain_signature.paper_figures import latex_table

    idx = pd.MultiIndex.from_tuples(
        [("UPPS", "a"), ("UPPS", "b"), ("CBCL", "c")], names=["Domain", "dep_var"]
    )
    if categorical:  # reshape_behavioral_summary() orders domains as a categorical
        idx = idx.set_levels(pd.CategoricalIndex(idx.levels[0]), level="Domain")
    df = pd.DataFrame({"MID (β)": ["+0.1", "-0.2", "+0.3"]}, index=idx)
    tex = latex_table(df, rename={"dep_var": "Measure"})

    spec = r">{\raggedright\arraybackslash}X"
    assert f"{{{spec}{spec}c}}" in tex  # both label columns wrap
    assert _body_rows(tex) == [
        r"UPPS & a & +0.1 \\",
        r" & b & -0.2 \\",
        r"CBCL & c & +0.3 \\",
    ]


def test_latex_table_formats_pvalues_and_numbers():
    from brain_signature.paper_figures import latex_table

    df = pd.DataFrame({"Task": ["SST"], "N": [12345], "p": [0.0004], "p_fdr": [0.0213]})
    tex = latex_table(
        df, label_cols=["Task"], rename={"p_fdr": "p (FDR)"}, pvalue_cols=("p", "p_fdr")
    )
    assert r"Task & N & p & p (FDR) \\" in tex
    # a bare "<" prints as an inverted exclamation mark in LaTeX text mode
    assert _body_rows(tex) == [r"SST & 12,345 & \textless{}0.001 & 0.021 \\"]


def test_write_supplement_tables(tmp_path):
    from brain_signature.paper_figures import SUPPLEMENT_PACKAGES, write_supplement_tables

    tables = {
        "table1_demo": ("Table 1 - demo", r"\begin{center}x\end{center}"),
        "table4_note": ("Table 4 note", r"\emph{note}"),
    }
    written = write_supplement_tables(tables, tmp_path / "supplement")

    assert [p.name for p in written] == ["table1_demo.tex", "table4_note.tex", "preamble.tex"]
    table = (tmp_path / "supplement" / "table1_demo.tex").read_text().splitlines()
    assert table[0] == "% Table 1 - demo"
    assert table[-1] == r"\begin{center}x\end{center}"
    preamble = (tmp_path / "supplement" / "preamble.tex").read_text()
    for pkg in SUPPLEMENT_PACKAGES:
        assert rf"\usepackage{{{pkg}}}" in preamble


# --- signature weight tables -------------------------------------------------------------


def test_signature_region_labels_handle_both_naming_styles():
    from brain_signature.paper_figures import signature_region_labels

    names = [
        "tfmri_nback_all_beta_cort.destrieux_g.and.s.cingul.ant.lh",
        "tfmri_mid_all_beta_cort.destrieux_g_and_s_frontomargin.rh",
        "tfmri_mid_all_beta_subcort.aseg_accumbens.area.rh",
    ]
    labels = signature_region_labels(names)
    assert labels["Region"].tolist() == [
        "G_and_s_cingul_ant (L)",
        "G_and_s_frontomargin (R)",
        "Accumbens Area (R)",
    ]
    assert labels["Structure"].tolist() == ["Cortical (Destrieux)"] * 2 + ["Subcortical (ASEG)"]


def test_signature_weight_table_scales_each_contrast():
    from types import SimpleNamespace

    from brain_signature.paper_figures import latex_longtable, signature_weight_table

    idx = [
        "x_subcort.aseg_thalamus.proper.lh",
        "x_cort.destrieux_s_central.rh",
        "x_cort.destrieux_s_central.lh",
    ]
    sig = {
        "a-b": {"haufe_features": pd.Series([0.012, -0.0034, 0.0005], index=idx)},
        "c-d": {"haufe_features": pd.Series([2.5, -1.0, 0.25], index=idx)},
    }
    task = SimpleNamespace(neural_signature={"pooled": sig})
    table, scales = signature_weight_table(task, ["a-b", "c-d"])

    # cortical first, sorted by region; subcortical last
    assert table["Region"].tolist() == ["S_central (L)", "S_central (R)", "Thalamus Proper (L)"]
    assert table["a-b"].tolist() == ["0.05", "-0.34", "1.20"]  # x 10^-2
    assert table["c-d"].tolist() == ["0.25", "-1.00", "2.50"]  # no scaling
    assert scales == [r"$\times 10^{-2}$", ""]

    tex = latex_longtable(table, "Region", group_col="Structure", subheader=["", *scales])
    assert (
        r"\begin{longtable}{@{\extracolsep{\fill}}>{\raggedright\arraybackslash}p{0.3\linewidth}rr}"
        in tex
    )
    assert tex.count(r"Region & a-b & c-d \\") == 2  # header repeats on every page
    assert r"\multicolumn{3}{l}{\emph{Cortical (Destrieux)}} \\" in tex
    assert r"S\_central (L) & 0.05 & 0.25 \\" in tex
    assert "Structure &" not in tex  # group column becomes section rows, not a column


def test_signature_weight_csvs_hold_unscaled_weights(tmp_path):
    from types import SimpleNamespace

    from brain_signature.paper_figures import write_signature_weight_csvs

    idx = ["x_cort.destrieux_s_central.rh", "x_cort.destrieux_s_central.lh"]
    task = SimpleNamespace(
        neural_signature={"pooled": {"a-b": {"haufe_features": pd.Series([2e-4, -3e-5], idx)}}}
    )
    params = {"contrast_names": {t: {"a-b": "A vs. B"} for t in ["nback", "sst", "mid"]}}
    written = write_signature_weight_csvs(
        {t: task for t in ["nback", "sst", "mid"]}, params, tmp_path
    )

    assert [p.name for p in written] == [
        "signature_weights_nback.csv",
        "signature_weights_sst.csv",
        "signature_weights_mid.csv",
    ]
    df = pd.read_csv(written[0])
    assert list(df.columns) == ["Feature", "Structure", "Region", "a-b"]
    assert df["Region"].tolist() == ["S_central (L)", "S_central (R)"]
    assert df["a-b"].tolist() == [-3e-5, 2e-4]  # unscaled, in region order


def test_scoring_checks_table_orders_and_formats():
    from brain_signature.paper_figures import SCORING_CHECK_COLUMNS, scoring_checks_table

    stats = dict.fromkeys(SCORING_CHECK_COLUMNS, 0.98765)
    checks = pd.DataFrame(
        [
            {"task": "mid", "timepoint": "pooled", "contrast": "ra-na", **stats},
            {"task": "mid", "timepoint": "baseline_year_1_arm_1", "contrast": "ra-na", **stats},
            {"task": "nback", "timepoint": "baseline_year_1_arm_1", "contrast": "2b-0b", **stats},
        ]
    )
    names = {"2b-0b": "2-back vs. 0-back", "ra-na": "Reward Ant. vs. Neutral"}
    table = scoring_checks_table(checks, names)

    assert list(table.columns) == [
        "Task",
        "Contrast",
        "Timepoint",
        *SCORING_CHECK_COLUMNS.values(),
    ]
    assert table["Task"].tolist() == ["EN-Back", "MID", "MID"]
    assert table["Timepoint"].tolist() == ["Baseline", "Baseline", "Pooled"]
    # each contrast named once per block of timepoints
    assert table["Contrast"].tolist() == ["2-back vs. 0-back", "Reward Ant. vs. Neutral", ""]
    assert table["Train r"].iloc[0] == "0.988"
