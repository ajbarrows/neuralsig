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
    assert _body_rows(tex) == [r"SST & 12,345 & <0.001 & 0.021 \\"]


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
