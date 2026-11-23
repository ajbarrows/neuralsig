"""Paper table builders and figure naming, on synthetic summaries."""

from pathlib import Path

import matplotlib.pyplot as plt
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


def test_behavioral_table_column_labels():
    summary = pd.DataFrame(
        [
            dict(
                scope="nsig_diff", dep_var="dv", task_name=t, coef=0.1, pvalue=0.005, grouping="G"
            )
            for t in ["nback", "sst", "mid"]
        ]
    )
    default = make_behavioral_table(summary)
    custom = make_behavioral_table(
        summary, column_labels={"nback": "N-Back (β)", "sst": "SST (β)", "mid": "MID (β)"}
    )
    assert list(default.columns) == ["EN-Back (β)", "SST (β)", "MID (β)"]
    assert list(custom.columns) == ["N-Back (β)", "SST (β)", "MID (β)"]
    assert custom.loc[("G", "dv"), "SST (β)"] == "+0.100**"


def test_save_plot_naming(tmp_path):
    plt.plot([0, 1])
    save_plot("icc", "sst", "cs-cg", timepoint="baseline", fpath=f"{tmp_path}/")
    plt.close()
    assert Path(tmp_path, "sst", "icc_baseline_cs-cg.png").exists()
