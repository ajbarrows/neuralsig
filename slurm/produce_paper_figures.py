"""Produce manuscript figures (Fig 1-5, Fig S) and tables. Run from slurm/."""

from pathlib import Path
import pickle

import matplotlib

matplotlib.use("Agg")

from abcd_tools.utils.config_loader import load_yaml  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pyvista as pv  # noqa: E402
import seaborn as sns  # noqa: E402

from brain_signature.brain_plots import (  # noqa: E402
    format_yabplot_data,
    generate_yabplot_collage,
    load_polydata_paths,
)
from brain_signature.model import BaseTask, BehaviorModel  # noqa: E402
from brain_signature.paper_figures import (  # noqa: E402
    GROUPINGS_MAP,
    build_contrast_names,
    compute_sample_size_table,
    format_logistic_table,
    get_behavior_summary,
    get_complete_case_subjects,
    get_mid_contrasts,
    make_auc_table,
    make_behavioral_table,
    make_icc_table,
    plot_classifier_performance,
    plot_developmental_figure,
    plot_phenotype_associations,
    prepare_performance_summary,
    reshape_behavioral_summary,
)
from brain_signature.subtypes import plot_concordance, plot_subtype_diagnostics  # noqa: E402

pv.OFF_SCREEN = True

FIGURES = Path(__file__).resolve().parent.parent / "reports" / "figures" / "paper"

TASK_ORDER = ["nback", "sst", "mid"]
FOCAL_CONTRASTS = {"nback": "2b-0b", "sst": "cs-cg", "mid": "ra-na"}
FOCAL_CONTRAST_LIST = list(FOCAL_CONTRASTS.values())
BASELINE = "baseline_year_1_arm_1"

FIG2_ROW_LABELS = [
    "N-Back\n\n2-back\nvs.\n0-back",
    "SST\n\nCor. Stop\nvs.\nCor. Go",
    "MID\n\nReward Ant.\nvs. Neutral",
]
FIG3_LABELS = [
    "N-Back 2b vs. 0b.",
    "SST Correct Stop vs. Correct Go",
    "MID Reward Anticipation vs. Neutral",
]
FIG4_COL_LABELS = [
    "N-Back\n2-back vs. 0-back",
    "SST\nCor. Stop vs. Cor. Go",
    "MID\nReward Ant. vs. Neutral",
]
TABLE4_COLUMNS = {"nback": "N-Back (β)", "sst": "SST (β)", "mid": "MID (β)"}


def load_models(filepaths):
    nsig_path = filepaths["nsig_model_path"]
    behav_path = filepaths["behavioral_model_path"]
    tasks = {t: BaseTask.load(nsig_path + f"{t}.pkl") for t in TASK_ORDER}
    pooled = {t: BaseTask.load(nsig_path + f"{t}_pooled.pkl") for t in TASK_ORDER}
    behavior = {t: BehaviorModel.load(behav_path + f"{t}.pkl") for t in TASK_ORDER}

    for task in tasks.values():
        if not task.icc:
            task.compute_iccs()
            task.save(filepaths)
    for task in pooled.values():
        if not task.icc:
            task.compute_iccs()
            task.save(filepaths, append="_pooled")

    return tasks, pooled, behavior


def figure1(tasks, pooled, contrast_names, mid_contrasts):
    summary = prepare_performance_summary(
        *tasks.values(), *pooled.values(), contrast_names=contrast_names
    )
    plot_classifier_performance(
        tasks=list(tasks.values()),
        pooled_tasks=pooled,
        summary=summary,
        contrast_names=contrast_names,
        mid_contrasts=mid_contrasts,
        spacer_height=3,
        row_height_per_contrast=0.5,
        save_path=str(FIGURES / "fig1_classifier_performance.png"),
    )
    plt.close("all")
    return summary


def figure2(behavior, mappings):
    full = (
        get_behavior_summary(*behavior.values())
        .query("contrast in @FOCAL_CONTRAST_LIST")
        .pipe(reshape_behavioral_summary, mappings)
        .query("timepoint == @BASELINE")
        .dropna(subset=["grouping"])
        .replace(mappings["phenotype_maps"])
        .replace(GROUPINGS_MAP)
    )
    behavior_summary = full.query("grouping != 'KSADS'")
    ksads_summary = full.query("grouping == 'KSADS'")

    plot_phenotype_associations(
        summary=behavior_summary,
        task_order=TASK_ORDER,
        row_labels=FIG2_ROW_LABELS,
        save_path=str(FIGURES / "fig2_phenotype_associations.png"),
    )
    plt.close("all")
    return behavior_summary, ksads_summary


def figure3(pooled, filepaths):
    datapaths, aseg_atlas = load_polydata_paths(filepaths)
    features = [
        pooled[t].neural_signature["pooled"][FOCAL_CONTRASTS[t]]["haufe_features"]
        for t in TASK_ORDER
    ]

    _, axes = plt.subplots(2, 3, figsize=(18, 8))
    for i, (label, feats) in enumerate(zip(FIG3_LABELS, features)):
        lh, rh, aseg_map, vlim = format_yabplot_data(feats, datapaths)
        axes[0, i].set_title(label, fontsize=14, fontweight="bold")
        generate_yabplot_collage(
            lh,
            rh,
            aseg_map,
            vlim,
            axes[0, i],
            axes[1, i],
            scale=3,
            aseg_atlas_path=aseg_atlas,
            surpress_scalar_bar=False,
        )

    plt.tight_layout()
    plt.subplots_adjust(hspace=-0.5)
    plt.savefig(str(FIGURES / "fig3_example_feature_plots.png"), dpi=300, bbox_inches="tight")
    plt.close("all")


def figure4(tasks):
    for task in tasks.values():
        n = len(get_complete_case_subjects(task, FOCAL_CONTRASTS[task.task_name]))
        print(f"  {task.task_name} complete cases: {n:,}")

    plot_developmental_figure(
        tasks=list(tasks.values()),
        focal_contrasts=FOCAL_CONTRASTS,
        col_labels=FIG4_COL_LABELS,
        save_path=str(FIGURES / "fig4_developmental_trajectories.png"),
    )
    plt.close("all")


def figure5(filepaths, mappings, parameters):
    """Subtype / neural-signature concordance, from slurm/fit_subtypes.py output.

    Column order matches the concordance narrative (MID, SST, N-Back).
    """
    subtype_dir = Path(filepaths["subtype_model_path"])
    subtype_data = []
    for task_name in ["mid", "sst", "nback"]:
        with open(subtype_dir / f"{task_name}.pkl", "rb") as f:
            subtype_data.append(pickle.load(f))

    plot_concordance(
        subtype_data, mappings, parameters, save_path=str(FIGURES / "fig5_concordance.png")
    )
    plt.close("all")

    # Supplement – KMeans cluster-selection diagnostics (elbow / silhouette / ARI)
    plot_subtype_diagnostics(
        subtype_data, mappings, save_path=str(FIGURES / "figS_subtype_diagnostics.png")
    )
    plt.close("all")


def tables(tasks, pooled, summary, behavior_summary, ksads_summary, contrast_names):
    task_objects = {"N-Back": tasks["nback"], "SST": tasks["sst"], "MID": tasks["mid"]}
    compute_sample_size_table(task_objects).to_csv(str(FIGURES / "table1_sample_sizes.csv"))

    table2 = pd.concat([make_auc_table(summary, t).assign(task=t) for t in TASK_ORDER])
    table2.to_csv(str(FIGURES / "table2_classifier_performance.csv"))

    table3 = pd.concat(
        [
            make_icc_table(tasks[t], pooled[t], summary, contrast_names).assign(task=t)
            for t in TASK_ORDER
        ]
    )
    table3.to_csv(str(FIGURES / "table3_icc.csv"))

    make_behavioral_table(behavior_summary, column_labels=TABLE4_COLUMNS).to_csv(
        str(FIGURES / "table4_behavioral_associations.csv")
    )

    format_logistic_table(ksads_summary).replace(contrast_names).to_csv(
        str(FIGURES / "table_ksads_logistic.csv"), index=False
    )


def main():
    sns.set_context("paper")
    FIGURES.mkdir(parents=True, exist_ok=True)

    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")
    mappings = load_yaml("../conf/mappings.yaml")

    contrast_names = build_contrast_names(parameters)
    mid_contrasts = get_mid_contrasts(parameters)

    tasks, pooled, behavior = load_models(filepaths)

    print("Figure 1...")
    summary = figure1(tasks, pooled, contrast_names, mid_contrasts)
    print("Figure 2...")
    behavior_summary, ksads_summary = figure2(behavior, mappings)
    print("Figure 3...")
    figure3(pooled, filepaths)
    print("Figure 4...")
    figure4(tasks)
    print("Figure 5...")
    figure5(filepaths, mappings, parameters)
    print("Tables...")
    tables(tasks, pooled, summary, behavior_summary, ksads_summary, contrast_names)
    print("done")


if __name__ == "__main__":
    main()
