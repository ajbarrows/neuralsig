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
    power_of_ten,
    robust_vlim,
)
from brain_signature.model import BaseTask, BehaviorModel  # noqa: E402
from brain_signature.paper_figures import (  # noqa: E402
    FOCAL_CONTRASTS,
    build_contrast_names,
    compute_sample_size_table,
    focal_behavior_summaries,
    get_complete_case_subjects,
    get_mid_contrasts,
    make_auc_table,
    make_behavioral_table,
    make_icc_table,
    plot_classifier_performance,
    plot_developmental_figure,
    plot_phenotype_associations,
    prepare_performance_summary,
)
from brain_signature.subtypes import plot_concordance, plot_subtype_diagnostics  # noqa: E402

pv.OFF_SCREEN = True

FIGURES = Path(__file__).resolve().parent.parent / "reports" / "figures" / "paper"

TASK_ORDER = ["nback", "sst", "mid"]

FIG2_TASK_LABELS = [
    "EN-Back\n2-back\nvs. 0-back",
    "SST\nCor. Stop\nvs. Cor. Go",
    "MID\nReward Ant.\nvs. Neutral Ant.",
]
FIG3_LABELS = [
    "EN-Back 2b vs. 0b.",
    "SST Correct Stop vs. Correct Go",
    "MID Reward Anticipation vs. Neutral",
]
# color limits at this quantile of |Haufe weight|; regions beyond it saturate
FIG3_VLIM_QUANTILE = 0.90
FIG4_COL_LABELS = [
    "EN-Back\n2-back vs. 0-back",
    "SST\nCor. Stop vs. Cor. Go",
    "MID\nReward Ant. vs. Neutral Ant.",
]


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
        spacer_height=4,
        row_height_per_contrast=0.5,
        save_path=str(FIGURES / "fig1_classifier_performance.png"),
    )
    plt.close("all")
    return summary


def figure2(behavior, mappings):
    behavior_summary = focal_behavior_summaries(behavior.values(), mappings)

    plot_phenotype_associations(
        summary=behavior_summary,
        task_order=TASK_ORDER,
        task_labels=FIG2_TASK_LABELS,
        save_path=str(FIGURES / "fig2_phenotype_associations.png"),
    )
    plt.close("all")
    return behavior_summary


def figure3(pooled, filepaths):
    datapaths, aseg_atlas = load_polydata_paths(filepaths)
    features = [
        pooled[t].neural_signature["pooled"][FOCAL_CONTRASTS[t]]["haufe_features"]
        for t in TASK_ORDER
    ]

    _, axes = plt.subplots(2, 3, figsize=(18, 8))
    for i, (label, feats) in enumerate(zip(FIG3_LABELS, features)):
        # weights differ by orders of magnitude between tasks (MID's are smallest), so
        # each map is shown in its own power of ten, named in the title; otherwise the
        # color bar's two-decimal labels read 0.00. Rescaling alone leaves the colors
        # unchanged, so the color range is capped at a quantile of |weight|: a single peak
        # ROI would otherwise push every other region to the white middle of the map
        exp = power_of_ten(robust_vlim(feats, FIG3_VLIM_QUANTILE))
        scaled = feats / 10.0**exp
        lh, rh, aseg_map, _ = format_yabplot_data(scaled, datapaths)
        vlim = robust_vlim(scaled, FIG3_VLIM_QUANTILE)
        unit = rf"Haufe weight ($\times 10^{{{exp}}}$)" if exp else "Haufe weight"
        axes[0, i].set_title(f"{label}\n{unit}", fontsize=14, fontweight="bold")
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

    Column order matches the concordance narrative (MID, SST, EN-Back).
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


def tables(tasks, pooled, summary, behavior_summary, contrast_names):
    task_objects = {"EN-Back": tasks["nback"], "SST": tasks["sst"], "MID": tasks["mid"]}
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

    make_behavioral_table(behavior_summary).to_csv(
        str(FIGURES / "table4_behavioral_associations.csv")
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
    behavior_summary = figure2(behavior, mappings)
    print("Figure 3...")
    figure3(pooled, filepaths)
    print("Figure 4...")
    figure4(tasks)
    print("Figure 5...")
    figure5(filepaths, mappings, parameters)
    print("Tables...")
    tables(tasks, pooled, summary, behavior_summary, contrast_names)
    print("done")


if __name__ == "__main__":
    main()
