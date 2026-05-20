import matplotlib
matplotlib.use('Agg')

import tempfile
import subprocess

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nibabel as nib
import pyvista as pv

from pathlib import Path
from abcd_tools.utils.config_loader import load_yaml

from brain_signature.model import BaseTask, BehaviorModel
from brain_signature.paper_figures import (
    GROUPINGS_MAP,
    build_contrast_names,
    get_mid_contrasts,
    prepare_performance_summary,
    get_behavior_summary,
    reshape_behavioral_summary,
    plot_classifier_performance,
    plot_phenotype_associations,
    format_logistic_table,
    plot_developmental_figure,
    get_complete_case_subjects,
)

import yabplot as yab

sns.set_context("paper")
pv.OFF_SCREEN = True

SLURM_DIR  = Path(__file__).resolve().parent
PROJ_ROOT  = SLURM_DIR.parent
RESOURCES  = PROJ_ROOT / "notebooks" / "resources"
FIGURES    = PROJ_ROOT / "reports" / "figures" / "paper"
FIGURES.mkdir(parents=True, exist_ok=True)

filepaths  = load_yaml("../conf/filepaths.yaml")
parameters = load_yaml("../conf/parameters.yaml")
mappings   = load_yaml("../conf/mappings.yaml")

contrast_names = build_contrast_names(parameters)
mid_contrasts  = get_mid_contrasts(parameters)

# ---------------------------------------------------------------------------
# Load models
# ---------------------------------------------------------------------------

print("Loading neural signature models...")
mid         = BaseTask.load(filepaths["nsig_model_path"] + "mid.pkl")
nback       = BaseTask.load(filepaths["nsig_model_path"] + "nback.pkl")
sst         = BaseTask.load(filepaths["nsig_model_path"] + "sst.pkl")
mid_pooled  = BaseTask.load(filepaths["nsig_model_path"] + "mid_pooled.pkl")
nback_pooled = BaseTask.load(filepaths["nsig_model_path"] + "nback_pooled.pkl")
sst_pooled  = BaseTask.load(filepaths["nsig_model_path"] + "sst_pooled.pkl")

print("Loading behavioral models...")
mid_behavior   = BehaviorModel.load(filepaths["behavioral_model_path"] + "mid.pkl")
nback_behavior = BehaviorModel.load(filepaths["behavioral_model_path"] + "nback.pkl")
sst_behavior   = BehaviorModel.load(filepaths["behavioral_model_path"] + "sst.pkl")

tasks = [nback, sst, mid]
pooled_tasks = {"nback": nback_pooled, "sst": sst_pooled, "mid": mid_pooled}

# ---------------------------------------------------------------------------
# Compute ICCs (if not already done)
# ---------------------------------------------------------------------------

print("Computing ICCs...")
for task in tasks:
    if not task.icc:
        task.compute_iccs()
        task.save(filepaths)

for task in pooled_tasks.values():
    if not task.icc:
        task.compute_iccs()
        task.save(filepaths, append="_pooled")

# ---------------------------------------------------------------------------
# Figure 1 – Classifier performance
# ---------------------------------------------------------------------------

print("Figure 1...")
summary = prepare_performance_summary(
    *tasks, *pooled_tasks.values(),
    contrast_names=contrast_names,
)

plot_classifier_performance(
    tasks=tasks,
    pooled_tasks=pooled_tasks,
    summary=summary,
    contrast_names=contrast_names,
    mid_contrasts=mid_contrasts,
    spacer_height=3,
    row_height_per_contrast=0.5,
    save_path=str(FIGURES / "fig1_classifier_performance.png"),
)
plt.close("all")

# ---------------------------------------------------------------------------
# Figure 2 – Phenotype associations
# ---------------------------------------------------------------------------

print("Figure 2...")
CONTRASTS_INCLUDE = ["2b-0b", "cs-ig", "ra-na"]
BASELINE = "baseline_year_1_arm_1"

_full_behavior_summary = (
    get_behavior_summary(nback_behavior, sst_behavior, mid_behavior)
    .query("contrast in @CONTRASTS_INCLUDE")
    .pipe(reshape_behavioral_summary, mappings)
    .query("timepoint == @BASELINE and grouping != 'performance'")
    .dropna(subset=["grouping"])
    .replace(mappings["phenotype_maps"])
    .replace(GROUPINGS_MAP)
)

behavior_summary = _full_behavior_summary.query("grouping != 'KSADS'")
ksads_summary    = _full_behavior_summary.query("grouping == 'KSADS'")

ROW_LABELS = [
    "N-Back\n\n2-back\nvs.\n0-back",
    "SST\n\nCor. Stop\nvs.\nInc. Go",
    "MID\n\nReward Ant.\nvs. Neutral",
]

plot_phenotype_associations(
    summary=behavior_summary,
    task_order=["nback", "sst", "mid"],
    row_labels=ROW_LABELS,
    save_path=str(FIGURES / "fig2_phenotype_associations.png"),
)
plt.close("all")

# ---------------------------------------------------------------------------
# Figure 3 – Brain plots
# ---------------------------------------------------------------------------

print("Figure 3...")

def map_abcd_to_freesurfer(s, atlas="destrieux"):
    def _map(col, hemi=None):
        if "destrieux_" in col and atlas == "destrieux":
            roi_part = col.split("destrieux_")[1].rsplit(".", 1)[0]
            roi_part = roi_part.replace("_", ".")
            prefix, *rest = roi_part.split(".")
            return prefix.upper() + "_" + "_".join(rest)
        elif "aseg_" in col and atlas == "aseg":
            roi_part = col.split("aseg_")[1].rsplit(".", 1)[0].lower()
            name = roi_part.replace("_", " ").title()
            return f"{hemi}-{name}"
        return None

    if atlas == "destrieux":
        lh = s.filter(regex=r'\.lh$').rename(index=lambda c: _map(c))
        rh = s.filter(regex=r'\.rh$').rename(index=lambda c: _map(c))
        return lh[lh.index.notnull()], rh[rh.index.notnull()]
    else:
        lh = s.filter(regex=r'\.lh$').rename(index=lambda c: _map(c, "Left"))
        rh = s.filter(regex=r'\.rh$').rename(index=lambda c: _map(c, "Right"))
        combined = pd.concat([lh, rh])
        return combined[combined.index.notnull()]


def expand_roi_values_to_vertices(roi_values, annot_path):
    labels, ctab, names = nib.freesurfer.read_annot(annot_path)
    names = [n.decode() for n in names]
    vertex_values = np.full(len(labels), np.nan)
    for i, name in enumerate(names):
        if name in roi_values.index:
            vertex_values[labels == i] = roi_values[name]
    return vertex_values


def resample_metric_to_fslr(vertex_values, sphere_fsavg, sphere_fslr, out_path,
                             wb_command="wb_command"):
    tmp = out_path.replace(".func.gii", "_fsavg.func.gii")
    arr = nib.gifti.GiftiDataArray(
        vertex_values.astype(np.float32),
        intent=nib.nifti1.intent_codes['NIFTI_INTENT_NONE'],
    )
    nib.save(nib.gifti.GiftiImage(darrays=[arr]), tmp)
    subprocess.run([
        wb_command, "-metric-resample",
        tmp, sphere_fsavg, sphere_fslr, "BARYCENTRIC", out_path,
    ], check=True)


def fslr_gifti_to_polydata(surf_gii, metric_gii):
    surf = nib.load(surf_gii)
    verts = surf.darrays[0].data
    faces = surf.darrays[1].data
    metric = nib.load(metric_gii)
    scalars = metric.darrays[0].data
    faces_pv = np.hstack([np.full((len(faces), 1), 3), faces]).ravel()
    mesh = pv.PolyData(verts, faces_pv)
    mesh["values"] = scalars
    return mesh


def abcd_to_polydata(s, annot_path, lh_sphere_fsavg, rh_sphere_fsavg,
                     lh_sphere_fslr, rh_sphere_fslr, lh_surf, rh_surf,
                     wb_command="wb_command"):
    lh_vals, rh_vals = map_abcd_to_freesurfer(s)
    results = []
    for vals, sphere_fsavg, sphere_fslr, surf in zip(
        [lh_vals, rh_vals],
        [lh_sphere_fsavg, rh_sphere_fsavg],
        [lh_sphere_fslr, rh_sphere_fslr],
        [lh_surf, rh_surf],
    ):
        with tempfile.NamedTemporaryFile(suffix=".func.gii", delete=False) as f:
            tmp_path = f.name
        vertex_values = expand_roi_values_to_vertices(vals, annot_path)
        resample_metric_to_fslr(vertex_values, sphere_fsavg, sphere_fslr,
                                 tmp_path, wb_command=wb_command)
        results.append(fslr_gifti_to_polydata(surf, tmp_path))
    return tuple(results)


def crop_whitespace(img, pad=10):
    mask = np.any(img < 255, axis=2)
    rows, cols = np.where(mask)
    r0, r1 = max(0, rows.min() - pad), min(img.shape[0], rows.max() + pad)
    c0, c1 = max(0, cols.min() - pad), min(img.shape[1], cols.max() + pad)
    return img[r0:r1, c0:c1]


WB_COMMAND  = "/gpfs1/sw/rh9/pkgs/hcp-workbench/2.0.1/bin_rh_linux64/wb_command"
ANNOT_PATH  = str(RESOURCES / "lh.aparc.a2009s.annot")
LH_SPHERE_FSAVG = str(RESOURCES / "lh.sphere.reg.surf.gii")
RH_SPHERE_FSAVG = str(RESOURCES / "rh.sphere.reg.surf.gii")
LH_SPHERE_FSLR  = str(RESOURCES / "fs_LR-deformed_to-fsaverage.L.sphere.32k_fs_LR.surf.gii")
RH_SPHERE_FSLR  = str(RESOURCES / "fs_LR-deformed_to-fsaverage.R.sphere.32k_fs_LR.surf.gii")
ASEG_ATLAS      = str(RESOURCES / "aseg_custom" / "aseg")
LH_SURF, RH_SURF = yab.data.get_surface_paths('midthickness', 'bmesh')

task_features = {
    "nback": nback_pooled.neural_signature['pooled']['2b-0b']['haufe_features'],
    "sst":   sst_pooled.neural_signature['pooled']['cs-ig']['haufe_features'],
    "mid":   mid_pooled.neural_signature['pooled']['ra-na']['haufe_features'],
}
LABELS = [
    "N-Back 2b vs. 0b.",
    "SST Correct Stop vs. Incorrect Go",
    "MID Reward Anticipation vs. Neutral",
]

cortical_imgs, subcort_imgs = [], []
for features in task_features.values():
    limit = np.max(np.abs(features.values))
    vlim = [-limit, limit]

    lh, rh = abcd_to_polydata(
        features, annot_path=ANNOT_PATH,
        lh_sphere_fsavg=LH_SPHERE_FSAVG, rh_sphere_fsavg=RH_SPHERE_FSAVG,
        lh_sphere_fslr=LH_SPHERE_FSLR,   rh_sphere_fslr=RH_SPHERE_FSLR,
        lh_surf=LH_SURF, rh_surf=RH_SURF, wb_command=WB_COMMAND,
    )
    aseg_map = map_abcd_to_freesurfer(features, atlas="aseg")

    cortical_pl = yab.plot_vertexwise(
        lh, rh, views=['left_lateral', 'superior', 'left_medial'],
        scalars='values', display_type='object', figsize=(1000, 400), vminmax=vlim,
    )
    subcort_pl = yab.plot_subcortical(
        aseg_map, views=['left_lateral', 'superior', 'left_medial'],
        custom_atlas_path=ASEG_ATLAS, display_type='object',
        figsize=(1000, 400), vminmax=vlim,
    )
    subcort_pl.remove_scalar_bar()
    subcort_pl.reset_camera()

    cortical_imgs.append(crop_whitespace(cortical_pl.screenshot(return_img=True, scale=3)))
    subcort_imgs.append(crop_whitespace(subcort_pl.screenshot(return_img=True, scale=3)))

fig3, axes = plt.subplots(2, 3, figsize=(18, 8))
for i, (label, cortical_img, subcort_img) in enumerate(
    zip(LABELS, cortical_imgs, subcort_imgs)
):
    axes[0, i].imshow(cortical_img); axes[0, i].axis('off')
    axes[0, i].set_title(label, fontsize=14, fontweight='bold')
    axes[1, i].imshow(subcort_img); axes[1, i].axis('off')

plt.tight_layout()
plt.subplots_adjust(hspace=-0.5)
plt.savefig(str(FIGURES / "fig3_example_feature_plots.png"), dpi=300, bbox_inches='tight')
plt.close("all")

# ---------------------------------------------------------------------------
# Figure 4 – Developmental trajectories
# ---------------------------------------------------------------------------

print("Figure 4...")
FOCAL_CONTRASTS = {"nback": "2b-0b", "sst": "cs-ig", "mid": "ra-na"}

for task in tasks:
    contrast = FOCAL_CONTRASTS[task.task_name]
    n = len(get_complete_case_subjects(task, contrast))
    print(f"  {task.task_name} complete cases: {n:,}")

plot_developmental_figure(
    tasks=tasks,
    focal_contrasts=FOCAL_CONTRASTS,
    col_labels=[
        "N-Back\n2-back vs. 0-back",
        "SST\nCor. Stop vs. Incor. Go",
        "MID\nReward Ant. vs. Neutral",
    ],
    save_path=str(FIGURES / "fig4_developmental_trajectories.png"),
)
plt.close("all")

# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

print("Tables...")
TIMEPOINT_LABELS = {
    "baseline_year_1_arm_1":    "Baseline",
    "2_year_follow_up_y_arm_1": "Year 2",
    "4_year_follow_up_y_arm_1": "Year 4",
    "6_year_follow_up_y_arm_1": "Year 6",
}
TASK_OBJECTS = {"N-Back": nback, "SST": sst, "MID": mid}
COL_ORDER = ["Baseline", "Year 2", "Year 4", "Year 6", "Pooled"]
COL_MAP = {**{k: v for k, v in TIMEPOINT_LABELS.items()}, "pooled": "Pooled"}


def wave_stats(task, timepoint):
    c0 = list(task.contrasts.keys())[0]
    subs = (
        task.data[timepoint][c0]["dataset"][["sex", "age"]]
        .reset_index()
        .drop_duplicates(subset=["src_subject_id", "eventname"])
        .dropna(subset=["sex", "age"])
    )
    n = len(subs)
    n_female = (subs["sex"].astype(str) == "2").sum()
    return n, subs["age"].mean(), subs["age"].std(), int(n_female), 100 * n_female / n


# Table 1
rows = []
for label, tp in TIMEPOINT_LABELS.items():
    stats = {name: wave_stats(task, label) for name, task in TASK_OBJECTS.items()}
    ages = [s[1] for s in stats.values()]
    sds  = [s[2] for s in stats.values()]
    pcts = [s[4] for s in stats.values()]
    age_str = (
        f"{np.mean(ages):.2f} ± {np.mean(sds):.2f}"
        if max(ages) - min(ages) < 0.02
        else f"{min(ages):.2f}–{max(ages):.2f} ± {np.mean(sds):.2f}"
    )
    rows.append({
        "Timepoint":  tp,
        "N-Back N":   f"{stats['N-Back'][0]:,}",
        "SST N":      f"{stats['SST'][0]:,}",
        "MID N":      f"{stats['MID'][0]:,}",
        "Age (M±SD)": age_str,
        "Female (%)": f"{min(pcts):.1f}–{max(pcts):.1f}%",
    })

unique_per_task = {}
for name, task in TASK_OBJECTS.items():
    c0 = list(task.contrasts.keys())[0]
    subs = set()
    for tp in task.timepoints:
        subs.update(task.data[tp][c0]["dataset"].reset_index()["src_subject_id"].unique())
    unique_per_task[name] = subs

overall_unique = set.union(*unique_per_task.values())
rows.append({"Timepoint": "Total unique",
             "N-Back N": f"{len(unique_per_task['N-Back']):,}",
             "SST N": f"{len(unique_per_task['SST']):,}",
             "MID N": f"{len(unique_per_task['MID']):,}",
             "Age (M±SD)": "", "Female (%)": ""})
rows.append({"Timepoint": "Overall unique",
             "N-Back N": f"{len(overall_unique):,}",
             "SST N": "", "MID N": "", "Age (M±SD)": "", "Female (%)": ""})

table1 = pd.DataFrame(rows).set_index("Timepoint")
table1.to_csv(str(FIGURES / "table1_sample_sizes.csv"))


def stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return ""


def make_auc_table(summary, task_name):
    sub = (
        summary
        .query("task == @task_name and scope == 'both'")
        .assign(col=lambda x: x["timepoint"].map(COL_MAP),
                cell=lambda x: x["mean_scores_roc_auc"].map("{:.3f}".format)
                               + " ± " + x["std_scores_roc_auc"].map("{:.3f}".format))
        .pivot(index="contrast", columns="col", values="cell")[COL_ORDER]
    )
    pooled_order = (
        summary.query("task == @task_name and scope == 'both' and timepoint == 'pooled'")
        .set_index("contrast")["mean_scores_roc_auc"]
        .sort_values(ascending=False).index
    )
    return sub.reindex(pooled_order)


# Table 2
table2 = pd.concat(
    [make_auc_table(summary, t).assign(task=t) for t in ["nback", "sst", "mid"]]
)
table2.to_csv(str(FIGURES / "table2_classifier_performance.csv"))


def make_icc_table(task, pooled_task):
    ns_iccs = pd.concat([task.icc["ns_iccs"], pooled_task.icc["ns_iccs"]])
    sub = (
        ns_iccs
        .assign(col=lambda x: x["timepoint"].map(COL_MAP),
                cell=lambda x: x["icc"].map("{:.2f}".format)
                               + " [" + x["lower"].map("{:.2f}".format)
                               + ", " + x["upper"].map("{:.2f}".format) + "]")
        .replace(contrast_names)
        .pivot(index="contrast", columns="col", values="cell")[COL_ORDER]
    )
    pooled_order = (
        summary.query("task == @task.task_name and scope == 'both' and timepoint == 'pooled'")
        .set_index("contrast")["mean_scores_roc_auc"]
        .sort_values(ascending=False).index
    )
    return sub.reindex(pooled_order)


# Table 3
table3 = pd.concat([
    make_icc_table(nback, nback_pooled).assign(task="nback"),
    make_icc_table(sst,   sst_pooled).assign(task="sst"),
    make_icc_table(mid,   mid_pooled).assign(task="mid"),
])
table3.to_csv(str(FIGURES / "table3_icc.csv"))


# Table 4
def make_behavioral_table(behavior_summary):
    ns = (
        behavior_summary
        .query("scope == 'nsig_diff'")
        .assign(cell=lambda x: x["coef"].map("{:+.3f}".format) + x["pvalue"].apply(stars))
        .pivot(index="dep_var", columns="task_name", values="cell")
        [["nback", "sst", "mid"]]
        .rename(columns={"nback": "N-Back (β)", "sst": "SST (β)", "mid": "MID (β)"})
    )
    grouping = (
        behavior_summary.query("scope == 'nsig_diff'")[["dep_var", "grouping"]]
        .drop_duplicates().set_index("dep_var")["grouping"]
    )
    return ns.assign(Domain=grouping).set_index("Domain", append=True).swaplevel()


make_behavioral_table(behavior_summary).to_csv(str(FIGURES / "table4_behavioral_associations.csv"))

# Table 5
ksads_table = format_logistic_table(ksads_summary)
ksads_table.replace(contrast_names).to_csv(str(FIGURES / "table_ksads_logistic.csv"), index=False)

print("Done. Figures and tables saved to", FIGURES)
