"""Exploratory maps for participants whose neural signature scores are < 0. Run from slurm/.

    python explore_reversals.py [--tasks mid sst nback] [--timepoints ...] [--split all|test]
                                [--no-brain-maps]

Splits backward-scoring participant-visits into "both high", "both low" and "reversed"
(plot.label_prediction_reversals), with everyone else as "forward", and for each group
computes the within-group Haufe map and average activation (brain_signature/reversals.py).
Writes to filepaths["reversal_path"]:

- reversal_summary_{split}.csv: group sizes, proportions, and map correlations with the
  full-sample signature and activation;
- reversal_maps_{split}.parquet: ROI-level group maps (no participant-level data);
- reversal_proportions_{timepoint}_{split}.png: backward-group proportions by contrast;
- {task}/reversal_maps_{timepoint}_{contrast}_{split}.png: brain maps per group (needs
  Workbench: module load apptainer hcp-workbench; skip with --no-brain-maps).

Baseline only unless --timepoints names others (e.g. --timepoints all). Uses the saved
per-timepoint models; no refitting. Models need the refit signature method.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from abcd_tools.utils.config_loader import load_yaml  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pyvista as pv  # noqa: E402

from brain_signature.brain_plots import load_polydata_paths  # noqa: E402
from brain_signature.figure_pipeline import TASK_KEYS  # noqa: E402
from brain_signature.model import BaseTask  # noqa: E402
from brain_signature.plot import plot_reversal_group_maps, plot_reversal_proportions  # noqa: E402
from brain_signature.reversals import BACKWARD_GROUPS, MIN_GROUP_N, explore_reversals  # noqa: E402

pv.OFF_SCREEN = True


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", nargs="+", choices=list(TASK_KEYS), default=list(TASK_KEYS))
    parser.add_argument(
        "--timepoints",
        nargs="+",
        default=["baseline_year_1_arm_1"],
        help="Timepoints to map (default: baseline); 'all' for every fitted timepoint.",
    )
    parser.add_argument(
        "--split",
        choices=["all", "train", "test"],
        default="all",
        help="Participants to group: all, or only the refit's training / held-out test split.",
    )
    parser.add_argument("--min-n", type=int, default=MIN_GROUP_N)
    parser.add_argument("--no-brain-maps", dest="brain_maps", action="store_false")
    args = parser.parse_args()

    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")
    out = Path(filepaths["reversal_path"])
    out.mkdir(parents=True, exist_ok=True)
    datapaths, aseg_atlas = load_polydata_paths(filepaths) if args.brain_maps else (None, None)

    summaries, all_maps = [], []
    for task_key in args.tasks:
        model = BaseTask.load(f"{filepaths['nsig_model_path']}{task_key}.pkl")
        active = parameters["contrast_names"][task_key]
        contrasts = [c for c in model.contrasts if c in active]
        every = "all" in args.timepoints
        timepoints = [t for t in model.timepoints if every or t in args.timepoints]

        for timepoint in timepoints:
            for contrast in contrasts:
                summary, maps = explore_reversals(
                    model, timepoint, contrast, split=args.split, min_n=args.min_n
                )
                summaries.append(summary.assign(task_key=task_key))
                all_maps.append(maps.assign(task_key=task_key))
                print(f"{task_key} {timepoint} {contrast}: done", flush=True)

                if args.brain_maps:
                    tpt = parameters["timepoint_names"].get(timepoint, timepoint)
                    plot_reversal_group_maps(
                        maps,
                        summary,
                        datapaths,
                        aseg_atlas,
                        title=f"{TASK_KEYS[task_key]} {active[contrast]}: {tpt} ({args.split})",
                    )
                    fdir = out / task_key
                    fdir.mkdir(exist_ok=True)
                    plt.savefig(
                        fdir / f"reversal_maps_{timepoint}_{contrast}_{args.split}.png",
                        dpi=300,
                        bbox_inches="tight",
                    )
                    plt.close("all")

    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(out / f"reversal_summary_{args.split}.csv", index=False)
    pd.concat(all_maps, ignore_index=True).to_parquet(out / f"reversal_maps_{args.split}.parquet")

    # stacked proportions of backward groups, one figure per timepoint (cf. the notebook)
    props = summary[summary["group"].isin(BACKWARD_GROUPS)].rename(
        columns={"group": "combo", "prop_of_backward": "proportion"}
    )
    for timepoint, df in props.groupby("timepoint"):
        plot_reversal_proportions(df)
        plt.savefig(
            out / f"reversal_proportions_{timepoint}_{args.split}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close("all")

    print(f"wrote {out}")


if __name__ == "__main__":
    main()
