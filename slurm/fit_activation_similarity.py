"""Correlate neural signatures with average activation, with spin tests. Run from slurm/.

    python fit_activation_similarity.py [--tasks mid sst nback] [--n-spins 10000] [--seed 42]
                                        [--all-contrasts]

For every timepoint of the saved per-timepoint models (no refitting) and each task's focal
contrast (--all-contrasts: every active one; this also widens the FDR correction),
correlates the Haufe map with that timepoint's average activation across ROIs
(brain_signature/activation_similarity.py). Writes group-level results only to
filepaths["activation_similarity_path"]:

- activation_similarity.csv: r and spin p per task x timepoint x contrast, for each activation
  metric (cohens_d, mean_diff), sample (all, train, held-out test) and method (pearson, spearman);
- temporal_similarity.csv: for each pair of waves, the between-wave correlation of the signature
  and of activation, and the correlation of their changes (brain_signature/temporal_similarity.py);
- activation_similarity_maps.parquet: the ROI-level maps that were correlated;
- activation_similarity_nulls.parquet: null correlations of every spin.
"""

import argparse
from pathlib import Path

from abcd_tools.utils.config_loader import load_yaml
import pandas as pd

from brain_signature.activation_similarity import (
    ActivationSimilarity,
    add_fdr,
    load_destrieux_centroids,
)
from brain_signature.model import BaseTask
from brain_signature.paper_figures import FOCAL_CONTRASTS
from brain_signature.temporal_similarity import compare_waves

TASKS = ["mid", "sst", "nback"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--n-spins", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--all-contrasts",
        action="store_true",
        help="Every contrast in parameters.yaml contrast_names, not just the focal ones.",
    )
    args = parser.parse_args()

    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")
    out = Path(filepaths["activation_similarity_path"])
    out.mkdir(parents=True, exist_ok=True)

    analysis = ActivationSimilarity(load_destrieux_centroids(filepaths), args.n_spins, args.seed)
    results, maps, nulls = [], [], []
    for task_name in args.tasks:
        task = BaseTask.load(f"{filepaths['nsig_model_path']}{task_name}.pkl")
        active = (
            parameters["contrast_names"][task_name]
            if args.all_contrasts
            else [FOCAL_CONTRASTS[task_name]]
        )
        for timepoint in task.timepoints:
            for contrast in (c for c in task.contrasts if c in active):
                result, roi_maps, null = analysis.compare(task, timepoint, contrast)
                results.append(result)
                maps.append(roi_maps)
                nulls.append(null)
                print(f"{task_name} {timepoint} {contrast}: done", flush=True)
        del task

    add_fdr(pd.concat(results, ignore_index=True)).to_csv(
        out / "activation_similarity.csv", index=False
    )
    maps = pd.concat(maps, ignore_index=True)
    compare_waves(maps, analysis, parameters["timepoints"]).to_csv(
        out / "temporal_similarity.csv", index=False
    )
    maps.to_parquet(out / "activation_similarity_maps.parquet")
    pd.concat(nulls, ignore_index=True).to_parquet(out / "activation_similarity_nulls.parquet")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
