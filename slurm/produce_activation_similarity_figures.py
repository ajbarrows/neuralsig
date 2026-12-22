"""Figures for the exploratory signature vs. average activation analysis. Run from slurm/.

    python produce_activation_similarity_figures.py [--metric cohens_d|mean_diff]
        [--method pearson|spearman] [--timepoint ...] [--all-contrasts]

Reads the output of fit_activation_similarity.py from filepaths["activation_similarity_path"]
and writes, in filepaths["exploratory_figure_path"]/activation_similarity/:

- focal_{timepoint}_{metric}_{method}.png: the focal contrasts, with signature weights vs.
  activation (held-out participants) and the between-wave stability of both maps (training
  participants).
- with --all-contrasts (needs a fit with --all-contrasts):
  heatmap_test_{metric}_{method}.png, signature vs. activation by contrast and timepoint, and
  change_test_{metric}_{method}.png, signature change vs. activation change between waves.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from abcd_tools.utils.config_loader import load_yaml  # noqa: E402
import pandas as pd  # noqa: E402

from brain_signature.activation_similarity import (  # noqa: E402
    METHODS,
    METRICS,
    load_similarity,
    plot_similarity_heatmap,
)
from brain_signature.paper_figures import (  # noqa: E402
    BASELINE,
    FOCAL_CONTRASTS,
    TASK_NAME_MAP,
)
from brain_signature.temporal_similarity import (  # noqa: E402
    plot_change_heatmap,
    plot_focal_similarity,
)

TASK_ORDER = ["nback", "sst", "mid"]


def main():
    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--metric", choices=METRICS, default="cohens_d")
    parser.add_argument("--method", choices=METHODS, default="pearson")
    parser.add_argument("--timepoint", choices=parameters["timepoints"], default=BASELINE)
    parser.add_argument("--all-contrasts", action="store_true")
    args = parser.parse_args()

    results, maps = load_similarity(filepaths)
    waves = pd.read_csv(Path(filepaths["activation_similarity_path"]) / "temporal_similarity.csv")
    extra = Path(filepaths["exploratory_figure_path"]) / "activation_similarity"
    extra.mkdir(parents=True, exist_ok=True)
    focal_path = extra / f"focal_{args.timepoint}_{args.metric}_{args.method}.png"
    plot_focal_similarity(
        results,
        maps,
        waves,
        parameters,
        FOCAL_CONTRASTS,
        TASK_ORDER,
        TASK_NAME_MAP,
        timepoint=args.timepoint,
        metric=args.metric,
        method=args.method,
        save_path=str(focal_path),
    )
    print(f"wrote {focal_path}")

    if args.all_contrasts:
        for name, plot, table in [
            ("heatmap", plot_similarity_heatmap, results),
            ("change", plot_change_heatmap, waves),
        ]:
            path = extra / f"{name}_test_{args.metric}_{args.method}.png"
            plot(
                table,
                parameters,
                TASK_ORDER,
                TASK_NAME_MAP,
                metric=args.metric,
                method=args.method,
                save_path=str(path),
            )
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
