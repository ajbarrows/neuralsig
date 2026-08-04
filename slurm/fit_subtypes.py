"""Fit task-performance subtypes and persist cluster assignments + diagnostics.

For a task, cluster participants (KMeans) on the longitudinal trajectory of the
focal performance phenotype defined in ``parameters['subtype_config']``, then
attach neural-signature scores. The resulting dict (cluster assignments, KMeans
selection diagnostics, mixed-model fits) is pickled to
``filepaths['subtype_model_path']{task}.pkl`` for consumption by
``produce_paper_figures.py``.

Usage:
    uv run python fit_subtypes.py {mid|sst|nback}
"""

import argparse
from pathlib import Path
import pickle

from abcd_tools.utils.config_loader import load_yaml
import pandas as pd

from brain_signature.model import BaseTask
from brain_signature.subtypes import compute_phenotype_subtype_data


def _summarize_lme(lme_results: dict) -> dict:
    """Convert fitted statsmodels LME objects to picklable coefficient tables.

    Raw mixedlm results cannot be reloaded from a pickle (patsy needs the
    formula eval environment), so we keep only coef / SE / p-value tables.
    """
    summaries = {}
    for outcome, res in lme_results.items():
        if res is None:
            summaries[outcome] = None
            continue
        summaries[outcome] = pd.DataFrame(
            {"coef": res.params, "se": res.bse, "pvalue": res.pvalues}
        )
    return summaries


def load_model(task_name: str, filepaths: dict) -> BaseTask:
    return BaseTask.load(f"{filepaths['nsig_model_path']}{task_name}.pkl")


def fit_subtypes(task_name: str, filepaths: dict, parameters: dict) -> dict:
    cfg = parameters["subtype_config"][task_name]
    task = load_model(task_name, filepaths)
    return compute_phenotype_subtype_data(
        task=task,
        contrast=cfg["contrast"],
        phenotypes=[cfg["phenotype"]],
        parameters=parameters,
        filepaths=filepaths,
        n_clusters=cfg["n_clusters"],
        ari_ks=parameters.get("subtype_ari_ks", []),
        verbose=True,
    )


def main():
    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")

    parser = argparse.ArgumentParser(
        description="Fit task-performance subtypes for a neural signature task."
    )
    parser.add_argument("task_name", type=str, help="Options: mid, sst, nback")
    args = parser.parse_args()

    data = fit_subtypes(args.task_name, filepaths, parameters)
    # keep only picklable LME summaries (raw results don't survive round-trip)
    data["lme_results"] = _summarize_lme(data["lme_results"])

    out_dir = Path(filepaths["subtype_model_path"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.task_name}.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(data, f)
    print(f"Saved subtype model -> {out_path}")


if __name__ == "__main__":
    main()
