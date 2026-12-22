"""Check whether out-of-fold vs. refit diff scores matter. Run from slurm/.

For every task (per-timepoint and pooled models), writes
filepaths["diagnostics_path"]/scoring_checks.csv: fold-to-fold and fold-to-refit Haufe map
correlations, and the agreement of out-of-fold and refit diff scores. Summary statistics
only; uses the saved models, no refitting.
"""

from pathlib import Path

from abcd_tools.utils.config_loader import load_yaml
import pandas as pd

from brain_signature.model import BaseTask

TASKS = ["nback", "sst", "mid"]


def main():
    filepaths = load_yaml("../conf/filepaths.yaml")
    nsig_path = filepaths["nsig_model_path"]

    checks = []
    for task in TASKS:
        for suffix in ["", "_pooled"]:
            model = BaseTask.load(f"{nsig_path}{task}{suffix}.pkl")
            checks.append(model.compute_scoring_checks())
            print(f"checked {task}{suffix}")

    out = Path(filepaths["diagnostics_path"])
    out.mkdir(parents=True, exist_ok=True)
    table = pd.concat(checks, ignore_index=True)
    table.to_csv(out / "scoring_checks.csv", index=False)
    print(f"wrote {out / 'scoring_checks.csv'}")


if __name__ == "__main__":
    main()
