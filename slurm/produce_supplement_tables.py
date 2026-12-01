"""Write the supplement tables as standalone .tex files. Run from slurm/.

Output: filepaths["supplement_path"] (reports/supplement/), one file per table plus
preamble.tex with the LaTeX packages they need, and signature_weights_{task}.csv with the
raw weights shown on the online supplement's Signature Weights page. Each file holds only the table, ready
to \\input into a hand-written supplement.
"""

from abcd_tools.utils.config_loader import load_yaml

from brain_signature.model import BaseTask, BehaviorModel
from brain_signature.paper_figures import (
    supplement_tables,
    write_signature_weight_csvs,
    write_supplement_tables,
)

TASKS = ["nback", "sst", "mid"]


def main():
    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")
    mappings = load_yaml("../conf/mappings.yaml")

    nsig_path, behav_path = filepaths["nsig_model_path"], filepaths["behavioral_model_path"]
    nsig = {t: BaseTask.load(f"{nsig_path}{t}.pkl") for t in TASKS}
    nsig_pooled = {t: BaseTask.load(f"{nsig_path}{t}_pooled.pkl") for t in TASKS}
    behavioral = {t: BehaviorModel.load(f"{behav_path}{t}.pkl") for t in TASKS}

    # ICCs are computed at fit time for per-timepoint models; pooled ones may need them
    for task in [*nsig.values(), *nsig_pooled.values()]:
        if not task.icc:
            task.compute_iccs()

    tables = supplement_tables(nsig, nsig_pooled, behavioral, parameters, mappings)
    written = write_supplement_tables(tables, filepaths["supplement_path"])
    # raw (unscaled) weights for the online supplement's Signature Weights page
    written += write_signature_weight_csvs(nsig_pooled, parameters, filepaths["supplement_path"])
    print(f"wrote {len(written)} files to {filepaths['supplement_path']}")
    for path in written:
        print(f"  {path.name}")


if __name__ == "__main__":
    main()
