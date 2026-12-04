"""Pre-flight smoke test for the neural signature fit path, on real data.

Fits one N-Back contrast at baseline through the family-grouped split, CV, refit,
out-of-fold scoring, ICCs, export and pickling (to a temporary directory). Prints only
pass/fail checks, counts and timings, and saves nothing, so it is safe to run before
submitting run_pipeline.sh:

    sbatch --partition=short --time=1:00:00 --mem=32G --cpus-per-task=8 \\
        --output=logs/smoke_test_%j.out --wrap="uv run python smoke_test.py"
"""

import tempfile
import time
import warnings

from abcd_tools.utils.config_loader import load_yaml

from brain_signature.model import GROUP_COL, BaseTask


def main():
    warnings.filterwarnings("ignore")
    t0 = time.time()
    fp = load_yaml("../conf/filepaths.yaml")
    pm = load_yaml("../conf/parameters.yaml")
    tp = pm["timepoints"][0]

    task = BaseTask("nback", timepoints=[tp], contrasts=[pm["nback_contrasts"][0]], filepaths=fp)
    key = next(iter(task.contrasts))
    ds = task.data[tp][key]["dataset"]

    def families(idx):
        return set(ds[GROUP_COL].loc[list(idx)].astype(str))

    print("CHECK group col non-input:", ds.roles[GROUP_COL] == "non input")
    print(
        "CHECK test split families disjoint:",
        not (families(ds.train_subjects) & families(ds.test_subjects)),
    )
    print("COUNT rows / groups:", len(ds), ds[GROUP_COL].nunique())

    task.fit_all_models(fp, n_jobs=8)
    for scope in ["both", "run1", "run2"]:
        res = task.model_results[tp][key][scope]
        ok = all(
            not (families(tr) & families(va))
            for tr, va in zip(res.train_subjects, res.val_subjects)
        )
        print(f"CHECK cv folds families disjoint ({scope}):", ok)
    print(f"TIME cv fits: {time.time() - t0:.0f}s")

    task.fit_refit_models(n_jobs=8)
    task.compute_neural_signature()
    sig = task.neural_signature[tp][key]
    print("CHECK method:", sig["method"])
    print("CHECK haufe finite:", bool(sig["haufe_features"].notna().all()))
    print("CHECK refit_test_auc finite:", sig["refit_test_auc"] == sig["refit_test_auc"])
    print("CHECK score source:", sig["score_source"])
    print("COUNT split:", sig["split"].value_counts().to_dict())
    print(
        "CHECK predictions cover all participant-visits:",
        len(sig["predictions"]) == len(sig["split"]),
    )
    task.compute_iccs()
    print("CHECK iccs computed:", bool(task.icc))

    # the last steps of fit_neuralsig.py, written to a throwaway directory
    with tempfile.TemporaryDirectory() as tmp:
        task.write_neural_signature(savepath=tmp)
        task.save({"nsig_model_path": f"{tmp}/"}, append="_smoke")
    print("CHECK export + pickle: True")
    print(f"TIME total: {time.time() - t0:.0f}s")
    print("SMOKE OK")


if __name__ == "__main__":
    main()
