"""conf/*.yaml stays consistent with what the pipeline scripts expect."""

import pytest

TASKS = ["mid", "nback", "sst"]

REQUIRED_PATH_KEYS = [
    "nsig_model_path",
    "behavioral_model_path",
    "longitudinal_model_path",
    "concordance_model_path",
    "figure_path",
    "complete_case_figure_path",
    "wb_container",
    "resources_path",
    "brain_plot_resources",
]


@pytest.mark.parametrize("key", REQUIRED_PATH_KEYS)
def test_filepaths_has_key(filepaths, key):
    assert key in filepaths


def test_brain_plot_resources_complete(filepaths):
    expected = {
        "lh_annot",
        "rh_annot",
        "lh_sphere_fsavg",
        "rh_sphere_fsavg",
        "lh_sphere_fslr",
        "rh_sphere_fslr",
        "aseg_atlas",
    }
    assert expected <= set(filepaths["brain_plot_resources"])


@pytest.mark.parametrize("task", TASKS)
def test_active_contrasts_are_defined(parameters, task):
    """Every contrast selected for plotting must exist in the task's contrast list."""
    defined = {f"{c1}-{c0}" for c1, c0 in parameters[f"{task}_contrasts"]}
    assert set(parameters["contrast_names"][task]) <= defined


@pytest.mark.parametrize("task", TASKS)
def test_focal_contrasts_are_plotted_contrasts(parameters, task):
    """Paper and supplement report the same focal contrast; it must be fitted and plotted."""
    from brain_signature.paper_figures import FOCAL_CONTRASTS

    assert FOCAL_CONTRASTS[task] in parameters["contrast_names"][task]


@pytest.mark.parametrize("task", TASKS)
def test_concordance_uses_focal_contrast(parameters, task):
    """The concordance model reports the same focal contrast as the paper's figures."""
    from brain_signature.paper_figures import FOCAL_CONTRASTS

    assert parameters["concordance_config"][task]["contrast"] == FOCAL_CONTRASTS[task]


def test_resolve_n_jobs(monkeypatch):
    from brain_signature.runtime import resolve_n_jobs

    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "7")
    assert resolve_n_jobs(3) == 3
    assert resolve_n_jobs(-1) == 7
    monkeypatch.delenv("SLURM_CPUS_PER_TASK")
    assert resolve_n_jobs(-1) >= 1


def test_fit_neuralsig_contrast_selection(parameters):
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "slurm"))
    from fit_neuralsig import select_contrasts

    assert select_contrasts("sst", None, parameters) == parameters["sst_contrasts"]
    assert select_contrasts("sst", ["cs-cg"], parameters) == [["cs", "cg"]]
    with pytest.raises(SystemExit, match="Unknown sst contrasts"):
        select_contrasts("sst", ["nope-cg"], parameters)


def test_concordance_phenotypes_come_from_loaded_task_variables(parameters, mappings):
    """Each concordance phenotype is a loaded task variable, or derived from loaded ones."""
    loaded = {v for task in mappings["task_specific_behavioral"].values() for v in task.values()}
    derived = parameters.get("derived_phenotypes", {})
    for task, cfg in parameters["concordance_config"].items():
        pheno = cfg["phenotype"]
        inputs = derived.get(pheno, [pheno])
        assert set(inputs) <= loaded, f"{task}: {pheno} needs {set(inputs) - loaded}"
        assert pheno in mappings["phenotype_maps"], f"{task}: no display label for {pheno}"
