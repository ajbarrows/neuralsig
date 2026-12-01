"""conf/*.yaml stays consistent with what the pipeline scripts expect."""

import pytest

TASKS = ["mid", "nback", "sst"]

REQUIRED_PATH_KEYS = [
    "nsig_model_path",
    "behavioral_model_path",
    "longitudinal_model_path",
    "subtype_model_path",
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
        "annot",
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
