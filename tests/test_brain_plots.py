"""ABCD ROI name -> FreeSurfer label mapping and config-driven plot paths."""

from pathlib import Path
import shlex

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from brain_signature import brain_plots
from brain_signature.brain_plots import (
    load_polydata_paths,
    map_abcd_to_freesurfer,
    resample_metric_to_fslr,
    workbench_command,
)


@pytest.fixture
def fake_tools(tmp_path, monkeypatch):
    """Stand in for `module load apptainer hcp-workbench` and a built image."""
    wb = tmp_path / "hcp-workbench" / "2.0.1" / "bin_rh_linux64" / "wb_command"
    wb.parent.mkdir(parents=True)
    wb.touch()
    sif = tmp_path / "workbench.sif"
    sif.touch()
    tools = {"wb_command": str(wb), "apptainer": "/opt/apptainer/bin/apptainer"}
    monkeypatch.setattr("shutil.which", lambda name: tools.get(name))
    return {"wb": wb, "sif": sif}


def test_destrieux_mapping_splits_hemispheres():
    s = pd.Series(
        {
            "destrieux_g_and_s_frontomargin.lh": 1.0,
            "destrieux_g_and_s_frontomargin.rh": 2.0,
            "aseg_thalamus.proper.lh": 3.0,
        }
    )
    lh, rh = map_abcd_to_freesurfer(s, atlas="destrieux")
    assert lh.to_dict() == {"G_and_s_frontomargin": 1.0}
    assert rh.to_dict() == {"G_and_s_frontomargin": 2.0}


def test_aseg_mapping_applies_thalamus_fix():
    s = pd.Series({"aseg_thalamus.proper.lh": 3.0, "aseg_thalamus.proper.rh": 4.0})
    out = map_abcd_to_freesurfer(s, atlas="aseg")
    assert out.to_dict() == {"Left-Thalamus": 3.0, "Right-Thalamus": 4.0}


def test_load_polydata_paths_joins_resources(filepaths, fake_tools):
    paths, aseg = load_polydata_paths({**filepaths, "wb_container": str(fake_tools["sif"])})
    root = Path(filepaths["resources_path"])
    assert paths.lh_annot_path == str(root / filepaths["brain_plot_resources"]["lh_annot"])
    assert paths.rh_annot_path == str(root / filepaths["brain_plot_resources"]["rh_annot"])
    assert aseg == str(root / filepaths["brain_plot_resources"]["aseg_atlas"])
    assert shlex.split(paths.wb_command)[-1] == str(fake_tools["wb"])


def test_workbench_runs_inside_container(fake_tools, tmp_path):
    cmd = shlex.split(
        workbench_command({"wb_container": str(fake_tools["sif"])}, bind=[tmp_path / "res"])
    )
    wb_root = fake_tools["wb"].resolve().parents[1]
    assert cmd[:2] == ["/opt/apptainer/bin/apptainer", "exec"]
    assert set(cmd[3].split(",")) == {str(wb_root), str((tmp_path / "res").resolve())}
    assert cmd[4:] == [str(fake_tools["sif"]), str(fake_tools["wb"])]


def test_workbench_runs_directly_without_container(fake_tools):
    assert shlex.split(workbench_command({})) == [str(fake_tools["wb"])]


def test_workbench_errors_name_the_missing_piece(monkeypatch, tmp_path):
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(RuntimeError, match="module load hcp-workbench"):
        workbench_command({})
    monkeypatch.setattr(
        "shutil.which", lambda name: "/x/wb_command" if name == "wb_command" else None
    )
    with pytest.raises(RuntimeError, match="module load apptainer"):
        workbench_command({"wb_container": str(tmp_path / "w.sif")})


def test_resample_passes_full_command_to_subprocess(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(brain_plots.subprocess, "run", lambda args, check: calls.append(args))
    out = str(tmp_path / "out.func.gii")
    resample_metric_to_fslr(
        np.zeros(4), "fsavg.gii", "fslr.gii", out, wb_command="apptainer exec img.sif wb_command"
    )
    assert calls[0][:4] == ["apptainer", "exec", "img.sif", "wb_command"]
    assert calls[0][4:] == [
        "-metric-resample",
        out.replace(".func.gii", "_fsavg.func.gii"),
        "fsavg.gii",
        "fslr.gii",
        "BARYCENTRIC",
        out,
    ]


def test_robust_vlim_ignores_a_single_peak():
    values = pd.Series(np.r_[np.linspace(-1, 1, 99), 50.0])
    lo, hi = brain_plots.robust_vlim(values, quantile=0.95)
    assert lo == -hi
    assert 0.9 < hi < 1.0  # the outlier at 50 doesn't set the range
    assert brain_plots.robust_vlim(values, quantile=1.0) == [-50.0, 50.0]


@pytest.fixture
def annots(tmp_path):
    """Small lh/rh annotations: same labels, different vertices, medial wall and unassigned."""
    names = ["Unknown", "G_and_S_cingul-Ant", "S_oc-temp_lat", "Medial_wall"]
    ctab = np.array([[i, i, i, 0] for i in range(1, 5)])
    paths = {}
    for hemi, labels in {"lh": [1, 1, 2, 3, -1], "rh": [2, 3, 1, 1, -1]}.items():
        paths[hemi] = str(tmp_path / f"{hemi}.annot")
        nib.freesurfer.write_annot(paths[hemi], np.array(labels), ctab, names, fill_ctab=True)
    return paths


# both ABCD spellings (MID vertexwise and tabulated)
@pytest.mark.parametrize(
    "rois", [["g_and_s_cingul.ant", "s_oc.temp_lat"], ["g.and.s.cingul.ant", "s.oc.temp.lat"]]
)
def test_every_roi_is_painted_on_its_own_hemisphere(annots, monkeypatch, rois):
    s = pd.Series(
        {
            f"tfmri_x.destrieux_{roi}.{hemi}": value
            for hemi, values in {"lh": [1.0, 2.0], "rh": [3.0, 4.0]}.items()
            for roi, value in zip(rois, values)
        }
    )
    painted = []
    monkeypatch.setattr(
        brain_plots, "resample_metric_to_fslr", lambda values, *a, **k: painted.append(values)
    )
    monkeypatch.setattr(brain_plots, "fslr_gifti_to_polydata", lambda surf, metric: None)
    brain_plots.abcd_to_polydata(s, annots["lh"], annots["rh"], *["unused"] * 6)
    np.testing.assert_array_equal(painted[0], [1, 1, 2, np.nan, np.nan])
    np.testing.assert_array_equal(painted[1], [4, np.nan, 3, 3, np.nan])


def test_unmatched_roi_is_an_error(annots):
    with pytest.raises(ValueError, match="nonsense"):
        brain_plots.expand_roi_values_to_vertices(pd.Series({"nonsense": 1.0}), annots["lh"])
