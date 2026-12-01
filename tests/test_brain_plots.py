"""ABCD ROI name -> FreeSurfer label mapping and config-driven plot paths."""

from pathlib import Path
import shlex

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
    assert paths.annot_path == str(root / filepaths["brain_plot_resources"]["annot"])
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
