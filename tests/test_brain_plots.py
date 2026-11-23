"""ABCD ROI name -> FreeSurfer label mapping and config-driven plot paths."""

from pathlib import Path

import pandas as pd

from brain_signature.brain_plots import load_polydata_paths, map_abcd_to_freesurfer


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


def test_load_polydata_paths_joins_resources(filepaths):
    paths, aseg = load_polydata_paths(filepaths)
    root = Path(filepaths["resources_path"])
    assert paths.annot_path == str(root / filepaths["brain_plot_resources"]["annot"])
    assert aseg == str(root / filepaths["brain_plot_resources"]["aseg_atlas"])
    assert paths.wb_command == filepaths["wb_command"]
