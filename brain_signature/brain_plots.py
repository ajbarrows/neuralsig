from dataclasses import asdict, dataclass
import shlex
import subprocess
import tempfile

import matplotlib as mpl
import nibabel as nib
import numpy as np
import pandas as pd
import pyvista as pv
import yabplot as yab

from brain_signature.data import roi_key


@dataclass
class PolydataPaths:
    lh_annot_path: str
    rh_annot_path: str
    lh_sphere_fsavg: str
    rh_sphere_fsavg: str
    lh_sphere_fslr: str
    rh_sphere_fslr: str
    lh_surf: str
    rh_surf: str
    wb_command: str = "wb_command"


def load_polydata_paths(
    filepaths: dict, surface: str = "midthickness", mesh: str = "bmesh"
) -> tuple["PolydataPaths", str]:
    """Build PolydataPaths and the custom ASEG atlas path from conf/filepaths.yaml.

    Paths in the yaml are relative to slurm/, like every other entry there.
    """
    from pathlib import Path

    root = Path(filepaths["resources_path"])
    res = {k: str(root / v) for k, v in filepaths["brain_plot_resources"].items()}
    lh_surf, rh_surf = yab.data.get_surface_paths(surface, mesh)
    paths = PolydataPaths(
        lh_annot_path=res["lh_annot"],
        rh_annot_path=res["rh_annot"],
        lh_sphere_fsavg=res["lh_sphere_fsavg"],
        rh_sphere_fsavg=res["rh_sphere_fsavg"],
        lh_sphere_fslr=res["lh_sphere_fslr"],
        rh_sphere_fslr=res["rh_sphere_fslr"],
        lh_surf=lh_surf,
        rh_surf=rh_surf,
        wb_command=workbench_command(filepaths, bind=[root]),
    )
    return paths, res["aseg_atlas"]


def workbench_command(filepaths: dict, bind=()) -> str:
    """Command prefix for Connectome Workbench's wb_command.

    wb_command comes from PATH (`module load hcp-workbench`). If filepaths sets
    wb_container, it runs inside that Apptainer image (`module load apptainer`), which
    supplies the OpenGL libraries the RHEL 9.8 nodes no longer have; the Workbench
    install and any `bind` directories are mounted in. /tmp is mounted by default.
    """
    from pathlib import Path
    import shutil

    wb = shutil.which("wb_command")
    if wb is None:
        raise RuntimeError("wb_command not found on PATH: run `module load hcp-workbench`")

    container = filepaths.get("wb_container")
    if not container:
        return shlex.quote(wb)

    apptainer = shutil.which("apptainer")
    if apptainer is None:
        raise RuntimeError("apptainer not found on PATH: run `module load apptainer`")
    if not Path(container).exists():
        raise FileNotFoundError(
            f"Workbench container {container} not found. Build it with "
            "`apptainer build containers/workbench.sif containers/workbench.def`."
        )

    wb_root = Path(wb).resolve().parents[1]  # .../hcp-workbench/<version>
    mounts = ",".join(sorted({str(wb_root), *(str(Path(b).resolve()) for b in bind)}))
    return shlex.join([apptainer, "exec", "--bind", mounts, str(container), wb])


# ABCD uses "thalamus.proper" but the custom atlas mesh is named "Thalamus" (no ".Proper")
_ASEG_NAME_FIXES = {
    "Thalamus.Proper": "Thalamus",
}


def map_abcd_to_freesurfer(s, atlas="destrieux"):
    def _map(col, hemi=None):
        if "destrieux_" in col and atlas == "destrieux":
            roi_part = col.split("destrieux_")[1].rsplit(".", 1)[0]
            roi_part = roi_part.replace("_", ".")
            prefix, *rest = roi_part.split(".")
            return prefix.upper() + "_" + "_".join(rest)
        elif "aseg_" in col and atlas == "aseg":
            roi_part = col.split("aseg_")[1].rsplit(".", 1)[0]
            roi_part = roi_part.lower()
            name = roi_part.replace("_", " ").title()
            name = _ASEG_NAME_FIXES.get(name, name)
            return f"{hemi}-{name}"
        return None

    if atlas == "destrieux":
        lh = s.filter(regex=r"\.lh$").rename(index=lambda c: _map(c))
        rh = s.filter(regex=r"\.rh$").rename(index=lambda c: _map(c))
        return lh[lh.index.notnull()], rh[rh.index.notnull()]
    else:
        lh = s.filter(regex=r"\.lh$").rename(index=lambda c: _map(c, "Left"))
        rh = s.filter(regex=r"\.rh$").rename(index=lambda c: _map(c, "Right"))
        combined = pd.concat([lh, rh])
        return combined[combined.index.notnull()]


def expand_roi_values_to_vertices(roi_values, annot_path):
    """Paint each ROI's value on its vertices; vertices without a value are NaN.

    Names are matched by roi_key(), because ABCD's lower-cased names don't equal FreeSurfer's
    labels ('G_and_s_frontomargin' vs 'G_and_S_frontomargin'). An ROI absent from the
    annotation is an error, so it can't silently go missing from the map.
    """
    labels, ctab, names = nib.freesurfer.read_annot(annot_path)
    label_ids = {roi_key(name.decode()): i for i, name in enumerate(names)}
    unmatched = [name for name in roi_values.index if roi_key(name) not in label_ids]
    if unmatched:
        raise ValueError(f"ROIs not in {annot_path}: {unmatched}")

    vertex_values = np.full(len(labels), np.nan)
    for name, value in roi_values.items():
        vertex_values[labels == label_ids[roi_key(name)]] = value
    return vertex_values


def resample_metric_to_fslr(
    vertex_values, sphere_fsavg, sphere_fslr, out_path, wb_command="wb_command"
):
    tmp = out_path.replace(".func.gii", "_fsavg.func.gii")
    arr = nib.gifti.GiftiDataArray(
        vertex_values.astype(np.float32),
        intent=nib.nifti1.intent_codes["NIFTI_INTENT_NONE"],
    )
    nib.save(nib.gifti.GiftiImage(darrays=[arr]), tmp)
    subprocess.run(
        [
            *shlex.split(wb_command),
            "-metric-resample",
            tmp,
            sphere_fsavg,
            sphere_fslr,
            "BARYCENTRIC",
            out_path,
        ],
        check=True,
    )


def fslr_gifti_to_polydata(surf_gii, metric_gii):
    surf = nib.load(surf_gii)
    verts = surf.darrays[0].data
    faces = surf.darrays[1].data
    metric = nib.load(metric_gii)
    scalars = metric.darrays[0].data
    faces_pv = np.hstack([np.full((len(faces), 1), 3), faces]).ravel()
    mesh = pv.PolyData(verts, faces_pv)
    mesh["values"] = scalars
    return mesh


def abcd_to_polydata(
    s,
    lh_annot_path,
    rh_annot_path,
    lh_sphere_fsavg,
    rh_sphere_fsavg,
    lh_sphere_fslr,
    rh_sphere_fslr,
    lh_surf,
    rh_surf,
    wb_command="wb_command",
):
    lh_vals, rh_vals = map_abcd_to_freesurfer(s)
    results = []
    for vals, annot_path, sphere_fsavg, sphere_fslr, surf in zip(
        [lh_vals, rh_vals],
        [lh_annot_path, rh_annot_path],
        [lh_sphere_fsavg, rh_sphere_fsavg],
        [lh_sphere_fslr, rh_sphere_fslr],
        [lh_surf, rh_surf],
    ):
        with tempfile.NamedTemporaryFile(suffix=".func.gii", delete=False) as f:
            tmp_path = f.name
        vertex_values = expand_roi_values_to_vertices(vals, annot_path)
        resample_metric_to_fslr(
            vertex_values, sphere_fsavg, sphere_fslr, tmp_path, wb_command=wb_command
        )
        results.append(fslr_gifti_to_polydata(surf, tmp_path))
    return tuple(results)


def crop_whitespace(img, pad=10):
    mask = np.any(img < 255, axis=2)
    rows, cols = np.where(mask)
    r0, r1 = max(0, rows.min() - pad), min(img.shape[0], rows.max() + pad)
    c0, c1 = max(0, cols.min() - pad), min(img.shape[1], cols.max() + pad)
    return img[r0:r1, c0:c1]


def format_yabplot_data(features, paths: PolydataPaths):
    limit = np.max(np.abs(features.values))
    vlim = [-limit, limit]

    lh, rh = abcd_to_polydata(features, **asdict(paths))
    aseg_map = map_abcd_to_freesurfer(features, atlas="aseg")

    return lh, rh, aseg_map, vlim


def robust_vlim(values, quantile: float = 0.95) -> list:
    """Symmetric color limits at a quantile of |value|, so one peak ROI doesn't wash out the map.

    Values beyond the limit saturate at the colormap's ends.
    """
    limit = float(np.nanquantile(np.abs(np.asarray(values, dtype=float)), quantile))
    return [-limit, limit]


def power_of_ten(values) -> int:
    """Exponent that brings the largest |value| into [1, 10); 0 if all values are 0."""
    peak = np.nanmax(np.abs(np.asarray(values, dtype=float)))
    return int(np.floor(np.log10(peak))) if peak > 0 else 0


def render_yabplot_images(
    lh,
    rh,
    aseg_map,
    vlim,
    scale=5,
    aseg_atlas_path="./",
    scalar_bar_title=None,
    surpress_scalar_bar=False,
    label_format="%.2f",
    vertexwise_kwargs={},
    subcortical_kwargs={},
):
    """Render cortical and subcortical views off screen; returns (cortical, subcortical) RGB.

    Both plotters are closed once captured: unclosed, each keeps ~100 MB of VTK render
    window, which adds up to an out-of-memory error over the hundreds of maps one run draws.
    """
    cortical_pl = yab.plot_vertexwise(
        lh,
        rh,
        views=["left_lateral", "superior", "left_medial"],
        scalars="values",
        display_type="object",
        figsize=(1000, 400),
        vminmax=vlim,
        **vertexwise_kwargs,
    )

    if surpress_scalar_bar:
        cortical_pl.remove_scalar_bar()
        cortical_pl.reset_camera()
    else:
        # peel off and adjust colorbar
        sbar = cortical_pl.scalar_bar
        sbar.GetLabelTextProperty().SetFontSize(25)

        sbar.SetHeight(0.9)
        sbar.SetLabelFormat(label_format)

        if scalar_bar_title is not None:
            sbar.SetTitle(scalar_bar_title)
            sbar.GetTitleTextProperty().SetFontSize(20)

        cortical_pl.render()

    subcort_pl = yab.plot_subcortical(
        aseg_map,
        views=["left_lateral", "superior", "left_medial"],
        custom_atlas_path=aseg_atlas_path,
        display_type="object",
        figsize=(1000, 400),
        vminmax=vlim,
        **subcortical_kwargs,
    )
    subcort_pl.remove_scalar_bar()
    subcort_pl.reset_camera()

    cortical_img = crop_whitespace(cortical_pl.screenshot(return_img=True, scale=scale))
    subcort_img = crop_whitespace(subcort_pl.screenshot(return_img=True, scale=scale))
    cortical_pl.close()
    subcort_pl.close()
    return cortical_img, subcort_img


def stack_images(images, gap=20):
    """Stack RGB images vertically, centered, on white, with `gap` pixels between them."""
    width = max(img.shape[1] for img in images)
    channels = images[0].shape[2]
    parts = []
    for i, img in enumerate(images):
        pad = width - img.shape[1]
        left = pad // 2
        padded = np.full((img.shape[0], width, channels), 255, dtype=img.dtype)
        padded[:, left : left + img.shape[1]] = img
        parts.append(padded)
        if i < len(images) - 1:
            parts.append(np.full((gap, width, channels), 255, dtype=img.dtype))
    return np.vstack(parts)


def generate_yabplot_collage(
    lh,
    rh,
    aseg_map,
    vlim,
    ax_cort,
    ax_subcort,
    scale=5,
    aseg_atlas_path="./",
    scalar_bar_title=None,
    surpress_scalar_bar=False,
    label_format="%.2f",
    vertexwise_kwargs={},
    subcortical_kwargs={},
):
    cortical_img, subcort_img = render_yabplot_images(
        lh,
        rh,
        aseg_map,
        vlim,
        scale=scale,
        aseg_atlas_path=aseg_atlas_path,
        scalar_bar_title=scalar_bar_title,
        surpress_scalar_bar=surpress_scalar_bar,
        label_format=label_format,
        vertexwise_kwargs=vertexwise_kwargs,
        subcortical_kwargs=subcortical_kwargs,
    )

    ax_cort.imshow(cortical_img)
    ax_cort.axis("off")
    ax_subcort.imshow(subcort_img)
    ax_subcort.axis("off")


def add_col_colorbar(
    fig, cax, vlim, cmap, label="", shrink=0.25, nbins=5, width_scale=0.3, fmt="%.2f"
):
    pos = cax.get_position()
    new_height = pos.height * shrink
    new_width = pos.width * width_scale
    x0 = pos.x0 + (pos.width - new_width) / 2  # center horizontally
    y0 = pos.y0 + (pos.height - new_height) / 2
    cax.set_position([x0, y0, new_width, new_height])

    norm = mpl.colors.Normalize(vmin=vlim[0], vmax=vlim[1])
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, cax=cax, format=fmt, label=label, orientation="vertical")
    cbar.locator = mpl.ticker.MaxNLocator(nbins=nbins)
    cbar.update_ticks()
    return cbar
