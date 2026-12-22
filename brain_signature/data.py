import re

from abcd_tools.image.preprocess import compute_average_roi_betas
from abcd_tools.utils.config_loader import load_yaml
from abcd_tools.utils.io import apply_nda_names, pd_query_parquet
import numpy as np
import pandas as pd


def roi_key(label: str) -> str:
    """Spelling-insensitive ROI name: 'G_and_S_cingul-Ant' -> 'g.and.s.cingul.ant'.

    ABCD column names and FreeSurfer labels differ in case and in '_', '-' and '.'.
    """
    return re.sub(r"[^a-z0-9]+", ".", label.lower())


def load_dof(df_run1, df_run2):
    """Load degrees of freedom

    Args:
        df_run1 (pd.DataFrame): `mrisstr1bw01.csv` file, for example
        df_run2 (pd.DataFrame): `mrisstr2bw01.csv` file, for example

    Returns:
        pd.DataFrame: degrees of freedom for each run
    """
    idx = ["src_subject_id", "eventname"]
    df_run1 = df_run1.set_index(idx).filter(like="dof")
    df_run2 = df_run2.set_index(idx).filter(like="dof")
    dof = pd.concat([df_run1, df_run2], axis=1)
    dof.columns = ["run1_dof", "run2_dof"]

    return dof


def drop_cols(df: pd.DataFrame, drop_strings: list) -> pd.DataFrame:
    """Helper function to drop columns containing a given string.

    Args:
        df (pd.DataFrame): Dataframe to filter.
        drop_strings (list): List of strings to drop.

    Returns:
        pd.DataFrame: Filtered dataframe.
    """
    cols = [c for c in df.columns if not any([s in c for s in drop_strings])]
    return df[cols]


def strip_names(
    df: pd.DataFrame,
    names: list,
    idx: list = ["src_subject_id", "eventname", "condition"],
    set_index=True,
    reset_index=True,
) -> pd.DataFrame:
    """Remove strings from column names.

    Args:
        df (pd.DataFrame): Dataframe whose columns will be modified.
        names (list): List of strings to remove from column names.
        idx (list): Index columns. Defaults to ['src_subject_id', 'eventname', 'condition'].

    Returns:
        pd.DataFrame: Dataframe with  modified column names.
    """
    if set_index:
        df = df.set_index(idx)
    columns = [c.replace(n, "") for n in names for c in df.columns if n in c]

    if len(columns) == 0:
        pass
    else:
        df.columns = columns

    if reset_index:
        df = df.reset_index()
    return df


def recover_conditions(df1, df2, names1=None, names2=None):

    if names1 is not None:
        df1 = strip_names(df1, names1, reset_index=False, set_index=False)
        df2 = strip_names(df2, names2, reset_index=False, set_index=False)

    df1, df2 = df1.align(df2, join="inner", axis=1)
    df = df1 + df2

    return df


def load_single_run(
    df: pd.DataFrame,
    filter_str: str = None,
    abcd_dict_path: str = "../data/raw/abcd_5-1_dictionary.csv",
) -> dict:
    """Load single run of a single subject into a dictionary of dataframes.

    Args:
        df: input dataframe

    Returns:
        Dictionary of dataframes, with keys as conditions.
    """

    # load single run, all conditions
    df = (
        df.pipe(apply_nda_names, abcd_dict_path)
        .set_index(["src_subject_id", "eventname"])
        .filter(like="tfmri")
    )

    # additional filtering
    if filter_str:
        df = df.filter(like=filter_str)

    # split conditions into dictionary of dataframes
    dfs = {}
    conditions = df.columns.str.split("_").str[3].unique()
    for condition in conditions:
        if ".vs." not in condition:
            dfs[condition] = df.pipe(drop_cols, [".vs."]).filter(like=condition)
        else:
            dfs[condition] = df.filter(like=condition)

    return dfs


def join_conditions(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    cols_to_drop: list = None,
    filter_str1=None,
    filter_str2="subcort",
) -> dict:
    """Join two sets of conditions into a single dictionary of dataframes.

    Args:
        df1: input dataframe 1
        df2: input dataframe 2
        filter_str1: filter string for df1
        filter_str2: filter string for df2

    Returns:
        Dictionary of dataframes, with keys as conditions.
    """

    dfs1 = load_single_run(df1, filter_str1)
    dfs2 = load_single_run(df2, filter_str2)
    dfs = {}
    for key in dfs1.keys():
        dfs[key] = pd.concat([dfs1[key], dfs2[key]], axis=1)
        if cols_to_drop:
            dfs[key] = drop_cols(dfs[key], cols_to_drop)
    return dfs


def load_betas(dfs_run1: dict, dfs_run2: dict, tabular_recovery: dict, dof: pd.DataFrame):
    """
    Load betas from two runs, recover conditions, clip outliers, normalize within subject/run, compute weighted averages

    Args:

    dfs_run1: dict
        Dictionary containing dataframes for each condition in run 1

    dfs_run2: dict
        Dictionary containing dataframes for each condition in run 2

    dof: pd.DataFrame
        Dataframe containing degrees of freedom for each beta

    tabular_recovery: dict.values()
        Dictionary values containing SST conditions and their corresponding names in the dataframe

    """

    dfs_run1 = {k: v.filter(like="run1") for k, v in dfs_run1.items()}
    dfs_run2 = {k: v.filter(like="run2") for k, v in dfs_run2.items()}

    # load conditions, recover through addition if necessary
    for key, names in tabular_recovery.items():
        rm_names = [[name + "_"] for name in names]

        if key in ["sst_cg", "nback_0b", "nback_2b"]:
            dfs_run1[key] = strip_names(
                dfs_run1[names[0]], rm_names[0], reset_index=False, set_index=False
            )
            dfs_run2[key] = strip_names(
                dfs_run2[names[0]], rm_names[0], reset_index=False, set_index=False
            )
            continue

        dfs_run1[key] = recover_conditions(
            dfs_run1[names[0]], dfs_run1[names[1]], rm_names[0], rm_names[1]
        )

        dfs_run2[key] = recover_conditions(
            dfs_run2[names[0]], dfs_run2[names[1]], rm_names[0], rm_names[1]
        )

    # clip outliers, normalize within subject/run, compute weighted averages
    dfs = {}
    for key in tabular_recovery.keys():
        dfs[key] = compute_average_roi_betas(dfs_run1[key], dfs_run2[key], dof)

    return dfs


def save_betas(dfs: dict, filepaths: dict):
    for key, df in dfs.items():
        df.to_parquet(filepaths[key])


def process_betas(task: str, filepaths: dict, mappings: dict) -> None:
    save_betas(
        load_betas(
            join_conditions(
                pd.read_csv(filepaths[f"{task}_r1_destrieux"]),
                pd.read_csv(filepaths[f"{task}_r1_aseg"]),
                cols_to_drop=mappings["aseg_drop_list"],
            ),
            join_conditions(
                pd.read_csv(filepaths[f"{task}_r2_destrieux"]),
                pd.read_csv(filepaths[f"{task}_r2_aseg"]),
                cols_to_drop=mappings["aseg_drop_list"],
            ),
            dof=load_dof(
                pd.read_csv(filepaths[f"{task}_r1_dof"]), pd.read_csv(filepaths[f"{task}_r2_dof"])
            ),
            tabular_recovery=mappings[f"{task}_tabular_recovery"],
        ),
        filepaths=filepaths,
    )


## specific procedures for MID (need vertexwise and voxelwise data)
def _parse_vol_info(vol_info: pd.DataFrame) -> pd.DataFrame:
    TPT_MAP = {
        "baseline": "baseline_year_1_arm_1",
        "2year": "2_year_follow_up_y_arm_1",
        "4year": "4_year_follow_up_y_arm_1",
        "6year": "6_year_follow_up_y_arm_1",
    }

    tmp = vol_info.iloc[:, 0].str.split("_", expand=True).iloc[:, 1:3]
    tmp.columns = ["src_subject_id", "eventname"]
    tmp["src_subject_id"] = "NDAR_" + tmp["src_subject_id"]
    tmp["eventname"] = tmp["eventname"].map(TPT_MAP)

    return tmp


def harmonize_names(df, prefix, atlas="aseg"):
    lr_mapping = {"left.": ".lh", "right.": ".rh"}

    df.columns = [prefix + "." + atlas + "_" + col.lower() for col in df.columns]
    df.columns = df.columns.str.replace("-", ".")

    colname_mapping = {}
    for col in df.columns:
        for k, v in lr_mapping.items():
            if k in col:
                new_col = col.replace(k, "")
                new_col = new_col + v
                colname_mapping[col] = new_col
                break

    return df.rename(columns=colname_mapping)


def tidy(df, run, cort_subcort, atlas="aseg"):
    df = df.loc[:, ~df.columns.duplicated()]  # overlap between parcellations
    df = df.dropna(axis=1, how="all")  # some ROIs are empty
    df = df.dropna(axis=0, how="all")  # some subjects are missing
    df = df.set_index(["src_subject_id", "eventname"])

    prefix = f"tfmri_mid_{run}_{cort_subcort}"
    df = harmonize_names(df, prefix, atlas)
    return df


def load_vertexwise(fpath, cond, vol_info, parc, task="mid"):
    def _load_hemi(fpath, mapping, labels, suffix):
        df = pd.read_parquet(fpath)

        df.columns = df.columns.str.replace("tableData", "")
        df = map_hemisphere(df, mapping, labels, prefix="", suffix=suffix)
        return df

    def load_run(fpath_lh, fpath_rh, parc, vol_info):
        lh = _load_hemi(fpath_lh, parc["map_left"], parc["labels"], ".lh")
        rh = _load_hemi(fpath_rh, parc["map_right"], parc["labels"], ".rh")
        df = pd.concat([vol_info, lh, rh], axis=1)
        return df

    run1 = load_run(
        fpath + f"{cond}_beta_r01_lh.parquet",
        fpath + f"{cond}_beta_r01_rh.parquet",
        parc,
        vol_info,
    )
    run2 = load_run(
        fpath + f"{cond}_beta_r02_lh.parquet",
        fpath + f"{cond}_beta_r02_rh.parquet",
        parc,
        vol_info,
    )

    run1 = tidy(run1, "run1", "beta_cort", "destrieux")
    run2 = tidy(run2, "run2", "beta_cort", "destrieux")

    return run1, run2


def load_averaged_voxelwise(fpath):
    df = pd.read_parquet(fpath)
    tmp = _parse_vol_info(df)

    df = df.drop(columns=["Row"])
    df = pd.concat([tmp, df], axis=1)

    return df


def load_all_subcortical(fpath, cond, dof):
    run1 = load_averaged_voxelwise(fpath + "aseg_" + cond + "_beta_r01.parquet")
    run2 = load_averaged_voxelwise(fpath + "aseg_" + cond + "_beta_r02.parquet")

    run1 = tidy(run1, "run1", "beta_subcort", atlas="aseg")
    run2 = tidy(run2, "run2", "beta_subcort", atlas="aseg")
    return run1, run2


def combine_runs(cort_run1, cort_run2, subcort_run1, subcort_run2):
    run1 = pd.concat([cort_run1, subcort_run1], axis=1)
    run2 = pd.concat([cort_run2, subcort_run2], axis=1)

    return run1, run2


def load_mid_condition(cort_fpath, subcort_fpath, condition, vertex_vol_info, dest, dof):
    """
    Load the mid condition data for the given condition.
    """
    run1, run2 = load_vertexwise(cort_fpath, condition, vertex_vol_info, dest)
    subcort_run1, subcort_run2 = load_all_subcortical(subcort_fpath, condition, dof)

    run1, run2 = combine_runs(run1, run2, subcort_run1, subcort_run2)

    avg = compute_average_roi_betas(
        run1, run2, dof, rem_outliers=True, outlier_std_threshold=3, normalize=True
    )
    return avg


def map_hemisphere(
    vertices: pd.DataFrame,
    mapping: np.array,
    labels: list,
    prefix: str = None,
    suffix: str = None,
    decode_ascii: bool = True,
) -> pd.DataFrame:

    if decode_ascii:
        labels = [label.decode() for label in labels]

    # Get unique ROI indices
    unique_rois = np.unique(mapping)

    roi_dict = {}
    for roi_idx in unique_rois:
        # Get all vertices belonging to this ROI
        roi_mask = mapping == roi_idx
        roi_vertices = vertices.loc[:, roi_mask]

        # Mask zeros and compute mean
        masked = np.ma.masked_equal(roi_vertices.values, 0)
        roi_dict[roi_idx] = np.nanmean(masked, axis=1)

    rois = pd.DataFrame(roi_dict)
    rois = rois.reindex(sorted(rois.columns), axis=1)

    if len(labels) > rois.shape[1]:
        labels = labels[1:]
    labels = [prefix + str(label).lower() + suffix for label in labels]
    rois.columns = labels

    return rois


def load_mid_betas(
    vertex_vol_info,
    dest,
    dof,
    conditions,
    cols_to_drop=False,
    vertex_fpath=None,
    avg_fpath=None,
):
    """
    Load the mid betas for all conditions.
    """
    dfs = {}
    for cond in conditions:
        df = load_mid_condition(vertex_fpath, avg_fpath, cond, vertex_vol_info, dest, dof)
        dfs[cond] = df
        if cols_to_drop:
            dfs[cond] = drop_cols(dfs[cond], cols_to_drop)

    return dfs


def make_mid_contrasts(tabular_recovery: dict, filepaths: dict):
    for label, conditions in tabular_recovery.items():
        save_betas(
            {
                label: recover_conditions(
                    pd.read_parquet(filepaths[conditions[0]]),
                    pd.read_parquet(filepaths[conditions[1]]),
                )
            },
            filepaths,
        )


def load_tabular(
    fpath_in: str,
    fpath_out: str,
    variables: dict,
    session_map: dict,
    pipe_fn=None,
    pipe_fn_arg=None,
) -> None:

    if pipe_fn is None:

        def pipe_fn(df, arg):
            return df

    na_dict = {888: np.NaN, 999: np.NaN, "888": np.NaN, "999": np.NaN}

    # flatten if necessary
    if any(isinstance(v, dict) for v in variables.values()):
        variables = {k: v for d in variables.values() for k, v in d.items()}
    (
        pd_query_parquet(fpath_in, columns=variables)
        .query("eventname in @session_map")
        .replace(mappings["session_map"])
        .assign(src_subject_id=lambda x: x["src_subject_id"].str.replace("sub-", "NDAR_INV"))
        .set_index(["src_subject_id", "eventname"])
        .pipe(pipe_fn, pipe_fn_arg)
        .replace(na_dict)
        .to_parquet(fpath_out)
    )


def compute_behavioral(df: pd.DataFrame, keys: dict, key: str = "cbcl_dp_sum") -> pd.DataFrame:
    """Create CBCL-DP scale.

    Divide each component scale by its total number of response items,
    sum across items.

    Args:
        df (pd.DataFrame): behavioral data
        keys (dict): column_name: {scale_name1: n_items1, scale_name2: n_items2, etc.}
        key (str): resulting column name

    Returns:
        pd.DataFrame: behavioral data with calculated colum n
    """

    # make mapping
    compute_map = {
        column: lambda x: x[column] / normalizer for column, normalizer in keys[key].items()
    }
    return (
        df.filter(items=keys[key])
        .assign(**compute_map)
        .assign(**{key: lambda x: x.sum(axis=1)})
        .drop(columns=keys[key])
        .join(df)
    )


def load_structural_mri(filepaths):

    smri = (
        pd.read_csv(filepaths["surface_area"])
        .pipe(apply_nda_names, filepaths["abcd_dict"])
        .set_index(["src_subject_id", "eventname"])
    )

    smri = smri.drop(smri.filter(regex="total|mean").columns, axis=1)

    (smri.filter(like="area").to_parquet(filepaths["area"]))
    (smri.filter(like="thick").to_parquet(filepaths["thickness"]))

    (
        pd.read_csv(filepaths["cortical_thickness"])
        .pipe(apply_nda_names, filepaths["abcd_dict"])
        .set_index(["src_subject_id", "eventname"])
        .filter(like="cranial")
        .to_parquet(filepaths["icv"])
    )


def join_imageincl(covars: pd.DataFrame, filepaths: dict):
    return covars.join(
        pd.read_csv(filepaths["imgincl"])
        .set_index(["src_subject_id", "eventname"])
        .filter(regex="sst|mid|nback")
    )


def load_family_ids(fpath_in: str, fpath_out: str, variables: dict) -> pd.Series:
    """Write one family ID per participant, for grouping train/test and CV splits.

    Family ID is a static variable, so rows from any session are collapsed to a single
    value per participant; a participant with more than one distinct family ID raises.
    Participants with no family ID are left out (the model treats them as families of one).
    """
    if len(variables) != 1:
        raise ValueError("mappings['family'] must map exactly one column to 'family_id'")

    df = (
        pd_query_parquet(fpath_in, columns=variables)
        .assign(src_subject_id=lambda x: x["src_subject_id"].str.replace("sub-", "NDAR_INV"))
        .dropna(subset=["family_id"])
    )
    ids = df["family_id"]
    # numeric IDs with missing values load as float (7 -> 7.0); keep them whole numbers
    if pd.api.types.is_float_dtype(ids) and (ids % 1 == 0).all():
        ids = ids.astype("int64")
    df = df.assign(family_id=ids.astype(str))
    per_subject = df.groupby("src_subject_id")["family_id"].unique()
    conflicts = per_subject[per_subject.map(len) > 1]
    if len(conflicts):
        raise ValueError(f"{len(conflicts)} participants have more than one family ID")

    family = per_subject.map(lambda ids: ids[0]).rename("family_id")
    family.to_frame().to_parquet(fpath_out)
    print(f"Saved {family.size} family IDs ({family.nunique()} families) to {fpath_out}")
    return family


if __name__ == "__main__":
    filepaths = load_yaml("../conf/filepaths.yaml")
    mappings = load_yaml("../conf/mappings.yaml")

    # for nback and sst
    # for task in ['nback', 'sst']:
    # for task in ['nback']:
    #     process_betas(task, filepaths, mappings)

    # for MID
    # save_betas(
    #     load_mid_betas(
    #         vertex_vol_info=(
    #             pd.read_parquet(filepaths['vertex_vol_info']).pipe(parse_vol_info)
    #         ),
    #         dest=fetch_atlas_surf_destrieux(),
    #         dof=load_dof(
    #             pd.read_csv(filepaths['mid_r1_dof']),
    #             pd.read_csv(filepaths['mid_r2_dof'])
    #         ),
    #         conditions=mappings['mid_conditions'],
    #         cols_to_drop=mappings['mid_drop_list'],
    #         vertex_fpath=filepaths['vertex_fpath'],
    #         avg_fpath=filepaths['avg_fpath']
    #     ),
    #     filepaths=filepaths
    # )

    # make_mid_contrasts(mappings['mid_tabular_recovery'], filepaths)

    #    covariates
    # load_tabular(
    #     filepaths['abcd6'],
    #     filepaths['covariates'],
    #     mappings['covariates'],
    #     mappings['session_map'],
    #     pipe_fn=join_imageincl,
    #     pipe_fn_arg=filepaths
    #     )

    # # behavioral
    # load_tabular(filepaths['abcd6'],
    #             filepaths['behavioral'],
    #             mappings['behavioral'],
    #             mappings['session_map'],
    #             pipe_fn=compute_behavioral,
    #             pipe_fn_arg=mappings['computed_behavioral']
    #         )

    # # task-specific behavioral
    load_family_ids(filepaths["family_source"], filepaths["family"], mappings["family"])

    load_tabular(
        filepaths["abcd6"],
        filepaths["task_specific_behavioral"],
        mappings["task_specific_behavioral"],
        mappings["session_map"],
    )

    # sst QC
    # load_tabular(filepaths['abcd6'],
    #             filepaths['sst_qc'],
    #             mappings['sst_imgincl'],
    #             mappings['session_map'])

    # structural MRI
    # load_structural_mri(filepaths)
