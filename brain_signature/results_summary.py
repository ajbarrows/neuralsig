"""Results summary (markdown) and the manuscript's numbers (numbers.tex), from the models.

collect_results() reads every number once into tidy tables; results_markdown() and
paper_macros() format those same tables, so the summary and the manuscript can't disagree.
The tables are built like the manuscript and supplement tables (paper_figures), with the
same focal contrasts, timepoint labels and number formats.
"""

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from brain_signature.latex import Macros
from brain_signature.model import split_group_labels
from brain_signature.paper_figures import (
    _TIMEPOINT_LABELS,
    FOCAL_CONTRASTS,
    TASK_NAME_MAP,
    compute_timepoint_icc,
    focal_behavior_summaries,
    get_complete_case_subjects,
    get_performance_summary,
    pooled_wave_stats,
    stars,
    wave_stats,
)

TASK_ORDER = ["nback", "sst", "mid"]
TIMEPOINT_LABELS = {**_TIMEPOINT_LABELS, "pooled": "Pooled"}


# ---------------------------------------------------------------------------
# Collecting numbers
# ---------------------------------------------------------------------------


def split_counts(dataset) -> dict:
    """Participants and families in a dataset, and in its training and test splits."""
    groups = pd.Series(split_group_labels(dataset).to_numpy(), index=dataset.index)
    subject = dataset.index.get_level_values("src_subject_id")

    def count(rows):
        rows = pd.Index(list(rows)) if rows is not None else dataset.index
        mask = dataset.index.isin(rows)
        return subject[mask].nunique(), groups[mask].nunique()

    n, n_fam = count(None)
    n_train, n_train_fam = count(dataset.train_subjects)
    n_test, n_test_fam = count(dataset.test_subjects)
    return {
        "n": n,
        "n_families": n_fam,
        "n_train": n_train,
        "n_test": n_test,
        "n_train_families": n_train_fam,
        "n_test_families": n_test_fam,
    }


def sample_table(nsig: dict) -> pd.DataFrame:
    """Table 1's numbers: participants, age and sex per task and wave."""
    rows = [
        {"task": t, "timepoint": tp, **wave_stats(nsig[t], tp)}
        for t in TASK_ORDER
        for tp in nsig[t].timepoints
    ]
    return pd.DataFrame(rows)


def wave_table(nsig: dict) -> pd.DataFrame:
    """Table 1's age and sex columns: each wave's participants in any task, counted once."""
    timepoints = nsig[TASK_ORDER[0]].timepoints
    rows = [
        {"timepoint": tp, **pooled_wave_stats([nsig[t] for t in TASK_ORDER], tp)}
        for tp in timepoints
    ]
    return pd.DataFrame(rows)


def unique_participants(nsig: dict) -> dict:
    """Unique participants per task across waves (Table 1's "Total unique"), and overall."""
    per_task = {}
    for t in TASK_ORDER:
        c0 = list(nsig[t].contrasts)[0]
        ids = set()
        for tp in nsig[t].timepoints:
            ids |= set(nsig[t].data[tp][c0]["dataset"].index.get_level_values("src_subject_id"))
        per_task[t] = ids
    return {
        **{t: len(v) for t, v in per_task.items()},
        "overall": len(set.union(*per_task.values())),
    }


def split_table(models: dict) -> pd.DataFrame:
    """Train/test counts for each task's focal contrast, for every timepoint of the models."""
    rows = []
    for t in TASK_ORDER:
        for model in models[t]:
            for tp in model.timepoints:
                ds = model.data[tp][FOCAL_CONTRASTS[t]]["dataset"]
                rows.append({"task": t, "timepoint": tp, **split_counts(ds)})
    return pd.DataFrame(rows)


def held_out_families(models: dict) -> dict:
    """Families in any focal-contrast dataset, and how many of them are held out."""
    test, every = set(), set()
    for t in TASK_ORDER:
        for model in models[t]:
            for tp in model.timepoints:
                ds = model.data[tp][FOCAL_CONTRASTS[t]]["dataset"]
                labels = split_group_labels(ds)
                every |= set(labels)
                test |= set(labels[ds.index.isin(list(ds.test_subjects))])
    return {"n_families": len(every), "n_test_families": len(test)}


def auc_table(models, contrasts: dict) -> pd.DataFrame:
    """Cross-validated AUC (mean, SD over folds) and the refit's test-split AUC."""
    summary = get_performance_summary(*models).query("scope == 'both'")
    rows = []
    for r in summary.itertuples():
        if r.contrast not in contrasts.get(r.task, ()):
            continue
        model = next(m for m in models if m.task_name == r.task and r.timepoint in m.timepoints)
        sig = model.neural_signature.get(r.timepoint, {}).get(r.contrast, {})
        rows.append(
            {
                "task": r.task,
                "contrast": r.contrast,
                "timepoint": r.timepoint,
                "auc": r.mean_scores_roc_auc,
                "auc_sd": r.std_scores_roc_auc,
                "refit_test_auc": sig.get("refit_test_auc", np.nan),
            }
        )
    return pd.DataFrame(rows)


def icc_table(models, contrasts: dict) -> pd.DataFrame:
    """Run 1 vs. run 2 ICC of signature scores (with 95% CI)."""
    frames = []
    for m in models:
        if not m.icc:
            m.compute_iccs()
        frames.append(m.icc["ns_iccs"].assign(task=m.task_name))
    iccs = pd.concat(frames, ignore_index=True)
    keep = iccs.apply(lambda r: r["contrast"] in contrasts.get(r["task"], ()), axis=1)
    return iccs[keep][["task", "contrast", "timepoint", "icc", "lower", "upper"]].reset_index(
        drop=True
    )


def behavior_tables(behavioral: dict, mappings: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Focal-contrast associations at baseline (Table 4) and KSADS odds ratios (Table 5)."""
    behavior, ksads = focal_behavior_summaries([behavioral[t] for t in TASK_ORDER], mappings)
    behavior = (
        behavior.query("scope == 'nsig_diff'")
        .rename(columns={"task_name": "task", "dep_var": "measure", "coef": "beta"})
        .assign(grouping=lambda x: x["grouping"].astype(str))[
            ["task", "contrast", "grouping", "measure", "beta", "pvalue"]
        ]
        .reset_index(drop=True)
    )
    ksads = ksads.query("scope == 'nsig_diff'").copy()
    ksads = pd.DataFrame(
        {
            "task": ksads["task_name"],
            "contrast": ksads["contrast"],
            "outcome": ksads["dep_var"],
            "odds_ratio": np.exp(ksads["coef"]),
            "lower": np.exp(ksads["ci_low"]),
            "upper": np.exp(ksads["ci_high"]),
            "pvalue": ksads["pvalue"],
        }
    ).reset_index(drop=True)
    # FDR across all KSADS rows, as in format_logistic_table (Table 5)
    ksads["p_fdr"] = false_discovery_control(ksads["pvalue"]) if len(ksads) > 1 else np.nan
    return behavior, ksads


def subtype_table(subtype_data: list, mappings: dict) -> pd.DataFrame:
    """Between- and within-subtype concordance of performance and signature scores."""
    from brain_signature.subtypes import compute_subtype_correlation_table

    table = compute_subtype_correlation_table(subtype_data, mappings)
    return table.assign(task_key=[d["task_name"] for d in subtype_data])


def complete_case_tables(nsig_cc: dict) -> dict:
    """Complete-case sensitivity models: sample, AUC and ICC for each focal contrast."""
    focal = {t: [FOCAL_CONTRASTS[t]] for t in TASK_ORDER}
    models = [nsig_cc[t] for t in TASK_ORDER]
    return {
        "split": split_table({t: [nsig_cc[t]] for t in TASK_ORDER}),
        "auc": auc_table(models, focal),
        "icc": icc_table(models, focal),
    }


def stability_table(nsig: dict) -> pd.DataFrame:
    """Across-wave ICC of focal-contrast signature scores (Figure 4, bottom row).

    Participants with signature scores at every wave; n is their number.
    """
    rows = []
    for t in TASK_ORDER:
        contrast = FOCAL_CONTRASTS[t]
        ns = compute_timepoint_icc(nsig[t], contrast)["ns_icc"].iloc[0]
        rows.append(
            {
                "task": t,
                "contrast": contrast,
                "icc": ns["icc"],
                "lower": ns["lower"],
                "upper": ns["upper"],
                "n": len(get_complete_case_subjects(nsig[t], contrast)),
            }
        )
    return pd.DataFrame(rows)


def weight_correlation_table(nsig: dict) -> pd.DataFrame:
    """Lowest and highest correlation of focal-contrast signatures between waves (Figure 4)."""
    rows = []
    for t in TASK_ORDER:
        contrast = FOCAL_CONTRASTS[t]
        weights = pd.concat(
            {
                tp: nsig[t].neural_signature[tp][contrast]["haufe_features"]
                for tp in nsig[t].timepoints
            },
            axis=1,
        )
        corr = weights.corr().to_numpy()
        off_diag = corr[~np.eye(len(corr), dtype=bool)]
        rows.append({"task": t, "r_min": off_diag.min(), "r_max": off_diag.max()})
    return pd.DataFrame(rows)


@dataclass
class PaperResults:
    sample: pd.DataFrame
    unique: dict
    split: pd.DataFrame
    held_out: dict
    auc: pd.DataFrame
    icc: pd.DataFrame
    behavior: pd.DataFrame
    ksads: pd.DataFrame
    subtypes: pd.DataFrame | None
    complete_cases: dict | None
    contrast_names: dict = field(default_factory=dict)
    stability: pd.DataFrame | None = None
    weight_correlations: pd.DataFrame | None = None
    waves: pd.DataFrame | None = None


def collect_results(
    nsig: dict,
    nsig_pooled: dict,
    behavioral: dict,
    parameters: dict,
    mappings: dict,
    nsig_cc: dict | None = None,
    subtype_data: list | None = None,
) -> PaperResults:
    """Every number in the summary and numbers.tex, from the fitted models.

    nsig, nsig_pooled, behavioral and nsig_cc are {task: model} for nback, sst and mid.
    Contrasts are those plotted (parameters["contrast_names"]).
    """
    contrasts = {t: list(parameters["contrast_names"][t]) for t in TASK_ORDER}
    models = [*(nsig[t] for t in TASK_ORDER), *(nsig_pooled[t] for t in TASK_ORDER)]
    behavior, ksads = behavior_tables(behavioral, mappings)
    focal_models = {t: [nsig[t], nsig_pooled[t]] for t in TASK_ORDER}
    return PaperResults(
        sample=sample_table(nsig),
        unique=unique_participants(nsig),
        split=split_table(focal_models),
        held_out=held_out_families(focal_models),
        auc=auc_table(models, contrasts),
        icc=icc_table(models, contrasts),
        behavior=behavior,
        ksads=ksads,
        subtypes=subtype_table(subtype_data, mappings) if subtype_data else None,
        complete_cases=complete_case_tables(nsig_cc) if nsig_cc else None,
        contrast_names={
            k: v for t in TASK_ORDER for k, v in parameters["contrast_names"][t].items()
        },
        stability=stability_table(nsig),
        weight_correlations=weight_correlation_table(nsig),
        waves=wave_table(nsig),
    )


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def fmt(x, digits: int, signed: bool = False) -> str:
    if pd.isna(x):
        return "NA"
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def fmt_p(p: float) -> str:
    """APA style, no leading zero: .012, <.001."""
    if pd.isna(p):
        return "NA"
    return "<.001" if p < 0.001 else f"{p:.3f}".lstrip("0")


def tex_signed(x: float, digits: int) -> str:
    """A signed number for the text or math mode: \\ensuremath{-}0.012 (a true minus), or 0.012."""
    return f"\\ensuremath{{-}}{abs(x):.{digits}f}" if x < 0 else f"{x:.{digits}f}"


def tex_p(p: float) -> str:
    """ "p < .001" or "p = .012", usable in text or math mode."""
    return "\\ensuremath{p < .001}" if p < 0.001 else f"\\ensuremath{{p = {fmt_p(p)}}}"


def _md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.astype(str).itertuples(index=False):
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _tp_columns(timepoints) -> list:
    return [tp for tp in TIMEPOINT_LABELS if tp in set(timepoints)]


# ---------------------------------------------------------------------------
# numbers.tex
# ---------------------------------------------------------------------------


def paper_macros(res: PaperResults) -> Macros:
    """Every number as a LaTeX macro, named systematically (see numbers.tex comments).

    Name parts: task key (Nback, Sst, Mid), contrast key (2b-0b -> TwoBZeroB),
    timepoint (Baseline, YearTwo, YearFour, YearSix, Pooled).
    """
    m = Macros()
    tp_label = TIMEPOINT_LABELS
    name = TASK_NAME_MAP

    # sample
    m.add(["nOverall"], res.unique["overall"], "unique participants, any task, any wave")
    for t in TASK_ORDER:
        m.add(["n", t], res.unique[t], f"{name[t]}: unique participants across waves")
    for r in res.sample.itertuples():
        where = f"{name[r.task]}, {tp_label[r.timepoint]}"
        m.add(["n", r.task, tp_label[r.timepoint]], r.n, f"{where}: participants (Table 1)")
        m.add(["ageMean", r.task, tp_label[r.timepoint]], fmt(r.age_mean, 2), f"{where}: mean age")
        m.add(["ageSd", r.task, tp_label[r.timepoint]], fmt(r.age_sd, 2), f"{where}: SD of age")
        m.add(
            ["pctFemale", r.task, tp_label[r.timepoint]],
            fmt(r.pct_female, 1),
            f"{where}: % female",
        )

    # Table 1's across-task columns: age and % female at each wave, over every
    # participant scanned at that wave in any task
    if res.waves is not None:
        for r in res.waves.itertuples():
            where = f"{tp_label[r.timepoint]}, participants in any task"
            m.add(
                ["age", tp_label[r.timepoint]],
                f"{fmt(r.age_mean, 2)} \\ensuremath{{\\pm}} {fmt(r.age_sd, 2)}",
                f"{where}: age, mean \u00b1 SD, as in Table 1",
            )
            m.add(
                ["pctFemale", tp_label[r.timepoint]],
                fmt(r.pct_female, 1),
                f"{where}: % female, as in Table 1",
            )
            m.add(["nWave", tp_label[r.timepoint]], int(r.n), f"{where}: participants")

    # the held-out set
    h = res.held_out
    m.add(["nFamilies"], h["n_families"], "families in any task's focal-contrast data")
    m.add(["nTestFamilies"], h["n_test_families"], "of those, families in the held-out test set")
    m.add(
        ["pctTestFamilies"],
        fmt(100 * h["n_test_families"] / h["n_families"], 1),
        "% of families held out",
    )
    for r in res.split.itertuples():
        where = f"{name[r.task]} focal contrast, {tp_label[r.timepoint]}"
        m.add(["nFamilies", r.task, tp_label[r.timepoint]], r.n_families, f"{where}: families")
        m.add(
            ["nTrain", r.task, tp_label[r.timepoint]], r.n_train, f"{where}: training participants"
        )
        m.add(["nTest", r.task, tp_label[r.timepoint]], r.n_test, f"{where}: test participants")

    # classifier performance and reliability
    for r in res.auc.itertuples():
        parts, where = [r.task, r.contrast, tp_label[r.timepoint]], _where(res, r)
        m.add(["auc", *parts], fmt(r.auc, 3), f"{where}: cross-validated ROC AUC (mean of folds)")
        m.add(["aucSd", *parts], fmt(r.auc_sd, 3), f"{where}: SD of ROC AUC across folds")
        if not pd.isna(r.refit_test_auc):
            m.add(
                ["aucTest", *parts],
                fmt(r.refit_test_auc, 3),
                f"{where}: refit model's test-split ROC AUC",
            )
    for r in res.icc.itertuples():
        parts, where = [r.task, r.contrast, tp_label[r.timepoint]], _where(res, r)
        m.add(["icc", *parts], fmt(r.icc, 2), f"{where}: run 1 vs. run 2 ICC of signature scores")
        m.add(
            ["iccCi", *parts],
            f"[{fmt(r.lower, 2)}, {fmt(r.upper, 2)}]",
            f"{where}: 95% CI of the ICC",
        )

    # ranges, as quoted in the text
    waves = res.auc[res.auc["timepoint"] != "pooled"]
    for (t, c), sub in waves.groupby(["task", "contrast"], sort=False):
        where = f"{name[t]} {res.contrast_names.get(c, c)}, across waves (not pooled)"
        m.add(["aucMin", t, c], fmt(sub["auc"].min(), 3), f"{where}: lowest ROC AUC")
        m.add(["aucMax", t, c], fmt(sub["auc"].max(), 3), f"{where}: highest ROC AUC")
        test = sub["refit_test_auc"].dropna()
        if len(test):
            m.add(
                ["aucTestMin", t, c],
                fmt(test.min(), 3),
                f"{where}: lowest test-split ROC AUC (refit model)",
            )
            m.add(
                ["aucTestMax", t, c],
                fmt(test.max(), 3),
                f"{where}: highest test-split ROC AUC (refit model)",
            )
    for t, sub in waves.groupby("task", sort=False):
        where = f"{name[t]}, every plotted contrast, across waves (not pooled)"
        m.add(["aucMin", t], fmt(sub["auc"].min(), 3), f"{where}: lowest ROC AUC")
        m.add(["aucMax", t], fmt(sub["auc"].max(), 3), f"{where}: highest ROC AUC")
        test = sub["refit_test_auc"].dropna()
        if len(test):
            m.add(
                ["aucTestMin", t],
                fmt(test.min(), 3),
                f"{where}: lowest test-split ROC AUC (refit model)",
            )
            m.add(
                ["aucTestMax", t],
                fmt(test.max(), 3),
                f"{where}: highest test-split ROC AUC (refit model)",
            )
    for r in res.icc.itertuples():
        parts, where = [r.task, r.contrast, tp_label[r.timepoint]], _where(res, r)
        m.add(["iccLower", *parts], fmt(r.lower, 2), f"{where}: lower 95% CI of the ICC")
        m.add(["iccUpper", *parts], fmt(r.upper, 2), f"{where}: upper 95% CI of the ICC")
    for t, sub in res.icc.groupby("task", sort=False):
        where = f"{name[t]}, every plotted contrast, every wave and pooled"
        m.add(["iccMin", t], fmt(sub["icc"].min(), 2), f"{where}: lowest run 1 vs. run 2 ICC")
        m.add(["iccMax", t], fmt(sub["icc"].max(), 2), f"{where}: highest run 1 vs. run 2 ICC")

    # stability across waves and signature similarity between waves (Figure 4)
    if res.stability is not None:
        for r in res.stability.itertuples():
            where = f"{name[r.task]} focal contrast, participants with scores at every wave"
            m.add(["iccTime", r.task], fmt(r.icc, 2), f"{where}: across-wave ICC")
            m.add(["iccTimeLower", r.task], fmt(r.lower, 2), f"{where}: lower 95% CI")
            m.add(["iccTimeUpper", r.task], fmt(r.upper, 2), f"{where}: upper 95% CI")
            m.add(["nTime", r.task], int(r.n), f"{where}: number of participants")
    if res.weight_correlations is not None:
        wc = res.weight_correlations
        for r in wc.itertuples():
            where = f"{name[r.task]} focal contrast, signatures of different waves"
            m.add(["rWeightsMin", r.task], fmt(r.r_min, 3), f"{where}: lowest correlation")
            m.add(["rWeightsMax", r.task], fmt(r.r_max, 3), f"{where}: highest correlation")
        where = "focal contrasts of all tasks, signatures of different waves"
        m.add(["rWeightsMin"], fmt(wc["r_min"].min(), 3), f"{where}: lowest correlation")
        m.add(["rWeightsMax"], fmt(wc["r_max"].max(), 3), f"{where}: highest correlation")

    # behavior (focal contrasts, baseline)
    for r in res.behavior.itertuples():
        where = f"{name[r.task]} focal contrast, baseline, {r.measure}"
        m.add(["beta", r.task, r.measure], tex_signed(r.beta, 3), f"{where}: standardized beta")
        m.add(["p", r.task, r.measure], tex_p(r.pvalue), f"{where}: p-value")
    for r in res.ksads.itertuples():
        where = f"{name[r.task]} focal contrast, baseline, {r.outcome}"
        m.add(["or", r.task, r.outcome], fmt(r.odds_ratio, 2), f"{where}: odds ratio")
        m.add(
            ["orCi", r.task, r.outcome],
            f"[{fmt(r.lower, 2)}, {fmt(r.upper, 2)}]",
            f"{where}: 95% CI of the OR",
        )
        m.add(["p", r.task, r.outcome], tex_p(r.pvalue), f"{where}: p-value")
        if not pd.isna(r.p_fdr):
            m.add(["pFdr", r.task, r.outcome], tex_p(r.p_fdr), f"{where}: FDR-corrected p-value")

    # subtypes
    if res.subtypes is not None:
        for r in res.subtypes.itertuples():
            t = r.task_key
            m.add(
                ["nSubtypes", t], int(r.n_subtypes), f"{name[t]}: number of performance subtypes"
            )
            m.add(
                ["rBetween", t],
                tex_signed(r.between_subtype_r, 3),
                f"{name[t]}: between-subtype Spearman r",
            )
            m.add(
                ["pBetween", t],
                tex_p(r.between_subtype_p),
                f"{name[t]}: p-value of the between-subtype r",
            )
            m.add(
                ["rWithin", t],
                tex_signed(r.within_person_r, 3),
                f"{name[t]}: within-person (participant-centered) r, performance vs. signature",
            )
            m.add(
                ["pWithin", t],
                tex_p(r.within_person_p),
                f"{name[t]}: p-value of the within-person r",
            )
            m.add(
                ["dfWithin", t],
                int(r.within_person_df),
                f"{name[t]}: degrees of freedom of the within-person r",
            )

    # complete cases
    if res.complete_cases is not None:
        cc = res.complete_cases
        first = cc["split"].groupby("task").first()
        for t in TASK_ORDER:
            r = first.loc[t]
            where = f"{name[t]} complete cases (focal contrast)"
            m.add(["nComplete", t], int(r.n), f"{where}: participants with data at every wave")
            m.add(["nCompleteFamilies", t], int(r.n_families), f"{where}: families")
            m.add(["nCompleteTrain", t], int(r.n_train), f"{where}: training participants")
            m.add(["nCompleteTest", t], int(r.n_test), f"{where}: test participants")
        for r in cc["auc"].itertuples():
            parts = [r.task, tp_label[r.timepoint]]
            where = f"{name[r.task]} complete cases, {tp_label[r.timepoint]}"
            m.add(["aucComplete", *parts], fmt(r.auc, 3), f"{where}: cross-validated ROC AUC")
            m.add(
                ["aucSdComplete", *parts], fmt(r.auc_sd, 3), f"{where}: SD of ROC AUC across folds"
            )
        for r in cc["icc"].itertuples():
            parts = [r.task, tp_label[r.timepoint]]
            where = f"{name[r.task]} complete cases, {tp_label[r.timepoint]}"
            m.add(["iccComplete", *parts], fmt(r.icc, 2), f"{where}: run 1 vs. run 2 ICC")
            m.add(
                ["iccCiComplete", *parts],
                f"[{fmt(r.lower, 2)}, {fmt(r.upper, 2)}]",
                f"{where}: 95% CI of the ICC",
            )
    return m


def _where(res, r) -> str:
    contrast = res.contrast_names.get(r.contrast, r.contrast)
    return f"{TASK_NAME_MAP[r.task]} {contrast}, {TIMEPOINT_LABELS[r.timepoint]}"


# ---------------------------------------------------------------------------
# results_summary.md
# ---------------------------------------------------------------------------


def _by_timepoint(df: pd.DataFrame, cell, index="contrast") -> pd.DataFrame:
    wide = df.assign(cell=df.apply(cell, axis=1)).pivot(
        index=index, columns="timepoint", values="cell"
    )
    return wide[_tp_columns(wide.columns)].rename(columns=TIMEPOINT_LABELS)


def results_markdown(res: PaperResults, code_version: str = "") -> str:
    name = TASK_NAME_MAP
    cname = res.contrast_names
    out = [
        "# Results Summary",
        "",
        f"Generated by `slurm/produce_results_summary.py` on {date.today():%Y-%m-%d}"
        + (f" from code {code_version}" if code_version else "")
        + ". Regenerate rather than edit. The same numbers are in `reports/supplement/numbers.tex`"
        " as LaTeX macros for the manuscript.",
        "",
        "Focal contrasts: "
        + ", ".join(
            f"{name[t]} {cname.get(FOCAL_CONTRASTS[t], FOCAL_CONTRASTS[t])}" for t in TASK_ORDER
        )
        + ".",
        "",
    ]

    # sample
    out += ["## Sample Sizes", ""]
    s = res.sample.assign(
        cell=lambda d: d.apply(
            lambda r: (
                f"{r.n:,} (age {r.age_mean:.2f} ± {r.age_sd:.2f}; {r.pct_female:.1f}% female)"
            ),
            axis=1,
        )
    )
    wide = s.pivot(index="timepoint", columns="task", values="cell")[TASK_ORDER]
    wide = wide.reindex(_tp_columns(wide.index)).rename(index=TIMEPOINT_LABELS)
    wide.columns = [name[t] for t in TASK_ORDER]
    out += [_md_table(wide.reset_index().rename(columns={"timepoint": "Timepoint"})), ""]
    out += [
        "Unique participants across waves: "
        + ", ".join(f"{name[t]} {res.unique[t]:,}" for t in TASK_ORDER)
        + f"; any task {res.unique['overall']:,}.",
        "",
    ]

    # held-out set
    h = res.held_out
    out += [
        "## Train/Test Split",
        "",
        f"One held-out set for every model: {h['n_test_families']:,} of {h['n_families']:,} "
        f"families ({100 * h['n_test_families'] / h['n_families']:.1f}%) are test families. "
        "Participants (families) in each focal-contrast model:",
        "",
    ]
    sp = res.split.assign(
        cell=lambda d: d.apply(
            lambda r: (
                f"{r.n_train:,} ({r.n_train_families:,}) / {r.n_test:,} ({r.n_test_families:,})"
            ),
            axis=1,
        )
    )
    wide = sp.pivot(index="task", columns="timepoint", values="cell")
    wide = wide[_tp_columns(wide.columns)].rename(columns=TIMEPOINT_LABELS).reindex(TASK_ORDER)
    wide.index = [name[t] for t in wide.index]
    out += ["Train / test:", "", _md_table(wide.rename_axis("Task").reset_index()), ""]

    # AUC
    out += ["## Classifier Performance (cross-validated ROC AUC, mean ± SD over folds)", ""]
    for t in TASK_ORDER:
        sub = res.auc.query("task == @t")
        wide = _by_timepoint(sub, lambda r: f"{r.auc:.3f} ± {r.auc_sd:.3f}")
        wide = _order_by_pooled(wide, sub, "auc").rename(index=cname)
        out += [f"### {name[t]}", "", _md_table(wide.rename_axis("Contrast").reset_index()), ""]
    out += ["Refit model's ROC AUC on the held-out test split (focal contrasts):", ""]
    focal_auc = res.auc[res.auc.apply(lambda r: r.contrast == FOCAL_CONTRASTS[r.task], axis=1)]
    wide = _by_timepoint(focal_auc, lambda r: fmt(r.refit_test_auc, 3), index="task").reindex(
        TASK_ORDER
    )
    wide.index = [name[t] for t in wide.index]
    out += [_md_table(wide.rename_axis("Task").reset_index()), ""]

    # ICC
    out += ["## Neural Signature Run 1 vs. Run 2 ICC (95% CI)", ""]
    for t in TASK_ORDER:
        sub = res.icc.query("task == @t")
        wide = _by_timepoint(sub, lambda r: f"{r.icc:.2f} [{r.lower:.2f}, {r.upper:.2f}]")
        wide = _order_by_pooled(wide, res.auc.query("task == @t"), "auc").rename(index=cname)
        out += [f"### {name[t]}", "", _md_table(wide.rename_axis("Contrast").reset_index()), ""]

    if res.stability is not None:
        out += [
            "## Stability Across Waves (focal contrasts)",
            "",
            "ICC of signature scores across waves, for participants with scores at every wave; "
            "correlation of the signature weights between waves.",
            "",
        ]
        st = res.stability.set_index("task")
        wc = (
            res.weight_correlations.set_index("task")
            if res.weight_correlations is not None
            else None
        )
        rows = []
        for t in TASK_ORDER:
            row = {
                "Task": name[t],
                "n": f"{int(st.loc[t, 'n']):,}",
                "ICC (95% CI)": f"{st.loc[t, 'icc']:.2f} [{st.loc[t, 'lower']:.2f}, {st.loc[t, 'upper']:.2f}]",
            }
            if wc is not None:
                row["Weight r (range)"] = f"{wc.loc[t, 'r_min']:.3f}–{wc.loc[t, 'r_max']:.3f}"
            rows.append(row)
        out += [_md_table(pd.DataFrame(rows)), ""]

    # behavior
    out += [
        "## Behavioral Associations at Baseline (signature score, standardized β)",
        "",
        "Focal contrasts; mixed-effects linear models with site, age and sex as covariates. "
        "*p < .05, **p < .01, ***p < .001 (uncorrected).",
        "",
    ]
    for grouping, sub in res.behavior.groupby("grouping", sort=False):
        wide = sub.assign(
            cell=sub.apply(lambda r: f"{r.beta:+.3f}{stars(r.pvalue)}", axis=1)
        ).pivot(index="measure", columns="task", values="cell")
        wide = wide[[t for t in TASK_ORDER if t in wide.columns]]
        wide.columns = [name[t] for t in wide.columns]
        out += [f"### {grouping}", "", _md_table(wide.rename_axis("Measure").reset_index()), ""]

    # KSADS
    out += ["## KSADS Anhedonia: Logistic Regression (OR, 95% CI)", ""]
    k = pd.DataFrame(
        {
            "Task": res.ksads["task"].map(name),
            "Outcome": res.ksads["outcome"],
            "OR (95% CI)": res.ksads.apply(
                lambda r: f"{r.odds_ratio:.2f} ({r.lower:.2f}–{r.upper:.2f})", axis=1
            ),
            "p": res.ksads["pvalue"].map(fmt_p),
            "p (FDR)": res.ksads["p_fdr"].map(fmt_p),
        }
    )
    out += [_md_table(k), ""]

    # subtypes
    if res.subtypes is not None:
        out += ["## Task-Performance Subtypes vs. Signature Scores", ""]
        st = res.subtypes
        out += [
            _md_table(
                pd.DataFrame(
                    {
                        "Task": st["task"],
                        "Phenotype": st["phenotype"],
                        "Subtypes": st["n_subtypes"],
                        "Between-subtype r": st["between_subtype_r"].map(lambda x: fmt(x, 3)),
                        "p": st["between_subtype_p"].map(fmt_p),
                        "Within-person r": st["within_person_r"].map(lambda x: fmt(x, 3)),
                        "p (within)": st["within_person_p"].map(fmt_p),
                    }
                )
            ),
            "",
            "Sign-adjusted so that higher means better performance with a higher signature score. "
            "Between-subtype r: Spearman correlation of subtype-by-wave means. Within-person r: "
            "repeated-measures correlation, each participant's scores centered on their own "
            "mean across waves.",
            "",
        ]

    # complete cases
    if res.complete_cases is not None:
        cc = res.complete_cases
        out += [
            "## Complete-Case Sensitivity Analysis",
            "",
            "Separate models fit only on participants with data at every wave (focal contrasts), "
            "with the same held-out families.",
            "",
        ]
        first = cc["split"].groupby("task").first().reindex(TASK_ORDER)
        out += [
            _md_table(
                pd.DataFrame(
                    {
                        "Task": [name[t] for t in TASK_ORDER],
                        "Participants": [f"{v:,}" for v in first["n"]],
                        "Families": [f"{v:,}" for v in first["n_families"]],
                        "Train": [f"{v:,}" for v in first["n_train"]],
                        "Test": [f"{v:,}" for v in first["n_test"]],
                    }
                )
            ),
            "",
            "ROC AUC (mean ± SD over folds), complete cases vs. full sample:",
            "",
        ]
        full_auc = res.auc[res.auc.apply(lambda r: r.contrast == FOCAL_CONTRASTS[r.task], axis=1)]
        out += [_compare(cc["auc"], full_auc, lambda r: f"{r.auc:.3f} ± {r.auc_sd:.3f}"), ""]
        out += ["Run 1 vs. run 2 ICC (95% CI), complete cases vs. full sample:", ""]
        full_icc = res.icc[res.icc.apply(lambda r: r.contrast == FOCAL_CONTRASTS[r.task], axis=1)]
        out += [
            _compare(cc["icc"], full_icc, lambda r: f"{r.icc:.2f} [{r.lower:.2f}, {r.upper:.2f}]"),
            "",
        ]

    return "\n".join(out)


def _order_by_pooled(wide: pd.DataFrame, auc: pd.DataFrame, col: str) -> pd.DataFrame:
    """Rows in descending pooled AUC, as in Tables 2 and 3."""
    pooled = (
        auc.query("timepoint == 'pooled'").set_index("contrast")[col].sort_values(ascending=False)
    )
    order = [c for c in pooled.index if c in wide.index] + [
        c for c in wide.index if c not in pooled.index
    ]
    return wide.reindex(order)


def _compare(cc: pd.DataFrame, full: pd.DataFrame, cell) -> str:
    rows = []
    both = pd.concat([cc.assign(sample="Complete cases"), full.assign(sample="Full sample")])
    both = both[both["timepoint"].isin(cc["timepoint"].unique())]
    for t in TASK_ORDER:
        for label in ["Complete cases", "Full sample"]:
            sub = both.query("task == @t and sample == @label")
            if sub.empty:
                continue
            row = {"Task": TASK_NAME_MAP[t], "Sample": label}
            for r in sub.itertuples():
                row[TIMEPOINT_LABELS[r.timepoint]] = cell(r)
            rows.append(row)
    df = pd.DataFrame(rows)
    cols = ["Task", "Sample"] + [TIMEPOINT_LABELS[tp] for tp in _tp_columns(both["timepoint"])]
    return _md_table(df.reindex(columns=cols).fillna(""))
