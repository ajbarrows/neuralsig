#!/bin/bash
#
# run_pipeline.sh — Full brain_signature analysis pipeline driver
#
# Submits every stage as SLURM jobs, each waiting only on the jobs whose outputs it reads:
#
#   1   data          tabulated data + family IDs (needed by every fit) (no deps)
#   2a  nsig          per-timepoint neural signature models         ← 1
#   2b  nsig_pooled   pooled-timepoint models                       ← 1
#   2c  nsig_cc       complete-case models                          ← 1
#   2d  sensitivity   sample-size sensitivity fits (training split) ← 1
#   3a  behavioral    behavioral associations                       ← 1 2a[task]
#   3b  beh_pooled    pooled behavioral associations                ← 1 2b[task]
#   4   longitudinal  longitudinal models                           ← 2a[task]
#   5   concordance   performance vs. signature-score models        ← 1 2a[task]
#   6   joint         joint model                                   ← 4[task]
#   7   plots         per-task figures (incl. sensitivity curve)    ← 2a 2b 2d 3a 3b 4 [task]
#   8   cc_plots      complete-case figures                         ← 2c (all tasks)
#   9   paper         manuscript figures + tables                   ← 2a 2b 3a 5 (all), after 7
#   10  supplement    supplement tables as .tex (reports/supplement) ← 9
#   11  scoring_checks out-of-fold vs. refit scoring diagnostics    ← 2a 2b (all), after 9
#   12  summary       results_summary.md + numbers.tex (manuscript)  ← 2c 3a 5 (all), 9
#   13  reversals     exploratory maps of backward-scoring groups    ← 2a (all); off unless
#                     selected (--only=reversals or RUN_REVERSALS=true); baseline only
#   14  activation_similarity  exploratory: signature vs. average activation, spin tests
#                     ← 2a (all); off unless selected (--only=activation_similarity or
#                     RUN_ACTIVATION_SIMILARITY=true); figures in reports/figures/exploratory/
#
# Paper figures start only after the plot jobs end (success or not): produce_paper_figures.py
# computes the pooled ICCs and re-saves the pooled pickles that the plot jobs read.
#
# A failed job cancels everything downstream of it (--kill-on-invalid-dep).
#
# Usage:
#   bash run_pipeline.sh                              # dry run: print what would be submitted
#   bash run_pipeline.sh --submit                     # submit every stage, all tasks
#   bash run_pipeline.sh --submit --only=plots,paper  # just these stages (names above)
#   bash run_pipeline.sh --submit --only=nsig_pooled --tasks=mid
#   bash run_pipeline.sh --submit --only=plots --no-brain-maps
#   bash run_pipeline.sh --submit --reuse-cv          # signature stages reuse saved CV fits
#   bash run_pipeline.sh --submit --no-deps           # submit without dependencies
#
# Stages not selected are simply not waited on, so e.g. --only=plots re-runs the plots
# against the existing models. Stage toggles can also be set from the environment
# (RUN_DATA=false ...).
# ─────────────────────────────────────────────────────────────────────────────

set -eo pipefail

source "${HOME}/.bashrc" || true
cd "$(dirname "$0")"

# ── Submission toggle ─────────────────────────────────────────────────────────
DRY_RUN=true
SKIP_DEPS=false
ONLY=""
TASK_LIST=""
BRAIN_MAPS=true
REUSE_CV=false
for arg in "$@"; do
    case "$arg" in
        --submit)        DRY_RUN=false ;;
        --no-deps)       SKIP_DEPS=true ;;
        --only=*)        ONLY=${arg#--only=} ;;
        --tasks=*)       TASK_LIST=${arg#--tasks=} ;;
        --no-brain-maps) BRAIN_MAPS=false ;;
        --reuse-cv)      REUSE_CV=true ;;
        *) echo "unknown argument: $arg" >&2; exit 1 ;;
    esac
done

# ── Stage toggles (override from the environment, e.g. RUN_DATA=false bash run_pipeline.sh) ──
RUN_DATA=${RUN_DATA:-true}
RUN_NSIG=${RUN_NSIG:-true}
RUN_NSIG_POOLED=${RUN_NSIG_POOLED:-true}
RUN_NSIG_CC=${RUN_NSIG_CC:-true}
RUN_SENSITIVITY=${RUN_SENSITIVITY:-true}
RUN_BEHAVIORAL=${RUN_BEHAVIORAL:-true}
RUN_BEHAVIORAL_POOLED=${RUN_BEHAVIORAL_POOLED:-true}
RUN_LONGITUDINAL=${RUN_LONGITUDINAL:-true}
RUN_CONCORDANCE=${RUN_CONCORDANCE:-true}
RUN_JOINT=${RUN_JOINT:-true}
RUN_PLOTS=${RUN_PLOTS:-true}
RUN_CC_PLOTS=${RUN_CC_PLOTS:-true}
RUN_PAPER=${RUN_PAPER:-true}
RUN_SUPPLEMENT=${RUN_SUPPLEMENT:-true}
RUN_SCORING_CHECKS=${RUN_SCORING_CHECKS:-true}
RUN_SUMMARY=${RUN_SUMMARY:-true}
RUN_REVERSALS=${RUN_REVERSALS:-false}
RUN_ACTIVATION_SIMILARITY=${RUN_ACTIVATION_SIMILARITY:-false}

# --reuse-cv: signature stages reuse the saved CV fits (fit_neuralsig.py --from_saved)
FROM_SAVED=""
$REUSE_CV && FROM_SAVED=" --from_saved"

# --only=stage,stage: run just those stages (names as in the header table)
if [[ -n $ONLY ]]; then
    declare -A STAGE_VAR=(
        [data]=RUN_DATA [nsig]=RUN_NSIG [nsig_pooled]=RUN_NSIG_POOLED [nsig_cc]=RUN_NSIG_CC
        [sensitivity]=RUN_SENSITIVITY [behavioral]=RUN_BEHAVIORAL
        [beh_pooled]=RUN_BEHAVIORAL_POOLED [longitudinal]=RUN_LONGITUDINAL
        [concordance]=RUN_CONCORDANCE [joint]=RUN_JOINT [plots]=RUN_PLOTS [cc_plots]=RUN_CC_PLOTS
        [paper]=RUN_PAPER [supplement]=RUN_SUPPLEMENT [scoring_checks]=RUN_SCORING_CHECKS
        [summary]=RUN_SUMMARY [reversals]=RUN_REVERSALS
        [activation_similarity]=RUN_ACTIVATION_SIMILARITY
    )
    for var in "${STAGE_VAR[@]}"; do printf -v "$var" false; done
    IFS=, read -ra selected <<< "$ONLY"
    for stage in "${selected[@]}"; do
        [[ -n ${STAGE_VAR[$stage]:-} ]] || { echo "unknown stage: $stage (one of: ${!STAGE_VAR[*]})" >&2; exit 1; }
        printf -v "${STAGE_VAR[$stage]}" true
    done
fi

TASKS=(mid sst nback)
if [[ -n $TASK_LIST ]]; then
    IFS=, read -ra TASKS <<< "$TASK_LIST"
    for t in "${TASKS[@]}"; do
        [[ $t =~ ^(mid|sst|nback)$ ]] || { echo "unknown task: $t" >&2; exit 1; }
    done
fi

# Brain maps run Connectome Workbench inside containers/workbench.sif (see brain_plots.py)
WB_MODULES="module load apptainer hcp-workbench"

# FAIL keeps the inbox manageable across ~35 jobs; use ALL to hear about every job.
MAIL_TYPE="FAIL"

# ── Resources: "time mem cpus" per task (from past runs, with headroom) ──────
declare -A R_NSIG=(        [mid]="20:00:00 32G 16" [sst]="6:00:00 32G 16"  [nback]="3:00:00 16G 8" )
declare -A R_NSIG_POOLED=( [mid]="24:00:00 64G 16" [sst]="6:00:00 64G 16"  [nback]="3:00:00 32G 8" )
declare -A R_NSIG_CC=(     [mid]="15:00:00 32G 16" [sst]="3:00:00 32G 16"  [nback]="2:00:00 16G 8" )
declare -A R_SENS=(        [mid]="4:00:00 16G 8"   [sst]="2:00:00 8G 4"    [nback]="2:00:00 8G 4"  )
declare -A R_BEH=(         [mid]="1:00:00 32G 8"   [sst]="1:00:00 32G 8"   [nback]="1:00:00 32G 8" )
declare -A R_LONG=(        [mid]="1:00:00 32G 8"   [sst]="1:00:00 32G 8"   [nback]="1:00:00 32G 8" )
declare -A R_CONCORD=(     [mid]="1:00:00 32G 2"   [sst]="1:00:00 32G 2"   [nback]="1:00:00 32G 2" )
declare -A R_JOINT=(       [mid]="1:00:00 16G 3"   [sst]="0:30:00 16G 3"   [nback]="0:30:00 16G 3" )
declare -A R_PLOTS=(       [mid]="2:00:00 64G 4"   [sst]="1:00:00 32G 4"   [nback]="1:00:00 32G 4" )

# ── Helpers ───────────────────────────────────────────────────────────────────
log() { echo "[pipeline] $*"; }

# deps <afterok ids...> [-- <afterany ids...>]  → sbatch dependency flags, or nothing
deps() {
    $SKIP_DEPS && return 0
    local ok=() any=() target=ok
    for id in "$@"; do
        if [[ $id == "--" ]]; then target=any; continue; fi
        [[ -z $id ]] && continue
        if [[ $target == ok ]]; then ok+=("$id"); else any+=("$id"); fi
    done
    local parts=()
    ((${#ok[@]})) && parts+=("afterok:$(IFS=:; echo "${ok[*]}")")
    ((${#any[@]})) && parts+=("afterany:$(IFS=:; echo "${any[*]}")")
    ((${#parts[@]})) || return 0
    echo "--dependency=$(IFS=,; echo "${parts[*]}") --kill-on-invalid-dep=yes"
}

# submit <name> <"time mem cpus"> <dependency flags> <command> [extra sbatch args...]
submit() {
    local name=$1 res=$2 dep=$3 cmd=$4
    shift 4
    local time mem cpus
    read -r time mem cpus <<< "$res"
    local args=(--job-name="$name" --time="$time" --mem="$mem" --cpus-per-task="$cpus"
                --output="logs/${name}_%j.out" --error="logs/${name}_%j.err"
                --mail-type="$MAIL_TYPE" "$@")
    # shellcheck disable=SC2206
    [[ -n $dep ]] && args+=($dep)
    if $DRY_RUN; then
        local jid="dry${RANDOM}"
        log "  $name → $jid  [$time $mem ${cpus}cpu] ${dep:-(no deps)}" >&2
        log "      \$ $cmd" >&2
        echo "$jid"
    else
        local jid
        jid=$(sbatch --parsable "${args[@]}" --wrap="$cmd")
        log "  $name → $jid ${dep:+($dep)}" >&2
        echo "$jid"
    fi
}

mkdir -p logs
declare -A NSIG NSIG_POOLED NSIG_CC SENS BEH BEH_POOLED LONG CONCORD JOINT PLOTS

# ── 1: data ───────────────────────────────────────────────────────────────────
DATA=""
if $RUN_DATA; then
    log "data"
    DATA=$(submit nsig_data "0:30:00 64G 2" "" \
        "cd ../brain_signature && uv run python data.py" --partition=short)
fi

# ── 2: neural signature fits ──────────────────────────────────────────────────
for t in "${TASKS[@]}"; do
    log "neural signatures: $t"
    if $RUN_NSIG; then
        cpus=$(awk '{print $3}' <<< "${R_NSIG[$t]}")
        NSIG[$t]=$(submit "neuralsig_$t" "${R_NSIG[$t]}" "$(deps "$DATA")" \
            "uv run python fit_neuralsig.py --n_cores=$cpus$FROM_SAVED $t")
    fi
    if $RUN_NSIG_POOLED; then
        cpus=$(awk '{print $3}' <<< "${R_NSIG_POOLED[$t]}")
        NSIG_POOLED[$t]=$(submit "neuralsig_pooled_$t" "${R_NSIG_POOLED[$t]}" "$(deps "$DATA")" \
            "uv run python fit_neuralsig.py --n_cores=$cpus$FROM_SAVED --pool_timepoints $t")
    fi
    if $RUN_NSIG_CC; then
        cpus=$(awk '{print $3}' <<< "${R_NSIG_CC[$t]}")
        NSIG_CC[$t]=$(submit "neuralsig_cc_$t" "${R_NSIG_CC[$t]}" "$(deps "$DATA")" \
            "uv run python fit_neuralsig.py --n_cores=$cpus$FROM_SAVED --complete_cases $t")
    fi
    if $RUN_SENSITIVITY; then
        cpus=$(awk '{print $3}' <<< "${R_SENS[$t]}")
        SENS[$t]=$(submit "neuralsig_sensitivity_$t" "${R_SENS[$t]}" "$(deps "$DATA")" \
            "uv run python fit_neuralsig_sensitivity.py --n_cores=$cpus $t")
    fi
done

# ── 3–6: downstream models ────────────────────────────────────────────────────
for t in "${TASKS[@]}"; do
    log "downstream models: $t"
    if $RUN_BEHAVIORAL; then
        cpus=$(awk '{print $3}' <<< "${R_BEH[$t]}")
        BEH[$t]=$(submit "nsigbehavior_$t" "${R_BEH[$t]}" "$(deps "$DATA" "${NSIG[$t]}")" \
            "uv run python fit_behavioral.py --n_cores=$cpus $t")
    fi
    if $RUN_BEHAVIORAL_POOLED; then
        cpus=$(awk '{print $3}' <<< "${R_BEH[$t]}")
        BEH_POOLED[$t]=$(submit "nsigbehavior_pooled_$t" "${R_BEH[$t]}" \
            "$(deps "$DATA" "${NSIG_POOLED[$t]}")" \
            "uv run python fit_behavioral.py --n_cores=$cpus --pool_timepoints $t")
    fi
    if $RUN_LONGITUDINAL; then
        LONG[$t]=$(submit "nsiglong_$t" "${R_LONG[$t]}" "$(deps "${NSIG[$t]}")" \
            "uv run python fit_longitudinal.py $t")
    fi
    if $RUN_CONCORDANCE; then
        CONCORD[$t]=$(submit "concordance_$t" "${R_CONCORD[$t]}" "$(deps "$DATA" "${NSIG[$t]}")" \
            "uv run python fit_concordance.py $t")
    fi
    if $RUN_JOINT; then
        cpus=$(awk '{print $3}' <<< "${R_JOINT[$t]}")
        JOINT[$t]=$(submit "joint_$t" "${R_JOINT[$t]}" "$(deps "${LONG[$t]}")" \
            "uv run python fit_joint_model.py --n_cores=$cpus $t")
    fi
done

# ── 7: per-task plots ─────────────────────────────────────────────────────────
if $RUN_PLOTS; then
    if $BRAIN_MAPS; then
        PLOT_CMD="bash -lc '$WB_MODULES && uv run python produce_plots.py"
        PLOT_END="'"
    else
        PLOT_CMD="uv run python produce_plots.py --no-brain-maps"
        PLOT_END=""
    fi
    for t in "${TASKS[@]}"; do
        log "plots: $t"
        PLOTS[$t]=$(submit "nsigplot_$t" "${R_PLOTS[$t]}" \
            "$(deps "${NSIG[$t]}" "${NSIG_POOLED[$t]}" "${SENS[$t]}" \
                    "${BEH[$t]}" "${BEH_POOLED[$t]}" "${LONG[$t]}")" \
            "$PLOT_CMD $t$PLOT_END" --partition=short)
    done
fi

# ── 8: complete-case plots ────────────────────────────────────────────────────
if $RUN_CC_PLOTS; then
    log "complete-case plots"
    submit plot_complete_cases "2:00:00 64G 4" "$(deps "${NSIG_CC[@]}")" \
        "uv run python produce_complete_case_plots.py" > /dev/null
fi

# ── 9–10: paper figures and supplement ────────────────────────────────────────
PAPER=""
if $RUN_PAPER; then
    log "paper figures"
    PAPER=$(submit paper_figures "1:00:00 128G 4" \
        "$(deps "${NSIG[@]}" "${NSIG_POOLED[@]}" "${BEH[@]}" "${CONCORD[@]}" -- "${PLOTS[@]}")" \
        "bash -lc '$WB_MODULES && uv run python produce_paper_figures.py'")
fi
if $RUN_SUPPLEMENT; then
    log "supplement"
    submit ns_supplement "0:30:00 64G 2" "$(deps "$PAPER")" \
        "uv run python produce_supplement_tables.py" --partition=short > /dev/null
fi

# ── 11: scoring diagnostics (reads pooled pickles, so after paper figures re-save them) ──
if $RUN_SCORING_CHECKS; then
    log "scoring checks"
    submit scoring_checks "1:00:00 64G 2" "$(deps "${NSIG[@]}" "${NSIG_POOLED[@]}" -- "$PAPER")" \
        "uv run python check_scoring.py" --partition=short > /dev/null
fi

# ── 12: results summary and the manuscript's numbers ──────────────────────────
if $RUN_SUMMARY; then
    log "results summary"
    submit results_summary "0:30:00 64G 2" \
        "$(deps "$PAPER" "${NSIG_CC[@]}" "${BEH[@]}" "${CONCORD[@]}")" \
        "uv run python produce_results_summary.py" --partition=short > /dev/null
fi

# ── 13: exploratory reversal-group maps (opt-in) ──────────────────────────────
if $RUN_REVERSALS; then
    log "reversal groups"
    if $BRAIN_MAPS; then
        REV_CMD="bash -lc '$WB_MODULES && uv run python explore_reversals.py --tasks ${TASKS[*]}'"
    else
        REV_CMD="uv run python explore_reversals.py --tasks ${TASKS[*]} --no-brain-maps"
    fi
    submit reversals "4:00:00 64G 4" "$(deps "${NSIG[@]}")" "$REV_CMD" > /dev/null
fi

# ── 14: exploratory signature vs. average activation, spin tests (opt-in; all tasks) ──
if $RUN_ACTIVATION_SIMILARITY; then
    log "activation similarity"
    submit activation_similarity "1:00:00 64G 2" "$(deps "${NSIG[@]}")" \
        "uv run python fit_activation_similarity.py && uv run python produce_activation_similarity_figures.py" \
        --partition=short > /dev/null
fi

if $DRY_RUN; then
    log ""
    log "Dry run complete. Pass --submit to actually submit jobs."
fi
