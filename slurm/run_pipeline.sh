#!/bin/bash
#
# run_pipeline.sh — Full brain_signature analysis pipeline driver
#
# Submits all SLURM jobs in dependency order:
#   1. Data loading
#   2a. Neural signature models (standard, per-timepoint)
#   2b. Neural signature models (pooled)
#   3a. Behavioral association models (standard)     — depends on 2a
#   3b. Behavioral association models (pooled)       — depends on 2b
#   4.  Longitudinal models                          — depends on 2a
#   5.  Plots                                        — depends on 3a, 3b, 4
#
# Stages 2a and 2b run independently. Within each stage, tasks run in parallel.
# Toggle RUN_* flags below to enable/disable each stage.
#
# Usage:
#   bash run_pipeline.sh                        # dry-run (prints job IDs, no submission)
#   bash run_pipeline.sh --submit               # actually submit jobs
#   bash run_pipeline.sh --submit --no-deps     # submit stages 3a/3b/4/5 without waiting on 1/2
#
# ─────────────────────────────────────────────────────────────────────────────

set -eo pipefail

source "${HOME}/.bashrc" || true

# ── Submission toggle ─────────────────────────────────────────────────────────
DRY_RUN=true
SKIP_DEPS=false
for arg in "$@"; do
    case "$arg" in
        --submit)        DRY_RUN=false ;;
        --no-deps)       SKIP_DEPS=true ;;
    esac
done

# ── Stage toggles ─────────────────────────────────────────────────────────────
RUN_DATA=false
RUN_NEURALSIG_STANDARD=false   # per-timepoint models (required for longitudinal)
RUN_NEURALSIG_POOLED=false      # pooled-timepoint models (required for pooled behavioral)
RUN_BEHAVIORAL_STANDARD=false  # depends on RUN_NEURALSIG_STANDARD
RUN_BEHAVIORAL_POOLED=true     # depends on RUN_NEURALSIG_POOLED
RUN_LONGITUDINAL=true         # depends on RUN_NEURALSIG_STANDARD
RUN_PLOTS=true

# ── Task lists ────────────────────────────────────────────────────────────────
# NEURALSIG_STANDARD_TASKS=(mid sst nback)
NEURALSIG_STANDARD_TASKS=(mid)
NEURALSIG_POOLED_TASKS=(sst)
BEHAVIORAL_STANDARD_TASKS=(mid sst nback)
BEHAVIORAL_POOLED_TASKS=(sst nback mid)
LONGITUDINAL_TASKS=(mid sst nback)

# ── Resource configs (time mem cpus) ─────────────────────────────────────────
declare -A NSIG_STD_TIME=( [mid]="20:00:00" [sst]="6:00:00"  [nback]="3:00:00"  )
declare -A NSIG_STD_MEM=(  [mid]="32G"       [sst]="32G"      [nback]="16G"      )
declare -A NSIG_STD_CPUS=( [mid]="16"        [sst]="16"       [nback]="8"        )

declare -A NSIG_POOL_TIME=( [mid]="6:00:00" [sst]="6:00:00"  [nback]="3:00:00"  )
declare -A NSIG_POOL_MEM=(  [mid]="64G"      [sst]="64G"      [nback]="32G"      )
declare -A NSIG_POOL_CPUS=( [mid]="16"       [sst]="16"       [nback]="8"        )

declare -A BEH_STD_TIME=(  [mid]="00:30:00"  [sst]="00:30:00" [nback]="00:30:00" )
declare -A BEH_STD_MEM=(   [mid]="32G"       [sst]="32G"      [nback]="32G"      )
declare -A BEH_STD_CPUS=(  [mid]="8"         [sst]="8"        [nback]="8"        )

declare -A BEH_POOL_TIME=( [mid]="00:30:00"  [sst]="00:30:00" [nback]="00:30:00" )
declare -A BEH_POOL_MEM=(  [mid]="32G"       [sst]="32G"      [nback]="32G"      )
declare -A BEH_POOL_CPUS=( [mid]="8"         [sst]="8"        [nback]="8"        )

declare -A LONG_TIME=(     [mid]="1:00:00"   [sst]="1:00:00"  [nback]="1:00:00"  )
declare -A LONG_MEM=(      [mid]="32G"       [sst]="32G"      [nback]="32G"      )
declare -A LONG_CPUS=(     [mid]="8"         [sst]="8"        [nback]="8"        )

# ── Helpers ───────────────────────────────────────────────────────────────────
submit() {
    # submit <sbatch-args...>
    # Returns job ID, or a placeholder in dry-run mode.
    if $DRY_RUN; then
        echo "DRY_RUN_$$_${RANDOM}"
    else
        sbatch "$@" | awk '{print $NF}'
    fi
}

dependency_flag() {
    # dependency_flag <job_id> [<job_id> ...]
    # Outputs "--dependency=afterok:ID:ID:..." if any IDs given.
    local ids=("$@")
    if [[ ${#ids[@]} -eq 0 ]]; then
        echo ""
    else
        local joined
        joined=$(IFS=":"; echo "${ids[*]}")
        echo "--dependency=afterok:${joined}"
    fi
}

log() { echo "[pipeline] $*"; }

# ── Stage 1: Data loading ─────────────────────────────────────────────────────
DATA_JOB_ID=""
if $RUN_DATA; then
    log "Submitting: data loading"
    DATA_JOB_ID=$(submit \
        --job-name="nsig_data" \
        --partition=short \
        --time="00:30:00" \
        --mem="64G" \
        --cpus-per-task=2 \
        --output="logs/data_%j.out" \
        --error="logs/data_%j.err" \
        --mail-type=ALL \
        --wrap="cd ../brain_signature && uv run python data.py"
    )
    log "  data → job $DATA_JOB_ID"
fi

DATA_DEP=$(dependency_flag ${DATA_JOB_ID:+$DATA_JOB_ID})

# ── Stage 2a: Neural signature models (standard) ─────────────────────────────
declare -A NSIG_STD_JOB_IDS=()
if $RUN_NEURALSIG_STANDARD; then
    for task in "${NEURALSIG_STANDARD_TASKS[@]}"; do
        log "Submitting: neuralsig standard $task"
        jid=$(submit \
            $DATA_DEP \
            --job-name="neuralsig_${task}" \
            --time="${NSIG_STD_TIME[$task]}" \
            --mem="${NSIG_STD_MEM[$task]}" \
            --cpus-per-task="${NSIG_STD_CPUS[$task]}" \
            --output="logs/neuralsig_${task}_%j.out" \
            --error="logs/neuralsig_${task}_%j.err" \
            --mail-type=ALL \
            --wrap="uv run python fit_neuralsig.py --n_cores=${NSIG_STD_CPUS[$task]} $task"
        )
        NSIG_STD_JOB_IDS[$task]=$jid
        log "  neuralsig standard $task → job $jid"
    done
fi

# ── Stage 2b: Neural signature models (pooled) ───────────────────────────────
declare -A NSIG_POOL_JOB_IDS=()
if $RUN_NEURALSIG_POOLED; then
    for task in "${NEURALSIG_POOLED_TASKS[@]}"; do
        log "Submitting: neuralsig pooled $task"
        jid=$(submit \
            $DATA_DEP \
            --job-name="neuralsig_pooled_${task}" \
            --time="${NSIG_POOL_TIME[$task]}" \
            --mem="${NSIG_POOL_MEM[$task]}" \
            --cpus-per-task="${NSIG_POOL_CPUS[$task]}" \
            --output="logs/neuralsig_pooled_${task}_%j.out" \
            --error="logs/neuralsig_pooled_${task}_%j.err" \
            --mail-type=ALL \
            --wrap="uv run python fit_neuralsig.py --n_cores=${NSIG_POOL_CPUS[$task]} --pool_timepoints $task"
        )
        NSIG_POOL_JOB_IDS[$task]=$jid
        log "  neuralsig pooled $task → job $jid"
    done
fi

# ── Stage 3a: Behavioral models (standard) ───────────────────────────────────
declare -A BEH_STD_JOB_IDS=()
if $RUN_BEHAVIORAL_STANDARD; then
    for task in "${BEHAVIORAL_STANDARD_TASKS[@]}"; do
        $SKIP_DEPS && dep="" || dep=$(dependency_flag ${NSIG_STD_JOB_IDS[$task]:+${NSIG_STD_JOB_IDS[$task]}})
        log "Submitting: behavioral standard $task"
        jid=$(submit \
            $dep \
            --job-name="nsbeh_${task}" \
            --time="${BEH_STD_TIME[$task]}" \
            --mem="${BEH_STD_MEM[$task]}" \
            --cpus-per-task="${BEH_STD_CPUS[$task]}" \
            --output="logs/nsigbehavior_${task}_%j.out" \
            --error="logs/nsigbehavior_${task}_%j.err" \
            --mail-type=ALL \
            --wrap="uv run python fit_behavioral.py --n_cores=${BEH_STD_CPUS[$task]} $task"
        )
        BEH_STD_JOB_IDS[$task]=$jid
        log "  behavioral standard $task → job $jid"
    done
fi

# ── Stage 3b: Behavioral models (pooled) ─────────────────────────────────────
declare -A BEH_POOL_JOB_IDS=()
if $RUN_BEHAVIORAL_POOLED; then
    for task in "${BEHAVIORAL_POOLED_TASKS[@]}"; do
        $SKIP_DEPS && dep="" || dep=$(dependency_flag ${NSIG_POOL_JOB_IDS[$task]:+${NSIG_POOL_JOB_IDS[$task]}})
        log "Submitting: behavioral pooled $task"
        jid=$(submit \
            $dep \
            --job-name="nsbeh_pooled_${task}" \
            --time="${BEH_POOL_TIME[$task]}" \
            --mem="${BEH_POOL_MEM[$task]}" \
            --cpus-per-task="${BEH_POOL_CPUS[$task]}" \
            --output="logs/nsigbehavior_pooled_${task}_%j.out" \
            --error="logs/nsigbehavior_pooled_${task}_%j.err" \
            --mail-type=ALL \
            --wrap="uv run python fit_behavioral.py --n_cores=${BEH_POOL_CPUS[$task]} --pool_timepoints $task"
        )
        BEH_POOL_JOB_IDS[$task]=$jid
        log "  behavioral pooled $task → job $jid"
    done
fi

# ── Stage 4: Longitudinal models ─────────────────────────────────────────────
declare -A LONG_JOB_IDS=()
if $RUN_LONGITUDINAL; then
    for task in "${LONGITUDINAL_TASKS[@]}"; do
        $SKIP_DEPS && dep="" || dep=$(dependency_flag ${NSIG_STD_JOB_IDS[$task]:+${NSIG_STD_JOB_IDS[$task]}})
        log "Submitting: longitudinal $task"
        jid=$(submit \
            $dep \
            --job-name="nslong_${task}" \
            --time="${LONG_TIME[$task]}" \
            --mem="${LONG_MEM[$task]}" \
            --cpus-per-task="${LONG_CPUS[$task]}" \
            --output="logs/nsiglong_${task}_%j.out" \
            --error="logs/nsiglong_${task}_%j.err" \
            --mail-type=ALL \
            --wrap="uv run python fit_longitudinal.py $task"
        )
        LONG_JOB_IDS[$task]=$jid
        log "  longitudinal $task → job $jid"
    done
fi

# ── Stage 5: Plots ────────────────────────────────────────────────────────────
if $RUN_PLOTS; then
    # Collect all upstream job IDs as plot dependencies
    plot_deps=()
    if ! $SKIP_DEPS; then
        for jid in "${BEH_STD_JOB_IDS[@]}"  ; do plot_deps+=("$jid"); done
        for jid in "${BEH_POOL_JOB_IDS[@]}" ; do plot_deps+=("$jid"); done
        for jid in "${LONG_JOB_IDS[@]}"     ; do plot_deps+=("$jid"); done
        # If no upstream jobs were submitted, plots still depend on any neuralsig jobs
        if [[ ${#plot_deps[@]} -eq 0 ]]; then
            for jid in "${NSIG_STD_JOB_IDS[@]}"  ; do plot_deps+=("$jid"); done
            for jid in "${NSIG_POOL_JOB_IDS[@]}" ; do plot_deps+=("$jid"); done
        fi
    fi

    dep=$(dependency_flag "${plot_deps[@]}")
    log "Submitting: plots"
    plot_jid=$(submit \
        $dep \
        --job-name="nsig_plots" \
        --time="3:00:00" \
        --mem="64G" \
        --cpus-per-task=2 \
        --output="logs/nsigplot_%j.out" \
        --error="logs/nsigplot_%j.err" \
        --mail-type=ALL \
        --wrap="uv run python produce_plots.py"
    )
    log "  plots → job $plot_jid"
fi

if $DRY_RUN; then
    log ""
    log "Dry run complete. Pass --submit to actually submit jobs."
fi
