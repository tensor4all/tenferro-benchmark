#!/usr/bin/env bash
# Wait for the cells of an evo2 run and report one line per cell.
#
# Reads the manifest `submit_cells.sh` wrote (cell -> job id, partition, time
# limit, budget) and polls `sacct` until every cell is in a terminal state:
#
#   COMPLETED                      success
#   FAILED TIMEOUT CANCELLED ...   failure (non-zero exit, and the reason is
#   OUT_OF_MEMORY NODE_FAIL        in the state column)
#   PENDING RUNNING ...            not terminal yet; keep polling
#
# It prints the per-cell lines in manifest order on stdout (so a re-run prints
# the same table again) and progress on stderr, and exits 1 when any cell did
# not complete, 2 when it cannot read a manifest or `sacct`. `--once` polls a
# single time instead of waiting, `--timeout` bounds the wait, and a pending job
# that disappears from `sacct` (or never shows up) fails after
# EVO2_WAIT_MAX_MISSES consecutive polls instead of hanging forever.
#
# Usage:
#   scripts/evo2/wait_cells.sh [--interval SECONDS] [--timeout SECONDS] [--once]
#                              [--manifest FILE] [RUN_DIR]
#
#   RUN_DIR            a run dir from submit_cells.sh (default: the manifest
#                      $RUN_DIR/manifest.tsv)
#   --manifest FILE    read this manifest instead
#   --interval SEC     seconds between polls (default: $EVO2_WAIT_INTERVAL, 60)
#   --timeout SEC      give up after this long and fail (default: no limit)
#   --once             poll once, report, and exit
#
# Environment:
#   EVO2_SACCT              sacct executable/command (default: sacct)
#   EVO2_SSH                ssh target of the cluster (e.g. evo2); when set,
#                           sacct runs as `ssh $EVO2_SSH sacct`, so the wait
#                           loop stays on the submitting host
#   EVO2_WAIT_INTERVAL      seconds between polls (default: 60)
#   EVO2_WAIT_MAX_MISSES    consecutive polls with no sacct row before a
#                           pending job is treated as lost (default: 3)
set -euo pipefail

SACCT="${EVO2_SACCT:-sacct}"
read -r -a SACCT_CMD <<< "$SACCT"
(( ${#SACCT_CMD[@]} > 0 )) || { echo "ERROR: EVO2_SACCT is empty" >&2; exit 2; }
if [[ -n "${EVO2_SSH:-}" ]]; then
    SACCT_CMD=(ssh "$EVO2_SSH" "${SACCT_CMD[@]}")
fi
INTERVAL="${EVO2_WAIT_INTERVAL:-60}"
MAX_MISSES="${EVO2_WAIT_MAX_MISSES:-3}"
TIMEOUT=0
ONCE=0
MANIFEST=""

usage() {
    cat <<'EOF'
usage: scripts/evo2/wait_cells.sh [--interval SECONDS] [--timeout SECONDS]
                                  [--once] [--manifest FILE] [RUN_DIR]

  RUN_DIR            run dir written by submit_cells.sh (manifest.tsv inside it)
  --manifest FILE    read this manifest instead
  --interval SEC     seconds between polls (default: $EVO2_WAIT_INTERVAL, 60)
  --timeout SEC      give up after this long and fail (default: no limit)
  --once             poll once, report, and exit

Prints "cell=<id> job=<id> state=<STATE> exit=<code> elapsed=<time> result=<ok|fail|pending>"
per cell in manifest order. Exit 0 when every cell completed, 1 otherwise,
2 when the manifest is missing or sacct cannot be read.

EVO2_WAIT_MAX_MISSES (default: 3) consecutive polls without a sacct row for a
pending job fail that cell instead of polling forever.
EOF
}

die() {
    echo "ERROR: $*" >&2
    exit 2
}

is_terminal_ok() {
    [[ "$1" == "COMPLETED" ]]
}

is_terminal_failure() {
    case "$1" in
        FAILED|TIMEOUT|CANCELLED|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE|REVOKED|SPECIAL_EXIT|MISSING) return 0 ;;
        *) return 1 ;;
    esac
}

main() {
    local run_dir="" arg
    while (( $# > 0 )); do
        case "$1" in
            --interval) [[ $# -ge 2 && -n "$2" ]] || die "--interval needs seconds"; INTERVAL="$2"; shift 2 ;;
            --interval=*) INTERVAL="${1#*=}"; shift ;;
            --timeout) [[ $# -ge 2 && -n "$2" ]] || die "--timeout needs seconds"; TIMEOUT="$2"; shift 2 ;;
            --timeout=*) TIMEOUT="${1#*=}"; shift ;;
            --once) ONCE=1; shift ;;
            --manifest) [[ $# -ge 2 && -n "$2" ]] || die "--manifest needs a file"; MANIFEST="$2"; shift 2 ;;
            --manifest=*) MANIFEST="${1#*=}"; shift ;;
            -h|--help) usage; return 0 ;;
            -*) die "unknown argument '$1' (try --help)" ;;
            *) [[ -z "$run_dir" ]] || die "only one run dir may be given"; run_dir="$1"; shift ;;
        esac
    done

    [[ "$INTERVAL" =~ ^[0-9]+$ ]] || die "--interval must be a whole number of seconds ('$INTERVAL')"
    [[ "$TIMEOUT" =~ ^[0-9]+$ ]] || die "--timeout must be a whole number of seconds ('$TIMEOUT')"
    [[ "$MAX_MISSES" =~ ^[0-9]+$ ]] && (( MAX_MISSES > 0 )) \
        || die "EVO2_WAIT_MAX_MISSES must be a positive whole number ('$MAX_MISSES')"

    if [[ -z "$MANIFEST" ]]; then
        [[ -n "$run_dir" ]] || die "give a run dir or --manifest FILE"
        MANIFEST="$run_dir/manifest.tsv"
    fi
    [[ -r "$MANIFEST" ]] || die "$MANIFEST is not readable (nothing submitted?)"

    local -a cells=() jobs=()
    local cell job partition limit budget
    while IFS=$'\t' read -r cell job partition limit budget; do
        [[ -n "$cell" && "${cell:0:1}" != "#" ]] || continue
        [[ "$job" =~ ^[0-9]+$ ]] || die "$MANIFEST: cell '$cell' has no job id ('$job')"
        cells+=("$cell")
        jobs+=("$job")
    done < "$MANIFEST"
    (( ${#cells[@]} > 0 )) || die "$MANIFEST lists no cells"

    local -A cell_of_job=()
    local i
    for i in "${!cells[@]}"; do
        cell_of_job["${jobs[$i]}"]="${cells[$i]}"
    done

    local -A state_of_cell=() exit_of_cell=() elapsed_of_cell=() last_state_of_cell=()
    local -A misses=() seen=()
    local -a job_list=()
    local start_s
    start_s="$(date +%s)"
    local timed_out=0
    local why=""

    while :; do
        job_list=()
        for i in "${!cells[@]}"; do
            if [[ -z "${state_of_cell[${cells[$i]}]:-}" ]]; then
                job_list+=("${jobs[$i]}")
            fi
        done

        if (( ${#job_list[@]} > 0 )); then
            local listing
            if ! listing="$("${SACCT_CMD[@]}" -j "$(IFS=,; printf '%s' "${job_list[*]}")" -X -n -P \
                    -o JobID,State,ExitCode,Elapsed 2>&1)"; then
                die "sacct failed for jobs ${job_list[*]}: $listing"
            fi
            local jid state exit_code elapsed
            seen=()
            while IFS='|' read -r jid state exit_code elapsed; do
                [[ -n "$jid" ]] || continue
                jid="${jid%%[._]*}"
                [[ -n "${cell_of_job[$jid]:-}" ]] || continue
                cell="${cell_of_job[$jid]}"
                seen["$jid"]=1
                misses["$jid"]=0
                [[ -n "$state" ]] || continue
                # "CANCELLED by 12345" and "TIMEOUT" alike: the first token is
                # the state slurm names. Some wrappers append '+' to a state.
                state="${state%% *}"
                state="${state%+}"
                state="${state^^}"
                last_state_of_cell["$cell"]="$state"
                if is_terminal_ok "$state" || is_terminal_failure "$state"; then
                    state_of_cell["$cell"]="$state"
                    exit_of_cell["$cell"]="${exit_code:-?}"
                    elapsed_of_cell["$cell"]="${elapsed:-?}"
                fi
            done <<< "$listing"

            # A pending job can vanish from sacct (or never appear): fail it after
            # a few polls rather than waiting for a row that will never come.
            for jid in "${job_list[@]}"; do
                [[ -z "${seen[$jid]:-}" ]] || continue
                misses["$jid"]=$(( ${misses[$jid]:-0} + 1 ))
                if (( misses[$jid] >= MAX_MISSES )); then
                    cell="${cell_of_job[$jid]}"
                    state_of_cell["$cell"]="MISSING"
                    exit_of_cell["$cell"]="?"
                    elapsed_of_cell["$cell"]="?"
                    last_state_of_cell["$cell"]="MISSING"
                    printf 'ERROR: sacct returned no row for cell %s (job %s) for %d consecutive poll(s); treating it as lost\n' \
                        "$cell" "$jid" "$MAX_MISSES" >&2
                fi
            done
        fi

        local pending_count=0
        for i in "${!cells[@]}"; do
            if [[ -z "${state_of_cell[${cells[$i]}]:-}" ]]; then
                pending_count=$((pending_count + 1))
            fi
        done
        if (( pending_count == 0 )); then
            break
        fi
        if (( ONCE == 1 )); then
            break
        fi
        if (( TIMEOUT > 0 )) && (( $(date +%s) - start_s >= TIMEOUT )); then
            timed_out=1
            break
        fi
        printf 'wait: %d of %d cell(s) still running (jobs: %s)\n' \
            "$pending_count" "${#cells[@]}" "${job_list[*]}" >&2
        sleep "$INTERVAL"
    done

    local failed_count=0 pending=0 result
    for i in "${!cells[@]}"; do
        cell="${cells[$i]}"
        job="${jobs[$i]}"
        state="${state_of_cell[$cell]:-}"
        if [[ -z "$state" ]]; then
            pending=$((pending + 1))
            printf 'cell=%s job=%s state=%s exit=%s elapsed=%s result=pending\n' \
                "$cell" "$job" "${last_state_of_cell[$cell]:-UNKNOWN}" "?" "?"
            continue
        fi
        result=ok
        if ! is_terminal_ok "$state"; then
            result=fail
        elif [[ "${exit_of_cell[$cell]}" != "0:0" ]]; then
            result=fail
        fi
        if [[ "$result" == "fail" ]]; then
            failed_count=$((failed_count + 1))
        fi
        printf 'cell=%s job=%s state=%s exit=%s elapsed=%s result=%s\n' \
            "$cell" "$job" "$state" "${exit_of_cell[$cell]}" "${elapsed_of_cell[$cell]}" "$result"
    done

    if (( pending > 0 )); then
        why="still not terminal"
        (( timed_out == 1 )) && why="wait timed out"
        echo "ERROR: $pending cell(s) $why ($MANIFEST)" >&2
        return 1
    fi
    if (( failed_count > 0 )); then
        echo "ERROR: $failed_count of ${#cells[@]} cell(s) did not complete ($MANIFEST)" >&2
        return 1
    fi
    echo "all ${#cells[@]} cell(s) completed ($MANIFEST)" >&2
    return 0
}

if [[ "${EVO2_WAIT_SOURCE_ONLY:-0}" != "1" ]]; then
    main "$@"
fi
