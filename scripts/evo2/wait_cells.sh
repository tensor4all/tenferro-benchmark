#!/usr/bin/env bash
# Wait for the cells of an evo2 run and report one line per cell.
#
# Reads the manifest `submit_cells.sh` wrote (cell -> job id, partition, time
# limit, budget) and polls Slurm without `sacct` (not installed on evo2):
#
#   1. `squeue -h -j <ids> -o %i,%T,%M` for active jobs in the queue;
#   2. `scontrol show job -o <id>` once a job leaves `squeue` (retained 24 h on
#      evo2) to collect authoritative JobState, ExitCode, and RunTime;
#   3. `/var/log/slurm/jobcomp.log` (`EVO2_JOBCOMP_LOG`) if a job has aged out
#      of `scontrol` (`Invalid job id specified`).
#
# Terminal states:
#   COMPLETED                      success (requires ExitCode=0:0 when reported)
#   FAILED TIMEOUT CANCELLED ...   failure (non-zero exit, and the reason is
#   OUT_OF_MEMORY NODE_FAIL        in the state column)
#   PENDING RUNNING ...            not terminal yet; keep polling
#
# It prints the per-cell lines in manifest order on stdout (so a re-run prints
# the same table again) and progress on stderr, and exits 1 when any cell did
# not complete, 2 when it cannot read a manifest or Slurm/SSH fails. `--once`
# polls a single time instead of waiting, `--timeout` bounds the wait, and a
# pending job absent from squeue, scontrol, and jobcomp.log fails after
# EVO2_WAIT_MAX_MISSES consecutive polls instead of hanging forever.
#
# Usage:
#   scripts/evo2/wait_cells.sh [--host NAME] [--ssh-route ROUTE] [--local]
#                              [--interval SECONDS] [--timeout SECONDS] [--once]
#                              [--manifest FILE] [RUN_DIR]
#
#   --host NAME        bench host short name from campaign_toolkit/hosts.yaml
#   --ssh-route ROUTE  override SSH route (overrides --host and EVO2_SSH)
#   --local            query Slurm locally without SSH
#   RUN_DIR            a run dir from submit_cells.sh (default: the manifest
#                      $RUN_DIR/manifest.tsv)
#   --manifest FILE    read this manifest instead
#   --interval SEC     seconds between polls (default: $EVO2_WAIT_INTERVAL, 60)
#   --timeout SEC      give up after this long and fail (default: no limit)
#   --once             poll once, report, and exit
#
# Environment:
#   BENCH_HOST               default for --host (short name in hosts.yaml)
#   EVO2_SQUEUE              squeue executable/command (default: squeue)
#   EVO2_SCONTROL            scontrol executable/command (default: scontrol)
#   EVO2_JOBCOMP_LOG         Slurm job completion log fallback (default:
#                            /var/log/slurm/jobcomp.log)
#   EVO2_SSH                 ssh route override for evo2 (set to empty for
#                            local execution on the default evo2 target;
#                            another host keeps SSH unless --local is given;
#                            an unregistered alias resolves
#                            to evo2 and checks EVO-X2; a value matching another
#                            table host's name or alias selects that host;
#                            another host via an unregistered alias needs
#                            --host <name> --ssh-route <alias> or that host's
#                            ssh_route_env, e.g. EVO3_SSH with --host evo3)
#   EVO2_SSH_CONNECT_TIMEOUT ssh ConnectTimeout in seconds (default: 10)
#   EVO2_SSH_OPTS            optional extra ssh flags (space-separated)
#   EVO2_WAIT_INTERVAL       seconds between polls (default: 60)
#   EVO2_WAIT_MAX_MISSES     consecutive polls with no job record before a
#                            pending job is treated as lost (default: 3)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/evo2/host_env.sh
source "$SCRIPT_DIR/host_env.sh"

read -r -a RAW_SQUEUE_CMD <<< "${EVO2_SQUEUE:-squeue}"
(( ${#RAW_SQUEUE_CMD[@]} > 0 )) || { echo "ERROR: EVO2_SQUEUE is empty" >&2; exit 2; }
read -r -a RAW_SCONTROL_CMD <<< "${EVO2_SCONTROL:-scontrol}"
(( ${#RAW_SCONTROL_CMD[@]} > 0 )) || { echo "ERROR: EVO2_SCONTROL is empty" >&2; exit 2; }

JOBCOMP_LOG="${EVO2_JOBCOMP_LOG:-/var/log/slurm/jobcomp.log}"
SSH_CONNECT_TIMEOUT="${EVO2_SSH_CONNECT_TIMEOUT:-10}"
[[ "$SSH_CONNECT_TIMEOUT" =~ ^[0-9]+$ ]] && (( SSH_CONNECT_TIMEOUT > 0 )) \
    || { echo "ERROR: EVO2_SSH_CONNECT_TIMEOUT must be a positive whole number ('$SSH_CONNECT_TIMEOUT')" >&2; exit 2; }

SSH_CMD=()
SQUEUE_CMD=("${RAW_SQUEUE_CMD[@]}")
SCONTROL_CMD=("${RAW_SCONTROL_CMD[@]}")
RESOLVED_HOST_NAME=""
RESOLVED_SSH_ROUTE=""
RESOLVED_EXPECTED_HOSTNAME=""
RESOLVED_WORK_ROOT=""
RESOLVED_WORK_ROOT_EXPANDED=""

INTERVAL="${EVO2_WAIT_INTERVAL:-60}"
MAX_MISSES="${EVO2_WAIT_MAX_MISSES:-3}"
TIMEOUT=0
ONCE=0
MANIFEST=""

usage() {
    cat <<'EOF'
usage: scripts/evo2/wait_cells.sh [--host NAME] [--ssh-route ROUTE] [--local]
                                  [--interval SECONDS] [--timeout SECONDS]
                                  [--once] [--manifest FILE] [RUN_DIR]

  --host NAME        bench host short name from campaign_toolkit/hosts.yaml
  --ssh-route ROUTE  override SSH route (overrides --host and EVO2_SSH)
  --local            query Slurm locally without SSH
  RUN_DIR            run dir written by submit_cells.sh (manifest.tsv inside it)
  --manifest FILE    read this manifest instead
  --interval SEC     seconds between polls (default: $EVO2_WAIT_INTERVAL, 60)
  --timeout SEC      give up after this long and fail (default: no limit)
  --once             poll once, report, and exit

Prints "cell=<id> job=<id> state=<STATE> exit=<code> elapsed=<time> result=<ok|fail|pending>"
per cell in manifest order. Exit 0 when every cell completed, 1 otherwise,
2 when the manifest is missing or Slurm/SSH queries cannot be read.

Tracks jobs via squeue -> scontrol show job -> /var/log/slurm/jobcomp.log (no
sacct required). EVO2_WAIT_MAX_MISSES (default: 3) consecutive polls without a
record for a pending job fail that cell instead of polling forever.
EOF
}

die() {
    echo "ERROR: $*" >&2
    exit 2
}

normalize_state() {
    local raw="$1"
    raw="${raw%% *}"
    raw="${raw%+}"
    printf '%s\n' "${raw^^}"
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

is_invalid_job_error() {
    [[ "$1" == *"Invalid job id specified"* ]]
}

extract_kv_field() {   # <key> <text> -> value or empty
    local key="$1" text="$2" token
    for token in $text; do
        if [[ "$token" == "${key}="* ]]; then
            printf '%s\n' "${token#*=}"
            return 0
        fi
    done
    return 0
}

compute_elapsed() {   # <StartTime> <EndTime> -> HH:MM:SS or ?
    local start="$1" end="$2" s e diff h m sec
    if [[ -z "$start" || -z "$end" || "$start" == "Unknown" || "$end" == "Unknown" ]]; then
        printf '?\n'
        return 0
    fi
    s="$(date -u -d "$start" +%s 2>/dev/null)" || { printf '?\n'; return 0; }
    e="$(date -u -d "$end" +%s 2>/dev/null)" || { printf '?\n'; return 0; }
    diff=$(( e - s ))
    if (( diff < 0 )); then
        printf '?\n'
        return 0
    fi
    h=$(( diff / 3600 ))
    m=$(( (diff % 3600) / 60 ))
    sec=$(( diff % 60 ))
    printf '%02d:%02d:%02d\n' "$h" "$m" "$sec"
}

lookup_jobcomp_line() {   # <job_id> -> prints last matching line; rc 0=found, 1=not found, 2=transport error
    local jid="$1" out="" rc=0 line matched=""
    if (( ${#SSH_CMD[@]} > 0 )); then
        out="$("${SSH_CMD[@]}" grep -w "JobId=${jid}" "$JOBCOMP_LOG" 2>&1)" || rc=$?
    else
        if [[ ! -r "$JOBCOMP_LOG" ]]; then
            return 1
        fi
        out="$(grep -w "JobId=${jid}" "$JOBCOMP_LOG" 2>&1)" || rc=$?
    fi
    if (( rc == 0 )); then
        while IFS= read -r line; do
            [[ -n "$line" ]] || continue
            if [[ " $line " == *" JobId=${jid} "* ]]; then
                matched="$line"
            fi
        done <<< "$out"
        if [[ -n "$matched" ]]; then
            printf '%s\n' "$matched"
            return 0
        fi
        return 1
    elif (( rc == 1 || rc == 2 )); then
        # grep exit 1 = no match, exit 2 = missing/unreadable log file.
        return 1
    else
        printf '%s\n' "$out" >&2
        return 2
    fi
}

preflight_slurm_tools() {
    if (( ${#SSH_CMD[@]} > 0 )); then
        command -v ssh >/dev/null 2>&1 || die "ssh is not on PATH"
        local tool out
        for tool in "${RAW_SQUEUE_CMD[0]}" "${RAW_SCONTROL_CMD[0]}"; do
            if ! out="$("${SSH_CMD[@]}" command -v "$tool" 2>&1)"; then
                die "remote pre-flight failed on $RESOLVED_SSH_ROUTE ('$tool' unavailable or ssh failed): $out"
            fi
        done
        if [[ -n "$RESOLVED_HOST_NAME" ]]; then
            local observed_hostname
            if ! observed_hostname="$("${SSH_CMD[@]}" hostname 2>&1)"; then
                die "remote pre-flight failed on $RESOLVED_SSH_ROUTE (could not read hostname): $observed_hostname"
            fi
            evo2_check_remote_hostname "$RESOLVED_HOST_NAME" "$observed_hostname" \
                || die "remote hostname check failed on $RESOLVED_SSH_ROUTE (host '$RESOLVED_HOST_NAME' expects '$RESOLVED_EXPECTED_HOSTNAME', observed '$observed_hostname')"
        fi
    else
        command -v "${RAW_SQUEUE_CMD[0]}" >/dev/null 2>&1 \
            || die "${RAW_SQUEUE_CMD[0]} is not on PATH (set EVO2_SQUEUE or EVO2_SSH)"
        command -v "${RAW_SCONTROL_CMD[0]}" >/dev/null 2>&1 \
            || die "${RAW_SCONTROL_CMD[0]} is not on PATH (set EVO2_SCONTROL or EVO2_SSH)"
        if [[ -n "$RESOLVED_EXPECTED_HOSTNAME" ]]; then
            local observed_hostname
            if ! observed_hostname="$(evo2_local_hostname)"; then
                die "local pre-flight failed (could not read hostname)"
            fi
            evo2_check_hostname "$RESOLVED_HOST_NAME" "$observed_hostname" \
                || die "local hostname check failed (host '$RESOLVED_HOST_NAME' expects '$RESOLVED_EXPECTED_HOSTNAME', observed '$observed_hostname')"
        fi
    fi
}

main() {
    local run_dir=""
    local host_arg="${BENCH_HOST:-}" ssh_route_arg="" local_mode=0
    while (( $# > 0 )); do
        case "$1" in
            --host) [[ $# -ge 2 && -n "$2" ]] || die "--host needs a host name"; host_arg="$2"; shift 2 ;;
            --host=*) host_arg="${1#*=}"; shift ;;
            --ssh-route) [[ $# -ge 2 && -n "$2" ]] || die "--ssh-route needs an SSH route"; ssh_route_arg="$2"; shift 2 ;;
            --ssh-route=*) ssh_route_arg="${1#*=}"; shift ;;
            --local) local_mode=1; shift ;;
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

    SSH_CMD=()
    SQUEUE_CMD=("${RAW_SQUEUE_CMD[@]}")
    SCONTROL_CMD=("${RAW_SCONTROL_CMD[@]}")
    RESOLVED_HOST_NAME=""
    RESOLVED_SSH_ROUTE=""
    RESOLVED_EXPECTED_HOSTNAME=""
    RESOLVED_WORK_ROOT=""
    RESOLVED_WORK_ROOT_EXPANDED=""
    local effective_route="$ssh_route_arg"
    if [[ -z "$effective_route" && -z "$host_arg" && -n "${EVO2_SSH:-}" ]]; then
        effective_route="${EVO2_SSH:-}"
    fi
    evo2_resolve_host "$host_arg" "$effective_route" || return $?
    local use_ssh=1
    if (( local_mode == 1 )); then
        use_ssh=0
    elif [[ -z "$ssh_route_arg" && "$RESOLVED_HOST_NAME" == "evo2" \
            && "${EVO2_SSH+set}" == "set" && -z "${EVO2_SSH}" ]]; then
        use_ssh=0
    fi
    if (( use_ssh == 1 )); then
        SSH_CMD=(ssh -o BatchMode=yes -o "ConnectTimeout=$SSH_CONNECT_TIMEOUT")
        if [[ -n "${EVO2_SSH_OPTS:-}" ]]; then
            read -r -a extra_ssh_opts <<< "$EVO2_SSH_OPTS"
            SSH_CMD+=("${extra_ssh_opts[@]}")
            unset extra_ssh_opts
        fi
        SSH_CMD+=("$RESOLVED_SSH_ROUTE")
        SQUEUE_CMD=("${SSH_CMD[@]}" "${RAW_SQUEUE_CMD[@]}")
        SCONTROL_CMD=("${SSH_CMD[@]}" "${RAW_SCONTROL_CMD[@]}")
    fi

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

    preflight_slurm_tools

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
            local ids_csv sq_out="" sq_rc=0
            ids_csv="$(IFS=,; printf '%s' "${job_list[*]}")"
            sq_out="$("${SQUEUE_CMD[@]}" -h -j "$ids_csv" -o '%i,%T,%M' 2>&1)" || sq_rc=$?
            if (( sq_rc != 0 )) && ! is_invalid_job_error "$sq_out"; then
                die "squeue failed for jobs ${job_list[*]}: $sq_out"
            fi

            local jid state exit_code elapsed
            seen=()
            if (( sq_rc == 0 )) && [[ -n "$sq_out" ]]; then
                while IFS=',' read -r jid state elapsed; do
                    [[ -n "$jid" ]] || continue
                    jid="${jid%%[._]*}"
                    [[ -n "${cell_of_job[$jid]:-}" ]] || continue
                    cell="${cell_of_job[$jid]}"
                    [[ -n "$state" ]] || continue
                    state="$(normalize_state "$state")"
                    last_state_of_cell["$cell"]="$state"
                    # Active jobs stay tracked via squeue; terminal states fall
                    # through to scontrol so we record authoritative ExitCode
                    # and RunTime.
                    if ! is_terminal_ok "$state" && ! is_terminal_failure "$state"; then
                        seen["$jid"]=1
                        misses["$jid"]=0
                    fi
                done <<< "$sq_out"
            fi

            for jid in "${job_list[@]}"; do
                [[ -z "${seen[$jid]:-}" ]] || continue
                cell="${cell_of_job[$jid]}"
                local sc_out="" sc_rc=0
                sc_out="$("${SCONTROL_CMD[@]}" show job -o "$jid" 2>&1)" || sc_rc=$?
                if (( sc_rc == 0 )); then
                    state="$(extract_kv_field "JobState" "$sc_out")"
                    exit_code="$(extract_kv_field "ExitCode" "$sc_out")"
                    elapsed="$(extract_kv_field "RunTime" "$sc_out")"
                    if [[ -n "$state" ]]; then
                        state="$(normalize_state "$state")"
                        seen["$jid"]=1
                        misses["$jid"]=0
                        last_state_of_cell["$cell"]="$state"
                        if is_terminal_ok "$state" || is_terminal_failure "$state"; then
                            state_of_cell["$cell"]="$state"
                            exit_of_cell["$cell"]="${exit_code:-?}"
                            elapsed_of_cell["$cell"]="${elapsed:-?}"
                        fi
                    fi
                    continue
                fi
                if ! is_invalid_job_error "$sc_out"; then
                    die "scontrol failed for job $jid: $sc_out"
                fi

                # Aged out of scontrol: fall back to jobcomp.log.
                local jc_line="" jc_rc=0
                jc_line="$(lookup_jobcomp_line "$jid")" || jc_rc=$?
                if (( jc_rc == 2 )); then
                    die "jobcomp.log lookup failed for job $jid"
                elif (( jc_rc == 0 )) && [[ -n "$jc_line" ]]; then
                    state="$(extract_kv_field "JobState" "$jc_line")"
                    exit_code="$(extract_kv_field "ExitCode" "$jc_line")"
                    elapsed="$(extract_kv_field "RunTime" "$jc_line")"
                    if [[ -z "$elapsed" ]]; then
                        local start_t end_t
                        start_t="$(extract_kv_field "StartTime" "$jc_line")"
                        end_t="$(extract_kv_field "EndTime" "$jc_line")"
                        elapsed="$(compute_elapsed "$start_t" "$end_t")"
                    fi
                    if [[ -n "$state" ]]; then
                        state="$(normalize_state "$state")"
                        seen["$jid"]=1
                        misses["$jid"]=0
                        last_state_of_cell["$cell"]="$state"
                        if [[ -z "$exit_code" ]] && is_terminal_ok "$state"; then
                            # Slurm jobcomp/filetxt omits ExitCode in some
                            # configurations; Slurm only sets JobState=COMPLETED
                            # for exit 0:0.
                            exit_code="0:0"
                        fi
                        if is_terminal_ok "$state" || is_terminal_failure "$state"; then
                            state_of_cell["$cell"]="$state"
                            exit_of_cell["$cell"]="${exit_code:-?}"
                            elapsed_of_cell["$cell"]="${elapsed:-?}"
                        fi
                    fi
                fi
            done

            # A pending job can vanish from squeue, scontrol, and jobcomp.log
            # (or never appear): fail it after a few polls rather than waiting
            # forever.
            for jid in "${job_list[@]}"; do
                [[ -z "${seen[$jid]:-}" ]] || continue
                misses["$jid"]=$(( ${misses[$jid]:-0} + 1 ))
                if (( misses[$jid] >= MAX_MISSES )); then
                    cell="${cell_of_job[$jid]}"
                    state_of_cell["$cell"]="MISSING"
                    exit_of_cell["$cell"]="?"
                    elapsed_of_cell["$cell"]="?"
                    last_state_of_cell["$cell"]="MISSING"
                    printf 'ERROR: no Slurm record for cell %s (job %s) for %d consecutive poll(s); treating it as lost\n' \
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
