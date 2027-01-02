#!/usr/bin/env bash
# Submit the evo2-zen5-16c weekly set as one Slurm job per cell.
#
# The cell table is `scripts/evo2/run.sbatch --list-cells` (id, group, thread
# counts, run suites, declared budget in minutes), the single source of truth
# the worker itself dispatches from. This script only decides where each cell
# runs and records what it submitted:
#
#   - a cell whose declared budget is at most PERF_MAX_MINUTES (30) goes to
#     partition `perf` with a time limit capped at 30 min; every other cell
#     goes to `bench` with its budget plus a margin. The walltime limit never
#     falls below the declared budget, and a cell without a usable declared
#     budget is refused rather than guessed.
#   - one `sbatch --parsable --chdir=<repo> scripts/evo2/run.sbatch --cell <id>`
#     per cell, with `--exclusive`, one node, one task, 16 CPUs and 29000M
#     memory (matching evo2's whole-node Slurm shape; overridable via
#     EVO2_CPUS_PER_TASK and EVO2_MEM) so the allocation is the whole node
#     whichever partition the cell lands on. The job is given EVO2_RUN_DIR and
#     EVO2_REPO_DIR, so it records into this run dir and uses this checkout
#     even when the driver runs elsewhere.
#   - `manifest.tsv` in the run dir records cell -> job id, partition, time limit
#     and budget. `cells.tsv` is the table the run used. Re-running the same run
#     dir submits only the cells the manifest does not list yet; `--force
#     --cells <id>` re-submits a named cell (replacing its manifest row and
#     deleting its stale `cells/<id>.runs`).
#
#   The declared budget is collection time. The first cell submitted into a run
#   dir that has no cell yet also pays the cold in-allocation build, so its
#   time limit gets EVO2_BUILD_ALLOWANCE_MINUTES on top; if that no longer fits
#   the perf ceiling the first cell goes to bench. Later cells reuse the warm
#   build, which the remaining margin covers (the perf cap may reduce it below
#   the 10-minute default).
#
# It never runs a measurement, never touches data/ or result/. The driver runs
# on the submitting host and resolves the bench host from
# campaign_toolkit/hosts.yaml (default evo2): it calls
# `ssh -o BatchMode=yes -o ConnectTimeout=10 <route> sbatch ...` (and
# wait_cells.sh calls `ssh ... squeue/scontrol`), so the measurement host only
# runs the jobs. Pass --local, or EVO2_SSH="" (with no explicit
# --host/--ssh-route) for local execution on the default evo2 target; another
# host keeps SSH unless --local is given. Before submitting any cell over SSH, a pre-flight
# confirms `sbatch` exists on the
# remote host and checks the target hostname (local mode checks the local
# hostname against the resolved host). Set
# EVO2_REPO_DIR/EVO2_REMOTE_WORKER/EVO2_REMOTE_RUN_DIR to the cluster's paths
# when they differ from the driver's.
#
# The table is read from the local worker (`--list-cells`); EVO2_REMOTE_WORKER
# is the path submitted to the cluster (default: the same path). The format
# does not depend on the runner: a zen5 batch file with the same `--list-cells`
# table can be used with EVO2_WORKER/EVO2_REMOTE_WORKER/EVO2_JOB_PREFIX.
#
# Usage:
#   scripts/evo2/submit_cells.sh [--host NAME] [--ssh-route ROUTE] [--local]
#                                [--run-dir DIR] [--cells id[,id...]] [--list]
#                                [--dry-run] [--force]
#
#   --host NAME     bench host short name from campaign_toolkit/hosts.yaml
#                   (default: evo2; weekly job name stays evo2)
#   --ssh-route R   override the SSH route (takes precedence over --host and
#                   EVO2_SSH)
#   --local         run sbatch locally without SSH
#   --run-dir DIR   run directory (default: $EVO2_RUN_ROOT/<UTC timestamp>,
#                   EVO2_RUN_ROOT defaults to $HOME/evo2-runs)
#   --cells LIST    submit only these cells, in the given order (default: all)
#   --force         re-submit the named cells even when the manifest already
#                   lists them (requires --cells); replaces their manifest row
#   --list          print the cell table with effective partition, time limit
#                   (including first-cell cold-build relocation) and suites
#   --dry-run       print the sbatch command of each cell without submitting
#
# Environment:
#   BENCH_HOST               default for --host (short name in hosts.yaml)
#   EVO2_REPO_DIR            repo checkout to submit from (default: this clone)
#   EVO2_WORKER              local worker whose --list-cells defines the table
#                            (default: <this dir>/run.sbatch)
#   EVO2_REMOTE_WORKER       worker path submitted to the cluster (default:
#                            EVO2_WORKER; set when the driver and the cluster
#                            see the checkout at different paths)
#   EVO2_REMOTE_RUN_DIR      run dir path on the cluster (default: the local
#                            --run-dir; set when submitting over SSH without a
#                            shared filesystem)
#   EVO2_JOB_PREFIX          Slurm job-name prefix (default: tenferro-evo2-)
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
#   EVO2_SBATCH              sbatch executable/command (default: sbatch)
#   EVO2_CPUS_PER_TASK       --cpus-per-task value (default: 16)
#   EVO2_MEM                 --mem value (default: 29000M)
#   EVO2_RUN_ROOT            parent of the default run dir (default: $HOME/evo2-runs)
#   EVO2_CELLS               read the cell table from this TSV file instead of
#                            the worker (tests and experiments only)
#   EVO2_PERF_MAX_MINUTES    perf partition limit (default: 30)
#   EVO2_TIME_MARGIN_MINUTES margin added to the declared budget (default: 10)
#   EVO2_BUILD_ALLOWANCE_MINUTES
#                            extra minutes for the first cell's cold build
#                            (default: 20); 0 disables the allowance
#   BENCHMARK_RAW_ONLY       passed through (default: 1: a cell records its runs
#                            and aggregate_cells.sh renders the pages once every
#                            cell is in, so no cell publishes a partial page)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/evo2/host_env.sh
source "$SCRIPT_DIR/host_env.sh"
REPO_DIR="${EVO2_REPO_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
WORKER="${EVO2_WORKER:-$SCRIPT_DIR/run.sbatch}"
REMOTE_WORKER="${EVO2_REMOTE_WORKER:-$WORKER}"
REMOTE_RUN_DIR_ENV="${EVO2_REMOTE_RUN_DIR:-}"
JOB_PREFIX="${EVO2_JOB_PREFIX:-tenferro-evo2-}"
RUN_ROOT="${EVO2_RUN_ROOT:-$HOME/evo2-runs}"
CPUS_PER_TASK="${EVO2_CPUS_PER_TASK:-16}"
MEM="${EVO2_MEM:-29000M}"
PERF_MAX_MINUTES="${EVO2_PERF_MAX_MINUTES:-30}"
TIME_MARGIN_MINUTES="${EVO2_TIME_MARGIN_MINUTES:-10}"
BUILD_ALLOWANCE_MINUTES="${EVO2_BUILD_ALLOWANCE_MINUTES:-20}"
SSH_CONNECT_TIMEOUT="${EVO2_SSH_CONNECT_TIMEOUT:-10}"
RAW_ONLY="${BENCHMARK_RAW_ONLY:-1}"

read -r -a RAW_SBATCH_CMD <<< "${EVO2_SBATCH:-sbatch}"
(( ${#RAW_SBATCH_CMD[@]} > 0 )) || { echo "ERROR: EVO2_SBATCH is empty" >&2; exit 2; }

for value_name in PERF_MAX_MINUTES TIME_MARGIN_MINUTES BUILD_ALLOWANCE_MINUTES; do
    value="${!value_name}"
    [[ "$value" =~ ^[0-9]+$ ]] || { echo "ERROR: $value_name must be a whole number of minutes ('$value')" >&2; exit 2; }
done
for value_name in CPUS_PER_TASK SSH_CONNECT_TIMEOUT; do
    value="${!value_name}"
    [[ "$value" =~ ^[0-9]+$ ]] && (( value > 0 )) \
        || { echo "ERROR: $value_name must be a positive whole number ('$value')" >&2; exit 2; }
done
[[ "$MEM" =~ ^[0-9]+[KMGTP]?$ ]] \
    || { echo "ERROR: EVO2_MEM must be a Slurm memory size like 29000M ('$MEM')" >&2; exit 2; }
unset value value_name

SSH_CMD=()
SBATCH_CMD=("${RAW_SBATCH_CMD[@]}")
RESOLVED_HOST_NAME=""
RESOLVED_SSH_ROUTE=""
RESOLVED_EXPECTED_HOSTNAME=""
RESOLVED_WORK_ROOT=""
RESOLVED_WORK_ROOT_EXPANDED=""

usage() {
    cat <<'EOF'
usage: scripts/evo2/submit_cells.sh [--host NAME] [--ssh-route ROUTE] [--local]
                                     [--run-dir DIR] [--cells id[,id...]]
                                     [--list] [--dry-run] [--force]

  --host NAME     bench host short name from campaign_toolkit/hosts.yaml
                  (default: evo2; weekly job prefix stays tenferro-evo2-)
  --ssh-route R   override the SSH route (overrides --host and EVO2_SSH)
  --local         submit locally without SSH
  --run-dir DIR   run directory (default: $EVO2_RUN_ROOT/<UTC timestamp>,
                  EVO2_RUN_ROOT defaults to $HOME/evo2-runs)
  --cells LIST    submit only these cells, in the given order (default: all)
  --force         re-submit the named cells even when the manifest already
                  lists them (requires --cells); replaces their manifest row
  --list          print the cell table with effective partition, time limit
                  (including first-cell cold-build relocation) and suites
  --dry-run       print the sbatch command of each cell without submitting

Environment: BENCH_HOST, EVO2_REPO_DIR, EVO2_REMOTE_RUN_DIR, EVO2_RUN_ROOT,
EVO2_CELLS, EVO2_SSH, EVO2_SSH_CONNECT_TIMEOUT, EVO2_SSH_OPTS,
EVO2_CPUS_PER_TASK, EVO2_MEM, EVO2_PERF_MAX_MINUTES, EVO2_TIME_MARGIN_MINUTES,
EVO2_BUILD_ALLOWANCE_MINUTES, BENCHMARK_RAW_ONLY (see the file header).
EOF
}

die() {
    echo "ERROR: $*" >&2
    exit 2
}

cells_tsv() {
    if [[ -n "${EVO2_CELLS:-}" ]]; then
        [[ -r "$EVO2_CELLS" ]] || die "EVO2_CELLS=$EVO2_CELLS is not readable"
        grep -Ev '^[[:space:]]*(#|$)' "$EVO2_CELLS"
    else
        bash "$WORKER" --list-cells
    fi
}

cell_rows() {   # <cell ids, space separated> -> their table rows in that order
    local table cell
    table="$(cells_tsv)"
    for cell in "$@"; do
        local row
        row="$(awk -F'\t' -v cell="$cell" '$1 == cell { print; found = 1; exit }
                                          END { if (!found) exit 1 }' <<< "$table")" \
            || die "unknown cell '$cell' (known: $(cut -f1 <<< "$table" | paste -sd, -))"
        printf '%s\n' "$row"
    done
}

partition_for_budget() {   # <budget minutes>
    local budget="$1"
    if (( budget <= PERF_MAX_MINUTES )); then
        printf 'perf\n'
    else
        printf 'bench\n'
    fi
}

plan_cell() {   # <budget minutes> <first cold build: 0|1> -> "partition<TAB>limit"
    local budget="$1" first="$2" partition minutes
    partition="$(partition_for_budget "$budget")"
    minutes=$(( budget + TIME_MARGIN_MINUTES ))
    if [[ "$first" == "1" ]] && (( BUILD_ALLOWANCE_MINUTES > 0 )); then
        minutes=$(( minutes + BUILD_ALLOWANCE_MINUTES ))
        if [[ "$partition" == "perf" ]] && (( minutes > PERF_MAX_MINUTES )); then
            # The cold build does not fit the perf ceiling, so the cell that
            # pays it has to warm the build on bench.
            partition="bench"
        fi
    fi
    if [[ "$partition" == "perf" ]] && (( minutes > PERF_MAX_MINUTES )); then
        minutes="$PERF_MAX_MINUTES"
    fi
    if (( minutes < budget )); then
        die "time limit ${minutes}m is below the declared budget ${budget}m (check EVO2_TIME_MARGIN_MINUTES)"
    fi
    printf '%s\t%02d:%02d:00\n' "$partition" $(( minutes / 60 )) $(( minutes % 60 ))
}

record_manifest_row() {   # <cell> <manifest line>  (manifest from the caller)
    local cell="$1" line="$2" tmp="$manifest.tmp.$$" found=0 entry
    local -a lines=()
    if [[ -f "$manifest" ]]; then
        while IFS= read -r entry; do
            [[ -n "$entry" ]] || continue
            if [[ "$entry" == '#'* ]]; then
                lines+=("$entry")
            elif [[ "$(cut -f1 <<< "$entry")" == "$cell" ]]; then
                if (( found == 0 )); then
                    lines+=("$line")
                    found=1
                fi
            else
                lines+=("$entry")
            fi
        done < "$manifest"
    fi
    if (( found == 0 )); then
        (( ${#lines[@]} > 0 )) \
            || lines+=("$(printf '# cell\tjob_id\tpartition\ttime_limit\tbudget_minutes')")
        lines+=("$line")
    fi
    printf '%s\n' "${lines[@]}" > "$tmp"
    mv "$tmp" "$manifest"
}

main() {
    local run_dir="" cell_list="" list_only=0 dry_run=0 force=0
    local host_arg="${BENCH_HOST:-}" ssh_route_arg="" local_mode=0
    local -a selected=()

    while (( $# > 0 )); do
        case "$1" in
            --host) [[ $# -ge 2 && -n "$2" ]] || die "--host needs a host name"; host_arg="$2"; shift 2 ;;
            --host=*) host_arg="${1#*=}"; shift ;;
            --ssh-route) [[ $# -ge 2 && -n "$2" ]] || die "--ssh-route needs an SSH route"; ssh_route_arg="$2"; shift 2 ;;
            --ssh-route=*) ssh_route_arg="${1#*=}"; shift ;;
            --local) local_mode=1; shift ;;
            --run-dir) [[ $# -ge 2 && -n "$2" ]] || die "--run-dir needs a directory"; run_dir="$2"; shift 2 ;;
            --run-dir=*) run_dir="${1#*=}"; shift ;;
            --cells) [[ $# -ge 2 && -n "$2" ]] || die "--cells needs a list"; cell_list="$2"; shift 2 ;;
            --cells=*) cell_list="${1#*=}"; shift ;;
            --list) list_only=1; shift ;;
            --dry-run) dry_run=1; shift ;;
            --force|--resubmit) force=1; shift ;;
            -h|--help) usage; return 0 ;;
            *) die "unknown argument '$1' (try --help)" ;;
        esac
    done
    if (( force == 1 )) && [[ -z "$cell_list" ]]; then
        die "--force needs --cells <id[,id...]>; it never re-submits the whole table"
    fi

    SSH_CMD=()
    SBATCH_CMD=("${RAW_SBATCH_CMD[@]}")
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
        SBATCH_CMD=("${SSH_CMD[@]}" "${RAW_SBATCH_CMD[@]}")
    fi

    [[ -n "$REPO_DIR" ]] || die "empty EVO2_REPO_DIR"
    [[ "${RUN_ROOT:0:1}" == "/" ]] || die "EVO2_RUN_ROOT must be an absolute path ($RUN_ROOT)"

    local -a table
    if [[ -n "$cell_list" ]]; then
        IFS=, read -r -a selected <<< "$cell_list"
        mapfile -t table < <(cell_rows "${selected[@]}")
    else
        mapfile -t table < <(cells_tsv)
    fi
    (( ${#table[@]} > 0 )) || die "the cell table is empty"

    # Determine whether this run dir is cold (no cell recorded yet) so --list
    # and submission compute identical first-cell cold-build routing.
    local cold=1
    if [[ -n "$run_dir" && -f "$run_dir/manifest.tsv" ]] && grep -q '^[^#]' "$run_dir/manifest.tsv"; then
        cold=0
    fi

    # Validate every cell before submitting anything: a bad budget or an
    # unreadable table must not leave a half-submitted run behind.
    local row cell group threads suites budget partition limit base_partition note
    local list_first=1 first=0
    for row in "${table[@]}"; do
        cell="$(cut -f1 <<< "$row")"
        group="$(cut -f2 <<< "$row")"
        threads="$(cut -f3 <<< "$row")"
        suites="$(cut -f4 <<< "$row")"
        budget="$(cut -f5 <<< "$row")"
        [[ -n "$cell" && -n "$group" && -n "$suites" ]] || die "cell row '$row' is incomplete"
        [[ "$budget" =~ ^[0-9]+$ ]] && (( budget > 0 )) \
            || die "cell '$cell' has no usable declared budget ('$budget'); refusing to guess a partition"
        first=0
        if [[ "$cold" == "1" && "$list_first" == "1" ]]; then
            first=1
        fi
        base_partition="$(partition_for_budget "$budget")"
        IFS=$'\t' read -r partition limit < <(plan_cell "$budget" "$first")
        if [[ "$list_only" == "1" ]]; then
            note=""
            if [[ "$first" == "1" ]] && (( BUILD_ALLOWANCE_MINUTES > 0 )); then
                if [[ "$partition" != "$base_partition" ]]; then
                    note="cold-build (+${BUILD_ALLOWANCE_MINUTES}m, relocated ${base_partition}->${partition})"
                else
                    note="cold-build (+${BUILD_ALLOWANCE_MINUTES}m)"
                fi
            fi
            if [[ -n "$note" ]]; then
                printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$cell" "$partition" "$limit" "${budget}m" "$suites" "$note"
            else
                printf '%s\t%s\t%s\t%s\t%s\n' "$cell" "$partition" "$limit" "${budget}m" "$suites"
            fi
        fi
        list_first=0
    done
    if [[ "$list_only" == "1" ]]; then
        return 0
    fi

    if [[ -z "$run_dir" ]]; then
        run_dir="$RUN_ROOT/$(date -u +%Y%m%dT%H%M%SZ)"
    fi
    local remote_run_dir="${REMOTE_RUN_DIR_ENV:-$run_dir}"

    if [[ "$dry_run" != "1" ]]; then
        command -v "${SBATCH_CMD[0]}" >/dev/null 2>&1 \
            || die "${SBATCH_CMD[0]} is not on PATH (set EVO2_SBATCH or EVO2_SSH)"
        if (( ${#SSH_CMD[@]} > 0 )); then
            local preflight_out
            if ! preflight_out="$("${SSH_CMD[@]}" command -v "${RAW_SBATCH_CMD[0]}" 2>&1)"; then
                die "remote pre-flight failed on $RESOLVED_SSH_ROUTE (${RAW_SBATCH_CMD[0]} not available or ssh failed): $preflight_out"
            fi
            if [[ -n "$RESOLVED_HOST_NAME" ]]; then
                local observed_hostname
                if ! observed_hostname="$("${SSH_CMD[@]}" hostname 2>&1)"; then
                    die "remote pre-flight failed on $RESOLVED_SSH_ROUTE (could not read hostname): $observed_hostname"
                fi
                evo2_check_remote_hostname "$RESOLVED_HOST_NAME" "$observed_hostname" \
                    || die "remote hostname check failed on $RESOLVED_SSH_ROUTE (host '$RESOLVED_HOST_NAME' expects '$RESOLVED_EXPECTED_HOSTNAME', observed '$observed_hostname')"
            fi
        elif [[ -n "$RESOLVED_EXPECTED_HOSTNAME" ]]; then
            local observed_hostname
            if ! observed_hostname="$(evo2_local_hostname)"; then
                die "local pre-flight failed (could not read hostname)"
            fi
            evo2_check_hostname "$RESOLVED_HOST_NAME" "$observed_hostname" \
                || die "local hostname check failed (host '$RESOLVED_HOST_NAME' expects '$RESOLVED_EXPECTED_HOSTNAME', observed '$observed_hostname')"
        fi
        mkdir -p "$run_dir/logs" "$run_dir/cells" || die "cannot create $run_dir"
        if (( ${#SSH_CMD[@]} > 0 )); then
            local mkdir_out
            if ! mkdir_out="$("${SSH_CMD[@]}" mkdir -p "$remote_run_dir/logs" "$remote_run_dir/cells" 2>&1)"; then
                die "cannot create remote run dir $remote_run_dir on $RESOLVED_SSH_ROUTE: $mkdir_out"
            fi
        fi
        # Snapshot the whole table (not just the selected cells): a re-run of the
        # same run dir must see the same cell definitions.
        if [[ -f "$run_dir/cells.tsv" ]]; then
            if ! diff -q <(cells_tsv) "$run_dir/cells.tsv" >/dev/null; then
                die "$run_dir/cells.tsv differs from the current cell table; use a new run dir"
            fi
        else
            cells_tsv > "$run_dir/cells.tsv"
        fi
    fi

    # Job ids already recorded in this run dir: re-running submit_cells.sh
    # retries only what was never submitted, unless --force names the cell.
    local manifest="$run_dir/manifest.tsv"
    cold=1
    if [[ -f "$manifest" ]] && grep -q '^[^#]' "$manifest"; then
        cold=0
    fi
    local -A submitted=()
    if [[ "$dry_run" != "1" && -f "$manifest" ]]; then
        while IFS=$'\t' read -r cell _; do
            [[ -n "$cell" && "${cell:0:1}" != "#" ]] && submitted["$cell"]=1
        done < "$manifest"
    fi

    local -a argv
    local job_id first_submission=1 action
    local submitted_count=0 skipped_count=0
    for row in "${table[@]}"; do
        cell="$(cut -f1 <<< "$row")"
        group="$(cut -f2 <<< "$row")"
        threads="$(cut -f3 <<< "$row")"
        suites="$(cut -f4 <<< "$row")"
        budget="$(cut -f5 <<< "$row")"
        first=0
        if [[ "$cold" == "1" && "$first_submission" == "1" ]]; then
            first=1
        fi
        IFS=$'\t' read -r partition limit < <(plan_cell "$budget" "$first")

        if [[ -n "${submitted[$cell]:-}" && "$force" != "1" ]]; then
            echo "skip cell=$cell (already in $manifest; --force --cells $cell re-submits it)"
            skipped_count=$((skipped_count + 1))
            continue
        fi
        action="submitted"
        [[ -n "${submitted[$cell]:-}" ]] && action="resubmitted"
        if [[ "$dry_run" != "1" && "$force" == "1" ]]; then
            # A retry must not leave the previous attempt's run list behind for
            # aggregate_cells.sh; the worker truncates it again when it records.
            rm -f "$run_dir/cells/$cell.runs"
            if (( ${#SSH_CMD[@]} > 0 )); then
                "${SSH_CMD[@]}" rm -f "$remote_run_dir/cells/$cell.runs" >/dev/null 2>&1 \
                    || die "cannot remove stale remote run list $remote_run_dir/cells/$cell.runs on $RESOLVED_SSH_ROUTE"
            fi
        fi

        local export_spec="ALL,BENCHMARK_RAW_ONLY=$RAW_ONLY,EVO2_RUN_DIR=$remote_run_dir,EVO2_REPO_DIR=$REPO_DIR"
        if [[ -n "$RESOLVED_WORK_ROOT" && "$RESOLVED_WORK_ROOT" != '$HOME/work' ]]; then
            export_spec+=",BENCH_WORK_ROOT=$RESOLVED_WORK_ROOT"
        fi

        argv=("${SBATCH_CMD[@]}" --parsable
            --partition="$partition"
            --nodes=1
            --ntasks=1
            --cpus-per-task="$CPUS_PER_TASK"
            --mem="$MEM"
            --exclusive
            --time="$limit"
            --job-name="$JOB_PREFIX$cell"
            --chdir="$REPO_DIR"
            --output="$remote_run_dir/logs/$cell.%j.log"
            --export="$export_spec"
            "$REMOTE_WORKER" --cell "$cell")

        if [[ "$dry_run" == "1" ]]; then
            printf 'dry_run:'
            printf ' %q' "${argv[@]}"
            printf '\n'
            first_submission=0
            continue
        fi

        job_id="$("${argv[@]}")" || die "sbatch failed for cell '$cell'"
        job_id="${job_id%%;*}"
        [[ "$job_id" =~ ^[0-9]+$ ]] || die "sbatch returned no parsable job id for cell '$cell': '$job_id'"

        record_manifest_row "$cell" "$(printf '%s\t%s\t%s\t%s\t%s' \
            "$cell" "$job_id" "$partition" "$limit" "$budget")"
        submitted["$cell"]=1
        submitted_count=$((submitted_count + 1))
        first_submission=0
        echo "$action cell=$cell job=$job_id partition=$partition time=$limit budget=${budget}m suites=$suites"
    done

    if [[ "$dry_run" == "1" ]]; then
        echo "dry_run: ${#table[@]} cell(s); nothing submitted"
        return 0
    fi

    echo "summary: submitted=$submitted_count skipped=$skipped_count run_dir=$run_dir"
    if (( submitted_count > 0 )); then
        echo "wait:    scripts/evo2/wait_cells.sh $run_dir"
        echo "aggregate (after the wait): scripts/evo2/aggregate_cells.sh $run_dir"
    fi
    return 0
}

if [[ "${EVO2_SUBMIT_SOURCE_ONLY:-0}" != "1" ]]; then
    main "$@"
fi
