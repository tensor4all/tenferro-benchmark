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
#     per cell, with `--exclusive`, one node, one task and 32 CPUs so the
#     allocation is the whole node whichever partition the cell lands on.
#   - `manifest.tsv` in the run dir records cell -> job id, partition, time limit
#     and budget. `cells.tsv` is the table the run used. Re-running the same run
#     dir submits only the cells the manifest does not list yet.
#
# It never runs a measurement, never touches data/ or result/, and does not
# need to run on evo2 itself: `sbatch` has to be the cluster's.
#
# Usage:
#   scripts/evo2/submit_cells.sh [--run-dir DIR] [--cells id[,id...]] [--list]
#                                [--dry-run]
#
#   --run-dir DIR   run directory (default: $EVO2_RUN_ROOT/<UTC timestamp>,
#                   EVO2_RUN_ROOT defaults to $HOME/evo2-runs)
#   --cells LIST    submit only these cells, in the given order (default: all)
#   --list          print the cell table with its partition and time limit
#   --dry-run       print the sbatch command of each cell without submitting
#
# Environment:
#   EVO2_REPO_DIR            repo checkout to submit from (default: this clone)
#   EVO2_RUN_ROOT            parent of the default run dir (default: $HOME/evo2-runs)
#   EVO2_CELLS               read the cell table from this TSV file instead of
#                            the worker (tests and experiments only)
#   EVO2_PERF_MAX_MINUTES    perf partition limit (default: 30)
#   EVO2_TIME_MARGIN_MINUTES margin added to the declared budget (default: 10)
#   BENCHMARK_RAW_ONLY       passed through (default: 1: a cell records its runs
#                            and aggregate_cells.sh renders the pages once every
#                            cell is in, so no cell publishes a partial page)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${EVO2_REPO_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
WORKER="$SCRIPT_DIR/run.sbatch"
RUN_ROOT="${EVO2_RUN_ROOT:-$HOME/evo2-runs}"
PERF_MAX_MINUTES="${EVO2_PERF_MAX_MINUTES:-30}"
TIME_MARGIN_MINUTES="${EVO2_TIME_MARGIN_MINUTES:-10}"
RAW_ONLY="${BENCHMARK_RAW_ONLY:-1}"

usage() {
    cat <<'EOF'
usage: scripts/evo2/submit_cells.sh [--run-dir DIR] [--cells id[,id...]]
                                     [--list] [--dry-run]

  --run-dir DIR   run directory (default: $EVO2_RUN_ROOT/<UTC timestamp>,
                  EVO2_RUN_ROOT defaults to $HOME/evo2-runs)
  --cells LIST    submit only these cells, in the given order (default: all)
  --list          print the cell table with partition, time limit and suites
  --dry-run       print the sbatch command of each cell without submitting

Environment: EVO2_REPO_DIR, EVO2_RUN_ROOT, EVO2_CELLS, EVO2_PERF_MAX_MINUTES,
EVO2_TIME_MARGIN_MINUTES, BENCHMARK_RAW_ONLY (see the file header).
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

time_limit_for() {   # <partition> <budget minutes>
    local partition="$1" budget="$2" minutes
    minutes=$(( budget + TIME_MARGIN_MINUTES ))
    if [[ "$partition" == "perf" ]] && (( minutes > PERF_MAX_MINUTES )); then
        minutes="$PERF_MAX_MINUTES"
    fi
    if (( minutes < budget )); then
        die "time limit ${minutes}m is below the declared budget ${budget}m (check EVO2_TIME_MARGIN_MINUTES)"
    fi
    printf '%02d:%02d:00\n' $(( minutes / 60 )) $(( minutes % 60 ))
}

main() {
    local run_dir="" cell_list="" list_only=0 dry_run=0
    local -a selected=()

    while (( $# > 0 )); do
        case "$1" in
            --run-dir) [[ $# -ge 2 && -n "$2" ]] || die "--run-dir needs a directory"; run_dir="$2"; shift 2 ;;
            --run-dir=*) run_dir="${1#*=}"; shift ;;
            --cells) [[ $# -ge 2 && -n "$2" ]] || die "--cells needs a list"; cell_list="$2"; shift 2 ;;
            --cells=*) cell_list="${1#*=}"; shift ;;
            --list) list_only=1; shift ;;
            --dry-run) dry_run=1; shift ;;
            -h|--help) usage; return 0 ;;
            *) die "unknown argument '$1' (try --help)" ;;
        esac
    done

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

    # Validate every cell before submitting anything: a bad budget or an
    # unreadable table must not leave a half-submitted run behind.
    local row cell group threads suites budget partition limit
    for row in "${table[@]}"; do
        cell="$(cut -f1 <<< "$row")"
        group="$(cut -f2 <<< "$row")"
        threads="$(cut -f3 <<< "$row")"
        suites="$(cut -f4 <<< "$row")"
        budget="$(cut -f5 <<< "$row")"
        [[ -n "$cell" && -n "$group" && -n "$suites" ]] || die "cell row '$row' is incomplete"
        [[ "$budget" =~ ^[0-9]+$ ]] && (( budget > 0 )) \
            || die "cell '$cell' has no usable declared budget ('$budget'); refusing to guess a partition"
        partition="$(partition_for_budget "$budget")"
        limit="$(time_limit_for "$partition" "$budget")"
        if [[ "$list_only" == "1" ]]; then
            printf '%s\t%s\t%s\t%s\t%s\n' "$cell" "$partition" "$limit" "${budget}m" "$suites"
        fi
    done
    if [[ "$list_only" == "1" ]]; then
        return 0
    fi

    if [[ "$dry_run" != "1" ]]; then
        command -v sbatch >/dev/null 2>&1 || die "sbatch is not on PATH"
    fi

    if [[ -z "$run_dir" ]]; then
        run_dir="$RUN_ROOT/$(date -u +%Y%m%dT%H%M%SZ)"
    fi
    if [[ "$dry_run" != "1" ]]; then
        mkdir -p "$run_dir/logs" "$run_dir/cells" || die "cannot create $run_dir"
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
    # retries only what was never submitted.
    local manifest="$run_dir/manifest.tsv"
    local -A submitted=()
    if [[ "$dry_run" != "1" && -f "$manifest" ]]; then
        while IFS=$'\t' read -r cell _; do
            [[ -n "$cell" && "${cell:0:1}" != "#" ]] && submitted["$cell"]=1
        done < "$manifest"
    fi

    local -a argv
    local job_id
    local submitted_count=0 skipped_count=0
    for row in "${table[@]}"; do
        cell="$(cut -f1 <<< "$row")"
        group="$(cut -f2 <<< "$row")"
        threads="$(cut -f3 <<< "$row")"
        suites="$(cut -f4 <<< "$row")"
        budget="$(cut -f5 <<< "$row")"
        partition="$(partition_for_budget "$budget")"
        limit="$(time_limit_for "$partition" "$budget")"

        if [[ -n "${submitted[$cell]:-}" ]]; then
            echo "skip cell=$cell (already in $manifest)"
            skipped_count=$((skipped_count + 1))
            continue
        fi

        argv=(sbatch --parsable
            --partition="$partition"
            --nodes=1
            --ntasks=1
            --cpus-per-task=32
            --exclusive
            --time="$limit"
            --job-name="tenferro-evo2-$cell"
            --chdir="$REPO_DIR"
            --output="$run_dir/logs/$cell.%j.log"
            --export="ALL,BENCHMARK_RAW_ONLY=$RAW_ONLY,EVO2_RUN_DIR=$run_dir"
            "$WORKER" --cell "$cell")

        if [[ "$dry_run" == "1" ]]; then
            printf 'dry_run:'
            printf ' %q' "${argv[@]}"
            printf '\n'
            continue
        fi

        job_id="$("${argv[@]}")" || die "sbatch failed for cell '$cell'"
        job_id="${job_id%%;*}"
        [[ "$job_id" =~ ^[0-9]+$ ]] || die "sbatch returned no parsable job id for cell '$cell': '$job_id'"

        if [[ ! -s "$manifest" || "$(head -n1 "$manifest")" != "# cell"* ]]; then
            printf '# cell\tjob_id\tpartition\ttime_limit\tbudget_minutes\n' >> "$manifest"
        fi
        printf '%s\t%s\t%s\t%s\t%s\n' "$cell" "$job_id" "$partition" "$limit" "$budget" >> "$manifest"
        submitted["$cell"]=1
        submitted_count=$((submitted_count + 1))
        echo "submitted cell=$cell job=$job_id partition=$partition time=$limit budget=${budget}m suites=$suites"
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
