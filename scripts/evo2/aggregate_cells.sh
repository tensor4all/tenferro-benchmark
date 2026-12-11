#!/usr/bin/env bash
# Publish the pages of a finished evo2 cell run.
#
# Each cell job records the run directories it produced in
# `$RUN_DIR/cells/<cell>.runs` (see scripts/evo2/run.sbatch). Once every cell
# has finished, this renders the pages from all of those run directories at
# once: a page is a rendering of the selected runs of one suite, so publishing
# per cell would overwrite it with that cell's thread row only.
#
# It refuses to publish while a cell in the manifest has no run list yet (that
# cell has not finished or failed before recording), unless --allow-partial is
# given. It never submits or measures anything.
#
# Usage:
#   scripts/evo2/aggregate_cells.sh RUN_DIR [--allow-partial]
#
# Environment:
#   EVO2_PYTHON   interpreter that runs scripts/publish_suite_runs.py
#                 (default: the repo .venv, else `uv run python`)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

usage() {
    cat <<'EOF'
usage: scripts/evo2/aggregate_cells.sh RUN_DIR [--allow-partial]

  RUN_DIR          run dir written by submit_cells.sh (manifest.tsv + cells/*.runs)
  --allow-partial  publish the cells that recorded runs even when others did not
EOF
}

die() {
    echo "ERROR: $*" >&2
    exit 2
}

main() {
    local run_dir="" allow_partial=0
    while (( $# > 0 )); do
        case "$1" in
            --allow-partial) allow_partial=1; shift ;;
            -h|--help) usage; return 0 ;;
            -*) die "unknown argument '$1' (try --help)" ;;
            *) [[ -z "$run_dir" ]] || die "only one run dir may be given"; run_dir="$1"; shift ;;
        esac
    done
    [[ -n "$run_dir" ]] || die "give the run dir submit_cells.sh printed"
    local manifest="$run_dir/manifest.tsv"
    [[ -r "$manifest" ]] || die "$manifest is not readable (nothing submitted?)"

    local -a missing=() run_dirs=()
    local cell job partition limit budget runs_file run
    local cells=0
    while IFS=$'\t' read -r cell job partition limit budget; do
        [[ -n "$cell" && "${cell:0:1}" != "#" ]] || continue
        cells=$((cells + 1))
        runs_file="$run_dir/cells/$cell.runs"
        if [[ ! -s "$runs_file" ]]; then
            missing+=("$cell")
            continue
        fi
        while IFS= read -r run; do
            [[ -n "$run" ]] || continue
            run_dirs+=("$run")
        done < "$runs_file"
    done < "$manifest"
    (( cells > 0 )) || die "$manifest lists no cells"

    if (( ${#missing[@]} > 0 )) && (( allow_partial == 0 )); then
        die "no run list for: ${missing[*]} (that cell did not record its runs; use --allow-partial to publish the rest)"
    fi
    (( ${#run_dirs[@]} > 0 )) || die "no recorded run directories under $run_dir/cells"

    cd "$REPO_DIR"
    local -a python=()
    if [[ -n "${EVO2_PYTHON:-}" ]]; then
        IFS=' ' read -r -a python <<< "$EVO2_PYTHON"
    elif [[ -x "$REPO_DIR/.venv/bin/python" ]]; then
        python=("$REPO_DIR/.venv/bin/python")
    else
        python=(uv run --project "$REPO_DIR" python)
    fi
    (( ${#python[@]} > 0 )) || die "empty EVO2_PYTHON"

    echo "aggregate: ${#run_dirs[@]} run director(ies) from $cells cell(s) in $run_dir" >&2
    if (( ${#missing[@]} > 0 )); then
        echo "WARNING: publishing without ${missing[*]} (--allow-partial)" >&2
    fi
    "${python[@]}" scripts/publish_suite_runs.py "${run_dirs[@]}"
}

if [[ "${EVO2_AGGREGATE_SOURCE_ONLY:-0}" != "1" ]]; then
    main "$@"
fi
