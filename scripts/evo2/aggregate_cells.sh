#!/usr/bin/env bash
# Publish the pages of a finished evo2 cell run.
#
# Each cell job records the run directories it produced in
# `$RUN_DIR/cells/<cell>.runs` (see scripts/evo2/run.sbatch). Once every cell
# has finished, this renders the pages from all of those run directories at
# once: a page is a rendering of the selected runs of one suite, so publishing
# per cell would overwrite it with that cell's thread row only.
#
# Supports two modes:
#   - Remote SSH (`EVO2_SSH` set): reads `cells/<cell>.runs` (and `manifest.tsv`
#     if not present locally) from `$EVO2_REMOTE_RUN_DIR` (default: `RUN_DIR`)
#     over SSH with `BatchMode=yes` and `ConnectTimeout`, copies each recorded
#     `data/results/...` run directory into the local checkout (`EVO2_REPO_DIR`),
#     and renders once from those local paths.
#   - Local / shared filesystem (`EVO2_SSH` unset): reads `$RUN_DIR/cells/*.runs`
#     locally and requires every recorded run directory to exist inside the
#     local checkout (`EVO2_REPO_DIR`), except a latency record under
#     `~/work/<campaign>/` (never a worker slot), which is published in place.
#
# It refuses to publish while a cell in the manifest has no run list yet (that
# cell has not finished or failed before recording), unless --allow-partial is
# given. It never submits or measures anything.
#
# Usage:
#   scripts/evo2/aggregate_cells.sh RUN_DIR [--allow-partial]
#
# Environment:
#   EVO2_REPO_DIR            local checkout root to render into (default: this clone)
#   EVO2_SSH                 ssh target of the cluster (e.g. evo2); when set,
#                            run lists and raw run directories are fetched over
#                            ssh before publishing
#   EVO2_SSH_CONNECT_TIMEOUT ssh ConnectTimeout in seconds (default: 10)
#   EVO2_SSH_OPTS            optional extra ssh flags (space-separated)
#   EVO2_REMOTE_RUN_DIR      remote run dir holding `cells/<cell>.runs` when
#                            EVO2_SSH is set (default: RUN_DIR)
#   EVO2_PYTHON              interpreter that runs scripts/publish_suite_runs.py
#                            (default: the repo .venv, else `uv run python`)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${EVO2_REPO_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
REMOTE_RUN_DIR_ENV="${EVO2_REMOTE_RUN_DIR:-}"
SSH_CONNECT_TIMEOUT="${EVO2_SSH_CONNECT_TIMEOUT:-10}"
[[ "$SSH_CONNECT_TIMEOUT" =~ ^[0-9]+$ ]] && (( SSH_CONNECT_TIMEOUT > 0 )) \
    || { echo "ERROR: EVO2_SSH_CONNECT_TIMEOUT must be a positive whole number ('$SSH_CONNECT_TIMEOUT')" >&2; exit 2; }

SSH_CMD=()
if [[ -n "${EVO2_SSH:-}" ]]; then
    SSH_CMD=(ssh -n -o BatchMode=yes -o "ConnectTimeout=$SSH_CONNECT_TIMEOUT")
    if [[ -n "${EVO2_SSH_OPTS:-}" ]]; then
        read -r -a extra_ssh_opts <<< "$EVO2_SSH_OPTS"
        SSH_CMD+=("${extra_ssh_opts[@]}")
        unset extra_ssh_opts
    fi
    SSH_CMD+=("$EVO2_SSH")
fi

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

relative_result_path() {   # <remote_or_local_run_path> -> data/results/...
    local raw="$1" rel
    case "$raw" in
        data/results/*) rel="$raw" ;;
        */data/results/*) rel="data/results/${raw#*data/results/}" ;;
        *) die "recorded run path '$raw' does not contain 'data/results/'" ;;
    esac
    rel="${rel%/}"
    if [[ -z "$rel" || "$rel" == *".."* ]]; then
        die "unsafe recorded run path '$raw'"
    fi
    printf '%s\n' "$rel"
}

read_remote_runs_file() {   # <remote_file> -> prints contents; rc 0=ok, 1=missing/empty, 2=ssh error
    local path="$1" out="" rc=0
    out="$("${SSH_CMD[@]}" cat "$path" </dev/null 2>&1)" || rc=$?
    if (( rc == 0 )); then
        if [[ -n "$out" ]]; then
            printf '%s\n' "$out"
            return 0
        fi
        return 1
    elif (( rc == 1 )) && [[ "$out" == *"No such file"* ]]; then
        return 1
    else
        printf '%s\n' "$out" >&2
        return 2
    fi
}

fetch_remote_run_dir() {   # <remote_run> <local_run>
    local remote_run="$1" local_run="$2" parent stage
    parent="$(dirname "$local_run")"
    mkdir -p "$parent"
    stage="$(mktemp -d "$parent/.fetch-stage.XXXXXX")"
    if ! "${SSH_CMD[@]}" tar -C "$remote_run" -cf - . </dev/null | tar -C "$stage" -xf -; then
        rm -rf "$stage"
        die "failed to fetch remote run directory '$remote_run' from $EVO2_SSH"
    fi
    if [[ -e "$local_run" || -L "$local_run" ]]; then
        # A retry of a partial aggregation may already have installed this
        # exact run; reuse it only when the bytes match, never overwrite.
        if [[ -d "$local_run" && ! -L "$local_run" ]] \
            && diff -qr "$stage" "$local_run" >/dev/null 2>&1; then
            rm -rf "$stage"
            return 0
        fi
        rm -rf "$stage"
        die "refusing to overwrite existing local run directory '$local_run' with remote '$remote_run'"
    fi
    # `-n -T` refuses to replace or nest into a destination that appeared
    # after the check; a skipped no-clobber move leaves $stage in place.
    if ! mv -n -T "$stage" "$local_run" 2>/dev/null || [[ -e "$stage" || -L "$stage" ]]; then
        rm -rf "$stage"
        die "refusing to overwrite existing local run directory '$local_run' with remote '$remote_run'"
    fi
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
    [[ -d "$REPO_DIR" ]] || die "EVO2_REPO_DIR=$REPO_DIR is not a directory"
    local repo_real home_real
    repo_real="$(cd "$REPO_DIR" && pwd -P)"
    home_real="$(realpath -m -- "$HOME")"

    local remote_run_dir="${REMOTE_RUN_DIR_ENV:-$run_dir}"
    local manifest_content=""
    local manifest="$run_dir/manifest.tsv"
    if (( ${#SSH_CMD[@]} > 0 )); then
        command -v ssh >/dev/null 2>&1 || die "ssh is not on PATH"
        if [[ -r "$manifest" ]]; then
            manifest_content="$(cat "$manifest")"
        else
            local remote_manifest="$remote_run_dir/manifest.tsv"
            if ! manifest_content="$("${SSH_CMD[@]}" cat "$remote_manifest" </dev/null 2>&1)"; then
                die "$manifest is not readable locally and remote $remote_manifest could not be read on $EVO2_SSH: $manifest_content"
            fi
        fi
    else
        [[ -r "$manifest" ]] || die "$manifest is not readable (nothing submitted?)"
        manifest_content="$(cat "$manifest")"
    fi

    local -a missing=() run_dirs=()
    local cell job partition limit budget runs_file run runs_text rc
    local cells=0
    while IFS=$'\t' read -r cell job partition limit budget; do
        [[ -n "$cell" && "${cell:0:1}" != "#" ]] || continue
        cells=$((cells + 1))
        if (( ${#SSH_CMD[@]} > 0 )); then
            runs_file="$remote_run_dir/cells/$cell.runs"
            rc=0
            runs_text="$(read_remote_runs_file "$runs_file")" || rc=$?
            if (( rc == 2 )); then
                die "failed reading remote run list $runs_file on $EVO2_SSH"
            elif (( rc != 0 )); then
                missing+=("$cell")
                continue
            fi
            while IFS= read -r run; do
                [[ -n "$run" ]] || continue
                local rel local_run
                rel="$(relative_result_path "$run")"
                local_run="$repo_real/$rel"
                if [[ "$cell" == latency ]]; then
                    local_run="$HOME/work/tenferro-latency-import/$rel"
                fi
                fetch_remote_run_dir "$run" "$local_run"
                run_dirs+=("$local_run")
            done <<< "$runs_text"
        else
            runs_file="$run_dir/cells/$cell.runs"
            if [[ ! -s "$runs_file" ]]; then
                missing+=("$cell")
                continue
            fi
            while IFS= read -r run; do
                [[ -n "$run" ]] || continue
                local candidate resolved
                if [[ "${run:0:1}" == "/" ]]; then
                    candidate="$run"
                else
                    candidate="$repo_real/$run"
                fi
                if [[ ! -d "$candidate" ]]; then
                    die "recorded run directory '$run' does not exist locally (shared checkout path required without EVO2_SSH; set EVO2_SSH to fetch from the cluster)"
                fi
                resolved="$(cd "$candidate" && pwd -P)"
                if [[ "$cell" == latency && "$resolved" == "$home_real/work/workers/"* ]]; then
                    die "recorded latency run directory '$run' is inside a worker slot; record under ~/work/<campaign>/ instead"
                fi
                if [[ "$cell" == latency \
                    && "$resolved" == "$home_real/work/"*/data/results/*/cpu/latency/* \
                    && "$resolved" != "$repo_real" \
                    && "$resolved" != "$repo_real/"* ]]; then
                    run_dirs+=("$resolved")
                    continue
                fi
                if [[ "$resolved" != "$repo_real/"* ]]; then
                    die "recorded run directory '$run' is outside local repo '$repo_real' (shared checkout path required without EVO2_SSH; set EVO2_SSH to fetch from the cluster)"
                fi
                run_dirs+=("$resolved")
            done < "$runs_file"
        fi
    done <<< "$manifest_content"
    (( cells > 0 )) || die "$manifest lists no cells"

    if (( ${#missing[@]} > 0 )) && (( allow_partial == 0 )); then
        die "no run list for: ${missing[*]} (that cell did not record its runs; use --allow-partial to publish the rest)"
    fi
    (( ${#run_dirs[@]} > 0 )) || die "no recorded run directories under $run_dir/cells"

    cd "$repo_real"
    local -a python=()
    if [[ -n "${EVO2_PYTHON:-}" ]]; then
        IFS=' ' read -r -a python <<< "$EVO2_PYTHON"
    elif [[ -x "$repo_real/.venv/bin/python" ]]; then
        python=("$repo_real/.venv/bin/python")
    else
        python=(uv run --project "$repo_real" python)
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
