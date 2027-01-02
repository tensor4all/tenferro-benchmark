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
#   - Remote SSH (the default, or when `EVO2_SSH` is set): reads
#     `cells/<cell>.runs` (and `manifest.tsv` if not present locally) from
#     `$EVO2_REMOTE_RUN_DIR` (default: `RUN_DIR`) over SSH with `BatchMode=yes`
#     and `ConnectTimeout`, copies each recorded `data/results/...` run
#     directory into the local checkout (`EVO2_REPO_DIR`), and renders once
#     from those local paths.
#   - Local / shared filesystem (`--local`, or `EVO2_SSH=""` on the default
#     evo2 target with no explicit `--host`/`--ssh-route`; another host keeps
#     SSH unless `--local` is given): reads `$RUN_DIR/cells/*.runs` locally and requires every
#     recorded run directory to exist inside the local checkout
#     (`EVO2_REPO_DIR`), except a latency record under `~/work/<campaign>/`
#     (never a worker slot), which is published in place.
#
# It refuses to publish while a cell in the manifest has no run list yet (that
# cell has not finished or failed before recording), unless --allow-partial is
# given. It never submits or measures anything.
#
# Usage:
#   scripts/evo2/aggregate_cells.sh [--host NAME] [--ssh-route ROUTE] [--local]
#                                   RUN_DIR [--allow-partial]
#
# Environment:
#   BENCH_HOST               default for --host (short name in hosts.yaml)
#   BENCH_WORK_ROOT          override the host table's work root for latency
#                            run discovery and import
#   EVO2_REPO_DIR            local checkout root to render into (default: this clone)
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
#   EVO2_REMOTE_RUN_DIR      remote run dir holding `cells/<cell>.runs` in
#                            remote mode (default: RUN_DIR)
#   EVO2_PYTHON              interpreter that runs scripts/publish_suite_runs.py
#                            (default: the repo .venv, else `uv run python`)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/evo2/host_env.sh
source "$SCRIPT_DIR/host_env.sh"
REPO_DIR="${EVO2_REPO_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
REMOTE_RUN_DIR_ENV="${EVO2_REMOTE_RUN_DIR:-}"
SSH_CONNECT_TIMEOUT="${EVO2_SSH_CONNECT_TIMEOUT:-10}"
[[ "$SSH_CONNECT_TIMEOUT" =~ ^[0-9]+$ ]] && (( SSH_CONNECT_TIMEOUT > 0 )) \
    || { echo "ERROR: EVO2_SSH_CONNECT_TIMEOUT must be a positive whole number ('$SSH_CONNECT_TIMEOUT')" >&2; exit 2; }

SSH_CMD=()
RESOLVED_HOST_NAME=""
RESOLVED_SSH_ROUTE=""
RESOLVED_EXPECTED_HOSTNAME=""
RESOLVED_WORK_ROOT=""
RESOLVED_WORK_ROOT_EXPANDED=""

usage() {
    cat <<'EOF'
usage: scripts/evo2/aggregate_cells.sh [--host NAME] [--ssh-route ROUTE] [--local]
                                       RUN_DIR [--allow-partial]

  --host NAME        bench host short name from campaign_toolkit/hosts.yaml
  --ssh-route ROUTE  override SSH route (overrides --host and EVO2_SSH)
  --local            read runs locally without SSH
  RUN_DIR            run dir written by submit_cells.sh (manifest.tsv + cells/*.runs)
  --allow-partial    publish the cells that recorded runs even when others did not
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
        die "failed to fetch remote run directory '$remote_run' from $RESOLVED_SSH_ROUTE"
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
    local host_arg="${BENCH_HOST:-}" ssh_route_arg="" local_mode=0
    while (( $# > 0 )); do
        case "$1" in
            --host) [[ $# -ge 2 && -n "$2" ]] || die "--host needs a host name"; host_arg="$2"; shift 2 ;;
            --host=*) host_arg="${1#*=}"; shift ;;
            --ssh-route) [[ $# -ge 2 && -n "$2" ]] || die "--ssh-route needs an SSH route"; ssh_route_arg="$2"; shift 2 ;;
            --ssh-route=*) ssh_route_arg="${1#*=}"; shift ;;
            --local) local_mode=1; shift ;;
            --allow-partial) allow_partial=1; shift ;;
            -h|--help) usage; return 0 ;;
            -*) die "unknown argument '$1' (try --help)" ;;
            *) [[ -z "$run_dir" ]] || die "only one run dir may be given"; run_dir="$1"; shift ;;
        esac
    done
    [[ -n "$run_dir" ]] || die "give the run dir submit_cells.sh printed"
    [[ -d "$REPO_DIR" ]] || die "EVO2_REPO_DIR=$REPO_DIR is not a directory"

    SSH_CMD=()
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
        SSH_CMD=(ssh -n -o BatchMode=yes -o "ConnectTimeout=$SSH_CONNECT_TIMEOUT")
        if [[ -n "${EVO2_SSH_OPTS:-}" ]]; then
            read -r -a extra_ssh_opts <<< "$EVO2_SSH_OPTS"
            SSH_CMD+=("${extra_ssh_opts[@]}")
            unset extra_ssh_opts
        fi
        SSH_CMD+=("$RESOLVED_SSH_ROUTE")
    fi

    local repo_real work_root_expanded work_root_real
    repo_real="$(cd "$REPO_DIR" && pwd -P)"
    work_root_expanded="${BENCH_WORK_ROOT:-$RESOLVED_WORK_ROOT_EXPANDED}"
    work_root_expanded="${work_root_expanded/#\~\//$HOME/}"
    work_root_expanded="${work_root_expanded/#\$HOME\//$HOME/}"
    work_root_real="$(realpath -m -- "$work_root_expanded")"

    local remote_run_dir="${REMOTE_RUN_DIR_ENV:-$run_dir}"
    local manifest_content=""
    local manifest="$run_dir/manifest.tsv"
    if (( ${#SSH_CMD[@]} > 0 )); then
        command -v ssh >/dev/null 2>&1 || die "ssh is not on PATH"
        if [[ -n "$RESOLVED_HOST_NAME" ]]; then
            local observed_hostname
            if ! observed_hostname="$("${SSH_CMD[@]}" hostname </dev/null 2>&1)"; then
                die "remote pre-flight failed on $RESOLVED_SSH_ROUTE (could not read hostname): $observed_hostname"
            fi
            evo2_check_remote_hostname "$RESOLVED_HOST_NAME" "$observed_hostname" \
                || die "remote hostname check failed on $RESOLVED_SSH_ROUTE (host '$RESOLVED_HOST_NAME' expects '$RESOLVED_EXPECTED_HOSTNAME', observed '$observed_hostname')"
        fi
        if [[ -r "$manifest" ]]; then
            manifest_content="$(cat "$manifest")"
        else
            local remote_manifest="$remote_run_dir/manifest.tsv"
            if ! manifest_content="$("${SSH_CMD[@]}" cat "$remote_manifest" </dev/null 2>&1)"; then
                die "$manifest is not readable locally and remote $remote_manifest could not be read on $RESOLVED_SSH_ROUTE: $manifest_content"
            fi
        fi
    else
        if [[ -n "$RESOLVED_EXPECTED_HOSTNAME" ]]; then
            local observed_hostname
            if ! observed_hostname="$(evo2_local_hostname)"; then
                die "local pre-flight failed (could not read hostname)"
            fi
            evo2_check_hostname "$RESOLVED_HOST_NAME" "$observed_hostname" \
                || die "local hostname check failed (host '$RESOLVED_HOST_NAME' expects '$RESOLVED_EXPECTED_HOSTNAME', observed '$observed_hostname')"
        fi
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
                die "failed reading remote run list $runs_file on $RESOLVED_SSH_ROUTE"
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
                    local_run="$work_root_expanded/tenferro-latency-import/$rel"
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
                if [[ "$cell" == latency && "$resolved" == "$work_root_real/workers/"* ]]; then
                    die "recorded latency run directory '$run' is inside a worker slot; record under ~/work/<campaign>/ instead"
                fi
                if [[ "$cell" == latency \
                    && "$resolved" == "$work_root_real/"*/data/results/*/cpu/latency/* \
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
