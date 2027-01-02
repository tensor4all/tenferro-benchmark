#!/usr/bin/env bash
# Shared bench-host lookup helper for scripts/evo2/*.sh.
#
# Resolves host settings from campaign_toolkit/hosts.yaml via
# scripts/evo2/bench_host.py without hard-coding `evo2` or `$HOME/work`.

_evo2_host_helper_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_evo2_host_repo_root="$(cd "$_evo2_host_helper_dir/../.." && pwd)"

evo2_toolkit_python() {
    if [[ -n "${BENCH_TOOLKIT_PYTHON:-}" ]]; then
        printf '%s\n' "$BENCH_TOOLKIT_PYTHON"
        return 0
    fi
    if [[ -x "$_evo2_host_repo_root/.venv/bin/python" ]]; then
        printf '%s\n' "$_evo2_host_repo_root/.venv/bin/python"
        return 0
    fi
    if command -v python3 >/dev/null 2>&1 \
        && python3 -c 'import campaign_toolkit.hosts' >/dev/null 2>&1; then
        command -v python3
        return 0
    fi
    if command -v uv >/dev/null 2>&1; then
        printf 'uv\trun\t--project\t%s\tpython\n' "$_evo2_host_repo_root"
        return 0
    fi
    echo "ERROR: cannot find a Python interpreter with campaign_toolkit installed (run: uv sync)" >&2
    return 2
}

_evo2_run_bench_host() {
    local py_spec
    py_spec="$(evo2_toolkit_python)" || return 2
    local -a py_cmd=()
    IFS=$'\t' read -r -a py_cmd <<< "$py_spec"
    "${py_cmd[@]}" "$_evo2_host_helper_dir/bench_host.py" "$@"
}

evo2_resolve_host() {   # <host_name_or_empty> <ssh_route_or_empty>
    local host_arg="${1:-}" route_arg="${2:-}"
    local -a args=(--format lines)
    if [[ -n "$host_arg" ]]; then
        args+=(--host "$host_arg")
    fi
    if [[ -n "$route_arg" ]]; then
        args+=(--ssh-route "$route_arg")
    fi
    local out
    out="$(_evo2_run_bench_host "${args[@]}")" || return $?
    {
        IFS= read -r RESOLVED_HOST_NAME
        IFS= read -r RESOLVED_SSH_ROUTE
        IFS= read -r RESOLVED_EXPECTED_HOSTNAME
        IFS= read -r RESOLVED_WORK_ROOT
        IFS= read -r RESOLVED_WORK_ROOT_EXPANDED
    } <<< "$out"
}

evo2_check_hostname() {   # <host_name> <observed_hostname>
    local host_name="$1" observed="$2"
    _evo2_run_bench_host --host "$host_name" --check-hostname "$observed" >/dev/null
}

evo2_check_remote_hostname() {   # <host_name> <observed_hostname>
    evo2_check_hostname "$1" "$2"
}

evo2_local_hostname() {
    hostname 2>/dev/null || uname -n
}
