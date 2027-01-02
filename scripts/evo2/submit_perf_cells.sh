#!/usr/bin/env bash
# Submit the perf attribution cells for tenferro-rs#3148, one Slurm job
# per cell (`--exclusive`, partition `perf`). The bench host (SSH route,
# expected hostname, and work root) comes from campaign_toolkit/hosts.yaml
# (default: evo2); pass --host <name> or --ssh-route <route> to target another
# host, or --local / EVO2_SSH="" (with no explicit --host/--ssh-route) for
# local execution on the default evo2 target; another host keeps SSH unless
# --local is given.
#
# Usage:
#   scripts/evo2/submit_perf_cells.sh [--host NAME] [--ssh-route ROUTE] [--local]
#                                     [--list] [--cells id[,id...]] [--dry-run]
#
# Environment:
#   BENCH_HOST        default for --host (short name in campaign_toolkit/hosts.yaml)
#   EVO2_SSH          ssh route override for evo2 (set to empty for local on
#                     the default evo2 target; another host keeps SSH unless
#                     --local is given; an unregistered alias resolves to evo2 and checks
#                     EVO-X2; a value matching another table host's name or
#                     alias selects that host; another host via an
#                     unregistered alias needs --host <name> --ssh-route
#                     <alias> or that host's ssh_route_env, e.g. EVO3_SSH
#                     with --host evo3)
#   EVO2_REPO_DIR     benchmark checkout on the cluster (default: this clone)
#   EVO2_PERF_ROOT    campaign results root on the cluster
#                     (default: <host work_root>/p147-3148)
#   TENFERRO_REF      tenferro-rs full commit sha (default: resolved in the job
#                     from the harness build pin; forwarded to every job)
#   EVO2_PERF_TIME    Slurm time limit (default: 00:30:00)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/evo2/host_env.sh
source "$SCRIPT_DIR/host_env.sh"
REPO_DIR="${EVO2_REPO_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
TIME_LIMIT="${EVO2_PERF_TIME:-00:30:00}"
TENFERRO_REF="${TENFERRO_REF:-}"
HOST_ARG="${BENCH_HOST:-}"
SSH_ROUTE_ARG=""
LOCAL_MODE=0
CELLS_ARG=""
DRY_RUN=0

if [[ -n "$TENFERRO_REF" && ! "$TENFERRO_REF" =~ ^[0-9a-f]{40}$ ]]; then
    echo "ERROR: TENFERRO_REF must be a full 40-hex commit sha, got '$TENFERRO_REF'" >&2
    exit 2
fi
PIN_EXPORT=""
if [[ -n "$TENFERRO_REF" ]]; then
    PIN_EXPORT=",TENFERRO_REF=$TENFERRO_REF"
fi

usage() {
    echo "usage: scripts/evo2/submit_perf_cells.sh [--host NAME] [--ssh-route ROUTE] [--local] [--list] [--cells id[,id...]] [--dry-run]"
}

while (( $# > 0 )); do
    case "$1" in
        --host) [[ $# -ge 2 && -n "$2" ]] || { echo "ERROR: --host needs a host name" >&2; exit 2; }; HOST_ARG="$2"; shift 2 ;;
        --host=*) HOST_ARG="${1#*=}"; shift ;;
        --ssh-route) [[ $# -ge 2 && -n "$2" ]] || { echo "ERROR: --ssh-route needs an SSH route" >&2; exit 2; }; SSH_ROUTE_ARG="$2"; shift 2 ;;
        --ssh-route=*) SSH_ROUTE_ARG="${1#*=}"; shift ;;
        --local) LOCAL_MODE=1; shift ;;
        --list) "$SCRIPT_DIR/perf_attribution.sbatch" --list-cells; exit 0 ;;
        --cells) CELLS_ARG="$2"; shift 2 ;;
        --cells=*) CELLS_ARG="${1#*=}"; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument '$1'" >&2; usage >&2; exit 2 ;;
    esac
done

EFFECTIVE_ROUTE="$SSH_ROUTE_ARG"
if [[ -z "$EFFECTIVE_ROUTE" && -z "$HOST_ARG" && -n "${EVO2_SSH:-}" ]]; then
    EFFECTIVE_ROUTE="${EVO2_SSH:-}"
fi
evo2_resolve_host "$HOST_ARG" "$EFFECTIVE_ROUTE" || exit $?
if (( LOCAL_MODE == 1 )); then
    SSH_TARGET=""
elif [[ -z "$SSH_ROUTE_ARG" && "$RESOLVED_HOST_NAME" == "evo2" \
        && "${EVO2_SSH+set}" == "set" && -z "${EVO2_SSH}" ]]; then
    SSH_TARGET=""
else
    SSH_TARGET="$RESOLVED_SSH_ROUTE"
fi
ROOT="${EVO2_PERF_ROOT:-$RESOLVED_WORK_ROOT_EXPANDED/p147-3148}"

remote() {
    if [[ -n "$SSH_TARGET" ]]; then
        ssh -o BatchMode=yes -o ConnectTimeout=10 "$SSH_TARGET" "$@"
    else
        bash -c "$1"
    fi
}

if [[ -n "$CELLS_ARG" ]]; then
    IFS=',' read -r -a CELLS <<< "$CELLS_ARG"
else
    mapfile -t CELLS < <("$SCRIPT_DIR/perf_attribution.sbatch" --list-cells | cut -f1)
fi

# Validate names locally before touching the cluster.
known="$("$SCRIPT_DIR/perf_attribution.sbatch" --list-cells | cut -f1)"
for cell in "${CELLS[@]}"; do
    grep -qx "$cell" <<< "$known" || { echo "ERROR: unknown cell '$cell'" >&2; exit 2; }
done

if (( DRY_RUN )); then
    for cell in "${CELLS[@]}"; do
        printf 'sbatch --parsable --exclusive --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --time=%s --chdir=%s --export=ALL,EVO2_PERF_ROOT=%s,EVO2_REPO_DIR=%s%s %s/scripts/evo2/perf_attribution.sbatch --cell %s\n' \
            "$TIME_LIMIT" "$REPO_DIR" "$ROOT" "$REPO_DIR" "$PIN_EXPORT" "$REPO_DIR" "$cell"
    done
    exit 0
fi

if [[ -n "$SSH_TARGET" && -n "$RESOLVED_HOST_NAME" ]]; then
    observed_hostname="$(remote hostname)" \
        || { echo "ERROR: remote hostname check failed on $SSH_TARGET" >&2; exit 2; }
    evo2_check_remote_hostname "$RESOLVED_HOST_NAME" "$observed_hostname" \
        || { echo "ERROR: remote hostname check failed on $SSH_TARGET (host '$RESOLVED_HOST_NAME' expects '$RESOLVED_EXPECTED_HOSTNAME', observed '$observed_hostname')" >&2; exit 2; }
elif [[ -n "$RESOLVED_EXPECTED_HOSTNAME" ]]; then
    observed_hostname="$(evo2_local_hostname)" \
        || { echo "ERROR: local hostname check failed (could not read hostname)" >&2; exit 2; }
    evo2_check_hostname "$RESOLVED_HOST_NAME" "$observed_hostname" \
        || { echo "ERROR: local hostname check failed (host '$RESOLVED_HOST_NAME' expects '$RESOLVED_EXPECTED_HOSTNAME', observed '$observed_hostname')" >&2; exit 2; }
fi

remote "mkdir -p '$ROOT/run/logs' '$ROOT/cells'"
for cell in "${CELLS[@]}"; do
    cmd="cd '$REPO_DIR' && sbatch --parsable --exclusive --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --time='$TIME_LIMIT' --chdir='$REPO_DIR' --job-name='tenferro-perf3148-$cell' --output='$ROOT/run/logs/tenferro-perf3148-$cell.%j.log' --export=ALL,EVO2_PERF_ROOT='$ROOT',EVO2_REPO_DIR='$REPO_DIR'$PIN_EXPORT scripts/evo2/perf_attribution.sbatch --cell $cell"
    job_id="$(remote "$cmd" | awk -F';' '{print $1}')"
    [[ "$job_id" =~ ^[0-9]+$ ]] || { echo "ERROR: sbatch for $cell returned '$job_id'" >&2; exit 1; }
    printf '%s\t%s\n' "$cell" "$job_id" | remote "cat >> '$ROOT/submitted.tsv'"
    printf 'submitted\t%s\t%s\n' "$cell" "$job_id"
done
