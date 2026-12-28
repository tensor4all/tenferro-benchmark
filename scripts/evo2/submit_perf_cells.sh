#!/usr/bin/env bash
# Submit the evo2 perf attribution cells for tenferro-rs#3148, one Slurm job
# per cell (`--exclusive`, partition `perf`). The driver can run on the
# submitting host; with EVO2_SSH=evo2 it calls ssh for every sbatch/scontrol.
#
# Usage:
#   scripts/evo2/submit_perf_cells.sh [--list] [--cells id[,id...]] [--dry-run]
#
# Environment:
#   EVO2_SSH          ssh target (default: evo2; set to empty for local)
#   EVO2_REPO_DIR     benchmark checkout on the cluster (default: this clone)
#   EVO2_PERF_ROOT    campaign results root on the cluster
#                     (default: $HOME/work/p147-3148)
#   TENFERRO_REF      tenferro-rs full commit sha (default: resolved in the job
#                     from the harness build pin; forwarded to every job)
#   EVO2_PERF_TIME    Slurm time limit (default: 00:30:00)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${EVO2_REPO_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
ROOT="${EVO2_PERF_ROOT:-$HOME/work/p147-3148}"
SSH_TARGET="${EVO2_SSH-evo2}"
TIME_LIMIT="${EVO2_PERF_TIME:-00:30:00}"
TENFERRO_REF="${TENFERRO_REF:-}"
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
    echo "usage: scripts/evo2/submit_perf_cells.sh [--list] [--cells id[,id...]] [--dry-run]"
}

while (( $# > 0 )); do
    case "$1" in
        --list) "$SCRIPT_DIR/perf_attribution.sbatch" --list-cells; exit 0 ;;
        --cells) CELLS_ARG="$2"; shift 2 ;;
        --cells=*) CELLS_ARG="${1#*=}"; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument '$1'" >&2; usage >&2; exit 2 ;;
    esac
done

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

remote "mkdir -p '$ROOT/run/logs' '$ROOT/cells'"
for cell in "${CELLS[@]}"; do
    cmd="cd '$REPO_DIR' && sbatch --parsable --exclusive --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --time='$TIME_LIMIT' --chdir='$REPO_DIR' --job-name='tenferro-perf3148-$cell' --output='$ROOT/run/logs/tenferro-perf3148-$cell.%j.log' --export=ALL,EVO2_PERF_ROOT='$ROOT',EVO2_REPO_DIR='$REPO_DIR'$PIN_EXPORT scripts/evo2/perf_attribution.sbatch --cell $cell"
    job_id="$(remote "$cmd" | awk -F';' '{print $1}')"
    [[ "$job_id" =~ ^[0-9]+$ ]] || { echo "ERROR: sbatch for $cell returned '$job_id'" >&2; exit 1; }
    printf '%s\t%s\n' "$cell" "$job_id" | remote "cat >> '$ROOT/submitted.tsv'"
    printf 'submitted\t%s\t%s\n' "$cell" "$job_id"
done
