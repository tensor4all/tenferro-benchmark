#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --nice=11500
#SBATCH --job-name=A-p454.5-cell
#SBATCH --output=logs/cell.%j.log
cd "$SLURM_SUBMIT_DIR"
# One cell of p454.5: usage: sbatch scripts/cell.sbatch <hero|controls|sweep|serial|sweep_4t8t|k65_4t8t|add_4t8t>
#   rehearsal on the worker host: REHEARSE=1 bash scripts/cell.sbatch hero
set -euo pipefail

D="$SLURM_SUBMIT_DIR"
CELL="${1:?cell name required}"
REHEARSE="${REHEARSE:-0}"

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS RAYON_NUM_THREADS NUMEXPR_NUM_THREADS

# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$D/harness/scripts/evo2/run.sbatch"

ALLOC_CPUS=$(awk -F':[\t ]*' '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
JOB_LABEL="${SLURM_JOB_ID:-rehearsal}"

if [[ "$REHEARSE" == 1 ]]; then
    PIN=""
    THREADS_PIN=""
    OUT_ROOT="$D/rehearsal/$CELL"
    BIN_DIR="$D/bin"
    BINARIES_TSV="$D/rehearsal/binaries_sha256.tsv"
else
    verify_evo2_host
    verify_evo2_power_state
    : "${SLURM_JOB_ID:?must run inside a Slurm job}"
    if [[ "$CELL" == "serial" ]]; then
        PIN=0
    else
        PIN=0-15
    fi
    for c in $(expand_cpu_list "$PIN"); do
        if ! expand_cpu_list "$ALLOC_CPUS" | grep -qx "$c"; then
            echo "ERROR: pin CPU $c not in Cpus_allowed_list $ALLOC_CPUS" >&2
            exit 2
        fi
    done
    OUT_ROOT="$D/results/cells-$CELL-$JOB_LABEL"
    BIN_DIR="$D/bin"
    BINARIES_TSV="$D/binaries_sha256.tsv"
fi
mkdir -p "$OUT_ROOT" "$D/logs"

trap 'rc=$?; echo "job=${SLURM_JOB_ID:-rehearsal} kind=cell-$CELL rc=$rc" >>"$D/events.log"; sync -f "$D/events.log" 2>/dev/null || true' EXIT

case "$CELL" in
    serial) THREADS_LABEL="1" ;;
    *_4t8t) THREADS_LABEL="4,8" ;;
    *) THREADS_LABEL="16" ;;
esac

{
    echo "cell=$CELL"
    echo "job=$JOB_LABEL"
    echo "partition=${SLURM_JOB_PARTITION:-rehearsal}"
    echo "host=$(hostname)"
    echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "nproc=$(nproc)"
    echo "nproc_all=$(nproc --all)"
    echo "cpus_allowed_list=$ALLOC_CPUS"
    echo "pin=$PIN"
    echo "threads_cell=$THREADS_LABEL"
    echo "rehearse=$REHEARSE"
    echo "rustc=$(rustc -V | tr '\n' ';')"
    echo "cargo=$(cargo --version)"
    if [[ "$REHEARSE" != 1 ]]; then verify_evo2_power_state; fi
} >"$OUT_ROOT/meta.txt"

EXTRA=()
if [[ "$REHEARSE" == 1 ]]; then
    EXTRA+=(--rehearse)
fi

python3 -I "$D/scripts/run_cell.py" \
    --cell "$CELL" \
    --job "$JOB_LABEL" \
    --work-dir "$D" \
    --out-dir "$OUT_ROOT" \
    --bin-dir "$BIN_DIR" \
    --binaries-tsv "$BINARIES_TSV" \
    --pin "$PIN" \
    "${EXTRA[@]}"

{
    echo "end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    if [[ "$REHEARSE" != 1 ]]; then verify_evo2_power_state; fi
} >>"$OUT_ROOT/meta.txt"
sync -f "$OUT_ROOT/meta.txt" 2>/dev/null || true
echo "cell done cell=$CELL job=$JOB_LABEL end=$(date -u -Is)"
