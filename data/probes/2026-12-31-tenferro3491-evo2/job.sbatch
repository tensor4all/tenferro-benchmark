#!/usr/bin/env bash
# usage: job.sbatch [--dry-run] build
#        job.sbatch [--dry-run] cell <threads>
#
# tenferro-rs#3491 (QR PositiveDiagonal CPU path) before/after probe on evo2.
#   BEFORE = 7e677e6b8c1b11912cc45eac44556aa4511ee8eb (merge-base with origin/main)
#   AFTER  = 9362b0f41ceb52994a54cf8800073cc5ccd973a9 (PR #3491 head)
# One build job builds both revisions and gates the cell jobs with afterok.
# One cell job per thread count (1T, 16T) runs all cells in four alternating
# ABBA rounds (before/after/after/before), 11 timed reps per cell per round.
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:45:00
set -euo pipefail

BEFORE_SHA=7e677e6b8c1b11912cc45eac44556aa4511ee8eb
AFTER_SHA=9362b0f41ceb52994a54cf8800073cc5ccd973a9
SLOT_ROOT="${P395_SLOT_ROOT:-/home/shinaoka/projects/workers/evo-w8/p395.1-tenferro3491}"
WORK_ROOT="${P395_WORK_ROOT:-/home/shinaoka/work/p395.1-tenferro3491}"
CELLS_FILE="${P395_CELLS_FILE:-$WORK_ROOT/cells.tsv}"
REHEARSAL="${P395_REHEARSAL:-0}"
export REHEARSAL

export PATH="$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN="${P395_RUSTUP_TOOLCHAIN:-1.100.1}"
export RUSTC_WRAPPER=""
export CARGO_BUILD_JOBS="${P395_CARGO_BUILD_JOBS:-16}"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1

DRY=0
if [[ "${1:-}" == --dry-run ]]; then DRY=1; shift; fi
KIND=${1:?build or cell}
THREADS=""
if [[ "$KIND" == cell ]]; then
    THREADS=${2:?thread count (1 or 16)}
    case "$THREADS" in
        1) CPUS="0" ;;
        16) CPUS="0-15" ;;
        *) echo "ERROR: unsupported thread count '$THREADS' (expected 1 or 16)" >&2; exit 2 ;;
    esac
elif [[ "$KIND" != build ]]; then
    echo "ERROR: bad kind '$KIND'" >&2; exit 2
fi

[[ -f "$WORK_ROOT/guard.sh" ]] || { echo "ERROR: missing $WORK_ROOT/guard.sh" >&2; exit 2; }
# shellcheck source=/dev/null
source "$WORK_ROOT/guard.sh"
verify_evo2_host
verify_evo2_power_state
python3 -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' "$WORK_ROOT/analyze.py"
[[ -f "$CELLS_FILE" ]] || { echo "ERROR: missing cells file $CELLS_FILE" >&2; exit 2; }
[[ -f "$WORK_ROOT/probe/src/main.rs" ]] || { echo "ERROR: missing probe source" >&2; exit 2; }

# Parse cells.tsv once (skip header): cell op dtype shape reps warmup
CELLS=()
REPS=()
WARMUPS=()
TOTAL_REPS=0
while IFS=$'\t' read -r cell op dtype shape reps warmup; do
    [[ "$cell" == "cell" ]] && continue
    [[ -n "$cell" ]] || continue
    [[ "$cell" == "$op/$dtype/$shape" ]] || { echo "ERROR: inconsistent cell row: $cell" >&2; exit 2; }
    [[ "$reps" =~ ^[0-9]+$ && "$warmup" =~ ^[0-9]+$ ]] || { echo "ERROR: bad reps/warmup in $cell" >&2; exit 2; }
    CELLS+=("$cell")
    REPS+=("$reps")
    WARMUPS+=("$warmup")
    TOTAL_REPS=$((TOTAL_REPS + reps))
done < "$CELLS_FILE"
(( ${#CELLS[@]} > 0 )) || { echo "ERROR: no cells in $CELLS_FILE" >&2; exit 2; }

HARNESS_REVISION="$(cat "$WORK_ROOT/harness_revision.txt" 2>/dev/null || echo unknown)"
PROBE_SHA="$(sha256sum "$WORK_ROOT/probe/src/main.rs" | awk '{print $1}')"

if (( DRY )); then
    echo "dry-run ok: kind=$KIND threads=${THREADS:-n/a} cells=${#CELLS[@]} total_reps=$TOTAL_REPS before=$BEFORE_SHA after=$AFTER_SHA harness_repo=$HARNESS_REVISION probe_sha256=$PROBE_SHA"
    exit 0
fi

if [[ "$REHEARSAL" == "1" ]]; then
    JOB_ID="${SLURM_JOB_ID:-rehearsal}"
else
    : "${SLURM_JOB_ID:?must run inside a Slurm job}"
    JOB_ID="$SLURM_JOB_ID"
fi
mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/results" "$SLOT_ROOT/bin"

if [[ "$KIND" == build ]]; then
    OUT="$WORK_ROOT/results/build-$JOB_ID"
    mkdir -p "$OUT"
    META_DONE=0
    on_exit_build() {
        local rc=$?
        if [[ "$META_DONE" != 1 ]]; then
            { echo "end=$(date -u -Is)"; echo "rc=$rc"; } >>"$OUT/meta.txt"
            META_DONE=1
        fi
        echo "job=$JOB_ID kind=build rc=$rc" >>"$WORK_ROOT/events.log"
    }
    trap on_exit_build EXIT
    {
        echo "harness_revision=$HARNESS_REVISION"
        echo "probe_sha256=$PROBE_SHA"
        echo "before_sha=$BEFORE_SHA"
        echo "after_sha=$AFTER_SHA"
        echo "job_id=$JOB_ID"
        echo "partition=${SLURM_JOB_PARTITION:-rehearsal}"
        echo "host=$(hostname)"
        echo "nproc=$(nproc)"
        echo "nproc_all=$(nproc --all)"
        echo "alloc_cpus=$(read_cpus_allowed_list)"
        echo "start=$(date -u -Is)"
        echo "governor=$(tr -d '[:space:]' </sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
        echo "boost=$(tr -d '[:space:]' </sys/devices/system/cpu/cpu0/cpufreq/boost 2>/dev/null || echo unknown)"
        echo "rustc=$(rustc -V | tr '\n' ';')"
        echo "cargo=$(cargo --version)"
    } >"$OUT/meta.txt"
    verify_evo2_power_state >>"$OUT/meta.txt" 2>&1

    for side in before after; do
        if [[ "$side" == before ]]; then sha="$BEFORE_SHA"; else sha="$AFTER_SHA"; fi
        dir="$SLOT_ROOT/$side"
        [[ -d "$dir/.git" || -f "$dir/.git" ]] || { echo "ERROR: missing $dir" >&2; exit 2; }
        actual="$(git -C "$dir" rev-parse HEAD)"
        [[ "$actual" == "$sha" ]] || { echo "ERROR: $side is $actual, expected $sha" >&2; exit 2; }
        mkdir -p "$dir/crates/tenferro-linalg/examples"
        cp "$WORK_ROOT/probe/src/main.rs" "$dir/crates/tenferro-linalg/examples/qr_gauge_probe.rs"
        echo "build $side start=$(date -u -Is) sha=$sha"
        (cd "$dir" && CARGO_TARGET_DIR="$SLOT_ROOT/target-$side" \
            cargo build --release -p tenferro-linalg --example qr_gauge_probe)
        bin="$SLOT_ROOT/bin/qr_gauge_probe-$side"
        cp "$SLOT_ROOT/target-$side/release/examples/qr_gauge_probe" "$bin"
        chmod +x "$bin"
        bsha="$(sha256sum "$bin" | awk '{print $1}')"
        echo "binary_sha256[$side]=$bsha" >>"$OUT/meta.txt"
        echo "built $side bin=$bin sha256=$bsha end=$(date -u -Is)"
        # Untimed smoke run of each built binary (one rep, not production rows).
        rm -f "$OUT/smoke-$side.tsv"
        "$bin" --cell qr_with/f64/256x128 --threads 1 --sha "$sha" --other-sha "$(if [[ $side == before ]]; then echo $AFTER_SHA; else echo $BEFORE_SHA; fi)" \
            --tag "$side" --round smoke --position smoke --host "$(hostname)" --nproc "$(nproc)" --nproc-all "$(nproc --all)" \
            --job-id "$JOB_ID" --cpu-list 0 --reps 1 --warmup 0 --tsv-out "$OUT/smoke-$side.tsv"
        "$bin" --cell qr_into/c64/256x128 --threads 1 --sha "$sha" --other-sha "$(if [[ $side == before ]]; then echo $AFTER_SHA; else echo $BEFORE_SHA; fi)" \
            --tag "$side" --round smoke --position smoke --host "$(hostname)" --nproc "$(nproc)" --nproc-all "$(nproc --all)" \
            --job-id "$JOB_ID" --cpu-list 0 --reps 1 --warmup 0 --tsv-out "$OUT/smoke-$side.tsv"
        [[ "$(($(wc -l < "$OUT/smoke-$side.tsv") - 1))" == 2 ]] || { echo "ERROR: smoke rows missing for $side" >&2; exit 1; }
    done
    echo "end=$(date -u -Is)" >>"$OUT/meta.txt"
    META_DONE=1
    echo "BUILD_OK job=$JOB_ID before=$BEFORE_SHA after=$AFTER_SHA"
    exit 0
fi

# Cell job: one job per thread count runs all cells in four ABBA rounds.
OUT_BASE="$WORK_ROOT/results"
ORDER=("before r1 A" "after r1 B" "after r2 B" "before r2 A" "before r3 A" "after r3 B" "after r4 B" "before r4 A")
SAMPLER=""
META_DONE=0
START_EPOCH=$(date +%s)
CURRENT_OUT=""
on_exit_cell() {
    local rc=$?
    if [[ "$META_DONE" != 1 && -n "$CURRENT_OUT" ]]; then
        { echo "end=$(date -u -Is)"; echo "wall_s=$(( $(date +%s) - START_EPOCH ))"; echo "rc=$rc"; } >>"$CURRENT_OUT/meta.txt"
    fi
    echo "job=$JOB_ID kind=cell threads=$THREADS rc=$rc wall_s=$(( $(date +%s) - START_EPOCH ))" >>"$WORK_ROOT/events.log"
}
trap on_exit_cell EXIT

for spec in "${ORDER[@]}"; do
    read -r side round pos <<<"$spec"
    if [[ "$side" == before ]]; then sha="$BEFORE_SHA"; other="$AFTER_SHA"; else sha="$AFTER_SHA"; other="$BEFORE_SHA"; fi
    bin="$SLOT_ROOT/bin/qr_gauge_probe-$side"
    [[ -x "$bin" ]] || { echo "ERROR: missing binary $bin" >&2; exit 1; }
    OUT="$OUT_BASE/t${THREADS}-${side}-${round}"
    mkdir -p "$OUT"
    if [[ -f "$OUT/rows.tsv" ]] && [[ "$(($(wc -l < "$OUT/rows.tsv") - 1))" == "$TOTAL_REPS" ]]; then
        echo "skip completed $OUT/rows.tsv rows=$TOTAL_REPS"
        continue
    fi
    CURRENT_OUT="$OUT"
    META_DONE=0
    {
        echo "revision=$sha"
        echo "other_revision=$other"
        echo "side=$side"
        echo "round=$round"
        echo "position=$pos"
        echo "threads=$THREADS"
        echo "cpu_list=$CPUS"
        echo "cells=${#CELLS[@]}"
        echo "total_reps=$TOTAL_REPS"
        echo "harness_revision=$HARNESS_REVISION"
        echo "probe_sha256=$PROBE_SHA"
        echo "binary_sha256=$(sha256sum "$bin" | awk '{print $1}')"
        echo "job_id=$JOB_ID"
        echo "partition=${SLURM_JOB_PARTITION:-rehearsal}"
        echo "host=$(hostname)"
        echo "nproc=$(nproc)"
        echo "nproc_all=$(nproc --all)"
        echo "alloc_cpus=$(read_cpus_allowed_list)"
        echo "start=$(date -u -Is)"
        echo "governor=$(tr -d '[:space:]' </sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
        echo "boost=$(tr -d '[:space:]' </sys/devices/system/cpu/cpu0/cpufreq/boost 2>/dev/null || echo unknown)"
        echo "rustc=$(rustc -V | tr '\n' ';')"
    } >"$OUT/meta.txt"
    verify_evo2_power_state >>"$OUT/meta.txt" 2>&1
    check_idle "$CPUS" | tee -a "$OUT/meta.txt"
    echo "loadavg_start=$(cat /proc/loadavg)" >>"$OUT/meta.txt"

    TMP="$OUT/rows.tmp.tsv"
    rm -f "$TMP"
    for idx in "${!CELLS[@]}"; do
        cell="${CELLS[$idx]}"
        reps="${REPS[$idx]}"
        warmup="${WARMUPS[$idx]}"
        taskset -c "$CPUS" "$bin" \
            --cell "$cell" \
            --threads "$THREADS" \
            --sha "$sha" \
            --other-sha "$other" \
            --tag "$side" \
            --round "$round" \
            --position "$pos" \
            --host "$(hostname)" \
            --nproc "$(nproc)" \
            --nproc-all "$(nproc --all)" \
            --job-id "$JOB_ID" \
            --cpu-list "$CPUS" \
            --reps "$reps" \
            --warmup "$warmup" \
            --tsv-out "$TMP"
    done
    got="$(($(wc -l < "$TMP") - 1))"
    if [[ "$got" != "$TOTAL_REPS" ]]; then
        echo "ERROR: $OUT expected $TOTAL_REPS rows, got $got" >&2
        exit 1
    fi
    mv "$TMP" "$OUT/rows.tsv"
    {
        verify_evo2_power_state
        echo "end=$(date -u -Is)"
        echo "rc=0"
    } >>"$OUT/meta.txt"
    META_DONE=1
    echo "round done: threads=$THREADS side=$side round=$round rows=$got"
done
echo "CELL_OK job=$JOB_ID threads=$THREADS"
