#!/usr/bin/env bash
# usage: job.sbatch [--dry-run] build
#        job.sbatch [--dry-run] cell <r1|r2>
# One cell per `sbatch --exclusive` job, chained with `--dependency=afterok` on
# the build job and `--dependency=afterany` between cells.
# Before rows only for tenferro-rs#3458 (one-route/stage-1) CPU overhead gate:
#   before = tenferro-rs 4f2e3b095ca06c7408da52cfaca85aa80f549a4e
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:30:00
set -euo pipefail

D="$HOME/work/p350.1-3458-overhead"
DIR=data/perf/2026-12-29-3458-cpu-overhead-gate-before-4f2e3b09
REV=4f2e3b095ca06c7408da52cfaca85aa80f549a4e
EXAMPLE=crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs

DRY=0
if [[ "${1:-}" == --dry-run ]]; then DRY=1; shift; fi
KIND=${1:?build or cell}
ROUND=""
EXPECTED_ROWS=""

case "$KIND" in
    build) ;;
    cell)
        ROUND=${2:?r1 or r2}
        case "$ROUND" in
            r1|r2) ;;
            *) echo "bad round: $ROUND" >&2; exit 2 ;;
        esac
        EXPECTED_ROWS=3
        ;;
    *) echo "bad kind: $KIND" >&2; exit 2 ;;
esac

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1 RUSTC_WRAPPER="" CARGO_BUILD_JOBS=16
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

# Reuse the harness's evo2 host, power-state, and idle gates.
# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$D/harness/scripts/evo2/run.sbatch"

check_tree() {
    [[ "$(git -C "$D/before" rev-parse HEAD)" == "$REV" ]] || {
        echo "before is not at $REV" >&2
        return 1
    }
    cmp "$D/harness/$DIR/cpu_overhead_gate.rs" "$D/before/$EXAMPLE"
    grep -q '^name = "tenferro-one-route-fft"' "$D/before/crates/tenferro-one-route-fft/Cargo.toml"
    [[ -z "$(git -C "$D/before" status --porcelain)" ]]
}
check_tree
python3 -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' "$D/harness/$DIR/summarize.py"
python3 -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' "$D/harness/$DIR/analyze.py"
python3 -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' "$D/harness/$DIR/sampler.py"

rustc_hash=$(rustc -vV | awk '/^commit-hash:/ {print $2}')
verify_evo2_host
verify_evo2_power_state
cargo --version

if (( DRY )); then
    echo "dry-run ok: kind=$KIND round=${ROUND:-n/a} revision=$REV rustc_hash=$rustc_hash"
    exit 0
fi

: "${SLURM_JOB_ID:?must run inside a Slurm job}"

if [[ "$KIND" == build ]]; then
    trap 'echo "job=$SLURM_JOB_ID kind=build rc=$?" >>"$D/events.log"' EXIT
    rustc -vV
    cd "$D/before"
    echo "== build before $(git rev-parse HEAD)"
    CARGO_TARGET_DIR="$D/target-before" cargo build --release --locked \
        -p tenferro-one-route-fft --example cpu_overhead_gate
    test -x "$D/target-before/release/examples/cpu_overhead_gate"
    exit 0
fi

OUT="$D/results/before-${ROUND}-${SLURM_JOB_ID}"
mkdir -p "$OUT"
SAMPLER=""
on_exit() {
    local rc=$?
    [[ -n "$SAMPLER" ]] && kill "$SAMPLER" 2>/dev/null || true
    echo "job=$SLURM_JOB_ID cell=before-$ROUND round=$ROUND rc=$rc" >>"$D/events.log"
}
trap on_exit EXIT

cd "$D/before"
export CARGO_TARGET_DIR="$D/target-before"
# Ensure the example binary is already compiled before the idle check and timing.
cargo build --release --locked -p tenferro-one-route-fft --example cpu_overhead_gate
test -x "$D/target-before/release/examples/cpu_overhead_gate"

{
    echo "revision=$REV"
    echo "side=before"
    echo "stage=quiet"
    echo "round=$ROUND"
    echo "threads=1"
    echo "cpus=0"
    echo "job=$SLURM_JOB_ID"
    echo "partition=$SLURM_JOB_PARTITION"
    echo "host=$(hostname)"
    echo "nproc=$(nproc)"
    echo "nproc_all=$(nproc --all)"
    echo "start=$(date -u -Is)"
    echo "harness=$(git -C "$D/harness" rev-parse HEAD)"
    echo "cargo_lock_sha256=$(sha256sum Cargo.lock | cut -d' ' -f1)"
    echo "bench_sha256=$(sha256sum "$EXAMPLE" | cut -d' ' -f1)"
    rustc -V
    echo "rustc_commit_hash=$rustc_hash"
    verify_evo2_power_state
} | tee "$OUT/meta.txt"

wait_for_idle_allocation "$D/harness" 0 | tee -a "$OUT/meta.txt"
echo "loadavg_start=$(cat /proc/loadavg)" | tee -a "$OUT/meta.txt"

# Active-only MHz sampler pinned to core 15 (outside measured cpu0):
# epoch timestamp followed by scaling_cur_freq (kHz) of cpu0..cpu7.
# High-rate sampling because the whole harness run takes only ~50 ms.
taskset -c 15 python3 -I "$D/harness/$DIR/sampler.py" >"$OUT/freq.txt" &
SAMPLER=$!

t0_ms=$(date +%s%3N)
TENFERRO_BENCH_THREADS=1 taskset -c 0 "$D/target-before/release/examples/cpu_overhead_gate" 2>&1 |
    while IFS= read -r line; do printf '%s\t%s\n' "$EPOCHREALTIME" "$line"; done >"$OUT/raw.log"
t1_ms=$(date +%s%3N)
wall=$(awk -v a="$t0_ms" -v b="$t1_ms" 'BEGIN { printf "%.3f", (b - a) / 1000 }')

kill "$SAMPLER" 2>/dev/null || true
SAMPLER=""

{
    verify_evo2_power_state
    echo "wall_s=$wall end=$(date -u -Is)"
} | tee -a "$OUT/meta.txt"

python3 -I "$D/harness/$DIR/summarize.py" \
    "$OUT" "$REV" 1 "$SLURM_JOB_ID" "$(hostname)" "$(nproc)" "$EXPECTED_ROWS" before "$ROUND"
