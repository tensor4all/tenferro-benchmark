#!/usr/bin/env bash
# usage: job.sbatch [--dry-run] build
#        job.sbatch [--dry-run] cell fix <1|8>   (one cell per job)
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:30:00
set -euo pipefail
D="$HOME/work/tenferro-3327-p209.1-f35823018"
BASE_D="$HOME/work/tenferro-3327-p209.1"
DIR=data/perf/2026-12-23-3327-softmax-row-f35823018
FIX_SHA=f35823018ac1c3216434e7cdf57587285fe3a0e8
MAIN_SHA=84c6c3f9b27df9f04fc7b173631d27d0ede8eca4
EXPECTED_RUSTC_HASH=20ddd01716a87c0fcf06ae4752d85a4abc15bcdf
BENCH=crates/tenferro-ad/benches/softmax_row.rs

DRY=0
if [[ "${1:-}" == --dry-run ]]; then DRY=1; shift; fi
KIND=${1:?build or cell}
case "$KIND" in
    build) ;;
    cell)
        SIDE=${2:?fix}
        T=${3:?1 or 8}
        case "$SIDE" in fix) SHA=$FIX_SHA ;; *) echo "bad side $SIDE" >&2; exit 2 ;; esac
        case "$T" in 1) CPUS=0 ;; 8) CPUS=0-7 ;; *) echo "bad threads $T" >&2; exit 2 ;; esac
        ;;
    *) echo "bad kind $KIND" >&2; exit 2 ;;
esac

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1 RUSTC_WRAPPER="" CARGO_BUILD_JOBS=16
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
# The harness's own evo2 host, power-state and idle gates.
# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$D/harness/scripts/evo2/run.sbatch"

[[ "$(git -C "$D/fix" rev-parse HEAD)" == "$FIX_SHA" ]] || { echo "fix is not at $FIX_SHA" >&2; exit 1; }
[[ "$(git -C "$BASE_D/main" rev-parse HEAD)" == "$MAIN_SHA" ]] || { echo "baseline main is not at $MAIN_SHA" >&2; exit 1; }
cmp "$D/fix/$BENCH" "$BASE_D/main/$BENCH"
cmp "$D/harness/scripts/evo2/run.sbatch" "$BASE_D/harness/scripts/evo2/run.sbatch"
grep -q 'name = "softmax_row"' "$D/fix/crates/tenferro-ad/Cargo.toml"
python3 -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' "$D/harness/$DIR/summarize.py"
rustc_hash=$(rustc -vV | awk '/^commit-hash:/ {print $2}')
[[ "$rustc_hash" == "$EXPECTED_RUSTC_HASH" ]] || {
    echo "rustc commit-hash mismatch: got $rustc_hash expected $EXPECTED_RUSTC_HASH" >&2
    exit 1
}
verify_evo2_host
verify_evo2_power_state
cargo --version
if (( DRY )); then
    echo "dry-run ok: $KIND ${SIDE:-} ${T:-} rustc_hash=$rustc_hash"
    exit 0
fi
: "${SLURM_JOB_ID:?must run inside a Slurm job}"

if [[ "$KIND" == build ]]; then
    trap 'echo "job=$SLURM_JOB_ID build rc=$?" >>"$D/events.log"' EXIT
    rustc -vV
    cd "$D/fix"
    echo "== fix $(git rev-parse HEAD)"
    CARGO_TARGET_DIR="$D/target-fix" cargo bench -p tenferro-ad --bench softmax_row --no-run
    exit 0
fi

OUT="$D/results/$SIDE-t$T-$SLURM_JOB_ID"
mkdir -p "$OUT"
SAMPLER=""
on_exit() {
    local rc=$?
    [[ -n "$SAMPLER" ]] && kill "$SAMPLER" 2>/dev/null
    echo "job=$SLURM_JOB_ID cell=$SIDE-t$T rc=$rc" >>"$D/events.log"
}
trap on_exit EXIT

cd "$D/$SIDE"
export CARGO_TARGET_DIR="$D/target-$SIDE"
cargo bench -p tenferro-ad --bench softmax_row --no-run
{
    echo "revision=$SHA threads=$T side=$SIDE cpus=$CPUS job=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION"
    echo "host=$(hostname) nproc=$(nproc) nproc_all=$(nproc --all) start=$(date -u -Is)"
    echo "harness=$(git -C "$D/harness" rev-parse HEAD)"
    echo "baseline_harness=$(git -C "$BASE_D/harness" rev-parse HEAD)"
    echo "cargo_lock_sha256=$(sha256sum Cargo.lock | cut -d' ' -f1)"
    echo "harness_pin=$(grep -v '^#' "$D/harness/pins/tenferro-rs.rev" | head -1) (not used: revision checked out explicitly)"
    rustc -V
    echo "rustc_commit_hash=$rustc_hash"
    verify_evo2_power_state
} | tee "$OUT/meta.txt"
wait_for_idle_allocation "$D/harness" "$CPUS" | tee -a "$OUT/meta.txt"
echo "loadavg_start=$(cat /proc/loadavg)" | tee -a "$OUT/meta.txt"
# Sampler on a core outside the measured set: epoch, then kHz of cpu0..cpu7.
taskset -c 15 bash -c 'while :; do
    l=$EPOCHREALTIME
    for i in 0 1 2 3 4 5 6 7; do l+=" $(</sys/devices/system/cpu/cpu$i/cpufreq/scaling_cur_freq)"; done
    echo "$l"; sleep 0.5
done' >"$OUT/freq.txt" &
SAMPLER=$!
t0=$(date +%s)
TENFERRO_BENCH_THREADS=$T CRITERION_HOME="$OUT/criterion" \
    taskset -c "$CPUS" cargo bench -p tenferro-ad --bench softmax_row -- --color never 2>&1 |
    while IFS= read -r line; do printf '%s\t%s\n' "$EPOCHREALTIME" "$line"; done >"$OUT/bench.log"
wall=$(( $(date +%s) - t0 ))
{
    verify_evo2_power_state
    echo "wall_s=$wall end=$(date -u -Is)"
} | tee -a "$OUT/meta.txt"
python3 -I "$D/harness/$DIR/summarize.py" "$OUT" "$SHA" "$T" "$SLURM_JOB_ID" "$(hostname)" "$(nproc)"
