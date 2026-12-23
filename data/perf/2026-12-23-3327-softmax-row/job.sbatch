#!/usr/bin/env bash
# usage: job.sbatch [--dry-run] build
#        job.sbatch [--dry-run] cell <fix|main> <1|8>   (one cell per job)
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:30:00
set -euo pipefail
D="$HOME/work/tenferro-3327-p209.1"
DIR=data/perf/2026-12-23-3327-softmax-row
FIX_SHA=7e5851f6c9765feb0757efc3105e57c2723f4d8a
MAIN_SHA=84c6c3f9b27df9f04fc7b173631d27d0ede8eca4
BENCH=crates/tenferro-ad/benches/softmax_row.rs

DRY=0
if [[ "${1:-}" == --dry-run ]]; then DRY=1; shift; fi
KIND=${1:?build or cell}
case "$KIND" in
    build) ;;
    cell)
        SIDE=${2:?fix or main}
        T=${3:?1 or 8}
        case "$SIDE" in fix) SHA=$FIX_SHA ;; main) SHA=$MAIN_SHA ;; *) echo "bad side $SIDE" >&2; exit 2 ;; esac
        case "$T" in 1) CPUS=0 ;; 8) CPUS=0-7 ;; *) echo "bad threads $T" >&2; exit 2 ;; esac
        ;;
    *) echo "bad kind $KIND" >&2; exit 2 ;;
esac

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1 RUSTC_WRAPPER="" CARGO_BUILD_JOBS=16
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
# The harness's own evo2 host, power-state and idle gates.
# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$D/harness/scripts/evo2/run.sbatch"

check_tree() {  # <side> <sha>
    [[ "$(git -C "$D/$1" rev-parse HEAD)" == "$2" ]] || { echo "$1 is not at $2" >&2; return 1; }
    cmp "$D/fix/$BENCH" "$D/$1/$BENCH"
    grep -q 'name = "softmax_row"' "$D/$1/crates/tenferro-ad/Cargo.toml"
}
check_tree fix "$FIX_SHA"
check_tree main "$MAIN_SHA"
python3 -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' "$D/harness/$DIR/summarize.py"
verify_evo2_host
verify_evo2_power_state
cargo --version
if (( DRY )); then
    echo "dry-run ok: $KIND ${SIDE:-} ${T:-}"
    exit 0
fi
: "${SLURM_JOB_ID:?must run inside a Slurm job}"

if [[ "$KIND" == build ]]; then
    trap 'echo "job=$SLURM_JOB_ID build rc=$?" >>"$D/events.log"' EXIT
    rustc -vV
    for r in fix main; do
        cd "$D/$r"
        echo "== $r $(git rev-parse HEAD)"
        CARGO_TARGET_DIR="$D/target-$r" cargo bench -p tenferro-ad --bench softmax_row --no-run
    done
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
    echo "cargo_lock_sha256=$(sha256sum Cargo.lock | cut -d' ' -f1)"
    echo "harness_pin=$(grep -v '^#' "$D/harness/pins/tenferro-rs.rev" | head -1) (not used: revision checked out explicitly)"
    rustc -V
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
