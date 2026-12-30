#!/usr/bin/env bash
# usage: job.sbatch [--dry-run] build
#        job.sbatch [--dry-run] cell <before|after> <log|masked|masked-log> <r1|r2>
# One cell per `sbatch --exclusive` job, chained with `--dependency=afterok` on
# the build job and `--dependency=afterany` between cells.
# Step p369.1 (strided-rs#638 acceptance on evo2):
#   before = tenferro-rs 83a73842 + strided-rs main 6fed794 (0.19.5)
#   after  = tenferro-rs 83a73842 + strided-rs PR #638 head 832165a
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:30:00
set -euo pipefail

R="$HOME/projects/workers/evo-w8/p369.1-strided638"
D="$HOME/work/p369.1-strided638"
HARNESS="$R/harness"
DIR=data/perf/2026-12-29-softmax-row-strided638-83a73842
BEFORE_SHA=83a7384251d3dccba3f863c2c63f8d038e4fce92
AFTER_SHA=83a7384251d3dccba3f863c2c63f8d038e4fce92
STRIDED_BEFORE=6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c
STRIDED_AFTER=832165aff6ba051faa392dbbbfae7af0f77d3de4
BENCH=crates/tenferro-ad/benches/softmax_row.rs

DRY=0
if [[ "${1:-}" == --dry-run ]]; then DRY=1; shift; fi
KIND=${1:?build or cell}
SIDE=""
TAG=""
FORM=""
ROUND=""
SHA=""
STRIDED_SHA=""
EXPECTED_ROWS=""

case "$KIND" in
    build) ;;
    cell)
        SIDE=${2:?before or after}
        TAG=${3:?log, masked or masked-log}
        ROUND=${4:?r1 or r2}
        case "$SIDE" in
            before) SHA=$BEFORE_SHA; STRIDED_SHA=$STRIDED_BEFORE ;;
            after) SHA=$AFTER_SHA; STRIDED_SHA=$STRIDED_AFTER ;;
            *) echo "bad side: $SIDE" >&2; exit 2 ;;
        esac
        case "$TAG" in
            log) FORM=log_softmax ;;
            masked) FORM=masked_softmax ;;
            masked-log) FORM=masked_log_softmax ;;
            *) echo "bad cell: $TAG" >&2; exit 2 ;;
        esac
        case "$ROUND" in
            r1|r2) ;;
            *) echo "bad round: $ROUND" >&2; exit 2 ;;
        esac
        # 5 shape/axis cases (1024x1024 a0/a1, 16x16 a0/a1, 262144x4 a0) x 4 paths.
        EXPECTED_ROWS=20
        ;;
    *) echo "bad kind: $KIND" >&2; exit 2 ;;
esac

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1 RUSTC_WRAPPER="" CARGO_BUILD_JOBS=16
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

# Reuse the harness's evo2 host, power-state, and idle gates.
# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$HARNESS/scripts/evo2/run.sbatch"

check_tree() {
    local side="$1"
    local sha="$2"
    local strided_sha="$3"
    local strided_dir="$4"
    [[ "$(git -C "$R/$side" rev-parse HEAD)" == "$sha" ]] || {
        echo "$side is not at $sha" >&2
        return 1
    }
    cmp "$HARNESS/$DIR/softmax_row.rs" "$R/$side/$BENCH"
    grep -q 'name = "softmax_row"' "$R/$side/crates/tenferro-ad/Cargo.toml"
    grep -q '^\[patch.crates-io\]' "$R/$side/Cargo.toml"
    grep -q "strided-nn = { path = \"$R/$strided_dir/strided-nn\" }" "$R/$side/Cargo.toml"
    [[ "$(git -C "$R/$strided_dir" rev-parse HEAD)" == "$strided_sha" ]]
}
check_tree before "$BEFORE_SHA" "$STRIDED_BEFORE" strided-rs-before
check_tree after "$AFTER_SHA" "$STRIDED_AFTER" strided-rs-after
python3 -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' "$HARNESS/$DIR/summarize.py"
python3 -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' "$HARNESS/$DIR/analyze.py"

rustc_hash=$(rustc -vV | awk '/^commit-hash:/ {print $2}')
verify_evo2_host
verify_evo2_power_state
cargo --version

if (( DRY )); then
    echo "dry-run ok: kind=$KIND side=${SIDE:-n/a} cell=${TAG:-n/a} round=${ROUND:-n/a} form=${FORM:-n/a} sha=${SHA:-n/a} strided=${STRIDED_SHA:-$STRIDED_AFTER} rustc_hash=$rustc_hash"
    exit 0
fi

: "${SLURM_JOB_ID:?must run inside a Slurm job}"

if [[ "$KIND" == build ]]; then
    trap 'echo "job=$SLURM_JOB_ID kind=build rc=$?" >>"$D/events.log"' EXIT
    rustc -vV
    for side in before after; do
        cd "$R/$side"
        echo "== build $side $(git rev-parse HEAD)"
        CARGO_TARGET_DIR="$R/target-$side" cargo bench -p tenferro-ad --bench softmax_row --no-run
    done
    exit 0
fi

OUT="$D/results/${SIDE}-${TAG}-${ROUND}-${SLURM_JOB_ID}"
mkdir -p "$OUT"
SAMPLER=""
on_exit() {
    local rc=$?
    [[ -n "$SAMPLER" ]] && kill "$SAMPLER" 2>/dev/null || true
    echo "job=$SLURM_JOB_ID cell=$TAG side=$SIDE round=$ROUND form=$FORM rc=$rc" >>"$D/events.log"
}
trap on_exit EXIT

cd "$R/$SIDE"
export CARGO_TARGET_DIR="$R/target-$SIDE"
# Ensure the bench binary is already compiled before the idle check and timing.
cargo bench -p tenferro-ad --bench softmax_row --no-run

{
    echo "revision=$SHA side=$SIDE stage=quiet cell=$TAG round=$ROUND form=$FORM threads=1 cpus=0 job=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION"
    echo "revision_before=$BEFORE_SHA revision_after=$AFTER_SHA strided_before=$STRIDED_BEFORE strided_after=$STRIDED_AFTER strided_rs=$STRIDED_SHA"
    echo "host=$(hostname) nproc=$(nproc) nproc_all=$(nproc --all) start=$(date -u -Is)"
    echo "harness=$(git -C "$HARNESS" rev-parse HEAD)"
    echo "cargo_lock_sha256=$(sha256sum Cargo.lock | cut -d' ' -f1)"
    echo "bench_sha256=$(sha256sum "$BENCH" | cut -d' ' -f1)"
    echo "strided_patch=$(grep -A9 '^\[patch.crates-io\]' Cargo.toml | tr '\n' ' ')"
    rustc -V
    echo "rustc_commit_hash=$rustc_hash"
    verify_evo2_power_state
} | tee "$OUT/meta.txt"

wait_for_idle_allocation "$HARNESS" 0 | tee -a "$OUT/meta.txt"
echo "loadavg_start=$(cat /proc/loadavg)" | tee -a "$OUT/meta.txt"

# Active-only MHz sampler pinned to core 15 (outside measured cpu0):
# epoch timestamp followed by scaling_cur_freq (kHz) of cpu0..cpu7.
taskset -c 15 bash -c 'while :; do
    l=$EPOCHREALTIME
    for i in 0 1 2 3 4 5 6 7; do l+=" $(</sys/devices/system/cpu/cpu$i/cpufreq/scaling_cur_freq)"; done
    echo "$l"; sleep 0.2
done' >"$OUT/freq.txt" &
SAMPLER=$!

t0=$(date +%s)
FILTER="^softmax_row/t1/${FORM}/f64/"
TENFERRO_BENCH_THREADS=1 CRITERION_HOME="$OUT/criterion" \
    taskset -c 0 cargo bench -p tenferro-ad --bench softmax_row -- --color never "$FILTER" 2>&1 |
    while IFS= read -r line; do printf '%s\t%s\n' "$EPOCHREALTIME" "$line"; done >"$OUT/bench.log"
wall=$(( $(date +%s) - t0 ))

kill "$SAMPLER" 2>/dev/null || true
SAMPLER=""

{
    verify_evo2_power_state
    echo "wall_s=$wall end=$(date -u -Is)"
} | tee -a "$OUT/meta.txt"

python3 -I "$HARNESS/$DIR/summarize.py" \
    "$OUT" "$SHA" 1 "$SLURM_JOB_ID" "$(hostname)" "$(nproc)" "$EXPECTED_ROWS" "$SIDE" "$TAG"
