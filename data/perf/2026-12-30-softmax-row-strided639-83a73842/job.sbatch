#!/usr/bin/env bash
# usage: job.sbatch [--dry-run] build
#        job.sbatch [--dry-run] cell 1
# One build job plus ONE cell job for 1T (all 11 cases, before/after
# alternating ABBA, 4 rounds each) in the same Slurm job.
# Step p376.1 (strided-rs#639 acceptance on evo2):
#   before = strided-rs base 6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c (0.19.5 main)
#   after  = strided-rs#639 head aada6c42ebe02eca44fb9db959770b222d4eb222
# both built against tenferro-rs 83a7384251d3dccba3f863c2c63f8d038e4fce92 with
# [patch.crates-io] on the strided-rs checkout under test.
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=01:00:00
set -euo pipefail

R="$HOME/projects/workers/evo-w8/p376.1-strided639"
D="$HOME/work/p376.1-strided639"
HARNESS="$R/harness"
DIR=data/perf/2026-12-30-softmax-row-strided639-83a73842
HARNESS_REPO_SHA=551406f869d5808d5f1f0288275a5013942480af
HARNESS_TENFERRO_SHA=83a7384251d3dccba3f863c2c63f8d038e4fce92
STRIDED_BEFORE=6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c
STRIDED_AFTER=aada6c42ebe02eca44fb9db959770b222d4eb222
BENCH=crates/tenferro-ad/benches/softmax_row.rs
FILTER='^softmax_row/t1/(log_softmax/f64/16x16/axis0/(eager_forward|traced_forward|traced_forward_backward)|masked_log_softmax/f64/16x16/axis0/(eager_forward|traced_forward|traced_forward_backward)|log_softmax/f64/1024x1024/axis0/(eager_forward|traced_forward|traced_forward_backward)|masked_log_softmax/f64/1024x1024/axis0/(eager_forward|traced_forward_backward))$'

DRY=0
if [[ "${1:-}" == --dry-run ]]; then DRY=1; shift; fi
KIND=${1:?build or cell}
THREADS=""
EXPECTED_ROWS=""
case "$KIND" in
    build) ;;
    cell)
        THREADS=${2:?thread count (1)}
        [[ "$THREADS" == 1 ]] || { echo "only 1T is measured in this step" >&2; exit 2; }
        EXPECTED_ROWS=11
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
    local strided="$2"
    [[ "$(git -C "$R/$side" rev-parse HEAD)" == "$HARNESS_TENFERRO_SHA" ]] || {
        echo "$side tenferro-rs is not at $HARNESS_TENFERRO_SHA" >&2
        return 1
    }
    [[ "$(git -C "$R/strided-rs-$side" rev-parse HEAD)" == "$strided" ]] || {
        echo "strided-rs-$side is not at $strided" >&2
        return 1
    }
    cmp "$HARNESS/$DIR/softmax_row.rs" "$R/$side/$BENCH"
    grep -q 'name = "softmax_row"' "$R/$side/crates/tenferro-ad/Cargo.toml"
    grep -q '^\[patch.crates-io\]' "$R/$side/Cargo.toml"
}
check_tree before "$STRIDED_BEFORE"
check_tree after "$STRIDED_AFTER"
python3 -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' "$D/summarize.py"
python3 -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' "$D/analyze.py"

rustc_hash=$(rustc -vV | awk '/^commit-hash:/ {print $2}')
verify_evo2_host
verify_evo2_power_state
cargo --version

if (( DRY )); then
    echo "dry-run ok: kind=$KIND threads=${THREADS:-n/a} before=$STRIDED_BEFORE after=$STRIDED_AFTER harness_tenferro=$HARNESS_TENFERRO_SHA harness_repo=$HARNESS_REPO_SHA rustc_hash=$rustc_hash"
    exit 0
fi

: "${SLURM_JOB_ID:?must run inside a Slurm job}"

if [[ "$KIND" == build ]]; then
    trap 'echo "job=$SLURM_JOB_ID kind=build rc=$?" >>"$D/events.log"' EXIT
    rustc -vV
    for side in before after; do
        cd "$R/$side"
        echo "== build $side tenferro=$(git rev-parse HEAD) strided=$(git -C "$R/strided-rs-$side" rev-parse HEAD)"
        CARGO_TARGET_DIR="$R/target-$side" cargo bench -p tenferro-ad --bench softmax_row --no-run
    done
    exit 0
fi

# One cell job, all 11 cases, before/after alternating ABBA twice (4 rounds each).
ORDER=("before r1" "after r1" "after r2" "before r2" "before r3" "after r3" "after r4" "before r4")
SAMPLER=""
on_exit() {
    local rc=$?
    [[ -n "$SAMPLER" ]] && kill "$SAMPLER" 2>/dev/null || true
    echo "job=$SLURM_JOB_ID kind=cell threads=$THREADS rc=$rc" >>"$D/events.log"
}
trap on_exit EXIT

run_round() {
    local side="$1" round="$2"
    local sha strided
    if [[ "$side" == before ]]; then
        sha=$STRIDED_BEFORE
        strided="$R/strided-rs-before"
    else
        sha=$STRIDED_AFTER
        strided="$R/strided-rs-after"
    fi
    local OUT="$D/results/${side}-${round}-${SLURM_JOB_ID}"
    mkdir -p "$OUT"
    cd "$R/$side"
    export CARGO_TARGET_DIR="$R/target-$side"
    # Ensure the bench binary is already compiled before the idle check and timing.
    cargo bench -p tenferro-ad --bench softmax_row --no-run

    {
        echo "revision=$sha revision_before=$STRIDED_BEFORE revision_after=$STRIDED_AFTER side=$side stage=quiet cell=11cases round=$round threads=$THREADS cpus=0 job=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION"
        echo "harness_revision=$HARNESS_REPO_SHA harness_tenferro_revision=$HARNESS_TENFERRO_SHA strided_rs=$sha"
        echo "host=$(hostname) nproc=$(nproc) nproc_all=$(nproc --all) start=$(date -u -Is)"
        echo "harness=$(git -C "$HARNESS" rev-parse HEAD)"
        echo "cargo_lock_sha256=$(sha256sum Cargo.lock | cut -d' ' -f1)"
        echo "bench_sha256=$(sha256sum "$BENCH" | cut -d' ' -f1)"
        echo "strided_patch=$(grep -A9 '^\[patch.crates-io\]' Cargo.toml | tr '\n' ' ')"
        echo "strided_checkout=$strided"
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

    local t0 wall
    t0=$(date +%s)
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

    python3 -I "$D/summarize.py" \
        "$OUT" "$sha" "$THREADS" "$SLURM_JOB_ID" "$(hostname)" "$(nproc)" "$EXPECTED_ROWS" "$side" "$round"
}

for spec in "${ORDER[@]}"; do
    read -r side round <<<"$spec"
    run_round "$side" "$round"
done
