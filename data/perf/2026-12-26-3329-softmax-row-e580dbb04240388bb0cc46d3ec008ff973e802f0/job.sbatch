#!/usr/bin/env bash
# usage: job.sbatch [--dry-run] build
#        job.sbatch [--dry-run] cell <before|after> <1|8> <focus|grid> <tag>
# One cell per `sbatch --exclusive` job, chained with `--dependency=afterany`.
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:30:00
set -euo pipefail

D="$HOME/work/p284.4-tf3329"
DIR=data/perf/2026-12-26-3329-softmax-row-e580dbb04240388bb0cc46d3ec008ff973e802f0
AFTER_SHA=e580dbb04240388bb0cc46d3ec008ff973e802f0
BEFORE_SHA=84c6c3f9b27df9f04fc7b173631d27d0ede8eca4
EXPECTED_RUSTC_HASH=20ddd01716a87c0fcf06ae4752d85a4abc15bcdf
BENCH=crates/tenferro-ad/benches/softmax_row.rs

DRY=0
if [[ "${1:-}" == --dry-run ]]; then DRY=1; shift; fi
KIND=${1:?build or cell}
SIDE=""
T=""
MODE=""
TAG=""
SHA=""
CPUS=""
FILTER=""
EXPECTED_ROWS=""

case "$KIND" in
    build) ;;
    cell)
        SIDE=${2:?before or after}
        T=${3:?1 or 8}
        MODE=${4:?focus or grid}
        TAG=${5:?tag e.g. r1 or grid}
        case "$SIDE" in
            after) SHA=$AFTER_SHA ;;
            before) SHA=$BEFORE_SHA ;;
            *) echo "bad side: $SIDE" >&2; exit 2 ;;
        esac
        case "$T" in
            1) CPUS=0 ;;
            8) CPUS=0-7 ;;
            *) echo "bad threads: $T" >&2; exit 2 ;;
        esac
        case "$MODE" in
            focus)
                EXPECTED_ROWS=2
                if [[ "$T" == 1 ]]; then
                    FILTER='^softmax_row/t1/softmax/f64/1024x1024/axis0/(eager|traced)_forward$'
                else
                    FILTER='^softmax_row/t8/log_softmax/f32/1024x1024/axis1/(eager|traced)_forward$'
                fi
                ;;
            grid)
                EXPECTED_ROWS=96
                FILTER=""
                ;;
            *) echo "bad mode: $MODE" >&2; exit 2 ;;
        esac
        ;;
    *) echo "bad kind: $KIND" >&2; exit 2 ;;
esac

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1 RUSTC_WRAPPER="" CARGO_BUILD_JOBS=16
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

# Reuse the harness's evo2 host, power-state, and idle gates.
# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$D/harness/scripts/evo2/run.sbatch"

check_tree() {
    local side="$1"
    local sha="$2"
    [[ "$(git -C "$D/$side" rev-parse HEAD)" == "$sha" ]] || {
        echo "$side is not at $sha" >&2
        return 1
    }
    cmp "$D/after/$BENCH" "$D/$side/$BENCH"
    grep -q 'name = "softmax_row"' "$D/$side/crates/tenferro-ad/Cargo.toml"
}
check_tree after "$AFTER_SHA"
check_tree before "$BEFORE_SHA"
python3 -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' "$D/harness/$DIR/summarize.py"
python3 -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' "$D/harness/$DIR/analyze.py"

rustc_hash=$(rustc -vV | awk '/^commit-hash:/ {print $2}')
[[ "$rustc_hash" == "$EXPECTED_RUSTC_HASH" ]] || {
    echo "rustc commit-hash mismatch: got $rustc_hash expected $EXPECTED_RUSTC_HASH" >&2
    exit 1
}

verify_evo2_host
verify_evo2_power_state
cargo --version

if (( DRY )); then
    echo "dry-run ok: kind=$KIND side=${SIDE:-n/a} t=${T:-n/a} mode=${MODE:-n/a} tag=${TAG:-n/a} sha=${SHA:-n/a} rustc_hash=$rustc_hash"
    exit 0
fi

: "${SLURM_JOB_ID:?must run inside a Slurm job}"

if [[ "$KIND" == build ]]; then
    trap 'echo "job=$SLURM_JOB_ID kind=build rc=$?" >>"$D/events.log"' EXIT
    rustc -vV
    for side in after before; do
        cd "$D/$side"
        echo "== build $side $(git rev-parse HEAD)"
        CARGO_TARGET_DIR="$D/target-$side" cargo bench -p tenferro-ad --bench softmax_row --no-run
    done
    exit 0
fi

OUT="$D/results/${MODE}-${TAG}-${SIDE}-t${T}-${SLURM_JOB_ID}"
mkdir -p "$OUT"
SAMPLER=""
on_exit() {
    local rc=$?
    [[ -n "$SAMPLER" ]] && kill "$SAMPLER" 2>/dev/null || true
    echo "job=$SLURM_JOB_ID cell=${MODE}-${TAG}-${SIDE}-t${T} rc=$rc" >>"$D/events.log"
}
trap on_exit EXIT

cd "$D/$SIDE"
export CARGO_TARGET_DIR="$D/target-$SIDE"
# Ensure bench binary is already compiled before idle check & timing.
cargo bench -p tenferro-ad --bench softmax_row --no-run

{
    echo "revision=$SHA side=$SIDE mode=$MODE tag=$TAG threads=$T cpus=$CPUS job=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION"
    echo "revision_after=$AFTER_SHA revision_before=$BEFORE_SHA"
    echo "timing_policy_version=2"
    echo "host=$(hostname) nproc=$(nproc) nproc_all=$(nproc --all) start=$(date -u -Is)"
    echo "harness=$(git -C "$D/harness" rev-parse HEAD)"
    echo "cargo_lock_sha256=$(sha256sum Cargo.lock | cut -d' ' -f1)"
    echo "bench_sha256=$(sha256sum "$BENCH" | cut -d' ' -f1)"
    rustc -V
    echo "rustc_commit_hash=$rustc_hash"
    verify_evo2_power_state
} | tee "$OUT/meta.txt"

wait_for_idle_allocation "$D/harness" "$CPUS" | tee -a "$OUT/meta.txt"
echo "loadavg_start=$(cat /proc/loadavg)" | tee -a "$OUT/meta.txt"

# Active-only MHz sampler pinned to core 15 (outside measured set 0 or 0-7):
# epoch timestamp followed by scaling_cur_freq (kHz) of cpu0..cpu7.
taskset -c 15 bash -c 'while :; do
    l=$EPOCHREALTIME
    for i in 0 1 2 3 4 5 6 7; do l+=" $(</sys/devices/system/cpu/cpu$i/cpufreq/scaling_cur_freq)"; done
    echo "$l"; sleep 0.2
done' >"$OUT/freq.txt" &
SAMPLER=$!

t0=$(date +%s)
bench_args=(--color never)
if [[ -n "$FILTER" ]]; then
    bench_args+=("$FILTER")
fi
TENFERRO_BENCH_THREADS=$T CRITERION_HOME="$OUT/criterion" \
    taskset -c "$CPUS" cargo bench -p tenferro-ad --bench softmax_row -- "${bench_args[@]}" 2>&1 |
    while IFS= read -r line; do printf '%s\t%s\n' "$EPOCHREALTIME" "$line"; done >"$OUT/bench.log"
wall=$(( $(date +%s) - t0 ))

kill "$SAMPLER" 2>/dev/null || true
SAMPLER=""

{
    verify_evo2_power_state
    echo "wall_s=$wall end=$(date -u -Is)"
} | tee -a "$OUT/meta.txt"

python3 -I "$D/harness/$DIR/summarize.py" \
    "$OUT" "$SHA" "$T" "$SLURM_JOB_ID" "$(hostname)" "$(nproc)" "$EXPECTED_ROWS" "$SIDE" "$TAG"
