#!/usr/bin/env bash
cd "$SLURM_SUBMIT_DIR"
# usage: job.sbatch [--dry-run] build
#        job.sbatch [--dry-run] cell <threads 1|8> <form>
#
# p389.1: tenferro-rs#3486 SoftmaxRow VJP before/after probe on evo2.
#   BEFORE = 3ad34cdb6f4fb9ea16d710a921764c43fc4bea87 (merge base of PR #3486
#            with origin/main, verified an ancestor of origin/main)
#   AFTER  = ce5ea26abbb0d127b87583c53e5b64799a55a2e3 (PR #3486 head)
# One build job builds both revisions and gates the cell jobs with afterok.
# One cell job per (threads, form) runs the 20 VJP cells of that form at that
# thread count in alternating ABBA rounds (default 4 paired rounds = 8 runs):
# 2 dtypes x 5 shape/axis cases x 2 VJP modes (eager_backward,
# traced_forward_backward).  The cell list and 1T/8T settings follow
# tenferro-rs#3475/#3486; the bench is the softmax_row.rs of
# tenferro-benchmark#725.
set -euo pipefail

BEFORE_SHA=3ad34cdb6f4fb9ea16d710a921764c43fc4bea87
AFTER_SHA=ce5ea26abbb0d127b87583c53e5b64799a55a2e3
WORK_ROOT="${P389_WORK_ROOT:-/home/shinaoka/work/p389.1-tenferro3486}"
SLOT_ROOT="${P389_SLOT_ROOT:-/home/shinaoka/projects/workers/evo-w8/p389.1-3486}"
BENCH=crates/tenferro-ad/benches/softmax_row.rs
REHEARSAL="${P389_REHEARSAL:-0}"
export REHEARSAL
ROUNDS="${P389_ROUNDS:-4}"
EXPECTED_ROWS=20

export PATH="$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN="${P389_RUSTUP_TOOLCHAIN:-1.100.1}"
export RUSTC_WRAPPER=""
export CARGO_BUILD_JOBS="${P389_CARGO_BUILD_JOBS:-16}"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

DRY=0
if [[ "${1:-}" == --dry-run ]]; then DRY=1; shift; fi
KIND=${1:?build or cell}
THREADS=""
FORM=""
FORM_TAG=""
CPUS=""
if [[ "$KIND" == cell ]]; then
    THREADS=${2:?thread count (1 or 8)}
    FORM=${3:?form (softmax|log_softmax|masked_softmax|masked_log_softmax)}
    case "$THREADS" in
        1) CPUS="0" ;;
        8) CPUS="0-7" ;;
        *) echo "ERROR: unsupported thread count '$THREADS' (expected 1 or 8)" >&2; exit 2 ;;
    esac
    case "$FORM" in
        softmax) FORM_TAG="softmax" ;;
        log_softmax) FORM_TAG="log" ;;
        masked_softmax) FORM_TAG="masked" ;;
        masked_log_softmax) FORM_TAG="masked-log" ;;
        *) echo "ERROR: unsupported form '$FORM'" >&2; exit 2 ;;
    esac
    [[ "$ROUNDS" =~ ^[1-4]$ ]] || { echo "ERROR: bad rounds '$ROUNDS'" >&2; exit 2; }
elif [[ "$KIND" != build ]]; then
    echo "ERROR: bad kind '$KIND'" >&2; exit 2
fi

[[ -f "$WORK_ROOT/guard.sh" ]] || { echo "ERROR: missing $WORK_ROOT/guard.sh" >&2; exit 2; }
# shellcheck source=/dev/null
source "$WORK_ROOT/guard.sh"
verify_evo2_host
verify_evo2_power_state
python3 -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' "$WORK_ROOT/summarize.py"
python3 -I -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' "$WORK_ROOT/analyze.py"
[[ -f "$WORK_ROOT/softmax_row.rs" ]] || { echo "ERROR: missing $WORK_ROOT/softmax_row.rs" >&2; exit 2; }

check_tree() {
    local side="$1" sha="$2"
    local dir="$SLOT_ROOT/$side"
    [[ -d "$dir/.git" || -f "$dir/.git" ]] || { echo "ERROR: missing $dir" >&2; return 2; }
    local actual
    actual="$(git -C "$dir" rev-parse HEAD)"
    [[ "$actual" == "$sha" ]] || { echo "ERROR: $side is $actual, expected $sha" >&2; return 2; }
    cmp "$WORK_ROOT/softmax_row.rs" "$dir/$BENCH" || {
        echo "ERROR: $side bench differs from $WORK_ROOT/softmax_row.rs" >&2; return 2;
    }
    grep -q 'name = "softmax_row"' "$dir/crates/tenferro-ad/Cargo.toml" || {
        echo "ERROR: $side Cargo.toml has no softmax_row bench target" >&2; return 2;
    }
}
check_tree before "$BEFORE_SHA"
check_tree after "$AFTER_SHA"

HARNESS_REVISION="$(cat "$WORK_ROOT/harness_revision.txt" 2>/dev/null || echo unknown)"
BENCH_SHA="$(sha256sum "$WORK_ROOT/softmax_row.rs" | awk '{print $1}')"
RUSTC_VERSION="$(rustc -V | tr '\n' ';' | sed 's/;$//')"
RUSTC_HASH="$(rustc -vV | awk '/^commit-hash:/ {print $2}')"
if [[ "$KIND" == cell ]]; then
    FILTER="^softmax_row/t${THREADS}/${FORM}/.*/(eager_backward|traced_forward_backward)\$"
    DRY_EXTRA="threads=$THREADS form=$FORM tag=$FORM_TAG cpus=$CPUS filter=$FILTER expected_rows=$EXPECTED_ROWS rounds=$ROUNDS"
else
    DRY_EXTRA=""
fi

if (( DRY )); then
    echo "dry-run ok: kind=$KIND ${DRY_EXTRA:+$DRY_EXTRA }before=$BEFORE_SHA after=$AFTER_SHA harness_repo=$HARNESS_REVISION bench_sha256=$BENCH_SHA rustc_hash=$RUSTC_HASH rehearsal=$REHEARSAL"
    exit 0
fi

if [[ "$REHEARSAL" == "1" ]]; then
    JOB_ID="${SLURM_JOB_ID:-rehearsal}"
else
    : "${SLURM_JOB_ID:?must run inside a Slurm job}"
    JOB_ID="$SLURM_JOB_ID"
fi
JOB_PARTITION="${SLURM_JOB_PARTITION:-rehearsal}"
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
        echo "bench_sha256=$BENCH_SHA"
        echo "before_sha=$BEFORE_SHA"
        echo "after_sha=$AFTER_SHA"
        echo "job_id=$JOB_ID"
        echo "partition=$JOB_PARTITION"
        echo "host=$(hostname)"
        echo "nproc=$(nproc)"
        echo "nproc_all=$(nproc --all)"
        echo "alloc_cpus=$(read_cpus_allowed_list)"
        echo "start=$(date -u -Is)"
        echo "governor=$(tr -d '[:space:]' </sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
        echo "boost=$(tr -d '[:space:]' </sys/devices/system/cpu/cpu0/cpufreq/boost 2>/dev/null || echo unknown)"
        echo "rustc=$RUSTC_VERSION"
        echo "rustc_commit_hash=$RUSTC_HASH"
        echo "cargo=$(cargo --version)"
        echo "rehearsal=$REHEARSAL"
    } >"$OUT/meta.txt"
    verify_evo2_power_state >>"$OUT/meta.txt" 2>&1

    for side in before after; do
        if [[ "$side" == before ]]; then sha="$BEFORE_SHA"; else sha="$AFTER_SHA"; fi
        dir="$SLOT_ROOT/$side"
        echo "build $side start=$(date -u -Is) sha=$sha"
        (cd "$dir" && CARGO_TARGET_DIR="$SLOT_ROOT/target-$side" \
            cargo bench -p tenferro-ad --bench softmax_row --no-run)
        echo "built $side end=$(date -u -Is)"
        echo "cargo_lock_sha256[$side]=$(sha256sum "$dir/Cargo.lock" | awk '{print $1}')" >>"$OUT/meta.txt"
        echo "strided_nn_version[$side]=$(awk '/^name = "strided-nn"$/{getline; print $3}' "$dir/Cargo.lock")" >>"$OUT/meta.txt"
    done
    echo "end=$(date -u -Is)" >>"$OUT/meta.txt"
    META_DONE=1
    echo "BUILD_OK job=$JOB_ID before=$BEFORE_SHA after=$AFTER_SHA"
    exit 0
fi

# Cell job: one (threads, form) cellset, alternating ABBA paired rounds.
SAMPLER=""
META_DONE=0
START_EPOCH=$(date +%s)
CURRENT_OUT=""
on_exit_cell() {
    local rc=$?
    if [[ "$META_DONE" != 1 && -n "$CURRENT_OUT" ]]; then
        { echo "end=$(date -u -Is)"; echo "wall_s=$(( $(date +%s) - START_EPOCH ))"; echo "rc=$rc"; } >>"$CURRENT_OUT/meta.txt"
    fi
    echo "job=$JOB_ID kind=cell threads=$THREADS form=$FORM_TAG rc=$rc wall_s=$(( $(date +%s) - START_EPOCH ))" >>"$WORK_ROOT/events.log"
}
trap on_exit_cell EXIT

ORDER=()
for (( r = 1; r <= ROUNDS; r++ )); do
    if (( r % 2 == 1 )); then
        ORDER+=("before r$r" "after r$r")
    else
        ORDER+=("after r$r" "before r$r")
    fi
done

for spec in "${ORDER[@]}"; do
    read -r side round <<<"$spec"
    if [[ "$side" == before ]]; then sha="$BEFORE_SHA"; else sha="$AFTER_SHA"; fi
    OUT="$WORK_ROOT/results/t${THREADS}-${FORM_TAG}-${side}-${round}"
    mkdir -p "$OUT"
    if [[ -f "$OUT/rows.tsv" ]] && [[ "$(($(wc -l < "$OUT/rows.tsv") - 1))" == "$EXPECTED_ROWS" ]]; then
        echo "skip completed $OUT/rows.tsv rows=$EXPECTED_ROWS"
        continue
    fi
    CURRENT_OUT="$OUT"
    META_DONE=0
    cd "$SLOT_ROOT/$side"
    export CARGO_TARGET_DIR="$SLOT_ROOT/target-$side"
    cargo bench -p tenferro-ad --bench softmax_row --no-run

    {
        echo "revision=$sha side=$side stage=quiet cell=t${THREADS}-${FORM_TAG} round=$round threads=$THREADS form=$FORM cpus=$CPUS job=$JOB_ID partition=$JOB_PARTITION"
        echo "revision_before=$BEFORE_SHA revision_after=$AFTER_SHA"
        echo "host=$(hostname) nproc=$(nproc) nproc_all=$(nproc --all) start=$(date -u -Is)"
        echo "harness_revision=$HARNESS_REVISION bench_sha256=$BENCH_SHA"
        echo "cargo_lock_sha256=$(sha256sum Cargo.lock | awk '{print $1}')"
        echo "strided_nn_version=$(awk '/^name = \"strided-nn\"$/{getline; print $3}' Cargo.lock)"
        echo "rustc=$RUSTC_VERSION"
        echo "rustc_commit_hash=$RUSTC_HASH"
        echo "cargo=$(cargo --version)"
        echo "rehearsal=$REHEARSAL"
    } >"$OUT/meta.txt"
    verify_evo2_power_state >>"$OUT/meta.txt" 2>&1
    check_idle "$CPUS" | tee -a "$OUT/meta.txt"
    echo "loadavg_start=$(cat /proc/loadavg)" >>"$OUT/meta.txt"

    local_sampler_cpu="15"
    local_sample_last="7"
    if [[ "$REHEARSAL" == "1" ]]; then
        local_sampler_cpu=$(( $(nproc --all) - 1 ))
        local_sample_last=$(( $(nproc --all) - 1 ))
        (( local_sample_last > 7 )) && local_sample_last=7
    fi
    taskset -c "$local_sampler_cpu" bash -c "while :; do
        l=\$EPOCHREALTIME
        for i in \$(seq 0 $local_sample_last); do l+=\" \$(</sys/devices/system/cpu/cpu\$i/cpufreq/scaling_cur_freq)\"; done
        echo \"\$l\"; sleep 0.2
    done" >"$OUT/freq.txt" &
    SAMPLER=$!

    t0=$(date +%s)
    TENFERRO_BENCH_THREADS="$THREADS" CRITERION_HOME="$OUT/criterion" \
        taskset -c "$CPUS" cargo bench -p tenferro-ad --bench softmax_row -- --color never "$FILTER" 2>&1 |
        while IFS= read -r line; do printf '%s\t%s\n' "$EPOCHREALTIME" "$line"; done >"$OUT/bench.log"
    wall=$(( $(date +%s) - t0 ))

    kill "$SAMPLER" 2>/dev/null || true
    SAMPLER=""

    {
        verify_evo2_power_state
        echo "wall_s=$wall end=$(date -u -Is)"
    } >>"$OUT/meta.txt"

    python3 -I "$WORK_ROOT/summarize.py" \
        "$OUT" "$sha" "$THREADS" "$JOB_ID" "$(hostname)" "$(nproc)" "$EXPECTED_ROWS" "$side" "$FORM_TAG"
    rm -rf "$OUT/criterion"
    {
        echo "rc=0"
    } >>"$OUT/meta.txt"
    META_DONE=1
    echo "round done: threads=$THREADS form=$FORM_TAG side=$side round=$round wall_s=$wall rows=$EXPECTED_ROWS"
done
echo "CELL_OK job=$JOB_ID threads=$THREADS form=$FORM_TAG"
