#!/usr/bin/env bash
cd "$SLURM_SUBMIT_DIR"
# usage: job.sbatch [--dry-run] build
#        job.sbatch [--dry-run] cell <round 1..10>
#
# tensor4all-rs#1971 (treetn shared first-child prefixes) before/after probe on
# evo2.  Uses the author's registered harness from
# docs/experiments/issue-1962-shared-prefixes of tensor4all-rs.
#   BEFORE = c6fd85a96adb5de5d0881038f3a45944f0607d6b (first parent of the merge)
#   AFTER  = a6c6cc77a586590422f7ef9df20dd90df5ab2751 (merge commit of PR #1971)
# One build job builds both revisions and gates the cell jobs with afterok.
# One cell job per registered round runs all processes of that round in the
# registered order.  The cell logs concatenate into one report.py input log.
set -euo pipefail

BEFORE_SHA=c6fd85a96adb5de5d0881038f3a45944f0607d6b
AFTER_SHA=a6c6cc77a586590422f7ef9df20dd90df5ab2751
WORK_ROOT="${P398_WORK_ROOT:-/home/shinaoka/work/p398.3-tensor4all1971}"
SLOT_ROOT="${P398_SLOT_ROOT:-/home/shinaoka/work/p398.3-tensor4all1971-slot}"
REHEARSAL="${P398_REHEARSAL:-0}"
export REHEARSAL
ROUNDS=10
REPS=3

export PATH="$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN="${P398_RUSTUP_TOOLCHAIN:-1.99.1}"
export RUSTC_WRAPPER=""
export CARGO_BUILD_JOBS="${P398_CARGO_BUILD_JOBS:-16}"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

DRY=0
if [[ "${1:-}" == --dry-run ]]; then DRY=1; shift; fi
KIND=${1:?build or cell}
ROUND=""
if [[ "$KIND" == cell ]]; then
    ROUND=${2:?round number 1..10}
    [[ "$ROUND" =~ ^[0-9]+$ && "$ROUND" -ge 1 && "$ROUND" -le "$ROUNDS" ]] || {
        echo "ERROR: bad round '$ROUND'" >&2; exit 2;
    }
elif [[ "$KIND" != build ]]; then
    echo "ERROR: bad kind '$KIND'" >&2; exit 2
fi

[[ -f "$WORK_ROOT/guard.sh" ]] || { echo "ERROR: missing $WORK_ROOT/guard.sh" >&2; exit 2; }
# shellcheck source=/dev/null
source "$WORK_ROOT/guard.sh"
verify_evo2_host
verify_evo2_power_state
for f in "$WORK_ROOT/probe/src/main.rs" "$WORK_ROOT/probe/src/reference.rs" \
         "$WORK_ROOT/probe/harness-Cargo.toml" "$WORK_ROOT/probe/harness-Cargo.lock" \
         "$WORK_ROOT/report.py"; do
    [[ -f "$f" ]] || { echo "ERROR: missing $f" >&2; exit 2; }
done

HARNESS_REVISION="$(cat "$WORK_ROOT/harness_revision.txt" 2>/dev/null || echo unknown)"
PROBE_SHA="$(sha256sum "$WORK_ROOT/probe/src/main.rs" | awk '{print $1}')"
REF_SHA="$(sha256sum "$WORK_ROOT/probe/src/reference.rs" | awk '{print $1}')"
RUSTC_VERSION="$(rustc --version | tr '\n' ';' | sed 's/;$//')"

if (( DRY )); then
    echo "dry-run ok: kind=$KIND round=${ROUND:-n/a} before=$BEFORE_SHA after=$AFTER_SHA harness_repo=$HARNESS_REVISION probe_sha256=$PROBE_SHA reference_sha256=$REF_SHA"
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
        echo "reference_sha256=$REF_SHA"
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
        echo "rustc=$RUSTC_VERSION"
        echo "cargo=$(cargo --version)"
    } >"$OUT/meta.txt"
    verify_evo2_power_state >>"$OUT/meta.txt" 2>&1

    for side in base cand; do
        if [[ "$side" == base ]]; then sha="$BEFORE_SHA"; else sha="$AFTER_SHA"; fi
        repo="$SLOT_ROOT/$side/repo"
        harness="$SLOT_ROOT/$side/harness"
        [[ -d "$repo/.git" || -f "$repo/.git" ]] || { echo "ERROR: missing $repo" >&2; exit 2; }
        actual="$(git -C "$repo" rev-parse HEAD)"
        [[ "$actual" == "$sha" ]] || { echo "ERROR: $side is $actual, expected $sha" >&2; exit 2; }
        mkdir -p "$harness/src"
        cp "$WORK_ROOT/probe/src/main.rs" "$WORK_ROOT/probe/src/reference.rs" "$harness/src/"
        cp "$WORK_ROOT/probe/harness-Cargo.toml" "$harness/Cargo.toml"
        cp "$WORK_ROOT/probe/harness-Cargo.lock" "$harness/Cargo.lock"
        echo "build $side start=$(date -u -Is) sha=$sha"
        (cd "$harness" && CARGO_TARGET_DIR="$SLOT_ROOT/target-$side" \
            cargo build --release --locked --quiet)
        bin="$SLOT_ROOT/bin/shared_prefixes-$side"
        cp "$SLOT_ROOT/target-$side/release/shared_prefixes" "$bin"
        chmod +x "$bin"
        bsha="$(sha256sum "$bin" | awk '{print $1}')"
        echo "binary_sha256[$side]=$bsha" >>"$OUT/meta.txt"
        echo "built $side bin=$bin sha256=$bsha end=$(date -u -Is)"
        # Untimed smoke run of each built binary (smallest registered topology
        # and bond, one rep; not production rows).
        BATCH_CHIS=16 BATCH_NS=1000 "$bin" 1 1 comb >"$OUT/smoke-$side.log"
        grep -q 'max_rel_diff .* OK' "$OUT/smoke-$side.log" || {
            echo "ERROR: smoke run failed for $side" >&2; exit 1;
        }
    done
    host_line="HOST $(LC_ALL=C lscpu | awk -F: '/^Model name/{gsub(/^ +/,"",$2); print $2}') kernel $(uname -r) $RUSTC_VERSION"
    {
        printf '%s\n' "$host_line"
        printf 'BINARY base sha256 %s\n' "$(sha256sum "$SLOT_ROOT/bin/shared_prefixes-base" | awk '{print $1}')"
        printf 'BINARY cand sha256 %s\n' "$(sha256sum "$SLOT_ROOT/bin/shared_prefixes-cand" | awk '{print $1}')"
    } >"$WORK_ROOT/results/header.txt.tmp"
    mv "$WORK_ROOT/results/header.txt.tmp" "$WORK_ROOT/results/header.txt"
    echo "end=$(date -u -Is)" >>"$OUT/meta.txt"
    META_DONE=1
    echo "BUILD_OK job=$JOB_ID before=$BEFORE_SHA after=$AFTER_SHA"
    exit 0
fi

# Cell job: one registered round of the author's run.sh.
CPU_BASE="${P398_CPU_BASE:-0}"
OUT="$WORK_ROOT/results/round-$(printf '%02d' "$ROUND")"
LOG="$OUT/run.log"
mkdir -p "$OUT"
META_DONE=0
START_EPOCH=$(date +%s)
on_exit_cell() {
    local rc=$?
    if [[ "$META_DONE" != 1 ]]; then
        { echo "end=$(date -u -Is)"; echo "wall_s=$(( $(date +%s) - START_EPOCH ))"; echo "rc=$rc"; } >>"$OUT/meta.txt"
    fi
    echo "job=$JOB_ID kind=cell round=$ROUND rc=$rc wall_s=$(( $(date +%s) - START_EPOCH ))" >>"$WORK_ROOT/events.log"
}
trap on_exit_cell EXIT
{
    echo "round=$ROUND"
    echo "before_sha=$BEFORE_SHA"
    echo "after_sha=$AFTER_SHA"
    echo "harness_revision=$HARNESS_REVISION"
    echo "probe_sha256=$PROBE_SHA"
    echo "reference_sha256=$REF_SHA"
    echo "job_id=$JOB_ID"
    echo "partition=${SLURM_JOB_PARTITION:-rehearsal}"
    echo "host=$(hostname)"
    echo "nproc=$(nproc)"
    echo "nproc_all=$(nproc --all)"
    echo "alloc_cpus=$(read_cpus_allowed_list)"
    echo "start=$(date -u -Is)"
    echo "governor=$(tr -d '[:space:]' </sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
    echo "boost=$(tr -d '[:space:]' </sys/devices/system/cpu/cpu0/cpufreq/boost 2>/dev/null || echo unknown)"
    echo "rustc=$RUSTC_VERSION"
} >"$OUT/meta.txt"
verify_evo2_power_state >>"$OUT/meta.txt" 2>&1

for side in base cand; do
    bin="$SLOT_ROOT/bin/shared_prefixes-$side"
    [[ -x "$bin" ]] || { echo "ERROR: missing binary $bin" >&2; exit 1; }
    bsha="$(sha256sum "$bin" | awk '{print $1}')"
    echo "binary_sha256[$side]=$bsha" >>"$OUT/meta.txt"
done

busy_ticks() { awk '/^cpu[0-7] /{t += $2+$3+$4+$7+$8+$9} END{print t}' /proc/stat; }
busy() {
    local before
    before=$(busy_ticks)
    sleep 2
    awk -v d=$(($(busy_ticks) - before)) -v hz="$(getconf CLK_TCK)" 'BEGIN{printf "%.2f", d / hz / 2}'
}
cpu() { cat "/sys/devices/system/cpu/$1" 2>/dev/null || echo unknown; }
load() { echo "$(date -u +%FT%TZ) load1 $(cut -d' ' -f1 /proc/loadavg)"; }
modes() { echo "governor $(cpu cpu0/cpufreq/scaling_governor) boost $(cpu cpufreq/boost) core0_khz $(cpu cpu0/cpufreq/scaling_cur_freq)"; }
timed() {
    local side=$1 threads=$2 id
    id="$1 threads $2 round $3 trees $(IFS=+ && echo "${*:4}")"
    shift 3
    echo "STATE $id $(load) l3_busy_cpus $(busy) $(modes)"
    echo "RUN $id"
    RAYON_NUM_THREADS=$threads taskset -c "$CPU_BASE-$((CPU_BASE + threads - 1))" \
        "$SLOT_ROOT/bin/shared_prefixes-$side" "$threads" "$REPS" "$@"
    echo "END $id $(load) $(modes)"
}

run_round() {
    if (( ROUND == 1 )) && [[ "$REHEARSAL" != "1" ]]; then
        sleep "${P398_SETTLE:-30}"
    fi
    local order
    if (( ROUND % 2 == 1 )); then order="base cand"; else order="cand base"; fi
    for threads in 1 4; do
        for side in $order; do
            BATCH_NS=100000 timed "$side" "$threads" "$ROUND" comb binary
            BATCH_NS=10000 BATCH_ARMS=flat,flat_wide timed "$side" "$threads" "$ROUND" hub
            BATCH_NS=10000 BATCH_ARMS=flat,flat_wide,flat_b16,flat_b64 \
                timed "$side" "$threads" "$ROUND" spread16 spread64
        done
    done
}

run_round 2>&1 | tee "$LOG"
{
    verify_evo2_power_state
    echo "end=$(date -u -Is)"
    echo "rc=0"
} >>"$OUT/meta.txt"
META_DONE=1
echo "CELL_OK job=$JOB_ID round=$ROUND"
