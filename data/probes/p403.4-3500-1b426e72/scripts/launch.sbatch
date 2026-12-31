#!/usr/bin/env bash
cd "$SLURM_SUBMIT_DIR"
# Ten separate process launches per arm of the linalg cpu_overhead_gate binary,
# alternating BEFORE and AFTER (p403.4, tensor4all/tenferro-rs#3500).
#   BEFORE = 437bf9445ff8e20e4b43e5472e6d149142c85a69
#   AFTER  = 1b426e72cb051c60ce54fc140260c2ec1cdd2e23
# Each launch writes its own record dir under
# results/launches-<job>/{before,after}/launch-1 .. launch-10;
# summarize.py reports median and range per case per arm.
set -euo pipefail

D="$SLURM_SUBMIT_DIR"
HARNESS="$D/harness"
BEFORE_REV=437bf9445ff8e20e4b43e5472e6d149142c85a69
AFTER_REV=1b426e72cb051c60ce54fc140260c2ec1cdd2e23
LINALG_REL=crates/tenferro-one-route-linalg/examples/cpu_overhead_gate.rs
LINALG_SHA=0f1293696296f431e4f09cb3997db7b3236dccbd4e44450c6eefad6764550de2
BEFORE_BIN="$D/bin/cpu_overhead_gate-linalg-before"
BEFORE_BIN_SHA=cd3caae03bf104045cc576e4c3dbc2041ad9bf5c1a149ef7cee8905bdfa64e41
AFTER_BIN="$D/bin/cpu_overhead_gate-linalg-after"
N_LAUNCHES="${N_LAUNCHES:-10}"
OUT_ROOT="${OUT_ROOT:-$D/results/launches-${SLURM_JOB_ID:-rehearsal}}"
if [[ "$OUT_ROOT" != /* ]]; then OUT_ROOT="$D/$OUT_ROOT"; fi

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1 RUSTC_WRAPPER="" CARGO_BUILD_JOBS=16
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
if [[ -d /usr/lib/llvm-18/lib ]]; then export LIBCLANG_PATH=/usr/lib/llvm-18/lib; fi
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"

# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$HARNESS/scripts/evo2/run.sbatch"

verify_evo2_host
verify_evo2_power_state

for pair in "before:$BEFORE_REV" "after:$AFTER_REV"; do
    side="${pair%%:*}"
    rev="${pair#*:}"
    src="$D/$side"
    [[ -d "$src" ]] || { echo "ERROR: missing $src" >&2; exit 2; }
    [[ "$(git -C "$src" rev-parse HEAD)" == "$rev" ]] || { echo "ERROR: $side tree not at $rev" >&2; exit 2; }
    [[ -z "$(git -C "$src" status --porcelain)" ]] || { echo "ERROR: $side tree is dirty" >&2; exit 2; }
    [[ -f "$src/$LINALG_REL" ]] || { echo "ERROR: missing example $src/$LINALG_REL" >&2; exit 2; }
    actual=$(sha256sum "$src/$LINALG_REL" | awk '{print $1}')
    [[ "$actual" == "$LINALG_SHA" ]] || { echo "ERROR: $side example sha $actual != $LINALG_SHA" >&2; exit 2; }
done

[[ -x "$BEFORE_BIN" ]] || { echo "ERROR: missing binary $BEFORE_BIN" >&2; exit 2; }
ACTUAL_BEFORE_SHA=$(sha256sum "$BEFORE_BIN" | awk '{print $1}')
[[ "$ACTUAL_BEFORE_SHA" == "$BEFORE_BIN_SHA" ]] || { echo "ERROR: before binary sha $ACTUAL_BEFORE_SHA != $BEFORE_BIN_SHA" >&2; exit 2; }
[[ -x "$AFTER_BIN" ]] || { echo "ERROR: missing binary $AFTER_BIN (build job must run first)" >&2; exit 2; }
[[ -f "$AFTER_BIN.sha256" ]] || { echo "ERROR: missing $AFTER_BIN.sha256 (build job must run first)" >&2; exit 2; }
EXPECTED_AFTER_SHA=$(cat "$AFTER_BIN.sha256")
ACTUAL_AFTER_SHA=$(sha256sum "$AFTER_BIN" | awk '{print $1}')
[[ "$ACTUAL_AFTER_SHA" == "$EXPECTED_AFTER_SHA" ]] || { echo "ERROR: after binary sha $ACTUAL_AFTER_SHA != $EXPECTED_AFTER_SHA" >&2; exit 2; }

: "${SLURM_JOB_ID:?must run inside a Slurm job}"
mkdir -p "$OUT_ROOT/before" "$OUT_ROOT/after" "$D/launches/logs"

ALLOC_CPUS=$(awk -F':[\t ]*' '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
MEASURE_CPU=0
if ! expand_cpu_list "$ALLOC_CPUS" | grep -qx "$MEASURE_CPU"; then
    MEASURE_CPU=$(expand_cpu_list "$ALLOC_CPUS" | head -n 1)
fi
OBS_CPU=$(expand_cpu_list "$ALLOC_CPUS" | awk -v m="$MEASURE_CPU" '$1 != m {print; exit}')
[[ -n "$OBS_CPU" ]] || OBS_CPU="$MEASURE_CPU"

RUSTC_STR=$(rustc -V | tr '\n' ';')
CARGO_STR=$(cargo --version)
read_freq() { if [[ -r "$1" ]]; then tr -d '[:space:]' <"$1"; else echo n/a; fi; }
GOV=$(read_freq "/sys/devices/system/cpu/cpu$MEASURE_CPU/cpufreq/scaling_governor")
BOOST=$(read_freq "/sys/devices/system/cpu/cpu$MEASURE_CPU/cpufreq/boost")
MAXFREQ=$(read_freq "/sys/devices/system/cpu/cpu$MEASURE_CPU/cpufreq/scaling_max_freq")

echo "job=${SLURM_JOB_ID} host=$(hostname) start=$(date -u -Is) launches_per_arm=$N_LAUNCHES out=$OUT_ROOT"
echo "before_rev=$BEFORE_REV before_binary_sha256=$ACTUAL_BEFORE_SHA"
echo "after_rev=$AFTER_REV after_binary_sha256=$ACTUAL_AFTER_SHA example_sha256=$LINALG_SHA"
echo "alloc_cpus=$ALLOC_CPUS measured_cpu=$MEASURE_CPU observer_cpu=$OBS_CPU"
echo "governor=$GOV boost=$BOOST scaling_max_freq=$MAXFREQ"

START_EPOCH=$(date +%s)
for i in $(seq 1 "$N_LAUNCHES"); do
    for side in before after; do
        if [[ "$side" == before ]]; then
            REV="$BEFORE_REV"
            BIN="$BEFORE_BIN"
            BIN_SHA="$ACTUAL_BEFORE_SHA"
            ROLE="pr_previous_head"
        else
            REV="$AFTER_REV"
            BIN="$AFTER_BIN"
            BIN_SHA="$ACTUAL_AFTER_SHA"
            ROLE="pr_head"
        fi
        OUT="$OUT_ROOT/$side/launch-$i"
        mkdir -p "$OUT"
        {
            echo "revision=$REV"
            echo "side=$side"
            echo "revision_role=$ROLE"
            echo "suite=linalg"
            echo "round=launch-$i"
            echo "cell=$side-linalg-launch-$i"
            echo "example_rel=$LINALG_REL"
            echo "example_sha256=$LINALG_SHA"
            echo "job=$SLURM_JOB_ID"
            echo "partition=${SLURM_JOB_PARTITION:-unknown}"
            echo "host=$(hostname)"
            echo "nproc=$(nproc)"
            echo "nproc_all=$(nproc --all)"
            echo "alloc_cpus=$ALLOC_CPUS"
            echo "measured_cpu=$MEASURE_CPU"
            echo "observer_cpu=$OBS_CPU"
            echo "launch=$i"
            echo "start=$(date -u -Is)"
            echo "governor=$GOV"
            echo "boost=$BOOST"
            echo "scaling_max_freq=$MAXFREQ"
            echo "rustc=$RUSTC_STR"
            echo "cargo=$CARGO_STR"
            echo "binary_sha256=$BIN_SHA"
        } >"$OUT/meta.txt"
        verify_evo2_power_state >>"$OUT/meta.txt"
        wait_for_idle_allocation "$HARNESS" "$MEASURE_CPU" | tee -a "$OUT/meta.txt"
        python3 -I "$D/run_cell.py" \
            --binary "$BIN" \
            --out "$OUT" \
            --measure-cpu "$MEASURE_CPU" \
            --observer-cpu "$OBS_CPU" \
            --revision "$REV" \
            --side "$side" \
            --suite linalg \
            --round "launch-$i" \
            --job "$SLURM_JOB_ID" \
            --host "$(hostname)" \
            --nproc "$(nproc)" \
            --nproc-all "$(nproc --all)" \
            --governor "$GOV" \
            --boost "$BOOST" \
            --scaling-max-freq "$MAXFREQ" \
            --rustc "$RUSTC_STR" \
            --cargo "$CARGO_STR" \
            --example-sha256 "$LINALG_SHA"
        verify_evo2_power_state >>"$OUT/meta.txt"
        {
            echo "end=$(date -u -Is)"
            echo "rc=0"
        } >>"$OUT/meta.txt"
    done
done

verify_evo2_power_state
echo "job=$SLURM_JOB_ID kind=linalg-launches before_sha256=$ACTUAL_BEFORE_SHA after_sha256=$ACTUAL_AFTER_SHA rc=0 wall_s=$(( $(date +%s) - START_EPOCH ))" >>"$D/events.log"

python3 -I "$D/launches/summarize.py" "$OUT_ROOT/before"
python3 -I "$D/launches/summarize.py" "$OUT_ROOT/after"
python3 -I "$D/launches/summarize_arms.py" "$OUT_ROOT"
