#!/usr/bin/env bash
cd "$SLURM_SUBMIT_DIR"
# usage: job.sbatch [--dry-run] build after
#        job.sbatch [--dry-run] cell <name>
# One cell per `sbatch --exclusive` job on evo2 partition=perf.
# The build job is the parent of its cells (afterok); cells chain with afterany.
#
# evo2 cpu_overhead_gate for tensor4all/tenferro-rs#3500 (p403.4).
#   BEFORE = 437bf9445ff8e20e4b43e5472e6d149142c85a69 (previous PR #3500 head)
#   AFTER  = 1b426e72cb051c60ce54fc140260c2ec1cdd2e23 (PR #3500 head, one-route/s2-t9-linalg)
# Suite sources (sha256 per pin; both unchanged between BEFORE and AFTER):
#   fft    crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs
#          sha256 a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813
#   linalg crates/tenferro-one-route-linalg/examples/cpu_overhead_gate.rs
#          sha256 0f1293696296f431e4f09cb3997db7b3236dccbd4e44450c6eefad6764550de2
set -euo pipefail

D="$SLURM_SUBMIT_DIR"
HARNESS="$D/harness"
BEFORE_REV=437bf9445ff8e20e4b43e5472e6d149142c85a69
AFTER_REV=1b426e72cb051c60ce54fc140260c2ec1cdd2e23
BEFORE_FFT_BIN_SHA=6c1073769c3e0643a303ca35fcedaeb17ee0686f57ad02ce3febf56f2733fd2f
BEFORE_LINALG_BIN_SHA=cd3caae03bf104045cc576e4c3dbc2041ad9bf5c1a149ef7cee8905bdfa64e41
FFT_REL=crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs
FFT_SHA=a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813
LINALG_REL=crates/tenferro-one-route-linalg/examples/cpu_overhead_gate.rs
LINALG_SHA=0f1293696296f431e4f09cb3997db7b3236dccbd4e44450c6eefad6764550de2
CELLS="$D/cells.tsv"

DRY=0
if [[ "${1:-}" == --dry-run ]]; then DRY=1; shift; fi
KIND=${1:?build or cell}
SIDE=""
SUITE=""
ROUND=""
CELL=""

if [[ "$KIND" == build ]]; then
    SIDE=${2:?after}
    [[ "$SIDE" == after ]] || { echo "ERROR: only build after is supported" >&2; exit 2; }
elif [[ "$KIND" == cell ]]; then
    CELL=${2:?cell name}
    row=$(awk -F'\t' -v c="$CELL" '$1 == c {print; found=1; exit} END {if (!found) exit 1}' "$CELLS") || {
        echo "ERROR: unknown cell '$CELL'" >&2; exit 2;
    }
    IFS=$'\t' read -r _ SIDE SUITE ROUND <<<"$row"
else
    echo "ERROR: bad kind '$KIND'" >&2; exit 2
fi

[[ "$SIDE" =~ ^(before|after)$ ]] || { echo "ERROR: bad side '$SIDE'" >&2; exit 2; }
if [[ "$SIDE" == before ]]; then
    REV="$BEFORE_REV"
    SRC="$D/before"
    ROLE="pr_previous_head"
else
    REV="$AFTER_REV"
    SRC="$D/after"
    ROLE="pr_head"
fi

[[ -d "$SRC" ]] || { echo "ERROR: missing $SRC" >&2; exit 2; }
[[ "$(git -C "$SRC" rev-parse HEAD)" == "$REV" ]] || { echo "ERROR: $SRC not at $REV" >&2; exit 2; }
STATUS=$(git -C "$SRC" status --porcelain)
[[ -z "$STATUS" ]] || { echo "ERROR: $SIDE tree is dirty: $STATUS" >&2; exit 2; }

if [[ "$KIND" == cell ]]; then
    case "$SUITE" in
        fft) EXAMPLE_REL="$FFT_REL"; EXAMPLE_SHA="$FFT_SHA" ;;
        linalg) EXAMPLE_REL="$LINALG_REL"; EXAMPLE_SHA="$LINALG_SHA" ;;
        *) echo "ERROR: bad suite '$SUITE'" >&2; exit 2 ;;
    esac
    [[ -f "$SRC/$EXAMPLE_REL" ]] || { echo "ERROR: missing example $SRC/$EXAMPLE_REL" >&2; exit 2; }
    ACTUAL_EXAMPLE_SHA=$(sha256sum "$SRC/$EXAMPLE_REL" | awk '{print $1}')
    [[ "$ACTUAL_EXAMPLE_SHA" == "$EXAMPLE_SHA" ]] || { echo "ERROR: example sha $ACTUAL_EXAMPLE_SHA != $EXAMPLE_SHA" >&2; exit 2; }
    BIN="$D/bin/cpu_overhead_gate-$SUITE-$SIDE"
fi

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1 RUSTC_WRAPPER="" CARGO_BUILD_JOBS=16
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
if [[ -d /usr/lib/llvm-18/lib ]]; then export LIBCLANG_PATH=/usr/lib/llvm-18/lib; fi
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"

# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$HARNESS/scripts/evo2/run.sbatch"

verify_evo2_host
verify_evo2_power_state

if (( DRY )); then
    cargo --version
    rustc --version
    echo "dry-run ok: kind=$KIND side=$SIDE suite=${SUITE:-n/a} round=${ROUND:-n/a} cell=${CELL:-n/a} revision=$REV role=$ROLE example_rel=${EXAMPLE_REL:-n/a} example_sha=${EXAMPLE_SHA:-n/a} binary=${BIN:-n/a}"
    exit 0
fi

: "${SLURM_JOB_ID:?must run inside a Slurm job}"
mkdir -p "$D/logs" "$D/results" "$D/bin"

if [[ "$KIND" == build ]]; then
    trap 'echo "job=$SLURM_JOB_ID kind=build side=$SIDE rc=$?" >>"$D/events.log"' EXIT
    export CARGO_TARGET_DIR="$D/target-$SIDE"
    cd "$SRC"
    echo "build start=$(date -u -Is) side=$SIDE rev=$REV role=$ROLE host=$(hostname) nproc=$(nproc) job=$SLURM_JOB_ID"

    build_one() {
        local suite="$1" crate="$2" rel="$3" sha="$4" actual out sha_file
        [[ -f "$SRC/$rel" ]] || { echo "ERROR: missing example $SRC/$rel" >&2; return 2; }
        actual=$(sha256sum "$SRC/$rel" | awk '{print $1}')
        [[ "$actual" == "$sha" ]] || { echo "ERROR: $suite example sha $actual != $sha" >&2; return 2; }
        cargo build --release --locked -p "$crate" --example cpu_overhead_gate
        out="$D/bin/cpu_overhead_gate-$suite-$SIDE"
        [[ -x "$CARGO_TARGET_DIR/release/examples/cpu_overhead_gate" ]] || {
            echo "ERROR: missing example binary for $suite" >&2; return 1;
        }
        cp "$CARGO_TARGET_DIR/release/examples/cpu_overhead_gate" "$out"
        chmod 0755 "$out"
        sha_file="$out.sha256"
        sha256sum "$out" | awk '{print $1}' >"$sha_file"
        echo "suite=$suite example_rel=$rel example_sha256=$actual binary=$out binary_sha256=$(cat "$sha_file")"
    }

    build_one fft tenferro-one-route-fft "$FFT_REL" "$FFT_SHA"
    build_one linalg tenferro-one-route-linalg "$LINALG_REL" "$LINALG_SHA"
    rustc -V
    cargo --version
    echo "revision=$(git -C "$SRC" rev-parse HEAD)"
    echo "role=$ROLE"
    echo "fft_example_sha256=$FFT_SHA"
    echo "linalg_example_sha256=$LINALG_SHA"
    echo "fft_binary_sha256=$(cat "$D/bin/cpu_overhead_gate-fft-after.sha256")"
    echo "linalg_binary_sha256=$(cat "$D/bin/cpu_overhead_gate-linalg-after.sha256")"
    echo "build done=$(date -u -Is)"
    exit 0
fi

cd "$SRC"
[[ -x "$BIN" ]] || { echo "ERROR: missing binary $BIN (build job must run first)" >&2; exit 1; }
ACTUAL_BIN_SHA=$(sha256sum "$BIN" | awk '{print $1}')
if [[ "$SIDE" == before ]]; then
    case "$SUITE" in
        fft) EXPECTED_BIN_SHA="$BEFORE_FFT_BIN_SHA" ;;
        linalg) EXPECTED_BIN_SHA="$BEFORE_LINALG_BIN_SHA" ;;
    esac
else
    SHA_FILE="$BIN.sha256"
    [[ -f "$SHA_FILE" ]] || { echo "ERROR: missing $SHA_FILE (build job must run first)" >&2; exit 2; }
    EXPECTED_BIN_SHA=$(cat "$SHA_FILE")
fi
[[ "$ACTUAL_BIN_SHA" == "$EXPECTED_BIN_SHA" ]] || { echo "ERROR: $SIDE $SUITE binary sha $ACTUAL_BIN_SHA != $EXPECTED_BIN_SHA" >&2; exit 2; }
OUT="$D/results/${CELL}-${SLURM_JOB_ID}"
mkdir -p "$OUT"
START_EPOCH=$(date +%s)
on_exit() {
    local rc=$?
    {
        echo "end=$(date -u -Is)"
        echo "wall_s=$(( $(date +%s) - START_EPOCH ))"
        echo "rc=$rc"
    } >>"$OUT/meta.txt"
    echo "job=$SLURM_JOB_ID cell=$CELL rc=$rc wall_s=$(( $(date +%s) - START_EPOCH ))" >>"$D/events.log"
}
trap on_exit EXIT

ALLOC_CPUS=$(awk -F':[\t ]*' '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
MEASURE_CPU=0
if ! expand_cpu_list "$ALLOC_CPUS" | grep -qx "$MEASURE_CPU"; then
    MEASURE_CPU=$(expand_cpu_list "$ALLOC_CPUS" | head -n 1)
fi
OBS_CPU=$(expand_cpu_list "$ALLOC_CPUS" | awk -v m="$MEASURE_CPU" '$1 != m {print; exit}')
[[ -n "$OBS_CPU" ]] || OBS_CPU="$MEASURE_CPU"

RUSTC_STR=$(rustc -V | tr '\n' ';')
CARGO_STR=$(cargo --version)
GOV=$(tr -d '[:space:]' </sys/devices/system/cpu/cpu"$MEASURE_CPU"/cpufreq/scaling_governor)
BOOST=$(tr -d '[:space:]' </sys/devices/system/cpu/cpu"$MEASURE_CPU"/cpufreq/boost)
MAXFREQ=$(tr -d '[:space:]' </sys/devices/system/cpu/cpu"$MEASURE_CPU"/cpufreq/scaling_max_freq)

{
    echo "revision=$REV"
    echo "side=$SIDE"
    echo "revision_role=$ROLE"
    echo "suite=$SUITE"
    echo "round=$ROUND"
    echo "cell=$CELL"
    echo "example_rel=$EXAMPLE_REL"
    echo "example_sha256=$EXAMPLE_SHA"
    echo "job=$SLURM_JOB_ID"
    echo "partition=${SLURM_JOB_PARTITION:-unknown}"
    echo "host=$(hostname)"
    echo "nproc=$(nproc)"
    echo "nproc_all=$(nproc --all)"
    echo "alloc_cpus=$ALLOC_CPUS"
    echo "measured_cpu=$MEASURE_CPU"
    echo "observer_cpu=$OBS_CPU"
    echo "start=$(date -u -Is)"
    echo "governor=$GOV"
    echo "boost=$BOOST"
    echo "scaling_max_freq=$MAXFREQ"
    echo "rustc=$RUSTC_STR"
    echo "cargo=$CARGO_STR"
    echo "binary_sha256=$ACTUAL_BIN_SHA"
} >"$OUT/meta.txt"
verify_evo2_power_state >>"$OUT/meta.txt"

wait_for_idle_allocation "$HARNESS" "$MEASURE_CPU" | tee -a "$OUT/meta.txt"

python3 -I "$D/run_cell.py" \
    --binary "$BIN" \
    --out "$OUT" \
    --measure-cpu "$MEASURE_CPU" \
    --observer-cpu "$OBS_CPU" \
    --revision "$REV" \
    --side "$SIDE" \
    --suite "$SUITE" \
    --round "$ROUND" \
    --job "$SLURM_JOB_ID" \
    --host "$(hostname)" \
    --nproc "$(nproc)" \
    --nproc-all "$(nproc --all)" \
    --governor "$GOV" \
    --boost "$BOOST" \
    --scaling-max-freq "$MAXFREQ" \
    --rustc "$RUSTC_STR" \
    --cargo "$CARGO_STR" \
    --example-sha256 "$EXAMPLE_SHA"

verify_evo2_power_state >>"$OUT/meta.txt"
