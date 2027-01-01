#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --nice=13000
#SBATCH --job-name=A-p417.1-t12-build-0edec2ca
#SBATCH --output=logs/build.%j.log
cd "$SLURM_SUBMIT_DIR"
# Build the T12 closing-gate AFTER binaries at redesign/one-route head
# 0edec2cab3abc6dd0b389f2231221c32a8b64c69.
# BEFORE gate binaries are reused from the p403.4 build (job 10655).
# The bare-SVD probe was dropped by the owner (core 10:45); not built or run.
set -euo pipefail

D="$SLURM_SUBMIT_DIR"
HARNESS="$D/harness"
BEFORE_REV=1b426e72cb051c60ce54fc140260c2ec1cdd2e23
AFTER_REV=0edec2cab3abc6dd0b389f2231221c32a8b64c69
BEFORE_FFT_BIN_SHA=6c1073769c3e0643a303ca35fcedaeb17ee0686f57ad02ce3febf56f2733fd2f
BEFORE_LINALG_BIN_SHA=0c771a488f23a6a21292a3b6ec4aaf63bcaf39e860ef204e6065baad1f56ce07
FFT_REL=crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs
FFT_SHA=a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813
LINALG_REL=crates/tenferro-one-route-linalg/examples/cpu_overhead_gate.rs
LINALG_SHA=0f1293696296f431e4f09cb3997db7b3236dccbd4e44450c6eefad6764550de2
REHEARSE="${REHEARSE:-0}"

DRY=0
if [[ "${1:-}" == --dry-run ]]; then DRY=1; shift; fi

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1 RUSTC_WRAPPER="" CARGO_BUILD_JOBS=16
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
if [[ -d /usr/lib/llvm-18/lib ]]; then export LIBCLANG_PATH=/usr/lib/llvm-18/lib; fi
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"

# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$HARNESS/scripts/evo2/run.sbatch"

if [[ "$REHEARSE" != 1 ]]; then
    verify_evo2_host
    verify_evo2_power_state
fi

for pair in "before:$BEFORE_REV" "after:$AFTER_REV"; do
    side="${pair%%:*}"
    rev="${pair#*:}"
    src="$D/$side"
    [[ -d "$src" ]] || { echo "ERROR: missing $src" >&2; exit 2; }
    [[ "$(git -C "$src" rev-parse HEAD)" == "$rev" ]] || { echo "ERROR: $side tree not at $rev" >&2; exit 2; }
    [[ -z "$(git -C "$src" status --porcelain)" ]] || { echo "ERROR: $side tree is dirty" >&2; exit 2; }
    [[ -f "$src/$FFT_REL" ]] || { echo "ERROR: missing $side $FFT_REL" >&2; exit 2; }
    [[ -f "$src/$LINALG_REL" ]] || { echo "ERROR: missing $side $LINALG_REL" >&2; exit 2; }
    [[ "$(sha256sum "$src/$FFT_REL" | awk '{print $1}')" == "$FFT_SHA" ]] || { echo "ERROR: $side fft example sha mismatch" >&2; exit 2; }
    [[ "$(sha256sum "$src/$LINALG_REL" | awk '{print $1}')" == "$LINALG_SHA" ]] || { echo "ERROR: $side linalg example sha mismatch" >&2; exit 2; }
done
[[ -x "$D/bin/cpu_overhead_gate-fft-before" ]] || { echo "ERROR: missing BEFORE fft binary" >&2; exit 2; }
[[ -x "$D/bin/cpu_overhead_gate-linalg-before" ]] || { echo "ERROR: missing BEFORE linalg binary" >&2; exit 2; }
[[ "$(sha256sum "$D/bin/cpu_overhead_gate-fft-before" | awk '{print $1}')" == "$BEFORE_FFT_BIN_SHA" ]] || { echo "ERROR: BEFORE fft binary sha mismatch" >&2; exit 2; }
[[ "$(sha256sum "$D/bin/cpu_overhead_gate-linalg-before" | awk '{print $1}')" == "$BEFORE_LINALG_BIN_SHA" ]] || { echo "ERROR: BEFORE linalg binary sha mismatch" >&2; exit 2; }

if (( DRY )); then
    cargo --version
    rustc --version
    echo "dry-run ok: build after=$AFTER_REV before=$BEFORE_REV host=$(hostname)"
    exit 0
fi

if [[ "$REHEARSE" != 1 ]]; then
    : "${SLURM_JOB_ID:?must run inside a Slurm job}"
fi
mkdir -p "$D/logs" "$D/results" "$D/bin"

if [[ "$REHEARSE" != 1 ]]; then
    trap 'rc=$?; echo "job=$SLURM_JOB_ID kind=build after=$AFTER_REV rc=$rc" >>"$D/events.log"' EXIT
fi

echo "build start=$(date -u -Is) host=$(hostname) nproc=$(nproc) job=${SLURM_JOB_ID:-rehearsal} after=$AFTER_REV before=$BEFORE_REV"

# Official AFTER gate examples.
export CARGO_TARGET_DIR="$D/target-after"
cd "$D/after"
cargo build --release --locked -p tenferro-one-route-fft --example cpu_overhead_gate
cp "$CARGO_TARGET_DIR/release/examples/cpu_overhead_gate" "$D/bin/cpu_overhead_gate-fft-after"
chmod 0755 "$D/bin/cpu_overhead_gate-fft-after"
sha256sum "$D/bin/cpu_overhead_gate-fft-after" | awk '{print $1}' >"$D/bin/cpu_overhead_gate-fft-after.sha256"
cargo build --release --locked -p tenferro-one-route-linalg --example cpu_overhead_gate
cp "$CARGO_TARGET_DIR/release/examples/cpu_overhead_gate" "$D/bin/cpu_overhead_gate-linalg-after"
chmod 0755 "$D/bin/cpu_overhead_gate-linalg-after"
sha256sum "$D/bin/cpu_overhead_gate-linalg-after" | awk '{print $1}' >"$D/bin/cpu_overhead_gate-linalg-after.sha256"

for side in before after; do
    [[ -z "$(git -C "$D/$side" status --porcelain)" ]] || { echo "ERROR: $side tree dirty after build" >&2; exit 2; }
done

rustc -V
cargo --version
echo "revision_after=$(git -C "$D/after" rev-parse HEAD)"
echo "revision_before=$(git -C "$D/before" rev-parse HEAD)"
echo "fft_example_sha256=$FFT_SHA"
echo "linalg_example_sha256=$LINALG_SHA"
echo "fft_binary_sha256=$(cat "$D/bin/cpu_overhead_gate-fft-after.sha256")"
echo "linalg_binary_sha256=$(cat "$D/bin/cpu_overhead_gate-linalg-after.sha256")"
echo "build done=$(date -u -Is)"
