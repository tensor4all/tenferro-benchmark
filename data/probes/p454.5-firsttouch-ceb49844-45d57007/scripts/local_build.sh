#!/usr/bin/env bash
# Rehearse the evo2 build step on the evo worker host (non-authoritative):
# copy each revision's committed Cargo.lock, run cargo metadata, build the
# four harness binaries, and record their sha256 in rehearsal/binaries_sha256.tsv.
set -euo pipefail
D="$PWD"
export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1 RUSTC_WRAPPER="" CARGO_BUILD_JOBS=4
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS RAYON_NUM_THREADS NUMEXPR_NUM_THREADS
if [[ -d /usr/lib/llvm-18/lib ]]; then export LIBCLANG_PATH=/usr/lib/llvm-18/lib; fi
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"
export CARGO_TARGET_DIR="$D/target"
mkdir -p "$D/bin" "$D/rehearsal" "$D/logs"
declare -A TREE=( [main_base]=base_main [main_head]=head_main [or_base]=base_or [or_head]=head_or )
declare -A REV=( [main_base]=c8a999c25640421fcde013d720c242c5d0d6b6fd [main_head]=ceb498444097f5a8b0bc3e494ea614bfcddf5666 [or_base]=e28b504c99660ccd70c4de75fd2aa16b11958847 [or_head]=45d57007763d0d966a194e937bc7790cb29eaf38 )
declare -A PKG=( [main_base]=bench_main_base [main_head]=bench_main_head [or_base]=bench_or_base [or_head]=bench_or_head )
printf 'build_label\tbin_sha256\tlock_sha256\tgit_head\n' >"$D/rehearsal/binaries_sha256.tsv"
for label in main_base main_head or_base or_head; do
  tree="${TREE[$label]}"; pkg="${PKG[$label]}"; cdir="$D/harness/$tree"
  cp "$D/src/$tree/Cargo.lock" "$cdir/Cargo.lock"
  echo "=== metadata $label ($tree) start $(date -u -Is)"
  (cd "$cdir" && cargo metadata --format-version 1 >/dev/null)
  echo "=== build $label ($tree) start $(date -u -Is)"
  (cd "$cdir" && cargo build --release -j4)
  cp "$CARGO_TARGET_DIR/release/$pkg" "$D/bin/bench_$label"
  chmod 0755 "$D/bin/bench_$label"
  sha=$(sha256sum "$D/bin/bench_$label" | awk '{print $1}')
  lsha=$(sha256sum "$cdir/Cargo.lock" | awk '{print $1}')
  printf '%s\t%s\t%s\t%s\n' "$label" "$sha" "$lsha" "${REV[$label]}" >>"$D/rehearsal/binaries_sha256.tsv"
  cp "$cdir/Cargo.lock" "$D/logs/Cargo.$label.lock"
  echo "=== built $label sha=$sha lock=$lsha end $(date -u -Is)"
done
echo LOCAL_BUILD_OK
