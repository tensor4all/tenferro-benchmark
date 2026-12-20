#!/usr/bin/env bash
set -euo pipefail
TENFERRO_RS_REV=4a9a7fdca885c1717fdf5a7c7c6246920e796dcd

out=$(cd "${CI_OUT:?}" && pwd)
work=$(mktemp -d "$out/.smoke.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
export CARGO_HOME="$work/cargo" CARGO_TARGET_DIR="$work/target" TMPDIR="$work"
unset RUSTC_WRAPPER RUSTC_WORKSPACE_WRAPPER
export RUSTUP_AUTO_INSTALL=0

checkout() {
    git init -q "$3"
    git -C "$3" fetch --depth=1 "$1" "$2"
    git -C "$3" checkout -q --detach FETCH_HEAD
}
checkout "${CI_REPO:?}" "${CI_SHA:?}" "$work/bench"
checkout https://github.com/tensor4all/tenferro-rs.git "$TENFERRO_RS_REV" "$work/tenferro-rs"
cd "$work/tenferro-rs"
cp "$work/bench/ci/evo2/smoke.rs" crates/tenferro-cpu/examples/evo2_smoke.rs

started=$SECONDS
cargo build --locked --release -j 4 -p tenferro-cpu --example evo2_smoke
printf 'build_seconds=%s\n' "$((SECONDS - started))" > "$out/build.txt"

# Snapshot the mean of the CPU frequencies reported by Linux before the cell.
mhz=$(LC_ALL=C awk -F: '/^cpu MHz/ {sum += $2; n++} END {if (n) printf "%.1f", sum/n; else print "NA"}' /proc/cpuinfo)
prefix="$TENFERRO_RS_REV,$(hostname),$(nproc),$mhz"
# Stage the CSV only after all measured outputs have passed validation.
rows=$("$CARGO_TARGET_DIR/release/examples/evo2_smoke" "$prefix")
printf '%s\n' 'revision,host,nproc,mhz,shape,threads,rep,time_ms' "$rows" > "$work/smoke.csv"
mv "$work/smoke.csv" "$out/smoke.csv"
