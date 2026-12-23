#!/usr/bin/env bash
# Login-node preparation only (clone, checkout, fetch crates); no build, no run.
# Run from a harness clone at $HOME/work/tenferro-3327-p209.1/harness.
set -euo pipefail
D="$HOME/work/tenferro-3327-p209.1"
FIX_SHA=7e5851f6c9765feb0757efc3105e57c2723f4d8a
MAIN_SHA=84c6c3f9b27df9f04fc7b173631d27d0ede8eca4
BENCH=crates/tenferro-ad/benches/softmax_row.rs
export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1
mkdir -p "$D/logs" "$D/results"
[[ -d "$D/fix/.git" ]] || git clone -q https://github.com/tensor4all/tenferro-rs.git "$D/fix"
git -C "$D/fix" checkout -q --detach "$FIX_SHA"
[[ -d "$D/main/.git" ]] || git clone -q https://github.com/tensor4all/tenferro-rs.git "$D/main"
git -C "$D/main" checkout -q --detach "$MAIN_SHA"
git -C "$D/main" merge-base --is-ancestor "$MAIN_SHA" origin/main
# main has no softmax_row bench: copy the fix's file and add its [[bench]] entry.
cp "$D/fix/$BENCH" "$D/main/$BENCH"
if ! grep -q 'name = "softmax_row"' "$D/main/crates/tenferro-ad/Cargo.toml"; then
    printf '\n[[bench]]\nname = "softmax_row"\nharness = false\n' >>"$D/main/crates/tenferro-ad/Cargo.toml"
fi
for r in fix main; do
    echo "== $r $(git -C "$D/$r" rev-parse HEAD)"
    git -C "$D/$r" status --porcelain
    (cd "$D/$r" && cargo fetch -q)
done
