#!/usr/bin/env bash
# Login-node preparation only (clone, checkout, verify bench parity, fetch crates);
# no build, no run. Run on evo2 from the harness checkout at $HOME/work/3342/harness.
set -euo pipefail

D="$HOME/work/3342"
BEFORE_SHA=a9c2cc0e8398b70484180543ac4132889b19d3c0
BENCH=crates/tenferro-ad/benches/softmax_row.rs
DIR=data/perf/2026-12-26-3342-softmax-row-a9c2cc0e8398b70484180543ac4132889b19d3c0
REF_REPO="$HOME/work/p284.4-tf3329/before"

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1
mkdir -p "$D/logs" "$D/results"

if [[ ! -d "$D/before/.git" ]]; then
    if [[ -d "$REF_REPO/.git" ]]; then
        git clone -q --reference-if-able "$REF_REPO" https://github.com/tensor4all/tenferro-rs.git "$D/before"
    else
        git clone -q https://github.com/tensor4all/tenferro-rs.git "$D/before"
    fi
fi
git -C "$D/before" fetch -q origin main
git -C "$D/before" checkout -q --detach "$BEFORE_SHA"
[[ "$(git -C "$D/before" rev-parse HEAD)" == "$BEFORE_SHA" ]]
git -C "$D/before" merge-base --is-ancestor "$BEFORE_SHA" origin/main

# Extend the upstream a9c2cc0e8 softmax_row arm in place with the 16x16 cases.
# The bench path and [[bench]] entry already exist at this revision.
cp "$D/harness/$DIR/softmax_row.rs" "$D/before/$BENCH"
cmp "$D/harness/$DIR/softmax_row.rs" "$D/before/$BENCH"
grep -q 'name = "softmax_row"' "$D/before/crates/tenferro-ad/Cargo.toml"

echo "== before $(git -C "$D/before" rev-parse HEAD)"
git -C "$D/before" status --porcelain
(cd "$D/before" && cargo fetch -q)
