#!/usr/bin/env bash
# Login-node preparation on evo2 (clone/checkout/verify/fetch); no build, no
# run. Run on evo2 from the campaign checkout at
# $HOME/work/p350.1-3458-overhead.
#
# Before rows only for tensor4all/tenferro-rs#3458 (one-route/stage-1) CPU
# overhead gate: tenferro-rs 4f2e3b095ca06c7408da52cfaca85aa80f549a4e.
set -euo pipefail

D="$HOME/work/p350.1-3458-overhead"
DIR="data/perf/2026-12-29-3458-cpu-overhead-gate-before-4f2e3b09"
REV=4f2e3b095ca06c7408da52cfaca85aa80f549a4e
EXAMPLE=crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs
REF_REPO="$HOME/work/p347.1-632-softmax/before"

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1
mkdir -p "$D/logs" "$D/results"

if [[ ! -d "$D/harness/.git" ]]; then
    git clone -q https://github.com/tensor4all/tenferro-benchmark.git "$D/harness"
else
    git -C "$D/harness" fetch -q origin main
    git -C "$D/harness" checkout -q main
    git -C "$D/harness" pull -q --ff-only origin main
fi

if [[ ! -d "$D/before/.git" ]]; then
    if [[ -d "$REF_REPO/.git" ]]; then
        git clone -q --reference-if-able "$REF_REPO" https://github.com/tensor4all/tenferro-rs.git "$D/before"
    else
        git clone -q https://github.com/tensor4all/tenferro-rs.git "$D/before"
    fi
fi
git -C "$D/before" fetch -q origin main refs/pull/3458/head
git -C "$D/before" checkout -q --detach "$REV"
[[ "$(git -C "$D/before" rev-parse HEAD)" == "$REV" ]]

cmp "$D/harness/$DIR/cpu_overhead_gate.rs" "$D/before/$EXAMPLE"
grep -q '^name = "tenferro-one-route-fft"' "$D/before/crates/tenferro-one-route-fft/Cargo.toml"
(cd "$D/before" && cargo fetch --locked -q)
[[ -z "$(git -C "$D/before" status --porcelain)" ]]

echo "== before $(git -C "$D/before" rev-parse HEAD)"
echo "== harness $(git -C "$D/harness" rev-parse HEAD)"
