#!/usr/bin/env bash
# Login-node preparation only (clone, checkout, verify bench parity, fetch crates);
# no build, no run.
# Run from a harness clone at $HOME/work/tenferro-3327-p209.1-f35823018/harness.
set -euo pipefail
D="$HOME/work/tenferro-3327-p209.1-f35823018"
BASE_D="$HOME/work/tenferro-3327-p209.1"
FIX_SHA=f35823018ac1c3216434e7cdf57587285fe3a0e8
MAIN_SHA=84c6c3f9b27df9f04fc7b173631d27d0ede8eca4
BENCH=crates/tenferro-ad/benches/softmax_row.rs

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1
mkdir -p "$D/logs" "$D/results"

if [[ ! -d "$D/fix/.git" ]]; then
    git clone -q https://github.com/tensor4all/tenferro-rs.git "$D/fix"
fi
git -C "$D/fix" fetch -q origin feat/3138-pr1-softmax-row-complete
git -C "$D/fix" checkout -q --detach "$FIX_SHA"

[[ "$(git -C "$D/fix" rev-parse HEAD)" == "$FIX_SHA" ]]
[[ "$(git -C "$BASE_D/main" rev-parse HEAD)" == "$MAIN_SHA" ]]
cmp "$D/fix/$BENCH" "$BASE_D/main/$BENCH"
cmp "$D/harness/scripts/evo2/run.sbatch" "$BASE_D/harness/scripts/evo2/run.sbatch"

echo "== fix $(git -C "$D/fix" rev-parse HEAD)"
git -C "$D/fix" status --porcelain
echo "== baseline main $(git -C "$BASE_D/main" rev-parse HEAD) (jobs 1553/1555)"
(cd "$D/fix" && cargo fetch -q)
