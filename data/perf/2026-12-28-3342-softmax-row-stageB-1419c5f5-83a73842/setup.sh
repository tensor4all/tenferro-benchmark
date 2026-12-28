#!/usr/bin/env bash
# Login-node preparation only (clone, checkout, verify bench parity, fetch crates);
# no build, no run. Run on evo2 from the campaign checkout at $HOME/work/p305.1-3342-stageB.
set -euo pipefail

D="$HOME/work/p305.1-3342-stageB"
DIR=data/perf/2026-12-28-3342-softmax-row-stageB-1419c5f5-83a73842
BEFORE_SHA=1419c5f5d4814ffb932091fefecb38587fd69167
AFTER_SHA=83a7384251d3dccba3f863c2c63f8d038e4fce92
BENCH=crates/tenferro-ad/benches/softmax_row.rs
REF_REPO="$HOME/work/p284.4-tf3329/after"

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1
mkdir -p "$D/logs" "$D/results"

clone_side() {
    local side="$1"
    local sha="$2"
    local dest="$D/$side"
    if [[ ! -d "$dest/.git" ]]; then
        if [[ -d "$REF_REPO/.git" ]]; then
            git clone -q --reference-if-able "$REF_REPO" https://github.com/tensor4all/tenferro-rs.git "$dest"
        else
            git clone -q https://github.com/tensor4all/tenferro-rs.git "$dest"
        fi
    fi
    git -C "$dest" fetch -q origin main perf/3138-m2-softmax-f64-masked-log
    git -C "$dest" checkout -q --detach "$sha"
    [[ "$(git -C "$dest" rev-parse HEAD)" == "$sha" ]]
}

clone_side before "$BEFORE_SHA"
clone_side after "$AFTER_SHA"

# Same bench file on both sides, copied from the Stage A harness definition.
for side in before after; do
    cp "$D/harness/$DIR/softmax_row.rs" "$D/$side/$BENCH"
    cmp "$D/harness/$DIR/softmax_row.rs" "$D/$side/$BENCH"
    grep -q 'name = "softmax_row"' "$D/$side/crates/tenferro-ad/Cargo.toml"
    echo "== $side $(git -C "$D/$side" rev-parse HEAD)"
    git -C "$D/$side" status --porcelain
    (cd "$D/$side" && cargo fetch -q)
done
