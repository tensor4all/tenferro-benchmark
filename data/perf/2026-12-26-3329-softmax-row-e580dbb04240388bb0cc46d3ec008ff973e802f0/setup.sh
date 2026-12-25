#!/usr/bin/env bash
# Login-node preparation only (clone, checkout, verify bench parity, fetch crates);
# no build, no run.
# Run on evo2 with harness checked out at $HOME/work/p284.4-tf3329/harness.
set -euo pipefail

D="$HOME/work/p284.4-tf3329"
REF_REPO="$HOME/work/tenferro-3327-p209.1/main"
AFTER_SHA=e580dbb04240388bb0cc46d3ec008ff973e802f0
BEFORE_SHA=84c6c3f9b27df9f04fc7b173631d27d0ede8eca4
BENCH=crates/tenferro-ad/benches/softmax_row.rs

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
    git -C "$dest" fetch -q origin main
    git -C "$dest" checkout -q --detach "$sha"
    [[ "$(git -C "$dest" rev-parse HEAD)" == "$sha" ]]
    git -C "$dest" merge-base --is-ancestor "$sha" origin/main
}

clone_side after "$AFTER_SHA"
clone_side before "$BEFORE_SHA"

# Old main (84c6c3f9b) predates #3327 and has no softmax_row bench: copy the exact
# bench file from `after` and register [[bench]] in crates/tenferro-ad/Cargo.toml.
cp "$D/after/$BENCH" "$D/before/$BENCH"
if ! grep -q 'name = "softmax_row"' "$D/before/crates/tenferro-ad/Cargo.toml"; then
    printf '\n[[bench]]\nname = "softmax_row"\nharness = false\n' >>"$D/before/crates/tenferro-ad/Cargo.toml"
fi

cmp "$D/after/$BENCH" "$D/before/$BENCH"

for side in after before; do
    echo "== $side $(git -C "$D/$side" rev-parse HEAD)"
    git -C "$D/$side" status --porcelain
    (cd "$D/$side" && cargo fetch -q)
done
