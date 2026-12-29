#!/usr/bin/env bash
# Login-node preparation on evo2 (clone, checkout, patch, verify, fetch crates);
# no build, no run. Run on evo2 from the campaign checkout at
# $HOME/work/p347.1-632-softmax.
#
# Item 1 of tensor4all/tenferro-benchmark#717 (strided-rs#632 acceptance):
#   before = tenferro-rs main (ed618c19c...)
#   after  = tenferro-rs#3342 head (83a73842...) with [patch.crates-io] on
#            strided-rs main (6fed794..., 0.19.5, contains strided-rs#634
#            8f3ab44ff411ef8fe6523af409f9a3e0c943c105)
set -euo pipefail

D="$HOME/work/p347.1-632-softmax"
DIR=data/perf/2026-12-29-3342-softmax-row-strided634-83a73842
BEFORE_SHA=ed618c19c46289567f666af17cdf688dce73d639
AFTER_SHA=83a7384251d3dccba3f863c2c63f8d038e4fce92
STRIDED_SHA=6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c
STRIDED_634=8f3ab44ff411ef8fe6523af409f9a3e0c943c105
BENCH=crates/tenferro-ad/benches/softmax_row.rs
REF_REPO="$HOME/work/p305.1-3342-stageB/after"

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
    git -C "$dest" fetch -q origin main refs/pull/3342/head
    git -C "$dest" checkout -q --detach "$sha"
    [[ "$(git -C "$dest" rev-parse HEAD)" == "$sha" ]]
}

clone_side before "$BEFORE_SHA"
clone_side after "$AFTER_SHA"

if [[ ! -d "$D/strided-rs/.git" ]]; then
    git clone -q https://github.com/tensor4all/strided-rs.git "$D/strided-rs"
fi
git -C "$D/strided-rs" fetch -q origin main
git -C "$D/strided-rs" checkout -q --detach "$STRIDED_SHA"
[[ "$(git -C "$D/strided-rs" rev-parse HEAD)" == "$STRIDED_SHA" ]]
git -C "$D/strided-rs" merge-base --is-ancestor "$STRIDED_634" HEAD

# Patch the after checkout onto the strided-rs main checkout (0.19.5 is not
# published on crates.io).
(cd "$D/after" && git checkout -- Cargo.toml Cargo.lock)
cat >> "$D/after/Cargo.toml" <<EOF

[patch.crates-io]
strided-traits = { path = "$D/strided-rs/strided-traits" }
strided-view = { path = "$D/strided-rs/strided-view" }
strided-perm = { path = "$D/strided-rs/strided-perm" }
strided-basic = { path = "$D/strided-rs/strided-basic" }
strided-kernel = { path = "$D/strided-rs/strided-kernel" }
strided-fused = { path = "$D/strided-rs/strided-fused" }
strided-nn = { path = "$D/strided-rs/strided-nn" }
EOF
(cd "$D/after" && cargo update \
    -p strided-basic@0.19.3 -p strided-fused@0.19.3 -p strided-kernel@0.19.3 \
    -p strided-nn@0.19.3 -p strided-perm@0.19.3 -p strided-traits@0.19.3 \
    -p strided-view@0.19.3)

for side in before after; do
    cp "$D/harness/$DIR/softmax_row.rs" "$D/$side/$BENCH"
    cmp "$D/harness/$DIR/softmax_row.rs" "$D/$side/$BENCH"
    grep -q 'name = "softmax_row"' "$D/$side/crates/tenferro-ad/Cargo.toml"
    echo "== $side $(git -C "$D/$side" rev-parse HEAD)"
    git -C "$D/$side" status --porcelain
    (cd "$D/$side" && cargo fetch -q)
done

echo "== after resolves strided crates to the patched strided-rs main checkout"
(cd "$D/after" && cargo tree -p tenferro-cpu -i strided-nn | head -8)
