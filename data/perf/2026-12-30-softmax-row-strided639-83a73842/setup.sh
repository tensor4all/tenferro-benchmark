#!/usr/bin/env bash
# Login-node preparation on evo2 (clone, checkout, patch, verify, fetch crates);
# no build, no run. Run on evo2 from the harness checkout at
# $HOME/projects/workers/evo-w8/p376.1-strided639/harness.
#
# Step p376.1 (strided-rs#639 acceptance on the quiet evo2 host):
#   before = tenferro-rs 83a73842 with strided-rs base 6fed7949 (0.19.5) patched in
#   after  = same tenferro-rs 83a73842 with strided-rs PR #639 head aada6c42 patched in
set -euo pipefail

R="$HOME/projects/workers/evo-w8/p376.1-strided639"
D="$HOME/work/p376.1-strided639"
HARNESS="$R/harness"
DIR=data/perf/2026-12-30-softmax-row-strided639-83a73842
HARNESS_REPO_SHA=551406f869d5808d5f1f0288275a5013942480af
HARNESS_TENFERRO_SHA=83a7384251d3dccba3f863c2c63f8d038e4fce92
STRIDED_BEFORE=6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c
STRIDED_AFTER=aada6c42ebe02eca44fb9db959770b222d4eb222
BENCH=crates/tenferro-ad/benches/softmax_row.rs
REF_TENFERRO="$HOME/projects/workers/evo-w8/p369.1-strided638/after"
REF_STRIDED="$HOME/projects/workers/evo-w8/p369.1-strided638/strided-rs-after"
REF_HARNESS="$HOME/work/tenferro-benchmark"

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1
mkdir -p "$R" "$D/logs" "$D/results"

if [[ ! -d "$HARNESS/.git" ]]; then
    if [[ -d "$REF_HARNESS/.git" ]]; then
        git clone -q --reference-if-able "$REF_HARNESS" https://github.com/tensor4all/tenferro-benchmark.git "$HARNESS"
    else
        git clone -q https://github.com/tensor4all/tenferro-benchmark.git "$HARNESS"
    fi
fi
git -C "$HARNESS" fetch -q origin main
git -C "$HARNESS" checkout -q --detach "$HARNESS_REPO_SHA"
[[ "$(git -C "$HARNESS" rev-parse HEAD)" == "$HARNESS_REPO_SHA" ]]

clone_side() {
    local side="$1"
    local sha="$2"
    local dest="$R/$side"
    if [[ ! -d "$dest/.git" ]]; then
        if [[ -d "$REF_TENFERRO/.git" ]]; then
            git clone -q --reference-if-able "$REF_TENFERRO" https://github.com/tensor4all/tenferro-rs.git "$dest"
        else
            git clone -q https://github.com/tensor4all/tenferro-rs.git "$dest"
        fi
    fi
    git -C "$dest" fetch -q origin main
    git -C "$dest" checkout -q --detach "$sha"
    [[ "$(git -C "$dest" rev-parse HEAD)" == "$sha" ]]
}

clone_side before "$HARNESS_TENFERRO_SHA"
clone_side after "$HARNESS_TENFERRO_SHA"

clone_strided() {
    local dest="$1"
    local ref="$2"
    local sha="$3"
    if [[ ! -d "$dest/.git" ]]; then
        if [[ -d "$REF_STRIDED/.git" ]]; then
            git clone -q --reference-if-able "$REF_STRIDED" https://github.com/tensor4all/strided-rs.git "$dest"
        else
            git clone -q https://github.com/tensor4all/strided-rs.git "$dest"
        fi
    fi
    git -C "$dest" fetch -q origin main refs/pull/639/head
    git -C "$dest" checkout -q --detach "$sha"
    [[ "$(git -C "$dest" rev-parse HEAD)" == "$sha" ]]
}

clone_strided "$R/strided-rs-before" main "$STRIDED_BEFORE"
clone_strided "$R/strided-rs-after" refs/pull/639/head "$STRIDED_AFTER"
git -C "$R/strided-rs-after" merge-base --is-ancestor "$STRIDED_BEFORE" HEAD

patch_side() {
    local side="$1"
    local strided="$2"
    (cd "$R/$side" && git checkout -- Cargo.toml Cargo.lock)
    cat >> "$R/$side/Cargo.toml" <<EOF

[patch.crates-io]
strided-traits = { path = "$strided/strided-traits" }
strided-view = { path = "$strided/strided-view" }
strided-perm = { path = "$strided/strided-perm" }
strided-basic = { path = "$strided/strided-basic" }
strided-kernel = { path = "$strided/strided-kernel" }
strided-fused = { path = "$strided/strided-fused" }
strided-nn = { path = "$strided/strided-nn" }
EOF
    (cd "$R/$side" && cargo update \
        -p strided-basic@0.19.3 -p strided-fused@0.19.3 -p strided-kernel@0.19.3 \
        -p strided-nn@0.19.3 -p strided-perm@0.19.3 -p strided-traits@0.19.3 \
        -p strided-view@0.19.3)
}

patch_side before "$R/strided-rs-before"
patch_side after "$R/strided-rs-after"

for side in before after; do
    cp "$HARNESS/$DIR/softmax_row.rs" "$R/$side/$BENCH"
    cmp "$HARNESS/$DIR/softmax_row.rs" "$R/$side/$BENCH"
    grep -q 'name = "softmax_row"' "$R/$side/crates/tenferro-ad/Cargo.toml"
    echo "== $side $(git -C "$R/$side" rev-parse HEAD)"
    git -C "$R/$side" status --porcelain
    (cd "$R/$side" && cargo fetch -q)
done

echo "== before resolves strided crates to strided-rs base $STRIDED_BEFORE"
(cd "$R/before" && cargo tree -p tenferro-cpu -i strided-nn | head -8)
echo "== after resolves strided crates to PR #639 head $STRIDED_AFTER"
(cd "$R/after" && cargo tree -p tenferro-cpu -i strided-nn | head -8)
