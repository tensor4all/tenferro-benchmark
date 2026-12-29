#!/usr/bin/env bash
# Login-node preparation on evo2 (clone, checkout, patch, verify, fetch crates);
# no build, no run. Run on evo2 from the harness checkout at
# $HOME/projects/workers/evo-w8/p369.1-strided638/harness.
#
# Step p369.1 (strided-rs#638 acceptance on the quiet evo2 host):
#   before = tenferro-rs 83a73842 with strided-rs main 6fed794 (0.19.5,
#            contains #634) patched in -- the `after` side of #636
#   after  = same tenferro-rs 83a73842 with strided-rs PR #638 head 832165a
#            patched in
set -euo pipefail

R="$HOME/projects/workers/evo-w8/p369.1-strided638"
D="$HOME/work/p369.1-strided638"
HARNESS="$R/harness"
DIR=data/perf/2026-12-29-softmax-row-strided638-83a73842
BEFORE_SHA=83a7384251d3dccba3f863c2c63f8d038e4fce92
AFTER_SHA=83a7384251d3dccba3f863c2c63f8d038e4fce92
STRIDED_BEFORE=6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c
STRIDED_AFTER=832165aff6ba051faa392dbbbfae7af0f77d3de4
BENCH=crates/tenferro-ad/benches/softmax_row.rs
REF_REPO="$HOME/work/p347.1-632-softmax/after"
REF_STRIDED="$HOME/work/p347.1-632-softmax/strided-rs"

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1
mkdir -p "$R" "$D/logs" "$D/results"

clone_side() {
    local side="$1"
    local sha="$2"
    local dest="$R/$side"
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
    git -C "$dest" fetch -q origin main refs/pull/638/head
    git -C "$dest" checkout -q --detach "$sha"
    [[ "$(git -C "$dest" rev-parse HEAD)" == "$sha" ]]
}

clone_strided "$R/strided-rs-before" main "$STRIDED_BEFORE"
clone_strided "$R/strided-rs-after" refs/pull/638/head "$STRIDED_AFTER"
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

echo "== before resolves strided crates to strided-rs main $STRIDED_BEFORE"
(cd "$R/before" && cargo tree -p tenferro-cpu -i strided-nn | head -8)
echo "== after resolves strided crates to PR #638 head $STRIDED_AFTER"
(cd "$R/after" && cargo tree -p tenferro-cpu -i strided-nn | head -8)
