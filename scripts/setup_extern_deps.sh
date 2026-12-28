#!/usr/bin/env bash
set -euo pipefail

# Prepare repo-local external dependencies used by the benchmark suite.
# This script is intended to be sourced by run_all.sh so exported variables
# remain available to child benchmark scripts.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
EXTERN_DIR="$PROJECT_DIR/extern"

TENFERRO_REPO_URL="${TENFERRO_REPO_URL:-https://github.com/tensor4all/tenferro-rs.git}"
# The tenferro-rs revision this harness builds against. pins/tenferro-rs.rev
# stays on the revision the published measurements were recorded at; while the
# harness moves to 0.19.0 ahead of that recording, pins/tenferro-rs-build.rev
# names the build checkout. An explicit TENFERRO_REF overrides both.
# shellcheck source=scripts/tenferro_checkout.sh
source "$SCRIPT_DIR/tenferro_checkout.sh"
TENFERRO_REF="${TENFERRO_REF:-$(tenferro_build_pin "$PROJECT_DIR")}"
TENFERRO_UPDATE="${TENFERRO_UPDATE:-0}"
SETUP_EXTERN_MIGRATE_SIBLINGS="${SETUP_EXTERN_MIGRATE_SIBLINGS:-0}"

TENFERRO_DIR="${TENFERRO_RS_DIR:-$EXTERN_DIR/tenferro-rs}"

# tenferro-einsum and tenferro-fft live in tenferro-sci-rs (tenferro-rs
# #3316). The harness routes both crates to extern/tenferro-sci-rs, whose
# revision is pinned in pins/tenferro-sci-rs.rev; an explicit
# TENFERRO_SCI_RS_REF overrides the pin.
TENFERRO_SCI_RS_REPO_URL="${TENFERRO_SCI_RS_REPO_URL:-https://github.com/tensor4all/tenferro-sci-rs.git}"
TENFERRO_SCI_RS_PIN_FILE="$PROJECT_DIR/pins/tenferro-sci-rs.rev"
TENFERRO_SCI_RS_REF="${TENFERRO_SCI_RS_REF:-$(tr -d '[:space:]' < "$TENFERRO_SCI_RS_PIN_FILE")}"
TENFERRO_SCI_RS_DIR="${TENFERRO_SCI_RS_DIR:-$EXTERN_DIR/tenferro-sci-rs}"

log() {
    printf '[setup_extern_deps] %s\n' "$*" >&2
}

require_clean_checkout() {
    local name="$1"
    local dest="$2"

    if [[ -n "$(git -C "$dest" status --porcelain)" ]]; then
        cat >&2 <<EOF
$name has local changes at $dest.
Commit, stash, or remove those changes before explicitly updating the checkout.
The default setup path reuses the existing checkout, including dirty changes.
EOF
        return 1
    fi
}

resolve_git_ref() {
    local name="$1"
    local dest="$2"
    local ref="$3"

    git -C "$dest" fetch --tags origin
    if git -C "$dest" rev-parse --verify --quiet "origin/$ref^{commit}" >/dev/null; then
        printf 'origin/%s\n' "$ref"
        return
    fi
    if git -C "$dest" rev-parse --verify --quiet "$ref^{commit}" >/dev/null; then
        printf '%s\n' "$ref"
        return
    fi
    if git -C "$dest" fetch origin "$ref" >/dev/null 2>&1; then
        printf 'FETCH_HEAD\n'
        return
    fi

    echo "Could not resolve $name ref '$ref' in $dest" >&2
    return 1
}

checkout_git_ref() {
    local name="$1"
    local dest="$2"
    local ref="$3"
    local target

    [[ -n "$ref" ]] || return
    require_clean_checkout "$name" "$dest" || return
    target="$(resolve_git_ref "$name" "$dest" "$ref")" || return
    log "updating $name to $ref"
    git -C "$dest" checkout -q --detach "$target"
    git -C "$dest" submodule update --init --recursive
    log "$name commit $(git -C "$dest" rev-parse --short HEAD)"
}

clone_or_update_tenferro_checkout() {
    local name="tenferro-rs"
    local dest="$TENFERRO_DIR"
    local sibling="$PROJECT_DIR/../$name"

    mkdir -p "$(dirname "$dest")"
    if [[ -e "$dest/.git" ]]; then
        log "$name already exists at ${dest#$PROJECT_DIR/}; reusing current checkout"
        if [[ "$TENFERRO_UPDATE" == "1" ]]; then
            checkout_git_ref "$name" "$dest" "$TENFERRO_REF"
        fi
        return
    fi
    if [[ -e "$dest" ]]; then
        cat >&2 <<EOF
$name exists at $dest, but it is not a git checkout.
Remove it or set TENFERRO_RS_DIR to a valid tenferro-rs checkout.
EOF
        return 1
    fi

    if [[ "$SETUP_EXTERN_MIGRATE_SIBLINGS" == "1" && -e "$sibling/.git" ]]; then
        log "moving existing ../$name into extern/$name"
        mv "$sibling" "$dest"
        if [[ "$TENFERRO_UPDATE" == "1" ]]; then
            checkout_git_ref "$name" "$dest" "$TENFERRO_REF"
        fi
        return
    fi

    log "cloning $name into ${dest#$PROJECT_DIR/}"
    git clone --recursive "$TENFERRO_REPO_URL" "$dest"
    if [[ "$TENFERRO_UPDATE" == "1" ]]; then
        checkout_git_ref "$name" "$dest" "$TENFERRO_REF"
    else
        log "$name commit $(git -C "$dest" rev-parse --short HEAD)"
    fi
}

clone_or_update_tenferro_sci_rs_checkout() {
    local name="tenferro-sci-rs"
    local dest="$TENFERRO_SCI_RS_DIR"

    mkdir -p "$(dirname "$dest")"
    if [[ -e "$dest/.git" ]]; then
        log "$name already exists at ${dest#$PROJECT_DIR/}; reusing current checkout"
        if [[ "$TENFERRO_UPDATE" == "1" ]]; then
            checkout_git_ref "$name" "$dest" "$TENFERRO_SCI_RS_REF"
        fi
        return
    fi
    if [[ -e "$dest" ]]; then
        cat >&2 <<EOF
$name exists at $dest, but it is not a git checkout.
Remove it or set TENFERRO_SCI_RS_DIR to a valid tenferro-sci-rs checkout.
EOF
        return 1
    fi

    log "cloning $name into ${dest#$PROJECT_DIR/}"
    git clone --recursive "$TENFERRO_SCI_RS_REPO_URL" "$dest"
    if [[ "$TENFERRO_UPDATE" == "1" ]]; then
        checkout_git_ref "$name" "$dest" "$TENFERRO_SCI_RS_REF"
    else
        log "$name commit $(git -C "$dest" rev-parse --short HEAD)"
    fi
}

ensure_tenferro_checkout() {
    clone_or_update_tenferro_checkout
}

main() {
    ensure_tenferro_checkout
    clone_or_update_tenferro_sci_rs_checkout

    export TENFERRO_RS_DIR="$TENFERRO_DIR"
    export TENFERRO_SCI_RS_DIR

    log "TENFERRO_RS_DIR=$TENFERRO_RS_DIR"
    log "TENFERRO_SCI_RS_DIR=$TENFERRO_SCI_RS_DIR"
    return 0
}

if [[ "${SETUP_EXTERN_DEPS_SKIP_MAIN:-0}" != "1" ]]; then
    main "$@"
fi
