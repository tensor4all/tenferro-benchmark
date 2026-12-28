#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
# Each case sets the setup variables it needs; CI jobs export some of them.
unset TENFERRO_REF TENFERRO_UPDATE TENFERRO_RS_DIR TENFERRO_SCI_RS_REF

git_config() {
  git -C "$1" config user.email "benchmark-test@example.com"
  git -C "$1" config user.name "Benchmark Test"
}

mkdir -p "$TMP/source"
git -C "$TMP/source" init -q
git_config "$TMP/source"
printf 'old\n' >"$TMP/source/marker.txt"
git -C "$TMP/source" add marker.txt
git -C "$TMP/source" commit -qm 'old tenferro'
OLD_COMMIT="$(git -C "$TMP/source" rev-parse HEAD)"
printf 'new\n' >"$TMP/source/marker.txt"
git -C "$TMP/source" commit -am 'new tenferro' -q
NEW_COMMIT="$(git -C "$TMP/source" rev-parse HEAD)"
git -C "$TMP/source" branch -M main
git -C "$TMP/source" clone --bare "$TMP/source" "$TMP/tenferro-rs.git" >/dev/null 2>&1

mkdir -p "$TMP/sci-source"
git -C "$TMP/sci-source" init -q
git_config "$TMP/sci-source"
printf 'old sci\n' >"$TMP/sci-source/README.md"
git -C "$TMP/sci-source" add README.md
git -C "$TMP/sci-source" commit -qm 'old sci'
SCI_OLD_COMMIT="$(git -C "$TMP/sci-source" rev-parse HEAD)"
printf 'new sci\n' >"$TMP/sci-source/README.md"
git -C "$TMP/sci-source" commit -am 'new sci' -q
SCI_NEW_COMMIT="$(git -C "$TMP/sci-source" rev-parse HEAD)"
git -C "$TMP/sci-source" branch -M main
git -C "$TMP/sci-source" clone --bare "$TMP/sci-source" "$TMP/tenferro-sci-rs.git" >/dev/null 2>&1

write_sci_pin() {
  mkdir -p "$1/pins"
  printf '%s\n' "$SCI_OLD_COMMIT" >"$1/pins/tenferro-sci-rs.rev"
}

write_build_pin() {
  mkdir -p "$1/pins"
  printf '%s\n' "$2" >"$1/pins/tenferro-rs-build.rev"
}

copy_setup() {
  cp "$ROOT/scripts/setup_extern_deps.sh" "$1/scripts/setup_extern_deps.sh"
  cp "$ROOT/scripts/tenferro_checkout.sh" "$1/scripts/tenferro_checkout.sh"
}

mkdir -p "$TMP/project-main/scripts"
write_sci_pin "$TMP/project-main"
copy_setup "$TMP/project-main"

(
  cd "$TMP/project-main"
  # Simulate a fresh macOS environment even inside the Linux devcontainer.
  unset OPENBLAS_ROOT MKLROOT
  BENCHMARK_HOST_OS=Darwin \
  TENFERRO_REPO_URL="$TMP/tenferro-rs.git" \
  TENFERRO_SCI_RS_REPO_URL="$TMP/tenferro-sci-rs.git" \
  TENFERRO_REF=main \
    bash scripts/setup_extern_deps.sh >"$TMP/project-main.log" 2>&1

  test "$(git -C extern/tenferro-rs rev-parse HEAD)" = "$NEW_COMMIT"
  test "$(git -C extern/tenferro-sci-rs rev-parse HEAD)" = "$SCI_NEW_COMMIT"
  # tenferro-rs 0.12 links no vendor provider, so setup exports no provider
  # prefix and requires none.
  if grep -q 'OPENBLAS_ROOT=\|MKLROOT=\|TENFERRO_CPU_FEATURES=' "$TMP/project-main.log"; then
    echo "setup must not export a vendor provider prefix" >&2
    cat "$TMP/project-main.log" >&2
    exit 1
  fi
)

mkdir -p "$TMP/project/scripts"
write_sci_pin "$TMP/project"
copy_setup "$TMP/project"

(
  cd "$TMP/project"
  export SETUP_EXTERN_DEPS_SKIP_MAIN=1
  export TENFERRO_REPO_URL="$TMP/tenferro-rs.git"
  export TENFERRO_SCI_RS_REPO_URL="$TMP/tenferro-sci-rs.git"
  export TENFERRO_REF=main

  # shellcheck source=/dev/null
  source scripts/setup_extern_deps.sh

  ensure_tenferro_checkout
  test "$(git -C extern/tenferro-rs rev-parse HEAD)" = "$NEW_COMMIT"

  git -C extern/tenferro-rs checkout -q --detach "$OLD_COMMIT"
  ensure_tenferro_checkout
  test "$(git -C extern/tenferro-rs rev-parse HEAD)" = "$OLD_COMMIT"

  git -C extern/tenferro-rs checkout -q --detach "$OLD_COMMIT"
  printf 'local\n' >extern/tenferro-rs/local-change.txt
  ensure_tenferro_checkout
  test "$(git -C extern/tenferro-rs rev-parse HEAD)" = "$OLD_COMMIT"
  test -f extern/tenferro-rs/local-change.txt
  rm extern/tenferro-rs/local-change.txt

  git -C extern/tenferro-rs checkout -q --detach "$OLD_COMMIT"
  printf 'dirty\n' >>extern/tenferro-rs/marker.txt
  ensure_tenferro_checkout
  test "$(git -C extern/tenferro-rs rev-parse HEAD)" = "$OLD_COMMIT"
  grep -q 'dirty' extern/tenferro-rs/marker.txt

  git -C extern/tenferro-rs checkout -- marker.txt
  export TENFERRO_UPDATE=1
  ensure_tenferro_checkout
  test "$(git -C extern/tenferro-rs rev-parse HEAD)" = "$NEW_COMMIT"
)

mkdir -p "$TMP/project-with-sibling/scripts"
write_sci_pin "$TMP/project-with-sibling"
copy_setup "$TMP/project-with-sibling"
git clone "$TMP/tenferro-rs.git" "$TMP/tenferro-rs" >/dev/null 2>&1
git -C "$TMP/tenferro-rs" checkout -q --detach "$OLD_COMMIT"

(
  cd "$TMP/project-with-sibling"
  export SETUP_EXTERN_DEPS_SKIP_MAIN=1
  export TENFERRO_REPO_URL="$TMP/tenferro-rs.git"
  export TENFERRO_SCI_RS_REPO_URL="$TMP/tenferro-sci-rs.git"
  export TENFERRO_REF=main

  # shellcheck source=/dev/null
  source scripts/setup_extern_deps.sh

  ensure_tenferro_checkout
  test -d "$TMP/tenferro-rs/.git"
  test "$(git -C "$TMP/tenferro-rs" rev-parse HEAD)" = "$OLD_COMMIT"
  test "$(git -C extern/tenferro-rs rev-parse HEAD)" = "$NEW_COMMIT"
)

# Without TENFERRO_REF, an update checks out pins/tenferro-rs-build.rev while
# that transitional build pin exists, ahead of the publication pin.
mkdir -p "$TMP/project-pinned/scripts" "$TMP/project-pinned/pins"
write_sci_pin "$TMP/project-pinned"
write_build_pin "$TMP/project-pinned" "$OLD_COMMIT"
copy_setup "$TMP/project-pinned"
printf '%s\n' "$NEW_COMMIT" >"$TMP/project-pinned/pins/tenferro-rs.rev"

(
  cd "$TMP/project-pinned"
  unset TENFERRO_REF
  export SETUP_EXTERN_DEPS_SKIP_MAIN=1
  export TENFERRO_REPO_URL="$TMP/tenferro-rs.git"
  export TENFERRO_SCI_RS_REPO_URL="$TMP/tenferro-sci-rs.git"
  export TENFERRO_UPDATE=1

  # shellcheck source=/dev/null
  source scripts/setup_extern_deps.sh

  test "$TENFERRO_REF" = "$OLD_COMMIT"
  test "$TENFERRO_SCI_RS_REF" = "$SCI_OLD_COMMIT"
  ensure_tenferro_checkout
  test "$(git -C extern/tenferro-rs rev-parse HEAD)" = "$OLD_COMMIT"
)

# TENFERRO_SCI_RS_REF overrides the sci pin beside tenferro-rs.
mkdir -p "$TMP/project-sci/scripts"
write_sci_pin "$TMP/project-sci"
copy_setup "$TMP/project-sci"
(
  cd "$TMP/project-sci"
  unset TENFERRO_REF TENFERRO_UPDATE TENFERRO_RS_DIR TENFERRO_SCI_RS_DIR TENFERRO_SCI_RS_REF
  export TENFERRO_REPO_URL="$TMP/tenferro-rs.git"
  export TENFERRO_SCI_RS_REPO_URL="$TMP/tenferro-sci-rs.git"
  export TENFERRO_REF=main
  export TENFERRO_SCI_RS_REF=main
  export TENFERRO_UPDATE=1
  bash scripts/setup_extern_deps.sh >"$TMP/project-sci.log" 2>&1
  test "$(git -C extern/tenferro-rs rev-parse HEAD)" = "$NEW_COMMIT"
  test "$(git -C extern/tenferro-sci-rs rev-parse HEAD)" = "$SCI_NEW_COMMIT"
)

# Without TENFERRO_SCI_RS_REF, setup checks out the revision in
# pins/tenferro-sci-rs.rev beside the tenferro-rs pin.
mkdir -p "$TMP/project-sci-pinned/scripts" "$TMP/project-sci-pinned/pins"
write_sci_pin "$TMP/project-sci-pinned"
copy_setup "$TMP/project-sci-pinned"
printf '%s\n' "$OLD_COMMIT" >"$TMP/project-sci-pinned/pins/tenferro-rs.rev"
(
  cd "$TMP/project-sci-pinned"
  unset TENFERRO_REF TENFERRO_UPDATE TENFERRO_RS_DIR TENFERRO_SCI_RS_DIR TENFERRO_SCI_RS_REF
  export TENFERRO_REPO_URL="$TMP/tenferro-rs.git"
  export TENFERRO_SCI_RS_REPO_URL="$TMP/tenferro-sci-rs.git"
  export TENFERRO_UPDATE=1
  bash scripts/setup_extern_deps.sh >"$TMP/project-sci-pinned.log" 2>&1
  test "$(git -C extern/tenferro-rs rev-parse HEAD)" = "$OLD_COMMIT"
  test "$(git -C extern/tenferro-sci-rs rev-parse HEAD)" = "$SCI_OLD_COMMIT"
)

test "$(tr -d '[:space:]' <"$ROOT/pins/tenferro-rs.rev")" != ""
if [[ -f "$ROOT/pins/tenferro-rs-build.rev" ]]; then
  test "$(tr -d '[:space:]' <"$ROOT/pins/tenferro-rs-build.rev")" != ""
fi
test "$(tr -d '[:space:]' <"$ROOT/pins/tenferro-sci-rs.rev")" != ""

# A linked worktree records its checkout through a .git FILE; setup must reuse it
# instead of refusing it as "exists, but it is not a git checkout".
mkdir -p "$TMP/project-worktree/scripts" "$TMP/project-worktree/pins"
write_sci_pin "$TMP/project-worktree"
copy_setup "$TMP/project-worktree"
printf '%s\n' "$NEW_COMMIT" >"$TMP/project-worktree/pins/tenferro-rs.rev"
git clone "$TMP/tenferro-rs.git" "$TMP/worktree-source" >/dev/null 2>&1
git -C "$TMP/worktree-source" checkout -q --detach "$NEW_COMMIT"
git -C "$TMP/worktree-source" worktree add -q \
  "$TMP/project-worktree/extern/tenferro-rs" -b worktree-checkout "$NEW_COMMIT"

(
  cd "$TMP/project-worktree"
  unset TENFERRO_REF TENFERRO_UPDATE
  export SETUP_EXTERN_DEPS_SKIP_MAIN=1
  export TENFERRO_REPO_URL="$TMP/tenferro-rs.git"
  export TENFERRO_SCI_RS_REPO_URL="$TMP/tenferro-sci-rs.git"

  # shellcheck source=/dev/null
  source scripts/setup_extern_deps.sh

  ensure_tenferro_checkout
  test -f extern/tenferro-rs/.git
  test "$(git -C extern/tenferro-rs rev-parse HEAD)" = "$NEW_COMMIT"
)
