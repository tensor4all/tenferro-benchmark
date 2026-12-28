#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$TMP/scripts"
cp "$ROOT/scripts/run_smoke_tenferro_main.sh" "$TMP/scripts/run_smoke_tenferro_main.sh"
cat >"$TMP/Cargo.toml" <<'EOF'
tenferro-einsum   = { path = "extern/tenferro-sci-rs/crates/tenferro-einsum" }
tenferro-fft      = { path = "extern/tenferro-sci-rs/crates/tenferro-fft" }
EOF
printf 'lock-original\n' >"$TMP/Cargo.lock"
cat >"$TMP/scripts/run_all_rust.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
grep -q 'extern/tenferro-sci-rs/crates/tenferro-einsum' Cargo.toml
grep -q 'extern/tenferro-sci-rs/crates/tenferro-fft' Cargo.toml
grep -q 'lock-original' Cargo.lock
printf 'updated\n' >Cargo.lock
printf '%s\n' "$*" >args.txt
EOF
chmod +x "$TMP/scripts/run_all_rust.sh"

(
  cd "$TMP"
  ./scripts/run_smoke_tenferro_main.sh 1
  test "$(cat args.txt)" = "1"
  grep -q 'extern/tenferro-sci-rs/crates/tenferro-einsum' Cargo.toml
  grep -q 'extern/tenferro-sci-rs/crates/tenferro-fft' Cargo.toml
  test "$(cat Cargo.lock)" = "lock-original"
)

# A failing child still propagates its status and restores the lockfile.
cat >"$TMP/scripts/run_all_rust.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
grep -q 'extern/tenferro-sci-rs/crates/tenferro-einsum' Cargo.toml
printf 'updated\n' >Cargo.lock
exit 7
EOF
chmod +x "$TMP/scripts/run_all_rust.sh"
(
  cd "$TMP"
  set +e
  ./scripts/run_smoke_tenferro_main.sh 1
  rc=$?
  set -e
  test "$rc" -eq 7
  grep -q 'extern/tenferro-sci-rs/crates/tenferro-einsum' Cargo.toml
  test "$(cat Cargo.lock)" = "lock-original"
)
