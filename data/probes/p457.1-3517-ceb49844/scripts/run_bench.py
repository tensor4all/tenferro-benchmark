#!/usr/bin/env python3
"""Build and run the p457.1 keyaki probe for tenferro-rs#3517, #3527, and t4a-private-gemm-x86#71."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

JOB_DIR = Path(__file__).resolve().parent
PROBE_SRC = JOB_DIR / "probe_3517"
BIN_DIR = JOB_DIR / "bin"
LOCKS_DIR = JOB_DIR / "locks"
RESULTS_DIR = JOB_DIR / "results"

BUILDS = [
    "v0191",
    "main_125a5d6a",
    "pr3529_ceb49844",
    "main_gemm71",
    "pr3529_gemm71",
]

# Shapes: hero + controls (intermediate, short final panel, narrow, square) + k=65 boundary check
HERO_SHAPE = "500x2000x250000"
CONTROL_SHAPES = [
    "500x2000x62500",
    "500x2000x10741",
    "500x2000x4096",
    "2000x2000x2000",
]
BOUNDARY_SHAPES = [
    "500x65x250000",
]

MT_THREADS = [60, 32, 16, 8]
ST_THREADS = [1]


def ts() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_text_safe(path: str, default: str = "unknown") -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return default


def dump_host_facts(out_path: Path) -> None:
    lines: list[str] = []
    for label, cmd in [
        ("date_utc", ["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"]),
        ("hostname", ["hostname"]),
        ("uname", ["uname", "-a"]),
        ("rustc", ["rustc", "--version"]),
        ("cargo", ["cargo", "--version"]),
        ("nproc", ["nproc"]),
        ("lscpu", ["lscpu"]),
        ("free_h", ["free", "-h"]),
    ]:
        lines.append(f"=== {label} ===")
        try:
            out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
            lines.append(out.rstrip())
        except Exception as exc:
            lines.append(f"ERROR: {exc}")

    lines.append("=== sysfs_and_proc ===")
    for key, p in [
        ("boost", "/sys/devices/system/cpu/cpufreq/boost"),
        ("governor", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        ("thp_enabled", "/sys/kernel/mm/transparent_hugepage/enabled"),
        ("thp_defrag", "/sys/kernel/mm/transparent_hugepage/defrag"),
        ("loadavg", "/proc/loadavg"),
    ]:
        lines.append(f"{key}: {read_text_safe(p)}")

    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("Cpus_allowed", "Mems_allowed")):
                lines.append(line)
    except OSError:
        pass

    lines.append("=== source_revisions ===")
    manifest_path = JOB_DIR / "manifest.json"
    if manifest_path.exists():
        lines.append(manifest_path.read_text().strip())
    for rel in ["src/tenferro-rs-main", "src/tenferro-rs-pr3529", "src/t4a-private-gemm-x86-71"]:
        repo = JOB_DIR / rel
        if (repo / ".git").exists():
            try:
                sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
            except Exception as exc:
                sha = f"ERROR: {exc}"
            lines.append(f"{rel}: {sha}")

    out_path.write_text("\n".join(lines) + "\n")


def base_env() -> dict[str, str]:
    env = os.environ.copy()
    home = os.path.expanduser("~")
    env["PATH"] = f"{home}/.cargo/bin:{home}/.local/bin:{env.get('PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["RAYON_NUM_THREADS"] = "1"
    env["MALLOC_ARENA_MAX"] = "4"
    return env


def build_variants(selected_builds: list[str], build_jobs: int) -> None:
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    LOCKS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    target_dir = JOB_DIR / "target"
    env = base_env()
    env["CARGO_TARGET_DIR"] = str(target_dir)
    env["CARGO_BUILD_JOBS"] = str(build_jobs)

    manifest_rows = ["build\tbin_sha256\tlock_sha256\tbuild_s"]

    for build in selected_builds:
        build_dir = JOB_DIR / f"build_{build}"
        src_dir = build_dir / "src"
        src_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROBE_SRC / f"Cargo.{build}.toml", build_dir / "Cargo.toml")
        shutil.copy2(PROBE_SRC / "src" / "main.rs", src_dir / "main.rs")

        lock_cached = LOCKS_DIR / f"Cargo.{build}.lock"
        if lock_cached.exists():
            shutil.copy2(lock_cached, build_dir / "Cargo.lock")

        t0 = time.monotonic()
        print(f"[{ts()}] Building {build}...", flush=True)
        cmd = [
            "cargo",
            "build",
            "--release",
            "--manifest-path",
            str(build_dir / "Cargo.toml"),
        ]
        subprocess.run(cmd, env=env, check=True)
        dt = time.monotonic() - t0

        bin_out = BIN_DIR / f"probe_3517_{build}"
        shutil.copy2(target_dir / "release" / "probe_3517", bin_out)
        shutil.copy2(build_dir / "Cargo.lock", lock_cached)

        bin_sha = sha256_file(bin_out)
        lock_sha = sha256_file(lock_cached)
        print(f"[{ts()}] Built {build} in {dt:.1f}s (bin={bin_sha[:12]}, lock={lock_sha[:12]})", flush=True)
        manifest_rows.append(f"{build}\t{bin_sha}\t{lock_sha}\t{dt:.1f}")

    (RESULTS_DIR / "binaries_sha256.tsv").write_text("\n".join(manifest_rows) + "\n")


def run_cell(build: str, shape: str, threads: int, repeats: int, out_tsv: Path) -> None:
    bin_path = BIN_DIR / f"probe_3517_{build}"
    env = base_env()
    cmd = [
        str(bin_path),
        "--build",
        build,
        "--shape",
        shape,
        "--threads",
        str(threads),
        "--arms",
        "a,b,c,d",
        "--repeats",
        str(repeats),
        "--out",
        str(out_tsv),
    ]
    t0 = time.monotonic()
    print(f"[{ts()}] RUN build={build} shape={shape} threads={threads} repeats={repeats}", flush=True)
    subprocess.run(cmd, env=env, check=True)
    print(f"[{ts()}] DONE build={build} shape={shape} threads={threads} in {time.monotonic() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dry", "full"], required=True)
    ap.add_argument("--build-jobs", type=int, default=8)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dump_host_facts(RESULTS_DIR / f"host_facts_{args.mode}.txt")

    if args.mode == "dry":
        # Dry run: verify ALL 5 builds compile cleanly and run the square control (2000x2000x2000)
        # at 60T (repeats=2) + narrow control (500x2000x4096) at 60T (repeats=2).
        build_variants(BUILDS, args.build_jobs)
        out_tsv = RESULTS_DIR / "dry_rows.tsv"
        if out_tsv.exists():
            out_tsv.unlink()
        for build in BUILDS:
            run_cell(build, "2000x2000x2000", 60, 2, out_tsv)
            run_cell(build, "500x2000x4096", 60, 2, out_tsv)
        print(f"[{ts()}] DRY RUN COMPLETE: {out_tsv}", flush=True)
        return

    # Full run: build all 5 variants, run multi-thread cells first (high priority), then 1T cells.
    build_variants(BUILDS, args.build_jobs)
    out_tsv = RESULTS_DIR / "rows.tsv"
    if out_tsv.exists():
        out_tsv.unlink()

    # Stage 1: Hero shape 500x2000x250000 at 60, 32, 16, 8 threads (repeats=5)
    for t in MT_THREADS:
        for build in BUILDS:
            run_cell(build, HERO_SHAPE, t, 5, out_tsv)

    # Stage 2: Control shapes at 60, 32, 16, 8 threads (repeats=5)
    for shape in CONTROL_SHAPES:
        for t in MT_THREADS:
            for build in BUILDS:
                run_cell(build, shape, t, 5, out_tsv)

    # Stage 3: Boundary check 500x65x250000 at 60 threads (repeats=3)
    for shape in BOUNDARY_SHAPES:
        for build in BUILDS:
            run_cell(build, shape, 60, 3, out_tsv)

    # Stage 4: 1-thread baseline & scaling across controls (repeats=3) and hero (repeats=2, fwd+rev)
    for shape in CONTROL_SHAPES:
        for build in BUILDS:
            run_cell(build, shape, 1, 3, out_tsv)
    for build in BUILDS:
        run_cell(build, HERO_SHAPE, 1, 2, out_tsv)

    print(f"[{ts()}] FULL RUN COMPLETE: {out_tsv}", flush=True)


if __name__ == "__main__":
    main()
