#!/usr/bin/env python3
"""Build and run the valid p428.1 keyaki first-touch measurement matrix.

Split cleanly into two <=60 min keyaki lab-jobs:
- keyaki-job1: builds all 4 release binaries on keyaki, runs Priority 1 hero
  (500x2000x250000 at 60/32/16/8T) and direct t4a-private-gemm-x86#71 suite.
- keyaki-job2: verifies & reuses the exact keyaki binaries from Job 1 (0s build),
  runs Priority 2 controls & sweeps (k64 vs k65, pool 100MiB vs 2GiB, 2000^3,
  500x2000x4096, 500x2000x62500, A/A control, 1..1024 MiB add & dot sweeps)
  and Priority 3 (1T hero + 1T gemm71 touched).
"""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

JOB_DIR = Path(__file__).resolve().parent
MANIFEST = json.loads((JOB_DIR / "manifest.json").read_text())
BIN_DIR = JOB_DIR / "bin"
LOCKS_DIR = JOB_DIR / "locks"
RESULTS_DIR = JOB_DIR / "results"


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


def get_cpus_allowed() -> str:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("Cpus_allowed_list:"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def parse_cpu_list(spec: str) -> list[int]:
    cpus = []
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            lo, hi = p.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(p))
    return cpus


def sample_mhz(cpus: list[int]) -> tuple[float, float, float]:
    vals = []
    for c in cpus:
        p = Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq")
        try:
            vals.append(float(p.read_text().strip()) / 1000.0)
        except OSError:
            pass
    if not vals:
        return (0.0, 0.0, 0.0)
    vals.sort()
    return (vals[len(vals) // 2], vals[0], vals[-1])


def dump_host_facts(out_path: Path) -> None:
    cmds = [
        ("date_utc", ["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"]),
        ("hostname", ["hostname"]),
        ("uname", ["uname", "-a"]),
        ("rustc", ["rustc", "--version"]),
        ("cargo", ["cargo", "--version"]),
        ("nproc", ["nproc"]),
        ("lscpu", ["lscpu"]),
    ]
    lines = []
    for label, cmd in cmds:
        lines.append(f"=== {label} ===")
        try:
            out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
            lines.append(out.rstrip())
        except Exception as exc:
            lines.append(f"ERROR: {exc}")
    lines.append("=== sysfs_and_proc ===")
    for k, p in [
        ("boost", "/sys/devices/system/cpu/cpufreq/boost"),
        ("governor", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        ("thp_enabled", "/sys/kernel/mm/transparent_hugepage/enabled"),
        ("thp_defrag", "/sys/kernel/mm/transparent_hugepage/defrag"),
        ("loadavg", "/proc/loadavg"),
    ]:
        lines.append(f"{k}: {read_text_safe(p)}")
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("Cpus_allowed", "Mems_allowed")):
                lines.append(line)
    except OSError:
        pass
    out_path.write_text("\n".join(lines) + "\n")


def build_all(build_jobs: int | None) -> dict[str, dict[str, str]]:
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    LOCKS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    target_dir = JOB_DIR / "target"
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(target_dir)
    if build_jobs is not None:
        env["CARGO_BUILD_JOBS"] = str(build_jobs)

    info: dict[str, dict[str, str]] = {}

    # 1. Build t4a-private-gemm-x86#71 first_touch test binary
    gemm_dir = JOB_DIR / "src" / "gemm71"
    t0 = time.monotonic()
    print(f"[{ts()}] Building gemm71 first_touch test binary...", flush=True)
    cmd = [
        "cargo",
        "test",
        "--release",
        "--features",
        "bench-internals",
        "--test",
        "first_touch",
        "--no-run",
        "--message-format=json",
    ]
    proc = subprocess.run(
        cmd, cwd=gemm_dir, env=env, capture_output=True, text=True, check=True
    )
    exe_path = None
    for line in proc.stdout.splitlines():
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            msg.get("reason") == "compiler-artifact"
            and msg.get("target", {}).get("name") == "first_touch"
            and msg.get("executable")
        ):
            exe_path = Path(msg["executable"])
    assert exe_path is not None and exe_path.exists(), "failed to find first_touch exe"
    dst_gemm = BIN_DIR / "gemm71_first_touch"
    shutil.copy2(exe_path, dst_gemm)
    gemm_lock = gemm_dir / "Cargo.lock"
    dst_gemm_lock = LOCKS_DIR / "Cargo.gemm71.lock"
    if gemm_lock.exists():
        shutil.copy2(gemm_lock, dst_gemm_lock)
        gemm_lock_sha = sha256_file(dst_gemm_lock)
    else:
        gemm_lock_sha = "none"
    gemm_bin_sha = sha256_file(dst_gemm)
    info["gemm71"] = {
        "bin": str(dst_gemm),
        "bin_sha": gemm_bin_sha,
        "lock_sha": gemm_lock_sha,
        "git_head": MANIFEST["revisions"]["gemm71"],
        "gemm_head": MANIFEST["revisions"]["gemm71"],
    }
    print(
        f"[{ts()}] Built gemm71_first_touch in {time.monotonic()-t0:.1f}s sha={gemm_bin_sha}",
        flush=True,
    )

    # 2. Build all 3 tenferro-rs harness binaries (main_base, main_proto, main_proto_71)
    for v in MANIFEST["variants"]:
        name = v["name"]
        cdir = JOB_DIR / "harness" / name
        t0 = time.monotonic()
        print(f"[{ts()}] Building bench_{name}...", flush=True)
        subprocess.run(
            ["cargo", "build", "--release"],
            cwd=cdir,
            env=env,
            check=True,
        )
        built = target_dir / "release" / f"bench_{name}"
        dst_bin = BIN_DIR / f"bench_{name}"
        shutil.copy2(built, dst_bin)
        dst_lock = LOCKS_DIR / f"Cargo.{name}.lock"
        shutil.copy2(cdir / "Cargo.lock", dst_lock)
        bin_sha = sha256_file(dst_bin)
        lock_sha = sha256_file(dst_lock)
        info[name] = {
            "bin": str(dst_bin),
            "bin_sha": bin_sha,
            "lock_sha": lock_sha,
            "git_head": v["git_head"],
            "gemm_head": v["gemm_head"],
        }
        print(
            f"[{ts()}] Built bench_{name} in {time.monotonic()-t0:.1f}s sha={bin_sha} lock={lock_sha[:12]}",
            flush=True,
        )

    bin_tsv = RESULTS_DIR / "binaries_sha256.tsv"
    with bin_tsv.open("w") as f:
        f.write("build_label\tbin_sha256\tlock_sha256\tgit_head\tgemm_head\n")
        for label, d in info.items():
            f.write(
                f"{label}\t{d['bin_sha']}\t{d['lock_sha']}\t{d['git_head']}\t{d['gemm_head']}\n"
            )
        f.flush()
        os.fsync(f.fileno())
    return info


def write_binaries_tsv(info: dict[str, dict[str, str]]) -> None:
    bin_tsv = RESULTS_DIR / "binaries_sha256.tsv"
    with bin_tsv.open("w") as f:
        f.write("build_label\tbin_sha256\tlock_sha256\tgit_head\tgemm_head\n")
        for label, d in info.items():
            f.write(
                f"{label}\t{d['bin_sha']}\t{d['lock_sha']}\t{d['git_head']}\t{d['gemm_head']}\n"
            )
        f.flush()
        os.fsync(f.fileno())


def build_oneroute_into(
    info: dict[str, dict[str, str]], build_jobs: int | None
) -> dict[str, dict[str, str]]:
    """Build PR #3530 (one-route) harness binaries on keyaki and update binaries_sha256.tsv."""
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    LOCKS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    target_dir = JOB_DIR / "target"
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(target_dir)
    if build_jobs is not None:
        env["CARGO_BUILD_JOBS"] = str(build_jobs)

    for v in MANIFEST["variants"]:
        name = v["name"]
        if not name.startswith("oneroute_"):
            continue
        cdir = JOB_DIR / "harness" / name
        t0 = time.monotonic()
        print(f"[{ts()}] Building bench_{name}...", flush=True)
        subprocess.run(
            ["cargo", "build", "--release"],
            cwd=cdir,
            env=env,
            check=True,
        )
        built = target_dir / "release" / f"bench_{name}"
        dst_bin = BIN_DIR / f"bench_{name}"
        shutil.copy2(built, dst_bin)
        dst_lock = LOCKS_DIR / f"Cargo.{name}.lock"
        shutil.copy2(cdir / "Cargo.lock", dst_lock)
        bin_sha = sha256_file(dst_bin)
        lock_sha = sha256_file(dst_lock)
        info[name] = {
            "bin": str(dst_bin),
            "bin_sha": bin_sha,
            "lock_sha": lock_sha,
            "git_head": v["git_head"],
            "gemm_head": v["gemm_head"],
        }
        print(
            f"[{ts()}] Built bench_{name} in {time.monotonic()-t0:.1f}s sha={bin_sha} lock={lock_sha[:12]}",
            flush=True,
        )

    write_binaries_tsv(info)
    return info


def load_and_verify_prebuilt() -> dict[str, dict[str, str]]:
    """Verify prebuilt keyaki binaries from Job 1 against binaries_sha256.tsv."""
    bin_tsv = RESULTS_DIR / "binaries_sha256.tsv"
    assert bin_tsv.exists(), f"Missing {bin_tsv}; run keyaki-job1 first"
    info: dict[str, dict[str, str]] = {}
    with bin_tsv.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            label = row["build_label"]
            exe = BIN_DIR / ("gemm71_first_touch" if label == "gemm71" else f"bench_{label}")
            assert exe.exists(), f"Missing prebuilt binary {exe}"
            actual_sha = sha256_file(exe)
            assert actual_sha == row["bin_sha256"], (
                f"SHA mismatch for {label}: expected {row['bin_sha256']}, got {actual_sha}"
            )
            info[label] = {
                "bin": str(exe),
                "bin_sha": actual_sha,
                "lock_sha": row["lock_sha256"],
                "git_head": row["git_head"],
                "gemm_head": row["gemm_head"],
            }
            print(f"[{ts()}] Verified prebuilt {label}: sha={actual_sha}", flush=True)
    for req in ("gemm71", "main_base", "main_proto", "main_proto_71"):
        assert req in info, f"Missing required build label {req} in {bin_tsv}"
    return info


def base_env() -> dict[str, str]:
    env = os.environ.copy()
    env["MALLOC_MMAP_THRESHOLD_"] = "131072"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    for k in (
        "TENFERRO_FIRST_TOUCH_MODE",
        "TENFERRO_FIRST_TOUCH_MIN_BYTES",
        "TENFERRO_BUFFER_POOL_MAX_RETAINED_BYTES",
        "GEMM_71_STRIPS",
        "POPULATE",
        "TOUCHED",
        "CHECK_FAULTS",
    ):
        env.pop(k, None)
    return env


def run_tenferro_arm(
    builds: dict[str, dict[str, str]],
    out_tsv: Path,
    suite: str,
    arm_cfg: dict,
    op: str,
    threads: int,
    round_idx: int,
    order: str,
    *,
    shapes: str | None = None,
    mibs: str | None = None,
    reps: int = 1,
    warmup: int = 1,
) -> None:
    b = builds[arm_cfg["build"]]
    env = base_env()
    for k, v in arm_cfg.get("env", {}).items():
        env[k] = v
    cmd = [
        b["bin"],
        "--build-label",
        arm_cfg["build"],
        "--git-head",
        b["git_head"],
        "--gemm-head",
        b["gemm_head"],
        "--lock-sha",
        b["lock_sha"],
        "--bin-sha",
        b["bin_sha"],
        "--suite",
        suite,
        "--op",
        op,
        "--threads",
        str(threads),
        "--output-mode",
        arm_cfg["output_mode"],
        "--arm",
        arm_cfg["arm"],
        "--round",
        str(round_idx),
        "--order",
        order,
        "--reps",
        str(reps),
        "--warmup",
        str(warmup),
        "--out",
        str(out_tsv),
    ]
    if shapes is not None:
        cmd += ["--shapes", shapes]
    elif mibs is not None:
        cmd += ["--mibs", mibs]
    else:
        raise ValueError("need shapes or mibs")
    subprocess.run(cmd, env=env, check=True)


def run_abba(
    builds: dict[str, dict[str, str]],
    out_tsv: Path,
    suite: str,
    arms: list[dict],
    op: str,
    threads: int,
    rounds: int,
    *,
    shapes: str | None = None,
    mibs: str | None = None,
    reps: int = 1,
    warmup: int = 1,
) -> None:
    if rounds == 4:
        orders = ["fwd", "rev", "rev", "fwd"]
    else:
        orders = ["fwd" if r % 2 == 0 else "rev" for r in range(rounds)]
    for r, order in enumerate(orders):
        seq = arms if order == "fwd" else list(reversed(arms))
        for arm_cfg in seq:
            run_tenferro_arm(
                builds,
                out_tsv,
                suite,
                arm_cfg,
                op,
                threads,
                r,
                order,
                shapes=shapes,
                mibs=mibs,
                reps=reps,
                warmup=warmup,
            )


GEMM71_RE = re.compile(
    r"(?P<m>\d+)x(?P<n>\d+)x(?P<k>\d+)\s+(?P<t>\d+)T\s+touched=(?P<touched>true|false)\s+"
    r"median_ms=(?P<ms>[0-9.]+)\s+faults=(?P<faults>-?\d+)\s+pages=(?P<pages>\d+)\s+"
    r"digest=(?P<digest>[0-9a-f]+)"
)

GEMM71_HEADER = (
    "suite\tarm\tm\tk\tn\tthreads\ttouched\tpopulate\tgemm_71_strips\t"
    "round\torder\treps\tmedian_ms\tgflops\tfaults\tpages\tfaults_per_page\t"
    "digest\tcheck_faults_ok\thost\tgovernor\tboost\tmhz_med\tmhz_min\tmhz_max\t"
    "nproc\tcpus_allowed\tgit_head\tlock_sha\tbin_sha\n"
)


def run_gemm71_arm(
    builds: dict[str, dict[str, str]],
    out_tsv: Path,
    suite: str,
    arm: str,
    m: int,
    k: int,
    n: int,
    threads: int,
    round_idx: int,
    order: str,
    reps: int,
    touched: bool,
    populate: bool,
    strips: str,
    check_faults: bool,
) -> None:
    b = builds["gemm71"]
    env = base_env()
    env["M"] = str(m)
    env["N"] = str(n)
    env["K"] = str(k)
    env["THREADS"] = str(threads)
    env["REPS"] = str(reps)
    if touched:
        env["TOUCHED"] = "1"
    if populate:
        env["POPULATE"] = "1"
    if strips != "unset":
        env["GEMM_71_STRIPS"] = strips
    if check_faults:
        env["CHECK_FAULTS"] = "1"

    proc = subprocess.run(
        [b["bin"], "--ignored", "--nocapture", "--test-threads=1"],
        env=env,
        capture_output=True,
        text=True,
    )
    combined = proc.stdout + "\n" + proc.stderr
    match = GEMM71_RE.search(combined)
    if match is None:
        print(
            f"[{ts()}] WARNING: gemm71 parse failed rc={proc.returncode} arm={arm} {m}x{k}x{n} {threads}T:\n{combined}",
            flush=True,
        )
        return

    ms = float(match.group("ms"))
    faults = int(match.group("faults"))
    pages = int(match.group("pages"))
    digest = match.group("digest")
    fpp = faults / pages if pages > 0 else 0.0
    gflops = (2.0 * m * k * n) / (ms * 1e6) if ms > 0 else 0.0
    check_ok = "pass" if proc.returncode == 0 else f"fail_rc{proc.returncode}"

    host = read_text_safe("/etc/hostname")
    gov = read_text_safe("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    boost = read_text_safe("/sys/devices/system/cpu/cpufreq/boost")
    cpus_allowed = get_cpus_allowed()
    mhz_med, mhz_min, mhz_max = sample_mhz(parse_cpu_list(cpus_allowed))
    nproc_n = len(os.sched_getaffinity(0))

    need_hdr = not out_tsv.exists() or out_tsv.stat().st_size == 0
    with out_tsv.open("a") as f:
        if need_hdr:
            f.write(GEMM71_HEADER)
        f.write(
            f"{suite}\t{arm}\t{m}\t{k}\t{n}\t{threads}\t{str(touched).lower()}\t"
            f"{str(populate).lower()}\t{strips}\t{round_idx}\t{order}\t{reps}\t"
            f"{ms:.2f}\t{gflops:.2f}\t{faults}\t{pages}\t{fpp:.3f}\t{digest}\t"
            f"{check_ok}\t{host}\t{gov}\t{boost}\t{mhz_med:.1f}\t{mhz_min:.1f}\t"
            f"{mhz_max:.1f}\t{nproc_n}\t{cpus_allowed}\t{b['git_head']}\t"
            f"{b['lock_sha']}\t{b['bin_sha']}\n"
        )
        f.flush()
        os.fsync(f.fileno())


def run_gemm71_abba(
    builds: dict[str, dict[str, str]],
    out_tsv: Path,
    suite: str,
    arms: list[dict],
    m: int,
    k: int,
    n: int,
    threads: int,
    rounds: int,
    reps: int,
) -> None:
    orders = (
        ["fwd", "rev", "rev", "fwd"]
        if rounds == 4
        else ["fwd" if r % 2 == 0 else "rev" for r in range(rounds)]
    )
    for r, order in enumerate(orders):
        seq = arms if order == "fwd" else list(reversed(arms))
        for a in seq:
            run_gemm71_arm(
                builds,
                out_tsv,
                suite,
                a["arm"],
                m,
                k,
                n,
                threads,
                r,
                order,
                reps,
                touched=a.get("touched", False),
                populate=a.get("populate", False),
                strips=a.get("strips", "unset"),
                check_faults=a.get("check_faults", False),
            )


def main_arms_full() -> list[dict]:
    return [
        {"arm": "main_base", "build": "main_base", "output_mode": "fresh", "env": {}},
        {"arm": "main_now", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "main_touched_first", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch"}},
        {"arm": "main_madvise", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "madvise"}},
        {"arm": "main_touch_madvise", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch+madvise"}},
        {"arm": "main_touched_output", "build": "main_proto", "output_mode": "kept", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "main_71_base", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "baseline"}},
        {"arm": "main_71_first", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "first"}},
        {"arm": "main_71_all", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "all"}},
        {"arm": "main_both_first", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch", "GEMM_71_STRIPS": "first"}},
        {"arm": "main_both_all", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch", "GEMM_71_STRIPS": "all"}},
    ]


def main_arms_core() -> list[dict]:
    return [
        {"arm": "main_base", "build": "main_base", "output_mode": "fresh", "env": {}},
        {"arm": "main_now", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "main_touched_first", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch"}},
        {"arm": "main_touched_output", "build": "main_proto", "output_mode": "kept", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "main_71_first", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "first"}},
        {"arm": "main_71_all", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "all"}},
        {"arm": "main_both_first", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch", "GEMM_71_STRIPS": "first"}},
        {"arm": "main_both_all", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch", "GEMM_71_STRIPS": "all"}},
    ]


def main_arms_compact() -> list[dict]:
    return [
        {"arm": "main_now", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "main_touched_first", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch"}},
        {"arm": "main_touched_output", "build": "main_proto", "output_mode": "kept", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "main_71_first", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "first"}},
        {"arm": "main_71_all", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "all"}},
        {"arm": "main_both_first", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch", "GEMM_71_STRIPS": "first"}},
    ]


def run_rehearsal(builds: dict[str, dict[str, str]]) -> None:
    out_tf = RESULTS_DIR / "rehearsal_tenferro_rows.tsv"
    out_g71 = RESULTS_DIR / "rehearsal_gemm71_rows.tsv"
    for p in (out_tf, out_g71):
        if p.exists():
            p.unlink()

    print(f"[{ts()}] Rehearsal: hero main + #71 (small shape 500x200x4096, 4T)", flush=True)
    run_abba(
        builds, out_tf, "reh_hero_main", main_arms_full(), "dot", 4, rounds=2,
        shapes="500x200x4096", reps=1, warmup=1,
    )
    print(f"[{ts()}] Rehearsal: k=64 vs k=65", flush=True)
    run_abba(
        builds, out_tf, "reh_k64_k65", main_arms_compact(), "dot", 4, rounds=2,
        shapes="500x64x4096,500x65x4096", reps=1, warmup=1,
    )
    print(f"[{ts()}] Rehearsal: BufferPool default vs 2G", flush=True)
    pool_arms = [
        {"arm": "main_pool100m_off", "build": "main_proto", "output_mode": "pool_default", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "main_pool2g_off", "build": "main_proto", "output_mode": "pool_2g", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "TENFERRO_BUFFER_POOL_MAX_RETAINED_BYTES": "2147483648"}},
        {"arm": "main_pool100m_touch", "build": "main_proto", "output_mode": "pool_default", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch"}},
    ]
    run_abba(
        builds, out_tf, "reh_pool_cap", pool_arms, "dot", 4, rounds=2,
        shapes="500x200x4096", reps=1, warmup=1,
    )
    print(f"[{ts()}] Rehearsal: add + mibs + A/A", flush=True)
    add_arms = [
        {"arm": "main_add_now", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "main_add_touch", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch"}},
        {"arm": "main_add_madvise", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "madvise"}},
        {"arm": "main_add_touch_madvise", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch+madvise"}},
        {"arm": "main_add_kept", "build": "main_proto", "output_mode": "kept", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
    ]
    run_abba(
        builds, out_tf, "reh_add", add_arms, "add", 4, rounds=2,
        mibs="1,4", reps=1, warmup=1,
    )
    aa_arms = [
        {"arm": "aa_fresh_1", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch"}},
        {"arm": "aa_fresh_2", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch"}},
    ]
    run_abba(
        builds, out_tf, "reh_aa", aa_arms, "dot", 4, rounds=2,
        shapes="500x200x4096", reps=1, warmup=1,
    )
    print(f"[{ts()}] Rehearsal: gemm71 direct", flush=True)
    g71_arms = [
        {"arm": "baseline", "strips": "unset", "touched": False, "populate": False, "check_faults": False},
        {"arm": "strips_all", "strips": "all", "touched": False, "populate": False, "check_faults": True},
        {"arm": "strips_first", "strips": "first", "touched": False, "populate": False, "check_faults": True},
        {"arm": "populate", "strips": "unset", "touched": False, "populate": True, "check_faults": True},
        {"arm": "touched", "strips": "unset", "touched": True, "populate": False, "check_faults": False},
    ]
    run_gemm71_abba(builds, out_g71, "reh_gemm71", g71_arms, 500, 65, 4096, 4, rounds=2, reps=1)
    print(f"[{ts()}] Rehearsal COMPLETE!", flush=True)


def run_keyaki_job1(builds: dict[str, dict[str, str]]) -> None:
    """Job 1 (~38 min): Priority 1 hero (60/32/16/8T) + direct gemm71 suite."""
    out_tf = RESULTS_DIR / "tenferro_rows.tsv"
    out_g71 = RESULTS_DIR / "gemm71_rows.tsv"
    for p in (out_tf, out_g71):
        if p.exists():
            p.unlink()

    t_start = time.monotonic()

    # STAGE 1: Hero #3517 shape (500x2000x250000) at 60, 32, 16, 8T
    print(f"[{ts()}] === JOB 1 / STAGE 1: Hero 500x2000x250000 at 60,32,16,8T ===", flush=True)
    for th in [60, 32, 16, 8]:
        r_cnt = 4 if th == 60 else 3
        arms_m = main_arms_full() if th == 60 else main_arms_core()
        print(f"[{ts()}] Stage 1 main 500x2000x250000 {th}T ({r_cnt} rounds ABBA, {len(arms_m)} arms)", flush=True)
        run_abba(
            builds, out_tf, "hero_3517_main", arms_m, "dot", th, rounds=r_cnt,
            shapes="500x2000x250000", reps=1, warmup=1,
        )
    print(f"[{ts()}] Stage 1 done (+{(time.monotonic()-t_start)/60:.1f} min)", flush=True)

    # STAGE 2: Direct t4a-private-gemm-x86#71 suite (fresh + touched gate)
    print(f"[{ts()}] === JOB 1 / STAGE 2: gemm71 direct suite ===", flush=True)
    g71_fresh_arms = [
        {"arm": "baseline", "strips": "unset", "touched": False, "populate": False, "check_faults": False},
        {"arm": "strips_all", "strips": "all", "touched": False, "populate": False, "check_faults": True},
        {"arm": "strips_first", "strips": "first", "touched": False, "populate": False, "check_faults": True},
        {"arm": "populate", "strips": "unset", "touched": False, "populate": True, "check_faults": True},
        {"arm": "touched", "strips": "unset", "touched": True, "populate": False, "check_faults": False},
    ]
    for k, th_list in [(64, [60, 8]), (65, [60, 32, 16, 8]), (2000, [60, 32, 16])]:
        for th in th_list:
            print(f"[{ts()}] Stage 2a gemm71 fresh 500x{k}x250000 {th}T", flush=True)
            run_gemm71_abba(
                builds, out_g71, "gemm71_fresh", g71_fresh_arms, 500, k, 250000, th, rounds=3, reps=1,
            )

    g71_touched_arms = [
        {"arm": "baseline", "strips": "baseline", "touched": True, "populate": False, "check_faults": False},
        {"arm": "strips_all", "strips": "all", "touched": True, "populate": False, "check_faults": False},
        {"arm": "strips_first", "strips": "first", "touched": True, "populate": False, "check_faults": False},
    ]
    for m, n in [(2000, 2000), (62500, 500), (500, 62500), (500, 250000)]:
        for th in [60, 32, 16, 8, 1]:
            if m == 500 and n == 250000 and th == 1:
                continue  # run in Job 2 Stage 5
            reps = 2 if (m * n <= 62500 * 500 and th >= 8) else 1
            print(f"[{ts()}] Stage 2b gemm71 touched {m}x2000x{n} {th}T", flush=True)
            run_gemm71_abba(
                builds, out_g71, "gemm71_touched", g71_touched_arms, m, 2000, n, th, rounds=3, reps=reps,
            )
    print(f"[{ts()}] === JOB 1 COMPLETE (+{(time.monotonic()-t_start)/60:.1f} min) ===", flush=True)


def oneroute_arms_full() -> list[dict]:
    return [
        {"arm": "or_now", "build": "oneroute_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "or_touched_first", "build": "oneroute_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch"}},
        {"arm": "or_madvise", "build": "oneroute_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "madvise"}},
        {"arm": "or_touch_madvise", "build": "oneroute_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch+madvise"}},
        {"arm": "or_touched_output", "build": "oneroute_proto", "output_mode": "kept", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "or_71_first", "build": "oneroute_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "first"}},
        {"arm": "or_71_all", "build": "oneroute_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "all"}},
        {"arm": "or_both_first", "build": "oneroute_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch", "GEMM_71_STRIPS": "first"}},
        {"arm": "or_both_all", "build": "oneroute_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch", "GEMM_71_STRIPS": "all"}},
    ]


def oneroute_arms_core() -> list[dict]:
    return [
        {"arm": "or_now", "build": "oneroute_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "or_touched_first", "build": "oneroute_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch"}},
        {"arm": "or_touched_output", "build": "oneroute_proto", "output_mode": "kept", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "or_71_first", "build": "oneroute_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "first"}},
        {"arm": "or_71_all", "build": "oneroute_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "all"}},
        {"arm": "or_both_first", "build": "oneroute_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch", "GEMM_71_STRIPS": "first"}},
        {"arm": "or_both_all", "build": "oneroute_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch", "GEMM_71_STRIPS": "all"}},
    ]


def run_keyaki_job2(builds: dict[str, dict[str, str]], build_jobs: int | None) -> None:
    """Job 2 (~51 min): Controls + One-Route (#3530) build & hero + A/A + size sweeps + 1T hero."""
    out_tf = RESULTS_DIR / "tenferro_rows.tsv"
    out_g71 = RESULTS_DIR / "gemm71_rows.tsv"
    assert out_tf.exists(), f"Expected {out_tf} from Job 1"
    assert out_g71.exists(), f"Expected {out_g71} from Job 1"

    t_start = time.monotonic()

    # =========================================================================
    # STAGE 3a-c: High-priority controls (k64 vs k65, pool cap 100MiB vs 2GiB, 2000^3, 500x2000x4096, 500x2000x62500)
    # =========================================================================
    print(f"[{ts()}] === JOB 2 / STAGE 3a-c: Controls ===", flush=True)
    # 3a. k=64 vs k=65 boundary pair in tenferro-rs at 60T and 8T
    for th in [60, 8]:
        print(f"[{ts()}] Stage 3a tenferro k=64 vs k=65 {th}T (4 rounds ABBA)", flush=True)
        run_abba(
            builds, out_tf, "k64_vs_k65", main_arms_compact(), "dot", th, rounds=4,
            shapes="500x64x250000,500x65x250000", reps=1, warmup=1,
        )

    # 3b. BufferPool cap default (100 MiB) vs 2 GiB on 500x2000x250000 at 60T
    print(f"[{ts()}] Stage 3b BufferPool 100MiB vs 2GiB at 60T (4 rounds ABBA)", flush=True)
    pool_arms = [
        {"arm": "main_pool100m_off", "build": "main_proto", "output_mode": "pool_default", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "main_pool2g_off", "build": "main_proto", "output_mode": "pool_2g", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "TENFERRO_BUFFER_POOL_MAX_RETAINED_BYTES": "2147483648"}},
        {"arm": "main_pool100m_touch", "build": "main_proto", "output_mode": "pool_default", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch"}},
        {"arm": "main_pool2g_touch", "build": "main_proto", "output_mode": "pool_2g", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch", "TENFERRO_BUFFER_POOL_MAX_RETAINED_BYTES": "2147483648"}},
        {"arm": "main_71_pool100m_off", "build": "main_proto_71", "output_mode": "pool_default", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "first"}},
        {"arm": "main_71_pool2g_off", "build": "main_proto_71", "output_mode": "pool_2g", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "first", "TENFERRO_BUFFER_POOL_MAX_RETAINED_BYTES": "2147483648"}},
    ]
    run_abba(
        builds, out_tf, "pool_cap_control", pool_arms, "dot", 60, rounds=4,
        shapes="500x2000x250000", reps=1, warmup=1,
    )

    # 3c. Square 2000^3, narrow 500x2000x4096, and intermediate 500x2000x62500 controls
    for th in [60, 32, 16, 8, 1]:
        w = 0 if th == 1 else 1
        print(f"[{ts()}] Stage 3c controls (2000^3, 500x2000x4096) {th}T", flush=True)
        run_abba(
            builds, out_tf, "controls_main", main_arms_compact(), "dot", th, rounds=3,
            shapes="2000x2000x2000,500x2000x4096", reps=1, warmup=w,
        )
    for th in [60, 32, 16, 8]:
        print(f"[{ts()}] Stage 3c intermediate 500x2000x62500 {th}T", flush=True)
        run_abba(
            builds, out_tf, "controls_main", main_arms_compact(), "dot", th, rounds=3,
            shapes="500x2000x62500", reps=1, warmup=1,
        )
    print(f"[{ts()}] Stage 3a-c done (+{(time.monotonic()-t_start)/60:.1f} min)", flush=True)

    # =========================================================================
    # STAGE 3e: Build & run PR #3530 (redesign/one-route, 4ab55ac3) Hero rows
    # =========================================================================
    print(f"[{ts()}] === JOB 2 / STAGE 3e: One-route (#3530, 4ab55ac3) build + hero ===", flush=True)
    builds = build_oneroute_into(builds, build_jobs)
    for th in [60, 32, 16, 8]:
        r_cnt = 4 if th == 60 else 3
        arms_or = oneroute_arms_full() if th == 60 else oneroute_arms_core()
        print(f"[{ts()}] Stage 3e one-route 500x2000x250000 {th}T ({r_cnt} rounds ABBA, {len(arms_or)} arms)", flush=True)
        run_abba(
            builds, out_tf, "hero_3517_oneroute", arms_or, "dot", th, rounds=r_cnt,
            shapes="500x2000x250000", reps=1, warmup=1,
        )
    print(f"[{ts()}] Stage 3e (one-route) done (+{(time.monotonic()-t_start)/60:.1f} min)", flush=True)

    # =========================================================================
    # STAGE 3d: A/A control (same binary bench_main_proto twice) per thread count: 60, 32, 16, 8, 1T
    # =========================================================================
    print(f"[{ts()}] === JOB 2 / STAGE 3d: A/A control ===", flush=True)
    aa_arms = [
        {"arm": "aa_fresh_1", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch"}},
        {"arm": "aa_fresh_2", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch"}},
        {"arm": "aa_kept_1", "build": "main_proto", "output_mode": "kept", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "aa_kept_2", "build": "main_proto", "output_mode": "kept", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
    ]
    for th in [60, 32, 16, 8, 1]:
        shp = "500x2000x62500" if th == 1 else "500x2000x62500,500x2000x250000"
        w = 0 if th == 1 else 1
        print(f"[{ts()}] Stage 3d A/A control {th}T ({shp})", flush=True)
        run_abba(
            builds, out_tf, "aa_control", aa_arms, "dot", th, rounds=3,
            shapes=shp, reps=1, warmup=w,
        )
    print(f"[{ts()}] Stage 3d done (+{(time.monotonic()-t_start)/60:.1f} min)", flush=True)

    # =========================================================================
    # STAGE 4: Output size sweep 1,4,16,64,256,1024 MiB for add and dot
    # =========================================================================
    print(f"[{ts()}] === JOB 2 / STAGE 4: Size sweep 1..1024 MiB (add + dot) ===", flush=True)
    add_main_arms = [
        {"arm": "main_add_now", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "main_add_touch", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch"}},
        {"arm": "main_add_madvise", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "madvise"}},
        {"arm": "main_add_touch_madvise", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch+madvise"}},
        {"arm": "main_add_kept", "build": "main_proto", "output_mode": "kept", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
    ]
    for th in [60, 32, 16, 8, 1]:
        print(f"[{ts()}] Stage 4a elementwise add sweep {th}T", flush=True)
        run_abba(
            builds, out_tf, "sweep_add_main", add_main_arms, "add", th, rounds=3,
            mibs="1,4,16,64,256,1024", reps=1, warmup=1,
        )

    dot_sweep_main_60 = [
        {"arm": "main_now", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "main_touched_first", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch"}},
        {"arm": "main_madvise", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "madvise"}},
        {"arm": "main_touch_madvise", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch+madvise"}},
        {"arm": "main_touched_output", "build": "main_proto", "output_mode": "kept", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "main_71_first", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "first"}},
        {"arm": "main_71_all", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "all"}},
        {"arm": "main_both_first", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch", "GEMM_71_STRIPS": "first"}},
    ]
    dot_sweep_main = [
        {"arm": "main_now", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "main_touched_first", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch"}},
        {"arm": "main_touched_output", "build": "main_proto", "output_mode": "kept", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "main_71_first", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "first"}},
        {"arm": "main_both_first", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch", "GEMM_71_STRIPS": "first"}},
    ]
    for th in [60, 32, 16, 8]:
        mib_list = "1,4,16,64,256,1024"
        print(f"[{ts()}] Stage 4b dot size sweep {th}T ({mib_list} MiB)", flush=True)
        arms_d = dot_sweep_main_60 if th == 60 else dot_sweep_main
        run_abba(
            builds, out_tf, "sweep_dot_main", arms_d, "dot", th, rounds=3,
            mibs=mib_list, reps=1, warmup=1,
        )
    print(f"[{ts()}] Stage 4c dot size sweep 1T (1..256 MiB)", flush=True)
    run_abba(
        builds, out_tf, "sweep_dot_main", dot_sweep_main, "dot", 1, rounds=3,
        mibs="1,4,16,64,256", reps=1, warmup=0,
    )
    print(f"[{ts()}] Stage 4 done (+{(time.monotonic()-t_start)/60:.1f} min)", flush=True)

    # =========================================================================
    # STAGE 5 (Priority 3): 1T Hero 500x2000x250000 + 1T gemm71 touched
    # =========================================================================
    print(f"[{ts()}] === JOB 2 / STAGE 5: 1T hero 500x2000x250000 ===", flush=True)
    hero_1t_arms = [
        {"arm": "main_base", "build": "main_base", "output_mode": "fresh", "env": {}},
        {"arm": "main_now", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "main_touched_first", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch"}},
        {"arm": "main_touched_output", "build": "main_proto", "output_mode": "kept", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "main_71_first", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "first"}},
        {"arm": "main_71_all", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "all"}},
        {"arm": "main_both_first", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch", "GEMM_71_STRIPS": "first"}},
    ]
    run_abba(
        builds, out_tf, "hero_3517_main", hero_1t_arms, "dot", 1, rounds=3,
        shapes="500x2000x250000", reps=1, warmup=0,
    )
    g71_touched_arms = [
        {"arm": "baseline", "strips": "baseline", "touched": True, "populate": False, "check_faults": False},
        {"arm": "strips_all", "strips": "all", "touched": True, "populate": False, "check_faults": False},
        {"arm": "strips_first", "strips": "first", "touched": True, "populate": False, "check_faults": False},
    ]
    run_gemm71_abba(
        builds, out_g71, "gemm71_touched", g71_touched_arms, 500, 2000, 250000, 1, rounds=3, reps=1,
    )
    print(f"[{ts()}] === JOB 2 COMPLETE (+{(time.monotonic()-t_start)/60:.1f} min) ===", flush=True)


def run_keyaki_job3(builds: dict[str, dict[str, str]]) -> None:
    """Job 3 (~5 min, <=30 min limit): gemm71_touched 1T (9 rows) + missing 5 hero_3517_main 1T R2 rows."""
    out_tf = RESULTS_DIR / "tenferro_rows_job3.tsv"
    out_g71 = RESULTS_DIR / "gemm71_rows_job3.tsv"
    for p in (out_tf, out_g71):
        if p.exists():
            p.unlink()

    t_start = time.monotonic()

    # STAGE 1 (Priority 1): gemm71_touched 1T 500x2000x250000 (3 rounds x 3 arms = 9 rows)
    print(f"[{ts()}] === JOB 3 / STAGE 1: gemm71_touched 1T 500x2000x250000 (3 rounds x 3 arms) ===", flush=True)
    g71_touched_arms = [
        {"arm": "baseline", "strips": "baseline", "touched": True, "populate": False, "check_faults": False},
        {"arm": "strips_all", "strips": "all", "touched": True, "populate": False, "check_faults": False},
        {"arm": "strips_first", "strips": "first", "touched": True, "populate": False, "check_faults": False},
    ]
    run_gemm71_abba(
        builds, out_g71, "gemm71_touched", g71_touched_arms, 500, 2000, 250000, 1, rounds=3, reps=1,
    )
    print(f"[{ts()}] Stage 1 done (+{(time.monotonic()-t_start)/60:.1f} min)", flush=True)

    # STAGE 2 (Priority 2): Missing 5 hero_3517_main 1T Round 2 (fwd) rows
    print(f"[{ts()}] === JOB 3 / STAGE 2: hero_3517_main 1T Round 2 missing 5 rows ===", flush=True)
    hero_1t_r2_missing_arms = [
        {"arm": "main_touched_first", "build": "main_proto", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch"}},
        {"arm": "main_touched_output", "build": "main_proto", "output_mode": "kept", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off"}},
        {"arm": "main_71_first", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "first"}},
        {"arm": "main_71_all", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "off", "GEMM_71_STRIPS": "all"}},
        {"arm": "main_both_first", "build": "main_proto_71", "output_mode": "fresh", "env": {"TENFERRO_FIRST_TOUCH_MODE": "touch", "GEMM_71_STRIPS": "first"}},
    ]
    for arm_cfg in hero_1t_r2_missing_arms:
        print(f"[{ts()}] Stage 2 hero_3517_main 1T round=2 fwd arm={arm_cfg['arm']}", flush=True)
        run_tenferro_arm(
            builds, out_tf, "hero_3517_main", arm_cfg, "dot", 1, 2, "fwd",
            shapes="500x2000x250000", reps=1, warmup=0,
        )
    print(f"[{ts()}] === JOB 3 COMPLETE (+{(time.monotonic()-t_start)/60:.1f} min) ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["rehearsal", "keyaki-job1", "keyaki-job2", "keyaki-job3"],
        required=True,
    )
    ap.add_argument("--build-jobs", type=int, default=None)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dump_host_facts(RESULTS_DIR / f"host_facts_{args.mode}.txt")

    if args.mode == "rehearsal":
        builds = build_all(args.build_jobs)
        run_rehearsal(builds)
    elif args.mode == "keyaki-job1":
        builds = build_all(args.build_jobs)
        run_keyaki_job1(builds)
    elif args.mode == "keyaki-job2":
        builds = load_and_verify_prebuilt()
        run_keyaki_job2(builds, args.build_jobs)
    else:
        builds = load_and_verify_prebuilt()
        run_keyaki_job3(builds)


if __name__ == "__main__":
    main()
