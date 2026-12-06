#!/usr/bin/env python3
"""Run the CPU latency LibTorch C++ reference arm and report same-host ratios.

Every case is one process on one thread: the tenferro-rs arm runs
``perf_issue_case`` and the reference arm runs the C++ binary built from
``cpp/benchmark_libtorch_reference.cpp``. Both use the same sampling contract:
input preparation and validation outside the clock, warmup batches, calibration
toward ``--target-ms``, then the measured retained-output batches. An allocating
operation keeps every result until the clock stops; the ``_into`` form reuses a
caller-owned output.

The run directory keeps the original per-process samples, the host power state
and both toolchains. The table is a same-host ratio only: it is not a cross-host
comparison and it does not gate.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import shutil
import socket
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "benchmarks/cpu/libtorch_reference.yaml"
SUITE_ID = "cpu/libtorch_reference"
RETENTION_BUDGET_BYTES = 512 << 20


class RunError(RuntimeError):
    pass


def load_plan() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    suite = yaml.safe_load(SUITE.read_text())
    source = Path(suite["problems"]["source"])
    if not source.is_absolute():
        source = ROOT / source
    catalogue = {case["id"]: case for case in json.loads(source.read_text())}
    selected = [catalogue[case_id] for case_id in suite["problems"]["include"]]
    return suite, selected


# ---------------------------------------------------------------------------
# Build and command discovery
# ---------------------------------------------------------------------------


TORCH_DIR_ENV = "TENFERRO_BENCHMARK_LIBTORCH_TORCH_DIR"


def torch_dir(explicit: str | None) -> Path:
    """Resolve the Torch CMake dir: ``--torch-dir``, then the runner-scoped env.

    A bare ``Torch_DIR`` in the environment is deliberately ignored so an
    unrelated shell setting cannot redirect this build.
    """
    if explicit:
        return Path(explicit).expanduser().resolve()
    environment = os.environ.get(TORCH_DIR_ENV)
    if environment:
        return Path(environment).expanduser().resolve()
    try:
        import torch
    except ImportError as exc:
        raise RunError(
            "torch is not importable; install the locked Python environment "
            f"or pass --torch-dir (or set {TORCH_DIR_ENV}) pointing at "
            "share/cmake/Torch"
        ) from exc
    candidate = Path(torch.utils.cmake_prefix_path) / "Torch"
    if not candidate.is_dir():
        raise RunError(f"{candidate} is not a Torch CMake package directory")
    return candidate.resolve()


def torch_library_dir() -> Path | None:
    try:
        import torch
    except ImportError:
        return None
    candidate = Path(torch.__file__).resolve().parent / "lib"
    return candidate if candidate.is_dir() else None


def find_cmake() -> str:
    explicit = shutil.which("cmake")
    if explicit:
        return explicit
    local = ROOT / ".venv" / "bin" / "cmake"
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    raise RunError("cmake is required; install it or put it on PATH")


def find_cargo() -> str:
    explicit = shutil.which("cargo")
    if explicit:
        return explicit
    local = Path.home() / ".cargo" / "bin" / "cargo"
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    raise RunError("cargo is required; install it or put it on PATH")


def cargo_target_dir() -> Path:
    configured = os.environ.get("CARGO_TARGET_DIR")
    return Path(configured).resolve() if configured else ROOT / "target"


def build_rust(cargo: str) -> Path:
    subprocess.run(
        [cargo, "build", "--locked", "--release", "--bin", "perf_issue_case"],
        cwd=ROOT,
        check=True,
    )
    binary = cargo_target_dir() / "release" / "perf_issue_case"
    if not binary.is_file():
        raise RunError(f"Rust benchmark binary not found at {binary}")
    return binary


def build_cpp(cmake: str, torch: Path, build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            cmake,
            "-S",
            str(ROOT / "cpp"),
            "-B",
            str(build_dir),
            "-DBUILD_LIBTORCH_REFERENCE_BENCHMARK=ON",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DTorch_DIR={torch}",
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [cmake, "--build", str(build_dir), "--target", "benchmark_libtorch_reference"],
        cwd=ROOT,
        check=True,
    )
    binary = build_dir / "benchmark_libtorch_reference"
    if not binary.is_file():
        raise RunError(f"C++ benchmark binary not found at {binary}")
    return binary


# ---------------------------------------------------------------------------
# Host state
# ---------------------------------------------------------------------------


def read_text(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def host_metadata() -> dict[str, Any]:
    cpu_root = Path("/sys/devices/system/cpu")
    governors = sorted(
        {
            value
            for path in cpu_root.glob("cpu[0-9]*/cpufreq/scaling_governor")
            if (value := read_text(path))
        }
    )
    drivers = sorted(
        {
            value
            for path in cpu_root.glob("cpu[0-9]*/cpufreq/scaling_driver")
            if (value := read_text(path))
        }
    )
    boost_path = cpu_root / "cpufreq" / "boost"
    no_turbo = Path("/sys/devices/system/cpu/intel_pstate/no_turbo")
    if boost_path.exists():
        boost = "disabled" if read_text(boost_path) == "0" else "enabled"
        boost_source = str(boost_path)
    elif no_turbo.exists():
        boost = "disabled" if read_text(no_turbo) == "1" else "enabled"
        boost_source = str(no_turbo)
    else:
        boost = "unsupported-or-unavailable"
        boost_source = None
    model = None
    cpuinfo = read_text(Path("/proc/cpuinfo")) or ""
    for line in cpuinfo.splitlines():
        if line.startswith("model name"):
            model = line.split(":", 1)[1].strip()
            break
    affinity = sorted(os.sched_getaffinity(0))
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "cpu_model": model,
        "logical_cpus": os.cpu_count(),
        "affinity": affinity,
        "boot_id": read_text(Path("/proc/sys/kernel/random/boot_id")),
        "scaling_governors": governors,
        "scaling_drivers": drivers,
        "boost": boost,
        "boost_source": boost_source,
        "cpuinfo_min_khz": read_text(cpu_root / "cpu0/cpufreq/cpuinfo_min_freq"),
        "cpuinfo_max_khz": read_text(cpu_root / "cpu0/cpufreq/cpuinfo_max_freq"),
        "loadavg": read_text(Path("/proc/loadavg")),
    }


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def normalize_samples(document: dict[str, Any]) -> list[float]:
    values: list[float] = []
    samples = document.get("samples")
    if not isinstance(samples, list) or not samples:
        raise RunError("benchmark process wrote no samples")
    for sample in samples:
        elapsed = sample.get("elapsed_ns")
        iterations = sample.get("iterations")
        if (
            type(elapsed) not in (int, float)
            or not math.isfinite(elapsed)
            or elapsed <= 0
            or type(iterations) is not int
            or iterations <= 0
        ):
            raise RunError(f"invalid sample: {sample!r}")
        values.append(float(elapsed) / iterations)
    return values


def run_one(command: list[str], environment: dict[str, str]) -> dict[str, Any]:
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RunError(f"command failed ({result.returncode}): {' '.join(command)}\n{detail}")
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        raise RunError(f"command wrote no JSON: {' '.join(command)}")
    try:
        document = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise RunError(f"command did not write JSON: {lines[-1]!r}") from exc
    if document.get("correctness_status") != "passed":
        raise RunError(f"numerical check failed: {document}")
    return document


def command_prefix(cpu: int | None) -> list[str]:
    if cpu is None:
        return []
    taskset = shutil.which("taskset")
    if taskset is None:
        raise RunError("--cpu was given but taskset is not installed")
    return [taskset, "-c", str(cpu)]


def warm_cpu(cpu: int | None, seconds: float) -> None:
    if seconds <= 0:
        return
    # A short CPU-bound warmup lets the powersave governor reach its steady
    # operating point before the first measured process starts. It is not a
    # timing sample and no result is read from it.
    code = (
        "import time\n"
        f"deadline = time.monotonic() + {seconds!r}\n"
        "x = 0.0\n"
        "while time.monotonic() < deadline:\n"
        "    x = x * 1.000001 + 1.0\n"
    )
    subprocess.run(
        command_prefix(cpu) + [sys.executable, "-c", code],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def collect(
    cases: list[dict[str, Any]],
    rust_binary: Path,
    cpp_binary: Path,
    environment: dict[str, str],
    *,
    cpu: int | None,
    rounds: int,
    warmups: int,
    samples: int,
    target_ns: int,
) -> list[dict[str, Any]]:
    records = []
    prefix = command_prefix(cpu)
    for round_index in range(rounds):
        ordered = cases if round_index % 2 == 0 else list(reversed(cases))
        for case in ordered:
            arms = ("tenferro", "libtorch") if round_index % 2 == 0 else ("libtorch", "tenferro")
            for arm in arms:
                common = [
                    "--threads",
                    "1",
                    "--warmups",
                    str(warmups),
                    "--samples",
                    str(samples),
                    "--target-ns",
                    str(target_ns),
                ]
                if arm == "tenferro":
                    command = prefix + [
                        str(rust_binary),
                        "--case",
                        case["id"],
                        "--params",
                        json.dumps(case["params"], separators=(",", ":")),
                        *common,
                    ]
                    backend = "tenferro-rs"
                else:
                    command = prefix + [
                        str(cpp_binary),
                        "--op",
                        case["libtorch_op"],
                        "--n",
                        str(case["n"]),
                        *common,
                    ]
                    backend = "libtorch-cpp"
                document = run_one(command, environment)
                values = normalize_samples(document)
                records.append(
                    {
                        "suite_id": SUITE_ID,
                        "case_id": case["id"],
                        "backend": backend,
                        "op": case["op"],
                        "libtorch_op": case["libtorch_op"],
                        "at_op": case["at_op"],
                        "n": case["n"],
                        "dtype": "f64",
                        "threads": 1,
                        "regime": "latency",
                        "round": round_index,
                        "command": command,
                        "correctness_status": document["correctness_status"],
                        "max_rel_error": document.get("max_rel_error"),
                        "calibration": document.get("calibration"),
                        "samples_ns": values,
                    }
                )
                print(f"round {round_index} {case['id']} {backend}: {statistics.median(values):.1f} ns/op")
    return records


def aggregate(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault((record["case_id"], record["backend"]), []).append(record)
    rows = []
    for (case_id, backend), group in sorted(grouped.items()):
        values = [value for record in group for value in record["samples_ns"]]
        ordered = sorted(values)
        q = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else [values[0]] * 3
        rows.append(
            {
                "case_id": case_id,
                "backend": backend,
                "op": group[0]["op"],
                "libtorch_op": group[0]["libtorch_op"],
                "at_op": group[0]["at_op"],
                "n": group[0]["n"],
                "samples": len(values),
                "median_ns": statistics.median(values),
                "iqr_ns": q[2] - q[0],
                "min_ns": ordered[0],
                "max_ns": ordered[-1],
                "processes": [record["command"] for record in group],
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def ratio_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    index = {(row["case_id"], row["backend"]): row for row in rows}
    cases = sorted({row["case_id"] for row in rows})
    result = []
    for case_id in cases:
        tenferro = index.get((case_id, "tenferro-rs"))
        reference = index.get((case_id, "libtorch-cpp"))
        if tenferro is None or reference is None:
            continue
        result.append(
            {
                "case_id": case_id,
                "op": tenferro["op"],
                "libtorch_op": tenferro["libtorch_op"],
                "at_op": tenferro["at_op"],
                "n": tenferro["n"],
                "tenferro_ns": tenferro["median_ns"],
                "libtorch_ns": reference["median_ns"],
                "ratio": tenferro["median_ns"] / reference["median_ns"],
                "samples": min(tenferro["samples"], reference["samples"]),
            }
        )
    return sorted(result, key=lambda row: (row["op"], row["n"]))


def render_report(
    ratio: list[dict[str, Any]],
    host: dict[str, Any],
    metadata: dict[str, Any],
    run_dir: Path,
) -> str:
    lines = [
        "# CPU latency: tenferro-rs vs LibTorch C++ reference",
        "",
        f"- Suite: `{SUITE_ID}`",
        f"- Host: `{host['hostname']}` — {host['cpu_model']}",
        f"- Threads: 1 (both arms); pinned with `taskset -c {metadata['cpu']}`",
        f"- Governor: `{', '.join(host['scaling_governors']) or 'unrecorded'}` "
        f"(`{', '.join(host['scaling_drivers']) or 'unknown'}`); "
        f"boost: **{host['boost']}** (recorded, not changed)",
        f"- tenferro-rs: `{metadata['tenferro_commit']}`",
        f"- LibTorch: `{metadata['torch_version']}`",
        f"- Raw run: `{run_dir.relative_to(ROOT) if run_dir.is_relative_to(ROOT) else run_dir}`",
        "",
        "Each arm is one process per case. Inputs and validation are outside the clock; "
        "the timed batches retain every allocating result until the clock stops and reuse "
        "the caller-owned output for `_into`. The statistic is the median of all normalized "
        "batch samples over the balanced rounds, not a per-call timer. **Ratios are only "
        "meaningful within this host and run.**",
        "",
        "| operation | n | tenferro-rs ns/op | LibTorch C++ ns/op | tenferro / LibTorch | samples/arm |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in ratio:
        if row["n"] != 4:
            continue
        lines.append(
            f"| `{row['op']}` vs `at::{row['at_op']}` | {row['n']} | "
            f"{row['tenferro_ns']:.1f} | {row['libtorch_ns']:.1f} | "
            f"{row['ratio']:.2f}× | {row['samples']} |"
        )
    lines += [
        "",
        "A ratio above 1 means tenferro-rs is slower than the LibTorch C++ call on this host. "
        "The `add` row compares allocating calls (`Tensor::add` vs `at::add`); `dot_general_into` "
        "compares caller-owned outputs (`dot_general_read_into` vs `at::mm_out`).",
        "",
        "## Size sweep",
        "",
        "| operation | n | tenferro-rs ns/op | LibTorch C++ ns/op | tenferro / LibTorch |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in ratio:
        lines.append(
            f"| `{row['op']}` vs `at::{row['at_op']}` | {row['n']} | "
            f"{row['tenferro_ns']:.1f} | {row['libtorch_ns']:.1f} | {row['ratio']:.2f}× |"
        )
    lines += [
        "",
        "The governor and boost state were read from sysfs before the run. They were not "
        "changed: this host has no usable frequency-control path for the benchmark user, so "
        "the page records the state it measured under instead of claiming a performance policy.",
        "",
        "## Host state",
        "",
        "```yaml",
        yaml.safe_dump(host, sort_keys=False).rstrip(),
        "```",
        "",
    ]
    return "\n".join(lines)


def write_outputs(
    run_dir: Path,
    records: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    ratio: list[dict[str, Any]],
    run_metadata: dict[str, Any],
    host: dict[str, Any],
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "processes.json").write_text(
        json.dumps(
            [
                {key: record[key] for key in ("case_id", "backend", "round", "command")}
                for record in records
            ],
            indent=2,
        )
        + "\n"
    )
    (run_dir / "samples.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records)
    )
    (run_dir / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (run_dir / "run.yaml").write_text(yaml.safe_dump(run_metadata, sort_keys=False))
    (run_dir / "host.yaml").write_text(yaml.safe_dump(host, sort_keys=False))
    (run_dir / "ratio.json").write_text(json.dumps(ratio, indent=2) + "\n")
    (run_dir / "report.md").write_text(render_report(ratio, host, run_metadata, run_dir))


# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ops", default="dot_general_into,add,scale_real,reduce_sum_all")
    parser.add_argument("--sizes", default="2,4,8,16")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--target-ms", type=float, default=10.0)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--cpu", type=int, default=None, help="pin both arms with taskset")
    parser.add_argument("--cpu-warmup-seconds", type=float, default=3.0)
    parser.add_argument("--torch-dir")
    parser.add_argument("--build-dir", type=Path, default=ROOT / "target" / "libtorch-reference")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--rust-binary", type=Path)
    parser.add_argument("--cpp-binary", type=Path)
    args = parser.parse_args()

    if args.threads != 1:
        raise SystemExit("the LibTorch reference arm is defined for one thread only")
    if args.rounds < 1 or args.samples < 1 or args.warmups < 0:
        raise SystemExit("invalid sampling arguments")

    suite, cases = load_plan()
    wanted_ops = {value.strip() for value in args.ops.split(",") if value.strip()}
    wanted_sizes = {int(value) for value in args.sizes.split(",") if value.strip()}
    cases = [
        case
        for case in cases
        if case["op"] in wanted_ops and case["n"] in wanted_sizes
    ]
    if not cases:
        raise SystemExit("no cases selected")

    try:
        torch = torch_dir(args.torch_dir)
        if args.skip_build:
            if args.rust_binary is None or args.cpp_binary is None:
                raise SystemExit("--skip-build requires --rust-binary and --cpp-binary")
            rust_binary, cpp_binary = args.rust_binary, args.cpp_binary
        else:
            rust_binary = build_rust(find_cargo())
            cpp_binary = build_cpp(find_cmake(), torch, args.build_dir)
        if not rust_binary.is_file() or not cpp_binary.is_file():
            raise RunError("benchmark binary is missing")

        environment = dict(os.environ)
        environment.update(
            {
                "OMP_NUM_THREADS": "1",
                "OMP_THREAD_LIMIT": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "MKL_DYNAMIC": "FALSE",
                "RAYON_NUM_THREADS": "1",
                "TORCH_NUM_THREADS": "1",
                "TENFERRO_BENCHMARK_TARGET_PROFILE": "local-libtorch-reference",
            }
        )
        library_dir = torch_library_dir()
        if library_dir is not None:
            previous = environment.get("LD_LIBRARY_PATH")
            environment["LD_LIBRARY_PATH"] = (
                str(library_dir) + (":" + previous if previous else "")
            )

        host = host_metadata()
        warm_cpu(args.cpu, args.cpu_warmup_seconds)
        records = collect(
            cases,
            rust_binary,
            cpp_binary,
            environment,
            cpu=args.cpu,
            rounds=args.rounds,
            warmups=args.warmups,
            samples=args.samples,
            target_ns=int(args.target_ms * 1_000_000),
        )
        rows = aggregate(records)
        ratio = ratio_rows(rows)

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = (
            args.output_dir
            if args.output_dir is not None
            else ROOT / "data" / "results" / "libtorch-cpp-reference" / timestamp
        )
        metadata = {
            "suite_id": SUITE_ID,
            "timestamp": timestamp,
            "host": host["hostname"],
            "cpu": args.cpu,
            "threads": 1,
            "regime": "latency",
            "governor": host["scaling_governors"],
            "boost": host["boost"],
            "tenferro_commit": subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT / "extern" / "tenferro-rs",
                check=True,
                text=True,
                capture_output=True,
            ).stdout.strip(),
            "benchmark_commit": subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT,
                check=True,
                text=True,
                capture_output=True,
            ).stdout.strip(),
            "torch_version": str(__import__("torch").__version__),
            "torch_dir": str(torch),
            "rust_binary": str(rust_binary),
            "cpp_binary": str(cpp_binary),
            "warmups": args.warmups,
            "samples_per_process": args.samples,
            "target_ms": args.target_ms,
            "rounds": args.rounds,
            "ops": sorted(wanted_ops),
            "sizes": sorted(wanted_sizes),
            "suite_title": suite["title"],
            "note": "same-host ratio only; no cross-host comparison and no gate",
        }
        write_outputs(run_dir, records, rows, ratio, metadata, host)
        print(render_report(ratio, host, metadata, run_dir))
        print(f"\nraw run: {run_dir}")
        return 0
    except (RunError, OSError, subprocess.CalledProcessError) as error:
        print(f"benchmark_libtorch_reference: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
