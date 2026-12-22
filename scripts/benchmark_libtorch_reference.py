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
comparison, and no row blocks. Two rows (``dot_general_into`` n=4 and ``add``
n=4) name the tenferro-rs#2769 acceptance targets as **report-only** rows: they
are printed with their distance to the target and never fail the run.

When the LibTorch C++ toolchain is absent the runner does not fail: it writes a
run directory whose ``omissions.json`` declares one ``skipped`` row for the
reference arm, with the reason, and exits 0. Nothing is measured or guessed.
The C++ arm is optional in the build too (``BUILD_LIBTORCH_REFERENCE_BENCHMARK``
defaults to ``OFF``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

if __package__:
    from . import report_summary
    from .benchmark_layout import latency_record_dir
else:
    import report_summary
    from benchmark_layout import latency_record_dir

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "benchmarks/cpu/libtorch_reference.yaml"
SUITE_ID = "cpu/libtorch_reference"
RETENTION_BUDGET_BYTES = 512 << 20


class RunError(RuntimeError):
    pass


class LibTorchUnavailable(RunError):
    """The reference toolchain is absent; the run is declared, not failed."""


# tenferro-rs#2769 acceptance rows. They are *report-only* until the upstream
# issue's targets are met: a ratio above the target is printed with its distance
# and does not fail the run, because a regression on this host has no baseline
# comparison until then. The threshold is published in the report and in
# ``gates.json``; nothing here is a measured value.
#
# Promotion to blocking is explicit: set ``blocking`` to True on the row and
# ``main()`` will exit non-zero when that row is above target or not measured.
# Every row is False today, so the gate remains report-only.
REPORT_ONLY_GATES = (
    {
        "case_id": "dot_general_into_f64_n4",
        "op": "dot_general_into",
        "n": 4,
        "max_ratio": 1.5,
        "blocking": False,
    },
    {
        "case_id": "add_f64_n4",
        "op": "add",
        "n": 4,
        "max_ratio": 1.5,
        "blocking": False,
    },
)
GATE_NOTE = (
    "report-only (non-blocking): the tenferro-rs#2769 target is published, not "
    "enforced; a row above it is reported with its distance and does not fail the run"
)
GATE_BLOCKING_NOTE = (
    "blocking: the tenferro-rs#2769 target is enforced; a row above it or not "
    "measured fails the run"
)
BOTH_ARMS = ("tenferro-rs", "libtorch-cpp")


def arms_for(case: dict[str, Any]) -> tuple[str, ...]:
    """The arms one case runs. A reference-only case measures allocation only."""
    return tuple(case.get("arms") or BOTH_ARMS)


def load_plan() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    suite = yaml.safe_load(SUITE.read_text())
    source = Path(suite["problems"]["source"])
    if not source.is_absolute():
        source = ROOT / source
    catalogue = {case["id"]: case for case in json.loads(source.read_text())}
    selected = [catalogue[case_id] for case_id in suite["problems"]["include"]]
    return suite, selected


LATENCY_SUITE = ROOT / "benchmarks/cpu/latency.yaml"
LATENCY_SUITE_ID = "cpu/latency"
LATENCY_ARMS = ("tenferro-rs", "libtorch-cpp")
LATENCY_DEFAULT_ROUNDS = 3
LATENCY_GATE_SOURCE = "tenferro-rs#2775"


def load_latency_plan() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The cpu/latency suite and its arm x thread instances."""
    suite = yaml.safe_load(LATENCY_SUITE.read_text())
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
        raise LibTorchUnavailable(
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


def torch_library_dir_for(torch: Path) -> Path | None:
    """The library dir of the selected distribution (not the Python wheel)."""
    if len(torch.parents) < 3:
        return None
    candidate = torch.parents[2] / "lib"
    return candidate if candidate.is_dir() else None


def torch_version(torch: Path) -> str:
    """The version of the LibTorch distribution in ``torch`` (CMake dir).

    The selected distribution is read first (``TorchConfig.cmake`` or
    ``build-version``), so an official C++ zip works without Python torch. The
    imported Python package is only a fallback when it owns the same prefix.
    """
    config = torch / "TorchConfig.cmake"
    if config.is_file():
        match = re.search(r"set\(TORCH_VERSION\s+([^)\s]+)\)", config.read_text())
        if match:
            return match.group(1).strip('"')
    if len(torch.parents) >= 3:
        build_version = torch.parents[2] / "build-version"
        if build_version.is_file():
            return build_version.read_text().strip()
    try:
        import torch as package
    except ImportError:
        return "unrecorded (torch Python package not importable)"
    prefix = Path(package.__file__).resolve().parent
    if not torch.is_relative_to(prefix):
        return "unrecorded (--torch-dir build)"
    return str(package.__version__)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_zip_for_torch_dir(torch: Path, zip_path: str | None) -> str | None:
    """Return ``zip_path`` only when ``torch`` carries a matching extraction marker."""
    if not zip_path:
        return None
    candidate = Path(zip_path)
    if not candidate.is_file():
        return None
    resolved = torch.resolve()
    if len(resolved.parents) < 4:
        return None
    marker = resolved.parents[3] / ".zip-identity"
    if not marker.is_file():
        return None
    recorded = marker.read_text(encoding="utf-8").strip()
    if not recorded:
        return None
    if recorded == _file_sha256(candidate):
        return zip_path
    st = candidate.stat()
    if recorded == f"{st.st_size}:{int(st.st_mtime)}:{zip_path}":
        return zip_path
    return None


def torch_build_info(torch: Path, zip_path: str | None = None) -> dict[str, Any]:
    """Version and build identity of the LibTorch distribution in use."""
    version = torch_version(torch)
    config = torch / "TorchConfig.cmake"
    config_text = config.read_text() if config.is_file() else ""
    build = "cpu" if ("+cpu" in version or "cpu" in str(torch).lower()
                      and "cuda" not in config_text.lower()) else "unknown"
    lib_dir = torch.parents[2] / "lib"
    if lib_dir.is_dir() and (lib_dir / "libtorch_cpu.so").exists() and not (lib_dir / "libtorch_cuda.so").exists():
        build = "cpu"
    zip_sha256 = None
    if zip_path:
        candidate = Path(zip_path)
        if candidate.is_file():
            zip_sha256 = _file_sha256(candidate)
        else:
            zip_sha256 = os.environ.get("LIBTORCH_CPU_ZIP_SHA256") or None
    info = {
        "version": version,
        "build": build,
        "torch_dir": str(torch),
        "zip": zip_path or None,
        "at_set_num_threads": None,
    }
    if zip_path:
        info["zip_name"] = Path(zip_path).name
    if zip_sha256:
        info["zip_sha256"] = zip_sha256
    return info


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


def command_prefix(cpu: int | str | None) -> list[str]:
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
            available = arms_for(case)
            arms = available if round_index % 2 == 0 else tuple(reversed(available))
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
                if arm == "tenferro-rs":
                    command = prefix + [
                        str(rust_binary),
                        "--case",
                        case["id"],
                        "--params",
                        json.dumps(case["params"], separators=(",", ":")),
                        *common,
                    ]
                else:
                    command = prefix + [
                        str(cpp_binary),
                        "--op",
                        case["libtorch_op"],
                        "--case-id",
                        case["id"],
                        "--n",
                        str(case["n"]),
                        *common,
                    ]
                document = run_one(command, environment)
                values = normalize_samples(document)
                records.append(
                    {
                        "suite_id": SUITE_ID,
                        "case_id": case["id"],
                        "backend": arm,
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
                        "validation_kind": document.get("validation_kind"),
                        "max_rel_error": document.get("max_rel_error"),
                        "calibration": document.get("calibration"),
                        "samples_ns": values,
                    }
                )
                print(f"round {round_index} {case['id']} {arm}: {statistics.median(values):.1f} ns/op")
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
                "validation_kind": group[0].get("validation_kind"),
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
        if reference is None:
            continue
        # A reference-only case (the allocation floor) has no tenferro arm, so
        # the ratio stays null rather than being borrowed from another row.
        anchor = tenferro if tenferro is not None else reference
        result.append(
            {
                "case_id": case_id,
                "op": anchor["op"],
                "libtorch_op": anchor["libtorch_op"],
                "at_op": anchor["at_op"],
                "n": anchor["n"],
                "tenferro_ns": None if tenferro is None else tenferro["median_ns"],
                "libtorch_ns": reference["median_ns"],
                "ratio": (
                    None
                    if tenferro is None
                    else tenferro["median_ns"] / reference["median_ns"]
                ),
                "validation_kind": reference.get("validation_kind"),
                "samples": (
                    reference["samples"]
                    if tenferro is None
                    else min(tenferro["samples"], reference["samples"])
                ),
            }
        )
    return sorted(result, key=lambda row: (row["op"], row["n"]))


def gate_rows(ratio: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The published targets and, when measured, each row's distance to it."""
    index = {row["case_id"]: row for row in ratio}
    result = []
    for gate in REPORT_ONLY_GATES:
        row = index.get(gate["case_id"])
        measured = None if row is None else row["ratio"]
        blocking = bool(gate.get("blocking", False))
        result.append(
            {
                "case_id": gate["case_id"],
                "op": gate["op"],
                "n": gate["n"],
                "max_ratio": gate["max_ratio"],
                "source": "tenferro-rs#2769",
                "blocking": blocking,
                "measured_ratio": measured,
                "status": (
                    "not_measured"
                    if measured is None
                    else ("met" if measured <= gate["max_ratio"] else "above_target")
                ),
                "note": GATE_NOTE if not blocking else GATE_BLOCKING_NOTE,
            }
        )
    return result


def blocking_gate_failures(gates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The blocking gates that did not meet target (above target or not measured)."""
    return [
        gate
        for gate in gates
        if gate.get("blocking", False) and gate.get("status") != "met"
    ]


def gate_run_metadata(gates: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive ``run.yaml`` gate note and lists from the dynamic ``gates`` rows."""
    report_only = [
        gate["case_id"] for gate in gates if not gate.get("blocking", False)
    ]
    blocking = [gate["case_id"] for gate in gates if gate.get("blocking", False)]
    total = len(gates)
    if total == 0:
        gate_clause = "no gates configured"
    elif not blocking:
        row_word = "row" if len(report_only) == 1 else "rows"
        gate_clause = (
            f"the only gates are {len(report_only)} report-only "
            f"tenferro-rs#2769 {row_word}"
        )
    elif not report_only:
        row_word = "row" if len(blocking) == 1 else "rows"
        gate_clause = (
            f"the only gates are {len(blocking)} blocking "
            f"tenferro-rs#2769 {row_word}"
        )
    else:
        gate_clause = (
            f"the only gates are {total} tenferro-rs#2769 rows "
            f"({len(blocking)} blocking, {len(report_only)} report-only)"
        )
    return {
        "note": f"same-host ratio only; no cross-host comparison; {gate_clause}",
        "report_only_gates": report_only,
        "blocking_gates": blocking,
    }


def render_report(
    ratio: list[dict[str, Any]],
    gates: list[dict[str, Any]],
    host: dict[str, Any],
    metadata: dict[str, Any],
    run_dir: Path,
) -> str:
    def tenferro_text(row: dict[str, Any]) -> str:
        value = row["tenferro_ns"]
        return "— (no tenferro arm)" if value is None else f"{value:.1f}"

    def ratio_text(row: dict[str, Any]) -> str:
        value = row["ratio"]
        return "—" if value is None else f"{value:.2f}×"

    pin = (
        "no `taskset` pin (`--cpu` not given)"
        if metadata["cpu"] is None
        else f"pinned with `taskset -c {metadata['cpu']}`"
    )
    blocking = any(gate.get("blocking", False) for gate in gates)
    gate_heading = "## tenferro-rs#2769 acceptance rows" + (
        "" if blocking else " (report-only)"
    )
    gate_intro = (
        f"**{GATE_BLOCKING_NOTE}.**" if blocking else f"**{GATE_NOTE}.**"
    ) + " `max_ratio` is tenferro-rs ns/op divided by LibTorch C++ ns/op."
    gate_count = len(gates)
    if gate_count == 0:
        gate_summary = "No rows name a threshold."
    elif gate_count == 1:
        gate_summary = (
            "This 1 row is the only one that names a threshold; a blocking row above "
            "target or not measured fails the run."
            if blocking
            else "This 1 row is the only one that names a threshold. It does not fail "
            "the run and no other row has a gate."
        )
    else:
        gate_summary = (
            f"These {gate_count} rows are the only ones that name a threshold; a "
            "blocking row above target or not measured fails the run."
            if blocking
            else f"These {gate_count} rows are the only ones that name a threshold. "
            "They do not fail the run and no other row has a gate."
        )

    lines = [
        "# CPU latency: tenferro-rs vs LibTorch C++ reference",
        "",
        f"- Suite: `{SUITE_ID}`",
        f"- Host: `{host['hostname']}` — {host['cpu_model']}",
        f"- Threads: 1 (both arms); {pin}",
        f"- Governor: `{', '.join(host['scaling_governors']) or 'unrecorded'}` "
        f"(`{', '.join(host['scaling_drivers']) or 'unknown'}`); "
        f"boost: **{host['boost']}** (recorded, not changed)",
        f"- tenferro-rs: `{metadata['tenferro_commit']}`",
        f"- LibTorch: `{metadata['torch_version']}`",
        f"- Raw run: `{report_summary.repo_relative(run_dir)}`",
        "",
        "Each arm is one process per case. Inputs and validation are outside the clock; "
        "the timed batches retain every allocating result until the clock stops and reuse "
        "the caller-owned output for `_into`. The statistic is the median of all normalized "
        "batch samples over the balanced rounds, not a per-call timer. **Ratios are only "
        "meaningful within this host and run.** The headline table below is the n = 4 grid "
        "(the tenferro-rs#2769 comparison size); the size sweep after it is complete.",
        "",
        "| operation | n | tenferro-rs ns/op | LibTorch C++ ns/op | tenferro / LibTorch | samples/arm | LibTorch validation |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in ratio:
        if row["n"] != 4:
            continue
        lines.append(
            f"| `{row['op']}` vs `at::{row['at_op']}` | {row['n']} | "
            f"{tenferro_text(row)} | "
            f"{row['libtorch_ns']:.1f} | "
            f"{ratio_text(row)} | {row['samples']} | {row.get('validation_kind') or '—'} |"
        )
    lines += [
        "",
        "A ratio above 1 means tenferro-rs is slower than the LibTorch C++ call on this host. "
        "The `add` row compares allocating calls (`Tensor::add` vs `at::add`); `dot_general_into` "
        "compares caller-owned outputs (`dot_general_read_into` vs `at::mm_out`). The "
        "`empty_alloc` row has no tenferro arm: it prices LibTorch's `at::empty` allocation "
        "floor and its ratio is left blank rather than borrowed from another row. Its "
        "`validation_kind` is `metadata` (shape, size and dtype), not a numerical check; "
        "every other LibTorch row is `numerical`. The `reduce_sum_axis` and "
        "`transpose_contiguous` rows read the same flat f64 values as their partners, but "
        "tenferro-rs is column-major and ATen is row-major, so the two arms touch different "
        "axes; each arm is checked against its own reference loop.",
        "",
        gate_heading,
        "",
        gate_intro,
        "",
        "| case | max ratio | measured ratio | status |",
        "|---|---:|---:|---|",
    ]
    for gate in gates:
        measured = gate["measured_ratio"]
        lines.append(
            f"| `{gate['case_id']}` | {gate['max_ratio']:.2f}× | "
            f"{'— (not measured)' if measured is None else f'{measured:.2f}×'} | "
            f"`{gate['status']}` |"
        )
    lines += [
        "",
        gate_summary,
        "",
        "## Size sweep",
        "",
        "| operation | n | tenferro-rs ns/op | LibTorch C++ ns/op | tenferro / LibTorch | LibTorch validation |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in ratio:
        lines.append(
            f"| `{row['op']}` vs `at::{row['at_op']}` | {row['n']} | "
            f"{tenferro_text(row)} | {row['libtorch_ns']:.1f} | {ratio_text(row)} | "
            f"{row.get('validation_kind') or '—'} |"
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
    gates: list[dict[str, Any]],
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
    (run_dir / "gates.json").write_text(json.dumps(gates, indent=2) + "\n")
    (run_dir / "report.md").write_text(render_report(ratio, gates, host, run_metadata, run_dir))


def write_omission(
    run_dir: Path,
    cases: list[dict[str, Any]],
    reason: str,
    host: dict[str, Any],
) -> dict[str, Any]:
    """Declare the missing reference arm as one ``skipped`` row and exit.

    ``status``/``reason`` follow the repository convention for an unavailable
    runtime (``scripts/case_status.py``, ``docs/results.md``): the row is
    neutral, carries a non-empty reason and is never counted as coverage.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    timestamp = run_dir.name
    omission = {
        "suite_id": SUITE_ID,
        "timestamp": timestamp,
        "backend": "libtorch-cpp",
        "status": "skipped",
        "reason": reason,
        "declared": True,
        "counts_as_coverage": False,
        "cases": [case["id"] for case in cases],
        "documented_in": "docs/libtorch-reference-arm.md",
        "build_is_optional": (
            "cpp/CMakeLists.txt keeps BUILD_LIBTORCH_REFERENCE_BENCHMARK OFF by "
            f"default; {TORCH_DIR_ENV} or --torch-dir selects a Torch install"
        ),
        "host": host,
        "note": "no sample is recorded and no ratio is estimated for the missing arm",
    }
    (run_dir / "omissions.json").write_text(json.dumps(omission, indent=2) + "\n")
    (run_dir / "host.yaml").write_text(yaml.safe_dump(host, sort_keys=False))
    (run_dir / "report.md").write_text(
        "\n".join(
            [
                "# CPU latency: tenferro-rs vs LibTorch C++ reference",
                "",
                f"- Suite: `{SUITE_ID}`",
                "- Status: the reference arm was **not measured on this run**.",
                f"- Declared omission: `skipped` — {reason}",
                "- No sample is recorded and no ratio is estimated for the missing arm.",
                f"- Cases left unmeasured: {', '.join(case['id'] for case in cases)}",
                "",
            ]
        )
    )
    return omission



# ---------------------------------------------------------------------------
# cpu/latency: fixed eager per-op overhead case (tenferro-benchmark#614)
# ---------------------------------------------------------------------------


def latency_environment(base: dict[str, str], threads: int) -> dict[str, str]:
    environment = dict(base)
    for key in (
        "OMP_NUM_THREADS",
        "OMP_THREAD_LIMIT",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "TORCH_NUM_THREADS",
    ):
        environment[key] = str(threads)
    environment["MKL_DYNAMIC"] = "FALSE"
    return environment


def format_cpu_list(cpus: list[int]) -> str:
    """Format a sorted CPU list in Linux Cpus_allowed_list range notation."""
    ordered = sorted({int(cpu) for cpu in cpus})
    if not ordered:
        return ""
    ranges: list[str] = []
    start = prev = ordered[0]
    for cpu in ordered[1:]:
        if cpu == prev + 1:
            prev = cpu
        else:
            ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = cpu
    ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ",".join(ranges)


def expand_cpu_list(spec: str) -> list[int]:
    """Parse a Linux Cpus_allowed_list string (e.g. '0', '0-7', '0,2,4-5')."""
    if not isinstance(spec, str) or not spec.strip():
        raise RunError(f"empty Cpus_allowed_list: {spec!r}")
    cpus: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            raise RunError(f"invalid Cpus_allowed_list {spec!r}")
        if "-" in token:
            lo_str, sep, hi_str = token.partition("-")
            if not sep or "-" in hi_str or not lo_str.isdigit() or not hi_str.isdigit():
                raise RunError(f"invalid Cpus_allowed_list range {token!r} in {spec!r}")
            lo, hi = int(lo_str), int(hi_str)
            if hi < lo:
                raise RunError(f"reversed Cpus_allowed_list range {token!r} in {spec!r}")
            cpus.update(range(lo, hi + 1))
        else:
            if not token.isdigit():
                raise RunError(f"invalid CPU index {token!r} in Cpus_allowed_list {spec!r}")
            cpus.add(int(token))
    if not cpus:
        raise RunError(f"empty Cpus_allowed_list: {spec!r}")
    return sorted(cpus)


def verify_subprocess_cpus_allowed(
    document: dict[str, Any],
    expected_cpu_set: list[int],
    threads: int,
    *,
    case_id: str,
    backend: str,
) -> str | None:
    """Verify the measured subprocess's actual Cpus_allowed_list matches declared threads."""
    raw = document.get("cpus_allowed_list")
    if Path("/proc/self/status").is_file():
        if not isinstance(raw, str) or not raw.strip():
            raise RunError(
                f"measured subprocess did not report Cpus_allowed_list for {case_id} ({backend})"
            )
        actual = expand_cpu_list(raw)
        expected = sorted(int(cpu) for cpu in expected_cpu_set)
        if actual != expected or len(actual) != threads:
            raise RunError(
                f"subprocess Cpus_allowed_list mismatch for {case_id} ({backend}): "
                f"declared cpu_set={expected} (threads={threads}), "
                f"actual Cpus_allowed_list={raw.strip()!r} ({actual})"
            )
        return raw.strip()
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def latency_cpus(threads: int, cpu: int | None) -> tuple[list[int], list[int]]:
    allowed = sorted(os.sched_getaffinity(0))
    domains: dict[str, dict[str, int]] = {}
    for core in allowed:
        path = Path(f"/sys/devices/system/cpu/cpu{core}")
        domain = (path / "cache/index3/shared_cpu_list").read_text().strip()
        siblings = (path / "topology/thread_siblings_list").read_text().strip()
        cores = domains.setdefault(domain, {})
        if core == cpu or siblings not in cores:
            cores[siblings] = core
    for domain, cores in domains.items():
        candidates = sorted(cores.values(), key=lambda core: (core != cpu, core))
        observer = sorted({core for other, group in domains.items() if other != domain for core in group.values()})
        if observer and 0 < threads <= len(candidates) and (cpu is None or cpu in candidates):
            return candidates[:threads], observer
    raise RunError(f"need {threads} distinct allowed cores in one L3 domain and an observer outside it (anchor={cpu})")


def observed_cpu_mhz(cpus: list[int]) -> dict[int, float]:
    readings = {}
    for block in Path("/proc/cpuinfo").read_text().split("\n\n"):
        fields = dict((k.strip(), v.strip()) for k, sep, v in
                      (line.partition(":") for line in block.splitlines()) if sep)
        if "processor" in fields and "cpu MHz" in fields:
            processor = int(fields["processor"])
            readings[processor] = float(fields["cpu MHz"])
    if missing := [cpu for cpu in cpus if not readings.get(cpu, 0) > 0]:
        raise RunError(f"missing observed /proc/cpuinfo MHz for CPUs {missing}")
    return {cpu: readings[cpu] for cpu in cpus}


def _mhz_stats(values: list[float]) -> dict[str, Any] | None:
    if not values:
        return None
    return {
        "samples": len(values),
        "min_mhz": min(values),
        "median_mhz": float(statistics.median(values)),
        "max_mhz": max(values),
    }


def summarize_observed_cpu_mhz(
    records: list[dict[str, Any]],
    *,
    case_id: str | None = None,
    backend: str | None = None,
    threads: int | None = None,
    frequency_rule: dict[str, int] | None = None,
) -> dict[str, Any] | None:
    """Summarize raw ``observed_cpu_mhz_after`` readings for selected records."""
    matched: list[tuple[dict[str, Any], dict[Any, Any]]] = []
    for record in records:
        if case_id is not None and str(record.get("case_id")) != case_id:
            continue
        if backend is not None and str(record.get("backend")) != backend:
            continue
        if threads is not None and int(record.get("threads") or 0) != threads:
            continue
        readings = record.get("observed_cpu_mhz_after")
        if isinstance(readings, dict) and readings:
            matched.append((record, readings))
    if not matched:
        return None
    measured_cpus: set[int] = set()
    observer_cpus: set[int] = set()
    for record, _ in matched:
        for key, target in (("cpu_set", measured_cpus), ("observer_cpu_set", observer_cpus)):
            for cpu in record.get(key) or []:
                try:
                    target.add(int(cpu))
                except (TypeError, ValueError):
                    continue
    measured: list[float] = []
    observer: list[float] = []
    all_values: list[float] = []
    for _, readings in matched:
        for cpu_raw, value_raw in readings.items():
            try:
                cpu = int(cpu_raw)
                value = float(value_raw)
            except (TypeError, ValueError):
                continue
            all_values.append(value)
            if measured_cpus and cpu in measured_cpus:
                measured.append(value)
            elif observer_cpus and cpu in observer_cpus:
                observer.append(value)
            elif not measured_cpus and not observer_cpus:
                measured.append(value)
    return {
        "records": len(matched),
        "cpu_set": sorted(measured_cpus),
        "observer_cpu_set": sorted(observer_cpus),
        "measured_mhz": _mhz_stats(measured),
        "observer_mhz": _mhz_stats(observer),
        "all_mhz": _mhz_stats(all_values),
        **(_active_frequency_check(measured, frequency_rule) if frequency_rule else {}),
    }


def _active_frequency_check(measured: list[float], rule: dict[str, int]) -> dict[str, Any]:
    active = [value for value in measured if value * 1000 != rule["scaling_min_khz"]]
    return {
        "active_frequency_check": {
            **rule,
            "basis": "Post-subprocess measured CPUs only; exact scaling_min_freq matches are treated as idle inspection readings and excluded, not failures.",
            "excluded_idle_readings": len(measured) - len(active),
            "active_mhz": _mhz_stats(active),
            "status": ("inconclusive" if not active else
                       "pass" if min(active) * 1000 >= rule["threshold_khz"] else "fail"),
        },
    }


def observed_cpu_mhz_by_threads(
    records: list[dict[str, Any]], threads_list: list[int]
) -> dict[str, dict[str, Any]]:
    """Per-thread summary of the recorded observed MHz readings."""
    summary: dict[str, dict[str, Any]] = {}
    for threads in sorted(set(int(value) for value in threads_list)):
        entry = summarize_observed_cpu_mhz(records, threads=threads)
        if entry is not None:
            summary[str(threads)] = entry
    return summary


def collect_latency(
    cases: list[dict[str, Any]],
    rust_binary: Path,
    cpp_binary: Path,
    environment: dict[str, str],
    *,
    cpu: int | None,
    threads_list: list[int],
    rounds: int,
    warmups: int,
    samples: int,
    target_ns: int,
) -> list[dict[str, Any]]:
    """Run both backends alternating inside one job, >=3 repeats per arm."""
    records: list[dict[str, Any]] = []
    allocated = sorted(os.sched_getaffinity(0))
    for threads in threads_list:
        cpu_set, observer_cpus = latency_cpus(threads, cpu)
        prefix = command_prefix(",".join(map(str, cpu_set)))
        env = latency_environment(environment, threads)
        for round_index in range(rounds):
            ordered = cases if round_index % 2 == 0 else list(reversed(cases))
            arms = LATENCY_ARMS if round_index % 2 == 0 else tuple(reversed(LATENCY_ARMS))
            for case in ordered:
                if int(case["threads"]) != threads:
                    continue
                n_values = list(case["n_values"])
                if round_index % 2 == 1:
                    n_values.reverse()
                for n in n_values:
                    for arm in arms:
                        common = [
                            "--threads",
                            str(threads),
                            "--warmups",
                            str(warmups),
                            "--samples",
                            str(samples),
                            "--target-ns",
                            str(target_ns),
                        ]
                        if arm == "tenferro-rs":
                            params = dict(case["params"])
                            params["n"] = n
                            command = prefix + [
                                str(rust_binary),
                                "--case",
                                f"{case['id']}_n{n}",
                                "--params",
                                json.dumps(params, separators=(",", ":")),
                                *common,
                            ]
                        else:
                            command = prefix + [
                                str(cpp_binary),
                                "--op",
                                "exp_chain",
                                "--arm",
                                case["arm"],
                                "--case-id",
                                f"{case['id']}_n{n}",
                                "--n",
                                str(n),
                                *common,
                            ]
                        # taskset gives the child its measured mask within the Slurm cpuset.
                        os.sched_setaffinity(0, observer_cpus)
                        try:
                            if os.sched_getaffinity(0) != set(observer_cpus):
                                raise RunError("observer CPU affinity did not take effect")
                            document = run_one(command, env)
                            mhz_after = observed_cpu_mhz(allocated)
                        finally:
                            os.sched_setaffinity(0, allocated)
                        cpus_allowed_list = verify_subprocess_cpus_allowed(
                            document,
                            cpu_set,
                            threads,
                            case_id=case["id"],
                            backend=arm,
                        )
                        values = normalize_samples(document)
                        records.append(
                            {
                                "suite_id": LATENCY_SUITE_ID,
                                "case_id": case["id"],
                                "arm": case["arm"],
                                "backend": arm,
                                "op": "exp_chain",
                                "dtype": "f32",
                                "shape": [2, 2],
                                "threads": threads,
                                "threads_requested": threads,
                                "threads_actual": document.get("threads_actual"),
                                "backend_thread_budget": document.get(
                                    "backend_thread_budget", document.get("threads_actual")
                                ),
                                "declared_cpus_allowed_list": format_cpu_list(cpu_set),
                                "cpus_allowed_list": cpus_allowed_list,
                                "n": int(n),
                                "round": round_index,
                                "regime": "latency",
                                "command": command,
                                "cpu_set": cpu_set,
                                "observer_cpu_set": observer_cpus,
                                "observed_cpu_mhz_after": mhz_after,
                                "correctness_status": document["correctness_status"],
                                "validation_kind": document.get("validation_kind"),
                                "max_rel_error": document.get("max_rel_error"),
                                "calibration": document.get("calibration"),
                                "samples_ns": values,
                            }
                        )
                        per_call = statistics.median(values)
                        print(
                            f"t={threads} round {round_index} N={n} {case['id']} {arm}: "
                            f"{per_call:.1f} ns/chain"
                        )
    return records


def _row_provenance(
    metadata: dict[str, Any] | None = None,
    host: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Per-row provenance fields (full SHAs, host, nproc, libtorch archive)."""
    meta = metadata or {}
    host_info = host or {}
    libtorch = meta.get("libtorch") if isinstance(meta.get("libtorch"), dict) else {}
    collection = meta.get("collection") if isinstance(meta.get("collection"), dict) else {}
    out: dict[str, Any] = {}
    tenferro_commit = (
        meta.get("tenferro_commit")
        or (meta.get("tenferro_rs") or {}).get("commit")
        or collection.get("tenferro_pin")
    )
    if tenferro_commit:
        out["tenferro_commit"] = str(tenferro_commit)
    harness_commit = (
        meta.get("benchmark_commit")
        or collection.get("benchmark_commit")
        or (meta.get("environment") or {}).get("benchmark_commit")
    )
    if harness_commit:
        out["harness_commit"] = str(harness_commit)
    hostname = host_info.get("hostname") or meta.get("host") or (meta.get("environment") or {}).get("hostname")
    if hostname:
        out["host"] = str(hostname)
    nproc = host_info.get("logical_cpus")
    if nproc is not None:
        out["nproc"] = int(nproc)
    if libtorch.get("version"):
        out["libtorch_version"] = str(libtorch["version"])
    if libtorch.get("zip_name"):
        out["libtorch_archive_name"] = str(libtorch["zip_name"])
    if libtorch.get("zip_sha256"):
        out["libtorch_archive_sha256"] = str(libtorch["zip_sha256"])
    return out


def latency_slopes(
    records: list[dict[str, Any]],
    cases: list[dict[str, Any]],
    *,
    metadata: dict[str, Any] | None = None,
    host: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Per-op slope (N=10 -> N=100) and its spread for each arm x thread."""
    catalogue = {case["id"]: case for case in cases}
    process_medians: dict[tuple[str, str, int, int, int], float] = {}
    for record in records:
        values = record.get("samples_ns") or []
        if not values:
            raise RunError(f"latency record has no samples: {record.get('case_id')}")
        key = (
            str(record["case_id"]),
            str(record["backend"]),
            int(record["threads"]),
            int(record["round"]),
            int(record["n"]),
        )
        process_medians[key] = statistics.median(float(v) for v in values)

    grouped: dict[tuple[str, str, int, int], dict[int, float]] = {}
    by_n: dict[tuple[str, str, int, int], list[float]] = {}
    for (case_id, backend, threads, round_index, n), median in process_medians.items():
        grouped.setdefault((case_id, backend, threads, round_index), {})[n] = median
        by_n.setdefault((case_id, backend, threads, n), []).append(median)

    slopes: dict[tuple[str, str, int], list[tuple[int, float]]] = {}
    for (case_id, backend, threads, round_index), medians in grouped.items():
        if len(medians) < 2:
            continue
        ns = sorted(medians)
        low, high = ns[0], ns[-1]
        if high == low:
            continue
        slope = (medians[high] - medians[low]) / float(high - low)
        slopes.setdefault((case_id, backend, threads), []).append((round_index, slope))

    rows: list[dict[str, Any]] = []
    for (case_id, backend, threads), entries in sorted(slopes.items()):
        entries.sort()
        values = [slope for _, slope in entries]
        med = statistics.median(values)
        measurable = med > 0
        q = (
            statistics.quantiles(values, n=4, method="inclusive")
            if len(values) > 1
            else [med, med, med]
        )
        case = catalogue.get(case_id, {})
        n_values = sorted(int(n) for n in case.get("n_values") or [])
        medians_by_n = {
            str(n): statistics.median(by_n[(case_id, backend, threads, n)])
            for n in n_values
            if (case_id, backend, threads, n) in by_n
        }
        validation = next(
            (
                record.get("validation_kind")
                for record in records
                if record["case_id"] == case_id and record["backend"] == backend
            ),
            None,
        )
        declared_cpus_values = sorted(
            {
                str(record["declared_cpus_allowed_list"]).strip()
                if record.get("declared_cpus_allowed_list")
                else format_cpu_list(record.get("cpu_set") or [])
                for record in records
                if record["case_id"] == case_id
                and record["backend"] == backend
                and (record.get("declared_cpus_allowed_list") or record.get("cpu_set"))
            }
        )
        declared_cpus_allowed = (
            declared_cpus_values[0]
            if len(declared_cpus_values) == 1
            else (",".join(declared_cpus_values) if declared_cpus_values else None)
        )
        cpus_allowed_values = sorted(
            {
                str(record["cpus_allowed_list"]).strip()
                for record in records
                if record["case_id"] == case_id
                and record["backend"] == backend
                and record.get("cpus_allowed_list")
            }
        )
        cpus_allowed = (
            cpus_allowed_values[0]
            if len(cpus_allowed_values) == 1
            else (",".join(cpus_allowed_values) if cpus_allowed_values else None)
        )
        provenance = _row_provenance(metadata, host)
        rows.append(
            {
                **provenance,
                "suite_id": LATENCY_SUITE_ID,
                "case_id": case_id,
                "arm": case.get("arm"),
                "label": case.get("label"),
                "threads": threads,
                "backend": backend,
                "dtype": "f32",
                "shape": [2, 2],
                "n_values": n_values,
                "rounds": len(values),
                "per_op_ns": med if measurable else None,
                "per_op_us": med / 1000.0 if measurable else None,
                "iqr_ns": (q[2] - q[0]) if measurable else None,
                "iqr_us": (q[2] - q[0]) / 1000.0 if measurable else None,
                "measurement_status": "ok" if measurable else "unmeasurable_nonpositive_slope",
                "slopes_ns_per_op": values,
                "median_ns_by_n": medians_by_n,
                "validation_kind": validation,
                "declared_cpus_allowed_list": declared_cpus_allowed,
                "cpus_allowed_list": cpus_allowed,
                "observed_cpu_mhz_after": summarize_observed_cpu_mhz(
                    records, case_id=case_id, backend=backend, threads=threads
                ),
            }
        )
    return rows


def latency_ratio_rows(
    rows: list[dict[str, Any]],
    cases: list[dict[str, Any]],
    *,
    metadata: dict[str, Any] | None = None,
    host: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    index = {(row["case_id"], row["backend"]): row for row in rows}
    provenance = _row_provenance(metadata, host)
    result = []
    for case in cases:
        case_id = case["id"]
        tenferro = index.get((case_id, "tenferro-rs"))
        reference = index.get((case_id, "libtorch-cpp"))
        if tenferro is None and reference is None:
            continue
        anchor = tenferro if tenferro is not None else reference
        tenferro_us = None if tenferro is None else tenferro["per_op_us"]
        libtorch_us = None if reference is None else reference["per_op_us"]
        tf_decl = None if tenferro is None else tenferro.get("declared_cpus_allowed_list")
        lt_decl = None if reference is None else reference.get("declared_cpus_allowed_list")
        if tf_decl and lt_decl:
            declared_cpus_allowed = (
                tf_decl
                if tf_decl == lt_decl
                else {"tenferro-rs": tf_decl, "libtorch-cpp": lt_decl}
            )
        else:
            declared_cpus_allowed = tf_decl or lt_decl
        tf_cpus = None if tenferro is None else tenferro.get("cpus_allowed_list")
        lt_cpus = None if reference is None else reference.get("cpus_allowed_list")
        if tf_cpus and lt_cpus:
            cpus_allowed = (
                tf_cpus
                if tf_cpus == lt_cpus
                else {"tenferro-rs": tf_cpus, "libtorch-cpp": lt_cpus}
            )
        else:
            cpus_allowed = tf_cpus or lt_cpus
        result.append(
            {
                **provenance,
                "case_id": case_id,
                "arm": case["arm"],
                "label": case.get("label"),
                "threads": int(case["threads"]),
                "n_values": sorted(int(n) for n in case["n_values"]),
                "tenferro_us": tenferro_us,
                "libtorch_us": libtorch_us,
                "tenferro_iqr_us": None if tenferro is None else tenferro["iqr_us"],
                "libtorch_iqr_us": None if reference is None else reference["iqr_us"],
                "ratio": (
                    tenferro_us / libtorch_us
                    if tenferro_us is not None and libtorch_us is not None and libtorch_us > 0
                    else None
                ),
                "rounds": min(
                    row["rounds"] for row in (tenferro, reference) if row is not None
                ),
                "validation_kind": anchor.get("validation_kind"),
                "declared_cpus_allowed_list": declared_cpus_allowed,
                "cpus_allowed_list": cpus_allowed,
                "tenferro_ns_by_n": None if tenferro is None else tenferro["median_ns_by_n"],
                "libtorch_ns_by_n": None if reference is None else reference["median_ns_by_n"],
            }
        )
    return result


def latency_gate_rows(ratio: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Report-only <=1.0 goal from tenferro-rs#2775 for every arm x thread."""
    by_case = {row["case_id"]: row for row in ratio}
    gates = []
    measurement = f"{LATENCY_GATE_SOURCE} goal <= 1.0 (report-only)"
    for case_id in sorted(by_case):
        row = by_case[case_id]
        measured = row["ratio"]
        gate: dict[str, Any] = {}
        if row.get("tenferro_commit"):
            gate["tenferro_commit"] = row["tenferro_commit"]
        gate.update(
            {
                "case_id": case_id,
                "arm": row["arm"],
                "threads": row["threads"],
                "max_ratio": 1.0,
                "source": LATENCY_GATE_SOURCE,
                "blocking": False,
                "measured_ratio": measured,
                "status": (
                    "not_measured"
                    if measured is None
                    else ("met" if measured <= 1.0 else "above_target")
                ),
                "note": measurement,
            }
        )
        gates.append(gate)
    return gates


def latency_gate_metadata(gates: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "note": (
            "same-host tenferro/libtorch ratio; report-only <=1.0 gates from "
            f"{LATENCY_GATE_SOURCE}; no row blocks"
        ),
        "report_only_gates": [gate["case_id"] for gate in gates if not gate.get("blocking")],
        "blocking_gates": [gate["case_id"] for gate in gates if gate.get("blocking")],
    }


def render_latency_report(
    ratio: list[dict[str, Any]],
    gates: list[dict[str, Any]],
    host: dict[str, Any],
    metadata: dict[str, Any],
    run_dir: Path,
    observed_cpu_mhz: dict[str, dict[str, Any]] | None = None,
) -> str:
    def value(value: float | None, suffix: str = "") -> str:
        return "—" if value is None else f"{value:.3f}{suffix}"

    backward = [row for row in ratio if row["arm"] == "backward"]
    backward_ids = {row["case_id"] for row in backward}
    ratio = [row for row in ratio if row["arm"] != "backward"]
    gates = [gate for gate in gates if gate["case_id"] not in backward_ids]

    libtorch_meta = metadata.get("libtorch") or {}
    libtorch_detail = f"(build: `{libtorch_meta.get('build', 'unrecorded')}`"
    if libtorch_meta.get("zip_name"):
        libtorch_detail += f", archive: `{libtorch_meta['zip_name']}`"
    if libtorch_meta.get("zip_sha256"):
        libtorch_detail += f", sha256: `{libtorch_meta['zip_sha256']}`"
    libtorch_detail += ")"

    harness_commit = (
        metadata.get("benchmark_commit")
        or (metadata.get("collection") or {}).get("benchmark_commit")
    )
    nproc = host.get("logical_cpus")
    host_detail = f"`{host.get('hostname')}` — {host.get('cpu_model')}"
    if nproc is not None:
        host_detail += f" (`nproc={nproc}`)"

    default_rev = str(metadata.get("tenferro_commit") or "unrecorded")

    def row_rev(item: dict[str, Any]) -> str:
        return str(item.get("tenferro_commit") or default_rev)

    lines = [
        "# CPU latency: eager per-op overhead, f32 [2,2] exp vs LibTorch C++",
        "",
        f"- Suite: `{LATENCY_SUITE_ID}`",
        f"- Host: {host_detail}",
        f"- Threads: {metadata.get('threads')} (`at::set_num_threads`, tenferro thread budget recorded per run)",
        f"- Governor: `{', '.join(host.get('scaling_governors') or []) or 'unrecorded'}`; "
        f"boost: **{host.get('boost')}** (recorded, not changed)",
        f"- tenferro-rs: `{metadata.get('tenferro_commit')}`",
        *(
            [f"- Harness (`tenferro-benchmark`): `{harness_commit}`"]
            if harness_commit
            else []
        ),
        f"- LibTorch: `{metadata.get('torch_version')}` {libtorch_detail}",
        f"- Raw run: `{report_summary.repo_relative(run_dir)}`",
        "",
        "Fixed case from `tenferro-rs#2775/#2874/#3082`. Each sample is a chain of N forward `exp` "
        "calls on f32 `[2,2]`. `forward_direct_vs_inference` and `forward_eager_untracked` are "
        "forward-only (no backward pass exists); `forward_eager_tracked` measures tracked forward "
        "only, `forward_backward_eager_tracked` times the tracked chain, scalar sum and backward "
        "in one interval, and `backward` is the separate backward-only breakdown (10 ratio rows "
        "across threads 1 and 8). Per-op µs is the slope between N = 10 and N = 100. Inputs, "
        "engines, thread pools and eager runtimes stay outside the timer, as does graph "
        "construction for the backward-only diagnostic. Backends alternate "
        f"inside the job for {metadata.get('rounds', LATENCY_DEFAULT_ROUNDS)} rounds. "
        "Ratios are same-host only. N-exp f32 values overflow; validation checks one exp (and "
        "the one-op grad) on the fixed input.",
        "",
        "The LibTorch inference-mode op call includes ATen dispatch and allocation; its ratio is end-to-end.",
        "",
        "| tenferro-rs rev | arm | threads | tenferro µs/op | LibTorch C++ µs/op | tenferro / LibTorch | rounds |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in ratio:
        lines.append(
            f"| `{row_rev(row)}` | `{row['arm']}` | {row['threads']} | {value(row['tenferro_us'])} | "
            f"{value(row['libtorch_us'])} | {value(row['ratio'], '×')} | {row['rounds']} |"
        )
    for row in backward:
        lines += [
            "",
            f"`{row_rev(row)}` — Backward breakdown (not an arm), {row['threads']}T: "
            f"tenferro {value(row['tenferro_us'])} µs/op, "
            f"LibTorch C++ {value(row['libtorch_us'])} µs/op, "
            f"tenferro / LibTorch {value(row['ratio'], '×')}. "
            "This backward-only slope is diagnostic and is not added to any arm.",
        ]
    cpus_by_thread: dict[int, set[str]] = {}
    for row in (*ratio, *backward):
        allowed = row.get("cpus_allowed_list")
        if isinstance(allowed, str) and allowed.strip():
            cpus_by_thread.setdefault(int(row["threads"]), set()).add(allowed.strip())
        elif isinstance(allowed, dict):
            for val in allowed.values():
                if isinstance(val, str) and val.strip():
                    cpus_by_thread.setdefault(int(row["threads"]), set()).add(val.strip())
    if cpus_by_thread:
        summary_parts = [
            f"{t}T=`{','.join(sorted(vals))}`"
            for t, vals in sorted(cpus_by_thread.items())
        ]
        lines += [
            "",
            f"Verified subprocess `Cpus_allowed_list` (from `/proc/<pid>/status` before timing): {', '.join(summary_parts)}.",
        ]
    lines += [
        "",
        "## Report-only ratio gates",
        "",
        f"The `{LATENCY_GATE_SOURCE}` goal is `tenferro / LibTorch <= 1.0`. "
        "These rows are report-only and never fail the run.",
        "",
        "| tenferro-rs rev | case | max ratio | measured ratio | status |",
        "|---|---|---:|---:|---|",
    ]
    for gate in gates:
        measured = gate["measured_ratio"]
        lines.append(
            f"| `{row_rev(gate)}` | `{gate['case_id']}` | {gate['max_ratio']:.2f}× | "
            f"{'—' if measured is None else f'{measured:.2f}×'} | `{gate['status']}` |"
        )
    if observed_cpu_mhz:
        def triple(stats: dict[str, Any] | None) -> str:
            if not stats:
                return "—"
            return (
                f"{stats['min_mhz']:.1f} / {stats['median_mhz']:.1f} / "
                f"{stats['max_mhz']:.1f}"
            )

        lines += [
            "",
            "## Observed CPU MHz after subprocess",
            "",
            "`/proc/cpuinfo` `cpu MHz` read after each subprocess for all allocated CPUs "
            "(recorded, not during timing).",
            "",
            "| threads | records | measured CPUs | measured min / median / max MHz | observer min / median / max MHz |",
            "|---:|---:|---|---|---|",
        ]
        for thread, summary in sorted(observed_cpu_mhz.items(), key=lambda item: int(item[0])):
            lines.append(
                f"| {thread} | {summary.get('records', 0)} | "
                f"`{summary.get('cpu_set') or []}` | "
                f"{triple(summary.get('measured_mhz'))} | "
                f"{triple(summary.get('observer_mhz'))} |"
            )
        checks = [(thread, summary["active_frequency_check"])
                  for thread, summary in observed_cpu_mhz.items()
                  if "active_frequency_check" in summary]
        if checks:
            rule = checks[0][1]
            lines += [
                "",
                f"Offline active-only check: threshold **{rule['threshold_khz']:,} kHz**. "
                f"Exact {rule['scaling_min_khz']:,} kHz (`scaling_min_freq`) readings in the "
                "raw thread and backend rows are treated as idle inspection samples, not failures. "
                "The count can vary per subprocess. This is a post-exit inference, not an in-timer clock measurement.",
                "",
                "| threads | active readings | excluded idle readings | active min / median / max MHz | status |",
                "|---:|---:|---:|---|---|",
            ]
            for thread, check in checks:
                stats = check['active_mhz']
                lines.append(
                    f"| {thread} | {(stats or {}).get('samples', 0)} | {check['excluded_idle_readings']} | "
                    f"{triple(stats)} | {check['status']} |"
                )
    lines += [
        "",
        "## Per-N medians (ns per chain)",
        "",
        "| tenferro-rs rev | arm | threads | backend | N=10 | N=100 |",
        "|---|---|---:|---|---:|---:|",
    ]
    for row in ratio:
        for backend, key in (
            ("tenferro-rs", "tenferro_ns_by_n"),
            ("libtorch-cpp", "libtorch_ns_by_n"),
        ):
            by_n = row.get(key) or {}
            lines.append(
                f"| `{row_rev(row)}` | `{row['arm']}` | {row['threads']} | `{backend}` | "
                f"{by_n.get('10', float('nan')):.1f} | {by_n.get('100', float('nan')):.1f} |"
            )
    lines += [
        "",
        "## Host state",
        "",
        "```yaml",
        yaml.safe_dump(host, sort_keys=False).rstrip(),
        "```",
        "",
    ]
    return "\n".join(lines)


def _build_latency_env(torch: Path, base: dict[str, str]) -> dict[str, str]:
    environment = dict(base)
    environment["TENFERRO_BENCHMARK_TARGET_PROFILE"] = environment.get(
        "BENCHMARK_TARGET_PROFILE", "local-latency"
    )
    library_dir = torch_library_dir_for(torch)
    if library_dir is not None:
        previous = environment.get("LD_LIBRARY_PATH")
        environment["LD_LIBRARY_PATH"] = str(library_dir) + (":" + previous if previous else "")
    return environment


def _latency_run_yaml(
    run_dir: Path,
    *,
    target_profile: str,
    timestamp: str,
    metadata: dict[str, Any],
    host: dict[str, Any],
) -> dict[str, Any]:
    path = run_dir / "run.yaml"
    existing = yaml.safe_load(path.read_text()) if path.is_file() else None
    if isinstance(existing, dict):
        document = existing
    else:
        git_commit = "unknown"
        for candidate in (ROOT / "extern" / "tenferro-rs",):
            if candidate.exists():
                try:
                    git_commit = subprocess.run(
                        ["git", "rev-parse", "HEAD"],
                        cwd=candidate,
                        check=True,
                        text=True,
                        capture_output=True,
                    ).stdout.strip()
                except (OSError, subprocess.SubprocessError):
                    pass
        if not re.fullmatch(r"[0-9a-fA-F]{7,40}", str(git_commit)):
            pin = ROOT / "pins" / "tenferro-rs.rev"
            git_commit = pin.read_text().strip() if pin.is_file() else "unknown"
        document = {
            "schema_version": 1,
            "target_profile": target_profile,
            "suite_id": LATENCY_SUITE_ID,
            "suite_file": "benchmarks/cpu/latency.yaml",
            "timestamp": timestamp,
            "tenferro_rs": {
                "path": "extern/tenferro-rs",
                "commit": str(git_commit),
                "dirty": None,
                "features": ["native"],
            },
            "environment": {
                "hostname": host.get("hostname"),
                "cpu": host.get("cpu_model"),
            },
            "timing_policy": {
                "version": 2,
                "scope": "operation execution",
                "setup": (
                    "inputs, engines, thread pools and eager runtimes outside timer; graph setup untimed only for the backward-only diagnostic"
                ),
                "cleanup": "returned outputs retained until after the clock stops",
                "minimum_untimed_priming_runs": 1,
                "setup_diagnostics": False,
            },
        }
    collection = dict(document.get("collection") or {})
    collection.update(metadata.get("collection") or {})
    document["collection"] = collection
    document.setdefault("target_profile", target_profile)
    document.setdefault("suite_id", LATENCY_SUITE_ID)
    document.setdefault("suite_file", "benchmarks/cpu/latency.yaml")
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return document


def main_latency(args: Any, threads_list: list[int]) -> int:
    suite, cases = load_latency_plan()
    wanted_cases = {
        value.strip() for value in (args.cases or "").split(",") if value.strip()
    }
    if wanted_cases:
        unknown = wanted_cases - {case["id"] for case in cases}
        if unknown:
            raise SystemExit(f"unknown --cases ids: {sorted(unknown)}")
        cases = [case for case in cases if case["id"] in wanted_cases]
    if args.rounds is None:
        rounds = LATENCY_DEFAULT_ROUNDS
    else:
        rounds = args.rounds
    if rounds < 3:
        raise SystemExit("cpu/latency requires at least 3 rounds per arm and backend")

    host = host_metadata()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    target_profile = os.environ.get("BENCHMARK_TARGET_PROFILE", "amd-cpu")
    try:
        run_dir = latency_record_dir(
            args.output_dir or Path.home() / "work" / "tenferro-latency" / target_profile / timestamp,
            ROOT,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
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

        environment = _build_latency_env(torch, dict(os.environ))
        host = host_metadata()
        warm_cpu(args.cpu, args.cpu_warmup_seconds)
        records = collect_latency(
            cases,
            rust_binary,
            cpp_binary,
            environment,
            cpu=args.cpu,
            threads_list=threads_list,
            rounds=rounds,
            warmups=args.warmups,
            samples=args.samples,
            target_ns=int(args.target_ms * 1_000_000),
        )
        verified_zip = _verified_zip_for_torch_dir(
            torch, os.environ.get("LIBTORCH_CPU_ZIP")
        )
        torch_identity = torch_build_info(torch, verified_zip)
        torch_identity["at_set_num_threads"] = threads_list
        tenferro_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT / "extern" / "tenferro-rs",
            check=True,
            text=True,
            capture_output=True,
        ).stdout.strip()
        benchmark_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            text=True,
            capture_output=True,
        ).stdout.strip()
        metadata = {
            "suite_id": LATENCY_SUITE_ID,
            "timestamp": timestamp,
            "host": host["hostname"],
            "cpu": args.cpu,
            "threads": threads_list,
            "tenferro_thread_budget": threads_list,
            "regime": "latency",
            "governor": host["scaling_governors"],
            "boost": host["boost"],
            "tenferro_commit": tenferro_commit,
            "benchmark_commit": benchmark_commit,
            "torch_version": torch_identity["version"],
            "torch_dir": str(torch),
            "libtorch": torch_identity,
            "rust_binary": str(rust_binary),
            "cpp_binary": str(cpp_binary),
            "warmups": args.warmups,
            "samples_per_process": args.samples,
            "target_ms": args.target_ms,
            "rounds": rounds,
            "cases": [case["id"] for case in cases],
            "suite_title": suite["title"],
            "collection": {
                "command": os.environ.get("BENCH_COMMAND", ""),
                "libtorch": torch_identity,
                "threads": threads_list,
                "tenferro_thread_budget": threads_list,
                "at_set_num_threads": threads_list,
                "rounds": rounds,
                "timing_scope": "steady_state_host_api",
                "setup_policy": (
                    "inputs, engines, thread pools and eager runtimes outside the timer; "
                    "graph setup untimed only for the backward-only diagnostic; outputs retained until after the clock"
                ),
                "tenferro_pin": tenferro_commit,
                "benchmark_commit": benchmark_commit,
            },
        }
        rows = latency_slopes(records, cases, metadata=metadata, host=host)
        ratio = latency_ratio_rows(rows, cases, metadata=metadata, host=host)
        gates = latency_gate_rows(ratio)
        metadata.update(latency_gate_metadata(gates))
        observed_mhz = observed_cpu_mhz_by_threads(records, threads_list)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "samples.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records)
        )
        (run_dir / "rows.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
        (run_dir / "ratio.json").write_text(json.dumps(ratio, indent=2) + "\n")
        (run_dir / "gates.json").write_text(json.dumps(gates, indent=2) + "\n")
        (run_dir / "host.yaml").write_text(yaml.safe_dump(host, sort_keys=False))
        _latency_run_yaml(
            run_dir,
            target_profile=target_profile,
            timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            metadata=metadata,
            host=host,
        )
        report = render_latency_report(
            ratio, gates, host, metadata, run_dir, observed_cpu_mhz=observed_mhz
        )
        (run_dir / "report.md").write_text(report)
        print(report)
        print(f"\nraw run: {run_dir}")
        return 0
    except LibTorchUnavailable as error:
        if args.require_libtorch:
            print(f"benchmark_libtorch_reference: {error}", file=sys.stderr)
            return 1
        omission = write_omission(run_dir, cases, str(error), host)
        print(f"benchmark_libtorch_reference: LibTorch C++ reference arm not built: {error}", file=sys.stderr)
        print(f"declared omission (skipped; not counted as coverage): {run_dir / 'omissions.json'}", file=sys.stderr)
        return 0
    except (RunError, OSError, subprocess.CalledProcessError) as error:
        print(f"benchmark_libtorch_reference: {error}", file=sys.stderr)
        return 1


# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="cpu/libtorch_reference", choices=["cpu/libtorch_reference", "cpu/latency"])
    parser.add_argument("--ops", default="dot_general_into,add,scale_real,reduce_sum_all,matmul_alloc,owned_add_into_sweep,exp,reduce_sum_axis,transpose_contiguous,empty_alloc")
    parser.add_argument("--sizes", default="2,4,8,16")
    parser.add_argument("--threads", default="1", help="one thread, or comma-separated thread counts for cpu/latency")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--target-ms", type=float, default=10.0)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--cases", default="", help="cpu/latency instance id filter")
    parser.add_argument("--cpu", type=int, default=None, help="pin both arms with taskset")
    parser.add_argument("--cpu-warmup-seconds", type=float, default=3.0)
    parser.add_argument("--torch-dir")
    parser.add_argument("--build-dir", type=Path, default=ROOT / "target" / "libtorch-reference")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument(
        "--require-libtorch",
        action="store_true",
        help="fail when the LibTorch C++ toolchain is absent instead of declaring an omission",
    )
    parser.add_argument("--rust-binary", type=Path)
    parser.add_argument("--cpp-binary", type=Path)
    args = parser.parse_args()

    try:
        threads_list = [int(value.strip()) for value in str(args.threads).split(",") if value.strip()]
    except ValueError:
        raise SystemExit(f"invalid --threads value: {args.threads!r}")
    if not threads_list or any(value < 1 for value in threads_list):
        raise SystemExit("invalid --threads value")
    if args.suite == "cpu/latency":
        if args.samples < 1 or args.warmups < 0:
            raise SystemExit("invalid sampling arguments")
        return main_latency(args, threads_list)
    if threads_list != [1]:
        raise SystemExit("the LibTorch reference arm is defined for one thread only")
    if args.rounds is None:
        args.rounds = 2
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

    host = host_metadata()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = (
        args.output_dir
        if args.output_dir is not None
        else ROOT / "data" / "results" / "libtorch-cpp-reference" / timestamp
    )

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
        gates = gate_rows(ratio)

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
            "torch_version": torch_version(torch),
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
            **gate_run_metadata(gates),
        }
        write_outputs(run_dir, records, rows, ratio, gates, metadata, host)
        print(render_report(ratio, gates, host, metadata, run_dir))
        print(f"\nraw run: {run_dir}")
        failures = blocking_gate_failures(gates)
        for gate in failures:
            if gate["status"] == "not_measured":
                print(
                    f"benchmark_libtorch_reference: blocking gate {gate['case_id']} was "
                    "not measured (check --ops/--sizes filters)",
                    file=sys.stderr,
                )
            elif gate["status"] == "above_target":
                print(
                    f"benchmark_libtorch_reference: blocking gate {gate['case_id']} is "
                    f"above target ({gate['measured_ratio']:.2f}x > {gate['max_ratio']:.2f}x)",
                    file=sys.stderr,
                )
            else:
                print(
                    f"benchmark_libtorch_reference: blocking gate {gate['case_id']} did "
                    f"not meet target (status={gate['status']})",
                    file=sys.stderr,
                )
        return 1 if failures else 0
    except LibTorchUnavailable as error:
        if args.require_libtorch:
            print(f"benchmark_libtorch_reference: {error}", file=sys.stderr)
            return 1
        omission = write_omission(run_dir, cases, str(error), host)
        print(
            f"benchmark_libtorch_reference: LibTorch C++ reference arm not built: {error}",
            file=sys.stderr,
        )
        print(
            "declared omission (skipped; not counted as coverage): "
            f"{run_dir / 'omissions.json'}",
            file=sys.stderr,
        )
        for case in omission["cases"]:
            print(f"  skipped {case}: {omission['reason']}")
        return 0
    except (RunError, OSError, subprocess.CalledProcessError) as error:
        print(f"benchmark_libtorch_reference: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
