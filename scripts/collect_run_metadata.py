#!/usr/bin/env python3
"""Collect benchmark run metadata into a schema-validated YAML shape."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import sys
from typing import Any, Iterable

import yaml

from campaign_toolkit import hostinfo as campaign_hostinfo

from collect_gpu_info import collect_cuda_metadata, detect_container

from benchmark_layout import safe_suite_id_parts, safe_target_profile
try:
    import layout_class
except ImportError:  # standalone temp-dir copies in shell tests
    layout_class = None

PROJECT_DIR = Path(__file__).resolve().parents[1]

ENV_KEYS = (
    "OMP_NUM_THREADS",
    "OMP_THREAD_LIMIT",
    "OMP_DYNAMIC",
    "RAYON_NUM_THREADS",
    "TENFERRO_OPT_DOT_DECOMPOSER",
    "TENFERRO_BUFFER_POOL_MAX_RETAINED_BYTES",
    "BENCHMARK_TARGET_PROFILE",
    "BENCHMARK_COMMIT",
    "BENCH_COMMAND_BUDGET_SECONDS",
    "BENCH_INCLUDE_SINGLE_CALL_DIAGNOSTICS",
    "OPENBLAS_ROOT",
    "MKLROOT",
    "OPENBLAS_NUM_THREADS",
    "MATMUL_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "MKL_NUM_THREADS",
    "MKL_DYNAMIC",
    "VECLIB_MAXIMUM_THREADS",
    "VECLIB_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "PJRT_NPROC",
    "XLA_FLAGS",
    "JULIA_NUM_THREADS",
    "CUDA_HOME",
    "CUDA_PATH",
    "TENFERRO_CUTENSOR_PATH",
    "GPU_RUNTIME_SHA256",
    "GPU_BENCH_CLOCK_RAMP_MS",
    "UV_PROJECT_ENVIRONMENT",
    "CARGO_TARGET_DIR",
    "PUBLIC_API_CANDIDATES_ONLY",
    "PUBLIC_API_FOLLOWUPS_ONLY",
    "PUBLIC_API_BENCHMARK_FILTER",
    "PUBLICATION_GATE_PROFILE",
    "BENCH_RUNS",
    "BENCH_WARMUPS",
    "USE_CUDA",
    "PINNED_PLACEMENT",
    "SLURM_JOB_ID",
    "SLURM_JOB_PARTITION",
    "SLURM_CPUS_PER_TASK",
    "SLURM_JOB_CPUS_PER_NODE",
)


class MetadataError(Exception):
    """Raised when required metadata cannot be collected."""


def parse_features(values: list[str]) -> list[str]:
    features: list[str] = []
    for value in values:
        for feature in value.split(","):
            stripped = feature.strip()
            if stripped:
                features.append(stripped)
    return features


def run_git_rev_parse(tenferro_dir: Path) -> str:
    if not tenferro_dir.exists():
        raise MetadataError(f"tenferro dir does not exist: {tenferro_dir}")
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=tenferro_dir,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise MetadataError("git is required to resolve tenferro commit") from exc
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() or exc.stdout.strip()
        suffix = f": {detail}" if detail else ""
        raise MetadataError(
            f"failed to resolve tenferro commit in {tenferro_dir}{suffix}"
        ) from exc
    commit = result.stdout.strip()
    if not commit:
        raise MetadataError(f"git rev-parse returned an empty commit in {tenferro_dir}")
    return commit


def resolve_tenferro_commit(explicit_commit: str | None, tenferro_dir: Path | None) -> str:
    if explicit_commit:
        return explicit_commit
    if tenferro_dir is None:
        raise MetadataError(
            "--tenferro-commit is required when --tenferro-dir is not provided"
        )
    return run_git_rev_parse(tenferro_dir)


def git_dirty(
    checkout_dir: Path | None,
    *,
    include_untracked: bool = True,
    exclude: tuple[str, ...] = (),
) -> bool | None:
    if checkout_dir is None or not (checkout_dir / ".git").exists():
        return None
    command = ["git", "status", "--porcelain"]
    if not include_untracked:
        command.append("--untracked-files=no")
    if exclude:
        command += ["--", ".", *(f":(exclude){path}" for path in exclude)]
    try:
        result = subprocess.run(
            command,
            cwd=checkout_dir,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return bool(result.stdout.strip())


def non_empty_or_none(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


SYSFS_CPU = Path("/sys/devices/system/cpu")


def parse_cpu_list(text: str) -> list[int]:
    """Parse a taskset-style CPU list such as ``0-3,12-15`` into CPU ids."""
    cpus: list[int] = []
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return cpus


def format_cpu_list(cpus: Iterable[int]) -> str:
    """Format CPU ids as a taskset-style list: ``0-3,12-15``."""
    ordered = sorted(set(cpus))
    ranges: list[str] = []
    start = prev = None
    for cpu in ordered:
        if start is None:
            start = prev = cpu
        elif cpu == prev + 1:
            prev = cpu
        else:
            ranges.append(str(start) if start == prev else f"{start}-{prev}")
            start = prev = cpu
    if start is not None:
        ranges.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(ranges)


def read_sysfs(path: Path) -> str | None:
    try:
        return non_empty_or_none(path.read_text())
    except OSError:
        return None


def collect_cache_domains(sysfs: Path = SYSFS_CPU) -> list[str]:
    """Distinct ``shared_cpu_list`` of the last-level (L3) cache, sorted by first CPU."""
    domains: set[str] = set()
    for index in sysfs.glob("cpu[0-9]*/cache/index*"):
        if read_sysfs(index / "level") == "3":
            shared = read_sysfs(index / "shared_cpu_list")
            if shared:
                domains.add(shared)
    return sorted(domains, key=lambda item: int(re.split(r"[-,]", item)[0]))


def collect_affinity(sysfs: Path = SYSFS_CPU) -> dict[str, Any]:
    """CPU placement of the measured process: the facts a pinned row is judged by.

    ``measured_cpus`` is the affinity this process actually has (inherited from
    the runner's ``taskset`` or the Slurm cgroup allocation); ``requested_*`` are
    what the runner asked for. Under ``PINNED_PLACEMENT=allocated`` the runner
    asks for the pinning row but does not narrow the affinity, so
    ``BENCHMARK_REQUESTED_MEASURED_CPUS`` carries the row mask and
    ``BENCHMARK_MEASURED_CPUS`` the allocation the idle gate watches.
    Everything unavailable on the host (non-Linux, no sysfs) is ``None``.
    """
    affinity: dict[str, Any] = {
        "pinning": os.environ.get("BENCHMARK_CPU_PINNING") or "none",
        "requested_measured_cpus": (
            os.environ.get("BENCHMARK_REQUESTED_MEASURED_CPUS")
            or os.environ.get("BENCHMARK_MEASURED_CPUS")
        ),
        "observer_cpus": os.environ.get("BENCHMARK_OBSERVER_CPUS"),
        "override_of": os.environ.get("BENCHMARK_CPU_AFFINITY_OVERRIDE"),
        "thread_budget": os.environ.get("RAYON_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS"),
    }
    placement = os.environ.get("BENCHMARK_CPU_PLACEMENT") or os.environ.get("PINNED_PLACEMENT")
    if placement in ("declared", "allocated"):
        affinity["placement"] = placement
    measured: list[int] | None = None
    if hasattr(os, "sched_getaffinity"):
        measured = sorted(os.sched_getaffinity(0))
        affinity["measured_cpus"] = format_cpu_list(measured)
    else:
        affinity["measured_cpus"] = None
    affinity["l3_domains"] = collect_cache_domains(sysfs) or None
    # `cpufreq/boost` is 1 when frequency boost is allowed, 0 when disabled.
    # The per-CPU `cpuN/cpufreq/boost` files are the primary source (on evo2's
    # amd-pstate-epp, whole-host `cpufreq/boost` can read 1 while every online
    # CPU reads 0). Every online CPU that exposes one is read, not only a
    # complete set: falling back to the whole-host switch as soon as one CPU
    # lacks the file would miss a per-CPU 1 whenever the whole-host file reads
    # 0. The whole-host switch is consulted only for CPUs that expose no file of
    # their own (and alone when no CPU does), so partial evidence cannot hide a
    # boost-on CPU.
    boost = read_sysfs(sysfs / "cpufreq" / "boost")
    per_cpu_boost: list[str] = []
    missing_per_cpu = 0
    online_text = read_sysfs(sysfs / "online")
    if online_text:
        try:
            online_ids = [
                cpu for cpu in parse_cpu_list(online_text)
                if (sysfs / f"cpu{cpu}").is_dir()
            ]
        except ValueError:
            online_ids = []
        for cpu in online_ids:
            value = read_sysfs(sysfs / f"cpu{cpu}" / "cpufreq" / "boost")
            if value is None:
                missing_per_cpu += 1
            else:
                per_cpu_boost.append(value)
    if per_cpu_boost:
        if any(value != "0" for value in per_cpu_boost):
            affinity["cpu_boost"] = "enabled"
        elif missing_per_cpu == 0:
            affinity["cpu_boost"] = "disabled"
        else:
            # No per-CPU switch for some CPUs: the whole-host file covers them,
            # and its absence leaves the verdict unrecorded rather than "off".
            affinity["cpu_boost"] = {"1": "enabled", "0": "disabled"}.get(boost or "", boost)
    else:
        affinity["cpu_boost"] = {"1": "enabled", "0": "disabled"}.get(boost or "", boost)
    first = measured[0] if measured else None
    affinity["scaling_governor"] = (
        read_sysfs(sysfs / f"cpu{first}" / "cpufreq" / "scaling_governor") if first is not None else None
    )
    affinity["scaling_driver"] = (
        read_sysfs(sysfs / f"cpu{first}" / "cpufreq" / "scaling_driver") if first is not None else None
    )
    if first is not None:
        preference = read_sysfs(sysfs / f"cpu{first}" / "cpufreq" / "energy_performance_preference")
        if preference is not None:
            affinity["energy_performance_preference"] = preference
    return affinity


def collect_environment() -> dict[str, Any]:
    environment: dict[str, Any] = {
        "container": detect_container(),
        "hostname": non_empty_or_none(socket.gethostname()),
        "os": non_empty_or_none(platform.platform()),
        "arch": non_empty_or_none(platform.machine()),
        "cpu": non_empty_or_none(platform.processor()),
        "affinity": collect_affinity(),
    }
    env_values = {key: os.environ[key] for key in ENV_KEYS if key in os.environ}
    if env_values:
        environment["env"] = env_values
    return environment


def run_python_probe(source: str) -> dict[str, Any]:
    try:
        result = subprocess.run(
            [sys.executable, "-c", source],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        return {
            "available": False,
            "reason": f"{type(exc).__name__}: {exc}",
        }
    try:
        parsed = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        return {
            "available": False,
            "reason": f"invalid probe JSON: {exc}",
        }
    return parsed if isinstance(parsed, dict) else {"available": False, "reason": "probe did not return an object"}


def linked_libraries(path: str) -> list[str]:
    library = Path(path)
    if not library.exists():
        return []
    if platform.system() == "Darwin" and shutil.which("otool"):
        args = ["otool", "-L", str(library)]
    elif shutil.which("ldd"):
        args = ["ldd", str(library)]
    else:
        return []
    try:
        result = subprocess.run(args, check=True, capture_output=True, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []

    deps: list[str] = []
    for line in result.stdout.splitlines():
        stripped = line.strip()
        if not stripped or stripped.endswith(":"):
            continue
        dep = stripped.split(" (", 1)[0].strip()
        if "=>" in dep:
            dep = dep.split("=>", 1)[1].strip().split(" ", 1)[0]
        if dep:
            deps.append(dep)
    return deps


def relevant_linked_libraries(paths: list[str]) -> list[str]:
    tokens = ("accelerate", "veclib", "openblas", "mkl", "blas", "lapack", "omp")
    selected: list[str] = []
    for path in paths:
        for dep in linked_libraries(path):
            if any(token in dep.lower() for token in tokens) and dep not in selected:
                selected.append(dep)
    return selected


def detect_provider(*parts: str | None) -> str:
    text = "\n".join(part for part in parts if part).lower()
    if "openblas" in text:
        return "openblas"
    if "accelerate.framework" in text or "veclib" in text or "blas_info=accelerate" in text:
        return "accelerate"
    if "mkl" in text:
        return "mkl"
    if "_lapack" in text:
        return "internal_lapack"
    if "blas" in text or "lapack" in text:
        return "blas_lapack"
    return "none_detected"


def jax_xla_backend_name(backend: Any) -> str:
    value = non_empty_or_none(str(backend)) if backend is not None else None
    if value is None:
        return "xla_unknown"
    normalized = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return f"xla_{normalized}" if normalized else "xla_unknown"


def torch_config_value(config: str, key: str) -> str | None:
    match = re.search(rf"\b{re.escape(key)}=([^,\n]+)", config)
    if match:
        return match.group(1).strip()
    return None


def collect_pytorch_backend() -> dict[str, Any]:
    info = run_python_probe(
        r'''
import json
from pathlib import Path

try:
    import torch
    base = Path(torch.__file__).resolve().parent
    libraries = sorted(str(path.resolve()) for path in base.glob("lib/libtorch_cpu*") if path.is_file())
    print(json.dumps({
        "available": True,
        "version": str(torch.__version__),
        "file": str(Path(torch.__file__).resolve()),
        "config": torch.__config__.show(),
        "libraries": libraries,
    }))
except Exception as exc:
    print(json.dumps({
        "available": False,
        "reason": f"{type(exc).__name__}: {exc}",
    }))
'''
    )
    if not info.get("available"):
        return {
            "available": False,
            "reason": str(info.get("reason", "unavailable")),
        }

    config = str(info.get("config", ""))
    libraries = [str(path) for path in info.get("libraries", []) if isinstance(path, str)]
    deps = relevant_linked_libraries(libraries)
    blas_info = torch_config_value(config, "BLAS_INFO")
    lapack_info = torch_config_value(config, "LAPACK_INFO")
    provider = detect_provider(blas_info, lapack_info, "\n".join(deps), config)
    version = info.get("version")
    file_path = info.get("file")
    return {
        "available": True,
        "version": non_empty_or_none(str(version)) if version is not None else None,
        "file": non_empty_or_none(str(file_path)) if file_path is not None else None,
        "provider": provider,
        "blas_info": blas_info,
        "lapack_info": lapack_info,
        "config": config,
        "library": libraries[0] if libraries else None,
        "linked_libraries": deps,
    }


def collect_jax_backend() -> dict[str, Any]:
    info = run_python_probe(
        r'''
import json
from pathlib import Path

try:
    import jax
    import jaxlib
    base = Path(jaxlib.__file__).resolve().parent
    libraries = []
    for pattern in ("*.so", "*.dylib", "**/*.so", "**/*.dylib"):
        libraries.extend(str(path.resolve()) for path in base.glob(pattern) if path.is_file())
    libraries = sorted(set(libraries))
    try:
        backend = jax.default_backend()
    except Exception:
        backend = None
    print(json.dumps({
        "available": True,
        "version": str(jax.__version__),
        "jaxlib_version": str(jaxlib.__version__),
        "file": str(Path(jaxlib.__file__).resolve()),
        "backend": backend,
        "libraries": libraries[:64],
    }))
except Exception as exc:
    print(json.dumps({
        "available": False,
        "reason": f"{type(exc).__name__}: {exc}",
    }))
'''
    )
    if not info.get("available"):
        return {
            "available": False,
            "reason": str(info.get("reason", "unavailable")),
        }

    libraries = [str(path) for path in info.get("libraries", []) if isinstance(path, str)]
    deps = relevant_linked_libraries(libraries)
    lapack_provider = detect_provider("\n".join(deps))
    version = info.get("version")
    jaxlib_version = info.get("jaxlib_version")
    backend = info.get("backend")
    file_path = info.get("file")
    dot_backend = jax_xla_backend_name(backend)
    return {
        "available": True,
        "version": non_empty_or_none(str(version)) if version is not None else None,
        "jaxlib_version": non_empty_or_none(str(jaxlib_version)) if jaxlib_version is not None else None,
        "backend": non_empty_or_none(str(backend)) if backend is not None else None,
        "file": non_empty_or_none(str(file_path)) if file_path is not None else None,
        "provider": dot_backend,
        "dot_backend": dot_backend,
        "lapack_provider": lapack_provider,
        "library": libraries[0] if libraries else None,
        "linked_libraries": deps,
    }


def collect_python_backends() -> dict[str, Any]:
    return {
        "pytorch": collect_pytorch_backend(),
        "jax": collect_jax_backend(),
    }


_JULIA_PROBE = r"""
using LinearAlgebra
try
    strided_version = "unknown"
    omeinsum_version = "unknown"
    try
        import Pkg
        for (_, info) in Pkg.dependencies()
            if info.name == "Strided" && info.version !== nothing
                strided_version = string(info.version)
            end
            if info.name == "OMEinsum" && info.version !== nothing
                omeinsum_version = string(info.version)
            end
        end
    catch
    end
    blas_provider = replace(sprint(show, LinearAlgebra.BLAS.get_config()), "\n" => " | ")
    println("JULIA_VERSION=", VERSION)
    println("STRIDED_VERSION=", strided_version)
    println("OMEINSUM_VERSION=", omeinsum_version)
    println("BLAS_PROVIDER=", blas_provider)
    println("THREADS=", Threads.nthreads())
catch e
    println("ERROR=", sprint(showerror, e))
end
"""


def collect_julia_backend() -> dict[str, Any]:
    julia = shutil.which("julia")
    if julia is None:
        return {"available": False, "reason": "julia not found on PATH"}
    try:
        result = subprocess.run(
            [julia, f"--project={PROJECT_DIR}", "-e", _JULIA_PROBE],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}

    values: dict[str, str] = {}
    for line in result.stdout.splitlines():
        key, sep, value = line.partition("=")
        if sep:
            values[key] = value

    if "ERROR" in values:
        return {"available": False, "reason": values["ERROR"] or "julia probe failed"}
    if "JULIA_VERSION" not in values:
        return {"available": False, "reason": "julia probe produced no usable output"}

    threads_text = values.get("THREADS")
    threads: int | None
    try:
        threads = int(threads_text) if threads_text else None
    except ValueError:
        threads = None

    return {
        "available": True,
        "version": non_empty_or_none(values.get("JULIA_VERSION")),
        "strided_version": non_empty_or_none(values.get("STRIDED_VERSION")),
        "omeinsum_version": non_empty_or_none(values.get("OMEINSUM_VERSION")),
        "blas_provider": non_empty_or_none(values.get("BLAS_PROVIDER")),
        "threads": threads,
    }


RESOLVED_DEP_NAMES = ("strided-perm", "strided-view", "threadteam")


def collect_resolved_deps(harness_dir: Path) -> dict[str, list[str]]:
    """Versions of the upstream crates the harness Cargo.lock resolved.

    Only tenferro-rs is pinned by revision; strided-perm, strided-view and
    threadteam come from the dependency graph and are recorded here.
    Read from the harness Cargo.lock the build used; crates it does not
    resolve are omitted.
    """
    for lock in (harness_dir / "Cargo.lock",):
        if not lock.is_file():
            continue
        found: dict[str, list[str]] = {}
        name = None
        for line in lock.read_text().splitlines():
            m = re.match(r'name = "([^"]+)"', line)
            if m:
                name = m.group(1)
                continue
            m = re.match(r'version = "([^"]+)"', line)
            if m and name in RESOLVED_DEP_NAMES:
                found.setdefault(name, []).append(m.group(1))
        return found
    return {}


def collect_harness(harness_dir: Path) -> dict[str, Any]:
    """Revision and dirty state of this benchmark repository."""
    try:
        commit = run_git_rev_parse(harness_dir)
    except MetadataError:
        commit = "unknown"
    # Untracked files are excluded: generated reports under result/ must not
    # make an otherwise committed harness look modified; neither do the
    # generated reports under result/, which runs rewrite.
    return {"path": str(harness_dir), "commit": commit,
            "dirty": git_dirty(harness_dir, include_untracked=False, exclude=("result",))}


def collect_host() -> dict[str, Any]:
    """``host``: campaign-toolkit's record of what this host exposes.

    Power controls, the NUMA layout, SMT and the L3 domains decide whether two
    measurements are comparable, so they come from the same ``hostinfo`` module
    the toolkit's own campaigns record. Anything sysfs does not expose is null.
    """
    return campaign_hostinfo.collect()


def collect_build() -> dict[str, Any]:
    """``build``: the toolchain this recorder's environment hands to the build."""
    return {"toolchain": campaign_hostinfo.toolchain()}


def collect_collection(args: argparse.Namespace) -> dict[str, Any]:
    """Exact command and case selection of this collection, when provided."""
    collection: dict[str, Any] = {}
    command = args.command or os.environ.get("BENCH_COMMAND")
    if command:
        collection["command"] = command
    if args.collection_json:
        collection.update(json.loads(args.collection_json))
    return collection


def build_metadata(args: argparse.Namespace) -> dict[str, Any]:
    safe_suite_id_parts(args.suite_id)
    safe_target_profile(args.target_profile)
    tenferro_dir = args.tenferro_dir.expanduser() if args.tenferro_dir else None
    commit = resolve_tenferro_commit(args.tenferro_commit, tenferro_dir)
    tenferro_path = str(tenferro_dir) if tenferro_dir else "unknown"

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "target_profile": args.target_profile,
        "suite_id": args.suite_id,
        "suite_file": str(args.suite_file),
        "timestamp": args.timestamp,
        "tenferro_rs": {
            "path": tenferro_path,
            "commit": commit,
            "dirty": git_dirty(tenferro_dir),
            "features": parse_features(args.features),
        },
        "harness": collect_harness(args.harness_dir),
        "resolved_deps": collect_resolved_deps(args.harness_dir),
        "host": collect_host(),
        "build": collect_build(),
        "environment": collect_environment(),
        "timing_policy": {
            "version": 2,
            "scope": "operation execution and completion synchronization",
            "setup": (
                "inputs, transfers, runtimes/handles, plans and compilation outside timer; public API session entry may remain inside"
                if args.suite_id.startswith("gpu/")
                else "inputs, transfers, runtime/session/handles, plans and compilation outside timer"
            ),
            "cleanup": "returned outputs retained until after timer stops",
            "minimum_untimed_priming_runs": 1,
            "short_operation_sampling": (
                "steady-state GPU cases use one interval over many operations with a device synchronize "
                "at the batch edge; session/lifecycle diagnostics batch their calls where the API allows, "
                "and issue-workflow diagnostics whose per-call precondition cannot be batched sample one "
                "isolated call"
                if args.suite_id.startswith("gpu/")
                else "many operations per interval; shared session where supported; see docs/short-operation-sessions.md"
            ),
            "trace_execution": "prepare_compiled and caller-held session entry outside timing; run_prepared_in inside",
            "setup_diagnostics": os.environ.get("BENCH_INCLUDE_SETUP_DIAGNOSTICS") == "1",
        },
    }
    if tenferro_dir is not None and tenferro_dir.exists():
        metadata["tenferro_rs"]["resolved_path"] = str(tenferro_dir.resolve())
    collection = collect_collection(args)
    if collection:
        metadata["collection"] = collection
    metadata["python_backends"] = collect_python_backends()
    metadata["julia"] = collect_julia_backend()
    if "cuda" in parse_features(args.features) and args.cuda_device_ordinal is not None:
        cuda = collect_cuda_metadata(args.cuda_device_ordinal)
        if cuda is not None:
            metadata["cuda"] = cuda
    if layout_class is not None:
        pairing = layout_class.build_run_layout_pairing(args.suite_id)
        if pairing is not None:
            metadata["layout_pairing"] = pairing
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-profile", required=True)
    parser.add_argument("--suite-id", required=True)
    parser.add_argument("--suite-file", required=True, type=Path)
    parser.add_argument("--timestamp", required=True)
    parser.add_argument("--tenferro-dir", type=Path)
    parser.add_argument("--tenferro-commit")
    parser.add_argument("--tenferro-ref")
    parser.add_argument("--features", action="append", default=[])
    parser.add_argument("--cuda-device-ordinal", type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--harness-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--command", help="exact collection command (default: $BENCH_COMMAND)")
    parser.add_argument("--collection-json",
                        help="JSON object merged into `collection` (case selection, effort, ...)")
    return parser.parse_args()


def write_yaml(path: Path, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        yaml.safe_dump(metadata, fh, sort_keys=False)


def main() -> int:
    args = parse_args()
    try:
        metadata = build_metadata(args)
        write_yaml(args.output, metadata)
    except (MetadataError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
