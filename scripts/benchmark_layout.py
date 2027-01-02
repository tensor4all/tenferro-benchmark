#!/usr/bin/env python3
"""Helpers for benchmark suite result paths."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re

SUITE_ID_RE = re.compile(r"^(cpu|gpu)/([a-z0-9][a-z0-9_.-]*)$")
TARGET_PROFILE_RE = re.compile(
    r"^(mac-cpu|mac-gpu|amd-cpu|zen5-cpu|zen2-cpu|ryzen-9955hx-cpu|evo2-zen5-16c|nvidia-gpu)$"
)


@dataclass(frozen=True)
class SuiteRunPaths:
    run_dir: Path
    run_yaml: Path
    records_jsonl: Path
    report_md: Path
    latest_report: Path


def safe_suite_id_parts(suite_id: str) -> tuple[str, str]:
    match = SUITE_ID_RE.fullmatch(suite_id)
    if match is None:
        raise ValueError(f"invalid suite_id: {suite_id!r}")
    return match.group(1), match.group(2)


def safe_target_profile(target_profile: str) -> str:
    if TARGET_PROFILE_RE.fullmatch(target_profile) is None:
        raise ValueError(f"invalid target_profile: {target_profile!r}")
    return target_profile


def latency_record_dir(
    path: Path,
    checkout: Path,
    work_root: Path | None = None,
) -> Path:
    """Resolve the recording destination on the host that writes it."""
    home = Path.home().resolve()
    if work_root is not None:
        work = Path(os.path.expandvars(str(work_root))).expanduser().resolve()
    elif os.environ.get("BENCH_WORK_ROOT"):
        work = Path(os.path.expandvars(os.environ["BENCH_WORK_ROOT"])).expanduser().resolve()
    else:
        work = home / "work"
    checkout = checkout.resolve()
    resolved = path.expanduser().resolve()
    # Do not accept a ~/work symlink that redirects the recording boundary,
    # a path inside the checkout, or any path under ~/work/workers/.
    try:
        relative = resolved.relative_to(work)
    except ValueError:
        relative = None
    if (
        relative is None
        or len(relative.parts) < 2
        or relative.parts[0] == "workers"
        or resolved.is_relative_to(checkout)
    ):
        raise ValueError(
            f"latency record must be under {work}/<campaign>/ "
            f"(not a worker slot) and outside the worker checkout: {resolved}"
        )
    return resolved


def paths_for_suite_run(
    project_dir: Path,
    suite_id: str,
    timestamp: str,
    target_profile: str,
) -> SuiteRunPaths:
    device, suite_name = safe_suite_id_parts(suite_id)
    profile = safe_target_profile(target_profile)
    root = Path(project_dir)
    run_dir = root / "data" / "results" / profile / device / suite_name / timestamp
    return SuiteRunPaths(
        run_dir=run_dir,
        run_yaml=run_dir / "run.yaml",
        records_jsonl=run_dir / "records.jsonl",
        report_md=run_dir / "report.md",
        latest_report=root / "result" / profile / device / f"{suite_name}.md",
    )
