#!/usr/bin/env python3
"""Generate the static benchmark results dashboard for GitHub Pages.

The dashboard is plain HTML + CSS + inline SVG; there is no JavaScript, no CDN,
and the only rendering dependency is the existing ``markdown`` package used for
the original report pages.  It reads the machine-readable
``result/<profile>/<suite>.summary.json`` sidecars written by the formatters and
falls back to a report-only row for maintained reports without a summary.

Landing page::

    profile section -> header (hardware / date / tenferro commit)
                     -> suite table (tenferro vs PyTorch / JAX, flags, report)

Suite page::

    metadata -> flagged cases -> per-case ratio table -> SVG bar charts
             -> full original Markdown report

Diagnostics (every non-maintained report) are collapsed under one ``<details>``.
"""

from __future__ import annotations

import argparse
import html
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import markdown
import yaml

import regime_policy
from campaign_toolkit.descriptor import profiles_dir

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import generate_history  # noqa: E402
import layout_class as layout_policy  # noqa: E402
import report_summary  # noqa: E402
import superseded_rows  # noqa: E402
from result_status import SUPERSEDED_STATUS, WITHDRAWN_STATUS, case_outcomes  # noqa: E402

# Maintained reports from AGENTS.md "Expected latest report paths" plus the
# CPU per-call latency suites and every GPU report that
# `scripts/regenerate_report_summaries.py` regenerates from a recorded run
# (its own ``MAINTAINED``; tests/test_generate_dashboard.py keeps the two in
# step).  Everything else is a diagnostic.
MAINTAINED: set[tuple[str, str]] = {
    ("mac-cpu", "cpu/einsum"),
    ("mac-cpu", "cpu/cpu_ops"),
    ("mac-cpu", "cpu/fft"),
    ("mac-cpu", "cpu/public_api"),
    ("mac-cpu", "cpu/linalg_jvp_vjp"),
    ("mac-cpu", "cpu/permutation"),
    ("mac-cpu", "cpu/perf_issues"),
    ("mac-cpu", "cpu/overhead_smoke"),
    ("mac-cpu", "cpu/small_work"),
    ("mac-cpu", "cpu/session_matrix"),
    ("amd-cpu", "cpu/einsum"),
    ("amd-cpu", "cpu/cpu_ops"),
    ("amd-cpu", "cpu/fft"),
    ("amd-cpu", "cpu/public_api"),
    ("amd-cpu", "cpu/linalg_jvp_vjp"),
    ("amd-cpu", "cpu/permutation"),
    ("amd-cpu", "cpu/perf_issues"),
    ("amd-cpu", "cpu/overhead_smoke"),
    ("amd-cpu", "cpu/small_work"),
    ("amd-cpu", "cpu/session_matrix"),
    ("zen5-cpu", "cpu/einsum"),
    ("zen5-cpu", "cpu/cpu_ops"),
    ("zen5-cpu", "cpu/public_api"),
    ("zen5-cpu", "cpu/linalg_jvp_vjp"),
    ("zen5-cpu", "cpu/permutation"),
    ("zen5-cpu", "cpu/perf_issues"),
    ("zen5-cpu", "cpu/overhead_smoke"),
    ("zen5-cpu", "cpu/small_work"),
    ("zen5-cpu", "cpu/session_matrix"),
    ("ryzen-9955hx-cpu", "cpu/einsum"),
    ("ryzen-9955hx-cpu", "cpu/cpu_ops"),
    ("ryzen-9955hx-cpu", "cpu/public_api"),
    ("ryzen-9955hx-cpu", "cpu/linalg_jvp_vjp"),
    ("ryzen-9955hx-cpu", "cpu/permutation"),
    ("ryzen-9955hx-cpu", "cpu/perf_issues"),
    ("ryzen-9955hx-cpu", "cpu/overhead_smoke"),
    ("ryzen-9955hx-cpu", "cpu/small_work"),
    ("ryzen-9955hx-cpu", "cpu/session_matrix"),
    ("ryzen-9955hx-cpu", "cpu/fft"),
    ("evo2-zen5-16c", "cpu/einsum"),
    ("evo2-zen5-16c", "cpu/cpu_ops"),
    ("evo2-zen5-16c", "cpu/public_api"),
    ("evo2-zen5-16c", "cpu/linalg_jvp_vjp"),
    ("evo2-zen5-16c", "cpu/permutation"),
    ("evo2-zen5-16c", "cpu/perf_issues"),
    ("evo2-zen5-16c", "cpu/overhead_smoke"),
    ("evo2-zen5-16c", "cpu/small_work"),
    ("evo2-zen5-16c", "cpu/session_matrix"),
    ("evo2-zen5-16c", "cpu/fft"),
    ("evo2-zen5-16c", "cpu/latency"),
    ("nvidia-gpu", "gpu/dense"),
    ("nvidia-gpu", "gpu/einsum"),
    ("nvidia-gpu", "gpu/tensornetwork"),
    ("nvidia-gpu", "gpu/elementwise"),
    ("nvidia-gpu", "gpu/sparse"),
    ("nvidia-gpu", "gpu/linalg_jvp_vjp"),
    ("nvidia-gpu", "gpu/linalg_ad_latency"),
    ("nvidia-gpu", "gpu/permutation"),
    ("nvidia-gpu", "gpu/perf_issues"),
    ("nvidia-gpu", "gpu/dense_throughput"),
    ("nvidia-gpu", "gpu/linalg_ad_throughput"),
    ("nvidia-gpu", "gpu/fft"),
    ("nvidia-gpu", "gpu/isolated_ops"),
    ("nvidia-gpu", "gpu/linalg_public_api_throughput"),
    ("nvidia-gpu", "gpu/linalg_public_api_latency"),
    ("nvidia-gpu", "gpu/lstsq"),
    ("nvidia-gpu", "gpu/nn"),
    ("nvidia-gpu", "gpu/reuse_contraction"),
    ("nvidia-gpu", "gpu/structural"),
}

PROFILE_ORDER = [
    "nvidia-gpu",
    "evo2-zen5-16c",
    "ryzen-9955hx-cpu",
    "zen5-cpu",
    "zen2-cpu",
    "mac-cpu",
    "amd-cpu",
]

# Retired profiles keep their files under result/ and in git history, but are
# never discovered, generated or linked, not even with --all-profiles.
RETIRED_PROFILES = {"linux-cpu"}

# The latest hardware generation per family.  The published site's canonical
# sections (GPU/CPU cards, family pages, suite pages, history) cover the
# maintained profiles from `benchmarks/profiles.yaml` plus the GPU profile
# below: people mistake older data for current, so older profiles are neither
# generated nor linked in the canonical sections.  GitHub-hosted nightly
# profiles (`HOSTED_REFERENCE_PROFILES`) are published in a separate
# reference-only section (`hosted/<profile>/`) so they are never mixed with
# dedicated hardware.
PROFILES_FILE = SCRIPT_DIR.parent / "benchmarks/profiles.yaml"
GPU_LATEST_PROFILES = ("nvidia-gpu",)
HOSTED_REFERENCE_PROFILES: tuple[str, ...] = ("amd-cpu", "mac-cpu")
HOSTED_PROFILE_META: dict[str, dict[str, str]] = {
    "amd-cpu": {
        "title": "nightly-linux-cpu (GitHub-hosted Linux x86_64)",
        "workflow": "benchmark-nightly-linux-cpu",
        "blurb": (
            "Nightly Linux CPU run on GitHub-hosted ubuntu-latest "
            "(quick profile, shared VM; reference-quality indicators only)."
        ),
    },
    "mac-cpu": {
        "title": "nightly-mac-cpu (GitHub-hosted macOS Apple silicon)",
        "workflow": "benchmark-nightly-mac-cpu",
        "blurb": (
            "Weekly macOS CPU run on GitHub-hosted macos-latest "
            "(quick profile, shared VM; reference-quality indicators only)."
        ),
    },
}


def declared_latest_profiles(path: Path = PROFILES_FILE) -> tuple[str, ...]:
    """The `maintained` profiles of `benchmarks/profiles.yaml`, then the GPU profile."""
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    maintained = [str(name) for name in document.get("maintained") or []]
    if not maintained:
        raise SystemExit(f"ERROR: {path} declares no maintained profiles")
    return tuple(maintained + [p for p in GPU_LATEST_PROFILES if p not in maintained])


LATEST_PROFILES = declared_latest_profiles()

# Hardware families are the top-level navigation entries.  A profile belongs to
# exactly one family; unknown ids fall back to their "-gpu"/"-cpu" suffix.
FAMILY_ORDER = ["gpu", "cpu"]
FAMILY_LABEL = {"gpu": "GPU", "cpu": "CPU"}
FAMILY_BLURB = {
    "gpu": "Compute- and bandwidth-bound GPU workloads.",
    "cpu": "Compute- and bandwidth-bound CPU workloads by hardware profile.",
}
PROFILE_FAMILY = {
    "nvidia-gpu": "gpu",
    "mac-gpu": "gpu",
    "mac-cpu": "cpu",
    "amd-cpu": "cpu",
    "zen5-cpu": "cpu",
    "ryzen-9955hx-cpu": "cpu",
    "evo2-zen5-16c": "cpu",
}
# Hardware labels for the GPU and legacy profiles, which have no toolkit profile.
LOCAL_PROFILE_LABEL = {
    "nvidia-gpu": "NVIDIA A100",
    "mac-gpu": "Apple GPU (GitHub runner)",
    "mac-cpu": "Apple silicon (GitHub runner)",
    "amd-cpu": "Linux x86_64 CPU (GitHub runner)",
}


def library_profile_labels() -> dict[str, str]:
    """CPU labels of the toolkit's shared hardware profiles, keyed by profile name."""
    labels: dict[str, str] = {}
    for path in sorted(profiles_dir().glob("*.yaml")):
        try:
            profile = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(profile, dict) and profile.get("cpu"):
            labels[str(profile.get("name") or path.stem)] = str(profile["cpu"])
    return labels


# A profile's hardware label is a fact about the machine, so a profile in the
# toolkit library takes its label from there; GPU and legacy profiles stay local.
PROFILE_LABEL = {**LOCAL_PROFILE_LABEL, **library_profile_labels()}

THROUGHPUT = "throughput"
LATENCY = "latency"
REGIMES = (THROUGHPUT, LATENCY)
REGIME_LABEL = {
    THROUGHPUT: "Throughput regime",
    LATENCY: "Latency and per-call overhead",
}

# Two-sided 95% Student-t quantiles for the small sample counts the suites use.
T_QUANTILE = {2: 12.71, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447,
              8: 2.365, 9: 2.306, 10: 2.262, 15: 2.145, 20: 2.093, 30: 2.045}


def family_of(profile: str) -> str:
    if profile in PROFILE_FAMILY:
        return PROFILE_FAMILY[profile]
    return "gpu" if profile.endswith("-gpu") else "cpu"


def profile_label(profile: str) -> str:
    return PROFILE_LABEL.get(profile, profile)


def hosted_profile_title(profile: str) -> str:
    meta = HOSTED_PROFILE_META.get(profile)
    if meta:
        return meta["title"]
    return f"{profile_label(profile)} ({profile})"


def hosted_profile_blurb(profile: str) -> str:
    meta = HOSTED_PROFILE_META.get(profile)
    if meta:
        return meta["blurb"]
    return "GitHub-hosted runner collection (reference-quality indicators only)."


def load_suite_metadata(benchmarks_dir: Path) -> dict[str, dict[str, Any]]:
    """Map ``suite_id`` to its regime, family, sizes and per-case run counts.

    The dashboard renders from ``result/`` summaries, but regimes and sample
    counts are declared in the suite YAML that produced those summaries.  There
    is no default regime: a GPU case that declares neither its own `regime` nor a
    `defaults.regime` is an error, and a case that declares `throughput` below its
    family floor is an error too (``scripts/regime_policy.py``).  The page a case
    lands on is therefore a declaration, never a fallback.

    A measured case with no entry in any manifest keeps its suite's placement
    (the CPU catalogues are not policed yet, and a report-only view has no
    manifest at all), but it is flagged: no family floor applies to it, the
    suite page names it, and the throughput banner counts it instead of claiming
    that every row cleared a floor (``build_suite_views``).  For a policed
    (``gpu/``) suite the same case is an error, because every measured case there
    is expected to be declared.
    """
    metadata: dict[str, dict[str, Any]] = {}
    if not benchmarks_dir.exists():
        return metadata
    project_dir = benchmarks_dir.parent
    for path in sorted(benchmarks_dir.rglob("*.yaml")):
        if "manifests" in path.parts:
            continue
        try:
            document = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if not isinstance(document, dict) or not document.get("suite_id"):
            continue
        suite_id = str(document["suite_id"])
        defaults = document.get("defaults") or {}
        default_run = defaults.get("run") or {}
        # Fail closed: an undeclared or below-floor throughput case refuses to
        # load, so a suite cannot quietly publish overhead as throughput.
        errors = regime_policy.check_suite(document, project_dir)
        if errors:
            raise SystemExit(
                "regime policy violation:\n  " + "\n  ".join(errors)
            )
        _defaults, declared_problems, _skipped = regime_policy.declared_cases(document, project_dir)
        problems: dict[str, dict[str, Any]] = {}
        for problem in declared_problems:
            problem_id = problem.get("id")
            if not isinstance(problem_id, str) or not problem_id:
                continue
            run = problem.get("run") or {}
            regime, measure = regime_policy.resolve(suite_id, defaults, problem)
            problems[problem_id] = {
                "regime": regime,
                "measure": measure,
                "family": regime_policy.family_for(suite_id, problem),
                "elements": regime_policy.case_elements(problem),
                "runs": run.get("runs") or default_run.get("runs"),
            }
        entry = {
            "regime": defaults.get("regime"),
            "measure": defaults.get("measure"),
            "family": regime_policy.family_for(suite_id),
            "runs": default_run.get("runs"),
            "problems": problems,
        }
        previous = metadata.get(suite_id)
        if previous is None or len(problems) >= len(previous.get("problems") or {}):
            metadata[suite_id] = entry
    return metadata


def case_meta(metadata: dict[str, dict[str, Any]], suite_id: str, case: str) -> dict[str, Any]:
    suite = metadata.get(suite_id) or {}
    problem = (suite.get("problems") or {}).get(case)
    declared = problem is not None
    if problem is None:
        sup = superseded_rows.entry(suite_id, case)
        if sup:
            for replacement in sup.get("replaced_by") or ():
                candidate = (suite.get("problems") or {}).get(replacement)
                if candidate is not None:
                    problem, declared = candidate, True
                    break
    if problem is None and suite_id not in metadata and not regime_policy.is_policed(suite_id):
        # A report can be filed under a suite id that differs from the one its
        # sidecar names (`result/zen5-cpu/cpu/linalg_jvp_vjp.summary.json` is a
        # cpu/einsum run).  Case ids are unique across the manifests, so the
        # case's own declaration still applies.  This lookup is only for a
        # report whose *suite* has no manifest at all: when the suite does have
        # one, a case missing from it is a manifest question, not an invitation
        # to borrow another suite's declaration (and its floor) -- a CPU
        # declaration would otherwise clear a GPU floor it was never checked
        # against.  A policed suite never borrows, not even when its own manifest
        # is missing: that combination is the same unchecked floor.
        for other_id, other in metadata.items():
            if other_id == suite_id:
                continue
            candidate = (other.get("problems") or {}).get(case)
            if candidate is not None:
                suite, problem, declared = other, candidate, True
                break
    problem = problem or {}
    return {
        "declared": declared,
        "regime": problem.get("regime") or suite.get("regime"),
        "measure": problem.get("measure") or suite.get("measure"),
        "family": problem.get("family") or suite.get("family"),
        "elements": problem.get("elements"),
    }


def case_regime(metadata: dict[str, dict[str, Any]], suite_id: str, case: str) -> str | None:
    """The regime the manifest declares for this case (no fallback value)."""
    regime = case_meta(metadata, suite_id, case)["regime"]
    return str(regime) if regime else None


def case_runs(metadata: dict[str, dict[str, Any]], suite_id: str, case: str) -> int | None:
    suite = metadata.get(suite_id) or {}
    problem = (suite.get("problems") or {}).get(case) or {}
    value = problem.get("runs") or suite.get("runs")
    return int(value) if isinstance(value, (int, float)) and value > 0 else None

# Profiles whose numbers come from GitHub-hosted runners and therefore carry
# the reference-quality caveat.  Dedicated A100 / Slurm CPU hosts do not.
GITHUB_HOSTED_PROFILES = {"amd-cpu", "mac-cpu"}

PYTORCH_BACKENDS = {"pytorch-cuda", "pytorch-cpu", "pytorch-mps"}
JAX_BACKENDS = {"jax-cuda", "jax-cpu", "jax-cuda-tree-jit", "jax-cuda-eager", "jax-metal"}
TENFERRO_EAGER = "tenferro-cuda-eager"
TENFERRO_TRACE = "tenferro-cuda-trace"

EAGER_TORCH_FLAG = 1.5
EAGER_JAX_FLAG = 3.0
TRACE_EAGER_FLAG = 1.3
REGRESSION_FLAG = 1.25


@dataclass(frozen=True)
class Arm:
    """A tenferro column arm, resolved to the first backend id present."""

    label: str
    backends: tuple[str, ...]


@dataclass(frozen=True)
class RatioRule:
    """One landing-page ratio column for a suite.

    ``reference_backends`` is the set of competitor ids; the best (smallest)
    successful median of that set is the denominator.  ``per_case_reference``
    resolves the denominator per case from the perf-issue reference map
    instead of a fixed backend set.
    """

    column: str
    reference_backends: tuple[str, ...]
    arms: tuple[Arm, ...]
    per_case_reference: bool = False


NOT_COMPARABLE_STATUS = "not comparable"
PERMUTATION_ALLOCATING_BACKENDS = frozenset({
    "tenferro-cuda-transpose",
    "tenferro-cuda-to-contiguous",
    "pytorch-cuda-allocating",
})
PERMUTATION_REUSE_BACKENDS = frozenset({
    "tenferro-cuda-destination-reuse",
    "pytorch-cuda",
    "cutensor",
    "memcpy-d2d",
})
EAGER_TRACE_ARMS = (
    Arm("eager", (TENFERRO_EAGER, "tenferro-eager")),
    Arm("trace", (TENFERRO_TRACE, "tenferro-trace")),
)
PERMUTATION_REUSE_ARMS = (
    Arm("copy_into", ("tenferro-cuda-destination-reuse",)),
)
PERMUTATION_ALLOCATING_ARMS = (
    Arm("transpose", ("tenferro-cuda-transpose",)),
    Arm("to_contiguous", ("tenferro-cuda-to-contiguous",)),
)
DEFAULT_RATIO_RULES = (
    RatioRule("vs PyTorch", tuple(sorted(PYTORCH_BACKENDS)), EAGER_TRACE_ARMS),
    RatioRule("vs JAX", tuple(sorted(JAX_BACKENDS)), EAGER_TRACE_ARMS),
)
# suite_id -> ratio columns.  Anything not listed uses DEFAULT_RATIO_RULES;
# an explicit empty tuple means the suite has no tenferro comparison column.
# gpu/permutation pairs destination-reusing arms only against destination-reusing
# references (copy_into vs pytorch-cuda copy_ and cutensor) and allocating arms
# only against the allocating PyTorch arm (#628).
RATIO_RULES: dict[str, tuple[RatioRule, ...]] = {
    "gpu/permutation": (
        RatioRule("vs PyTorch", ("pytorch-cuda",), PERMUTATION_REUSE_ARMS),
        RatioRule("vs PyTorch (allocating)", ("pytorch-cuda-allocating",), PERMUTATION_ALLOCATING_ARMS),
        RatioRule("vs cuTENSOR", ("cutensor",), PERMUTATION_REUSE_ARMS),
    ),
    "gpu/perf_issues": (RatioRule("vs reference", (), (), per_case_reference=True),),
    "gpu/sparse": (),
    "cpu/latency": (
        RatioRule("vs LibTorch C++", ("libtorch-cpp",), (Arm("tenferro-rs", ("tenferro-rs",)),)),
    ),
}
RATIO_COLUMN_ORDER = (
    "vs PyTorch",
    "vs PyTorch (allocating)",
    "vs JAX",
    "vs cuTENSOR",
    "vs LibTorch C++",
    "vs reference",
)
# The perf-issue cases declare their reference arms in this instance file.
GPU_PERF_ISSUES_INSTANCES = Path("data/instances/gpu_perf_issues.json")


# A suite that declares its own `backends:` measures the arms in that list.  The
# eager/trace pair is the default for the suites that do not, and it is wrong for the
# CPU suites whose declaration has only one of the two (or neither): the dashboard used
# to draw an empty eager bar there, which reads as a lost measurement rather than as a
# declaration.  `docs/cpu-suite-arms.md` is the human record of that matrix.
CPU_SUITE_DIR = Path("benchmarks/cpu")
# The pages `scripts/render_run.py` derives from another suite's CSV, which therefore have
# no YAML of their own.  `cpu/linalg_jvp_vjp` comes from the CPU-ops `_jvp`/`_vjp` rows, and
# those cases are registered on the trace arm only (`push_linalg_jvp_vjp_trace_benches`).
DERIVED_SUITE_ARMS: dict[str, tuple[str, ...]] = {
    "cpu/linalg_jvp_vjp": ("tenferro-trace", "pytorch-cpu", "jax-cpu"),
}


def declared_backends(suite_id: str) -> tuple[str, ...] | None:
    """The suite's own `backends:` list, or ``None`` when the suite declares none."""
    if suite_id in DERIVED_SUITE_ARMS:
        return DERIVED_SUITE_ARMS[suite_id]
    if not suite_id.startswith("cpu/"):
        return None
    path = CPU_SUITE_DIR / f"{suite_id.split('/', 1)[1]}.yaml"
    if not path.exists():
        return None
    backends: list[str] = []
    in_list = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("backends:"):
            in_list = True
            continue
        if not in_list:
            continue
        stripped = line.strip()
        if stripped.startswith("- "):
            backends.append(stripped[2:].strip())
        elif stripped and not stripped.startswith("#"):
            break
    return tuple(backends) if backends else None


def ratio_rules_for(suite_id: str) -> tuple[RatioRule, ...]:
    declared = declared_backends(suite_id)
    rules = RATIO_RULES.get(suite_id, DEFAULT_RATIO_RULES)
    if declared is None:
        return rules
    known = set(declared)
    kept: list[RatioRule] = []
    for rule in rules:
        if rule.per_case_reference:
            kept.append(rule)
            continue
        arms = tuple(arm for arm in rule.arms if known & set(arm.backends))
        if arms:
            kept.append(replace(rule, arms=arms))
    return tuple(kept)


def undeclared_arm_labels(suite_id: str) -> list[str]:
    """Labels of the default arms this suite does not declare (for the chart legend)."""
    declared = declared_backends(suite_id)
    if declared is None:
        return []
    known = set(declared)
    labels = [
        arm.label for arm in EAGER_TRACE_ARMS if not (known & set(arm.backends))
    ]
    return labels


def ratio_columns(suite_ids: Iterable[str]) -> list[str]:
    present = {rule.column for suite_id in suite_ids for rule in ratio_rules_for(suite_id)}
    return [column for column in RATIO_COLUMN_ORDER if column in present] + sorted(
        present - set(RATIO_COLUMN_ORDER)
    )

REPORT_QUALITY_NOTICE = (
    "<strong>Reference-quality indicators only.</strong> These numbers were "
    "collected on GitHub-hosted runners (shared, variable-load infrastructure), "
    "so they are useful for spot-checks but not for strict regression tracking. "
    "Canonical regression series require stable dedicated runners."
)

HOSTED_SECTION_NOTICE = (
    "<strong>GitHub-hosted runners — reference-quality indicators only.</strong> "
    "These pages publish the automated <code>benchmark-nightly-linux-cpu</code> "
    "(<code>amd-cpu</code>) and <code>benchmark-nightly-mac-cpu</code> "
    "(<code>mac-cpu</code>) collections separately from the dedicated-hardware "
    "pages above. They run on shared GitHub-hosted VMs with "
    "<code>PUBLICATION_GATE_PROFILE=quick</code> and "
    "<code>BENCHMARK_ALLOW_BUSY_HOST=1</code>, so treat them as spot-checks "
    "rather than canonical regression evidence."
)


# ---------------------------------------------------------------------------
# Discovery and data loading
# ---------------------------------------------------------------------------

def discover_reports(result_dir: Path) -> list[tuple[str, str, Path]]:
    """Return (target_profile, suite_id, report_path) for every report."""
    reports: list[tuple[str, str, Path]] = []
    if not result_dir.exists():
        return reports
    for profile_dir in sorted(result_dir.iterdir()):
        if not profile_dir.is_dir() or profile_dir.name in RETIRED_PROFILES:
            continue
        for suite_dir in sorted(profile_dir.iterdir()):
            if not suite_dir.is_dir():
                continue
            for report in sorted(suite_dir.glob("*.md")):
                reports.append((profile_dir.name, f"{suite_dir.name}/{report.stem}", report))
    return reports


def load_summaries(result_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    summaries: dict[tuple[str, str], dict[str, Any]] = {}
    if not result_dir.exists():
        return summaries
    for path in sorted(result_dir.glob("*/*/*.summary.json")):
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        profile = path.parent.parent.name
        suite_id = f"{path.parent.name}/{path.name[: -len(report_summary.SUMMARY_SUFFIX)]}"
        if document.get("schema_version") not in (1, report_summary.SCHEMA_VERSION_V2):
            continue
        summaries[(profile, suite_id)] = document
    return summaries


def case_rows(document: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Group a summary document's rows by case, preserving backend order."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in document.get("rows", []):
        grouped.setdefault(str(row.get("case")), []).append(row)
    return grouped


def workload_key(row: dict[str, Any]) -> tuple[str, str]:
    """Full workload identity: benchmark name plus dtype/shape/threads group."""
    return (str(row.get("case")), str(row.get("group", "")))


def grouped_workloads(document: dict[str, Any]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Group rows by ``(case, group)`` so 1T/4T or dtype variants stay distinct."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in document.get("rows", []):
        grouped.setdefault(workload_key(row), []).append(row)
    return grouped


def is_not_comparable(row: dict[str, Any]) -> bool:
    """True when a row is marked 'not comparable' (e.g. unequal calls-per-sample, #628)."""
    return (
        row.get("comparability") == NOT_COMPARABLE_STATUS
        or row.get("status") in (NOT_COMPARABLE_STATUS, "not_comparable")
    )


def row_allocation_policy(row: dict[str, Any], suite_id: str | None = None) -> bool | None:
    """Whether a row allocates a fresh output per call (True), reuses one (False), or unknown (None)."""
    for key in ("per_call_allocation", "allocates_output"):
        value = row.get(key)
        if isinstance(value, bool):
            return value
    backend = str(row.get("backend") or "")
    if backend in PERMUTATION_ALLOCATING_BACKENDS:
        return True
    if backend == "tenferro-cuda-destination-reuse":
        return False
    if suite_id == "gpu/permutation" and backend in PERMUTATION_REUSE_BACKENDS:
        return False
    return None


def same_allocation_policy(
    left: dict[str, Any],
    right: dict[str, Any],
    suite_id: str | None = None,
) -> bool:
    """No charted ratio may pair an allocating arm with a destination-reusing one (#628)."""
    left_policy = row_allocation_policy(left, suite_id)
    right_policy = row_allocation_policy(right, suite_id)
    return left_policy is None or right_policy is None or left_policy == right_policy


def rows_comparable(
    arm_row: dict[str, Any],
    ref_row: dict[str, Any],
    suite_id: str | None = None,
) -> bool:
    """True when two rows may be paired in a charted ratio or anomaly flag (#336, #626, #628)."""
    if is_not_comparable(arm_row) or is_not_comparable(ref_row):
        return False
    arm_ops = arm_row.get("operations_per_sample")
    ref_ops = ref_row.get("operations_per_sample")
    if not same_batching(
        arm_ops if isinstance(arm_ops, int) else None,
        ref_ops if isinstance(ref_ops, int) else None,
    ):
        return False
    if not same_allocation_policy(arm_row, ref_row, suite_id):
        return False
    return layout_policy.backends_layout_compatible(arm_row, ref_row, suite_id=suite_id)


def find_ok_row(rows: list[dict[str, Any]], backend: str) -> dict[str, Any] | None:
    for row in rows:
        if (
            row.get("backend") == backend
            and row.get("status") == "ok"
            and row.get("median") is not None
            and not is_not_comparable(row)
        ):
            return row
    return None


def row_median(rows: list[dict[str, Any]], backend: str) -> float | None:
    row = find_ok_row(rows, backend)
    return float(row["median"]) if row is not None else None


def row_operations(rows: list[dict[str, Any]], backend: str) -> int | None:
    """The recorded operations per timed sample of a backend's ok row, if any."""
    row = find_ok_row(rows, backend)
    if row is None:
        return None
    count = row.get("operations_per_sample")
    return count if isinstance(count, int) else None


def same_batching(left: int | None, right: int | None) -> bool:
    """Whether two arms' per-operation medians come from equally batched samples.

    A row without a recorded count (CPU suites, older GPU summaries) is not judged.
    Two arms that batched a different number of operations amortise differently, so
    their per-operation ratio is not presented (#336).
    """
    return left is None or right is None or left == right


def best_reference(
    rows: list[dict[str, Any]],
    backends: set[str],
    operations_per_sample: int | None = None,
    *,
    arm_row: dict[str, Any] | None = None,
    suite_id: str | None = None,
) -> float | None:
    values: list[float] = []
    for backend in backends:
        ref = find_ok_row(rows, backend)
        if ref is None:
            continue
        if arm_row is not None:
            if not rows_comparable(arm_row, ref, suite_id):
                continue
        elif not same_batching(operations_per_sample, row_operations(rows, backend)):
            continue
        median = float(ref["median"])
        if median > 0:
            values.append(median)
    return min(values) if values else None


def tenferro_median(rows: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    """Return (eager, trace) tenferro medians for a case."""
    return row_median(rows, TENFERRO_EAGER), row_median(rows, TENFERRO_TRACE)


# ---------------------------------------------------------------------------
# Ratios and flags
# ---------------------------------------------------------------------------

def geometric_mean(values: Iterable[float]) -> float | None:
    values = [value for value in values if value > 0]
    if not values:
        return None
    return math.exp(sum(math.log(value) for value in values) / len(values))


def is_tenferro(row: dict[str, Any]) -> bool:
    return str(row.get("backend", "")).startswith("tenferro")


def is_neutral_unsupported(row: dict[str, Any]) -> bool:
    """A tenferro row the harness explicitly did not measure by policy."""
    status = str(row.get("status", ""))
    policy_skip = status in ("unsupported", "skipped") or status.startswith("unsupported:")
    return policy_skip and bool(row.get("reason"))


def is_withdrawn(row: dict[str, Any]) -> bool:
    """A cell measured and then withdrawn with a recorded reason (`benchmarks/cell-corrections.yaml`).

    Not a failure: the run produced a number, and the number was withdrawn because it does
    not measure what its column says. The badge names that, with the reason.
    """
    return row.get("status") == WITHDRAWN_STATUS and bool(row.get("reason"))


def is_superseded(row: dict[str, Any]) -> bool:
    """A legacy pre-#626 axis-specific row preserved with its recorded timing (`benchmarks/superseded-rows.yaml`)."""
    return row.get("status") == SUPERSEDED_STATUS and bool(row.get("reason"))


def case_layout_class(rows: Iterable[dict[str, Any]]) -> str | None:
    """Return the declared layout_class for a case's rows, if any."""
    for row in rows:
        cls = layout_policy.row_layout_class(row)
        if cls:
            return cls
    return None


def is_tenferro_anomaly(row: dict[str, Any]) -> bool:
    """True when a tenferro row is a genuine anomaly, not a policy skip."""
    if not is_tenferro(row):
        return False
    if is_not_comparable(row):
        return False
    status = row.get("status")
    if status == "ok":
        # A row that declares no check (measure_only) is not an anomaly: it is
        # a measurement whose missing evidence is stated on its own row, and it
        # gets the `unverified` badge instead of `fail`.
        if row.get("verification") == "measure_only":
            return False
        return row.get("verified") is False
    if is_neutral_unsupported(row) or is_withdrawn(row) or is_superseded(row):
        return False
    if status == "unsupported":
        return not bool(row.get("reason"))
    return True


def not_measured_cases(
    document: dict[str, Any],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Workloads with tenferro rows that carry a harness-policy unsupported reason."""
    result: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for key, rows in grouped_workloads(document).items():
        entries = [row for row in rows if is_tenferro(row) and is_neutral_unsupported(row)]
        if entries:
            result[key] = entries
    return result


def row_status(row: dict[str, Any]) -> str:
    """A row's recorded status; a row without one is an ``ok`` measurement."""
    return str(row.get("status") or "ok")


def non_ok_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every row of a case whose status is not ``ok``, in the recorded order.

    A case with one failed arm is still a case: the arm that failed keeps its row
    and a ``fail`` badge, and every arm that ran keeps its number.  Dropping the
    row would read as "nothing was measured here", which is a different claim.
    """
    return [row for row in rows if row_status(row) != "ok"]


def non_ok_label(row: dict[str, Any]) -> str:
    """``fail`` for a failed measurement, the recorded status name otherwise."""
    status = row_status(row)
    return status if status in ("unsupported", "skipped", WITHDRAWN_STATUS, SUPERSEDED_STATUS) else "fail"


def non_ok_explanation(row: dict[str, Any]) -> str:
    """Why a non-ok row carries no number: its reason, or its recorded status.

    A row without a ``reason`` still says something: ``runtime_failed``,
    ``missing``, ``timeout`` name the cause, and the badge's ``fail`` does not.
    A status the badge already spells out (``failed`` for ``fail``, or the
    ``skipped`` and ``unsupported`` the label itself shows) adds nothing.
    """
    reason = str(row.get("reason") or "").strip()
    if reason:
        return reason
    status = row_status(row)
    return "" if status in ("ok", "failed") or status == non_ok_label(row) else status


def non_ok_badge(row: dict[str, Any], *, with_backend: bool = True) -> str:
    """One ``fail`` (or status) badge with the backend and what it recorded."""
    label = non_ok_label(row)
    text = f'<span class="fail">{esc(label)}</span>'
    if with_backend:
        text += f' <code>{esc(row.get("backend"))}</code>'
    explanation = non_ok_explanation(row)
    if explanation:
        text += f' <span class="muted">{esc(explanation)}</span>'
    return text


def non_ok_cell(rows: Iterable[dict[str, Any]], already_shown: Iterable[dict[str, Any]] = ()) -> str:
    """The table cell listing the arms of one case that produced no number.

    ``already_shown`` are the policy skips the "not measured" cell already names, so
    every non-ok row appears exactly once in its row.
    """
    shown = list(already_shown)
    badges = [
        non_ok_badge(row)
        for row in non_ok_rows(rows)
        if not any(row is other for other in shown)
    ]
    if not badges:
        return '<td><span class="muted">-</span></td>'
    return "<td>" + " · ".join(badges) + "</td>"


#: Word and tooltip of each verification mode a record can declare.
VERIFICATION_MODES = {
    "cpu_reference": ("cpu reference",
                      "the whole case re-executed on a CPU engine in f64 and "
                      "compared element by element"),
    "analytic": ("analytic",
                 "every element compared against a closed-form reference built "
                 "on the accelerator"),
    "finite_difference": ("finite-difference",
                          "directional derivative compared with a central "
                          "difference of the primal loss"),
}

#: Styles for the verification badges. They are emitted only on a page that
#: carries one, so a page whose records predate the mode is byte-identical to
#: the one it rendered before.
VERIFICATION_CSS = """
.unverified {
  display: inline-block; border-radius: 999px; padding: 0 .5rem;
  font-size: .78rem; font-weight: 600; white-space: nowrap;
  background: transparent; color: var(--parity); border: 1px dashed var(--parity);
}
.verified-mode {
  display: inline-block; border-radius: 999px; padding: 0 .5rem;
  font-size: .78rem; font-weight: 600; white-space: nowrap;
  background: var(--flag-bg); color: var(--fg); border: 1px solid var(--line);
}
"""

UNVERIFIED_TOOLTIP = (
    "measured without a numerical check: the manifest declares this case "
    "measure_only and states why"
)


def declares_verification_modes(rows: Iterable[dict[str, Any]]) -> bool:
    """Whether any arm of a case states a check other than the default one.

    A page whose records predate the mode, or whose arms were all checked
    against the CPU reference, keeps its column set: the badge column appears
    only where it distinguishes something.
    """
    return any(
        row.get("verification") in ("analytic", "finite_difference", "measure_only")
        for row in rows
    )


def verification_badge(mode: str) -> str:
    """One badge naming the check behind a number."""
    label, detail = VERIFICATION_MODES.get(mode, (mode, "recorded verification mode"))
    return f'<span class="verified-mode" title="{esc(detail)}">{esc(label)}</span>'


def unverified_badge(row: dict[str, Any]) -> str:
    """``unverified``: a number was measured and no check backs it.

    Deliberately not ``fail``: nothing went wrong, and deliberately not a plain
    number either: nothing was compared.
    """
    reason = str(row.get("reason") or "").strip()
    title = f"{UNVERIFIED_TOOLTIP} ({reason})" if reason else UNVERIFIED_TOOLTIP
    return f'<span class="unverified" title="{esc(title)}">unverified</span>'


def verification_cell(rows: Iterable[dict[str, Any]]) -> str:
    """The table cell naming which check backs each arm of one case."""
    entries = []
    for row in rows:
        mode = row.get("verification")
        if not mode or row_status(row) != "ok":
            continue
        backend = f'<code>{esc(row.get("backend"))}</code> '
        if mode == "measure_only":
            entries.append(backend + unverified_badge(row))
        else:
            entries.append(backend + verification_badge(mode))
    if not entries:
        return '<td><span class="muted">-</span></td>'
    return "<td>" + " · ".join(entries) + "</td>"


def verification_legend() -> str:
    """One line telling a reader what the verification badges mean."""
    return (
        '<p class="chart-legend">Verification: '
        + " and ".join(
            verification_badge(mode) + f" <span class=\"muted\">{esc(detail)}</span>"
            for mode, detail in (
                ("analytic", "compares every element against a closed-form reference"),
                ("finite_difference", "compares the directional derivative against a central difference"),
            )
        )
        + " · <span class=\"unverified\">unverified</span> was measured with no check "
        "at all, and its title carries the recorded reason.</p>"
    )


def arm_row_obj(rows: list[dict[str, Any]], arm: Arm) -> dict[str, Any] | None:
    for backend in arm.backends:
        row = find_ok_row(rows, backend)
        if row is not None:
            return row
    return None


def arm_median(rows: list[dict[str, Any]], arm: Arm) -> float | None:
    row = arm_row_obj(rows, arm)
    return float(row["median"]) if row is not None else None


def arm_operations(rows: list[dict[str, Any]], arm: Arm) -> int | None:
    """The batching of the backend ``arm_median`` resolves the arm to."""
    row = arm_row_obj(rows, arm)
    if row is None:
        return None
    count = row.get("operations_per_sample")
    return count if isinstance(count, int) else None


def load_perf_reference_map(path: Path) -> dict[str, list[str]]:
    """Map a perf-issue tenferro case id to its reference case ids."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    references: dict[str, list[str]] = {}
    for entry in data:
        target = entry.get("reference_for")
        if target:
            references.setdefault(target, []).append(entry["id"])
    return references


def case_ratio_entries(
    rows: list[dict[str, Any]],
    case: str,
    rule: RatioRule,
    reference_map: dict[str, list[str]],
    grouped: dict[str, list[dict[str, Any]]],
    *,
    suite_id: str | None = None,
) -> dict[str, float]:
    """Return ``{arm_label: tenferro/reference ratio}`` for one case and rule."""
    entries: dict[str, float] = {}
    if rule.per_case_reference:
        reference_rows: list[dict[str, Any]] = []
        for reference_case in reference_map.get(case, []):
            for row in grouped.get(reference_case, []):
                if row.get("status") == "ok" and row.get("median") and not is_not_comparable(row):
                    reference_rows.append(row)
        if not reference_rows:
            return entries
        for row in rows:
            if is_tenferro(row) and row.get("status") == "ok" and row.get("median") and not is_not_comparable(row):
                compatible_refs = [
                    float(ref["median"])
                    for ref in reference_rows
                    if rows_comparable(row, ref, suite_id)
                ]
                if compatible_refs:
                    entries[str(row.get("backend"))] = float(row["median"]) / min(compatible_refs)
        return entries
    references = set(rule.reference_backends)
    for arm in rule.arms:
        arm_r = arm_row_obj(rows, arm)
        if arm_r is None:
            continue
        numerator = float(arm_r["median"])
        denominator = best_reference(
            rows,
            references,
            arm_operations(rows, arm),
            arm_row=arm_r,
            suite_id=suite_id,
        )
        if denominator:
            entries[arm.label] = numerator / denominator
    return entries


def suite_ratios(
    document: dict[str, Any],
    suite_id: str,
    reference_map: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Geometric-mean tenferro/reference ratios per landing column.

    Returns ``{column: {"arms": {arm_label: ratio}, "count": n}}``.
    """
    grouped = grouped_workloads(document)
    by_case = case_rows(document)
    result: dict[str, Any] = {}
    for rule in ratio_rules_for(suite_id):
        arm_values: dict[str, list[float]] = {}
        count = 0
        for (case, _group), rows in grouped.items():
            entries = case_ratio_entries(
                rows, case, rule, reference_map or {}, by_case, suite_id=suite_id
            )
            if entries:
                count += 1
            for label, value in entries.items():
                arm_values.setdefault(label, []).append(value)
        if arm_values:
            result[rule.column] = {
                "arms": {
                    label: geometric_mean(values) for label, values in arm_values.items() if values
                },
                "count": count,
            }
    return result


def perf_reference_details(
    document: dict[str, Any],
    reference_map: dict[str, list[str]],
) -> list[dict[str, Any]]:
    """Per-case tenferro/reference ratios for perf-issue suites, worst first."""
    grouped = grouped_workloads(document)
    by_case = case_rows(document)
    details: list[dict[str, Any]] = []
    for (case, _group), rows in grouped.items():
        for row in rows:
            if not is_tenferro(row) or row.get("status") != "ok" or row.get("median") is None:
                continue
            reference_values: list[tuple[float, str]] = []
            for reference_case in reference_map.get(case, []):
                for reference_row in by_case.get(reference_case, []):
                    if reference_row.get("status") == "ok" and reference_row.get("median"):
                        reference_values.append((float(reference_row["median"]), reference_case))
            if not reference_values:
                continue
            denominator, reference_case = min(reference_values)
            details.append({
                "case": case,
                "backend": str(row.get("backend")),
                "median": float(row["median"]),
                "reference_case": reference_case,
                "reference": denominator,
                "ratio": float(row["median"]) / denominator,
            })
    return sorted(details, key=lambda item: item["ratio"], reverse=True)


def compute_case_flags(
    rows: list[dict[str, Any]],
    previous_rows: list[dict[str, Any]] | None = None,
    *,
    suite_id: str | None = None,
) -> list[str]:
    """Return the anomaly flags for one case.

    Flags: ``eager/torch``, ``eager/jax``, ``trace/eager``, ``status`` and
    ``regression``.  The regression check matches the same backend and needs a
    previous summary for the same hardware (passed as ``previous_rows``); only
    tenferro rows count - a slower reference backend is not a tenferro regression.
    """
    flags: list[str] = []
    eager_row = find_ok_row(rows, TENFERRO_EAGER)
    trace_row = find_ok_row(rows, TENFERRO_TRACE)
    eager = float(eager_row["median"]) if eager_row is not None else None
    trace = float(trace_row["median"]) if trace_row is not None else None
    # A flag is a ratio too: raised only between comparable arms (#336, #626, #628).
    eager_operations = row_operations(rows, TENFERRO_EAGER)
    pytorch = (
        best_reference(rows, PYTORCH_BACKENDS, eager_operations, arm_row=eager_row, suite_id=suite_id)
        if eager_row is not None
        else None
    )
    jax = (
        best_reference(rows, JAX_BACKENDS, eager_operations, arm_row=eager_row, suite_id=suite_id)
        if eager_row is not None
        else None
    )
    if eager is not None and pytorch is not None and eager / pytorch >= EAGER_TORCH_FLAG:
        flags.append("eager/torch")
    if eager is not None and jax is not None and eager / jax >= EAGER_JAX_FLAG:
        flags.append("eager/jax")
    if (
        eager_row is not None
        and trace_row is not None
        and rows_comparable(eager_row, trace_row, suite_id)
        and trace / eager >= TRACE_EAGER_FLAG
    ):
        flags.append("trace/eager")
    if any(is_tenferro_anomaly(row) for row in rows):
        flags.append("status")
    if previous_rows:
        for row in rows:
            if not is_tenferro(row) or row.get("status") != "ok" or row.get("median") is None:
                continue
            backend = row.get("backend")
            previous = next(
                (
                    prev
                    for prev in previous_rows
                    if prev.get("backend") == backend
                    and prev.get("status") == "ok"
                    and prev.get("median")
                ),
                None,
            )
            if previous and float(row["median"]) / float(previous["median"]) >= REGRESSION_FLAG:
                flags.append("regression")
                break
    return flags


def hardware_name(document: dict[str, Any] | None) -> str | None:
    if not document:
        return None
    hardware = document.get("hardware") or {}
    return hardware.get("gpu") or hardware.get("cpu") or hardware.get("host")


# ---------------------------------------------------------------------------
# Collection dates: when each suite was measured, and how old that is
# ---------------------------------------------------------------------------
#
# One page aggregates suites collected weeks apart.  A single header date (the
# newest one) reads as "the page's date", so every block carries its own date
# instead.  Ages are measured from the newest collection on the page, never from
# the build clock: the rendered HTML stays deterministic, and the reference the
# reader is comparing against is printed next to the numbers it explains.

# A suite collected more than this many days before the newest one is badged stale.
STALE_AFTER_DAYS = 14
# A page whose suites span more than this many days says so at the top.
MIXED_DATES_NOTICE_DAYS = 7

# A run directory stamp (`20261028_004719`) is the only date a legacy report body
# records; it is used as an estimate and always labelled as one.
RUN_STAMP = re.compile(r"\b(20\d{2})(\d{2})(\d{2})_\d{6}\b")


def parse_timestamp(value: Any) -> datetime | None:
    """A summary ``timestamp`` as an aware UTC datetime, or ``None``."""
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def collection_dates(documents: Iterable[dict[str, Any] | None]) -> list[datetime]:
    """The distinct collection instants of ``documents``, oldest first."""
    stamps = {parse_timestamp((document or {}).get("timestamp")) for document in documents}
    return sorted(stamp for stamp in stamps if stamp is not None)


def collection_reference(documents: Iterable[dict[str, Any] | None]) -> datetime | None:
    """The newest collection in ``documents``: the instant every age is measured from."""
    dates = collection_dates(documents)
    return dates[-1] if dates else None


def collection_count(documents: Iterable[dict[str, Any] | None]) -> int:
    return sum(1 for document in documents if parse_timestamp((document or {}).get("timestamp")))


def collection_days(documents: Iterable[dict[str, Any] | None]) -> list[date]:
    """The distinct calendar days the documents were collected on, oldest first."""
    return sorted({stamp.date() for stamp in collection_dates(documents)})


def age_in_days(reference: datetime | None, collected: datetime | None) -> int | None:
    """Whole days between two collection instants (UTC calendar days)."""
    if reference is None or collected is None:
        return None
    return (reference.date() - collected.date()).days


def day_label(moment: datetime) -> str:
    return moment.date().isoformat()


def date_range_label(days: list[date]) -> str:
    """``2026-10-17 – 2026-11-05``, or one day when every suite shares it."""
    if not days:
        return ""
    first, last = days[0].isoformat(), days[-1].isoformat()
    return first if first == last else f"{first} – {last}"


def stale_suites(
    documents: Iterable[dict[str, Any] | None], reference: datetime | None
) -> list[tuple[str, datetime, int]]:
    """``(date, collected, age)`` for every suite older than ``STALE_AFTER_DAYS``."""
    stale = []
    for document in documents:
        collected = parse_timestamp((document or {}).get("timestamp"))
        age = age_in_days(reference, collected)
        if collected is not None and age is not None and age > STALE_AFTER_DAYS:
            stale.append((day_label(collected), collected, age))
    return stale


def collection_head_spans(
    documents: Iterable[dict[str, Any] | None], reference: datetime | None
) -> list[str]:
    """Header spans for one profile: the date range and how much of it is old.

    The range replaces the single ``date:`` line: on the GPU page the newest suite
    (2026-11-05) used to stand for suites measured on 2026-10-17.
    """
    documents = [document for document in documents if document]
    days = collection_days(documents)
    if not days:
        return []
    suites = collection_count(documents)
    spans = [
        f"<span>dates: {esc(date_range_label(days))} · "
        f"{suites} suite{'s' if suites != 1 else ''}</span>"
    ]
    if reference is not None and len(days) > 1:
        stale = stale_suites(documents, reference)
        if stale:
            spans.append(
                f'<span class="stale-count">{len(stale)} suite'
                f'{"s" if len(stale) != 1 else ""} older than {STALE_AFTER_DAYS} days'
                f" (ages from {esc(day_label(reference))})</span>"
            )
        else:
            spans.append(
                f"<span>all suites within {STALE_AFTER_DAYS} days of "
                f"{esc(day_label(reference))}, the newest collection</span>"
            )
    return spans


def collected_span(
    document: dict[str, Any] | None, reference: datetime | None
) -> str:
    """The ``collected`` line of one suite block, with its age and a stale badge."""
    if not document:
        return (
            '<span class="muted">collection date unrecorded: no summary sidecar records '
            "when this report was collected</span>"
        )
    collected = parse_timestamp(document.get("timestamp"))
    if collected is None:
        return (
            '<span class="muted">collection date unrecorded: its summary sidecar records '
            "no timestamp</span>"
        )
    day = day_label(collected)
    age = age_in_days(reference, collected)
    if not age:
        return f'<span class="collected">collected {esc(day)}</span>'
    title = (
        f"collected {age} days before the newest collection on this page, "
        f"{day_label(reference) if reference else day}"
    )
    text = (
        f'<span class="collected" title="{esc(title)}">collected {esc(day)} · {age} '
        f'day{"s" if age != 1 else ""} old</span>'
    )
    if age > STALE_AFTER_DAYS:
        text += f' <span class="stale" title="{esc(title)}">stale</span>'
    return text


def mixed_dates_notice(
    documents: Iterable[dict[str, Any] | None], reference: datetime | None
) -> str:
    """One notice when the page's suites span more than ``MIXED_DATES_NOTICE_DAYS``."""
    documents = [document for document in documents if document]
    days = collection_days(documents)
    if len(days) < 2 or reference is None:
        return ""
    span = (days[-1] - days[0]).days
    if span <= MIXED_DATES_NOTICE_DAYS:
        return ""
    suites = collection_count(documents)
    stale = stale_suites(documents, reference)
    text = (
        '<p class="notice"><strong>Mixed collection dates.</strong> This page mixes data '
        "collected on different dates; each block carries its own date. They run "
        f"{esc(date_range_label(days))} ({suites} suite{'s' if suites != 1 else ''} over "
        f"{span} days), so the newest number on this page is not the date of every row."
    )
    if stale:
        text += (
            f" {len(stale)} of {suites} suites were collected more than "
            f"{STALE_AFTER_DAYS} days before the newest ({esc(day_label(reference))})."
        )
    text += (
        ' A block\'s date is when its suite ran and a <span class="fail">fail</span> badge '
        "inside it is a case outcome from that same run, so an old suite's failure is not a "
        "recent one.</p>"
    )
    return text


def report_run_stamp(report: Path) -> str | None:
    """The first ``YYYYMMDD_HHMMSS`` run stamp in a report body, as ``YYYY-MM-DD``.

    It is the only date a legacy report records, and it names the run directory the
    report was written from; the caller labels it an estimate.
    """
    try:
        with report.open(encoding="utf-8", errors="replace") as handle:
            head = [next(handle, "") for _ in range(40)]
    except OSError:
        return None
    match = RUN_STAMP.search("".join(head))
    if not match:
        return None
    year, month, day = match.groups()
    return f"{year}-{month}-{day}"


# ---------------------------------------------------------------------------
# tenferro-rs revisions: which library revision each suite was measured at
# ---------------------------------------------------------------------------
#
# Suites are collected separately, so one page can carry several revisions (a
# suite the idle gate refused keeps its older collection).  A single
# "tenferro:" value would claim the newest revision for every block, and a
# regression flag computed against a collection at another revision mixes the
# library change with the measurement.  Both are stated on the page (#515).


def tenferro_revisions(documents: Iterable[dict[str, Any] | None]) -> list[tuple[str, list[str]]]:
    """``[(commit, [suite_id, ...]), ...]``, newest collection first."""
    floor = datetime.min.replace(tzinfo=timezone.utc)
    dated = sorted(
        (document for document in documents if document and document.get("tenferro_commit")),
        key=lambda document: parse_timestamp(document.get("timestamp")) or floor,
        reverse=True,
    )
    revisions: dict[str, list[str]] = {}
    for document in dated:
        revisions.setdefault(str(document["tenferro_commit"]), []).append(str(document.get("suite_id") or "?"))
    return list(revisions.items())


def revision_label(documents: Iterable[dict[str, Any] | None]) -> str | None:
    """The ``tenferro:`` value of a header: one commit, or every commit with its suite count."""
    revisions = tenferro_revisions(documents)
    if not revisions:
        return None
    if len(revisions) == 1:
        return f"<code>{esc(revisions[0][0][:12])}</code>"
    return " · ".join(
        f"<code>{esc(commit[:12])}</code> ({len(suites)} suite{'s' if len(suites) != 1 else ''})"
        for commit, suites in revisions
    )


def mixed_revisions_notice(documents: Iterable[dict[str, Any] | None]) -> str:
    """One notice when the page's suites were measured at more than one revision."""
    revisions = tenferro_revisions(documents)
    if len(revisions) < 2:
        return ""
    parts = "; ".join(
        f"<code>{esc(commit[:12])}</code>: {esc(', '.join(sorted(suites)))}"
        for commit, suites in revisions
    )
    return (
        '<p class="notice"><strong>Mixed tenferro-rs revisions.</strong> The suites on this '
        f"page were measured at different tenferro-rs revisions ({parts}). Blocks at different "
        "revisions are not a like-for-like comparison: a difference between them can be the "
        "library or the harness changing, not the workload.</p>"
    )


def revision_change_notice(
    views: Iterable["SuiteView"],
    previous_commits: dict[tuple[str, str], str | None] | None,
) -> str:
    """Name the suites whose previous collection (the regression baseline) is another revision."""
    if not previous_commits:
        return ""
    changed: dict[tuple[str, str], list[str]] = {}
    for view in views:
        current = (view.document or {}).get("tenferro_commit")
        previous = previous_commits.get((view.profile, view.suite_id))
        if current and previous and str(previous) != str(current):
            changed.setdefault((str(previous), str(current)), []).append(view.suite_id)
    if not changed:
        return ""
    parts = "; ".join(
        f"{esc(', '.join(sorted(suites)))}: <code>{esc(old[:12])}</code> &rarr; <code>{esc(new[:12])}</code>"
        for (old, new), suites in changed.items()
    )
    return (
        '<p class="notice"><strong>tenferro-rs revision changed since the previous collection.</strong> '
        f"{parts}. A <code>regression</code> flag compares a suite with its previous collection on the "
        "same hardware, so for these suites it measures the revision (and harness) change together: "
        "the numbers are not comparable with the previous collection as a measurement of the same code.</p>"
    )


def previous_rows_for(
    profile: str,
    suite_id: str,
    document: dict[str, Any],
    baseline_dir: Path | None,
    git_repo: Path | None,
    git_result_dir: str,
) -> tuple[str | None, list[dict[str, Any]] | None]:
    """The rows of :func:`previous_summary_for`."""
    hardware, previous = previous_summary_for(
        profile, suite_id, document, baseline_dir, git_repo, git_result_dir
    )
    return hardware, (previous.get("rows") if previous else None)


def previous_summary_for(
    profile: str,
    suite_id: str,
    document: dict[str, Any],
    baseline_dir: Path | None,
    git_repo: Path | None,
    git_result_dir: str,
) -> tuple[str | None, dict[str, Any] | None]:
    """Load the previous summary for regression comparison.

    With ``baseline_dir`` set (tests, local inspection) it reads the file from
    that tree.  Otherwise it walks ``git log`` for the summary path and returns
    the most recent earlier committed version whose hardware name matches.
    """
    hardware = hardware_name(document)
    if baseline_dir is not None:
        candidate = baseline_dir / profile / f"{suite_id}.summary.json"
        if candidate.exists():
            previous = json.loads(candidate.read_text(encoding="utf-8"))
            if hardware_name(previous) == hardware:
                return hardware, previous
        return None, None
    if git_repo is None:
        return None, None
    relative = f"{git_result_dir}/{profile}/{suite_id}.summary.json"
    try:
        commits = subprocess.run(
            ["git", "-C", str(git_repo), "log", "--format=%H", "--", relative],
            check=True, capture_output=True, text=True,
        ).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        return None, None
    for commit in commits:
        show = subprocess.run(
            ["git", "-C", str(git_repo), "show", f"{commit}:{relative}"],
            capture_output=True, text=True,
        )
        if show.returncode != 0:
            continue
        try:
            previous = json.loads(show.stdout)
        except ValueError:
            continue
        if previous == document:
            continue
        if hardware_name(previous) == hardware:
            return hardware, previous
    return hardware, None


def suite_flags(
    document: dict[str, Any] | None,
    previous_rows: list[dict[str, Any]] | None,
) -> dict[tuple[str, str], list[str]]:
    if not document:
        return {}
    grouped = grouped_workloads(document)
    previous_by_workload: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in previous_rows or []:
        previous_by_workload.setdefault(workload_key(row), []).append(row)
    suite_id = document.get("suite_id")
    flags: dict[tuple[str, str], list[str]] = {}
    for key, rows in grouped.items():
        case_flags = compute_case_flags(rows, previous_by_workload.get(key), suite_id=suite_id)
        if case_flags:
            flags[key] = case_flags
    return flags


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

# A cell whose IQR is this share of its own median is too spread out for a
# single ratio to be read as a fact.  DASHBOARD_NOISY_IQR_RATIO overrides it.
NOISY_IQR_RATIO = 0.2


def noisy_iqr_ratio() -> float:
    """The noisy-cell threshold, from the environment when it is a number > 0."""
    try:
        value = float(os.environ.get("DASHBOARD_NOISY_IQR_RATIO", ""))
    except ValueError:
        return NOISY_IQR_RATIO
    return value if value > 0 else NOISY_IQR_RATIO


def iqr_share(row: dict[str, Any]) -> float | None:
    """IQR as a share of the median; ``None`` when either is missing."""
    median = row.get("median")
    iqr = row.get("iqr")
    if not median or iqr is None:
        return None
    return float(iqr) / float(median)


def fmt_ratio(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.2f}x"


def ratio_class(value: float | None) -> str:
    if value is None:
        return "ratio-none"
    if value <= 0.90:
        return "ratio-faster"
    if value <= 1.10:
        return "ratio-parity"
    if value <= 1.50:
        return "ratio-slower"
    return "ratio-much-slower"


def fmt_sig(value: float | None, digits: int = 3) -> str:
    """Three significant digits, without exponent notation at ms/µs scale."""
    if value is None:
        return "-"
    if value == 0:
        return "0"
    exponent = math.floor(math.log10(abs(value)))
    rounded = round(value, -exponent + digits - 1)
    text = f"{rounded:g}"
    if "e" in text:
        text = f"{rounded:.{max(0, digits - 1 - exponent)}f}"
    return text


def fmt_median(value: float | None, unit: str) -> str:
    if value is None:
        return "-"
    if value >= 1000:
        text = f"{value:.1f}"
    elif value >= 1:
        text = f"{value:.3f}"
    else:
        text = f"{value:.4g}"
    if len(text) > 12:
        # %.1f of 1e150 is 152 integer digits, and a chart row cannot wrap: keep the
        # text bounded (`1e+150 ms`).  No median in the committed results reaches this.
        text = f"{value:.3g}"
    return f"{text} {unit}"


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def render_ratio_cell(entry: dict[str, Any] | None) -> str:
    if not entry or not entry.get("arms"):
        return '<td class="ratio-none">-</td>'
    parts = []
    for label, value in entry["arms"].items():
        if value is None:
            continue
        parts.append(
            f'<span class="ratio {ratio_class(value)}">{esc(label)} {fmt_ratio(value)}</span>'
        )
    if not parts:
        return '<td class="ratio-none">-</td>'
    count = entry.get("count")
    count_text = f'<span class="ratio-count">n={count}</span>' if count else ""
    return "<td>" + " ".join(parts) + count_text + "</td>"


def flag_badges(flags: list[str]) -> str:
    return " ".join(f'<span class="flag">{esc(flag)}</span>' for flag in flags)


# ---------------------------------------------------------------------------
# SVG bar chart
# ---------------------------------------------------------------------------

BAR_CHART_WIDTH = 880
# The ratio chart also labels each bar with its absolute times, so it needs a
# wider box than the case chart while keeping the same bar geometry.
RATIO_CHART_WIDTH = 1060
BAR_LABEL_WIDTH = 300
BAR_AREA_WIDTH = 420
BAR_HEIGHT = 12
BAR_GAP = 4
CHART_FONT_PX = 11  # .chart-label / .chart-value / .chart-fail
CHART_TEXT_UNITS = RATIO_CHART_WIDTH - BAR_LABEL_WIDTH
# SVG text does not wrap, so a line has to be cut to its column.  Chrome measures
# the UI face at 11px as: 'W' 0.97 em, '%' 0.93, '@' 0.92, 'm'/'M' 0.88, other
# capitals 0.66-0.78, digits 0.47-0.65, lowercase 0.25-0.62.  The narrow set below
# is priced at 0.62 em and every other character at a full em, so a digit or a
# capital pays for the widest glyph and a glyph no measurement covers cannot come
# out cheaper than an em.  Only macOS Chrome was measured; a face wider than that
# is not covered for lowercase.
NARROW_EM = 0.62
NARROW_CHARS = set("abcdefghijklnopqrstuvxyz !\"'()*,-./:;?[]_`{|}")


CHART_NOTE_PX = 10  # .chart-note
CHART_NOTE_LINE = 12  # baseline-to-baseline step of a wrapped .chart-note
LABEL_GAP = 6  # between a bar (or its whisker) and the label after it


def text_units(text: str, px: float = CHART_FONT_PX) -> float:
    """An upper bound on how much of the chart's width ``text`` renders at."""
    return sum(px * (NARROW_EM if char in NARROW_CHARS else 1.0) for char in text)


def wrap_clauses(clauses: list[str], units: float, px: float = CHART_NOTE_PX) -> list[str]:
    """Pack `` · ``-joined clauses into lines of ``units``, breaking only between them.

    A legend is a list of definitions: breaking inside one ("label = contender /"
    on one line, "PyTorch, ms" on the next) splits a definition from its subject,
    so a line ends at a clause boundary.  A clause wider than a whole line on its
    own still wraps at its spaces rather than running off the chart.
    """
    lines: list[str] = []
    for clause in clauses:
        joined = f"{lines[-1]} · {clause}" if lines else clause
        if lines and text_units(joined, px) <= units:
            lines[-1] = joined
        else:
            lines += wrap_line(clause, units, px)
    return lines


def value_label_x(end: float, right: float, text: str, width: float) -> float:
    """Where a bar's value label starts, so that all of it is inside the chart.

    After the whisker when the label fits there.  When a wide interval pushes it
    past the edge, the label goes back to the bar's end and the whisker runs
    under it (``.chart-value`` draws a background halo); a label too long even
    for that is clamped to the right margin.  The bar and whisker never move.
    """
    # Floored to the 0.1 unit the label is printed at, so rounding cannot push it out.
    room = math.floor((width - text_units(text)) * 10) / 10
    if right + LABEL_GAP <= room:
        return right + LABEL_GAP
    return max(0.0, min(end + LABEL_GAP, room))

RATIO_COLORS = {"eager": "bar-tenferro", "trace": "bar-tenferro-alt"}


def relative_interval(median: float, iqr: float | None, runs: int | None) -> tuple[float, float] | None:
    """Estimated 95% CI of a median, as multiplicative bounds around it."""
    if not iqr or not runs or median <= 0:
        return None
    tq = T_QUANTILE.get(runs)
    if tq is None:
        tq = 2.0 if runs >= 30 else 2.5
    se = tq * 1.253 * (iqr / 1.349) / (math.sqrt(runs) * median)
    return math.exp(-se), math.exp(se)


def case_points(rows: list[dict[str, Any]]) -> list[tuple[str, float, float | None]]:
    """Successful medians as (backend, median, iqr), references first."""
    points = []
    for row in rows:
        if row.get("status") != "ok" or row.get("median") is None:
            continue
        value = float(row["median"])
        if value <= 0:
            continue
        iqr = float(row["iqr"]) if row.get("iqr") else None
        points.append((str(row.get("backend")), value, iqr))
    references = sorted((p for p in points if not p[0].startswith("tenferro")), key=lambda p: p[1])
    tenferro = [p for p in points if p[0].startswith("tenferro")]
    return references + tenferro


def whisker(parts: list[str], x1: float, x2: float, y: float, height: float) -> None:
    """Thin black interval with caps and a white halo, quiet against the bars."""
    centre = y + height / 2
    parts.append(f'<line x1="{x1:.1f}" y1="{centre:.1f}" x2="{x2:.1f}" y2="{centre:.1f}" stroke="#ffffff" stroke-width="4"></line>')
    parts.append(f'<line x1="{x1:.1f}" y1="{centre:.1f}" x2="{x2:.1f}" y2="{centre:.1f}" stroke="#1b1f24" stroke-width="1"></line>')
    for x in (x1, x2):
        parts.append(f'<line x1="{x:.1f}" y1="{centre - 4:.1f}" x2="{x:.1f}" y2="{centre + 4:.1f}" stroke="#ffffff" stroke-width="3"></line>')
        parts.append(f'<line x1="{x:.1f}" y1="{centre - 4:.1f}" x2="{x:.1f}" y2="{centre + 4:.1f}" stroke="#1b1f24" stroke-width="1"></line>')


def svg_case_chart(
    rows: list[dict[str, Any]],
    unit: str,
    runs: int | None = None,
    baseline: dict[str, Any] | None = None,
    baseline_label: str = "PyTorch",
    *,
    suite_id: str | None = None,
) -> str:
    """Absolute medians for one case, on a log time axis.

    Bar length is the median time; the dashed line is the best reference.  A
    thin outlined whisker marks the estimated 95% CI from the case's ``runs``
    samples.  Tenferro arms are filled, reference arms are outlined, so a slow
    reference never dominates the picture.

    An arm that did not produce a number is listed under the bars as ``fail`` with
    its recorded reason: a failed arm never hides the arms that did run, and a
    failed arm is never silently absent either.
    """
    not_comparable_rows = [row for row in rows if is_not_comparable(row)]
    if not_comparable_rows:
        reason = next((str(row.get("reason") or "").strip() for row in not_comparable_rows if row.get("reason")), "")
        suffix = f": {esc(reason)}" if reason else ""
        return f'<p class="chart-legend">Marked <code>not comparable</code> and excluded from charts{suffix}</p>'
    excluded_jax_strided = any(
        layout_policy.is_jax_materialized_strided_read(
            str(row.get("case") or ""),
            str(row.get("backend") or ""),
            suite_id=suite_id,
            group=str(row.get("group") or ""),
        )
        for row in rows
        if row.get("status") == "ok" and row.get("median") is not None
    )
    points = case_points(rows)
    failed = non_ok_rows(rows)
    row_by_backend = {
        str(row.get("backend")): row
        for row in rows
        if row.get("status") == "ok" and row.get("median") is not None
    }
    if not points:
        if not failed:
            return '<p class="muted">No successful measurements.</p>'
        return (
            '<p class="chart-legend">No successful measurements. '
            + " · ".join(non_ok_badge(row) for row in failed)
            + "</p>"
        )
    reference = float(baseline["median"]) if baseline is not None else next(
        (value for backend, value, _ in points if not backend.startswith("tenferro")), None
    )
    values = [value for _, value, _ in points]
    low = math.log10(min(values) / 1.25)
    high = math.log10(max(values) * 1.25)
    span = high - low or 1.0

    def x_of(value: float) -> float:
        return BAR_LABEL_WIDTH + (math.log10(value) - low) / span * BAR_AREA_WIDTH

    note = ["bar = median time (log scale)", "shorter (left) is faster"]
    if reference is not None:
        note.append(f"dashed line = {baseline_label} ({fmt_median(reference, unit)})")
    if excluded_jax_strided:
        note.append("JAX ratio excluded (materialized .T buffer, not a strided view)")
    note_lines = wrap_clauses(note, BAR_CHART_WIDTH)
    top = 24 + (len(note_lines) - 1) * CHART_NOTE_LINE
    # A failed arm's reason is free text: a long one takes more lines of its row
    # instead of running past the chart's right edge, where the browser cuts it.
    fail_lines = []
    for row in failed:
        explanation = non_ok_explanation(row)
        fail_lines.append(
            wrap_line(
                non_ok_label(row) + (f" · {explanation}" if explanation else ""),
                BAR_CHART_WIDTH - BAR_LABEL_WIDTH - LABEL_GAP,
            )
        )
    rows_count = len(points) + sum(len(lines) for lines in fail_lines)
    height = rows_count * (BAR_HEIGHT + BAR_GAP) + top + 8
    parts = [
        f'<svg class="bars" viewBox="0 0 {BAR_CHART_WIDTH} {height}" '
        f'width="100%" role="img" aria-label="median by backend">'
    ]
    for index, line in enumerate(note_lines):
        parts.append(f'<text x="0" y="{10 + index * CHART_NOTE_LINE}" class="chart-note">{esc(line)}</text>')
    if reference is not None:
        parts.append(
            f'<line class="chart-reference" x1="{x_of(reference):.1f}" y1="{top - 6}" '
            f'x2="{x_of(reference):.1f}" y2="{height - 4}"></line>'
        )
    for index, (backend, value, iqr) in enumerate(points):
        y = index * (BAR_HEIGHT + BAR_GAP) + top
        end = x_of(value)
        width = max(2.0, end - BAR_LABEL_WIDTH)
        if backend.startswith("tenferro"):
            cls = "bar-tenferro" if "eager" in backend or "transpose" in backend else "bar-tenferro-alt"
        else:
            cls = "bar-reference"
        parts.append(f'<text x="0" y="{y + 9}" class="chart-label">{esc(backend)}</text>')
        parts.append(f'<rect x="{BAR_LABEL_WIDTH}" y="{y}" width="{width:.1f}" height="{BAR_HEIGHT}" class="{cls}"></rect>')
        label = fmt_median(value, unit)
        right = end
        interval = relative_interval(value, iqr, runs)
        if interval:
            x1, x2 = x_of(value * interval[0]), x_of(value * interval[1])
            whisker(parts, x1, x2, y, BAR_HEIGHT)
            right = max(right, x2)
        arm_r = row_by_backend.get(backend)
        if (
            reference is not None
            and backend.startswith("tenferro")
            and (baseline is None or (arm_r is not None and rows_comparable(arm_r, baseline, suite_id)))
        ):
            label += f" · {value / reference:.2f}x"
        x = value_label_x(end, right, label, BAR_CHART_WIDTH)
        parts.append(f'<text x="{x:.1f}" y="{y + 9}" class="chart-value">{esc(label)}</text>')
    line_index = len(points)
    for row, lines in zip(failed, fail_lines):
        y = line_index * (BAR_HEIGHT + BAR_GAP) + top
        parts.append(
            f'<text x="0" y="{y + 9}" class="chart-label">{esc(row.get("backend"))}</text>'
        )
        for offset, line in enumerate(lines):
            parts.append(
                f'<text x="{BAR_LABEL_WIDTH + LABEL_GAP}" '
                f'y="{y + offset * (BAR_HEIGHT + BAR_GAP) + 9}" class="chart-fail">{esc(line)}</text>'
            )
        line_index += len(lines)
    parts.append("</svg>")
    return "".join(parts)


def ratio_absolute(item: dict[str, Any], case: dict[str, Any], unit: str) -> str:
    """``contender / baseline`` medians, with the unit once for ms."""
    median = item.get("median")
    baseline = case.get("baseline_median")
    if median is None or baseline is None:
        return ""
    if unit == "ms":
        return f"{fmt_sig(median)} / {fmt_sig(baseline)} {unit}"
    return f"{fmt_sig(median)} {unit} / {fmt_sig(baseline)} {unit}"


def ratio_bar_label(item: dict[str, Any], case: dict[str, Any], unit: str) -> str:
    ratio = f'{item["ratio"]:.2f}x'
    if item.get("noisy"):
        # A spread-out cell is not a fact: keep the ratio but mark it indicative.
        ratio = f"~{ratio}"
    label = f'{item["label"]} {ratio}'
    absolute = ratio_absolute(item, case, unit)
    return f"{label} · {absolute}" if absolute else label


def noise_legend() -> str:
    return f"noisy = IQR/median > {noisy_iqr_ratio():g} (ratio is indicative)"


def bar_tooltip(item: dict[str, Any], case: dict[str, Any], baseline_label: str, unit: str) -> str:
    """Median and IQR of both sides, for the bar's hover text."""
    median = item.get("median")
    baseline = case.get("baseline_median")
    if median is None or baseline is None:
        return f'{item["label"]} {item["ratio"]:.2f}x of {baseline_label}'
    text = f'{item["label"]}: median {fmt_median(median, unit)}'
    if item.get("iqr") is not None:
        text += f" (IQR {fmt_median(float(item['iqr']), unit)})"
    text += f" vs {baseline_label} median {fmt_median(baseline, unit)}"
    if case.get("baseline_iqr") is not None:
        text += f" (IQR {fmt_median(float(case['baseline_iqr']), unit)})"
    return text


def measured_items(case: dict[str, Any], unit: str) -> tuple[list[tuple[str, str]], str]:
    """The case's measured arms as ``(backend, median)``, and why it has no ratio.

    A case whose baseline arm failed is not a case that measured nothing: its
    contender's median is printed here, next to the reason the baseline has no
    number.  Only a case with no ok measurement at all says so.
    """
    items = [
        (str(item["backend"]), fmt_median(item["median"], unit))
        for item in case.get("measured") or []
    ]
    if not items:
        return [], "no measurement was recorded as ok"
    if case.get("baseline_median") is None:
        return items, "but its baseline arm produced no number"
    if not case.get("contenders"):
        return items, "but no arm of it had a ratio against that baseline"
    return items, ""


def measured_note(case: dict[str, Any], unit: str) -> str:
    """The note as prose, for the no-ratio paragraph (HTML, so it wraps)."""
    items, reason = measured_items(case, unit)
    if not items:
        return reason
    text = "measured " + " · ".join(
        f"<code>{esc(backend)}</code> {esc(median)}" for backend, median in items
    )
    return f"{text}, {reason}" if reason else text


def wrap_line(text: str, units: float = CHART_TEXT_UNITS, px: float = CHART_FONT_PX) -> list[str]:
    """Split one chart line to ``units`` of width, at spaces where it can."""
    lines: list[str] = []
    line = ""
    for word in text.split(" "):
        while True:
            space = text_units(" ", px) if line else 0.0
            if text_units(line, px) + space + text_units(word, px) <= units:
                line = f"{line} {word}" if line else word
                break
            if text_units(word, px) <= units:
                lines.append(line)  # the word fits, so it starts the next line
                line = ""
                continue
            # A word wider than the whole column (a long backend name): break it.
            room = units - text_units(line, px) - space
            cut = 0
            while cut < len(word) and text_units(word[: cut + 1], px) <= room:
                cut += 1
            if cut == 0:
                lines.append(line)
                line = ""
                continue
            lines.append(f"{line} {word[:cut]}" if line else word[:cut])
            line, word = "", word[cut:]
    return lines + [line] if line else lines


def measured_lines(case: dict[str, Any], unit: str) -> list[str]:
    """The note as chart lines: one arm per line, because SVG text does not wrap.

    A four-arm case in a single ``<text>`` ran to x=1107 in the chart's fixed
    1060-unit viewport, so the browser cut the explanation off.
    """
    items, reason = measured_items(case, unit)
    if not items:
        return [reason]
    lines = [
        f'{"measured " if index == 0 else ""}{backend} {median}'
        for index, (backend, median) in enumerate(items)
    ]
    return lines + [reason] if reason else lines


def no_ratio_note(case: dict[str, Any], unit: str) -> str:
    """One case of the no-ratio paragraph: what it measured and what did not run."""
    text = f'<code>{esc(case["case"])}</code> {measured_note(case, unit)}'
    not_ok = [
        f'<span class="fail">{esc(item["label"])}</span> <code>{esc(item["backend"])}</code>'
        + (f' <span class="muted">{esc(item["reason"])}</span>' if item.get("reason") else "")
        for item in case.get("not_ok") or []
    ]
    if not_ok:
        text += "; not ok: " + " · ".join(not_ok)
    return text


def case_lines(case: dict[str, Any], unit: str) -> list[tuple[str, str]]:
    """The ``(class, text)`` lines drawn below a case's bars, cut to the column.

    The fail lines come first, then the measured note when the case has no bar.
    A reason or a backend name is free text, so one that does not fit the column
    takes another line instead of running past the chart's edge.
    """
    lines: list[tuple[str, str]] = []
    for bad in case.get("not_ok") or []:
        text = " · ".join(
            [str(bad["label"]), str(bad["backend"])]
            + ([str(bad["reason"])] if bad.get("reason") else [])
        )
        lines += [("chart-fail", part) for part in wrap_line(text)]
    if not case["contenders"] and case.get("measured"):
        for line in measured_lines(case, unit):
            lines += [("chart-value", part) for part in wrap_line(line)]
    return lines


def svg_ratio_chart(cases: list[dict[str, Any]], baseline_label: str, unit: str = "ms") -> str:
    """Per-case ratios for one suite, one bar per contender.

    Every bar is ``case median / baseline median``; the dashed line is the
    baseline (1.00x).  Tenferro arms are filled and the competitor arms are
    outlined white, so the reference arms recede.  Whiskers are the estimated
    ratio CI from the case's sample count.  Each bar also carries the two
    medians in ``unit`` (contender / baseline) and a tooltip with both IQRs, so
    a ratio can be read against the absolute time it came from.

    An arm that did not produce a number is drawn as a ``fail`` line under its
    case, never by dropping the case: a case with one failed arm and one measured
    arm keeps both.  A case that measured something but produced no ratio says so
    in its own line, whatever the other cases of the suite did.
    """
    rows = [
        case
        for case in cases
        if case["contenders"] or case.get("not_ok") or case.get("measured")
    ]
    if not rows:
        return ""
    ratios = [item["ratio"] for case in rows for item in case["contenders"]]
    if not ratios:
        # Nothing to plot: no case has both sides of a comparison.  Name what each
        # case did record — a measured median and the reason an arm has none — so
        # the paragraph never claims a number was not measured when it was.
        return (
            '<p class="chart-legend">No ratio could be computed: '
            + " · ".join(no_ratio_note(case, unit) for case in rows)
            + "</p>"
        )
    low = math.log10(min(ratios) / 1.15)
    high = math.log10(max(ratios) * 1.15)
    span = high - low or 1.0

    def x_of(value: float) -> float:
        return BAR_LABEL_WIDTH + (math.log10(value) - low) / span * BAR_AREA_WIDTH

    extra = [case_lines(case, unit) for case in rows]
    row_height = max(
        1,
        max(
            len(case["contenders"]) + len(lines)
            for case, lines in zip(rows, extra)
        ),
    ) * (BAR_HEIGHT + BAR_GAP) + 10
    # The legend is one definition per clause; it takes as many lines as the
    # chart's width needs, and the rows start below the last of them.
    legend = wrap_clauses(
        [
            f"bar = case median / {baseline_label} median",
            f"label = contender / {baseline_label}, {unit}",
            "dashed line = baseline (1.00x)",
            "log scale",
            "shorter (left) is faster",
            "whisker = estimated 95% CI",
            noise_legend(),
            "fail = that arm produced no number, so it has no bar",
        ],
        RATIO_CHART_WIDTH,
    )
    header = (len(legend) - 1) * CHART_NOTE_LINE
    height = len(rows) * row_height + 34 + header
    parts = [
        f'<svg class="bars" viewBox="0 0 {RATIO_CHART_WIDTH} {height}" '
        f'width="100%" role="img" aria-label="per-case ratio against {esc(baseline_label)}">'
    ]
    for index, line in enumerate(legend):
        parts.append(f'<text x="0" y="{10 + index * CHART_NOTE_LINE}" class="chart-note">{esc(line)}</text>')
    parity = x_of(1.0)
    parts.append(
        f'<line class="chart-reference" x1="{parity:.1f}" y1="{16 + header}" x2="{parity:.1f}" y2="{height - 4}"></line>'
    )
    y = 24 + header
    for case, lines in zip(rows, extra):
        parts.append(f'<text x="0" y="{y + 9}" class="chart-label">{esc(case["case"])}</text>')
        for index, item in enumerate(case["contenders"]):
            bar_y = y + index * (BAR_HEIGHT + BAR_GAP)
            end = x_of(item["ratio"])
            width = max(2.0, end - BAR_LABEL_WIDTH)
            title = f'<title>{esc(bar_tooltip(item, case, baseline_label, unit))}</title>'
            if item.get("kind") == "reference":
                parts.append(
                    f'<rect x="{BAR_LABEL_WIDTH}" y="{bar_y}" width="{width:.1f}" height="{BAR_HEIGHT}" '
                    f'fill="#ffffff" stroke="#1b1f24" stroke-width="1">{title}</rect>'
                )
            else:
                parts.append(
                    f'<rect x="{BAR_LABEL_WIDTH}" y="{bar_y}" width="{width:.1f}" height="{BAR_HEIGHT}" '
                    f'class="{RATIO_COLORS.get(item["label"], "bar-tenferro")}">{title}</rect>'
                )
            interval = item.get("interval")
            right = end
            if interval:
                x1, x2 = x_of(item["ratio"] * interval[0]), x_of(item["ratio"] * interval[1])
                whisker(parts, x1, x2, bar_y, BAR_HEIGHT)
                right = max(right, x2)
            label = ratio_bar_label(item, case, unit)
            x = value_label_x(
                end, right, label + (" noisy" if item.get("noisy") else ""), RATIO_CHART_WIDTH
            )
            parts.append(
                f'<text x="{x:.1f}" y="{bar_y + 9}" class="chart-value">'
                f'{esc(label)}'
                + ('<tspan class="chart-noisy"> noisy</tspan>' if item.get("noisy") else "")
                + "</text>"
            )
        for index, (css, text) in enumerate(lines, start=len(case["contenders"])):
            # A fail line names an arm that produced no number; the note beside it says
            # what was measured.  Both were cut to the column above, and the row was
            # sized from these same lines, so all of them stay inside the chart.
            parts.append(
                f'<text x="{BAR_LABEL_WIDTH}" y="{y + index * (BAR_HEIGHT + BAR_GAP) + 9}"'
                f' class="{css}">{esc(text)}</text>'
            )
        y += row_height
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Stylesheet
# ---------------------------------------------------------------------------

STYLESHEET = """
:root {
  --bg: #ffffff; --fg: #1b1f24; --muted: #59636e; --line: #d0d7de;
  --card: #f6f8fa; --link: #0969da; --accent: #0969da;
  --faster: #1a7f37; --parity: #57606a; --slower: #9a6700; --much-slower: #cf222e;
  --bar-tenferro: #0969da; --bar-tenferro-alt: #8250df; --bar-reference: #8c959f; --flag-bg: #fff1e5; --flag-fg: #953800;
  --stale-bg: #fff1e5; --stale-fg: #953800; --stale-line: #d4a72c;
  --fail-bg: #ffebe9; --fail-fg: #cf222e;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0d1117; --fg: #e6edf3; --muted: #9198a1; --line: #30363d;
    --card: #161b22; --link: #4493f8; --accent: #4493f8;
    --faster: #3fb950; --parity: #9198a1; --slower: #d29922; --much-slower: #f85149;
    --bar-tenferro: #4493f8; --bar-tenferro-alt: #a371f7; --bar-reference: #6e7681; --flag-bg: #3d1d00; --flag-fg: #ffa657;
    --stale-bg: #3d1d00; --stale-fg: #ffa657; --stale-line: #9e6a03;
    --fail-bg: #4c1114; --fail-fg: #ff7b72;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0 auto; padding: 1.5rem 1rem 4rem; max-width: 1080px;
  background: var(--bg); color: var(--fg);
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif; line-height: 1.5;
}
h1 { border-bottom: 2px solid var(--line); padding-bottom: .3rem; font-size: 1.6rem; }
h2 { margin-top: 2.2rem; font-size: 1.25rem; }
h3 { margin-top: 1.6rem; font-size: 1.05rem; }
a { color: var(--link); text-decoration: none; }
a:hover { text-decoration: underline; }
code { background: var(--card); padding: .1rem .3rem; border-radius: 4px; font-size: .9em; }
.muted { color: var(--muted); }
.notice {
  background: var(--card); border-left: 4px solid var(--accent);
  padding: .7rem 1rem; margin: 1rem 0; border-radius: 0 6px 6px 0;
}
.profile-card { border: 1px solid var(--line); border-radius: 8px; padding: 1rem; margin: 1.2rem 0; }
.profile-head { display: flex; flex-wrap: wrap; gap: .4rem 1.2rem; color: var(--muted); font-size: .9rem; }
.profile-head strong { color: var(--fg); }
table { border-collapse: collapse; width: 100%; margin: .8rem 0; font-size: .92rem; }
th, td { border: 1px solid var(--line); padding: .4rem .55rem; text-align: left; vertical-align: top; }
th { background: var(--card); position: sticky; top: 0; z-index: 1; }
thead th { position: sticky; top: 0; }
.table-wrap { overflow-x: auto; }
.ratio { display: inline-block; font-variant-numeric: tabular-nums; font-weight: 600; }
.ratio-faster { color: var(--faster); }
.ratio-parity { color: var(--parity); }
.ratio-slower { color: var(--slower); }
.ratio-much-slower { color: var(--much-slower); }
.ratio-count { color: var(--muted); font-size: .8rem; margin-left: .3rem; }
.flag {
  display: inline-block; background: var(--flag-bg); color: var(--flag-fg);
  border-radius: 999px; padding: 0 .5rem; font-size: .78rem; margin: 0 .15rem .15rem 0;
}
.not-measured { color: var(--muted); font-weight: 600; }
.stale, .fail, .stale-count {
  display: inline-block; border-radius: 999px; padding: 0 .5rem;
  font-size: .78rem; font-weight: 600; white-space: nowrap;
}
.stale { background: var(--stale-bg); color: var(--stale-fg); border: 1px solid var(--stale-line); }
.fail { background: var(--fail-bg); color: var(--fail-fg); }
.stale-count { color: var(--stale-fg); font-weight: 600; }
.collected { color: var(--muted); font-variant-numeric: tabular-nums; }
.chart-fail { font-size: 11px; fill: var(--fail-fg); font-weight: 600; font-family: inherit; }
.bars { display: block; max-width: 100%; height: auto; margin: .4rem 0 1.2rem; }
.chart-label { font-size: 11px; fill: var(--fg); font-family: inherit; }
.chart-value { font-size: 11px; fill: var(--muted); font-family: inherit;
  paint-order: stroke; stroke: var(--bg); stroke-width: 3px; stroke-linejoin: round; }
.chart-noisy { fill: var(--much-slower); font-weight: 600; }
.chart-note { font-size: 10px; fill: var(--muted); font-family: inherit; }
.chart-reference { stroke: var(--fg); stroke-width: 1; stroke-dasharray: 4 3; opacity: .5; }
.chart-legend { color: var(--muted); font-size: .9rem; margin: .2rem 0 .8rem; }
.bar-tenferro { fill: var(--bar-tenferro); }
.bar-tenferro-alt { fill: var(--bar-tenferro-alt); }
.bar-reference { fill: #ffffff; stroke: var(--fg); stroke-width: 1; }
.bar-faster { fill: var(--faster); }
.bar-parity { fill: var(--parity); }
.bar-slower { fill: var(--slower); }
.bar-much-slower { fill: var(--much-slower); }
.legend { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: .8rem 1rem; margin: 1rem 0; }
.legend h2 { margin: .1rem 0 .5rem; font-size: 1rem; }
.legend dl { display: grid; grid-template-columns: max-content 1fr; gap: .25rem .9rem; margin: 0; font-size: .9rem; }
.legend dt { font-weight: 600; }
.legend dd { margin: 0; color: var(--muted); }
details { border: 1px solid var(--line); border-radius: 8px; padding: .6rem .9rem; margin: 1rem 0; }
summary { cursor: pointer; font-weight: 600; }
details.diag { background: var(--card); }
footer { margin-top: 3rem; font-size: .85rem; color: var(--muted); border-top: 1px solid var(--line); padding-top: 1rem; }
.family-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 1rem; margin: 2rem 0; }
.family-card { display: block; border: 1px solid var(--line); border-radius: 10px; padding: 1.2rem; background: var(--card); color: var(--fg); }
.family-card:hover { border-color: var(--accent); text-decoration: none; }
.family-card h2 { margin: 0 0 .4rem; font-size: 1.4rem; }
.family-card h3 { margin: 0 0 .4rem; font-size: 1.15rem; }
.family-card p { margin: .2rem 0; }
.family-card .facts { color: var(--muted); font-size: .9rem; }
.hosted-section { margin-top: 2.5rem; padding-top: 1.5rem; border-top: 2px dashed var(--line); }
.hosted-card { border-style: dashed; }
.badge-reference {
  display: inline-block; border-radius: 999px; padding: .05rem .55rem;
  font-size: .75rem; font-weight: 600; vertical-align: middle; margin-left: .4rem;
  background: var(--stale-bg); color: var(--stale-fg); border: 1px solid var(--stale-line);
}
.trend svg { display: block; max-width: 100%; height: auto; margin: .4rem 0 1rem; }
.suite-block { margin: 1rem 0; }
.suite-block > summary { font-size: 1rem; }
@media (max-width: 640px) {
  body { padding: 1rem .6rem 3rem; }
  th, td { padding: .35rem .4rem; font-size: .85rem; }
}
"""


def page(title: str, body: str, *, description: str = "", extra_css: str = "") -> str:
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n'
        '  <meta charset="UTF-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
        f"  <title>{esc(title)}</title>\n"
        + (f'  <meta name="description" content="{esc(description)}">\n' if description else "")
        + f"  <style>{STYLESHEET}{extra_css}</style>\n"
        "</head>\n<body>\n"
        f"{body}\n"
        "</body>\n</html>\n"
    )


# ---------------------------------------------------------------------------
# Landing page
# ---------------------------------------------------------------------------

def ordered_profiles(profiles: Iterable[str]) -> list[str]:
    known = [profile for profile in PROFILE_ORDER if profile in profiles]
    known.extend(sorted(profile for profile in profiles if profile not in PROFILE_ORDER))
    return known


def profile_header(profile: str, summaries: dict[tuple[str, str], dict[str, Any]], maintained: list[tuple[str, str, Path]]) -> str:
    documents = [summaries[key] for key in summaries if key[0] == profile]
    hardware = None
    for document in documents:
        hardware = hardware or hardware_name(document)
    revisions = revision_label(documents)
    pieces = [f"<strong>{esc(profile)}</strong>"]
    if hardware:
        pieces.append(f"hardware: {esc(hardware)}")
    pieces.extend(collection_head_spans(documents, collection_reference(documents)))
    if revisions:
        pieces.append(f"tenferro: {revisions}")
    if not documents:
        pieces.append('<span class="muted">no machine-readable summary</span>')
    return '<div class="profile-head">' + "".join(f"<span>{piece}</span>" for piece in pieces) + "</div>"


@dataclass
class CaseView:
    """One measured workload: the unit that is never averaged with another."""

    case: str
    group: str
    regime: str
    runs: int | None
    rows: list[dict[str, Any]]
    family: str | None = None
    elements: int | None = None
    measure: str | None = None
    provisional: bool = False
    # True when no suite manifest has an entry for this measured case, so its
    # regime is a documented fallback (latency) and no floor applies (#383).
    undeclared: bool = False


@dataclass
class SuiteView:
    profile: str
    suite_id: str
    report: Path
    document: dict[str, Any] | None
    cases: list[CaseView]
    provenance: dict[str, Any] | None = None

    def regime_cases(self, regime: str) -> list[CaseView]:
        return [case for case in self.cases if case.regime == regime]


def load_provenance(report: Path, profile: str, suite_id: str) -> dict[str, Any] | None:
    path = report.with_suffix(".provenance.json")
    if not path.exists():
        return None
    document = json.loads(path.read_text(encoding="utf-8"))
    if (document.get("schema_version") != 1 or document.get("target_profile") != profile
            or document.get("suite_id") != suite_id):
        raise ValueError(f"Invalid accepted-result provenance: {path}")
    # A receipt a runner wrote records the published page, not a source run, so
    # only the driver's receipts carry the run identity that is checked here.
    source = document.get("source")
    if source is not None:
        if not isinstance(source, dict) or source.get("repository") != "tensor4all/tenferro-benchmark":
            raise ValueError(f"Unexpected provenance repository: {path}")
        for key in ("run_id", "run_attempt", "artifact_id"):
            if type(source.get(key)) is not int or source[key] < 1:
                raise ValueError(f"Invalid provenance source identity: {path}")
    for candidate in (report, report.with_suffix(".summary.json")):
        relative = f"result/{profile}/{candidate.parent.name}/{candidate.name}"
        expected = document["files"].get(relative)
        if not expected or hashlib.sha256(candidate.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Accepted report differs from provenance: {candidate}")
    return document


def is_hosted(view: SuiteView) -> bool:
    source = (view.provenance or {}).get("source", {})
    return source.get("workflow_path") in {
        ".github/workflows/benchmark-nightly-linux-cpu.yml",
        ".github/workflows/benchmark-nightly-mac-cpu.yml",
    }


def render_provenance(view: SuiteView) -> str:
    if not view.provenance:
        return '<p class="muted">Legacy report: ingestion provenance is unrecorded; no raw artifact is inferred.</p>'
    receipt = view.report.with_suffix(".provenance.json").name
    source = view.provenance.get("source")
    if not source:
        return (
            '<div class="notice"><strong>Published result.</strong> '
            'Rendered from the committed run record; no source run identity is recorded. '
            f'<a href="{esc(receipt)}">provenance and SHA-256 digests</a>.</div>'
        )
    run_url = f"https://github.com/tensor4all/tenferro-benchmark/actions/runs/{source['run_id']}"
    artifact_url = f"{run_url}/artifacts/{source['artifact_id']}"
    return (
        '<div class="notice"><strong>Accepted result provenance.</strong> '
        f'<a href="{run_url}">Source run {source["run_id"]}, attempt {source["run_attempt"]}</a> · '
        f'<a href="{artifact_url}">raw artifact {source["artifact_id"]}</a> · '
        f'<a href="{esc(receipt)}">provenance and SHA-256 digests</a>. '
        f'Raw artifacts have finite retention; this artifact download availability ends at {esc(source["expires_at"])} '
        '(GitHub access required). Expired artifacts are not replaced by another run.</div>'
    )


# ---------------------------------------------------------------------------
# Accepted-run status: partial runs, non-ok cases, campaign coverage
# ---------------------------------------------------------------------------

CASE_OUTCOME_KINDS = ("failed", "skipped", "unsupported")


def receipt_case_outcomes(view: SuiteView) -> dict[str, list[tuple[str, str]]]:
    """Non-ok case names per category, as ``[(suite_id, case)]``.

    Distinct names come from the recorded case list, never from the backend or
    thread row count.  A legacy receipt without the field (or a report with no
    receipt at all) derives them from its summary rows, so old results stay
    readable.
    """
    recorded = (view.provenance or {}).get("case_outcomes")
    if isinstance(recorded, dict):
        outcomes = recorded
    elif view.document:
        outcomes = case_outcomes(view.document.get("rows") or [])
    else:
        outcomes = {}
    result: dict[str, list[tuple[str, str]]] = {}
    for kind in CASE_OUTCOME_KINDS:
        names = sorted({str(name) for name in (outcomes.get(kind) or {}).get("cases") or []})
        if names:
            result[kind] = [(view.suite_id, name) for name in names]
    return result


def aggregate_case_outcomes(views: Iterable[SuiteView]) -> dict[str, list[tuple[str, str]]]:
    """Outcomes across suites, keyed by ``(suite, case)`` so suites never dedup each other."""
    collected: dict[str, set[tuple[str, str]]] = {kind: set() for kind in CASE_OUTCOME_KINDS}
    for view in views:
        for kind, pairs in receipt_case_outcomes(view).items():
            collected[kind].update(pairs)
    return {kind: sorted(collected[kind]) for kind in CASE_OUTCOME_KINDS if collected[kind]}


def outcome_counts(outcomes: dict[str, list[tuple[str, str]]]) -> str:
    """Compact counts for a card or profile line, using the same case unit as details."""
    return " · ".join(
        f"{len(outcomes[kind])} case{'s' if len(outcomes[kind]) != 1 else ''} {kind}"
        for kind in CASE_OUTCOME_KINDS if outcomes.get(kind)
    )


def render_case_outcomes(
    outcomes: dict[str, list[tuple[str, str]]], qualified: bool = True
) -> str:
    """Counts with the escaped case names behind them, one collapsible block per category.

    The count is a summary, never a substitute for the row: every listed case keeps
    its row in its suite's case table, where the failed backend and the reason are
    named next to the arms that did run.
    """
    blocks = []
    for kind in CASE_OUTCOME_KINDS:
        pairs = outcomes.get(kind) or []
        if not pairs:
            continue
        items = "".join(
            f"<li><code>{esc(case)}</code>"
            + (f' <span class="muted">{esc(suite)}</span>' if qualified else "")
            + "</li>"
            for suite, case in pairs
        )
        blocks.append(
            f'<details class="outcomes"><summary>{len(pairs)} case'
            f'{"s" if len(pairs) != 1 else ""} {kind}</summary><ul>{items}</ul></details>'
        )
    if not blocks:
        return ""
    hint = (
        '<p class="chart-legend">A non-ok case keeps its row: its suite table names the '
        'failed backend, the reason and <span class="fail">fail</span>, and the arms that did '
        "run keep their numbers.</p>"
        if qualified
        else ""
    )
    return '<div class="notice"><strong>Non-ok cases.</strong> ' + "".join(blocks) + hint + "</div>"


def partial_run_reason(view: SuiteView) -> str | None:
    """Why an accepted run is partial; ``None`` for a complete or legacy receipt.

    A failed source workflow is a run state, not a failed case, so it never adds
    a case to the outcome counts.
    """
    receipt = view.provenance or {}
    if (receipt.get("source") or {}).get("conclusion") == "failure":
        return "source workflow failed"
    if receipt.get("status") == "partial":
        return "accepted with non-ok cases or suites missing from the run"
    return None


def partial_run_count(views: Iterable[SuiteView]) -> int:
    return len({(view.profile, view.provenance['source']['run_id'], view.provenance['source']['run_attempt'])
                for view in views if partial_run_reason(view)})


def render_partial_run(reason: str | None) -> str:
    if not reason:
        return ""
    return (
        '<p class="notice"><strong>Partial run</strong> &middot; ' + esc(reason)
        + ". The numbers below are the accepted measurements; a missing case is not a "
        "failed case.</p>"
    )


def receipt_order_key(receipt: dict[str, Any]) -> tuple:
    """Ingestion's acceptance order: collection time, then the source run identity."""
    source = receipt.get("source") or {}
    numbers = [source.get(key) if type(source.get(key)) is int else 0
               for key in ("run_id", "run_attempt", "artifact_id")]
    collected = datetime.fromisoformat(receipt['collected_at'].replace('Z', '+00:00'))
    return (collected.astimezone(timezone.utc), *numbers)


def latest_campaigns(views: Iterable[SuiteView]) -> dict[str, dict[str, Any]]:
    """The latest accepted receipt per profile: the campaign that defines current coverage.

    A receipt without ``source`` records a runner's publish, not a campaign: it has
    no run identity and no ``missing_suites``, so counting it would hide the suites
    the last real campaign did not collect. A publish that overwrote a campaign's
    receipt carries that campaign under ``campaign`` (``result_ingestion`` copies it
    before replacing the page), so the coverage inventory outlives the page.
    """
    latest: dict[str, tuple[tuple, dict[str, Any]]] = {}
    for view in views:
        receipt = view.provenance or {}
        if not receipt.get("source"):
            carried = receipt.get("campaign")
            if not isinstance(carried, dict) or not carried.get("source"):
                continue
            receipt = carried
        key = receipt_order_key(receipt)
        if view.profile not in latest or key > latest[view.profile][0]:
            latest[view.profile] = (key, receipt)
    return {profile: receipt for profile, (_key, receipt) in latest.items()}


def campaign_missing_suites(views: Iterable[SuiteView]) -> dict[str, list[str]]:
    """Suites the latest accepted campaign of each profile declared missing."""
    missing: dict[str, list[str]] = {}
    for profile, receipt in latest_campaigns(views).items():
        names = {str(name) for name in receipt.get("missing_suites") or []}
        # The suite carrying the campaign receipt was produced by that campaign.
        names.discard(str(receipt.get("suite_id")))
        if names:
            missing[profile] = sorted(names)
    return missing


def coverage_gap(
    view: SuiteView, campaigns: dict[str, dict[str, Any]]
) -> dict[str, Any] | None:
    """The latest campaign of this suite's profile that did not produce it."""
    receipt = campaigns.get(view.profile)
    if not receipt or view.suite_id not in {str(name) for name in receipt.get("missing_suites") or []}:
        return None
    own = (view.provenance or {}).get("source") or {}
    source = receipt.get("source") or {}
    if (own.get("run_id"), own.get("run_attempt")) == (source.get("run_id"), source.get("run_attempt")):
        return None
    return receipt


def render_coverage_notice(missing: dict[str, list[str]]) -> str:
    """Published suites the latest accepted campaign of a profile did not produce."""
    if not missing:
        return ""
    blocks = []
    for profile in ordered_profiles(missing):
        names = missing[profile]
        items = "".join(f"<li><code>{esc(name)}</code></li>" for name in names)
        blocks.append(
            f'<details class="coverage"><summary>{esc(profile)}: {len(names)} suite'
            f'{"s" if len(names) != 1 else ""} not in the latest campaign</summary>'
            "<p>A suite listed here keeps its earlier published result if one exists.</p>"
            f"<ul>{items}</ul></details>"
        )
    return (
        '<div class="notice"><strong>Coverage.</strong> The latest accepted campaign of a profile '
        "did not produce every expected suite; older results are retained, never deleted."
        + "".join(blocks) + "</div>"
    )


def render_suite_coverage(view: SuiteView, campaign: dict[str, Any]) -> str:
    source = campaign.get("source") or {}
    collected = str(campaign.get("collected_at") or "")[:10]
    return (
        '<p class="notice"><strong>Not in the latest campaign.</strong> The latest accepted '
        f'{esc(view.profile)} campaign (run {esc(source.get("run_id"))}, collected '
        f'{esc(collected)}) did not produce <code>{esc(view.suite_id)}</code>. The report '
        "below is retained from an earlier accepted run.</p>"
    )


def build_suite_views(
    reports: list[tuple[str, str, Path]],
    summaries: dict[tuple[str, str], dict[str, Any]],
    metadata: dict[str, dict[str, Any]],
) -> list[SuiteView]:
    views: list[SuiteView] = []
    for profile, suite_id, report in reports:
        document = summaries.get((profile, suite_id))
        cases: list[CaseView] = []
        if document:
            for (case, group), rows in sorted(grouped_workloads(document).items()):
                meta = case_meta(metadata, suite_id, case)
                if not meta["declared"] and regime_policy.is_policed(suite_id):
                    # A policed manifest is expected to declare every measured
                    # case it produces; one it does not declare is a manifest
                    # bug, and it cannot be published as throughput either,
                    # because that claim needs a basis and a floor (#383).
                    raise SystemExit(
                        f"{suite_id}: measured case {case!r} declares no regime. "
                        "The suite manifest has no entry for it; add the case with "
                        "`regime: throughput|latency` (or `defaults.regime` to the "
                        "suite) before publishing."
                    )
                provisional = not meta["regime"]
                if provisional:
                    # A measured GPU case must say which page it belongs to: the
                    # GPU manifests are policed, so a case they declare without a
                    # regime (or a GPU suite with no manifest) is a manifest bug.
                    # A CPU report-only view keeps its pre-rule placement and the
                    # page says it is provisional (docs/regime-floors.md).
                    if regime_policy.is_policed(suite_id):
                        raise SystemExit(
                            f"{suite_id}: measured case {case!r} declares no regime. "
                            "Add `regime: throughput|latency` to the case (or "
                            "`defaults.regime` to the suite) before publishing."
                        )
                    meta = {**meta, "regime": THROUGHPUT}
                cases.append(
                    CaseView(
                        case=case,
                        group=group,
                        regime=str(meta["regime"]),
                        runs=case_runs(metadata, suite_id, case),
                        rows=rows,
                        family=meta["family"],
                        elements=meta["elements"],
                        measure=meta["measure"],
                        provisional=provisional,
                        undeclared=not meta["declared"],
                    )
                )
        views.append(SuiteView(profile, suite_id, report, document, cases, load_provenance(report, profile, suite_id)))
    return views


def ok_row(rows: list[dict[str, Any]], backends: Iterable[str]) -> dict[str, Any] | None:
    candidates = [
        row
        for row in rows
        if row.get("backend") in backends
        and row.get("status") == "ok"
        and row.get("median") is not None
        and not is_not_comparable(row)
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda row: float(row["median"]))


def case_baseline(
    case: CaseView,
    suite_id: str,
    reference_map: dict[str, list[str]],
    grouped: dict[str, list[dict[str, Any]]],
) -> tuple[str, dict[str, Any] | None]:
    """Return (label, baseline row) for one case.

    PyTorch is the baseline wherever it was measured; otherwise the case's
    declared reference arm (perf issues); otherwise the best measured competitor.
    """
    if any(is_not_comparable(row) for row in case.rows):
        return "", None
    row = ok_row(case.rows, PYTORCH_BACKENDS)
    if row is not None:
        return "PyTorch", row
    reference_rows: list[dict[str, Any]] = []
    for reference_case in reference_map.get(case.case, []):
        reference_rows.extend(grouped.get(reference_case, []))
    row = ok_row(reference_rows, {str(item.get("backend")) for item in reference_rows})
    if row is not None:
        return "declared reference", row
    others = {
        str(item.get("backend"))
        for item in case.rows
        if not is_tenferro(item)
        and not layout_policy.is_jax_materialized_strided_read(
            str(item.get("case") or case.case),
            str(item.get("backend") or ""),
            suite_id=suite_id,
            group=str(item.get("group") or case.group),
        )
    }
    row = ok_row(case.rows, others)
    if row is not None:
        return "best reference", row
    return "", None


def ratio_interval(
    contender: dict[str, Any],
    baseline: dict[str, Any],
    runs: int | None,
) -> tuple[float, float] | None:
    numerator = relative_interval(float(contender["median"]), contender.get("iqr"), runs)
    denominator = relative_interval(float(baseline["median"]), baseline.get("iqr"), runs)
    if not numerator or not denominator:
        return None
    return numerator[0] / denominator[1], numerator[1] / denominator[0]


def case_ratio_row(
    case: CaseView,
    suite_id: str,
    reference_map: dict[str, list[str]],
    grouped: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Per-case contender ratios against the case baseline."""
    label, baseline = case_baseline(case, suite_id, reference_map, grouped)
    item: dict[str, Any] = {
        "case": case.case,
        "baseline": label,
        "contenders": [],
        # A case keeps every arm it recorded: a failed arm becomes a ``fail`` line
        # in the chart instead of removing the case from it.
        "not_ok": [
            {
                "backend": str(row.get("backend")),
                "status": row_status(row),
                "label": non_ok_label(row),
                "reason": non_ok_explanation(row),
            }
            for row in non_ok_rows(case.rows)
        ],
        # Every ok measurement of the case, whether or not it became a bar: a case
        # whose baseline failed still recorded the medians its own arms produced.
        # Rows marked 'not comparable' are left out of the charts (#628).
        "measured": [
            {"backend": str(row.get("backend")), "median": float(row["median"])}
            for row in case.rows
            if row_status(row) == "ok"
            and row.get("median") is not None
            and not is_not_comparable(row)
        ],
    }
    if baseline is None:
        return item
    baseline_median = float(baseline["median"])
    item["baseline_median"] = baseline_median
    item["baseline_iqr"] = baseline.get("iqr")
    item["baseline_iqr_share"] = iqr_share(baseline)
    noisy_limit = noisy_iqr_ratio()
    rule = next(
        (rule for rule in ratio_rules_for(suite_id) if not rule.per_case_reference),
        None,
    )
    seen: set[str] = set()
    contenders: list[tuple[str, dict[str, Any], str]] = []
    if rule is not None:
        for arm in rule.arms:
            row = ok_row(case.rows, arm.backends)
            if row is not None:
                contenders.append((arm.label, row, "tenferro"))
    else:
        for row in case.rows:
            if is_tenferro(row) and row.get("status") == "ok" and row.get("median") is not None:
                contenders.append((str(row.get("backend")), row, "tenferro"))
    for vendor, backends in (("JAX", JAX_BACKENDS), ("cuTENSOR", {"cutensor"})):
        row = ok_row(case.rows, backends)
        if row is not None and row is not baseline:
            contenders.append((vendor, row, "reference"))
    for name, row, kind in contenders:
        if name in seen:
            continue
        if not rows_comparable(row, baseline, suite_id):
            continue
        seen.add(name)
        ratio = float(row["median"]) / baseline_median
        share = iqr_share(row)
        item["contenders"].append(
            {
                "label": name,
                "kind": kind,
                "ratio": ratio,
                "median": float(row["median"]),
                "iqr": row.get("iqr"),
                "iqr_share": share,
                # Either side being spread out makes the ratio indicative only.
                "noisy": max(
                    (value for value in (share, item["baseline_iqr_share"]) if value is not None),
                    default=0.0,
                )
                > noisy_limit,
                "interval": ratio_interval(row, baseline, case.runs),
            }
        )
    return item


def case_sort_ratio(item: dict[str, Any]) -> float:
    """Best tenferro ratio in a case, used to put the good cases on top."""
    tenferro = [c["ratio"] for c in item["contenders"] if c.get("kind") == "tenferro"]
    values = tenferro or [c["ratio"] for c in item["contenders"]]
    return min(values) if values else float("inf")


def suite_baseline_label(cases: list[CaseView], suite_id: str, reference_map: dict[str, list[str]], grouped: dict[str, list[dict[str, Any]]]) -> str:
    counts: dict[str, int] = {}
    for case in cases:
        label = case_baseline(case, suite_id, reference_map, grouped)[0]
        if label:
            counts[label] = counts.get(label, 0) + 1
    if not counts:
        return "baseline"
    return max(counts, key=lambda label: counts[label])


def how_to_read() -> str:
    """Plain-language legend shared by the CPU and GPU pages."""
    return (
        '<section class="legend"><h2>How to read</h2><dl>'
        "<dt>1.02x</dt><dd>this case's median divided by the baseline median. "
        "Below 1.00x is faster, above is slower. <strong>We never average cases</strong>: "
        "a 32x32 batched matmul and a 3072 matmul are different workloads.</dd>"
        "<dt>baseline</dt><dd>PyTorch wherever the suite measured it; otherwise the case's "
        "declared reference arm. The dashed line is that baseline at 1.00x.</dd>"
        "<dt>bars</dt><dd>tenferro eager (blue) and trace (purple) are filled; PyTorch, JAX and "
        "cuTENSOR bars are outlined white so the reference arms stay quiet.</dd>"
        "<dt>whisker</dt><dd>estimated 95% CI of the median from the case's measured runs "
        "(IQR and sample count). A difference smaller than the whisker is not established "
        "by this run.</dd>"
        "<dt>noisy</dt><dd>a cell whose IQR is more than "
        f"{noisy_iqr_ratio():g} of its own median. Its ratio is marked "
        "<code>~</code> and badged as indicative: the run-to-run spread is too large for "
        "the ratio to be read as a fact.</dd>"
        "<dt>regimes</dt><dd>throughput-regime results and latency/overhead results are "
        "on separate pages and are never mixed. A regime is a workload class, not a measured "
        "compute- or bandwidth-bound classification, and a small workload is not evidence of "
        "slow compute.</dd>"
        "<dt>collected</dt><dd>each suite block carries the date its suite was collected and "
        "how many days older than the newest collection on the page that is; more than "
        f"{STALE_AFTER_DAYS} days is badged <span class=\"stale\">stale</span>. Blocks are not "
        "the same age: read a block's numbers against its own date.</dd>"
        "<dt>fail</dt><dd>an arm that produced no number keeps its row and is marked "
        "<span class=\"fail\">fail</span> with the recorded reason. The other arms of the same "
        "case keep their numbers, so one failed backend never hides a measured one.</dd>"
        "</dl></section>"
    )


def family_notice(family: str, cases: list[CaseView]) -> str:
    """The throughput page's banner, generated from the cases it actually shows.

    The old banner promised "throughput-regime cases only" while the page also
    held 1k-element and 256² cases, because an undeclared suite defaulted to
    throughput.  The banner now states the sizes of the cases rendered under it,
    and says so plainly when the page has no throughput case at all.
    """
    label = FAMILY_LABEL[family]
    latency_link = 'the <a href="latency/index.html">latency page</a>'
    if not cases:
        return (
            f'<p class="notice"><strong>No throughput-regime {esc(label)} case.</strong> '
            "Every maintained case on this page measures per-call latency or overhead; "
            f"those results are on {latency_link}.</p>"
        )
    count = len(cases)
    noun = "case" if count == 1 else "cases"
    sizes = regime_policy.describe_sizes(case.elements for case in cases)
    # The floor sentence is derived from the rows, never asserted (#383).  A row
    # with no declared working set (or a family with no documented floor) has no
    # floor to be above, and the banner says how many those are instead of
    # claiming the whole page cleared one.
    unfloored = [
        case
        for case in cases
        if case.elements is None or case.family not in regime_policy.FAMILY_FLOORS
    ]
    floored = [case for case in cases if case not in unfloored]
    above = [
        case
        for case in floored
        if case.elements >= regime_policy.FAMILY_FLOORS[case.family].elements
    ]
    below = [case for case in floored if case not in above]
    text = (
        f'<p class="notice"><strong>Throughput-regime {esc(label)} cases only.</strong> '
        f"The {count} {noun} on this page declare working sets {sizes}"
    )
    if not unfloored and not below:
        text += ", each at or above its family floor"
    else:
        if above:
            text += f", {len(above)} of them at or above their family floor"
        if unfloored:
            verb = "carries" if len(unfloored) == 1 else "carry"
            text += (
                f"; {len(unfloored)} {verb} no family floor because the declared "
                "working set is unknown or the family has none"
            )
        if below:
            verb = "sits" if len(below) == 1 else "sit"
            text += f"; {len(below)} {verb} below the family floor"
    text += f". Per-call latency and overhead results are on {latency_link}.</p>"
    return text


COMMIT_DATE_CACHE: dict[tuple[str, str], str | None] = {}


def git_commit_date(git_repo: Path | None, path: Path) -> str | None:
    """The commit date (UTC day) of ``path``, read from git history only.

    A checkout stamps every file with the checkout time, so a modification time is
    not a collection date; the commit that added the report is the closest recorded
    evidence.  The caller labels it an estimate.
    """
    if git_repo is None:
        return None
    try:
        relative = path.resolve().relative_to(git_repo.resolve()).as_posix()
    except (OSError, ValueError):
        return None
    key = (str(git_repo.resolve()), relative)
    if key not in COMMIT_DATE_CACHE:
        value = None
        try:
            completed = subprocess.run(
                ["git", "-C", str(git_repo), "log", "-1", "--format=%cs", "--", relative],
                capture_output=True, text=True, timeout=10, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            value = None
        else:
            candidate = completed.stdout.strip()
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", candidate or ""):
                value = candidate
        COMMIT_DATE_CACHE[key] = value
    return COMMIT_DATE_CACHE[key]


def diagnostic_date_label(view: SuiteView, git_repo: Path | None) -> str:
    """How a diagnostic report's collection date is known, or why it is not.

    ``collection date unrecorded`` on its own reads as "unknown, and nobody can say
    why".  These reports predate the summary sidecar, which is the only place a
    collection timestamp is written, so the label names that and then gives the best
    recorded evidence (the run stamp in the report body, else the commit date) as an
    explicit estimate.
    """
    collected = parse_timestamp((view.document or {}).get("timestamp"))
    if collected is not None:
        return f"collected {day_label(collected)}"
    reason = (
        "no collection date recorded: this report has no summary sidecar, which is where "
        "the collection timestamp is written"
        if not view.document
        else "no collection date recorded: its summary sidecar carries no timestamp"
    )
    stamp = report_run_stamp(view.report)
    if stamp:
        return f"{reason} · estimated {stamp} from the run stamp in the report"
    committed = git_commit_date(git_repo, view.report)
    if committed:
        return f"{reason} · estimated {committed} from its commit date"
    return reason


def render_diagnostics(
    views: list[SuiteView], prefix: str, git_repo: Path | None = None
) -> str:
    diagnostics = [view for view in views if (view.profile, view.suite_id) not in MAINTAINED]
    if not diagnostics:
        return ""
    unrecorded = sum(
        1 for view in diagnostics
        if parse_timestamp((view.document or {}).get("timestamp")) is None
    )
    groups = []
    for profile in ordered_profiles({view.profile for view in diagnostics}):
        rows = []
        for view in sorted((v for v in diagnostics if v.profile == profile), key=lambda v: v.suite_id):
            date_label = diagnostic_date_label(view, git_repo)
            suite_dir = view.suite_id.split("/", 1)[0]
            href = f"{prefix}{profile}/{suite_dir}/{view.report.stem}.html"
            rows.append(
                f'<li><a href="{esc(href)}"><code>{esc(view.suite_id)}</code></a> '
                f'<span class="muted">({esc(date_label)})</span></li>'
            )
        groups.append(f"<h3>{esc(profile)}</h3><ul>" + "".join(rows) + "</ul>")
    legend = ""
    if unrecorded:
        legend = (
            f'<p class="chart-legend">{unrecorded} of these {len(diagnostics)} reports carry no '
            "recorded collection date: the date is written to the machine-readable summary "
            "sidecar, and these reports have none. Where the report body or its commit names a "
            "run, that date is shown and marked estimated; it is never used as a measurement "
            "date anywhere else on the site.</p>"
        )
    return (
        f'<details class="diag"><summary>Diagnostic reports ({len(diagnostics)})</summary>'
        + legend
        + "".join(groups)
        + "</details>"
    )


def family_facts(views: list[SuiteView]) -> dict[str, Any]:
    maintained = [v for v in views if (v.profile, v.suite_id) in MAINTAINED]
    docs = [v.document for v in maintained if v.document]
    hardware = next((hardware_name(doc) for doc in docs if hardware_name(doc)), None)
    days = collection_days(docs)
    reference = collection_reference(docs)
    commit = next((str(doc["tenferro_commit"]) for doc in docs if doc.get("tenferro_commit")), None)
    return {
        "revisions": revision_label(docs),
        "profiles": ordered_profiles({view.profile for view in views}),
        "hardware": hardware,
        "dates": days,
        "reference": reference,
        "suites": collection_count(docs),
        "stale": len(stale_suites(docs, reference)),
        "commit": commit,
        "throughput": sum(len(view.regime_cases(THROUGHPUT)) for view in maintained),
        "latency": sum(len(view.regime_cases(LATENCY)) for view in maintained),
    }


def render_hosted_section(
    hosted_views: list[SuiteView],
    hosted_profiles: Iterable[str],
) -> str:
    """Separate landing-page section for GitHub-hosted runner reference results."""
    profiles = tuple(hosted_profiles)
    if not profiles:
        return ""
    maintained_views = [view for view in hosted_views if (view.profile, view.suite_id) in MAINTAINED]
    missing_by_profile = campaign_missing_suites(hosted_views)
    parts = [
        '<section class="hosted-section" id="hosted-reference">',
        "<h2>GitHub-hosted runners (reference only)</h2>",
        f'<p class="notice">{HOSTED_SECTION_NOTICE}</p>',
    ]
    coverage = render_coverage_notice(missing_by_profile)
    if coverage:
        parts.append(coverage)
    parts.append('<div class="family-grid">')
    for profile in profiles:
        title = hosted_profile_title(profile)
        blurb = hosted_profile_blurb(profile)
        badge = '<span class="badge-reference">Reference only</span>'
        profile_views = [view for view in hosted_views if view.profile == profile]
        if not profile_views:
            parts.append(
                '<div class="family-card hosted-card">'
                f"<h3>{esc(title)} {badge}</h3>"
                f"<p>{esc(blurb)}</p>"
                f'<p class="facts">profile: <code>{esc(profile)}</code>: no results published yet.</p>'
                "</div>"
            )
            continue
        facts = family_facts(profile_views)
        pieces = [
            f"<h3>{esc(title)} {badge}</h3>",
            f"<p>{esc(blurb)}</p>",
        ]
        hw_fact = f"profile: <code>{esc(profile)}</code>"
        if facts["hardware"]:
            hw_fact += f' · {esc(facts["hardware"])}'
        pieces.append(f'<p class="facts">{hw_fact}</p>')
        counts = f'{facts["throughput"]} compute cases · {facts["latency"]} latency cases'
        pieces.append(f'<p class="facts">{counts}</p>')
        profile_maintained = [view for view in maintained_views if view.profile == profile]
        non_ok = outcome_counts(aggregate_case_outcomes(profile_maintained))
        if non_ok:
            pieces.append(f'<p class="facts">non-ok cases: {esc(non_ok)}</p>')
        run_notes = []
        partial_runs = partial_run_count(profile_maintained)
        if partial_runs:
            run_notes.append(f"{partial_runs} partial run{'s' if partial_runs != 1 else ''}")
        missing = missing_by_profile.get(profile) or []
        if missing:
            run_notes.append(
                f"{len(missing)} suite{'s' if len(missing) != 1 else ''} missing from the latest campaign"
            )
        if run_notes:
            pieces.append(f'<p class="facts">{esc(" · ".join(run_notes))}</p>')
        if facts["dates"]:
            label = date_range_label(facts["dates"])
            suites = facts["suites"]
            line = f'dates: {esc(label)} · {suites} suite{"s" if suites != 1 else ""}'
            if facts["stale"]:
                line += f' · {facts["stale"]} older than {STALE_AFTER_DAYS} days'
            pieces.append(
                f'<p class="facts">{line}'
                + (f' · tenferro {facts["revisions"]}' if facts["revisions"] else "")
                + "</p>"
            )
        parts.append(
            f'<a class="family-card hosted-card" href="hosted/{esc(profile)}/index.html">'
            + "".join(pieces)
            + "</a>"
        )
    parts.append("</div>")
    parts.append("</section>")
    return "\n".join(parts)


def render_top(
    views: list[SuiteView],
    latest_profiles: Iterable[str] | None = None,
    has_history: bool = False,
    hosted_views: list[SuiteView] | None = None,
    hosted_profiles: Iterable[str] = (),
) -> str:
    """Landing page: one card per hardware family, latest generation only.

    ``latest_profiles`` (when given) names the profiles the site covers; a family
    whose latest profile has no committed report yet gets a plain, unlinked card
    saying so, never a link to an older generation.  ``hosted_profiles`` (when
    given) renders GitHub-hosted runner reference results in a separate section
    below the dedicated-hardware cards.
    """
    latest = tuple(latest_profiles or ())
    hosted = tuple(hosted_profiles or ())
    intro = (
        "Benchmark results by hardware family. Each family page shows one "
        "bar per case against the baseline; suites, absolute times and raw reports are one "
        "click further."
    )
    if latest:
        intro += (
            " The canonical results cover these hardware profiles ("
            + ", ".join(f"<code>{esc(profile)}</code>" for profile in latest)
            + "); older generations stay in the repository and its git history."
        )
    body = [
        "<h1>tenferro-benchmark results</h1>",
        f'<p class="muted">{intro}</p>',
    ]
    if has_history:
        body.append('<p><a href="history.html">History of published results, per commit</a></p>')
    maintained_views = [view for view in views if (view.profile, view.suite_id) in MAINTAINED]
    missing_by_profile = campaign_missing_suites(views)
    body.append(render_coverage_notice(missing_by_profile))
    body.append('<div class="family-grid">')
    for family in FAMILY_ORDER:
        family_views = [view for view in views if family_of(view.profile) == family]
        if not family_views:
            waiting = [profile for profile in latest if family_of(profile) == family]
            if waiting:
                body.append(
                    '<div class="family-card">'
                    f"<h2>{esc(FAMILY_LABEL[family])}</h2><p>{esc(FAMILY_BLURB[family])}</p>"
                    f'<p class="facts">{esc(", ".join(profile_label(p) for p in waiting))}: '
                    "no results published yet.</p></div>"
                )
            continue
        facts = family_facts(family_views)
        pieces = [f"<h2>{esc(FAMILY_LABEL[family])}</h2>", f'<p>{esc(FAMILY_BLURB[family])}</p>']
        if facts["hardware"]:
            pieces.append(f'<p class="facts">{esc(facts["hardware"])}</p>')
        counts = f'{facts["throughput"]} compute cases · {facts["latency"]} latency cases'
        pieces.append(f'<p class="facts">{counts}</p>')
        family_maintained = [v for v in maintained_views if family_of(v.profile) == family]
        non_ok = outcome_counts(aggregate_case_outcomes(family_maintained))
        if non_ok:
            pieces.append(f'<p class="facts">non-ok cases: {esc(non_ok)}</p>')
        run_notes = []
        partial_runs = partial_run_count(family_maintained)
        if partial_runs:
            run_notes.append(f"{partial_runs} partial run{'s' if partial_runs != 1 else ''}")
        missing = [
            name
            for profile, names in missing_by_profile.items()
            if family_of(profile) == family
            for name in names
        ]
        if missing:
            run_notes.append(
                f"{len(missing)} suite{'s' if len(missing) != 1 else ''} missing from the latest campaign"
            )
        if run_notes:
            pieces.append(f'<p class="facts">{esc(" · ".join(run_notes))}</p>')
        if facts["dates"]:
            label = date_range_label(facts["dates"])
            suites = facts["suites"]
            line = f'dates: {esc(label)} · {suites} suite{"s" if suites != 1 else ""}'
            if facts["stale"]:
                line += (
                    f' · {facts["stale"]} older than {STALE_AFTER_DAYS} days'
                )
            pieces.append(
                f'<p class="facts">{line}'
                + (f' · tenferro {facts["revisions"]}' if facts["revisions"] else "")
                + "</p>"
            )
        body.append(
            f'<a class="family-card" href="{family}/index.html">' + "".join(pieces) + "</a>"
        )
    body.append("</div>")
    if hosted:
        body.append(render_hosted_section(hosted_views or [], hosted))
    body.append(
        '<footer>Generated by <code>scripts/generate_dashboard.py</code> from the '
        '<a href="https://github.com/tensor4all/tenferro-benchmark">tensor4all/tenferro-benchmark</a> '
        "repository on every deploy; it is not committed. Summary schema: <code>summary-schema-v1</code> "
        "or <code>summary-schema-v2</code> (adds the recorded source runs and timing policy).</footer>"
    )
    return page("tenferro-benchmark results", "\n".join(body))


def profile_header_from_views(
    profile: str,
    views: list[SuiteView],
    reference: datetime | None = None,
    *,
    empty_note: str = "no machine-readable summary",
) -> str:
    """Profile head.  ``reference`` is the newest collection the ages are measured from.

    ``views`` must be the suites the page renders: the dates, the suite count and
    the stale count describe those blocks and nothing else.  ``empty_note`` says
    why there is no date line, so an empty ``views`` is not reported as a missing
    summary when the profile does have one for a page it is not drawn on.
    """
    documents = [view.document for view in views if view.document]
    hardware = next((hardware_name(doc) for doc in documents if hardware_name(doc)), None)
    revisions = revision_label(documents)
    pieces = [f"<strong>{esc(profile_label(profile))}</strong>", f"<span>{esc(profile)}</span>"]
    if hardware:
        pieces.append(f"<span>hardware: {esc(hardware)}</span>")
    pieces.extend(collection_head_spans(documents, reference or collection_reference(documents)))
    if revisions:
        pieces.append(f"<span>tenferro: {revisions}</span>")
    if not documents:
        pieces.append(f'<span class="muted">{esc(empty_note)}</span>')
    return '<div class="profile-head">' + "".join(pieces) + "</div>"


def load_trend(
    trend_dir: Path | None, metadata: dict[str, dict[str, Any]] | None = None
) -> list[dict[str, str]]:
    """The rendered trend charts of ``trend_dir``, as HTML fragments.

    ``scripts/trend_points.py --render`` writes one ``trend-<slug>.svg`` and a
    ``trend-<slug>.md`` table per representative case next to ``points.json``.
    The SVG is embedded; the table and the points document are linked relative
    to the site root, so each family page applies its own depth prefix.  Each
    chart carries the regime of its suite, so a latency case stays on the
    latency page.
    """
    if trend_dir is None or not Path(trend_dir).is_dir():
        return []
    trend_dir = Path(trend_dir)
    points = trend_dir / "points.json"
    items: list[dict[str, str]] = []
    for chart in sorted(trend_dir.glob("trend-*.svg")):
        table = chart.with_suffix(".md")
        title = chart.stem
        if table.is_file():
            heading = table.read_text(encoding="utf-8").splitlines()[:1]
            if heading and heading[0].startswith("# "):
                title = heading[0][2:].removesuffix(" - plotted data")
        suite, _sep, named = title.partition(":")
        suite, named = suite.strip(), named.strip()
        # The rendered title carries the display axes after the case id
        # (`...: case (group) - plotted data`, scripts/trend_points.py), while the
        # manifest keys are the bare case id.
        case_id = re.sub(r"\s+\([^()]*\)$", "", named).strip()
        # A trend chart is one case over revisions, so its regime is that case's
        # declaration; the suite's default is only the fallback (an undeclared
        # case, or a suite no manifest covers).  Placing it by the suite default
        # alone put a latency case's trend on the throughput page.
        regime = case_regime(metadata or {}, suite, case_id) if named else None
        if regime is None and named:
            regime = case_regime(metadata or {}, suite, named)
        if regime is None:
            regime = case_regime(metadata or {}, suite, "")
        if regime is None:
            # These are rendered charts, not case measurements; keep the pre-rule
            # placement rather than dropping a page.
            regime = THROUGHPUT
        items.append(
            {
                "title": title,
                "regime": regime,
                "svg": chart.read_text(encoding="utf-8"),
                "table": f"trend/{table.name}",
                "points": f"trend/{points.name}" if points.is_file() else "",
            }
        )
    return sorted(items, key=lambda item: (item["regime"], item["title"]))


def render_trend(trend: list[dict[str, str]], prefix: str = "") -> str:
    """The representative cases across revisions, one chart per case and thread row."""
    if not trend:
        return ""
    blocks = []
    for item in trend:
        links = f'<a href="{esc(prefix + item["table"])}">plotted data and the run behind each point</a>'
        if item["points"]:
            links += f' · <a href="{esc(prefix + item["points"])}">trend points (JSON)</a>'
        blocks.append(
            '<details class="suite-block" open>'
            f'<summary>{esc(item["title"])}</summary>'
            '<p class="chart-legend">One line per engine and thread budget. A line joins only points '
            "measured under the same profile, timing policy, power state and vendor arm; an older "
            "contract or another power state is a separate line, never a jump in one.</p>"
            f'<div class="trend">{item["svg"]}</div>'
            f'<p class="chart-legend">{links}</p>'
            "</details>"
        )
    return (
        '<section class="profile-card" id="trend"><h2>Trend</h2>'
        '<p class="chart-legend">Representative cases across tenferro-rs revisions, drawn from the '
        "published summary sidecars by <code>scripts/trend_points.py</code> and the toolkit trend "
        "renderer.</p>" + "".join(blocks) + "</section>"
    )


def render_family(
    family: str,
    views: list[SuiteView],
    previous_by_key: dict[tuple[str, str], list[dict[str, Any]] | None],
    reference_map: dict[str, list[str]],
    regime: str,
    trend: list[dict[str, str]] | None = None,
    trend_prefix: str = "",
    git_repo: Path | None = None,
    previous_commits: dict[tuple[str, str], str | None] | None = None,
    *,
    page_title: str | None = None,
    back_html: str | None = None,
    root_prefix: str | None = None,
    hosted_page: bool = False,
) -> str:
    label = FAMILY_LABEL[family]
    up = root_prefix if root_prefix is not None else ("../../" if regime == LATENCY else "../")
    # What this page actually shows: the maintained suites with a case in this
    # regime.  The collection dates below describe exactly those blocks, so a
    # diagnostic report that is never rendered cannot set the page's date.
    page_views = [
        view for view in views
        if (view.profile, view.suite_id) in MAINTAINED and view.regime_cases(regime)
    ]
    page_documents = [view.document for view in page_views if view.document]
    page_reference = collection_reference(page_documents)
    heading = page_title or f"{label} {'latency results' if regime == LATENCY else 'benchmark results'}"
    body = [
        back_html if back_html is not None else '<p><a href="../index.html">&larr; all results</a></p>',
        f"<h1>{esc(heading)}</h1>",
    ]
    if hosted_page:
        body.append(f'<p class="notice">{REPORT_QUALITY_NOTICE}</p>')
    for notice in (
        mixed_dates_notice(page_documents, page_reference),
        mixed_revisions_notice(page_documents),
        revision_change_notice(page_views, previous_commits),
    ):
        if notice:
            body.append(notice)
    if regime == LATENCY:
        body.append(
            '<p class="notice"><strong>Latency and per-call overhead.</strong> These cases are '
            "dominated by launch, dispatch and synchronization, not by device compute. "
            "Read them as API overhead, never as GPU/CPU throughput.</p>"
        )
    else:
        body.append(how_to_read())
        page_cases = [
            case
            for view in page_views
            for case in view.regime_cases(THROUGHPUT)
        ]
        body.append(family_notice(family, page_cases))
    shown_trend = [item for item in trend or [] if item["regime"] == regime] if not hosted_page else []
    if shown_trend:
        body.append('<p class="chart-legend"><a href="#trend">Trend across revisions</a></p>')
    for profile in ordered_profiles({view.profile for view in views}):
        profile_views = [view for view in views if view.profile == profile]
        profile_shown = [view for view in page_views if view.profile == profile]
        profile_documents = [view.document for view in profile_shown if view.document]
        profile_reference = collection_reference(profile_documents) or page_reference
        body.append('<section class="profile-card">')
        body.append(f'<h2>{esc(profile_label(profile))}</h2>')
        if profile_shown:
            body.append(profile_header_from_views(profile, profile_shown, profile_reference))
        else:
            # Nothing from this profile is drawn on this page, so it cannot date the
            # header: a suite of the other regime (or a diagnostic) is not evidence
            # for what this page shows.
            empty_note = "no suite from this profile is rendered on this page"
            if not any(view.document for view in profile_views):
                empty_note = "no machine-readable summary"
            body.append(
                profile_header_from_views(profile, [], profile_reference, empty_note=empty_note)
            )
        if not hosted_page and (
            profile in GITHUB_HOSTED_PROFILES or any(is_hosted(view) for view in profile_views)
        ):
            body.append(f'<p class="notice">{REPORT_QUALITY_NOTICE}</p>')
        profile_maintained = [
            view for view in profile_views if (view.profile, view.suite_id) in MAINTAINED
        ]
        outcomes = aggregate_case_outcomes(profile_maintained)
        notes = outcome_counts(outcomes)
        partial_runs = partial_run_count(profile_maintained)
        if partial_runs:
            notes = (notes + " · " if notes else "") + (
                f"{partial_runs} partial run{'s' if partial_runs != 1 else ''}"
            )
        if notes:
            body.append(f'<p class="chart-legend">{esc(notes)}</p>')
        body.append(render_case_outcomes(outcomes))
        body.append(render_coverage_notice(campaign_missing_suites(profile_views)))
        any_suite = False
        for view in sorted(profile_views, key=lambda item: item.suite_id):
            if (view.profile, view.suite_id) not in MAINTAINED:
                continue
            cases = view.regime_cases(regime)
            if not cases:
                continue
            any_suite = True
            document = view.document or {}
            grouped = case_rows(document)
            items = [case_ratio_row(case, view.suite_id, reference_map, grouped) for case in cases]
            items.sort(key=case_sort_ratio)
            baseline = suite_baseline_label(cases, view.suite_id, reference_map, grouped)
            flagged = suite_flags(document, previous_by_key.get((view.profile, view.suite_id))) if document else {}
            flagged_count = sum(1 for (case_id, group), _ in flagged.items() if (case_id, group) in {(c.case, c.group) for c in cases})
            suffix = f" · {flagged_count} flagged" if flagged_count else ""
            suite_dir = view.suite_id.split("/", 1)[0]
            suite_href = f"{up}{view.profile}/{suite_dir}/{view.report.stem}.html"
            body.append('<details class="suite-block" open>')
            body.append(
                f'<summary><code>{esc(view.suite_id)}</code> '
                f'<span class="muted">{len(cases)} case{"s" if len(cases) != 1 else ""}{suffix}</span> '
                f'{collected_span(view.document, profile_reference)}</summary>'
            )
            unit = document.get("unit", "ms")
            worst_baseline = max(
                (item["baseline_median"] for item in items if item.get("baseline_median")), default=None
            )
            note = f"baseline {esc(baseline)}"
            if worst_baseline:
                note += f" · worst case {fmt_sig(worst_baseline)} {esc(unit)}"
            note += (
                f" · best first · {len(items)} case{'s' if len(items) != 1 else ''} · "
                f'<a href="{esc(suite_href)}">case table, absolute times and raw report &rarr;</a>'
            )
            undeclared = undeclared_arm_labels(view.suite_id)
            if undeclared:
                note += (
                    f" · {' and '.join(esc(label) for label in undeclared)}: not an arm of this"
                    " suite, so no bar exists (see docs/cpu-suite-arms.md)"
                )
            body.append(f'<p class="chart-legend">{note}</p>')
            body.append(svg_ratio_chart(items, baseline, unit))
            plotted = {item["case"] for item in items if item["contenders"]}
            missing = sorted(case.case for case in cases if case.case not in plotted)
            if missing:
                body.append(
                    f'<details class="no-baseline"><summary>Cases without a comparable baseline '
                    f'({len(missing)})</summary><p class="chart-legend">'
                    + ", ".join(f"<code>{esc(name)}</code>" for name in missing)
                    + "</p></details>"
                )
            body.append("</details>")
        if not any_suite:
            body.append(f'<p class="muted">No {esc(REGIME_LABEL[regime].lower())} cases.</p>')
        if regime == THROUGHPUT:
            report_only = [
                view
                for view in profile_views
                if (view.profile, view.suite_id) in MAINTAINED and view.document is None
            ]
            if report_only:
                links = " · ".join(
                    f'<a href="{esc(up)}{esc(view.profile)}/{esc(view.suite_id.split("/", 1)[0])}/{esc(view.report.stem)}.html">'
                    f"<code>{esc(view.suite_id)}</code></a>"
                    for view in sorted(report_only, key=lambda item: item.suite_id)
                )
                body.append(f'<p class="chart-legend">Report only (no machine-readable summary): {links}</p>')
        body.append("</section>")
    if family == "cpu" and not hosted_page:
        body.append(render_trend(shown_trend, trend_prefix))
    body.append(render_diagnostics(views, up, git_repo))
    body.append(
        '<footer>Generated by <code>scripts/generate_dashboard.py</code>. '
        "Suites and raw reports are linked from each block.</footer>"
    )
    title = page_title or (f"{label} latency results" if regime == LATENCY else f"{label} benchmark results")
    return page(title, "\n".join(body))


def render_case_table(
    document: dict[str, Any],
    suite_id: str,
    previous_rows: list[dict[str, Any]] | None,
    reference_map: dict[str, list[str]],
    cases: list["CaseView"],
) -> str:
    flags = suite_flags(document, previous_rows)
    neutral = not_measured_cases(document)
    # The caller passes the cases already assigned to this section, so the table
    # and the charts can never disagree with the page a case was declared for.
    section = {(case.case, case.group) for case in cases}
    grouped = {
        key: rows
        for key, rows in grouped_workloads(document).items()
        if key in section
    }
    by_case = case_rows(document)
    rules = ratio_rules_for(suite_id)
    show_verification = declares_verification_modes(document.get("rows") or [])
    show_layout_class = any(case_layout_class(rows_for_case) for rows_for_case in grouped.values())
    rows = []
    for case, group in sorted(grouped):
        rows_for_case = grouped[(case, group)]
        cells = []
        for rule in rules:
            entries = case_ratio_entries(
                rows_for_case, case, rule, reference_map, by_case, suite_id=suite_id
            )
            cells.append(render_ratio_cell({"arms": entries} if entries else None))
        if (case, group) in neutral:
            reasons = "; ".join(
                f"{esc(row.get('backend'))}: {esc(row.get('reason') or '')}" for row in neutral[(case, group)]
            )
            note = f'<span class="not-measured">not measured</span> <span class="muted">{reasons}</span>'
        else:
            note = '<span class="muted">-</span>'
        # Every arm that produced no number keeps a row here, so a failed backend
        # is visible next to the backends that did run for the same case.
        not_ok_cell = non_ok_cell(rows_for_case, neutral.get((case, group), []))
        flags_text = flag_badges(flags.get((case, group), [])) or '<span class="muted">-</span>'
        verification_text = (
            verification_cell(rows_for_case) if show_verification else ""
        )
        cls = case_layout_class(rows_for_case)
        layout_cell = (
            f"<td><code>{esc(cls)}</code></td>" if cls else '<td><span class="muted">-</span></td>'
        ) if show_layout_class else ""
        rows.append(
            f"<tr><td><code>{esc(case)}</code></td>"
            f"{layout_cell}"
            f"<td>{esc(group or '-')}</td>"
            + "".join(cells)
            + f"<td>{note}</td>{not_ok_cell}{verification_text}<td>{flags_text}</td></tr>"
        )
    if not rows:
        return ""
    return (
        (verification_legend() if show_verification else "")
        + '<div class="table-wrap"><table><thead><tr>'
        "<th>case</th>"
        + ("<th>layout class</th>" if show_layout_class else "")
        + "<th>group</th>"
        + "".join(f"<th>{esc(rule.column)}</th>" for rule in rules)
        + "<th>not measured</th><th>not ok</th>"
        + ("<th>verification</th>" if show_verification else "")
        + "<th>flags</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def render_perf_reference_table(
    document: dict[str, Any],
    reference_map: dict[str, list[str]],
    limit: int = 10,
) -> str:
    details = perf_reference_details(document, reference_map)
    if not details:
        return ""
    unit = document.get("unit", "ns/op")
    rows = "".join(
        f"<tr><td><code>{esc(item['case'])}</code></td><td>{esc(item['backend'])}</td>"
        f"<td>{fmt_median(item['median'], unit)}</td>"
        f"<td><code>{esc(item['reference_case'])}</code></td>"
        f"<td>{fmt_median(item['reference'], unit)}</td>"
        f'<td class="ratio {ratio_class(item["ratio"])}">{fmt_ratio(item["ratio"])}</td></tr>'
        for item in details[:limit]
    )
    return (
        f"<h2>Worst ratios vs reference (top {min(limit, len(details))} of {len(details)})</h2>"
        '<div class="table-wrap"><table><thead><tr>'
        "<th>tenferro case</th><th>backend</th><th>tenferro</th>"
        "<th>reference case</th><th>reference</th><th>ratio</th>"
        "</tr></thead><tbody>" + rows + "</tbody></table></div>"
    )


def render_suite_page(
    view: SuiteView,
    previous_rows: list[dict[str, Any]] | None,
    reference_map: dict[str, list[str]],
    metadata: dict[str, dict[str, Any]],
    markdown_html: str,
    campaigns: dict[str, dict[str, Any]] | None = None,
    *,
    hosted_section: bool = False,
) -> str:
    profile = view.profile
    suite_id = view.suite_id
    document = view.document
    family = family_of(profile)
    has_throughput = bool(view.regime_cases(THROUGHPUT))
    if hosted_section:
        overview_base = f"../../hosted/{profile}"
        overview_title = hosted_profile_title(profile)
        if has_throughput:
            back = f'<a href="{esc(overview_base)}/index.html">&larr; {esc(overview_title)} — reference results</a>'
        else:
            back = f'<a href="{esc(overview_base)}/latency/index.html">&larr; {esc(overview_title)} — latency results (reference only)</a>'
    elif has_throughput:
        back = f'<a href="../../{family}/index.html">&larr; {esc(FAMILY_LABEL[family])} results</a>'
    else:
        back = f'<a href="../../{family}/latency/index.html">&larr; {esc(FAMILY_LABEL[family])} latency results</a>'
    body = [f"<p>{back}</p>", f"<h1>{esc(suite_id)}</h1>"]
    meta = [f"<span>profile: <strong>{esc(profile)}</strong></span>"]
    if document:
        hardware = hardware_name(document)
        if hardware:
            meta.append(f"<span>hardware: {esc(hardware)}</span>")
        if document.get("timestamp"):
            meta.append(f"<span>date: {esc(str(document['timestamp'])[:19].replace('T', ' '))}Z</span>")
        if document.get("tenferro_commit"):
            meta.append(f"<span>tenferro: <code>{esc(str(document['tenferro_commit'])[:12])}</code></span>")
        if document.get("unit"):
            meta.append(f"<span>unit: {esc(document['unit'])}</span>")
        if (document.get("hardware") or {}).get("threads"):
            meta.append(f"<span>threads: {esc(document['hardware']['threads'])}</span>")
    else:
        meta.append('<span class="muted">no machine-readable summary</span>')
    body.append('<div class="profile-head">' + "".join(meta) + "</div>")
    if profile in GITHUB_HOSTED_PROFILES or is_hosted(view):
        body.append(f'<p class="notice">{REPORT_QUALITY_NOTICE}</p>')
    body.append(render_provenance(view))
    body.append(render_partial_run(partial_run_reason(view)))
    body.append(render_case_outcomes(aggregate_case_outcomes([view]), qualified=False))
    gap = coverage_gap(view, campaigns or {})
    if gap:
        body.append(render_suite_coverage(view, gap))
    if suite_id == "cpu/fft":
        body.append('<p class="notice">The benchmark report documents the timing scope of the FFT paths. Setup-inclusive measurements are diagnostic.</p>')
    if suite_id == "cpu/overhead_smoke":
        body.append('<p class="notice">Non-gating trend: eight steady-state operations and two runtime session-entry diagnostics are shown separately in the original report below. Allocation counts come from a separate pooled pass.</p>')
    if document and suite_id != "cpu/overhead_smoke":
        unit = document.get("unit", "ms")
        grouped = case_rows(document)
        if not has_throughput:
            # Say it in words instead of an empty section: the suite id may still
            # say "throughput" because the id carries the trend, while every case
            # in it measures per-call overhead.
            # A diagnostic suite (one outside MAINTAINED) is never listed on the
            # family overview, so the notice must not send its readers there: the
            # results are on this page, and only a maintained suite is also on the
            # family latency page.
            if (view.profile, suite_id) in MAINTAINED:
                if hosted_section:
                    where = (
                        "here and on "
                        f'the <a href="../../hosted/{esc(profile)}/latency/index.html">'
                        f'{esc(hosted_profile_title(profile))} latency page (reference only)</a></p>'
                    )
                else:
                    where = (
                        "here and on "
                        f'the <a href="../../{family}/latency/index.html">{esc(FAMILY_LABEL[family])} '
                        "latency page</a></p>"
                    )
            else:
                where = (
                    "in the latency section of this page. No family overview lists them: this "
                    "is a diagnostic suite.</p>"
                )
            body.append(
                '<p class="notice"><strong>This suite has no throughput-regime case.</strong> '
                "Every measured case is declared `latency`, so its results are published as "
                "per-call latency and overhead "
                f"{where}"
            )
        for regime in REGIMES:
            cases = view.regime_cases(regime)
            if not cases:
                continue
            title = "Throughput-regime cases" if regime == THROUGHPUT else "Latency and per-call overhead"
            body.append(f"<h2>{esc(title)} ({len(cases)})</h2>")
            if regime == LATENCY:
                body.append(
                    '<p class="chart-legend">Dominated by launch, dispatch and synchronization; '
                    "these numbers are overhead, not device throughput.</p>"
                )
                deferred = [case for case in cases if case.measure == "deferred_batch"]
                if deferred:
                    body.append(
                        '<p class="chart-legend">'
                        f"{len(deferred)} of these cases were timed in deferred-batch mode "
                        "(one retirement per K calls), so each row is the framework's per-call "
                        "cost amortized over the batch, not a single call's latency.</p>"
                    )
            else:
                body.append(
                    '<p class="chart-legend">Grouped by the regime the suite declares. This regime is a '
                    "workload class, not a measured compute- or bandwidth-bound classification: a "
                    "memory-bound case can take the same time here as at a small shape.</p>"
                )
                body.append(
                    '<p class="chart-legend">Absolute medians on a log time axis. Bars are shorter '
                    "for faster calls; the dashed line is the best reference for each case.</p>"
                )
            undeclared = [case for case in cases if case.undeclared]
            if undeclared:
                # A drifted catalogue can leave hundreds here (the CPU reports'
                # names do not match their manifest), so name a few and count the
                # rest; the count is the information, the names are examples.
                shown = ", ".join(f"<code>{esc(case.case)}</code>" for case in undeclared[:5])
                if len(undeclared) > 5:
                    shown += f" and {len(undeclared) - 5} others"
                noun = "case has" if len(undeclared) == 1 else "cases have"
                body.append(
                    '<p class="chart-legend">'
                    f"{len(undeclared)} of these {noun} no entry in the suite manifest "
                    f"({shown}), so no family floor applies to "
                    f"{'it' if len(undeclared) == 1 else 'them'}; each keeps the "
                    "placement its suite declares, and the banner above counts the rows "
                    "without a floor.</p>"
                )
            body.append(render_case_table(document, suite_id, previous_rows, reference_map, cases))
            ordered = sorted(
                cases,
                key=lambda case: case_sort_ratio(case_ratio_row(case, suite_id, reference_map, grouped)),
            )
            body.append('<p class="chart-legend">Charts below are ordered best first (smallest ratio).</p>')
            for case in ordered:
                title_text = f"<code>{esc(case.case)}</code>"
                cls = case_layout_class(case.rows)
                if cls:
                    title_text += f' <span class="muted">· {esc(cls)}</span>'
                if case.group:
                    title_text += f' <span class="muted">{esc(case.group)}</span>'
                runs = f" · n={case.runs}" if case.runs else ""
                body.append(f"<h3>{title_text}<span class=\"muted\">{runs}</span></h3>")
                baseline_label, baseline_row = case_baseline(case, suite_id, reference_map, grouped)
                body.append(
                    svg_case_chart(
                        case.rows,
                        unit,
                        case.runs,
                        baseline_row,
                        baseline_label or "best reference",
                        suite_id=suite_id,
                    )
                )
        if any(rule.per_case_reference for rule in ratio_rules_for(suite_id)):
            body.append(render_perf_reference_table(document, reference_map))
    body.append("<h2>Original report</h2>")
    body.append(markdown_html)
    rows = (document or {}).get("rows") or []
    return page(
        f"{suite_id} - {profile}",
        "\n".join(body),
        extra_css=VERIFICATION_CSS if declares_verification_modes(rows) else "",
    )


# ---------------------------------------------------------------------------
# Rendering / generation
# ---------------------------------------------------------------------------

def render_markdown(text: str) -> str:
    return markdown.markdown(text, extensions=["tables", "fenced_code"])


def generate(
    result_dir: Path,
    output_dir: Path,
    baseline_dir: Path | None = None,
    git_repo: Path | None = None,
    git_result_dir: str = "result",
    instances_dir: Path = GPU_PERF_ISSUES_INSTANCES.parent,
    benchmarks_dir: Path = Path("benchmarks"),
    latest_profiles: Iterable[str] | None = LATEST_PROFILES,
    trend_dir: Path | None = None,
    hosted_profiles: Iterable[str] = (),
) -> int:
    """Write the site.

    ``latest_profiles=None`` keeps every profile (local review only).
    ``hosted_profiles`` names GitHub-hosted runner profiles rendered into a
    separate ``hosted/<profile>/`` reference-only section without mixing them
    into the canonical family pages or ``history.html``.
    """
    latest = tuple(latest_profiles) if latest_profiles is not None else None
    hosted = tuple(dict.fromkeys(hosted_profiles))
    if latest is not None and RETIRED_PROFILES.intersection(latest):
        raise ValueError(f"retired profile cannot be generated: {sorted(RETIRED_PROFILES.intersection(latest))}")
    if RETIRED_PROFILES.intersection(hosted):
        raise ValueError(f"retired profile cannot be generated: {sorted(RETIRED_PROFILES.intersection(hosted))}")
    if latest is not None and set(latest).intersection(hosted):
        overlap = sorted(set(latest).intersection(hosted))
        raise ValueError(f"profile cannot be both canonical and hosted reference: {overlap}")
    all_reports = discover_reports(result_dir)
    reports = (
        [report for report in all_reports if report[0] in latest]
        if latest is not None
        else list(all_reports)
    )
    hosted_reports = (
        [
            report
            for report in all_reports
            if report[0] in hosted and (report[0], report[1]) in MAINTAINED
        ]
        if hosted
        else []
    )
    if not reports and not hosted_reports and not latest and not hosted:
        print(f"error: no reports found under {result_dir}", file=sys.stderr)
        return 1
    all_summaries = load_summaries(result_dir)
    if latest is not None:
        selected = set(latest) | set(hosted)
        summaries = {key: value for key, value in all_summaries.items() if key[0] in selected}
    else:
        summaries = all_summaries
    metadata = load_suite_metadata(benchmarks_dir)
    reference_map = load_perf_reference_map(instances_dir / GPU_PERF_ISSUES_INSTANCES.name)
    previous_by_key: dict[tuple[str, str], list[dict[str, Any]] | None] = {}
    previous_commits: dict[tuple[str, str], str | None] = {}
    for profile, suite_id, _report in reports + hosted_reports:
        if (profile, suite_id) in MAINTAINED:
            _hardware, previous = previous_summary_for(
                profile, suite_id, summaries.get((profile, suite_id)) or {}, baseline_dir, git_repo, git_result_dir
            )
            previous_by_key[(profile, suite_id)] = previous.get("rows") if previous else None
            previous_commits[(profile, suite_id)] = (previous or {}).get("tenferro_commit")
    views = build_suite_views(reports, summaries, metadata)
    hosted_views = build_suite_views(hosted_reports, summaries, metadata)
    campaigns = latest_campaigns(views)
    hosted_campaigns = latest_campaigns(hosted_views)
    # The trend charts and their tables are rendered next to the site by
    # `scripts/trend_points.py --render`; the CPU page embeds and links them.
    # The charts live at the site root; each family page applies its own depth
    # prefix when linking them (`cpu/` is one level below, `cpu/latency/` two).
    trend = load_trend(trend_dir, metadata)

    output_dir.mkdir(parents=True, exist_ok=True)
    for view_group, group_campaigns, is_hosted_section in (
        (views, campaigns, False),
        (hosted_views, hosted_campaigns, True),
    ):
        for view in view_group:
            target = output_dir / view.profile / view.suite_id.split("/", 1)[0]
            target.mkdir(parents=True, exist_ok=True)
            page_html = render_suite_page(
                view,
                previous_by_key.get((view.profile, view.suite_id)),
                reference_map,
                metadata,
                render_markdown(view.report.read_text(encoding="utf-8")),
                group_campaigns,
                hosted_section=is_hosted_section,
            )
            (target / f"{view.report.stem}.html").write_text(page_html, encoding="utf-8")
            shutil.copyfile(view.report, target / view.report.name)
            for suffix in (".summary.json", ".provenance.json"):
                sidecar = view.report.with_suffix(suffix)
                if sidecar.exists():
                    shutil.copyfile(sidecar, target / sidecar.name)

    for family in FAMILY_ORDER:
        family_views = [view for view in views if family_of(view.profile) == family]
        if not family_views:
            continue
        family_dir = output_dir / family
        family_dir.mkdir(parents=True, exist_ok=True)
        (family_dir / "index.html").write_text(
            render_family(
                family, family_views, previous_by_key, reference_map, THROUGHPUT, trend,
                "../", git_repo, previous_commits,
            ),
            encoding="utf-8",
        )
        latency_dir = family_dir / "latency"
        latency_dir.mkdir(parents=True, exist_ok=True)
        (latency_dir / "index.html").write_text(
            render_family(
                family, family_views, previous_by_key, reference_map, LATENCY, trend,
                "../../", git_repo, previous_commits,
            ),
            encoding="utf-8",
        )

    for profile in hosted:
        profile_views = [view for view in hosted_views if view.profile == profile]
        if not profile_views:
            continue
        hosted_dir = output_dir / "hosted" / profile
        hosted_dir.mkdir(parents=True, exist_ok=True)
        title = hosted_profile_title(profile)
        (hosted_dir / "index.html").write_text(
            render_family(
                family_of(profile),
                profile_views,
                previous_by_key,
                reference_map,
                THROUGHPUT,
                None,
                "",
                git_repo,
                previous_commits,
                page_title=f"{title} — reference results",
                back_html='<p><a href="../../index.html">&larr; all results</a></p>',
                root_prefix="../../",
                hosted_page=True,
            ),
            encoding="utf-8",
        )
        hosted_latency_dir = hosted_dir / "latency"
        hosted_latency_dir.mkdir(parents=True, exist_ok=True)
        (hosted_latency_dir / "index.html").write_text(
            render_family(
                family_of(profile),
                profile_views,
                previous_by_key,
                reference_map,
                LATENCY,
                None,
                "",
                git_repo,
                previous_commits,
                page_title=f"{title} — latency results (reference only)",
                back_html=(
                    '<p><a href="../../../index.html">&larr; all results</a>'
                    ' · <a href="../index.html">throughput results</a></p>'
                ),
                root_prefix="../../../",
                hosted_page=True,
            ),
            encoding="utf-8",
        )

    has_history = False
    if git_repo is not None and latest is not None:
        has_history = generate_history.write_history(git_repo, output_dir, latest) is not None
    (output_dir / "index.html").write_text(
        render_top(
            views,
            latest,
            has_history,
            hosted_views=hosted_views,
            hosted_profiles=hosted,
        ),
        encoding="utf-8",
    )
    extra = f" (+ {len(hosted_reports)} hosted-reference)" if hosted_reports else ""
    print(f"generated dashboard in {output_dir} with {len(reports)} reports{extra}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=Path("result"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, default=None,
                        help="read previous summaries from this tree instead of git history")
    parser.add_argument("--git-repo", type=Path, default=Path("."))
    parser.add_argument("--git-result-dir", default="result")
    parser.add_argument("--instances-dir", type=Path, default=GPU_PERF_ISSUES_INSTANCES.parent)
    parser.add_argument("--benchmarks-dir", type=Path, default=Path("benchmarks"))
    parser.add_argument("--profile", action="append", dest="profiles", default=None,
                        help=f"publish only this profile (repeatable; default: latest generation {list(LATEST_PROFILES)})")
    parser.add_argument("--hosted-profile", action="append", dest="hosted_profiles", default=None,
                        help=(
                            "publish this GitHub-hosted runner profile in the separate reference-only section "
                            f"(repeatable; default: {list(HOSTED_REFERENCE_PROFILES)})"
                        ))
    parser.add_argument("--no-hosted-profiles", action="store_true",
                        help="omit the separate GitHub-hosted runner reference section")
    parser.add_argument("--all-profiles", action="store_true",
                        help="include every profile under result/ (local review; never deployed)")
    parser.add_argument("--trend-dir", type=Path, default=None,
                        help="embed the charts `scripts/trend_points.py --render` wrote there "
                             "(default: <output-dir>/trend when it exists)")
    args = parser.parse_args()
    if args.all_profiles:
        latest = None
        hosted: tuple[str, ...] = ()
    elif args.profiles:
        latest = tuple(args.profiles)
        hosted = () if args.no_hosted_profiles else tuple(args.hosted_profiles or ())
    else:
        latest = LATEST_PROFILES
        if args.no_hosted_profiles:
            hosted = ()
        elif args.hosted_profiles is not None:
            hosted = tuple(args.hosted_profiles)
        else:
            hosted = HOSTED_REFERENCE_PROFILES
    trend_dir = args.trend_dir if args.trend_dir is not None else args.output_dir / "trend"
    return generate(
        args.result_dir,
        args.output_dir,
        args.baseline_dir,
        args.git_repo if args.baseline_dir is None else None,
        args.git_result_dir,
        args.instances_dir,
        args.benchmarks_dir,
        latest,
        trend_dir,
        hosted_profiles=hosted,
    )


if __name__ == "__main__":
    raise SystemExit(main())
