#!/usr/bin/env python3
"""Format cpu/permutation JSON Lines results (Rust + Julia runners) as Markdown.

Usage:
    python scripts/format_permutation_results.py \
        data/results/<target_profile>/cpu/permutation/<timestamp>/rust_output.jsonl \
        data/results/<target_profile>/cpu/permutation/<timestamp>/julia_output.jsonl \
        [--run-metadata data/results/<target_profile>/cpu/permutation/<timestamp>/run.yaml]

Each input is a JSON Lines file where every line is one record produced by
src/bin/benchmark_permutation.rs or scripts/benchmark_permutation.jl, matching
schemas/permutation-result.schema.json (see docs/permutation-suite.md for the
record shape). Every input file is validated against that schema before
formatting; an invalid record aborts the whole run (records are
machine-generated, so a schema violation means the runners and the schema
have drifted apart, not a one-off data issue to warn past). Records are
grouped by `threads` so a suite run at more than one thread count renders one
table per thread count. Missing backends are shown as `-`; the fastest
backend per row is bolded.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import report_summary  # noqa: E402
from validate_benchmark_suite import (  # noqa: E402
    PERMUTATION_RESULT_SCHEMA,
    validate_results as validate_permutation_result_jsonl,
)

BACKEND_ORDER = [
    "tenferro-rs",
    "hptt",
    "strided-rs",
    "julia-base",
    "strided-jl",
    "memcpy",
]

BACKEND_LABELS = {
    "tenferro-rs": "tenferro-rs (ms)",
    "hptt": "HPTT (ms)",
    "strided-rs": "strided-rs (ms)",
    "julia-base": "Julia Base (ms)",
    "strided-jl": "Strided.jl (ms)",
    "memcpy": "memcpy (ms)",
}


def clean_markdown_eof(markdown: str) -> str:
    return markdown.rstrip() + "\n"


def load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open() as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                print(f"{path}:{line_no}: skipping invalid JSON: {exc}", file=sys.stderr)
    return records


def load_run_metadata(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    try:
        import yaml
    except ImportError:
        print(f"WARNING: PyYAML unavailable; skipping {path}", file=sys.stderr)
        return None
    with path.open() as fh:
        metadata = yaml.safe_load(fh)
    return metadata if isinstance(metadata, dict) else None


def format_cell(record: dict[str, Any] | None) -> tuple[str, float | None]:
    if record is None:
        return "-", None
    status = record.get("status")
    if status == "ok":
        median = record.get("median_ms")
        if median is None:
            return "ok (missing median)", None
        p25 = record.get("p25_ms")
        p75 = record.get("p75_ms")
        if p25 is not None and p75 is not None:
            text = f"{median:.3f} ({p25:.3f} / {p75:.3f})"
        else:
            text = f"{median:.3f}"
        return text, float(median)
    if status == "verification_failed":
        return "FAILED", None
    if status == "skipped":
        note = record.get("notes")
        return f"skipped ({note})" if note else "skipped", None
    return str(status or "-"), None


def bold_fastest(cells: dict[str, tuple[str, float | None]]) -> dict[str, str]:
    fastest_backend = None
    fastest_value = None
    for backend, (_, value) in cells.items():
        if value is None:
            continue
        if fastest_value is None or value < fastest_value:
            fastest_value = value
            fastest_backend = backend

    out: dict[str, str] = {}
    for backend, (text, _) in cells.items():
        if backend == fastest_backend:
            out[backend] = f"**{text}**"
        else:
            out[backend] = text
    return out


def format_thread_section(threads: str, records: list[dict[str, Any]]) -> list[str]:
    by_pattern: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in records:
        key = (record["pattern_id"], record.get("label", ""), record.get("dtype", "f64"))
        by_pattern[key][record["backend"]] = record

    lines = [f"## Threads: {threads}", ""]
    lines.append(
        "Median (p25 / p75) in ms. Missing backends are shown as `-`; the "
        "fastest backend per pattern is **bolded**."
    )
    lines.append("")
    lines.append(
        "| pattern | label | " + " | ".join(BACKEND_LABELS[b] for b in BACKEND_ORDER) + " |"
    )
    lines.append("|---|---|" + "|".join("---:" for _ in BACKEND_ORDER) + "|")

    for key in sorted(by_pattern):
        pattern_id, label, _dtype = key
        backends = by_pattern[key]
        cells = {b: format_cell(backends.get(b)) for b in BACKEND_ORDER}
        rendered = bold_fastest(cells)
        row = [f"`{pattern_id}`", label] + [rendered[b] for b in BACKEND_ORDER]
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    return lines


def recorded_cpu_section(run_dir: Path | None) -> list[str]:
    """CPU block from this run's recorded snapshot; never probes the render host."""
    if run_dir is not None:
        path = Path(run_dir) / "cpu_info.md"
        if path.is_file():
            return [path.read_text().rstrip(), ""]
    return [
        "## CPU Information",
        "",
        "- unavailable: this run did not record `cpu_info.md`.",
        "",
    ]


def pinning_section(run_metadata: dict[str, Any] | None) -> list[str]:
    """Pinning prose from the run's recorded affinity, not the current OS."""
    affinity = ((run_metadata or {}).get("environment") or {}).get("affinity") or {}
    pinning = affinity.get("pinning")
    if pinning == "taskset":
        details = [
            f"measured CPUs `{affinity.get('measured_cpus') or affinity.get('requested_measured_cpus') or 'unrecorded'}`",
            f"observer CPUs `{affinity.get('observer_cpus') or 'unrecorded'}`",
        ]
        if affinity.get("l3_domains"):
            details.append("L3 domains " + ", ".join(f"`{domain}`" for domain in affinity["l3_domains"]))
        if affinity.get("thread_budget"):
            details.append(f"thread budget `{affinity['thread_budget']}`")
        return [
            "Each thread row was pinned with `taskset` to the measured CPUs recorded in "
            "the run's `run_t<N>.yaml`: " + "; ".join(details) + ".",
            "",
        ]
    if pinning == "slurm":
        details = [
            f"allocated CPUs `{affinity.get('measured_cpus') or affinity.get('requested_measured_cpus') or 'unrecorded'}`",
            f"placement `{affinity.get('placement') or 'allocated'}`",
        ]
        if affinity.get("l3_domains"):
            details.append("L3 domains " + ", ".join(f"`{domain}`" for domain in affinity["l3_domains"]))
        if affinity.get("thread_budget"):
            details.append(f"thread budget `{affinity['thread_budget']}`")
        return [
            "CPU placement came from the Slurm job's cgroup allocation (`PINNED_PLACEMENT=allocated`), "
            "recorded in the run's `run_t<N>.yaml`: " + "; ".join(details) + ".",
            "",
        ]
    if pinning == "none":
        return [
            "Thread counts are controlled via `RAYON_NUM_THREADS` / `OMP_NUM_THREADS` / "
            "`JULIA_NUM_THREADS`; no CPU-affinity pinning (`taskset` / `numactl`) was "
            "applied. The controlled thread environment is recorded per thread count "
            "in the run's `run_t<N>.yaml`.",
            "",
        ]
    return [
        "CPU placement was not recorded for this run; the thread environment is what "
        "the run's `run_t<N>.yaml` records.",
        "",
    ]


def format_markdown(
    records: list[dict[str, Any]],
    run_metadata: dict[str, Any] | None = None,
    *,
    run_dir: Path | None = None,
) -> str:
    lines = ["# CPU Permutation Benchmark Results", ""]
    if run_metadata:
        lines.extend(
            [
                f"- Target profile: `{run_metadata.get('target_profile', 'unknown')}`",
                f"- Suite: `{run_metadata.get('suite_id', 'cpu/permutation')}`",
                f"- Suite file: `{run_metadata.get('suite_file', 'benchmarks/cpu/permutation.yaml')}`",
                f"- Timestamp: `{run_metadata.get('timestamp', 'unknown')}`",
            ]
        )
        tenferro = run_metadata.get("tenferro_rs")
        if isinstance(tenferro, dict) and tenferro.get("commit"):
            lines.append(f"- tenferro-rs commit: `{tenferro['commit']}`")
        lines.append("")

    lines.extend(recorded_cpu_section(run_dir))
    lines.extend(pinning_section(run_metadata))

    lines.append(
        "`tenferro-rs` measures `TypedTensorView::transpose_view` followed by "
        "`BackendSession::to_contiguous_read`; one shared session is entered before "
        "timing, and input view descriptors and metadata-only `transpose_view` are built "
        "outside the timed region. Materialization accepts arbitrary source "
        "strides. Every backend allocates a fresh destination inside each timed "
        "call, so the table compares allocation-inclusive end-to-end materialization "
        "rather than destination-reuse copy kernels. `hptt` only participates in "
        "patterns with a contiguous source and destination. Correctness is verified "
        "against an internal, untimed odometer reference before any timing; a "
        "`FAILED` cell means that backend's output did not match the reference for "
        "that pattern."
    )
    lines.append("")

    by_threads: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        threads = str(record.get("threads", "unknown"))
        by_threads[threads].append(record)

    for threads in sorted(by_threads, key=lambda t: (len(t), t)):
        lines.extend(format_thread_section(threads, by_threads[threads]))

    return clean_markdown_eof("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="JSON Lines result files")
    parser.add_argument("--run-metadata", type=Path, default=None, help="run.yaml path")
    parser.add_argument("--output", type=Path, default=None, help="output path (default stdout)")
    return parser.parse_args()


def build_summary(
    records: list[dict[str, Any]],
    run_metadata: dict[str, Any] | None = None,
    *,
    cpu_model: str | None = None,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Machine-readable sidecar for the same records the Markdown is built from."""
    header = report_summary.metadata_from_run_metadata(run_metadata)
    hardware = dict(header["hardware"])
    if cpu_model:
        hardware["cpu"] = cpu_model
    hardware.setdefault("cpu", "unknown")
    threads = sorted({int(record["threads"]) for record in records if record.get("threads") is not None})
    if threads:
        hardware["threads"] = threads
    rows = []
    for record in records:
        status = str(record.get("status", "unknown"))
        median = record.get("median_ms") if status == "ok" else None
        p25, p75 = record.get("p25_ms"), record.get("p75_ms")
        iqr = (float(p75) - float(p25)) if (median is not None and p25 is not None and p75 is not None) else None
        rows.append(
            report_summary.make_row(
                record.get("pattern_id"),
                record["backend"],
                median,
                status=status,
                iqr=iqr,
                group=f"Threads: {record.get('threads', 'unknown')} / {record.get('label', '')}",
                verified=record.get("correctness") == "passed",
            )
        )
    return report_summary.build_document(
        rows,
        target_profile=header["target_profile"],
        suite_id=header["suite_id"] or "cpu/permutation",
        timestamp=header["timestamp"],
        tenferro_commit=header["tenferro_commit"],
        hardware=hardware,
        unit="ms",
        **(report_summary.v2_provenance(run_dir, run_metadata) if run_dir is not None else {}),
    )


def main() -> None:
    args = parse_args()
    records: list[dict[str, Any]] = []
    schema_ok = True
    for input_path in args.inputs:
        if input_path.exists():
            if not validate_permutation_result_jsonl(input_path, PERMUTATION_RESULT_SCHEMA):
                schema_ok = False
            records.extend(load_records(input_path))
        else:
            print(f"WARNING: {input_path} does not exist; skipping", file=sys.stderr)

    if not schema_ok:
        print(
            "One or more input files do not match "
            "schemas/permutation-result.schema.json; aborting.",
            file=sys.stderr,
        )
        sys.exit(1)

    if not records:
        print("No permutation benchmark records found.", file=sys.stderr)
        sys.exit(1)

    run_metadata = load_run_metadata(args.run_metadata)
    run_dir = args.run_metadata.parent if args.run_metadata else None
    markdown = format_markdown(records, run_metadata, run_dir=run_dir)
    summary = build_summary(
        records,
        run_metadata,
        cpu_model=report_summary.cpu_model_from_run_dir(run_dir),
        run_dir=run_dir,
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(markdown)
        report_summary.write_document(
            report_summary.summary_path_for_report(args.output), summary
        )
    else:
        sys.stdout.write(markdown)
    report_summary.maybe_write(None if args.output else summary, env=os.environ)


if __name__ == "__main__":
    main()
