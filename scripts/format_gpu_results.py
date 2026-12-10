#!/usr/bin/env python3
"""Format GPU benchmark JSONL results as Markdown."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collect_cpu_info import collect_cpu_info, markdown as cpu_info_markdown
from collect_gpu_info import markdown as gpu_info_markdown, resolve_gpu_info
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

import regime_policy
import report_summary

EAGER_BACKEND = "tenferro-cuda-eager"
EAGER_SECTION = "API-inclusive eager results"
EAGER_NOTE = (
    "These values include eager dispatch through the `EagerTensor` API and any AD "
    "bookkeeping or output wrapping performed by the call."
)

PREFERRED_BACKENDS = [
    "tenferro-cuda-trace",
    "tenferro-cuda-trace-deferred-batch",
    "tenferro-cuda-eager",
    "tenferro-cuda-eager-per-call-session",
    "pytorch-cuda",
    "jax-cuda",
    "jax-cuda-tree-jit",
    "jax-cuda-eager",
    "cublaslt",
    "cutlass",
    "cusolver",
    "cusparse",
    "ginkgo",
]

BACKEND_LABELS = {
    "tenferro-cuda-eager": "tenferro-rs CUDA eager",
    "tenferro-cuda-eager-per-call-session": "tenferro-rs CUDA eager (per-call session)",
    "tenferro-cuda-trace": "tenferro-rs CUDA trace",
    "tenferro-cuda-trace-deferred-batch": "tenferro-rs CUDA trace (deferred batch throughput)",
    "pytorch-cuda": "PyTorch CUDA",
    "jax-cuda": "JAX CUDA JIT",
    "jax-cuda-tree-jit": "JAX CUDA tree JIT",
    "jax-cuda-eager": "JAX CUDA eager",
    "cublaslt": "PyTorch (cuBLASLt preferred)",
    "cutlass": "CUTLASS",
    "cutlass-destination-reuse": "CUTLASS destination reuse",
    "cusolver": "PyTorch (cuSOLVER preferred)",
    "cusparse": "PyTorch CSR (cuSPARSE)",
    "ginkgo": "Ginkgo",
}


def clean_markdown_eof(markdown: str) -> str:
    return markdown.rstrip() + "\n"


def load_records(paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        with path.open() as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    records.append(json.loads(stripped))
    return records


def backend_order(records: list[dict[str, Any]]) -> list[str]:
    found = {record["backend"] for record in records}
    ordered = [backend for backend in PREFERRED_BACKENDS if backend in found]
    ordered.extend(sorted(found - set(ordered)))
    return ordered


def format_cell(record: dict[str, Any] | None) -> str:
    if record is None:
        return "-"
    status = record["status"]
    if status == "ok":
        median = record["timing"]["median_ms"]
        if median is None:
            return "ok (missing median)"
        return f"{median:.3f}"
    if status == "not_configured":
        return "not configured"
    if status == "verification_failed":
        return "verification failed"
    if status == "cpu_fallback":
        return "CPU fallback"
    return status.replace("_", " ")


def markdown_cell(value: object) -> str:
    return str(value).replace("\\", "\\\\").replace("|", "\\|")


def load_run_metadata(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    with path.open() as fh:
        metadata = yaml.safe_load(fh)
    return metadata if isinstance(metadata, dict) else None


def run_metadata_lines(metadata: dict[str, Any] | None) -> list[str]:
    if metadata is None:
        return []
    lines = [
        f"- Target profile: `{metadata.get('target_profile', 'unknown')}`",
        f"- Suite: `{metadata.get('suite_id', 'unknown')}`",
        f"- Suite file: `{metadata.get('suite_file', 'unknown')}`",
        f"- Timestamp: `{metadata.get('timestamp', 'unknown')}`",
    ]
    tenferro = metadata.get("tenferro_rs")
    if isinstance(tenferro, dict) and tenferro.get("commit"):
        lines.append(f"- tenferro-rs commit: `{tenferro['commit']}`")
    collection = metadata.get("collection", {})
    if collection.get("gpu_routine_manifest_version") is not None:
        lines.extend([
            f"- Effort: `{collection['effort']}`; "
            f"manifest version: `{collection['gpu_routine_manifest_version']}`",
            f"- Selection and case accounting: `{collection['gpu_routine_selection_file']}` "
            "(see adjacent `case_status.json` and `report.md`; unselected rows are not covered)",
        ])
    return lines + [""]


def unmeasured_rows(
    records: list[dict[str, Any]],
    run_metadata: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Rows for every planned case without a timing: the suite's own failures."""
    header = report_summary.metadata_from_run_metadata(run_metadata)
    rows = report_summary.rows_from_gpu_records(records, group=lambda record: record.get("op"))
    rows += report_summary.rows_for_unrecorded_cases(
        rows, report_summary.planned_case_ids(run_metadata), suite_id=header["suite_id"]
    )
    return [row for row in rows if str(row.get("status")) != "ok"]


def unmeasured_section(rows: list[dict[str, Any]]) -> list[str]:
    """Markdown list of the cases this run planned but could not measure."""
    if not rows:
        return []
    lines = [
        "## Not measured",
        "",
        "Every planned case keeps a row here even when it has no timing. `missing` means the "
        "runner wrote no row for the case at all; every other status is the runner's own "
        "verdict. These rows are failures, never measured results, and the summary sidecar "
        "carries the same rows so a chart shows the gap instead of hiding it.",
        "",
        "| Case | Backend | Status | Reason |",
        "|---|---|---|---|",
    ]
    for row in sorted(rows, key=lambda row: (str(row["case"]), str(row["backend"]))):
        lines.append(
            "| " + " | ".join(
                markdown_cell(value)
                for value in (row["case"], row["backend"], row["status"], row.get("reason", ""))
            ) + " |"
        )
    return lines + [""]


def mixed_suite_regimes(records: list[dict[str, Any]]) -> dict[tuple[str, str], str]:
    """Split timing tables for suites whose canonical manifest declares both regimes."""
    root = Path(__file__).resolve().parents[1]
    regimes = {}
    for suite_id in {record["suite_id"] for record in records}:
        manifest = root / "benchmarks" / f"{suite_id}.yaml"
        if not manifest.is_file():
            continue
        suite = yaml.safe_load(manifest.read_text())
        defaults, cases, _ = regime_policy.declared_cases(suite, root)
        declared = {case["id"]: case.get("regime", defaults.get("regime")) for case in cases}
        if len(set(declared.values()) - {None}) > 1:
            regimes.update({(suite_id, case): regime for case, regime in declared.items() if regime})
    return regimes


def timing_table(records: list[dict[str, Any]]) -> list[str]:
    backends = backend_order(records)
    lines = [
        "| Problem | " + " | ".join(markdown_cell(BACKEND_LABELS.get(b, b)) for b in backends) + " |",
        "|---|" + "|".join("---:" for _ in backends) + "|",
    ]
    by_problem_backend = {(record["problem_id"], record["backend"]): record for record in records}
    for problem_id in sorted({record["problem_id"] for record in records}):
        cells = [markdown_cell(problem_id)]
        cells.extend(markdown_cell(format_cell(by_problem_backend.get((problem_id, backend))))
                     for backend in backends)
        lines.append("| " + " | ".join(cells) + " |")
    return lines + [""]


def format_markdown(
    records: list[dict[str, Any]],
    run_metadata: dict[str, Any] | None = None,
    *,
    cpu_info: str | None = None,
) -> str:
    if not records:
        # A run whose every case failed still has to publish what happened to
        # each one, so the plan's own rows decide whether there is anything to say.
        failed = unmeasured_rows([], run_metadata)
        if not failed:
            return clean_markdown_eof("# GPU Benchmark Results\n\nNo GPU benchmark records found.")
        lines = ["# GPU Benchmark Results", ""]
        lines.extend(run_metadata_lines(run_metadata))
        lines.append("No case in this run produced a measurement; every planned case is listed below.")
        lines.append("")
        lines.extend(unmeasured_section(failed))
        return clean_markdown_eof("\n".join(lines))
    if any(record["status"] == "verification_only" for record in records):
        raise ValueError("Verification-only GPU records cannot be published as benchmark timings")
    keys = [(record["suite_id"], record["problem_id"], record["backend"]) for record in records]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate GPU (suite, problem, backend) rows")

    regimes = mixed_suite_regimes(records)
    by_suite_op: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        policy = "destination reuse" if record["backend"].endswith("-destination-reuse") else "allocating output"
        suite_id = record["suite_id"]
        regime = regimes.get((suite_id, record["problem_id"]), "")
        by_suite_op[(suite_id, regime, record["op"], policy)].append(record)

    lines = ["# GPU Benchmark Results", ""]
    lines.extend(run_metadata_lines(run_metadata))
    gpu_info = resolve_gpu_info(records, run_metadata)
    gpu_markdown = gpu_info_markdown(gpu_info)
    if gpu_markdown:
        lines.append(gpu_markdown.rstrip())
        lines.append("")
    lines.append((cpu_info if cpu_info is not None else cpu_info_markdown(collect_cpu_info())).rstrip())
    lines.append("")
    lines.append("Median time is reported in milliseconds for `ok` records.")
    lines.append("Inputs are prepared on the GPU before timed runs; initial host-to-device transfer is outside the timed region.")
    lines.append("Timed runs include the host API call and backend-native device synchronization. tenferro-rs CUDA uses the explicit tenferro-rs synchronize API without downloading result tensors in the timed region.")
    lines.append("Dense and einsum inputs use the same deterministic benchmark generator in the Rust and Python runners; host-to-device layout conversion remains outside the timed region.")
    lines.append("tenferro-rs uses native column-major GPU tensors; PyTorch and vendor-wrapper columns use their native row-major framework tensors unless noted.")
    lines.append("The cuSOLVER column is torch.linalg with preferred_linalg_library=cusolver; for SVD it pins driver=gesvd as a QR-based cuSOLVER comparison. tenferro-rs CUDA SVD uses its backend default driver policy, currently gesvdj for matrices with both dimensions at most 1024 and gesvd otherwise.")
    lines.append("Non-`ok` cells show the structured backend status.")
    throughput_rows = [
        record
        for record in records
        if str((record.get("execution") or {}).get("execution_path") or "").endswith(
            "-deferred-batch"
        )
    ]
    if throughput_rows:
        lines.append(
            "Rows whose backend name ends in `-deferred-batch` are **throughput mode**: "
            "each timed sample enqueues K deferred prepared runs "
            "(`Runtime::run_prepared_deferred`) in one caller-held session and pays one "
            "retirement barrier (`finish_prepared`), so the reported per-operation time is "
            "`sample_ms / K`. They measure batched throughput and are not comparable with, "
            "and never averaged together with, per-call latency rows."
        )
    lines.append("")

    eager_tables = []
    for (suite_id, regime, op, policy), group in sorted(by_suite_op.items()):
        label = " / ".join(markdown_cell(item) for item in (suite_id, op, policy, regime) if item)
        # The explicitly named per-call-session diagnostic retains its own column.
        headline = [record for record in group if record["backend"] != EAGER_BACKEND]
        eager = [record for record in group if record["backend"] == EAGER_BACKEND]
        if headline:
            lines += [f"## {label}", ""]
            if op == "svd":
                lines.append("> **SVD note:** SVD rows use synchronized timed regions and matched Rust/Python input generators. tenferro-rs CUDA uses its backend default driver policy, currently gesvdj for matrices with both dimensions at most 1024 and gesvd otherwise. The cuSOLVER column pins torch.linalg.svd driver=gesvd as a QR-based cuSOLVER comparison; PyTorch's default row may use a different SVD driver and row-major framework layout.")
                lines.append("")
            lines += timing_table(headline)
        if eager:
            eager_tables += [f"### {label}", ""] + timing_table(eager)
    if eager_tables:
        lines += [f"## {EAGER_SECTION}", "", EAGER_NOTE, ""] + eager_tables

    batched = []
    for record in records:
        try:
            notes = json.loads(record["execution"].get("notes") or "null")
        except (ValueError, TypeError):
            continue
        if isinstance(notes, dict) and notes.get("sampling"):
            batched.append((record, notes))
    if batched:
        lines += ["## Sampling", "", "JAX uses compiled JIT execution; compilation, planning and numerical checks are outside timing. PyTorch uses eager execution. Samples retain every output until native synchronization and clock stop. Values are normalized per declared operation.", "",
                  "| Problem | Backend | Ops/sample | Raw batch ms | Setup and precision |", "| --- | --- | ---: | --- | --- |"]
        for record, notes in batched:
            sample = notes["sampling"]
            values = ", ".join(f"{value:.6g}" for value in sample["batch_ms"])
            lines.append("| " + " | ".join(map(markdown_cell, [record["problem_id"], record["backend"], sample["operations_per_sample"], values, notes["setup"] + "; " + notes["precision"]])) + " |")
        lines.append("")
    oversized = [(record, notes["sampling"]) for record, notes in batched
                 if notes["sampling"].get("single_output_exceeds_configured_budget")]
    if oversized:
        lines += ["## Output retention bounds", "",
                  "These intrinsic single outputs exceed the configured batch budget. Samples contain one operation; "
                  "the effective bound is raised explicitly to that one output, without shrinking the workload.", "",
                  "| Problem | Backend | Bytes/output | Configured budget | Effective bound | Ops/sample |",
                  "|---|---|---:|---:|---:|---:|"]
        for record, sample in oversized:
            lines.append("| " + " | ".join(map(str, [record["problem_id"], record["backend"],
                sample["retained_bytes_per_operation"], sample["retention_budget_bytes"],
                sample["effective_retention_bound_bytes"], sample["operations_per_sample"]])) + " |")
        lines.append("")
    lines.extend(unmeasured_section(unmeasured_rows(records, run_metadata)))
    return clean_markdown_eof("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--run-metadata", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def build_summary(
    records: list[dict[str, Any]],
    run_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Machine-readable sidecar for the same records the Markdown is built from.

    Every planned case has a row.  A case that produced no record at all keeps a
    ``missing`` row with the reason it has no timing, so a reader (or the
    dashboard) never has to infer a failure from an absent row.
    """
    header = report_summary.metadata_from_run_metadata(run_metadata)
    hardware = dict(header["hardware"])
    gpu_info = resolve_gpu_info(records, run_metadata)
    if gpu_info.get("Name"):
        hardware.setdefault("gpu", gpu_info["Name"])
    rows = report_summary.rows_from_gpu_records(records, group=lambda record: record.get("op"))
    rows += report_summary.rows_for_unrecorded_cases(
        rows, report_summary.planned_case_ids(run_metadata), suite_id=header["suite_id"]
    )
    return report_summary.build_document(
        rows,
        target_profile=header["target_profile"],
        suite_id=header["suite_id"],
        timestamp=header["timestamp"],
        tenferro_commit=header["tenferro_commit"],
        hardware=hardware,
        unit="ms",
    )


def main() -> int:
    args = parse_args()
    records = load_records(args.results)
    run_metadata = load_run_metadata(args.run_metadata)
    markdown = format_markdown(records, run_metadata)
    summary = build_summary(records, run_metadata)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(markdown)
        report_summary.write_document(
            report_summary.summary_path_for_report(args.output), summary
        )
    else:
        sys.stdout.write(markdown)
    report_summary.maybe_write(None if args.output else summary, env=os.environ)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
