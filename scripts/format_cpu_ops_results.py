#!/usr/bin/env python3
"""Format CPU benchmark CSV rows as a backend comparison table."""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections import defaultdict
from math import prod
from pathlib import Path
from typing import NamedTuple

import cell_corrections
import layout_class as layout_policy
import report_summary
import superseded_rows


def clean_markdown_eof(markdown: str) -> str:
    return markdown.rstrip() + "\n"


BACKEND_ORDER = [
    "tenferro-direct",
    "tenferro-eager",
    "tenferro-trace",
    "pytorch-cpu",
    "jax-cpu",
    "julia-base",
    "strided-jl",
]

BACKEND_LABELS = {
    "tenferro-direct": "tenferro-rs direct API (ms)",
    "tenferro-eager": "tenferro-rs eager mode (ms)",
    "tenferro-trace": "tenferro-rs trace mode (ms)",
    "pytorch-cpu": "PyTorch Python (ms)",
    "jax-cpu": "JAX Python (XLA CPU) (ms)",
    "julia-base": "Julia (Base/LinearAlgebra) (ms)",
    "strided-jl": "Julia (Strided.jl) (ms)",
}

PLAUSIBILITY_RATIO_LIMIT = 10.0
CONSERVATIVE_BANDWIDTH_GBPS_PER_THREAD = 100.0
CONSERVATIVE_BANDWIDTH_GBPS_MAX = 1_000.0
CONSERVATIVE_FLOPS_GFLOPS_PER_THREAD = 50.0
CONSERVATIVE_FLOPS_GFLOPS_MAX = 3_200.0

DTYPE_BYTES = {
    "bool": 1,
    "f32": 4,
    "f64": 8,
    "i32": 4,
    "i64": 8,
    "c32": 8,
    "c64": 16,
    "f64->f32": 8,
}

PUBLIC_API_MATERIALIZING_SUITES = {
    "cpu/complex",
    "cpu/elementwise_reduction",
    "cpu/einsum_concrete",
    "cpu/indexing_layout",
    "cpu/linalg_batched",
    "cpu/linalg_batch_families",
    "cpu/linalg_uncovered",
    "cpu/neural_public_api",
    "cpu/output_reuse",
    "cpu/structural_shape",
}

OUTPUT_SHAPE_REQUIRED_BENCHMARKS = {
    "broadcast_in_dim",
    "embed_diagonal",
    "extract_diagonal",
    "reshape",
}

REDUCTION_BENCHMARKS = {
    "norm_fro",
    "reduce_max_all",
    "reduce_max_axis0",
    "reduce_max_axis1",
    "reduce_max_contiguous_axis",
    "reduce_max_strided_axis",
    "reduce_min_all",
    "reduce_min_axis0",
    "reduce_min_axis1",
    "reduce_min_contiguous_axis",
    "reduce_min_strided_axis",
    "reduce_prod_all",
    "reduce_prod_axis0",
    "reduce_prod_axis1",
    "reduce_prod_contiguous_axis",
    "reduce_prod_strided_axis",
    "reduce_sum_all",
    "reduce_sum_axis0",
    "reduce_sum_axis1",
    "reduce_sum_contiguous_axis",
    "reduce_sum_strided_axis",
    "reduce_sum_squares_axis0",
    "reduce_sum_squares_contiguous_axis",
    "reduce_sum_squares_strided_axis",
    "reduce_mean",
    "reduce_mean_contiguous_axis",
    "reduce_mean_strided_axis",
}

# Batched solves labeled `BxNxN,rhs=R` write a `BxNxR` output.
BATCHED_SOLVE_BENCHMARKS = {
    "batched_lu_solve",
    "batched_solve",
    "batched_triangular_solve",
}

MATRIX_PRODUCT_BENCHMARKS = {
    "dot_general",
    "dot_general_read_into",
    "dot_general_read_into_accum",
    "dot_general_with_conj",
    "einsum_ij_jk_ik",
    "tensordot",
}


class WorkloadShape(NamedTuple):
    primary: tuple[int, ...]
    output: tuple[int, ...]
    rhs: int | None
    has_explicit_output: bool


def row_value(row: dict[str, str], *names: str) -> str:
    for name in names:
        value = row.get(name, "")
        if value != "":
            return value
    return ""


def normalize_backend(row: dict[str, str]) -> str:
    backend = row_value(row, "backend").strip()
    # Historical raw runs under data/results/** predate tenferro-rs #2004 and
    # spell these labels cpu-faer / system-openblas / system-accelerate /
    # system-mkl, so accept both sets.
    if backend in {
        "native", "blas-openblas", "blas-accelerate", "blas-mkl", "faer",
        "cpu-faer", "system-openblas", "system-accelerate", "system-mkl",
    }:
        return "tenferro-eager"
    return backend


def normalize_row(row: dict[str, str]) -> tuple[tuple[str, str, str, str, str], str, str]:
    suite = row_value(row, "suite")
    benchmark = row_value(row, "benchmark", "name", "op")
    phase = row_value(row, "phase")
    if phase and phase != "primal":
        benchmark = f"{benchmark}_{phase}"
    dtype = row_value(row, "dtype")
    threads = row_value(row, "threads")
    shape = row_value(row, "shape")
    backend = normalize_backend(row)

    median_ms = row_value(row, "median_ms")
    iqr_ms = row_value(row, "iqr_ms")
    if not median_ms:
        mean_us = row_value(row, "mean_us")
        if mean_us:
            median_ms = f"{float(mean_us) / 1000.0:.6f}"
    if not median_ms:
        status = row_value(row, "status") or "-"
        value = status if status != "ok" else "-"
    elif iqr_ms:
        value = f"{float(median_ms):.3f} ± {float(iqr_ms):.3f}"
    else:
        value = f"{float(median_ms):.3f}"

    return (suite, benchmark, dtype, threads, shape), backend, value


def plausibility_findings(
    timings: dict[tuple[str, str, str, str, str], dict[str, float]],
) -> list[str]:
    findings: list[str] = []
    for key in sorted(timings):
        values = timings[key]
        if len(values) < 2:
            continue
        reference_backend, reference_ms = max(values.items(), key=lambda item: item[1])
        suite, benchmark, dtype, threads, shape = key
        for backend, median_ms in sorted(values.items()):
            ratio = reference_ms / median_ms
            if ratio <= PLAUSIBILITY_RATIO_LIMIT:
                continue
            findings.append(
                f"- `{suite}/{benchmark}` ({dtype}, threads={threads}, shape=`{shape}`): "
                f"`{backend}` is {ratio:.1f}x faster than the slowest successful cell "
                f"(`{reference_backend}`, {reference_ms:.3f} ms). Audit fixture semantics, "
                "synchronization, labels, and operation-specific bandwidth/FLOP bounds."
            )
    return findings


def parse_dense_shape(shape: str) -> tuple[int, ...] | None:
    normalized = shape.strip().lower().replace(" ", "")
    if re.fullmatch(r"\d+(?:\+\d+)+", normalized):
        return (sum(int(value) for value in normalized.split("+")),)
    if not re.fullmatch(r"\d+(?:x\d+)*", normalized):
        return None
    return tuple(int(value) for value in normalized.split("x"))


def parse_workload_shape(shape: str) -> WorkloadShape | None:
    normalized = shape.strip().lower().replace(" ", "")
    left, separator, right = normalized.partition("->")
    primary_text = left.split(",", 1)[0]
    output_text = right.split(",", 1)[0] if separator else primary_text
    primary = parse_dense_shape(primary_text)
    output = parse_dense_shape(output_text)
    if primary is None or output is None:
        return None
    rhs_match = re.search(r"(?:^|,)rhs=(\d+)(?:,|$)", normalized)
    return WorkloadShape(
        primary=primary,
        output=output,
        rhs=int(rhs_match.group(1)) if rhs_match else None,
        has_explicit_output=bool(separator),
    )


def estimated_flops(benchmark: str, workload: WorkloadShape) -> int:
    shape = workload.primary
    if benchmark in REDUCTION_BENCHMARKS:
        return prod(shape)
    if len(shape) < 2:
        return 0
    rows, cols = shape[-2:]
    batch = prod(shape[:-2]) if len(shape) > 2 else 1
    if benchmark in MATRIX_PRODUCT_BENCHMARKS and rows == cols:
        # One scalar multiply-accumulate per inner dimension is a strict lower
        # estimate for real and complex matrix products.
        return batch * rows**3
    if benchmark in {"triangular_solve", "batched_triangular_solve"} and rows == cols and workload.rhs:
        return batch * rows * rows * workload.rhs // 2
    if benchmark == "batched_lu_solve" and rows == cols and workload.rhs:
        # Forward and backward triangular solves with prepared factors.
        return batch * rows * rows * workload.rhs
    if benchmark == "batched_lu_factor" and rows == cols:
        return batch * rows**3 // 3
    if benchmark in {"eig", "eigvals", "eigvalsh", "eigh", "batched_eigh", "batched_eigvalsh"} and rows == cols:
        return batch * rows**3
    if benchmark in {
        "cholesky", "det", "inv", "lu", "slogdet", "solve",
        "batched_cholesky", "batched_solve",
    } and rows == cols:
        return batch * rows**3 // 3
    if benchmark in {
        "lstsq", "pinv", "pinv_with_rtol", "qr", "svd", "svd_full",
        "batched_qr", "batched_svd", "batched_svdvals", "batched_lu",
    }:
        return batch * rows * cols * min(rows, cols)
    return 0


def estimated_minimum_bytes(
    suite: str,
    benchmark: str,
    workload: WorkloadShape,
    dtype_bytes: int,
    flops: int,
) -> int:
    if suite == "cpu/view_metadata":
        return 0
    if suite not in PUBLIC_API_MATERIALIZING_SUITES and not flops:
        return 0
    if benchmark in OUTPUT_SHAPE_REQUIRED_BENCHMARKS and not workload.has_explicit_output:
        return 0
    if benchmark in {"slice", "dynamic_slice"}:
        if workload.has_explicit_output:
            logical_elements = prod(workload.output)
        else:
            legacy_output_elements = {
                ("slice", (4_194_304,)): 2_096_128,
                ("dynamic_slice", (4_194_304,)): 2_097_152,
            }.get((benchmark, workload.primary))
            if legacy_output_elements is None:
                return 0
            logical_elements = legacy_output_elements
    elif benchmark in REDUCTION_BENCHMARKS:
        logical_elements = prod(workload.primary)
    elif benchmark in BATCHED_SOLVE_BENCHMARKS and workload.rhs and len(workload.primary) >= 2:
        logical_elements = prod(workload.primary[:-1]) * workload.rhs
    else:
        logical_elements = prod(workload.output)
    return logical_elements * dtype_bytes


def physical_bound_findings(
    timings: dict[tuple[str, str, str, str, str], dict[str, float]],
) -> list[str]:
    findings: list[str] = []
    for key in sorted(timings):
        suite, benchmark, dtype, threads_text, shape_text = key
        workload = parse_workload_shape(shape_text)
        dtype_bytes = DTYPE_BYTES.get(dtype)
        if workload is None or dtype_bytes is None:
            continue
        try:
            threads = max(1, int(threads_text))
        except ValueError:
            continue

        flops = estimated_flops(benchmark, workload)
        bytes_moved = estimated_minimum_bytes(
            suite,
            benchmark,
            workload,
            dtype_bytes,
            flops,
        )
        bandwidth_gbps = min(
            CONSERVATIVE_BANDWIDTH_GBPS_PER_THREAD * threads,
            CONSERVATIVE_BANDWIDTH_GBPS_MAX,
        )
        compute_gflops = min(
            CONSERVATIVE_FLOPS_GFLOPS_PER_THREAD * threads,
            CONSERVATIVE_FLOPS_GFLOPS_MAX,
        )
        bandwidth_lower_ms = (
            bytes_moved / (bandwidth_gbps * 1.0e9) * 1.0e3 if bytes_moved else 0.0
        )
        compute_lower_ms = flops / (compute_gflops * 1.0e9) * 1.0e3 if flops else 0.0
        lower_bound_ms = max(bandwidth_lower_ms, compute_lower_ms)
        if lower_bound_ms == 0.0:
            continue

        for backend, median_ms in sorted(timings[key].items()):
            ratio = lower_bound_ms / median_ms
            if ratio <= PLAUSIBILITY_RATIO_LIMIT:
                continue
            observed_parts = []
            if bytes_moved:
                observed_parts.append(f"{bytes_moved / (median_ms * 1.0e6):.1f} GB/s")
            if flops:
                observed_parts.append(f"{flops / (median_ms * 1.0e6):.1f} GFLOP/s")
            work_parts = []
            if bytes_moved:
                work_parts.append(f"{bytes_moved} minimum logical bytes")
            if flops:
                work_parts.append(f"{flops} estimated FLOPs")
            findings.append(
                f"- `{suite}/{benchmark}` ({dtype}, threads={threads}, shape=`{shape_text}`), "
                f"`{backend}`: {', '.join(work_parts)} imply "
                f"{' and '.join(observed_parts)} at {median_ms:.3f} ms. The conservative "
                f"physical lower bound is {lower_bound_ms:.3f} ms, so the cell is "
                f"{ratio:.1f}x faster than the bound."
            )
    return findings


# Status the harness gave every eager backward row before tenferro-benchmark#471.
# Pages rendered from those runs keep the sentence that explains it.
LEGACY_EAGER_BACKWARD_STATUS = "unsupported: eager backward has no borrowed-session API"

EAGER_SESSION_POLICY_TEXT = (
    "Eager primal and backward rows reuse a borrowed session entered before sampling. "
    "A backward row times the forward pass plus `EagerTensor::backward` run through that "
    "session's engine, one operation per sample; its gradients are checked against scalar "
    "references before timing, and accumulated gradients are cleared after every sample, "
    "outside timing."
)

LEGACY_EAGER_BACKWARD_TEXT = (
    "Eager primal rows reuse a borrowed session entered before sampling; eager backward rows "
    "without a borrowed-session API are unsupported."
)


def _launches_per_op(row: dict[str, str]) -> int | None:
    raw = (row.get("launches_per_op") or "").strip()
    if raw.isdigit():
        return int(raw)
    match = re.search(r"launches_per_op=(\d+)", row.get("notes", ""))
    return int(match[1]) if match else None


def format_table(paths: list[Path], *, include_retained: bool = False) -> str:
    by_key: dict[tuple[str, str, str, str, str], dict[str, str]] = defaultdict(dict)
    timings: dict[tuple[str, str, str, str, str], dict[str, float]] = defaultdict(dict)
    trace_launches: dict[tuple[str, str, str, str, str], int] = {}
    launch_details: dict[tuple[tuple[str, str, str, str, str], str], dict[str, str]] = {}
    failed_cells: list[tuple[tuple[str, str, str, str, str], str, str, str]] = []
    layout_classes: dict[tuple[str, str, str, str, str], str] = {}
    superseded_entries: list[tuple[str, dict[str, object]]] = []
    batch_timings = {}
    small_sampling_policies = []
    legacy_unsupported_eager_backward = False
    measured_eager_backward = False
    rows_by_path: list[tuple[Path, list[dict[str, str]]]] = []
    all_rows: list[dict[str, str]] = []
    seen_cells: set[tuple[tuple[str, str, str, str, str], str]] = set()
    for path in paths:
        path_rows = cell_corrections.read_rows(path)
        rows_by_path.append((path, path_rows))
        all_rows.extend(path_rows)
        for row in path_rows:
            path_key, path_backend, _path_value = normalize_row(row)
            if path_backend:
                seen_cells.add((path_key, path_backend))
    if include_retained:
        for row in superseded_rows.retained_rows_for_paths(paths):
            retained_key, retained_backend, _retained_value = normalize_row(row)
            if not retained_backend or (retained_key, retained_backend) in seen_cells:
                continue
            seen_cells.add((retained_key, retained_backend))
            all_rows.append(row)
    for row in all_rows:
        key, backend, value = normalize_row(row)
        if backend:
            suite, benchmark, _dtype, _threads, _shape = key
            cls = layout_policy.row_layout_class(row) or layout_policy.infer_from_case_id(benchmark)
            if cls:
                layout_classes[key] = cls
            sup = superseded_rows.entry(
                "cpu/public_api",
                benchmark,
                sub_suite=suite,
                layout_class=cls,
            )
            if key[0] == "small":
                small_sampling_policies.append(row.get("sampling_policy", ""))
            if row_value(row, "status").startswith(LEGACY_EAGER_BACKWARD_STATUS):
                legacy_unsupported_eager_backward = True
            elif (
                backend == "tenferro-eager"
                and key[1].endswith("_backward")
                and row_value(row, "status") == "ok"
            ):
                measured_eager_backward = True
            marked = cell_corrections.mark(row, value)
            median_ms = row_value(row, "median_ms")
            status = row_value(row, "status")
            notes = row.get("notes", "")
            if sup and median_ms and status == "ok":
                marked = f"{marked} (superseded)"
                superseded_entries.append((f"{suite}/{benchmark}", sup))
            by_key[key][backend] = marked
            if median_ms and status == "ok" and float(median_ms) > 0 and not sup:
                timings[key][backend] = float(median_ms)
                match = re.search(r"operations_per_sample=(\d+)", notes)
                if match and int(match[1]) > 1:
                    count = int(match[1])
                    total = re.search(r"median_batch_ms=([0-9.eE+-]+)", notes)
                    batch_timings[(key, backend)] = (count, float(total[1]) if total else float(median_ms) * count)
            if status == "ok":
                launches = _launches_per_op(row)
                if launches is not None:
                    if backend == "tenferro-trace":
                        trace_launches[key] = launches
                    cmd_match = re.search(r"execution_command_count=(\d+)", notes)
                    sub_match = re.search(r"execution_submissions_per_op=(\d+)", notes)
                    reg_match = re.search(r"elementwise_regions=(\d+)/(\d+)", notes)
                    fused_match = re.search(r"region_fused_per_op=(\d+)", notes)
                    fallback_match = re.search(r"region_fallback_per_op=(\d+)", notes)
                    launch_details[(key, backend)] = {
                        "launches_per_op": str(launches),
                        "planned_commands": cmd_match[1] if cmd_match else "-",
                        "submissions_per_op": sub_match[1] if sub_match else "-",
                        "planned_regions": f"{reg_match[1]} ({reg_match[2]})" if reg_match else "-",
                        "fused_per_op": fused_match[1] if fused_match else "-",
                        "fallback_per_op": fallback_match[1] if fallback_match else "-",
                    }
            elif status in {"failed", "error", "runtime_failed", "verification_failed"}:
                error_text = (row.get("reason") or notes or status).strip()
                failed_cells.append((key, backend, status, error_text))

    show_trace_launches = bool(trace_launches)
    table_columns: list[tuple[str, str]] = []
    for b in BACKEND_ORDER:
        table_columns.append((b, BACKEND_LABELS[b]))
        if show_trace_launches and b == "tenferro-trace":
            table_columns.append(("__trace_launches__", "tenferro-rs trace launches/op"))

    has_layout_class = bool(layout_classes)
    if has_layout_class:
        header = (
            "| suite | benchmark | layout_class | dtype | threads | shape | "
            + " | ".join(label for _col, label in table_columns)
            + " |"
        )
        divider = (
            "|---|---|---|---:|---:|---|"
            + "|".join("---:" for _ in table_columns)
            + "|"
        )
    else:
        header = (
            "| suite | benchmark | dtype | threads | shape | "
            + " | ".join(label for _col, label in table_columns)
            + " |"
        )
        divider = (
            "|---|---|---:|---:|---|"
            + "|".join("---:" for _ in table_columns)
            + "|"
        )
    lines = [
        "## CPU Benchmark Items",
        "",
        "Median ± IQR (ms). Missing backends are shown as `-`.",
        "",
        header,
        divider,
    ]

    if small_sampling_policies:
        if all(policy in {"bounded_batch", "bounded_batch_shared_cpu"} for policy in small_sampling_policies):
            if legacy_unsupported_eager_backward and measured_eager_backward:
                eager_policy = (
                    f"{EAGER_SESSION_POLICY_TEXT} Eager backward rows shown as unsupported come "
                    "from runs recorded before the harness measured them."
                )
            elif legacy_unsupported_eager_backward:
                eager_policy = LEGACY_EAGER_BACKWARD_TEXT
            else:
                eager_policy = EAGER_SESSION_POLICY_TEXT
            lines[2:2] = [f"Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. {eager_policy} Raw JSONL records contain batch durations and operation counts.", ""]
        else:
            lines[2:2] = ["**Small rows are isolated-call diagnostics, not shared-session throughput. See cpu/session_matrix and cpu/small_work for standard short-operation results.**", ""]

    for key in sorted(by_key):
        suite, benchmark, dtype, threads, shape = key
        values = by_key[key]
        cells = []
        for col, _label in table_columns:
            if col == "__trace_launches__":
                count = trace_launches.get(key)
                cells.append(str(count) if count is not None else "-")
            else:
                cells.append(values.get(col, "-"))
        if has_layout_class:
            row = [
                suite,
                f"`{benchmark}`",
                layout_classes.get(key, "-"),
                dtype,
                threads,
                f"`{shape}`",
                *cells,
            ]
        else:
            row = [
                suite,
                f"`{benchmark}`",
                dtype,
                threads,
                f"`{shape}`",
                *cells,
            ]
        lines.append("| " + " | ".join(row) + " |")

    lines.extend(cell_corrections.page_note(rows_by_path))
    lines.extend(superseded_rows.page_note(superseded_entries))

    if launch_details:
        lines.extend([
            "",
            "## Trace launch counts",
            "",
            "Per-operation trace launch and elementwise-region counters recorded on a steady-state untimed pass.",
            "",
            "| suite | benchmark | dtype | threads | shape | backend | launches/op | planned commands | submissions/op | planned regions (ops) | fused/op | fallback/op |",
            "|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for (key, backend), info in sorted(launch_details.items()):
            suite, benchmark, dtype, threads, shape = key
            lines.append(
                f"| {suite} | `{benchmark}` | {dtype} | {threads} | `{shape}` | {BACKEND_LABELS.get(backend, backend)} | "
                f"{info['launches_per_op']} | {info['planned_commands']} | {info['submissions_per_op']} | "
                f"{info['planned_regions']} | {info['fused_per_op']} | {info['fallback_per_op']} |"
            )

    if failed_cells:
        lines.extend([
            "",
            "## Failed cells",
            "",
            "Cells that failed to run carry no timing number and report their recorded error here.",
            "",
            "| suite | benchmark | dtype | threads | shape | backend | status | error |",
            "|---|---|---:|---:|---|---|---|---|",
        ])
        for key, backend, status_text, error_text in sorted(failed_cells):
            suite, benchmark, dtype, threads, shape = key
            safe_error = error_text.replace("|", "/")
            lines.append(
                f"| {suite} | `{benchmark}` | {dtype} | {threads} | `{shape}` | {BACKEND_LABELS.get(backend, backend)} | {status_text} | {safe_error} |"
            )

    if batch_timings:
        lines.extend(["", "## Short-operation batches", "",
                      "Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.", "",
                      "| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |",
                      "|---|---|---|---:|---|---:|---:|---:|"])
        for (key, backend), (count, total) in sorted(batch_timings.items()):
            lines.append(f"| {key[1]} | {key[2]} | `{key[4]}` | {key[3]} | {BACKEND_LABELS.get(backend, backend)} | {count} | {total:.6f} | {total * 1e6 / count:.2f} |")

    spread_findings = plausibility_findings(timings)
    lines.extend(
        [
            "",
            "## Cross-Backend Spread Audit",
            "",
            (
                "Rows with a successful cell more than 10x faster than the slowest "
                "successful cell are flagged for operation-specific review. This "
                "cross-backend spread check is a warning, not a correctness verdict."
            ),
            "",
        ]
    )
    if spread_findings:
        lines.extend(spread_findings)
    else:
        lines.append("No cross-backend spread above 10x was detected.")

    physical_findings = physical_bound_findings(timings)
    lines.extend(
        [
            "",
            "## Physical Bound Audit",
            "",
            (
                "This independent check derives minimum logical bytes from dtype and shape "
                "for materializing public API operations, plus conservative operation FLOPs "
                "for reductions, Frobenius norms, matrix products, triangular solves, and "
                "recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) "
                "are parsed explicitly. Operations whose touched region cannot be inferred "
                "conservatively from the reported shape are left unmodeled. "
                "It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped "
                "at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting "
                "lower bound is flagged. These deliberately generous ceilings are a sanity "
                "screen, not a performance gate."
            ),
            "",
        ]
    )
    if physical_findings:
        lines.extend(physical_findings)
    else:
        lines.append("No cell exceeded the conservative physical bound by more than 10x.")

    return clean_markdown_eof("\n".join(lines))


def build_summary(
    paths: list[Path],
    run_metadata: dict | None = None,
    *,
    suite_id: str | None = None,
    run_dir: Path | None = None,
    cpu_model: str | None = None,
    include_retained: bool = False,
) -> dict:
    """Machine-readable sidecar for the same CSV rows the table is built from."""
    header = report_summary.metadata_from_run_metadata(run_metadata)
    hardware = dict(header["hardware"])
    if cpu_model:
        hardware["cpu"] = cpu_model
    if not hardware.get("cpu"):
        hardware["cpu"] = "unknown"
    resolved_suite = suite_id or header["suite_id"]
    if resolved_suite in (None, "", "cpu/einsum"):
        resolved_suite = "cpu/cpu_ops"
    rows = []
    threads_seen: set[int] = set()
    all_rows: list[dict[str, str]] = []
    seen_cells: set[tuple[tuple[str, str, str, str, str], str]] = set()
    for path in paths:
        path_rows = cell_corrections.read_rows(path)
        all_rows.extend(path_rows)
        for row in path_rows:
            path_key, path_backend, _path_value = normalize_row(row)
            if path_backend:
                seen_cells.add((path_key, path_backend))
    if include_retained:
        for row in superseded_rows.retained_rows_for_paths(paths, suite_id=resolved_suite):
            retained_key, retained_backend, _retained_value = normalize_row(row)
            if not retained_backend or (retained_key, retained_backend) in seen_cells:
                continue
            seen_cells.add((retained_key, retained_backend))
            all_rows.append(row)
    for row in all_rows:
        key, backend, _value = normalize_row(row)
        if not backend:
            continue
        suite, benchmark, dtype, threads, shape = key
        status = row_value(row, "status") or "ok"
        median_ms = row_value(row, "median_ms")
        if not median_ms:
            mean_us = row_value(row, "mean_us")
            if mean_us:
                median_ms = str(float(mean_us) / 1000.0)
        median = float(median_ms) if (median_ms and status == "ok") else None
        if status == "ok" and (median is None or median <= 0):
            median = None
        iqr_ms = row_value(row, "iqr_ms")
        iqr = float(iqr_ms) if iqr_ms else None
        if threads.isdigit():
            threads_seen.add(int(threads))
        cls = layout_policy.row_layout_class(row) or layout_policy.infer_from_case_id(benchmark)
        launches = _launches_per_op(row) if status == "ok" else None
        summary_row = report_summary.make_row(
            benchmark,
            backend,
            median,
            status=status,
            iqr=iqr,
            launches_per_op=launches,
            group=f"suite={suite} / dtype={dtype} / threads={threads} / shape={shape}",
            verified=status == "ok" and median is not None,
            reason=(
                row.get("reason")
                or (
                    row.get("notes")
                    if status in {"failed", "error", "runtime_failed", "verification_failed"}
                    else None
                )
                or None
            ),
            layout_class=cls,
        )
        rows.append(superseded_rows.apply_to_summary_row(resolved_suite, summary_row))
    if threads_seen:
        hardware["threads"] = sorted(threads_seen)
    return report_summary.build_document(
        rows,
        target_profile=header["target_profile"],
        suite_id=resolved_suite,
        timestamp=header["timestamp"],
        tenferro_commit=header["tenferro_commit"],
        hardware=hardware,
        unit="ms",
        **(report_summary.v2_provenance(run_dir, run_metadata) if run_dir is not None else {}),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csvfiles", nargs="+", type=Path)
    parser.add_argument("--run-metadata", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    markdown = format_table(args.csvfiles)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(markdown)
    else:
        sys.stdout.write(markdown)
    run_metadata = (
        report_summary.load_run_metadata(args.run_metadata)
        if args.run_metadata
        else report_summary.env_run_metadata()
    )
    run_dir = args.run_metadata.parent if args.run_metadata else None
    report_summary.maybe_write(
        build_summary(
            args.csvfiles,
            run_metadata,
            run_dir=run_dir,
            cpu_model=report_summary.cpu_model_from_run_dir(run_dir),
        ),
        summary_path=report_summary.summary_path_for_report(args.output) if args.output else None,
        env=os.environ,
    )


if __name__ == "__main__":
    main()
