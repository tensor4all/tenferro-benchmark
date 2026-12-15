#!/usr/bin/env python3
"""Format gpu/permutation JSON Lines results (Rust + Python runners) as Markdown.

Usage:
    python scripts/format_gpu_permutation_results.py \
        data/results/nvidia-gpu/gpu/permutation/<timestamp>/rust_output.jsonl \
        data/results/nvidia-gpu/gpu/permutation/<timestamp>/python_output.jsonl \
        [--run-metadata data/results/nvidia-gpu/gpu/permutation/<timestamp>/run.yaml]

Each input is a JSON Lines file where every line is one record produced by
src/bin/benchmark_gpu_permutation.rs or scripts/benchmark_gpu_permutation_python.py
(see docs/gpu-permutation-suite.md for the record shape). Modeled closely on
scripts/format_permutation_results.py (the cpu/permutation formatter), but:

- GPU info is embedded via scripts/collect_gpu_info.py instead of CPU info
  (mirrors how scripts/format_gpu_results.py embeds GPU info).
- There is no thread-count dimension on this suite: records carry `device`
  (a GPU name string) instead of `threads`, so this renders a single table
  rather than one table per thread count.
- Column order: tenferro-cuda-transpose, tenferro-cuda-to-contiguous,
  tenferro-cuda-destination-reuse, cutensor, pytorch-cuda,
  pytorch-cuda-allocating. The memcpy-d2d
  result is rendered once as a bandwidth baseline instead of as a mostly-empty
  comparison column.

Missing backends are shown as `-`; the fastest backend per row is bolded.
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
from collect_gpu_info import markdown as gpu_info_markdown, resolve_gpu_info  # noqa: E402

BACKEND_ORDER = [
    "tenferro-cuda-transpose",
    "tenferro-cuda-to-contiguous",
    "tenferro-cuda-destination-reuse",
    "cutensor",
    "pytorch-cuda",
    "pytorch-cuda-allocating",
]

BACKEND_LABELS = {
    "tenferro-cuda-transpose": "tenferro-rs CUDA transpose (ms)",
    "tenferro-cuda-to-contiguous": "tenferro-rs CUDA to_contiguous (ms)",
    "tenferro-cuda-destination-reuse": "tenferro-rs CUDA copy_read_into (ms)",
    "cutensor": "cuTENSOR (ms)",
    "pytorch-cuda": "PyTorch CUDA (ms)",
    "pytorch-cuda-allocating": "PyTorch CUDA allocating (ms)",
    "tenferro-webgpu-transpose-baseline": "tenferro-rs wgpu native (ms)",
    "tenferro-webgpu-to-contiguous": "tenferro-rs wgpu to_contiguous (ms)",
    "pytorch-mps": "PyTorch MPS (ms)",
    "jax-metal": "JAX Metal (ms)",
}

METAL_BACKEND_ORDER = [
    "tenferro-webgpu-transpose-baseline",
    "tenferro-webgpu-to-contiguous",
    "pytorch-mps",
    "jax-metal",
]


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
    if status in {"skipped", "not_configured", "runtime_failed"}:
        note = record.get("notes")
        return f"{status} ({note})" if note else status, None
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


def format_policy_table(records: list[dict[str, Any]]) -> list[str]:
    backend_order = (
        METAL_BACKEND_ORDER
        if any(record.get("target_profile") == "mac-gpu" for record in records)
        else BACKEND_ORDER
    )
    backend_order = [b for b in backend_order if any(r.get("backend") == b for r in records)]
    by_pattern: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in records:
        key = (record["pattern_id"], record.get("label", ""), record.get("dtype", "f64"))
        by_pattern[key][record["backend"]] = record

    lines = [
        "Median (p25 / p75) in ms. Missing backends are shown as `-`; the "
        "fastest backend per pattern is **bolded**.",
        "",
        "| pattern | label | " + " | ".join(BACKEND_LABELS[b] for b in backend_order) + " |",
        "|---|---|" + "|".join("---:" for _ in backend_order) + "|",
    ]

    for key in sorted(by_pattern):
        pattern_id, label, _dtype = key
        backends = by_pattern[key]
        if not any(backend in backends for backend in backend_order):
            continue
        cells = {b: format_cell(backends.get(b)) for b in backend_order}
        rendered = bold_fastest(cells)
        row = [f"`{pattern_id}`", label] + [rendered[b] for b in backend_order]
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    return lines


def format_table(records: list[dict[str, Any]]) -> list[str]:
    # Missing allocation metadata is unknown, never inferred as reuse.
    lines = []
    for policy, title in [(True, "Allocating output"), (False, "Reusing output"), (None, "Unknown output policy (legacy records)")]:
        group = [r for r in records if r.get("allocates_output", r.get("per_call_allocation")) is policy]
        if not group:
            continue
        lines.extend([f"## {title}", ""])
        lines.extend(format_policy_table(group))
    return lines


def format_markdown(
    records: list[dict[str, Any]],
    run_metadata: dict[str, Any] | None = None,
) -> str:
    lines = ["# GPU Permutation Benchmark Results", ""]
    if run_metadata:
        lines.extend(
            [
                f"- Target profile: `{run_metadata.get('target_profile', 'unknown')}`",
                f"- Suite: `{run_metadata.get('suite_id', 'gpu/permutation')}`",
                f"- Suite file: `{run_metadata.get('suite_file', 'benchmarks/gpu/permutation.yaml')}`",
                f"- Timestamp: `{run_metadata.get('timestamp', 'unknown')}`",
            ]
        )
        tenferro = run_metadata.get("tenferro_rs")
        if isinstance(tenferro, dict) and tenferro.get("commit"):
            lines.append(f"- tenferro-rs commit: `{tenferro['commit']}`")
        lines.append("")

    is_metal = any(record.get("target_profile") == "mac-gpu" for record in records)
    if is_metal:
        metal = (run_metadata or {}).get("metal", {})
        lines.append(f"- Metal device: `{metal.get('device_name', records[0].get('device', 'unknown'))}`")
        lines.append(f"- Runtime: `{metal.get('runtime', 'wgpu/Metal')}`")
        lines.append("")
    else:
        gpu_info = resolve_gpu_info(records, run_metadata)
        gpu_block = gpu_info_markdown(gpu_info).rstrip()
        if gpu_block:
            lines.append(gpu_block)
            lines.append("")

    if is_metal:
        lines.append(
            "`tenferro-webgpu-transpose-baseline` is the historical profile identifier "
            "for the native CubeCL structural path; the recorded tenferro revision and "
            "`TENFERRO_NATIVE_TRANSPOSE_TILE` value distinguish baseline and optimized runs. "
            "`tenferro-webgpu-to-contiguous` measures the public strided-view "
            "materialization path. PyTorch MPS and JAX Metal are logical "
            "framework comparisons; a backend without a Metal runtime is reported "
            "as `not_configured` and is never allowed to fall back to CPU. "
            "Every timed iteration ends with explicit device synchronization; "
            "correctness downloads and JIT compilation are outside timing. "
            "Both tenferro and PyTorch MPS allocate a fresh destination per timed "
            "call; the medians remain end-to-end host-API measurements rather than "
            "isolated kernel timings."
        )
        lines.append("")
        lines.append(
            "The mac-gpu patterns contain 3^15 or roughly 15 million f32 elements "
            "(about 60 MiB per tensor). The entry-gate baseline and development tile "
            "sweep were collected on M5. This is an accepted development substitute, "
            "but the final tile sweep must still be run on the issue's target M4 machine."
        )
        lines.append("")
    else:
        lines.append(
        "`tenferro-cuda-transpose` is the eager `TensorStructural::transpose` op on "
        "`CudaBackend` (compact col-major input only); `tenferro-cuda-to-contiguous` is "
        "`TypedTensor::backend_region_view` (source layout) + "
        "`TypedTensorView::transpose_view(perm)` + "
        "`TensorViewCanonicalization::to_contiguous` "
        "(accepts arbitrary source strides). Both allocate a fresh device tensor on every call "
        "and pair with `pytorch-cuda-allocating` (`src_permuted.permute(*reversed_axes).contiguous()`, "
        "fresh compact col-major allocation per call). "
        "`tenferro-cuda-destination-reuse` calls the public "
        "`CudaBackend::copy_read_into` override from a compact source into an inverse-permuted "
        "caller-owned destination view allocated once outside timing; it is the primary "
        "like-for-like column paired with `pytorch-cuda` (`dst_view.copy_(src_permuted)`) and "
        "`cutensor`, which also reuse a destination buffer allocated once per pattern. "
        "Allocation and reuse timings are always shown and charted separately; no ratio pairs "
        "an allocating arm with a destination-reusing arm. The production destination-reuse path "
        "uses the native CUDA copy kernel, so it is distinct from the raw cuTENSOR control. Its "
        "per-call destination-view metadata construction is included in the timed public API dispatch. "
        "`memcpy-d2d` only "
        "participates in the contiguous identity-permutation baseline pattern. "
        "Correctness is verified against a host-computed naive reference, downloaded "
        "outside any timed region, before any timing; a `FAILED` cell means that "
        "backend's output did not match the reference for that pattern. A `skipped` cell "
        "means the backend does not participate in that pattern's semantics (or, for "
        "`cutensor`, that the installed cuTENSOR library rejected the pattern's rank at "
        "runtime) -- both are reported as `skipped` rather than a failure."
        )
        lines.append("")
        lines.append(
        "The GPU-only pattern set is intentionally larger than the CPU permutation set: "
        "most rows contain 2^29 f64 elements (4 GiB per tensor) so A100-class "
        "measurements exercise steady-state device throughput at roughly the 10 ms "
        "scale instead of launch/synchronization overhead."
        )
        lines.append("")

    memcpy_record = next(
        (
            record
            for record in records
            if record.get("backend") in {"memcpy-d2d", "memcpy-metal-d2d"}
            and record.get("status") == "ok"
        ),
        None,
    )
    if memcpy_record is not None and memcpy_record.get("median_ms") is not None:
        bandwidth = memcpy_record.get("bandwidth_gbs")
        bandwidth_text = (
            f", {float(bandwidth):.2f} GB/s" if bandwidth is not None else ""
        )
        lines.extend(
            [
                "Device-copy baseline: "
                f"`{memcpy_record['backend']}` median {float(memcpy_record['median_ms']):.3f} ms"
                f"{bandwidth_text} for `{memcpy_record.get('pattern_id', 'memcpy baseline')}`. "
                "It is a bandwidth reference, not a permutation participant, so it is not "
                "shown as a table column.",
                "",
            ]
        )

    lines.extend(format_table(records))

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
) -> dict[str, Any]:
    """Machine-readable sidecar for the same records the Markdown is built from."""
    header = report_summary.metadata_from_run_metadata(run_metadata)
    hardware = dict(header["hardware"])
    is_metal = any(record.get("target_profile") == "mac-gpu" for record in records)
    if is_metal:
        metal = (run_metadata or {}).get("metal", {})
        if metal.get("device_name"):
            hardware.setdefault("gpu", metal["device_name"])
    else:
        gpu_info = resolve_gpu_info(records, run_metadata)
        if gpu_info.get("Name"):
            hardware.setdefault("gpu", gpu_info["Name"])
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
                group=record.get("label"),
                verified=record.get("correctness") == "passed",
                reason=(record.get("notes") if status != "ok" else None),
            )
        )
    rows += report_summary.rows_for_unrecorded_cases(
        rows, report_summary.planned_case_ids(run_metadata),
        suite_id=header["suite_id"] or "gpu/permutation"
    )
    return report_summary.build_document(
        rows,
        target_profile=header["target_profile"] or "nvidia-gpu",
        suite_id=header["suite_id"] or "gpu/permutation",
        timestamp=header["timestamp"],
        tenferro_commit=header["tenferro_commit"],
        hardware=hardware,
        unit="ms",
    )


def main() -> None:
    args = parse_args()
    records: list[dict[str, Any]] = []
    for input_path in args.inputs:
        if input_path.exists():
            records.extend(load_records(input_path))
        else:
            print(f"WARNING: {input_path} does not exist; skipping", file=sys.stderr)

    if not records:
        print("No gpu/permutation benchmark records found.", file=sys.stderr)
        sys.exit(1)

    run_metadata = load_run_metadata(args.run_metadata)
    markdown = format_markdown(records, run_metadata)
    summary = build_summary(records, run_metadata)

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
