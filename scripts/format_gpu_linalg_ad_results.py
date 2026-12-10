#!/usr/bin/env python3
"""Format GPU linalg JVP/VJP JSONL records as a backend comparison table."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

import report_summary

from collect_cpu_info import collect_cpu_info, markdown as cpu_info_markdown
from collect_gpu_info import markdown as gpu_info_markdown, resolve_gpu_info

BACKEND_ORDER = [
    "tenferro-cuda-trace",
    "tenferro-cuda-eager",
    "tenferro-cuda-trace-deferred-batch",
    "pytorch-cuda",
    "jax-cuda",
]

BACKEND_LABELS = {
    "tenferro-cuda-trace": "tenferro-rs CUDA trace",
    # The linalg AD timing table keeps this explicitly labelled per-call AD arm.
    "tenferro-cuda-eager": "tenferro-rs CUDA eager, per call, incl. AD prepare",
    "tenferro-cuda-trace-deferred-batch": "tenferro-rs CUDA trace (deferred batch throughput)",
    "pytorch-cuda": "PyTorch CUDA",
    "jax-cuda": "JAX CUDA JIT",
}

LOSS_NOTES = {
    "grad_sum_svd_s": "loss = sum(singular values); w.r.t. input matrix A",
    "grad_sum_qr": "loss = sum(Q) + sum(R); w.r.t. input matrix A",
    "grad_sum_eigh": "loss = sum(eigenvalues); w.r.t. SPD input matrix A",
    "grad_sum_lu": "loss = sum(L) + sum(U); w.r.t. input matrix A",
    "grad_sum_solve": "loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)",
}


def clean_markdown_eof(markdown: str) -> str:
    return markdown.rstrip() + "\n"


def load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open() as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def load_run_metadata(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    with path.open() as fh:
        metadata = yaml.safe_load(fh)
    return metadata if isinstance(metadata, dict) else None


def format_cell(record: dict[str, Any] | None) -> str:
    if record is None:
        return "-"
    status = record["status"]
    if status == "ok":
        median = record["timing"]["median_ms"]
        iqr = record["timing"]["iqr_ms"]
        if median is None:
            return "ok (missing median)"
        if iqr is None:
            return f"{median:.3f}"
        return f"{median:.3f} ± {iqr:.3f}"
    if status == "not_configured":
        return "not configured"
    return status.replace("_", " ")


def shape_from_problem_id(problem_id: str, loss: str) -> str:
    parts = problem_id.split("_")
    n = parts[-1]
    if loss == "grad_sum_solve":
        return f"{n}x{n},rhs=1"
    return f"{n}x{n}"


def problem_meta(problem_id: str) -> tuple[str, str, str]:
    # linalg_ad_{suite}_{loss}_{phase}_f64_{n}
    parts = problem_id.split("_")
    suite = parts[2]
    loss = "_".join(parts[3:-3])
    phase = parts[-3]
    benchmark = f"{loss}_{phase}"
    shape = shape_from_problem_id(problem_id, loss)
    return suite, benchmark, shape


def suite_regimes(run_metadata: dict[str, Any] | None) -> dict[str, str]:
    """The regime each case of this run declares, from the suite file it ran.

    A record carries no regime: the case declares its working class in the
    manifest, which is the same file the validator and the dashboard read. A
    suite that holds both classes is published in two sections, because a
    throughput row and a latency row are different measurements. A routine run
    records the path of its own selection snapshot, so the split follows the
    manifest the run was collected from rather than a later edit of the suite.
    """
    if not run_metadata or not run_metadata.get("suite_file"):
        return {}
    document = yaml.safe_load(Path(run_metadata["suite_file"]).read_text()) or {}
    default = (document.get("defaults") or {}).get("regime")
    # A case that declares no regime (and inherits none) is left out on
    # purpose: the caller refuses to guess which section it belongs to.
    return {
        problem["id"]: problem.get("regime") or default
        for problem in document.get("problems") or []
        if problem.get("id") and (problem.get("regime") or default)
    }


def format_markdown(
    records: list[dict[str, Any]],
    run_metadata: dict[str, Any] | None = None,
    *,
    allow_partial: bool = False,
) -> str:
    """Render the AD page.

    With `allow_partial`, a case an arm failed to record and a row with a
    failure status are published as such instead of refusing the page: the run
    still exits non-zero, and the missing cells are listed instead of numbered.
    """
    seen = set()
    for record in records:
        key = record["problem_id"], record["backend"]
        if key in seen or record["backend"] not in BACKEND_ORDER:
            raise ValueError(f"duplicate/unselected AD result: {key}")
        seen.add(key)
        if record["status"] == "ok":
            verification = record["verification"]
            verified = verification["status"] == "passed"
            if verified:
                if not verification.get("reference_backend"):
                    raise ValueError(f"unverified AD result: {key}")
                for field in ("max_abs_error", "max_rel_error", "residual"):
                    value = verification.get(field)
                    if value is None or not math.isfinite(value) or value < 0:
                        raise ValueError(f"invalid AD verification: {key}")
                if verification["residual"] > 1:
                    raise ValueError(f"AD verification exceeds tolerance: {key}")
            else:
                # A measure_only row is a measurement, not a verified one. It
                # publishes only when its manifest states why no check ran, and
                # it never carries the numbers a check would have produced.
                if verification["status"] != "not_run":
                    raise ValueError(f"unverified AD result: {key}")
                if not (verification.get("reason") or "").strip():
                    raise ValueError(f"unexplained unverified AD result: {key}")
                if verification.get("mode") != "measure_only":
                    raise ValueError(f"not_run AD result without measure_only: {key}")
                for field in ("max_abs_error", "max_rel_error", "residual"):
                    if verification.get(field) is not None:
                        raise ValueError(f"not_run AD result carries a check value: {key}")
            sampling = json.loads(record["execution"]["notes"])["sampling"]
            if record["suite_id"] == "gpu/linalg_ad_latency":
                scope = "steady_state_host_api_plus_device_sync"
                if (record["timing"].get("timing_scope") != scope
                        or sampling.get("scope") != scope
                        or sampling.get("synchronization_policy") != "after_each_operation"):
                    raise ValueError(f"AD latency timing boundary mismatch; recollect legacy rows (issue #309): {key}")
            count, samples = sampling["operations_per_sample"], sampling["batch_ms"]
            if not isinstance(count, int) or count < 1 or len(samples) != record["timing"]["timed_runs"] or not samples:
                raise ValueError(f"invalid AD sampling: {key}")
            if any(not math.isfinite(v) or v <= 0 for v in samples):
                raise ValueError(f"invalid AD batch durations: {key}")
        elif record["status"] != "unsupported":
            if not allow_partial:
                raise ValueError(f"cannot publish AD status {record['status']}: {key}")
            if not (report_summary.recorded_reason(record) or "").strip():
                raise ValueError(f"failed AD row without a reason: {key}")
    missing: list[tuple[str, str]] = []
    if run_metadata and run_metadata.get("suite_file"):
        suite = yaml.safe_load(Path(run_metadata["suite_file"]).read_text())
        expected = {(p["id"], b) for p in suite["problems"] for b in suite["backends"]}
        if seen != expected:
            if not allow_partial:
                raise ValueError(f"incomplete/unselected AD matrix: missing={sorted(expected-seen)}, extra={sorted(seen-expected)}")
            missing = sorted(expected - seen)
    by_key: dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    case_of: dict[tuple[str, str, str, str], str] = {}
    for record in records:
        suite, benchmark, shape = problem_meta(record["problem_id"])
        key = (suite, benchmark, "f64", shape)
        backend = record["backend"]
        if backend in BACKEND_ORDER:
            by_key[key][backend] = record
            case_of[key] = record["problem_id"]

    lines = ["# GPU Linalg JVP/VJP Benchmark Results", ""]
    if run_metadata:
        lines.extend(
            [
                f"- Target profile: `{run_metadata.get('target_profile', 'nvidia-gpu')}`",
                f"- Suite: `{run_metadata.get('suite_id', 'gpu/linalg_jvp_vjp')}`",
                f"- Suite file: `{run_metadata.get('suite_file', 'benchmarks/gpu/linalg_jvp_vjp.yaml')}`",
                f"- Timestamp: `{run_metadata.get('timestamp', 'unknown')}`",
            ]
        )
        tenferro = run_metadata.get("tenferro_rs")
        if isinstance(tenferro, dict) and tenferro.get("commit"):
            lines.append(f"- tenferro-rs commit: `{tenferro['commit']}`")
        lines.append("")

    gpu_info = resolve_gpu_info(records, run_metadata)
    gpu_markdown = gpu_info_markdown(gpu_info)
    if gpu_markdown:
        lines.append(gpu_markdown.rstrip())
        lines.append("")
    lines.append(cpu_info_markdown(collect_cpu_info()).rstrip())
    lines.append("")
    lines.append("Median ± IQR (ms). Missing backends are shown as `-`.")
    lines.append("")
    lines.append(
        "tenferro-rs JVP/VJP use trace-mode `AdContext` on CUDA; PyTorch uses "
        "`torch.func.jvp` / `vjp` on CUDA."
    )
    lines.append("JAX uses an explicitly lowered/compiled whole-operation JIT; compilation and lazy initialization occur before sampling. Primal loss and first-order derivatives with respect to A are both returned; the check that backs each row is stated below, and a row that carries none is marked as not checked. RHS and derivative seeds are prepared before timing.")
    if any(record["backend"] == "tenferro-cuda-eager" for record in records):
        lines.append("The `tenferro-rs CUDA eager` column runs the same logical case through the eager API on one caller-held CUDA engine. Unlike the trace row, the eager API exposes no separate preparation step, so its own AD preparation is inside the sample together with the forward pass; the forward and derivative scope matches the trace column.")
    lines.append("Standard and latency AD rows time one prepared operation plus device completion per call on every backend, repeated in bounded batches. tenferro uses Runtime::run on a reusable caller-held CUDA engine. Fixtures, transfers, graph construction, compilation, preparation and initialization are untimed; output conversion and verification follow the stopped clock. Small rows measure API latency, not kernel throughput. Legacy session-entry measurements require recollection (issue #309). Any unsupported row retains its actual reason in the raw records.")
    if any(
        record["backend"] == "tenferro-cuda-trace-deferred-batch" for record in records
    ):
        lines.append(
            "Rows whose backend name ends in `-deferred-batch` are **throughput mode**: each "
            "timed sample enqueues K deferred prepared runs "
            "(`Runtime::run`) on one caller-held CUDA engine and pays one "
            "native CUDA synchronization barrier, so the reported per-operation time is "
            "`sample_ms / K`. They measure batched throughput and are not comparable with, "
            "and never averaged together with, the per-call latency rows above."
        )
    lines.append(
        "Inputs are uploaded to the GPU before timed runs; initial host-to-device "
        "transfer is outside the timed region."
    )
    lines.append(
        "Timed runs include the host API call and backend-native device synchronization "
        "without downloading AD outputs in the timed region."
    )
    # Which check backs each number is part of the report: a reader must never
    # have to assume a row was compared against a reference.
    mode_notes = {
        "cpu_reference": "re-executed on the CPU in f64 and compared element by element",
        "analytic": "compared element by element against a closed-form derivative "
                    "built on the accelerator",
        "finite_difference": "directional derivative compared with a central difference "
                             "of the primal loss at a step derived from f64 precision",
        "measure_only": "**not verified**: the manifest declares this case measurement-only",
    }
    modes_present = sorted(
        {record["verification"].get("mode") or "cpu_reference"
         for record in records if record["status"] == "ok"}
    )
    if modes_present != ["cpu_reference"]:
        lines.append(
            "Verification modes: "
            + "; ".join(f"`{mode}` ({mode_notes.get(mode, 'unrecorded check')})"
                        for mode in modes_present)
            + ". Every mode is held to the suite's own rtol/atol."
        )
    unchecked = [
        record for record in records
        if record["status"] == "ok" and record["verification"]["status"] == "not_run"
    ]
    if unchecked:
        lines.append(
            "Rows marked as not checked: "
            + "; ".join(
                f"`{record['problem_id']}` ({record['verification']['reason']})"
                for record in unchecked
            )
            + ". Their numbers are measurements only."
        )
    suites_present = {suite for suite, _, _, _ in by_key}
    if "small" in suites_present:
        lines.append("Small cases (n=2, 4, 8) use bounded batches of repeated declared operations with retained outputs. They compare steady-state API latency, not isolated GPU throughput. Native synchronization completes each operation; numerical downloads are outside timing.")
    if suites_present == {"small"}:
        lines.append(
            "This suite exists to measure single-call latency and per-op overhead: the "
            "device kernels are a small fraction of each row, so the numbers are not GPU "
            "throughput. GPU-sized AD results live in `result/nvidia-gpu/gpu/linalg_jvp_vjp.md`."
        )
    if missing:
        lines.append(
            "Not measured: "
            + "; ".join(f"`{case}` on `{backend}`" for case, backend in missing)
            + ". These cells carry no number; the run reports the failure."
        )
    failed = [
        record for record in records
        if record["status"] not in {"ok", "unsupported", "verification_only"}
    ]
    if failed:
        lines.append(
            "Rows with a failure status: "
            + "; ".join(
                f"`{record['problem_id']}` on `{record['backend']}` "
                f"({record['status']}: "
                f"{str(report_summary.recorded_reason(record) or '').replace('|', '/')})"
                for record in sorted(failed, key=lambda r: (r["problem_id"], r["backend"]))
            )
            + "."
        )
    lines.append("")

    lines.extend(["## Linalg JVP/VJP Benchmark Items", ""])
    regimes = suite_regimes(run_metadata)
    keys = sorted(by_key)
    sections: list[tuple[str | None, list[tuple[str, str, str, str]]]] = [(None, keys)]
    if run_metadata and run_metadata.get("suite_file"):
        # Fail closed, including when the file declares no regime at all: a case
        # the suite does not place in a regime is a broken manifest, not a
        # latency row. Classifying it by omission would put a compute-bound
        # number in the latency table.
        undeclared = sorted({case_of[key] for key in keys if case_of[key] not in regimes})
        if undeclared:
            raise ValueError(
                "cannot place these AD cases in a regime: " + ", ".join(undeclared)
            )
    if regimes:
        throughput = [key for key in keys if regimes[case_of[key]] == "throughput"]
        latency = [key for key in keys if regimes[case_of[key]] != "throughput"]
        if throughput and latency:
            sections = [("Throughput regime", throughput), ("Latency regime", latency)]
    for title, section_keys in sections:
        if title:
            lines.extend(
                [
                    f"### {title}",
                    "",
                    (
                        "Compute-bound rows: every case here is over its family's floor in "
                        "`docs/regime-floors.md`. They are never averaged with, or read as a "
                        "ratio against, the other section."
                        if title == "Throughput regime"
                        else "Per-call latency rows: the device kernels are a small fraction of "
                        "each number, so these are not GPU throughput."
                    ),
                    "",
                ]
            )
        lines.extend(
            [
                "| suite | benchmark | dtype | shape | "
                + " | ".join(BACKEND_LABELS[b] for b in BACKEND_ORDER)
                + " |",
                "|---|---|---:|---|"
                + "|".join("---:" for _ in BACKEND_ORDER)
                + "|",
            ]
        )
        for suite, benchmark, dtype, shape in section_keys:
            backends = by_key[(suite, benchmark, dtype, shape)]
            row = [
                suite,
                f"`{benchmark}`",
                dtype,
                f"`{shape}`",
                *(format_cell(backends.get(backend)) for backend in BACKEND_ORDER),
            ]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    if lines[-1] == "":
        lines.pop()

    lines.extend(["", "## Sampling and unsupported routes", "", "| Case | Backend | Ops/sample | Samples | Scope / reason |", "| --- | --- | ---: | ---: | --- |"])
    for record in records:
        if record["status"] == "ok":
            sample = json.loads(record["execution"]["notes"])["sampling"]
            count, samples, scope = sample["operations_per_sample"], len(sample["batch_ms"]), record["timing"]["timing_scope"]
            if record["backend"] == "tenferro-cuda-trace-deferred-batch":
                # Throughput rows declare their own batched scope.
                scope = sample.get("scope", scope)
        else:
            reason = (report_summary.recorded_reason(record)
                      or record["execution"].get("unsupported_reason")
                      or "no reason recorded")
            count, samples, scope = "—", "—", reason
        lines.append(f"| {record['problem_id']} | {record['backend']} | {count} | {samples} | {scope.replace('|', '/')} |")
    covered = sorted({benchmark.rsplit("_", 1)[0] for _, benchmark, _, _ in by_key})
    if covered:
        lines.extend(["", "## Loss Definitions", ""])
        for op in covered:
            note = LOSS_NOTES.get(op)
            if note:
                lines.append(f"- `{op}`: {note}")

    return clean_markdown_eof("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--run-metadata", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-partial", action="store_true",
                        help="render the rows that ran when an arm failed or a case is missing")
    return parser.parse_args()


def expected_case_keys(run_metadata: dict[str, Any] | None) -> list[str]:
    """The planned ``suite:problem:backend`` keys, from the same plan as the page.

    The routine driver stamps `collection.selected_case_ids`, but the standalone
    linalg AD driver only names its suite file. The Markdown takes its matrix
    from that file, so the sidecar has to take the same one: otherwise a cell the
    page calls "not measured" is simply absent from the summary.
    """
    keys = report_summary.planned_case_ids(run_metadata)
    if keys:
        return keys
    if not run_metadata or not run_metadata.get("suite_file"):
        return []
    suite = yaml.safe_load(Path(run_metadata["suite_file"]).read_text())
    suite_id = run_metadata.get("suite_id") or suite.get("suite_id")
    return [f'{suite_id}:{problem["id"]}:{backend}'
            for problem in suite.get("problems") or []
            for backend in suite.get("backends") or []]


def build_summary(
    records: list[dict[str, Any]],
    run_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Machine-readable sidecar for the same records the Markdown is built from."""
    header = report_summary.metadata_from_run_metadata(run_metadata)
    hardware = dict(header["hardware"])
    gpu_info = resolve_gpu_info(records, run_metadata)
    if gpu_info.get("Name"):
        hardware.setdefault("gpu", gpu_info["Name"])

    def group(record: dict[str, Any]) -> str:
        _suite, benchmark, _shape = problem_meta(record["problem_id"])
        return benchmark

    rows = report_summary.rows_from_gpu_records(records, group=group)
    rows += report_summary.rows_for_unrecorded_cases(
        rows, expected_case_keys(run_metadata), suite_id=header["suite_id"]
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
    markdown = format_markdown(
        records,
        run_metadata,
        allow_partial=args.allow_partial,
    )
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
