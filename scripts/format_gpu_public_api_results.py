#!/usr/bin/env python3
"""Validate a complete public API matrix and publish medians/IQRs in microseconds."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml

import gpu_bandwidth_guard as guard
import layout_class as layout_policy
import superseded_rows
from format_gpu_results import EAGER_BACKEND, EAGER_NOTE, EAGER_SECTION

GIGABYTE = 1e9
# The routine driver adds these after the public-API collector renders its page.
# They remain in run.yaml with the routine selection and suite wall times.
ROUTINE_COLLECTION_FIELDS = {
    "effort", "gpu_routine_manifest_version", "gpu_routine_selection_file",
    "gpu_routine_vendor_arms", "expected_case_ids", "selected_case_ids",
    "suite_started_at", "suite_finished_at", "suite_seconds",
}


def read_route_notes(suite, rows, backends):
    """The route each arm recorded for its transposed-read rows, quoted from records.jsonl."""
    read_cases = [case["id"] for case in suite["cases"] if case.get("read_op")]
    lines = []
    for backend in backends:
        routes = sorted({(rows[case_id, backend].get("read_route") or "", rows[case_id, backend]["input_layout_policy"])
                         for case_id in read_cases
                         if rows[case_id, backend]["status"] == "ok" and rows[case_id, backend].get("input_layout_policy")})
        for route, policy in routes:
            lines.append(f"- `{backend}` transposed reads: {route + '; ' if route else ''}{policy}.")
    return lines + [""] if lines else []


def compile_note(accounting):
    """One sentence naming this run's compile, from the totals the run recorded.

    A Rust arm cannot time NVRTC alone, so the run publishes the module count and the
    untimed wall of the cases that compiled, never a compile interval. Nothing here is
    taken from another run: a page describes the run that produced it.
    """
    modules = accounting["modules_compiled"]
    if modules:
        note = (f'This run compiled **{modules} NVRTC modules** in '
                f'{accounting["compiling_processes"]} of its arms, because the CUDA '
                f'artifact cache started cold.')
        wall = accounting.get("untimed_wall_seconds")
        if isinstance(wall, (int, float)):
            note += (f' The untimed wall of the cases that compiled is **{wall:.1f} s** of its '
                     f'{accounting["case_wall_seconds"]:.1f} s of recorded case wall clock, and '
                     f'that wall also holds their fixture read, transfers and verification, so '
                     f'it is not a compile time.')
        return note
    return ('This run did not compile: no NVRTC module was built in any of its arms. That '
            'describes this run only, and does not show that the CUDA artifact cache was warm.')


def load_rows(suite, paths, *, verify_only=False, allow_partial=False):
    """The rows this page needs.

    With `allow_partial`, a case an arm never reached is carried as a `missing`
    row and a failed row is published as a failure instead of refusing the whole
    page. The run still exits non-zero; this only decides whether the rows that
    did run get a report.
    """
    wanted = {(c["id"], b) for c in suite["cases"] for b in suite["backends"]}
    rows = {}
    for path in paths:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = row["case_id"], row["backend"]
            if key in rows or key not in wanted:
                raise ValueError(f"duplicate or unselected result: {key}")
            if row["status"] == ("verification_only" if verify_only else "ok"):
                error = row["verification"]["max_error_over_tolerance"]
                if not math.isfinite(error) or error > 1 or error < 0:
                    raise ValueError(f"invalid verification: {key}")
                if verify_only:
                    if row.get("timing") is not None:
                        raise ValueError(f"timing present in verification-only result: {key}")
                else:
                    timing = row["timing"]
                    count = timing["operations_per_sample"]
                    samples = timing["batch_ms"]
                    if not isinstance(count, int) or count < 1 or not samples or any(not math.isfinite(v) or v <= 0 for v in samples):
                        raise ValueError(f"invalid sampling: {key}")
                    row["samples_us"] = np.asarray(samples) * 1000 / count
            elif row["status"] == "unsupported":
                if not row.get("reason") or row.get("timing") is not None:
                    raise ValueError(f"invalid unsupported disposition: {key}")
                if row.get("cuda_implementation_verified"):
                    error = row["verification"]["max_error_over_tolerance"]
                    if not math.isfinite(error) or not 0 <= error <= 1:
                        raise ValueError(f"invalid excluded verification: {key}")
            elif allow_partial:
                reason = (row.get("reason") or "").strip()
                row["reason"] = reason or f"{row['status']}: no reason recorded"
            else:
                raise ValueError(f"cannot publish failed measurement {key}: {row.get('reason')}; raw run retained")
            rows[key] = row
    if rows.keys() != wanted:
        if not allow_partial:
            raise ValueError(f"missing results: {sorted(wanted - rows.keys())}")
        for key in sorted(wanted - rows.keys()):
            rows[key] = {"case_id": key[0], "backend": key[1], "status": "missing",
                         "reason": "missing: the arm recorded no row for this case"}
    return rows


BATCHING_MARK = "†"


def mixed_batching_cases(suite, rows):
    """Case ids whose measured arms timed a different number of operations per sample.

    The per-operation median divides each batch by its own count, but a batch of 32 and
    a batch of 16 amortise launch and synchronization differently, so the two arms'
    values are an approximate comparison, not a like-for-like one (#336).
    """
    mixed = set()
    for case in suite["cases"]:
        counts = {rows[case["id"], backend]["timing"]["operations_per_sample"]
                  for backend in suite["backends"]
                  if rows[case["id"], backend]["status"] == "ok"}
        if len(counts) > 1:
            mixed.add(case["id"])
    return mixed


def _launches_per_op(row):
    value = row.get("launches_per_op")
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def timing_table(cases, backends, rows, mixed, suite_id=""):
    launch_backends = {
        backend
        for backend in backends
        if any(_launches_per_op(rows[case["id"], backend]) is not None for case in cases)
    }
    headers = []
    for backend in backends:
        headers.append(backend)
        if backend in launch_backends:
            headers.append(f"{backend} launches/op")
    has_layout = any(
        case.get("layout_class") or layout_policy.infer_from_case_id(case["id"])
        for case in cases
    )
    if has_layout:
        lines = ['| Case | Layout class | ' + ' | '.join(headers) + ' |',
                 '| --- | --- | ' + ' | '.join(['---:'] * len(headers)) + ' |']
    else:
        lines = ['| Case | ' + ' | '.join(headers) + ' |',
                 '| --- | ' + ' | '.join(['---:'] * len(headers)) + ' |']
    for case in cases:
        case_id = case["id"]
        cls = case.get("layout_class") or layout_policy.infer_from_case_id(case_id)
        sup = superseded_rows.entry(suite_id, case_id, layout_class=cls) if suite_id else None
        cells = [case_id + (f" {BATCHING_MARK}" if case_id in mixed else "")]
        if has_layout:
            cells.append(cls or "—")
        for backend in backends:
            row = rows[case_id, backend]
            if row["status"] == "ok":
                samples = row["samples_us"]
                iqr = np.percentile(samples, 75) - np.percentile(samples, 25)
                cell = f'{np.median(samples):.3f} ({iqr:.3f})'
                if sup:
                    cell += " (superseded)"
                cells.append(cell)
            else:
                cells.append(row["status"])
            if backend in launch_backends:
                launches = _launches_per_op(row)
                cells.append(str(launches) if launches is not None else "—")
        lines.append('| ' + ' | '.join(cells) + ' |')
    return lines + [""]


def trace_launch_table(cases, backends, rows):
    trace_rows = []
    for case in cases:
        case_id = case["id"]
        for backend in backends:
            row = rows[case_id, backend]
            plan = row.get("trace_plan")
            if isinstance(plan, dict):
                trace_rows.append((case_id, backend, row, plan))
    if not trace_rows:
        return []
    lines = [
        "## Trace launch counts",
        "",
        "Per-operation CUDA kernel launches (`CudaRuntime::stats().retirement.launches`) "
        "and prepared trace plan counters recorded on a steady-state untimed pass.",
        "",
        "| Case | Backend | Launches/op | Planned commands | Submissions/op | Planned regions (ops) | Fused/op | Fallback/op |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case_id, backend, row, plan in trace_rows:
        launches = _launches_per_op(row)
        launches_cell = str(launches) if launches is not None else "—"
        planned_cmds = plan.get("execution_command_count", "—")
        submissions = plan.get("execution_submissions_per_op", "—")
        regions = plan.get("elementwise_regions_planned")
        covered = plan.get("elementwise_region_instructions")
        region_cell = (
            f"{regions} ({covered})"
            if isinstance(regions, int) and isinstance(covered, int)
            else "—"
        )
        fused = plan.get("elementwise_regions_fused_per_op", "—")
        fallback = plan.get("elementwise_regions_fallback_per_op", "—")
        lines.append(
            f"| {case_id} | {backend} | {launches_cell} | {planned_cmds} | {submissions} | {region_cell} | {fused} | {fallback} |"
        )
    return lines + [""]


def render(suite, paths, metadata, timestamp, run_path=None, allow_partial=False):
    rows = load_rows(suite, paths, allow_partial=allow_partial)
    mixed = mixed_batching_cases(suite, rows)
    calibration = guard.calibration_of(metadata)
    for row in rows.values():
        if row["status"] != "ok":
            row.pop("samples_us", None)
    backends = suite["backends"]
    measured = sum(row["status"] == "ok" for row in rows.values())
    unsupported = sum(row["status"] == "unsupported" for row in rows.values())
    excluded_verified = sum(row["status"] == "unsupported" and bool(row.get("cuda_implementation_verified")) for row in rows.values())
    not_measured = sorted((key, row) for key, row in rows.items()
                          if row["status"] not in {"ok", "unsupported"})
    missing = sum(row["status"] == "missing" for _, row in not_measured)
    failed = len(not_measured) - missing
    # The declared run is the one the page names, including a run collected under
    # an earlier suite-directory layout.
    raw_run = str(run_path or f'data/results/nvidia-gpu/{suite["suite_id"]}/{timestamp}').rstrip("/")
    if not suite.get("description"):
        raise ValueError("suite selection records no 'description'; the page note "
                         "that says what its shape class means cannot be written")
    text = [f'# {suite["suite_id"]}: CUDA public API benchmark', "",
            f'Measured cells: **{measured}**. Unsupported cells: **{unsupported}**, including **{excluded_verified}** numerically verified but timing-excluded cells. Unsupported cells do not count as measured coverage.', ""]
    if not_measured:
        text += [f'Not measured cells: **{len(not_measured)}** ({failed} failed, {missing} never recorded). They carry no number and count as no coverage; the run reports failure.', ""]
    if calibration:
        text += [f'Logical traffic: this run measured a plain device copy of {calibration["buffer_bytes"]} bytes at **{calibration["bytes_per_second"] / GIGABYTE:.1f} GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case\'s implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.', ""]
    else:
        text += ['This run metadata records no device copy rate, so the records carry the logical bytes without a copy ratio.', ""]
    text += [f'Raw run: `{raw_run}/`.', "",
            " ".join(str(suite["description"]).split()), ""]
    accounting = (metadata.get("collection") or {}).get("compile")
    if accounting:
        # This run's own compile accounting: the module count and the untimed wall of the
        # cases that compiled. No other run's figures are quoted here.
        text += [compile_note(accounting), ""]
    text += [
            'Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.', "",
            f'Cases marked {BATCHING_MARK} (**{len(mixed)}** of {len(suite["cases"])}) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.', "",
            'Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.', "",
            'All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.', ""]
    if any(case.get("dtype") in {"i32", "i64"} for case in suite["cases"]):
        text += [
            'I32/I64 outputs require exact integer equality without conversion to floating point. Division and remainder truncate toward zero; axis-1 sum preserves the input dtype. Arithmetic fixtures avoid overflow, and I64 unary/order fixtures include values above 2**53 to detect loss of integer precision. A zero verification value in these rows means exact equality.', ""]
    if any(case.get("op") == "reshape" for case in suite["cases"]):
        text += [
            'Reshape-copy cases add a leading singleton dimension and materialize the full output. Direct Tensor.reshape and EagerSession.reshape copy device data; PyTorch calls public view_copy. Direct/PyTorch initial/final allocation-pointer checks are untimed and reject input aliasing. Eager reshape copies its input before returning a descriptor view; original CUDA placement/shape/dtype are checked and a public inspection copy is made outside timing. JAX reshape has no established matching owned-output guarantee and remains unsupported; reshape-plus-copy composition is not substituted.', ""]
    if any(case.get("op") == "stack" for case in suite["cases"]):
        text += [
            'Stack selects actual public Tensor.stack/EagerSession.stack with two distinct inputs and axis 0 or 2. Their intrinsic intermediate allocations are part of this public stack operation. PyTorch/JAX use native stack; final outputs are fully verified. Direct Rust initial/final pointer checks reject aliasing either input outside timing; eager original descriptors are checked before any untimed inspection copy.', ""]
    if any(case.get("read_op") for case in suite["cases"]):
        text += [
            'Transposed-read cases use prepared native CUDA views in tenferro and PyTorch. JAX materializes `.T` as a contiguous row-major buffer before timing rather than reading a strided view; its columns do not claim an equivalent public strided-view contract and JAX ratios are excluded from charts and ratio tables for `*_strided_read` rows (`tenferro-benchmark#628`). View creation and input conversion are outside timing.', ""]
        text += read_route_notes(suite, rows, backends)
    if any(case.get("jax_ref_addupdate") for case in suite["cases"]):
        text += [
            'Unit-coefficient AXPBY uses native JAX Ref.addupdate with caller-owned fixed buffers. Its synchronization includes one GPU scalar completion token per destination and block_until_ready; tokens are retained through clock stop and included in the logical retention bound. Helper compilation and seed restoration are untimed. Full Ref snapshots are used only for untimed inspection. This scalar-token synchronization cost is included in the reported latency; it performs no full output copy or D2H transfer inside timing.', ""]
    if any(case.get("op") == "dot_general_axes" and case.get("variant") == "batch" for case in suite["cases"]):
        text += [
            'Generalized batch dot preserves native output order: tenferro [m,n,b], PyTorch/JAX [b,m,n]. Input permutation views and dimension-number configurations are prepared before timing. Output axes are normalized only on downloaded CPU arrays for verification; no timed output transpose or copy is added.', ""]
    if any(case.get("op", "").startswith("einsum_plan") for case in suite["cases"]):
        text += [
            'Prepared einsum uses the public ConcreteEinsumPlan for ik,kj->ij, built once outside execution and sampling. Native matrix multiplication/reuse/accumulation references match the selected mathematical and output-ownership contracts; they do not assert an equivalent prepared-plan interface. Transposed input views/values, read/write handles and accumulation seed restoration are untimed.', ""]
    if "tenferro-cuda-trace" in backends:
        text += [
            'The `tenferro-cuda-trace` arm traces, compiles, and prepares each operation graph once outside timing and times repeated steady-state execution on the caller-held CUDA engine; per-op CUDA kernel launch counts (`launches/op`) are measured on an untimed steady-state pass.', ""]
    if any(case.get("layout_class") or layout_policy.infer_from_case_id(case["id"]) for case in suite["cases"]):
        text += [
            'Axis-specific cases declare a `layout_class` (`contiguous_axis` or `strided_axis`) in both the case id and the Layout class column (`tenferro-benchmark#626`). Backends are paired by physical memory access pattern in their native layout (column-major `tenferro-*` vs row-major `pytorch-*`/`jax-*`), and both classes are reported as separate rows.', ""]
    headline_backends = [backend for backend in backends if backend != EAGER_BACKEND]
    if headline_backends:
        text += timing_table(suite["cases"], headline_backends, rows, mixed, suite_id=suite["suite_id"])
    if EAGER_BACKEND in backends:
        text += [f"## {EAGER_SECTION}", "", EAGER_NOTE, ""]
        text += timing_table(suite["cases"], [EAGER_BACKEND], rows, mixed, suite_id=suite["suite_id"])
    text += trace_launch_table(suite["cases"], backends, rows)
    text += ["## Sampling", "", "| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    # Sorted, so the page does not depend on the order the backends' files were
    # passed in (the collector starts Rust arms before Python arms).
    for key, row in sorted(rows.items()):
        traffic = (row.get("traffic") or {}).get("bytes_per_operation")
        traffic_cell = str(traffic) if isinstance(traffic, int) else "unknown"
        ratio = (row.get("bandwidth_guard") or {}).get("copy_rate_ratio")
        ratio_cell = f"{ratio:.3f}" if isinstance(ratio, (int, float)) else "unavailable"
        if row["status"] == "ok":
            t = row["timing"]
            text.append(f'| {key[0]} | {key[1]} | {t["operations_per_sample"]} | {len(t["batch_ms"])} | {np.median(t["batch_ms"]):.3f} | {traffic_cell} | {ratio_cell} | {row["verification"]["max_error_over_tolerance"]:.4g} |')
        else:
            text.append(f'| {key[0]} | {key[1]} | — | — | — | {traffic_cell} | {ratio_cell} | {row["reason"].replace("|", "/")} |')
    if not_measured:
        text += ["", "## Not measured", "",
                 "These cells carry no number: the arm failed or never recorded the case. "
                 "The run still reports failure; the rows that did run are above.", "",
                 "| Case | Backend | Status | Reason |", "| --- | --- | --- | --- |"]
        for (case, backend), row in not_measured:
            text.append(f'| {case} | {backend} | {row["status"]} | '
                        f'{str(row.get("reason") or "").replace("|", "/")} |')
    superseded_entries = []
    for case in suite["cases"]:
        cls = case.get("layout_class") or layout_policy.infer_from_case_id(case["id"])
        sup = superseded_rows.entry(suite["suite_id"], case["id"], layout_class=cls)
        if sup:
            superseded_entries.append((case["id"], sup))
    if superseded_entries:
        text += superseded_rows.page_note(superseded_entries)
    page_metadata = dict(metadata)
    if "collection" in page_metadata and page_metadata["collection"] is not None:
        page_metadata["collection"] = {
            key: value for key, value in page_metadata["collection"].items()
            if key not in ROUTINE_COLLECTION_FIELDS
        }
    text += ["", "## Run metadata", "", "```yaml", yaml.safe_dump(page_metadata, sort_keys=False).rstrip(), "```", ""]
    markdown = "\n".join(text) + overhead_warning_section(rows, backends)
    return markdown.rstrip() + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", type=Path, required=True)
    p.add_argument("--run-metadata", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--allow-partial", action="store_true",
                   help="render the rows that ran when another arm failed or missed cases")
    p.add_argument("inputs", nargs="+", type=Path)
    args = p.parse_args()
    suite = json.loads(args.suite.read_text())
    metadata = yaml.safe_load(args.run_metadata.read_text())
    if args.verify_only:
        rows = load_rows(suite, args.inputs, verify_only=True,
                         allow_partial=args.allow_partial)
        summary = {"suite_id": suite["suite_id"], "gpu_assignment": metadata["gpu_assignment"],
                   "verified_rows": sum(r["status"] == "verification_only" for r in rows.values()),
                   "unsupported_rows": sum(r["status"] == "unsupported" for r in rows.values()),
                   "numerically_verified_excluded_rows": sum(r.get("cuda_implementation_verified", False) for r in rows.values())}
        content = json.dumps(summary, indent=2) + "\n"
        print(content, end="")
    else:
        content = render(suite, args.inputs, metadata, args.run_metadata.parent.name,
                         allow_partial=args.allow_partial)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(content)
    temp.replace(args.output)


def overhead_warning_section(rows, backends):
    """The recorded untimed-budget warnings as a page section, or "".

    The budget has no measured basis, so a case over it is reported here and is still
    published with its number: the section lists what was recorded and claims nothing.
    """
    warned = [(key, warning) for key, row in rows.items()
              if (warning := (row.get("overhead") or {}).get("warning"))]
    if not warned:
        return ""
    warned.sort(key=lambda entry: backends.index(entry[0][1]))
    budget = (rows[warned[0][0]].get("overhead") or {}).get("budget_ratio")
    text = ["", "## Untimed work over the recorded budget", "",
            f'Each row records the wall clock it spent outside its timed region. These cases '
            f'spent more than the recorded budget ratio ({budget}) there. The threshold has no '
            'measured basis, so this is a recorded warning: it does not change a cell, its '
            'acceptance or the exit status of the run.', "",
            "| Case | Backend | Warning |", "| --- | --- | --- |"]
    for key, warning in warned:
        text.append(f'| {key[0]} | {key[1]} | {warning.replace("|", "/")} |')
    return "\n".join(text)


if __name__ == "__main__":
    main()
