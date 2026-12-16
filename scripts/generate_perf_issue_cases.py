#!/usr/bin/env python3
"""Generate the cpu/perf_issues case definitions, suite and quick/full manifest.

Every case reproduces the workload of an open tenferro-rs performance issue
and records that issue number next to it (``issues``), together with its
reference arm(s) in the same family. The policy (tenferro-rs #2010, AGENTS.md)
is that a performance issue gets its workload added here when the issue is
opened; a performance-fix PR reports numbers from these cases.

Rust cases run in ``perf_issue_case`` (public tenferro-rs constructors only:
``CpuBackend::new()`` / ``CpuBackend::with_threads(n)``, ``with_backend_session``
and public concrete, eager and traced ops). ``pytorch-cpu`` cases run inside
``scripts/benchmark_perf_issues.py``.

``measurement_scope`` separates steady-state operation rows from explicitly
labelled diagnostics (per-call session entry, eager AD workflows, counter
runs); diagnostics never appear in the steady-state tables.

The #1865 and #1863 workloads are einsum instances of ``cpu/einsum``
(``data/instances/bin_omeinsum_*.json``, ``bin_permuted_r4_*.json``) so that
suite's PyTorch/JAX/OMEinsum arms apply; they are generated here too.

The CUDA cases of ``gpu/perf_issues`` (``benchmark_gpu_perf_issues``) are
generated the same way into ``data/instances/gpu_perf_issues.json``,
``benchmarks/gpu/perf_issues.yaml`` and ``benchmarks/gpu/manifests/``.

Run ``python3 scripts/generate_perf_issue_cases.py`` after editing and bump
MANIFEST_VERSION (GPU_MANIFEST_VERSION) whenever a case is added, removed or redefined;
``--check`` fails when the checked-in files are stale.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
INSTANCES = ROOT / "data/instances/perf_issues.json"
MANIFEST = ROOT / "benchmarks/cpu/manifests/perf_issues.yaml"
SUITE = ROOT / "benchmarks/cpu/perf_issues.yaml"
MANIFEST_VERSION = 33
SUITE_ID = "cpu/perf_issues"

GPU_INSTANCES = ROOT / "data/instances/gpu_perf_issues.json"
GPU_MANIFEST = ROOT / "benchmarks/gpu/manifests/perf_issues.yaml"
GPU_SUITE = ROOT / "benchmarks/gpu/perf_issues.yaml"
GPU_MANIFEST_VERSION = 15
GPU_SUITE_ID = "gpu/perf_issues"

DIAGNOSTIC_SCOPES = {"session_entry_diagnostic", "counter_diagnostic", "eager_ad_workflow",
                     "first_call_diagnostic", "state_diagnostic", "issue_workflow_diagnostic",
                     "shape_stream_diagnostic"}


def case(cid, issues, kind, params, *, arm, backend="tenferro-rs", dtype, scope="steady_state",
         reference_for=None, profiles=("amd-cpu",), intent):
    # Later fixes that re-measure an existing workload are named in the intent too.
    missing = [i for i in issues if i not in intent]
    if missing:
        intent += " Also tracks " + ", ".join(missing) + "."
    row = {
        "id": cid,
        "issues": list(issues),
        "kind": kind,
        "arm": arm,
        "backend": backend,
        "dtype": dtype,
        "params": dict(params, kind=kind, arm=arm, dtype=dtype),
        "measurement_scope": scope,
        "profiles": list(profiles),
        "intent": intent,
    }
    if reference_for:
        row["reference_for"] = reference_for
    return row


def decode_cases():
    issues = ("#1992", "#2003", "#1995", "#2229")
    intent = ("tenferro-rs #1992 (F1) / #2003 / #1995 / #2229: decode-shaped projection y = W^T x, "
              "x column-major (in, len), W column-major (in, out), f32. The eager dot_general "
              "wrapper cost and the faer-vs-sgemm provider gap are both visible against the "
              "reference arms in the same family.")
    arms = [
        ("eager-shared", "tenferro-rs", "steady_state", None),
        ("eager-per-call", "tenferro-rs", "session_entry_diagnostic", None),
        ("faer-direct", "faer-direct", "steady_state", "eager-shared"),
        ("host-sgemm", "matrixmultiply-sgemm", "steady_state", "eager-shared"),
        ("pytorch", "pytorch-cpu", "steady_state", "eager-shared"),
    ]
    rows = []
    for out in (1024, 4096):
        for length in (8, 64, 512):
            for arm, backend, scope, ref in arms:
                rows.append(case(
                    f"decode_proj_f32_{arm}_in1024_out{out}_len{length}", issues,
                    "decode_projection", {"in": 1024, "out": out, "len": length},
                    arm=arm, backend=backend, dtype="f32", scope=scope,
                    reference_for=ref and f"decode_proj_f32_{ref}_in1024_out{out}_len{length}",
                    profiles=("amd-cpu", "mac-cpu"), intent=intent))
    return rows


def decode_view_operand_cases():
    """#2216: prepared decode projection whose weight is a borrowed view operand."""
    issues = ("#2216",)
    intent = ("tenferro-rs #2216: prepared decode-shaped projection y = W^T x, "
              "x [in, len] and W [in, out] f32, contracting the 1024 input axis. The "
              "weight operand is a borrowed transposed/offset view: W is stored "
              "[out, in] with a padded column offset and read [in, out] through "
              "swapped strides. The cached dot read hook must consume that view "
              "instead of staging a contiguous copy. The contiguous control feeds "
              "the same logical W as an owned [in, out] tensor through the same "
              "prepared cache slot, and PyTorch x @ W.T is the external reference. "
              "Latency regime: per-call dispatch plus the operand staging the fix "
              "removes, not GEMM throughput. Fixture and view construction, "
              "correctness checks and session setup are outside the timer.")
    rows = []
    for threads in (1, 4):
        target = f"decode_proj_view_operand_f32_prepared_in1024_out1024_len8_t{threads}"
        rows.append(case(
            target, issues, "decode_projection_view_operand",
            {"in": 1024, "out": 1024, "len": 8}, arm="prepared-view", dtype="f32",
            intent=intent))
        rows[-1]["thread_counts"] = [threads]
        contiguous = f"decode_proj_contiguous_operand_f32_prepared_in1024_out1024_len8_t{threads}"
        rows.append(case(
            contiguous, issues, "decode_projection_view_operand",
            {"in": 1024, "out": 1024, "len": 8}, arm="prepared-contiguous", dtype="f32",
            reference_for=target, intent=intent))
        rows[-1]["thread_counts"] = [threads]
        pytorch = f"decode_proj_view_operand_f32_pytorch_in1024_out1024_len8_t{threads}"
        rows.append(case(
            pytorch, issues, "decode_projection_view_operand",
            {"in": 1024, "out": 1024, "len": 8}, arm="pytorch", backend="pytorch-cpu",
            dtype="f32", reference_for=target, intent=intent))
        rows[-1]["thread_counts"] = [threads]
    return rows


def other_cases():
    rows = [case(
        "decode_block_copy_volume_f32_d1024_len8", ("#1995",), "copy_volume", {"d": 1024, "len": 8},
        arm="eager-counters", dtype="f32", scope="counter_diagnostic",
        intent=("tenferro-rs #1995 ask 2: host allocation count and bytes per eager op of a decode "
                "block (broadcast_in_dim, reshape, transpose, elementwise, reduce, projection), "
                "through public APIs only. Counter run, not timing; per-op layout-copy counts have "
                "no public observation point and are reported as unavailable."))]
    for dtype in ("c64", "f64"):
        rows.append(case(
            f"gemm_{dtype}_mm256_t1", ("#1900",), "gemm_mm256", {"n": 256}, arm="dot-general-shared",
            dtype=dtype, reference_for="gemm_c64_mm256_t1" if dtype == "f64" else None,
            profiles=("mac-cpu", "amd-cpu"),
            intent=("tenferro-rs #1900: 256x256x256 GEMM through CpuBackend::with_threads(1) in one "
                    "session; the c64/f64 time ratio (c64 = 4x the real flops) is the kernel-quality "
                    "signal. The finding is on Apple NEON/FCMA (mac-cpu); the EPYC row is a control.")))
    for dtype in ("f64", "c64"):
        for length in (100, 10_000, 1_000_000):
            for arm, backend, ref in (("dot-general-rank1", "tenferro-rs", None),
                                      ("portable-loop", "rust-loop", "dot-general-rank1"),
                                      ("pytorch-vdot", "pytorch-cpu", "dot-general-rank1")):
                rows.append(case(
                    f"conj_dot_{dtype}_{arm}_len{length}", ("#1615",), "rank1_dot", {"len": length},
                    arm=arm, backend=backend, dtype=dtype,
                    reference_for=ref and f"conj_dot_{dtype}_{ref}_len{length}",
                    intent=("tenferro-rs #1615: conjugated inner product sum(conj(x) y) of two "
                            "contiguous vectors. The rank-1 dot_general route (conjugated operand "
                            "prepared outside timing) is compared with an allocation-free Rust loop "
                            "and torch.vdot (BLAS ddot/zdotc of the PyTorch provider). A direct "
                            "BLAS Level-1 arm from this harness is not linked because the system "
                            "BLAS is only reachable through tenferro's provider; torch.vdot stands in.")))
    for k in (16, 64):
        batch = 64
        for arm, backend, ref in (("solve-loop", "tenferro-rs", None),
                                  ("triangular-solve-loop", "tenferro-rs", None),
                                  ("solve-batched", "tenferro-rs", "solve-loop"),
                                  ("pytorch-solve-batched", "pytorch-cpu", "solve-loop"),
                                  ("pytorch-solve-triangular-batched", "pytorch-cpu",
                                   "triangular-solve-loop")):
            rows.append(case(
                f"small_solve_f64_{arm}_k{k}_b{batch}", ("#2007", "#1878"), "small_solves",
                {"k": k, "batch": batch}, arm=arm, backend=backend, dtype="f64",
                reference_for=ref and f"small_solve_f64_{ref}_k{k}_b{batch}",
                intent=("tenferro-rs #2007: batch x (k x k) systems solved by a per-item loop of "
                        "rank-2 solve / triangular_solve calls in one session (items pre-sliced "
                        "outside timing). References: the existing batched solve ([k, k, batch]) "
                        "and PyTorch batched solve / solve_triangular. tenferro has no batched "
                        "triangular_solve yet, so that future call has no tenferro row.")))
    for leaves in (0, 2, 32, 128, 512):
        rows.append(case(
            f"eager_backward_matmul2x2_f64_leaves{leaves}", ("#1803",), "backward_live_leaves",
            {"unrelated_leaves": leaves}, arm="eager-ad", dtype="f64", scope="eager_ad_workflow",
            reference_for=None if leaves == 0 else "eager_backward_matmul2x2_f64_leaves0",
            intent=("tenferro-rs #1803 A: forward + sum + backward of one 2x2 matmul with N "
                    "unrelated requires-grad leaves alive in the same eager runtime; N=0 is the "
                    "reference. An eager AD workflow (internal session entries), not a "
                    "steady-state operation row.")))
    for chain in (10, 100, 200):
        for arm, ref in (("compiled-prepared", None), ("eager-shared", "compiled-prepared")):
            rows.append(case(
                f"tanh_chain_f32_{arm}_k{chain}_1024x64", ("#1990",), "tanh_chain",
                {"rows": 1024, "cols": 64, "chain": chain}, arm=arm, dtype="f32",
                reference_for=ref and f"tanh_chain_f32_{ref}_k{chain}_1024x64",
                profiles=("amd-cpu", "mac-cpu"),
                intent=("tenferro-rs #1990: K chained tanh on a 1024x64 f32 tensor, compiled into one "
                        "fused elementwise region (prepared once, run_prepared timed) vs the same "
                        "chain as eager per-op kernels in one session.")))
    for norm in ("layer_norm", "rms_norm"):
        for length in (8, 64):
            for batch in (1, 8):
                for arm, backend, ref in (("eager-composed", "tenferro-rs", None),
                                          ("pytorch-fused", "pytorch-cpu", "eager-composed"),
                                          # #2010 PR-B1: the single-call composite op, a
                                          # second row under test next to eager-composed.
                                          ("eager-single-call", "tenferro-rs", None)):
                    single = arm == "eager-single-call"
                    rows.append(case(
                        f"{norm}_f32_{arm}_d1024_len{length}_b{batch}", ("#2006",), "composed_norm",
                        {"norm": norm, "d": 1024, "len": length, "batch": batch}, arm=arm,
                        backend=backend, dtype="f32",
                        reference_for=ref and f"{norm}_f32_{ref}_d1024_len{length}_b{batch}",
                        intent=(f"tenferro-rs #2006 (#2010 PR-B1): one EagerSession::{norm} call "
                                "(axis 0, weight, bias for layer_norm, eps 1e-5), a composite of "
                                "existing primitives; the eager-composed row is the hand "
                                "composition it replaces (same performance expected until the "
                                "fused B2 kernel)." if single else
                                "tenferro-rs #2006: feature-first (d, len, batch) activation "
                                "normalized over d with weight (and bias for layer_norm). The "
                                "tenferro row is today's ~10-op eager composition and is the "
                                "baseline for the fused B1/B2 op; PyTorch's fused "
                                "layer_norm / rms_norm is the reference.")))
    for arm, scope, ref in (("per-call-default-pool", "session_entry_diagnostic", None),
                            ("per-call-threads1", "session_entry_diagnostic", "per-call-default-pool"),
                            ("shared-session-default-pool", "steady_state", None)):
        rows.append(case(
            f"small_contraction_abcd-dbef-acef_f64_{arm}_d4", ("#1885", "#1897", "#1901"),
            "small_contraction_pool_hop", {"extent": 4}, arm=arm, dtype="f64", scope=scope,
            reference_for=ref and f"small_contraction_abcd-dbef-acef_f64_{ref}_d4",
            profiles=("amd-cpu", "mac-cpu"),
            intent=("tenferro-rs #1885 §4.1 addendum: one-shot dot_general abcd,dbef->acef at extent "
                    "4 with a session entered per call on CpuBackend::new() (default pool) vs "
                    "CpuBackend::with_threads(1), and the same call inside one session. Only "
                    "meaningful at more than one thread (with 1 thread new() equals the 1-thread "
                    "backend).")))
    return rows


def b1_op_cases():
    """#2010 PR-B1 composite operations (and the new erf primitive).

    Each op has a single-call arm on the eager surface (``EagerSession``) and on
    the concrete session surface (``TensorSessionOpsExt`` inside one
    ``with_backend_session``), next to a composed reference built from the
    primitives that existed before B1 and, where PyTorch has the op, a
    ``pytorch-cpu`` reference. The ``layer_norm`` / ``rms_norm`` single-call arms
    live in the #2006 ``composed_norm`` family above.
    """
    rows = []
    # erf and exact gelu have no composition from pre-B1 primitives (erf is the
    # new primitive), so they have no eager-composed arm.
    composed = {"sigmoid", "silu", "softplus", "gelu_tanh"}
    rows_, cols = 1024, 64
    for op in ("erf", "sigmoid", "silu", "softplus", "gelu", "gelu_tanh"):
        arms = [("eager-single-call", "tenferro-rs", None),
                ("session-single-call", "tenferro-rs", None)]
        if op in composed:
            arms.append(("eager-composed", "tenferro-rs", "eager-single-call"))
        arms.append(("pytorch", "pytorch-cpu", "eager-single-call"))
        for arm, backend, ref in arms:
            rows.append(case(
                f"activation_{op}_f32_{arm}_{rows_}x{cols}",
                ("#1975", "#2030", "#2069", "#2228") if op == "gelu" else ("#1975", "#2069"), "activation",
                {"op": op, "rows": rows_, "cols": cols}, arm=arm, backend=backend, dtype="f32",
                reference_for=ref and f"activation_{op}_f32_{ref}_{rows_}x{cols}",
                intent=(f"tenferro-rs #1975 (#2010 PR-B1): elementwise {op} on a {rows_}x{cols} "
                        "f32 tensor as one eager call and as one concrete session call "
                        "(TensorSessionOpsExt). "
                        + ("erf is the new B1 primitive (libm erff on CPU). " if op == "erf" else "")
                        + ("The eager-composed arm is the hand-written formula from existing "
                           "primitives (exp, neg, abs, log1p, tanh, maximum, ...). " if op in composed else
                           "No pre-B1 composition exists (it needs erf), so the reference is "
                           "PyTorch only. ")
                        + "PyTorch is the external reference."
                        + (" #2030 tracks the confirmed borrowed-session exact GELU CPU gap." if op == "gelu" else ""))))
    for row in rows:
        if row["params"]["op"] == "gelu":
            continue  # Exact GELU belongs to the existing #2030 report.
        row["issues"].append("#2032")
        row["intent"] += " #2032 tracks this confirmed current-main activation workload."
        if row["arm"] in ("eager-single-call", "pytorch"):
            row["followup_mwe"] = dict(case_id="activation." + row["params"]["op"],
                                      rust_path="eager-shared", reference_path="pytorch",
                                      path="eager-shared" if row["arm"] == "eager-single-call" else "pytorch")
            row["execution_path"] = row["followup_mwe"]["path"]
    for op in ("softmax", "log_softmax", "masked_softmax"):
        for length in (64, 512):
            batch = 8
            for arm, backend, ref in (("eager-single-call", "tenferro-rs", None),
                                      ("session-single-call", "tenferro-rs", None),
                                      ("eager-composed", "tenferro-rs", "eager-single-call"),
                                      ("pytorch", "pytorch-cpu", "eager-single-call")):
                rows.append(case(
                    f"{op}_f32_{arm}_len{length}_b{batch}",
                    ("#1976", "#2031", "#2231") if op == "softmax" and length == 64 else (("#1976", "#2231") if op == "softmax" else ("#1976",)), "softmax",
                    {"op": op, "len": length, "batch": batch, "axis": 0}, arm=arm,
                    backend=backend, dtype="f32",
                    reference_for=ref and f"{op}_f32_{ref}_len{length}_b{batch}",
                    intent=(f"tenferro-rs #1976 (#2010 PR-B1): {op} over axis 0 of an "
                            f"attention-score-like (key {length}, query {length}, batch {batch}) "
                            "f32 tensor"
                            + (" with a causal Bool mask (key <= query) broadcast over the batch "
                               "as (len, len, 1)" if op.startswith("masked") else "")
                            + ", as one eager call and one concrete session call. The "
                            "eager-composed arm is the plain max-subtracted composition from "
                            "existing primitives (reduce_max, broadcast_in_dim, sub, exp, "
                            "reduce_sum, div/log"
                            + (", select for the mask, which is pre-broadcast to the full "
                               "(len, len, batch) shape outside timing" if op.startswith("masked")
                               else "")
                            + ") without the all-masked guard; PyTorch is the external "
                            "reference."
                            + (" #2031 tracks the confirmed borrowed-session len64 CPU softmax gap."
                               if op == "softmax" and length == 64 else ""))))
    for threads in (1, 4):
        for arm, backend, ref in (("eager-single-call", "tenferro-rs", None),
                                  ("eager-composed", "tenferro-rs", "eager-single-call"),
                                  ("pytorch", "pytorch-cpu", "eager-single-call")):
            rows.append(case(
                f"softmax_f32_{arm}_len64_b8_t{threads}",
                ("#2233", "#2235"), "softmax",
                {"op": "softmax", "len": 64, "batch": 8, "axis": 0},
                arm=arm, backend=backend, dtype="f32",
                reference_for=ref and f"softmax_f32_{ref}_len64_b8_t{threads}",
                intent=("tenferro-rs #2233 / #2235: attention-shaped axis-0 softmax "
                        "with pooled output, compared at one and four threads. "
                        "Latency regime: per-call overhead.")))
            rows[-1]["thread_counts"] = [threads]
    for arm, backend, ref in (("eager-single-call", "tenferro-rs", None),
                              ("session-single-call", "tenferro-rs", None),
                              ("eager-composed", "tenferro-rs", "eager-single-call"),
                              ("pytorch", "pytorch-cpu", "eager-single-call")):
        rows.append(case(
            f"reduce_mean_f32_{arm}_1024x64_axis0", ("#1976",), "reduce_mean",
            {"rows": 1024, "cols": 64, "axis": 0}, arm=arm, backend=backend, dtype="f32",
            reference_for=ref and f"reduce_mean_f32_{ref}_1024x64_axis0",
            intent=("tenferro-rs #1976 (#2010 PR-B1): reduce_mean over axis 0 of a 1024x64 f32 "
                    "tensor as one eager call and one concrete session call; the composed "
                    "reference is reduce_sum + scale_real, PyTorch mean is the external "
                    "reference.")))
    n, batch = 64, 256
    for arm, backend, ref in (("eager-single-call", "tenferro-rs", None),
                              ("session-single-call", "tenferro-rs", None),
                              ("eager-gather-prebuilt", "tenferro-rs", "eager-single-call"),
                              ("pytorch", "pytorch-cpu", "eager-single-call")):
        rows.append(case(
            f"take_along_axis_rows_f64_{arm}_n{n}_b{batch}", ("#2008",), "take_along_axis",
            {"n": n, "batch": batch, "axis": 0}, arm=arm, backend=backend, dtype="f64",
            reference_for=ref and f"take_along_axis_rows_f64_{ref}_n{n}_b{batch}",
            intent=(f"tenferro-rs #2008 (#2010 PR-B1): per-batch row gather "
                    f"out[i, j, b] = x[idx[i, b], j, b] on x [{n}, {n}, {batch}] f64 with an "
                    f"I64 index [{n}, 1, {batch}] (a different row permutation per batch), "
                    "as one take_along_axis call (eager and concrete session; the composite "
                    "builds the (index, batch) tuples inside the call). The "
                    "eager-gather-prebuilt arm calls the existing gather with the tuples built "
                    "outside timing, isolating the index-construction cost; PyTorch "
                    "take_along_dim is the external reference.")))
    return rows


def pool_state_cases():
    """#2170: buffer-pool acquisition against the number of distinct capacities."""
    issues = ("#2170",)
    intent = ("tenferro-rs #2170: buffer-pool acquisition cost against the number of distinct "
              "capacities the run has seen, driven through the published pool crate's public "
              "surface (the issue's own minimal reproducer). State diagnostic: the capacity "
              "history is built outside the timed batches, and the emptied-bin count inside the "
              "pool has no public observation point, so it is reported as unavailable.")
    rows = []
    # A request nothing retained can serve, after 0 / 100 / 1,000 / 10,000 distinct
    # capacities were pooled and checked out; and a successful-reuse control at the
    # same histories, so a run cannot pass by merely missing the route.
    for route in ("miss", "hit"):
        for bins in (0, 100, 1_000, 10_000):
            rows.append(case(
                f"pool_{route}_f64_bins{bins}", issues, "umbrella_pool_state",
                {"route": route, "bins": bins, "len": 1}, arm="pool-state", dtype="f64",
                scope="state_diagnostic", intent=intent))
    # A finite retention cap evicts through smallest_pool_candidate, so the
    # empty-bin history and the retention accounting are exercised together.
    rows.append(case(
        "pool_miss_f64_bins10000_cap8mib", issues, "umbrella_pool_state",
        {"route": "miss", "bins": 10_000, "len": 1, "cap_bytes": 8 << 20},
        arm="pool-state", dtype="f64", scope="state_diagnostic", intent=intent))
    # The steady acquire/release cycle at one size: the route #1831 optimized, and
    # the control for how long an emptied bin is retained.
    rows.append(case(
        "pool_cycle_f64_len64", issues, "umbrella_pool_state",
        {"route": "cycle", "bins": 0, "len": 64}, arm="pool-state", dtype="f64",
        scope="state_diagnostic", intent=intent))
    # Tracked acquisition/release across the capacity history: the in-flight
    # bookkeeping route, not only take_best_fit.
    for bins in (1_000, 10_000):
        rows.append(case(
            f"pool_in_flight_f64_bins{bins}", issues, "umbrella_pool_state",
            {"route": "in_flight", "bins": bins, "len": 1}, arm="pool-state", dtype="f64",
            scope="state_diagnostic", intent=intent))
    return rows


def small_grad_cases():
    """#2186: small linalg AD (grad_sum of one decomposition) on one prepared traced program."""
    rows = []
    for op in ("qr", "eigh", "lu", "svd", "solve"):
        for n in (4, 16):
            for arm, backend in (("trace-prepared", "tenferro-rs"), ("pytorch", "pytorch-cpu")):
                rows.append(case(
                    f"small_grad_{op}_f64_{arm}_n{n}", ("#2186",), "small_grad_trace",
                    {"op": op, "n": n}, arm=arm, backend=backend, dtype="f64",
                    reference_for=None if arm == "trace-prepared" else f"small_grad_{op}_f64_trace-prepared_n{n}",
                    intent=(f"tenferro-rs #2186: grad_sum of {op} at {n}x{n} f64; the loss sums "
                            "the decomposition's float outputs. The trace-prepared arm times one "
                            "Runtime::run of the prepared gradient program on a caller-held engine "
                            "(trace, AD transform, compile and prepare untimed); the gradient is "
                            "checked against a finite difference. Latency regime: per-node dispatch "
                            "overhead on a size-flat program, not compute throughput. "
                            "PyTorch arm: autograd.grad on the same fixture.")))
    return rows


def fft_axis_cases():
    """#1765: one complex FFT pass over a 128^3 tensor, paired by memory access pattern (#626)."""
    rows = []
    for cls, tenferro_axis, pytorch_axis, pattern in (
        ("contiguous_axis", 0, 2, "unit-stride contiguous axis (tenferro axis=0, PyTorch dim=2)"),
        ("strided_axis", 2, 0, "outermost strided axis with stride n^2 (tenferro axis=2, PyTorch dim=0)"),
    ):
        target = f"fft_{cls}_c64_fft-executor_n128"
        for arm, backend, axis in (
            ("fft-executor", "tenferro-rs", tenferro_axis),
            ("pytorch", "pytorch-cpu", pytorch_axis),
        ):
            row = case(
                f"fft_{cls}_c64_{arm}_n128", ("#1765",), "fft_axis_c2c",
                {"n": 128, "layout_class": cls, "axis": axis},
                arm=arm, backend=backend, dtype="c64",
                reference_for=None if arm == "fft-executor" else target,
                intent=(f"tenferro-rs #1765 (tenferro-benchmark#626): complex-to-complex FFT along "
                        f"{pattern} of a 128x128x128 c64 tensor (16384 lanes of length 128); "
                        "tenferro-fft has no N-dimensional public FFT, so this is one public "
                        "single-axis operation, not a full 3-D FFT. FftExecutor reused on the "
                        "borrowed caller-held session; PyTorch arm uses torch.fft.fft(dim="
                        f"{pytorch_axis}) on native row-major [128, 128, 128]."))
            row["layout_class"] = cls
            rows.append(row)
    return rows


def degenerate_dot_cases():
    """#2111: degenerate dot_general forms (Hadamard, outer product, rank-0 operand)."""
    rows = []
    for form, intent in (
        ("hadamard", "pure Hadamard product, every axis batched (no contraction)"),
        ("outer", "outer product, no contracted or batch axes"),
        ("rank0", "rank-0 scalar operand times a matrix"),
    ):
        for arm, backend in (("dot-general-shared", "tenferro-rs"), ("pytorch", "pytorch-cpu")):
            rows.append(case(
                f"degenerate_dot_{form}_f64_{arm}_n1024", ("#2111",), "degenerate_dot_general",
                {"form": form, "n": 1024}, arm=arm, backend=backend, dtype="f64",
                reference_for=None if arm == "dot-general-shared"
                else f"degenerate_dot_{form}_f64_dot-general-shared_n1024",
                intent=(f"tenferro-rs #2111: {intent}, 1024x1024 f64, dot_general on the borrowed "
                        "caller-held session; the rewrite should avoid the general contraction "
                        "path. Setup and correctness untimed; output retained. PyTorch arm: "
                        "the equivalent elementwise or outer op on the same fixture.")))
    return rows


def erased_binary_cases():
    """#1766: erased Tensor binary op with matching shapes (operands must not be copied)."""
    rows = []
    for n in (256, 4096, 1048576):
        for arm, backend in (("session-add", "tenferro-rs"), ("pytorch", "pytorch-cpu")):
            rows.append(case(
                f"erased_add_f64_{arm}_n{n}", ("#1766",), "erased_binary_add", {"n": n},
                arm=arm, backend=backend, dtype="f64",
                reference_for=None if arm == "session-add" else f"erased_add_f64_session-add_n{n}",
                intent=(f"tenferro-rs #1766: erased Tensor add of two equal-shape f64 vectors "
                        f"(length {n}) on the borrowed caller-held session; the operands are read, "
                        "not deep-copied. Setup and correctness untimed; output retained. PyTorch "
                        "arm: torch.add on the same fixture.")))
    return rows


def erased_construct_cases():
    """#2177: erased Tensor construction from a prepared payload (col- and row-major)."""
    rows = []
    for n in (8, 4096, 65536):
        for layout in ("col", "row"):
            rows.append(case(
                f"erased_construct_f64_{layout}_n{n}", ("#2177",), "erased_construct",
                {"n": n, "layout": layout}, arm=f"{layout}-major", backend="tenferro-rs",
                dtype="f64",
                intent=(f"tenferro-rs #2177: erased Tensor::from_vec_{layout}_major of a prepared "
                        f"{n}-element f64 payload shaped [8, {n // 8}]; the payload is consumed "
                        "outside the clock and the host allocation count is reported from a separate "
                        "counting pass. No PyTorch arm: no equivalent constructor consumes a payload "
                        "without a copy or a metadata-only view, so this is a tenferro-rs-only "
                        "allocation and layout probe.")))
    return rows


def axpby_strided_source_cases():
    """#2220 / #2214 item 7: strided axpby source into a compact owned destination."""
    issues = ("#2220", "#2214")
    intent = ("tenferro-rs #2220 (#2214 item 7): alpha=1, beta=1 axpby "
              "y <- alpha*x + beta*y on a 1024x1024 f64 tensor. x is a borrowed "
              "transposed/offset view (padded storage read through swapped strides) and y is "
              "a compact owned TensorWrite, so the update must take the strided path without "
              "staging x into a dense buffer. The contiguous-source control feeds the same "
              "logical x as an owned column-major tensor, and the rust-loop arm is the host "
              "strided update. Throughput regime: bandwidth-bound over the full tensor, not a "
              "per-call latency probe. Source/target allocation, view construction, per-sample "
              "destination restoration and verification are outside the timer.")
    rows = []
    for threads in (1, 4):
        target = f"axpby_strided_source_f64_1024x1024_t{threads}"
        rows.append(case(
            target, issues, "axpby_strided_source", {"n": 1024},
            arm="strided-source", dtype="f64", intent=intent))
        rows[-1]["thread_counts"] = [threads]
        contiguous = f"axpby_contiguous_source_f64_1024x1024_t{threads}"
        rows.append(case(
            contiguous, issues, "axpby_strided_source", {"n": 1024},
            arm="contiguous-source", dtype="f64", reference_for=target, intent=intent))
        rows[-1]["thread_counts"] = [threads]
        host = f"axpby_strided_source_f64_1024x1024_host_t{threads}"
        rows.append(case(
            host, issues, "axpby_strided_source", {"n": 1024},
            arm="host", backend="rust-loop", dtype="f64", reference_for=target, intent=intent))
        rows[-1]["thread_counts"] = [threads]
    return rows


def sampled_einsum_at_cases():
    """#637: CPU eager sampled einsum with repeated matrix selections."""
    issues = ("#637",)
    intent = (
        "tenferro-benchmark #637: CPU eager sampled einsum Y[r,b] = sum_l X[l,b] A[l,r,g[b]] "
        "via subscripts lb,lrg->rbg on f64 X[24,2048] and A[24,16,32], with samples "
        "(b, g[b]) for b in 0..2048 and g[b] = b % 32 so each selected matrix repeats "
        "64 times across the batch. The primary arm runs the public one-shot "
        "EagerEinsumOps::einsum_at on CpuEngine::serial() (1 thread), including the "
        "one-shot call's own internal plan preparation; the prepared-plan "
        "arm holds one public SampledEinsumPlan prepared outside the timer and times "
        "execute_eager on the same eager operands. pytorch-cpu is the reference arm on "
        "identical X, A and sample mapping, timing torch.index_select and torch.einsum "
        "inside the reference call. Fixture construction, sample values, eager runtime and "
        "session entry, operand registration, any prepared plan and correctness checks "
        "stay outside the timer; every output is retained. Throughput regime: "
        "batch-sized grouped contraction work, not per-call dispatch overhead.")
    params = {"l": 24, "r": 16, "g": 32, "b": 2048}
    target = "eager_sampled_einsum_at_f64_l24_r16_g32_b2048"
    rows = []
    for cid, arm, backend, ref in (
        (target, "eager-at", "tenferro-rs", None),
        (f"eager_sampled_einsum_at_prepared_f64_l24_r16_g32_b2048",
         "prepared-plan", "tenferro-rs", target),
        (f"{target}_pytorch", "pytorch", "pytorch-cpu", target),
    ):
        row = case(
            cid, issues, "sampled_einsum_at", params, arm=arm, backend=backend,
            dtype="f64", reference_for=ref, profiles=("amd-cpu",), intent=intent)
        row.update(thread_counts=[1], regime="throughput", size_elements=24 * 2048)
        rows.append(row)
    return rows


def eager_small_call_cases():
    """#1704 / #1667 / #1904: eager small-call steady state inside one held session."""
    rows = []
    specs = (
        ("leaf", ("#1704",), "EagerSession::constant_from, 8 f64 elements", None),
        ("add", ("#1667",), "EagerSession::add, two 8-element leaves", "torch.add"),
        ("gemm", ("#1904",), "EagerSession::dot_general, 4x4 f64", "torch.matmul"),
    )
    for op, issues, what, ref in specs:
        rows.append(case(
            f"eager_small_{op}_f64_eager-held-session", issues, "eager_small_call", {"op": op},
            arm="eager-held-session", backend="tenferro-rs", dtype="f64",
            intent=(f"tenferro-rs {', '.join(issues)}: {what}, timed inside one held eager session "
                    "(entry outside the clock); latency regime: per-call eager overhead, not "
                    "compute throughput. Outputs retained."
                    + (" PyTorch arm on the same fixture." if ref else ""))))
        if ref:
            rows.append(case(
                f"eager_small_{op}_f64_pytorch", issues, "eager_small_call", {"op": op},
                arm="pytorch", backend="pytorch-cpu", dtype="f64",
                reference_for=f"eager_small_{op}_f64_eager-held-session",
                intent=(f"tenferro-rs {', '.join(issues)}: {ref} on the same 8-element or 4x4 "
                        "fixture, the latency reference for the eager small-call row.")))
    return rows


def eager_leaf_owned_cases():
    """#2771 / #2860: owned payload import as an eager leaf must not copy it."""
    issues = ("#2771", "#2860")
    intent = (
        "tenferro-rs #2771 / #2860: import a 2048x2048 f64 (32 MiB) owned compact "
        "column-major host tensor as an eager leaf at one and four threads. The removed "
        "work is the O(elements) payload copy into a second semantic allocation; the "
        "remaining cost is leaf registration. Setup (fixture construction, engine and "
        "runtime creation, leaf priming, payload restoration outside each sample, and "
        "the correctness check) is outside the timer. Throughput regime: the removed "
        "work is a bandwidth-bound host copy. PyTorch torch.from_numpy on the same host "
        "buffer is the zero-copy external reference, and a Rust full-buffer clone is "
        "the copy-volume control.")
    rows = []
    for threads in (1, 4):
        for op in ("constant_from", "variable_from"):
            target = f"eager_leaf_owned_f64_{op}_2048x2048_t{threads}"
            params = {"op": op, "shape": [2048, 2048]}
            row = case(target, issues, "eager_leaf_owned", params,
                       arm="eager-leaf-import", dtype="f64", intent=intent)
            row.update(thread_counts=[threads], regime="throughput")
            rows.append(row)
            pytorch = f"eager_leaf_owned_f64_{op}_2048x2048_pytorch_t{threads}"
            row = case(pytorch, issues, "eager_leaf_owned", params,
                       arm="pytorch-zero-copy", backend="pytorch-cpu", dtype="f64",
                       reference_for=target, intent=intent)
            row.update(thread_counts=[threads], regime="throughput")
            rows.append(row)
            control = f"eager_leaf_owned_f64_{op}_2048x2048_copy_control_t{threads}"
            row = case(control, issues, "eager_leaf_owned", params,
                       arm="copy-control", backend="rust-loop", dtype="f64",
                       reference_for=target, intent=intent)
            row.update(thread_counts=[threads], regime="throughput")
            rows.append(row)
    return rows


def metadata_clone_cases():
    rows = []
    for threads in (1, 4):
        target = f"metadata_transpose_view_f64_rank8_t{threads}"
        for arm, backend in (("metadata-clone", "tenferro-rs"), ("julia-base", "julia-base")):
            row = case(target if arm == "metadata-clone" else target + "_julia-base",
                ("#2180",), "metadata_clone", {"shape": [2] * 8},
                arm=arm, backend=backend, dtype="f64", profiles=("amd-cpu", "mac-cpu"),
                reference_for=target if arm == "julia-base" else None,
                intent="tenferro-rs #2180 (benchmark #254): rank-8 borrowed transpose-view "
                       "metadata clone. Fixture and transposed view prepared outside timing; "
                       "no payload copy or session. Julia PermutedDimsArray metadata reference. "
                       "Latency only; 4T is a metadata control.")
            row["thread_counts"] = [threads]
            row["regime"] = "latency"
            row["execution_path"] = arm
            rows.append(row)
    return rows


def gpu_dispatch_regression_cases(gpu):
    rows = []
    target = "prepared_dot_general_f32_decode_len8"
    for arm, backend in (("prepared", "tenferro-cuda-trace"),
                         ("eager-session", "tenferro-cuda-eager"), ("pytorch", "pytorch-cuda")):
        rows.append(case(target if arm == "prepared" else target + "_" + arm,
            ("#2197",), "prepared_decode", {"in": 1024, "out": 1024, "len": 8},
            arm=arm, backend=backend, dtype="f32", profiles=gpu,
            reference_for=target if arm != "prepared" else None,
            intent="tenferro-rs #2197 (benchmark #253): prepared dot_general y=W^T x, "
                   "W [1024,1024], x [1024,8]. Public Runtime::run of a prepared program "
                   "on one caller-held engine (successor to run_prepared); eager control "
                   "and torch.matmul(x.T,W). Upload, compile, prepare, session entry and "
                   "verification untimed. Latency, not GEMM throughput."))
    target = "standard_batched_matmul_f64_b16_32_cublas"
    for arm, backend in (("batch-trailing", "tenferro-cuda"),
                         ("batch-outer", "tenferro-cuda"), ("pytorch", "pytorch-cuda")):
        rows.append(case(target if arm == "batch-trailing" else target + "_" + arm,
            ("#2193",), "standard_batched_matmul", {"n": 32, "batch": 16},
            arm=arm, backend=backend, dtype="f64", profiles=gpu,
            reference_for=target if arm != "batch-trailing" else None,
            intent="tenferro-rs #2193 (benchmark #252): compact column-major [m,k,b] "
                   "and [k,n,b] select standard strided-batched cuBLAS; compact [b,m,k] "
                   "and [b,k,n] are the cuTENSOR fallback control on identical values. "
                   "torch.bmm reference; input layout construction/upload and engine setup "
                   "untimed. Latency, not compute throughput."))
    for op, issues in (("solve", ("#2192", "#2204")), ("qr", ("#2195",))):
        for n in (2, 4, 8, 32):
            target = f"{op}_readback_latency_f64_n{n}"
            for arm, backend in (("direct", "tenferro-cuda"), ("pytorch", "pytorch-cuda")):
                rows.append(case(target if arm == "direct" else target + "_pytorch", issues,
                    "linalg_readback_latency", {"op": op, "n": n}, arm=arm,
                    backend=backend, dtype="f64", profiles=gpu,
                    reference_for=target if arm == "pytorch" else None,
                    intent=f"benchmark #247: CUDA {op} solver-status readback latency. "
                           "Prepared diagonally dominant f64 matrix; public direct API and "
                           "torch.linalg reference. Upload and residual/reconstruction checks "
                           "outside timing; device synchronization only at batch edge."))
    for row in rows:
        row["regime"] = "latency"
        row["execution_path"] = row["arm"]
    return rows


def trace_metadata_cases():
    rows = []
    for arm, backend, ref in (("trace-fold", "tenferro-rs", None),
                              ("trace-outputs", "tenferro-rs", None),
                              ("eager", "tenferro-rs", "trace-fold"),
                              ("pytorch", "pytorch-cpu", "trace-fold")):
        row = case(f"trace_metadata_{arm}_f32_1024x64_k50", ("#2226", "#2238"),
                   "trace_metadata", {"rows": 1024, "cols": 64, "steps": 50},
                   arm=arm, backend=backend, dtype="f32",
                   reference_for=ref and f"trace_metadata_{ref}_f32_1024x64_k50",
                   intent="tenferro-rs #2226 / #2238: prepared triu and transpose chain with final neg consumer; latency measures dispatch overhead. The output control exposes each transpose to prevent folding.")
        row["thread_counts"] = [1, 4]
        rows.append(row)
    control = case("trace_metadata_fixed_neg_f32_8", ("#2226", "#2238"),
                   "trace_metadata", {"rows": 8, "cols": 1, "steps": 0},
                   arm="trace-fold", dtype="f32",
                   intent="tenferro-rs #2226 / #2238: one prepared neg on eight elements as a per-run fixed-cost latency control.")
    control["thread_counts"] = [1, 4]
    rows.append(control)
    return rows

def softmax_pool_cases():
    rows = []
    for threads, arm, backend in ((1, "serial", "tenferro-rs"), (4, "pool4", "tenferro-rs"),
                                  (1, "pytorch", "pytorch-cpu"), (4, "pytorch", "pytorch-cpu")):
        target = f"softmax_f64_pool_{'serial' if threads == 1 else 'pool4'}_1024x4096"
        cid = target if arm != "pytorch" else f"softmax_f64_pool_pytorch_t{threads}_1024x4096"
        row = case(cid, ("#2273", "#2274", "#2276"), "softmax_pool",
                   {"rows": 1024, "cols": 4096, "axis": 0}, arm=arm, backend=backend,
                   dtype="f64", reference_for=target if arm == "pytorch" else None,
                   intent="tenferro-rs #2273 / #2274 / #2276: axis-0 softmax on a caller-owned serial or four-worker engine; throughput, bandwidth-bound.")
        row["thread_counts"] = [threads]
        row["regime"] = "throughput"
        rows.append(row)
    return rows


def binary_shortcut_cases():
    rows = []
    for dtype, shape in (("f64", "2x2"), ("f64", "16x16"), ("c64", "2x2"),
                         ("c64", "16x16"), ("f64", "abc_cef_abef")):
        n = 2 if shape == "2x2" else 16
        params = ({"m": 8, "k": 2, "n": 16, "format": "abc,cef->abef"}
                  if shape == "abc_cef_abef" else
                  {"m": n, "k": n, "n": n, "format": "ij,jk->ik"})
        target = f"two_operand_einsum_{dtype}_{shape}_string"
        for arm, backend in (("string", "tenferro-rs"), ("subscripts", "tenferro-rs"),
                             ("prepared", "tenferro-rs"), ("dot-general", "tenferro-rs"),
                             ("pytorch", "pytorch-cpu")):
            row = case(f"two_operand_einsum_{dtype}_{shape}_{arm}", ("#2325", "#2324"),
                "binary_einsum_shortcut", params, arm=arm, backend=backend, dtype=dtype,
                profiles=("zen5-cpu", "amd-cpu", "mac-cpu"),
                reference_for=target if arm != "string" else None,
                intent="tenferro-rs #2325 / #2324 (benchmark #340): exact-output two-operand "
                       "einsum shortcut versus direct dot_general on identical logical inputs. "
                       "String, integer subscripts and prepared ConcreteEinsumPlan execution "
                       "are separate paths; torch.einsum is the external reference. "
                       "Inputs, engine, session, subscripts and plan prepared before timing; "
                       "latency/dispatch cost, not compute throughput. abc,cef->abef uses "
                       "[2,4,2] x [2,4,4] -> [2,4,4,4].")
            row.update(regime="latency", execution_path=arm, thread_counts=[1, 4])
            rows.append(row)
    return rows


def thin_complex_cases():
    rows = []
    issues = ("#2524", "#2416", "#1099")
    intent = ("tenferro-rs #2524 / #2416 / #1099 (benchmark #339/#456): column-major "
              "complex128 products. m=1/2 are thin shapes; m=8, above the 1<<17 c64 volume "
              "bound, is the primary. At 0.12 the budget-one serial native c64 contraction "
              "takes the faer driver, and the 4-thread row is the packed-driver control; the "
              "regression this guards is a budget-one host being sent down the packed path. "
              "Public dot_general versus an allocating sequence faer product and "
              "torch.matmul on identical values; the faer reference is sequence-only, so it "
              "has no 4-thread arm. Engine, session, operands and views outside timing; "
              "intrinsic output allocation inside. Latency/driver-route diagnostic, not "
              "large GEMM throughput.")
    for m in (1, 2, 8):
        target = f"thin_c64_gemm_{m}x141_141x282_t1"
        for arm, backend in (("dot-general", "tenferro-rs"), ("faer-direct", "faer-direct"),
                             ("pytorch", "pytorch-cpu")):
            row = case(target if arm == "dot-general" else target + "_" + arm,
                issues, "thin_complex_gemm", {"m": m, "k": 141, "n": 282},
                arm=arm, backend=backend, dtype="c64", profiles=("mac-cpu",),
                reference_for=target if arm != "dot-general" else None,
                intent=intent)
            row.update(regime="latency", execution_path=arm, thread_counts=[1])
            rows.append(row)
    # The packed-driver control: at a budget of four the contraction stays on the
    # packed driver, so a serial-faer regression cannot hide behind a threaded row.
    target = "thin_c64_gemm_8x141_141x282_t4"
    for arm, backend in (("dot-general", "tenferro-rs"), ("pytorch", "pytorch-cpu")):
        row = case(target if arm == "dot-general" else target + "_" + arm,
            issues, "thin_complex_gemm", {"m": 8, "k": 141, "n": 282},
            arm=arm, backend=backend, dtype="c64", profiles=("mac-cpu",),
            reference_for=target if arm != "dot-general" else None,
            intent=intent + " This row is the 4-thread packed-driver control.")
        row.update(regime="latency", execution_path=arm, thread_counts=[4])
        rows.append(row)
    return rows


def ad_prepare_cases():
    """#2678: derivative-graph preparation cost, timed through Runtime::prepare."""
    rows = []
    for graph in ("identity_layout_chain", "conj_chain"):
        for length in (64, 256, 1024):
            target = f"{graph}_prepare_c64_len{length}"
            for arm in ("vjp", "forward"):
                row = case(
                    target if arm == "vjp" else target + "_forward",
                    ("#2678",), "ad_prepare",
                    {"graph": graph, "length": length, "n": 4},
                    arm=arm, dtype="c64", scope="issue_workflow_diagnostic",
                    reference_for=None if arm == "vjp" else target,
                    intent=(
                        f"tenferro-rs #2678: {graph} of length {length} on a 4x4 c64 leaf. "
                        "The timed operation is Runtime::prepare of the traced graph; tracing, "
                        "the AD transform, compile_many, engine/runtime construction and the "
                        "finite-difference oracle are outside. The vjp arm prepares the value "
                        "and gradient program; the forward arm is the forward-only control that "
                        "isolates the AD preparation cost. Diagnostic, not a steady-state "
                        "operation row."),
                )
                row.update(regime="latency", thread_counts=[1])
                rows.append(row)
    return rows


def deep_reverse_mode_prepare_cases():
    """#2643: deep reverse-mode preparation cost, timed through Runtime::prepare."""
    rows = []
    for steps in (1, 2, 3, 10):
        target = f"deep_reverse_mode_prepare_f64_steps{steps}"
        for arm in ("vjp", "forward"):
            row = case(
                target if arm == "vjp" else target + "_forward",
                ("#2643",), "ad_prepare",
                {"graph": "deep_reverse_mode", "steps": steps, "batch": 64, "hidden": 50},
                arm=arm, dtype="f64", scope="issue_workflow_diagnostic",
                reference_for=None if arm == "vjp" else target,
                intent=(
                    f"tenferro-rs #2643: {steps}-step RK4 neural-ODE window, batch 64, hidden "
                    "50, H = 25/999, unrolled into one reverse-mode graph. The timed operation "
                    "is Runtime::prepare; tracing, the AD transform, compile_many, "
                    "engine/runtime construction and the finite-difference gradient check are "
                    "outside. The vjp arm prepares the value and the four parameter gradients; "
                    "the forward arm is the forward-only control. Diagnostic, not a steady-state "
                    "operation row."),
            )
            row.update(regime="latency", thread_counts=[1])
            rows.append(row)
    return rows


def gpu_cholesky_staging_cases(gpu):
    rows = []
    for dtype in ("f64", "f32"):
        target = f"cholesky_readback_latency_{dtype}_n512"
        for arm, backend in (("direct", "tenferro-cuda"), ("eager", "tenferro-cuda-eager"),
                             ("pytorch", "pytorch-cuda")):
            row = case(target if arm == "direct" else target + "_" + arm,
                ("#2436", "#2440", "#2445"), "cholesky_staging", {"n": 512},
                arm=arm, backend=backend, dtype=dtype, profiles=gpu,
                reference_for=target if arm != "direct" else None,
                intent="tenferro-rs #2436 / #2440 / #2445 (benchmark #338): 512x512 HPD "
                       "Cholesky exercises solver-info pinned staging reuse. f32 on the "
                       "identical shape controls the f64 route. Direct, EagerTensor and "
                       "torch.linalg.cholesky paths are distinct. Fixture, upload, engine, "
                       "session, wrapping, lazy initialization and reconstruction untimed; "
                       "only factorization and device synchronization timed. Throughput "
                       "factorization row, including its intrinsic solver-status readback.")
            row.update(regime="throughput", execution_path=arm)
            rows.append(row)
    return rows


def small_tn_ad_prepare_cases():
    """#2678: an MPS expectation value, prepared through Runtime::prepare."""
    rows = []
    for sites in (4, 8, 16, 32):
        target = f"small_tn_ad_prepare_c64_sites{sites}"
        for arm in ("vjp", "forward"):
            row = case(
                target if arm == "vjp" else target + "_forward",
                ("#2678",), "ad_prepare",
                {"graph": "small_tn", "sites": sites, "d": 2, "bond": 2},
                arm=arm, dtype="c64", scope="issue_workflow_diagnostic",
                reference_for=None if arm == "vjp" else target,
                intent=(
                    f"tenferro-rs #2678: the energy of a {sites}-site MPS with physical "
                    "dimension 2 and bond dimension 2, differentiated over every site. The "
                    "graph is a left-to-right transfer-matrix sweep whose local operator sits "
                    "at the middle site; every site is read by both a conjugated and a plain "
                    "copy, and carries an identity transpose pair plus an identity "
                    "reshape round trip, the layout aliases and the conj fan-out the "
                    "simplifier and the conj-sinking pass rewrite. The timed operation is "
                    "Runtime::prepare of the vjp program; tracing, the AD transform, "
                    "compile_many, engine/runtime construction and the finite-difference "
                    "gradient check are outside. The forward arm is the same graph without "
                    "the AD transform. The contraction is dot_general because "
                    "tenferro.einsum.v1 has no VJP rule at this revision. Diagnostic, not a "
                    "steady-state operation row."),
            )
            row.update(regime="latency", thread_counts=[1])
            rows.append(row)
    return rows


SMALL_BATCHED_THROUGHPUT_MADDS = 1 << 16


def small_batched_matmul_cases():
    """#2745 / benchmark #543: many independent small products through the batched contract."""
    rows = []
    for dtype in ("c64", "f64"):
        for n in (1, 2, 3, 4, 5, 8):
            for batch in (256, 4096, 32769):
                for mode in ("overwrite", "accumulate"):
                    target = f"small_batched_matmul_{dtype}_{n}x{n}_b{batch}_{mode}"
                    for arm, backend in (("tenferro", "tenferro-rs"), ("direct-loop", "rust-loop")):
                        row = case(
                            target if arm == "tenferro" else target + "_direct-loop",
                            ("#2745",), "small_batched_matmul",
                            {"n": n, "batch": batch, "mode": mode},
                            arm=arm, backend=backend, dtype=dtype,
                            reference_for=None if arm == "tenferro" else target,
                            profiles=("amd-cpu", "zen5-cpu"),
                            intent=(
                                f"tenferro-rs #2745 / tenferro-benchmark #543: {batch} independent "
                                f"{n}x{n} {'complex128' if dtype == 'c64' else 'float64'} products, "
                                f"C[i,j,b] = sum_k A[i,k,b] B[k,j,b] on column-major [{n}, {n}, {batch}] "
                                "operands, one dot_general over the batch axis into a preallocated "
                                + ("output (beta = 0, overwrite)" if mode == "overwrite"
                                   else "output (beta = 1, accumulate into C)")
                                + ". The direct-loop arm is a reference cell, not a competitor: a naive "
                                "fixed-size safe-Rust loop (N is a const generic), one thread, the "
                                "same preallocated output and update mode, compiled into the same "
                                "binary and timed by the same policy. Both arms are checked against "
                                "a size-generic scalar product before timing."),
                        )
                        row["thread_counts"] = [1]
                        # Regime by work per call: the harness's fixed per-call cost is ~1.2 us
                        # (the 1x1 / batch 256 cell), so a call under 2**16 scalar multiply-adds
                        # (n**3 * batch; roughly under 30 us, where that cost is >= ~4 %) is a
                        # latency cell and a larger call is throughput. The line is a
                        # declared cut, not a measurement: a cell close to it can sit on
                        # either side for one scalar type.
                        madds = n ** 3 * batch
                        row.update(regime="throughput" if madds >= SMALL_BATCHED_THROUGHPUT_MADDS
                                   else "latency", size_elements=n * n * batch)
                        rows.append(row)
    return rows


def transposed_block_cases():
    """#2752: a tiny transposed [n, n, batch] operand in an elementwise op."""
    issues = ("#2752",)
    intent = (
        "tenferro-rs #2752 / strided-rs#526: an elementwise op on column-major "
        "[n, n, batch] blocks whose second operand is read transposed. The view arm "
        "runs a prepared `a - transpose(b)` program, where the single-use transpose "
        "folds into the consumer; the copy arm runs a prepared `transpose(b * 1)` "
        "program output, which cannot be a view and therefore materialises the "
        "transposed block. Both arms are checked against an independent scalar "
        "index reference before timing. The issue reports ns per block; the case "
        "also records blocks_per_op so ns/op / blocks_per_op is that figure. The "
        "workload is the tenferro-facing twin of strided-rs#526 and is measured "
        "against strided-basic 0.15 (pre-tenferro-rs#2823) and current main."
    )
    rows = []
    for dtype in ("c64", "f64"):
        for n in (2, 4):
            batch = 4096
            view = f"transposed_block_view_{dtype}_{n}x{n}_b{batch}"
            rows.append(case(
                view, issues, "transposed_block", {"n": n, "batch": batch},
                arm="view", dtype=dtype, profiles=("zen5-cpu", "amd-cpu", "mac-cpu"),
                intent=intent))
            rows[-1].update(thread_counts=[1], regime="throughput",
                            size_elements=n * n * batch)
            copy = f"transposed_block_copy_{dtype}_{n}x{n}_b{batch}"
            rows.append(case(
                copy, issues, "transposed_block", {"n": n, "batch": batch},
                arm="copy", dtype=dtype, reference_for=view,
                profiles=("zen5-cpu", "amd-cpu", "mac-cpu"), intent=intent))
            rows[-1].update(thread_counts=[1], regime="throughput",
                            size_elements=n * n * batch)
    return rows


def gemm_l1_f32_c32_cases():
    """#2764 / #2979 / #2964 / #2922 (benchmark #589): serial rank-2 CPU GEMM f32/c32 L1 plan path."""
    issues = ("#2764", "#2979", "#2964", "#2922")
    rows = []
    specs = (
        ("gemm", 256, "throughput",
         "256x256x256 throughput GEMM exercising the f32/c32 L1 plan table and direct faer replay"),
        ("dot_general_l1", 16, "latency",
         "16x16x16 small-call latency arm watching per-call L1 plan hit and dispatch overhead"),
    )
    for prefix, n, regime, detail in specs:
        for dtype in ("f32", "c32"):
            for threads in (1, 4):
                target = f"{prefix}_{dtype}_mm{n}_t{threads}"
                control_note = (
                    " 4-thread control alongside the 1-thread serial faer replay path."
                    if threads == 4 else
                    " 1-thread target on the serial L1-plan / direct faer GEMM replay path."
                )
                intent = (
                    f"tenferro-rs #2764 / #2979 / #2964 / #2922 (tenferro-benchmark #589): "
                    f"rank-2 dot_general (C = A x B) in {dtype} with reused column-major "
                    f"[{n}, {n}] operands and a caller-owned output via dot_general_read_into "
                    f"on CpuEngine::with_threads({threads}); {detail}.{control_note} "
                    "Reference arm: pytorch-cpu torch.matmul(..., out=...) on identical "
                    "logical operands (torch float32 / complex64). Fixtures, engine/session, "
                    "operands, output preallocation and correctness checks are outside timing."
                )
                for arm, backend in (("dot-general-into", "tenferro-rs"), ("pytorch", "pytorch-cpu")):
                    cid = target if arm == "dot-general-into" else f"{target}_pytorch"
                    row = case(
                        cid, issues, "gemm_l1_plan", {"n": n},
                        arm=arm, backend=backend, dtype=dtype,
                        reference_for=None if arm == "dot-general-into" else target,
                        profiles=("zen5-cpu", "amd-cpu", "mac-cpu"),
                        intent=intent,
                    )
                    row.update(
                        thread_counts=[threads],
                        regime=regime,
                        size_elements=n * n,
                        execution_path=arm,
                    )
                    rows.append(row)
    return rows


def generate_cases():
    return (binary_shortcut_cases() + thin_complex_cases() + decode_cases() + decode_view_operand_cases() + other_cases() + b1_op_cases()
            + cpu_gap_cases() + metadata_clone_cases()
            + cpu_followup_cases() + cpu_umbrella_cases() + pool_state_cases()
            + eager_leaf_import_cases() + runtime_run_cases()
            + small_grad_cases() + fft_axis_cases() + degenerate_dot_cases()
            + erased_binary_cases() + axpby_strided_source_cases()
            + erased_construct_cases() + eager_small_call_cases() + eager_leaf_owned_cases()
            + trace_metadata_cases() + softmax_pool_cases()
            + ad_prepare_cases() + deep_reverse_mode_prepare_cases() + small_tn_ad_prepare_cases()
            + small_batched_matmul_cases() + transposed_block_cases()
            + gemm_l1_f32_c32_cases() + sampled_einsum_at_cases())


def eager_leaf_import_cases():
    """#2771: an owned, compact host payload imported as an eager leaf."""
    issues = ("#2771",)
    rows = []
    for rows_, cols, regime, threads in ((784, 128, "latency", 1),
                                         (1024, 1024, "throughput", 1)):
        target = f"eager_leaf_import_f32_variable_from_{rows_}x{cols}"
        intent = (
            "tenferro-rs #2771: EagerRuntime::variable_from imports one owned, compact "
            f"f32 [{rows_}, {cols}] host payload (the issue's 401 KB case at 784x128). The "
            "payload is built before the clock and the import is timed, so the measured "
            "cost is the import's own; the fix moves that payload into the leaf's retained "
            "allocation instead of duplicating it. A separate counting pass builds the "
            "payloads outside the counted region and reports the host bytes the import "
            "allocates (one payload-sized buffer per import before #2860). Latency "
            "regime: per-call import cost, not bandwidth; the payload-build control "
            "builds the same tensor from a copied host slice. Eager runtime "
            "construction, fixture construction and the value check are outside the "
            "timer."
            + (" Throughput regime at 4 MiB: the import is bandwidth-bound there, not "
               "per-call bound." if regime == "throughput" else ""))
        row = case(target, issues, "eager_leaf_import",
                   {"rows": rows_, "cols": cols, "op": "variable_from"},
                   arm="owned-import", dtype="f32", profiles=("amd-cpu", "mac-cpu"),
                   intent=intent)
        row.update(regime=regime, execution_path="eager-runtime-leaf", thread_counts=[threads])
        rows.append(row)
        ref = case(f"{target}_payload-build", issues, "eager_leaf_import",
                   {"rows": rows_, "cols": cols, "op": "variable_from"},
                   arm="payload-build", dtype="f32", profiles=("amd-cpu", "mac-cpu"),
                   reference_for=target,
                   intent="tenferro-rs #2771: Tensor::from_vec_col_major on a copied host "
                          f"slice, the {rows_}x{cols} payload build the issue compares the "
                          "eager leaf import against. Latency regime; fixture and check "
                          "outside the timer.")
        ref.update(regime=regime, execution_path="host-payload-build", thread_counts=[threads])
        rows.append(ref)
    return rows


def runtime_run_cases():
    """#2791: `Runtime::run` with a complete input list; #2834: per-node allocations."""
    rows = []
    n = 8
    for inputs in (1, 4):
        target = f"runtime_run_input_list_f64_run_in{inputs}_n{n}"
        row = case(target, ("#2791",), "runtime_run_input_list",
                   {"n": n, "inputs": inputs}, arm="run", dtype="f64",
                   profiles=("amd-cpu", "mac-cpu"),
                   intent="tenferro-rs #2791: one Runtime::run of a prepared traced program "
                          f"with a complete input list ({inputs} ordered input(s), f64). The "
                          "program and its reads are prepared before the clock, so the timed "
                          "call is the per-call signature and input-list handling the issue "
                          "measures: run re-derived the InputSignature from the caller's "
                          "reads and copied the input list into an owned Vec to compare it "
                          "with the prepared signature. run_cached, which checks nothing per "
                          "call, is the reference arm on the same prepared program and "
                          "reads. Latency regime: per-call dispatch, not compute.")
        row.update(regime="latency", execution_path="runtime-run", thread_counts=[1])
        rows.append(row)
        ref = case(f"runtime_run_input_list_f64_run_cached_in{inputs}_n{n}", ("#2791",),
                   "runtime_run_input_list", {"n": n, "inputs": inputs},
                   arm="run_cached", dtype="f64", profiles=("amd-cpu", "mac-cpu"),
                   reference_for=target,
                   intent="tenferro-rs #2791: Runtime::run_cached of the same prepared "
                          "program and reads, the reference for the per-call signature and "
                          "input-list handling run does. Same fixture, same output check, "
                          "same latency regime.")
        ref.update(regime="latency", execution_path="runtime-run-cached", thread_counts=[1])
        rows.append(ref)
        counter = case(f"runtime_run_input_list_f64_counter_in{inputs}_n{n}", ("#2791",),
                       "runtime_run_input_list", {"n": n, "inputs": inputs},
                       arm="counter", dtype="f64", scope="counter_diagnostic",
                       profiles=("amd-cpu", "mac-cpu"),
                       reference_for=f"runtime_run_input_list_f64_run_in{inputs}_n{n}",
                       intent="tenferro-rs #2791: separate Rust allocator pass over complete "
                              f"Runtime::run calls with {inputs} ordered input(s), next to "
                              "run_cached on the same prepared program, so the per-call input "
                              "list and signature allocations the issue removed are "
                              "separated from the run's own output allocation. Reads and "
                              "outputs are rebuilt per repeat; pool reuse is invisible to "
                              "the host allocator and per-allocation sizes are unavailable. "
                              "Diagnostic only, never a steady-state timing.")
        counter.update(regime="latency", execution_path="runtime-run-counter",
                       thread_counts=[1])
        rows.append(counter)
    # #2834 measured `run_cached` + `into_tensor` of the AD fragment loop's
    # per-node program (#2831: a 200-node sin chain + reduce_sum), 17.6
    # allocations per node at 1 and 8 threads. One run of the single-node
    # program is one node of that loop; the chain row keeps the graph shape.
    for nodes in (1, 200):
        chain = nodes > 1
        target = (f"runtime_node_cost_f64_sin_chain_nodes{nodes}_run_cached" if chain
                  else "runtime_node_cost_f64_single_node_run_cached")
        shape = (f"a {nodes}-node sin chain plus reduce_sum (#2831's fragment-loop graph)"
                 if chain else "one sin node, the AD fragment loop's per-node program")
        row = case(target, ("#2834",), "runtime_node_allocations",
                   {"n": 4096, "nodes": nodes},
                   arm="chain" if chain else "single_node", dtype="f64",
                   profiles=("amd-cpu", "mac-cpu"),
                   intent="tenferro-rs #2834: one Runtime::run_cached of a prepared f64 "
                          f"program with one input read and {shape}, on a warm engine. "
                          "Latency regime: per-call and per-node dispatch, not "
                          "throughput. The counter row reports the host allocations of "
                          "one run plus its output materialization; the run record also "
                          "carries the planned node and command counts and the per-node "
                          "figures, so a per-node cost is a division by them."
                          + (" The timed unit is one whole run of the chain." if chain
                             else " The timed unit is one node, so ns/op is per node of "
                                  "the AD fragment loop."))
        row.update(regime="latency", execution_path="runtime-run-cached",
                   thread_counts=[1, 8])
        rows.append(row)
        counter = case(
            (f"runtime_node_cost_f64_sin_chain_nodes{nodes}_counter" if chain
             else "runtime_node_cost_f64_single_node_counter"),
            ("#2834",), "runtime_node_allocations", {"n": 4096, "nodes": nodes},
            arm="chain_counter" if chain else "single_node_counter", dtype="f64",
            scope="counter_diagnostic", profiles=("amd-cpu", "mac-cpu"),
            reference_for=target,
            intent="tenferro-rs #2834: separate Rust allocator pass over run_cached of "
                   f"{shape}, reporting host allocations per run, per planned node and "
                   "per execution command. The issue's per-node allocations sat outside "
                   "the engine's pool; the counts are reported as measured, and pool "
                   "reuse is invisible to the host allocator. Diagnostic only, never a "
                   "steady-state timing."
                   + (" The chain's intermediate buffers come from the pool, so its "
                      "per-node count is the pooled baseline the single-node row's "
                      "per-call entry is compared with." if chain else ""))
        counter.update(regime="latency", execution_path="runtime-run-counter",
                       thread_counts=[1, 8])
        rows.append(counter)
    return rows


def cpu_umbrella_cases():
    """#177: missing public routes in the #2139–#2143 CPU umbrellas."""
    rows = []

    def pair(cid, issue, kind, params, *, reference="host", scope="steady_state",
             threads=(1,), intent):
        for arm in ("tenferro", reference):
            row = case(cid if arm == "tenferro" else f"{cid}_{arm}", (issue,),
                       "umbrella_" + kind, params, arm=arm,
                       backend={"tenferro": "tenferro-rs", "host": "rust-loop",
                                "pytorch": "pytorch-cpu", "direct": "tenferro-rs"}[arm], dtype="f64", scope=scope,
                       reference_for=None if arm == "tenferro" else cid,
                       profiles=("amd-cpu", "mac-cpu"),
                       intent=f"tenferro-rs {issue}: {intent}")
            row["thread_counts"] = list(threads)
            rows.append(row)

    for n in (16, 256, 4096):
        for route in ("held", "scoped", "into_held"):
            name = (f"typed_elemwise_f64_add_into_held_len{n}" if route == "into_held"
                    else f"typed_elemwise_f64_add_{route}_len{n}")
            pair(name, "#2139", "add", dict(n=n, route=route), reference="pytorch",
                 scope="session_entry_diagnostic" if route == "scoped" else "steady_state",
                 intent="TypedTensorSessionOpsExt::add in an open held session or scoped entry; "
                        "into uses the public add_read_into with typed reads and caller output, "
                        "not a nonexistent typed add_into extension. PyTorch add/out= matches "
                        "output ownership; its no-session reference is labelled explicitly.")
    for n in (64, 4096, 65536):
        pair(f"typed_container_construct_f64_r2_len{n}", "#2139", "construct", dict(n=n),
             scope="counter_diagnostic", intent="Rank<2>, Host container construction from a "
             "preallocated Vec (payload allocation excluded); separate construction-time and "
             "Rust allocation passes, retained outputs and size_of. Host descriptor owns the "
             "same prepared Vec. Construction is diagnostic, not an operation timing.")
    pair("tiny_matmul_2x2_typed_held", "#2139", "matmul", dict(n=2), reference="pytorch",
         intent="Allocating typed matmul in one held CPU session; all four values checked "
                "against an independent scalar product; PyTorch matmul also allocates.")
    pair("tiny_matmul_2x2_typed_held_counter", "#2139", "matmul_counter", dict(n=2),
         scope="counter_diagnostic", intent="Separate untimed Rust allocator pass for the "
         "typed 2x2 matmul versus an allocating scalar 2x2 product; foreign allocations unavailable.")
    for route in ("scoped", "held"):
        pair(f"session_entry_cpu_{route}_empty", "#2139", "entry", dict(route=route),
             scope="session_entry_diagnostic", intent="Explicit empty scoped entry or held "
             "open/close cost (backend initialized outside); direct host empty callback baseline. "
             "Held entry is not the cost of with_session on an already-open session.")
    for mib in (8, 32):
        pair(f"analytic_neg_f64_sweep_{mib}MiB_t1", "#2139", "neg", dict(n=mib*1024*1024//8),
             reference="pytorch", intent="#2095 guard: typed allocating neg over exact 8/32 MiB "
             "input buffers, one thread, complete numerical verification before sampling.")
    pair("einsum_prepared_repeat_f64_counter", "#2141", "prepared_counter", dict(n=32),
         reference="direct", scope="counter_diagnostic", intent="#1899: repeated ConcreteEinsumPlan::execute_into "
         "versus public dot_general_read_into, fixed prepared inputs/output. Record Rust "
         "allocations and public descriptor-cache snapshots; unavailable binary plan-build "
         "counts stay null and the requested build-count probe is explicitly unsupported.")
    pair("gemm_bound_f64_t1_t8_scaling", "#2141", "gemm", dict(n=1536),
         reference="pytorch", threads=(1,8), intent="#1863: a prepared 1536 cubed GEMM-bound "
         "contraction, allocating output, identical logical inputs and 1T/8T. No automatic "
         "t8/t1 pass threshold or performance claim from a short scan.")
    for n in (8,16):
        for op in ("factor", "solve"):
            pair(f"lu_batched_f64_{op}_n{n}_b1024", "#2142", "lu", dict(n=n,batch=1024,op=op),
                 reference="host" if op == "factor" else "pytorch", threads=(1,4),
                 intent="#1884: public LinalgBackend packed LU factor (packed/pivots/parity) "
                 "or prepared-factor solve (one RHS); factorization is outside solve timing. "
                 "Factor reference is an independent scalar partial-pivot LU returning all "
                 "three outputs; solve reference is torch.linalg.lu_solve. 1T/4T metadata "
                 "records the compiled provider, not an inferred speedup.")
    pair("linalg_lane_plan_counter", "#2142", "lane_counter", dict(n=16,batch=16,op="factor"),
         scope="counter_diagnostic", threads=(1,4), intent="#2000: execute batched LU in a "
         "separate allocator diagnostic. Actual internal lanes/item-threads have no public "
         "observer; report this probe as unsupported, never inferred from requested threads. "
         "Host scalar reference has one explicit serial lane.")
    pair("axpby_accum_strided_dest_f64_block", "#2143", "axpby", dict(n=64),
         intent="#1838: alpha=1 beta=1 on a 64x64 offset block with padded column strides; "
         "all independent destinations restored and validated outside every sample, no staging. "
         "Direct host strided accumulation matches the operation and output reuse.")
    for op in ("transpose", "slice", "reshape"):
        pair(f"metadata_view_alloc_counter_{op}", "#2143", "view_counter", dict(op=op,n=4096),
             scope="counter_diagnostic", intent="#2040/#1917: separate Rust allocation count "
             "for a borrowed Host typed view operation versus a plain borrowing descriptor. "
             "Check shape/strides/offset and pointer aliasing; metadata only, no payload copy.")
    # #2178 item 8: allocation-free provider APIs. Pooled steady state (output dropped
    # after each call), thread budgets 1 and 2; timing stays on typed_elemwise_f64_add_*.
    for cid, op, intent in (
        ("typed_elemwise_f64_add_bcast_counter", "bcast", "typed add with a rank-0 scalar rhs "
         "(stride-0 operand) at n=16 and 8x8x8; 16 allocations from the strided-basic planner on 0.5."),
        ("typed_elemwise_f64_add_permuted_view_counter", "permuted_view", "public add_read with a "
         "permuted lhs view (perm [2,0,1]) at 8x8x8, next to an identity-view control row."),
        ("permute_materialize_f64_r4_counter", "permute_r4", "materializing rank-4 typed transpose "
         "(perm [3,1,0,2]) at 4x4x4x4 and 8x8x8x8."),
        ("fused_elemwise_f64_serial_counter", "fused", "traced two-op program a*b+c through "
         "run_prepared at 8x8x8 and 32x32x32 (strided-rs#305 setting at budget 1). Region execution "
         "counts record whether the runtime fused the region or declined to per-op dispatch."),
        ("reduce_axis_f64_counter", "reduce_axis", "typed reduce_sum over axis 1 at 4x4 and 8x8x8 "
         "(ErasedReducePlan::compile_axes per call, 11 allocations on 0.5)."),
    ):
        pair(cid, "#2178", "alloc_counter", dict(op=op), scope="counter_diagnostic",
             threads=(1, 2), intent=f"{intent} Separate Rust allocator pass over 64 public calls "
             "after pool warmup, outputs dropped between calls; the host arm is a loop into a "
             "caller-owned buffer. Expected 0 once the allocation-free provider APIs are pinned.")
    # tenferro-rs#2769: the small-call floor the libtorch comparison is about, with
    # owned operands and a caller-owned output. One thread on purpose: the claim is
    # per-call host cost, not throughput.
    for cid, op, intent in (
        ("owned_add_into_f64_counter", "owned_add",
         "add_read_into with owned operands and a caller-owned 4x4 output, the small-add "
         "floor compared with libtorch's at::add_out."),
        ("owned_dot_general_into_f64_counter", "dot_general_into",
         "dot_general_read_into with owned operands and a caller-owned 4x4 output, the "
         "small-matmul floor compared with libtorch's at::mm_out."),
    ):
        pair(cid, "#2769", "alloc_counter", dict(op=op), scope="counter_diagnostic",
             threads=(1,), intent=f"{intent} Separate Rust allocator pass over 64 public calls "
             "after pool warmup, outputs dropped between calls; the host arm is a loop into a "
             "caller-owned buffer. Expected 0 allocations.")
    return rows


def cpu_gap_cases():
    """Public borrowed-session MWE and matched PyTorch references."""
    rows = []
    for operation, issue, suffix, arm, intent in (
        ("lstsq", "#2027", "m768_n384_rhs16", "eager-shared",
         "Full-column-rank f64 least squares; analytical solution is all ones. "
         "EagerSession::lstsq borrows one session outside timing; reference is "
         "PyTorch unpivoted gels, retaining the full public result."),
        ("triangular", "#2028", "n4096_rhs64", "concrete-shared",
         "Single rank-2 lower-triangular f64 solve, 64 RHS columns, no AD. "
         "One CPU execution session surrounds every sample; analytical solution is all ones. "
         "Reference: torch.linalg.solve_triangular(upper=False)."),
        ("reshape", "#2029", "n33554432_to8192x4096", "concrete-shared",
         "Materializing reshape_read of a borrowed owned f64 tensor returns a fresh "
         "column-major [8192,4096] output. Reference: clone of the matching PyTorch "
         "view, prepared outside timing; metadata-only reshape is not the comparator."),
    ):
        target = f"{operation}_f64_{arm}_{suffix}"
        for name, backend in ((arm, "tenferro-rs"), ("pytorch", "pytorch-cpu")):
            rows.append(case(f"{operation}_f64_{name}_{suffix}", (issue,), "cpu_gap_mwe",
                {"operation": operation}, arm=name, backend=backend, dtype="f64",
                reference_for=target if backend == "pytorch-cpu" else None,
                profiles=("amd-cpu", "mac-cpu"), intent=f"tenferro-rs {issue}: {intent}"))
    return rows



def followup_extra_issues(issue, cid):
    """Later tenferro-rs fixes that touch an already-listed follow-up workload."""
    if issue == 2039 and cid in ("fft.rfft", "fft.irfft"):
        return ("#2230", "#2228")
    if issue in (2037, 2038, 2039):
        return ("#2228",)
    if issue in (2036, 2040):
        return ("#1719",)
    return ()


def cpu_followup_cases():
    """Confirmed current-main public operations and their independent references.

    The standalone crate avoids the legacy root runner's provider-feature paths.
    Exact activation workloads already exist in b1_op_cases; annotate them there.
    """
    catalog = {c["id"]: c for c in json.loads(
        (ROOT / "mwe/cpu_followup/cases.json").read_text())}
    groups = {2021: ['structural.broadcast_in_dim'],
     2033: ['real.tanh',
            'real.log1p',
            'real.cos',
            'real.sin',
            'real.exp',
            'real.expm1',
            'real.pow',
            'complex.exp',
            'real.log'],
     2034: ['real.reduce_max_axis1',
            'real.reduce_prod_axis1',
            'real.reduce_sum_axis1',
            'real.reduce_max_axis0',
            'real.reduce_min_axis1',
            'real.reduce_min_axis0',
            'real.reduce_max_all',
            'real.reduce_min_all'],
     2035: ['complex.norm_fro'],
     2036: ['index.gather', 'index.scatter', 'index.dynamic_update_slice'],
     2037: ['perm.reverse_15d_3',
            'structural.transpose',
            'perm.reverse_23d_2',
            'perm.transpose_3d_256_201',
            'perm.cyclic_15d_3',
            'perm.transpose_3d_256_102',
            'perm.tn_light_415_24d_scattered_to_colmajor',
            'perm.tn_light_415_24d_contiguous_same_perm',
            'perm.rotation_6d_32_32_32_32_16_16'],
     2038: ['structural.extract_diagonal'],
     2039: ['fft.irfft', 'fft.rfft', 'fft.fft', 'fft.ifft'],
     2040: ['metadata.transpose_view', 'metadata.slice_view', 'metadata.reshape_view']}
    rows = []
    for issue, ids in groups.items():
        for cid in ids:
            c = catalog[cid]
            extra = followup_extra_issues(issue, cid)
            path = c["paths"][0]
            if c["category"] == "fft":
                reference = "mkl-dfti"
            elif c["category"] == "perm":
                reference = "strided-rs"
            elif c["category"] == "metadata" or c["source_reference"] == "julia-base":
                reference = "julia-base"
            elif cid == "index.dynamic_update_slice" or c["source_reference"] == "jax-cpu":
                reference = "jax"
            else:
                reference = "pytorch"
            params = dict(case_id=cid, rust_path=path, reference_path=reference,
                          fixture=c["fixture"])
            stem_cid = cid
            layout_cls = None
            if cid in ("real.reduce_sum_axis1", "real.reduce_prod_axis1"):
                stem_cid = cid.replace("_axis1", "_strided_axis")
                layout_cls = "strided_axis"
                params["layout_class"] = layout_cls
            target = "followup_" + stem_cid.replace(".", "_") + "_" + path
            for arm in (path, reference):
                backend = "tenferro-rs" if arm == path else {
                    "pytorch": "pytorch-cpu", "jax": "jax-cpu",
                    "julia-base": "julia-base", "strided-rs": "strided-rs",
                    "mkl-dfti": "mkl-dfti"}[arm]
                row = case("followup_" + stem_cid.replace(".", "_") + "_" + arm,
                           (f"#{issue}", *extra), "cpu_followup_mwe", params,
                           arm=arm, backend=backend, dtype=c["dtype"],
                           reference_for=target if arm != path else None,
                           intent=f"tenferro-rs #{issue}: {cid}, fixed public-API fixture "
                                  f"{c['fixture']}; setup untimed, outputs retained, "
                                  "borrowed session except pure metadata. Paired reference "
                                  "path is separately labelled; trace is scope-ineligible.")
                if layout_cls:
                    row["layout_class"] = layout_cls
                row["execution_path"] = ("jax-compiled" if arm == "jax" else
                                         "mkl-dfti-cached" if arm == "mkl-dfti" else arm)
                rows.append(row)
            if issue == 2040:
                original = rows[-2]
                for typed_path in c["paths"][1:]:
                    import copy
                    typed = copy.deepcopy(original)
                    typed["id"] = "followup_" + cid.replace(".", "_") + "_" + typed_path
                    typed["params"]["rust_path"] = typed_path
                    typed["params"]["arm"] = typed_path
                    typed["arm"] = typed_path
                    typed["execution_path"] = typed_path
                    typed["intent"] = (f"tenferro-rs #2040: {cid}; borrowed TypedTensorView<f64, R, Host>; "
                        "separate owners and all outputs retained; as_view untimed; same Julia reference fixture. "
                        "Static reshape input Rank<1> returns DynRank; slice/transpose retain rank.")
                    missing = [i for i in typed["issues"] if i not in typed["intent"]]
                    if missing:
                        typed["intent"] += " Also tracks " + ", ".join(missing) + "."
                    rows.append(typed)
    return rows

def gpu_matrix_norm_cases(gpu):
    """#2636: matrix-norm composites move the whole input before the arithmetic."""
    rows = []
    intent = (
        "tenferro-rs #2636: a matrix norm over explicit axes on an n x n f64 device matrix. "
        "`one` (ord=1, the max column sum) and `inf` (the max row sum) take the composite "
        "path: the operand is moved to the front first (an identity layout change that copies "
        "the whole input) and the norm is two reduction passes. `frobenius` uses the same "
        "explicit axes and the same input through the fused single-pass route, so both arms "
        "read the identical 8*n*n bytes and the gap is that materialized copy plus the extra "
        "pass, not a different amount of input. Fixture construction, upload and the host "
        "reference are outside the timer; one device synchronize ends each batch. Throughput "
        "row: the input read dominates.")
    for n, orders in ((512, ("one", "frobenius")), (1024, ("one", "inf", "frobenius"))):
        for order in orders:
            row = case(
                f"matrix_norm_{order}_f64_n{n}", ("#2636",), "matrix_norm",
                {"n": n, "ord": order}, arm=order, backend="tenferro-cuda", dtype="f64",
                reference_for=None if order == "frobenius" else f"matrix_norm_frobenius_f64_n{n}",
                profiles=gpu, intent=intent)
            row.update(regime="throughput", execution_path=order)
            rows.append(row)
    return rows


def gpu_wide_reduction_cases(gpu):
    """#2637: rank>8 reductions zero-fill the destination and allocate a partials buffer."""
    rows = []
    intent = (
        "tenferro-rs #2637: sum over axis 0 of a rank-10 f64 device tensor (4^10 elements). The "
        "`wide` arm takes the wide path above the reduction kernel's rank-8 limit, which "
        "zero-fills the destination on every pass and allocates a zero-length partials tensor "
        "for a direct reduction; the narrow path allocates its destination uninitialised. "
        "`merged-narrow` reduces the identical elements through the rank-2 view [4, 4^9]: same "
        "input bytes, same 2 MiB output, same fold, so the pair measures what a rank-10 operand "
        "pays over the equivalent rank-2 one and the documented zero fill is part of that gap. "
        "Fixture, upload and the host reference are outside the timer; one device synchronize "
        "ends each batch. Throughput row: the input read and the destination write dominate at "
        "this size.")
    for arm, ref in (("wide", None), ("merged-narrow", "wide")):
        row = case(
            f"reduce_sum_axis0_f64_rank10_{arm}", ("#2637",), "wide_reduction",
            {"rank": 10, "dim": 4}, arm=arm, backend="tenferro-cuda", dtype="f64",
            reference_for=ref and f"reduce_sum_axis0_f64_rank10_{ref}", profiles=gpu,
            intent=intent)
        # 4^10 elements; the regime floor derives nothing from rank/dim.
        row.update(regime="throughput", execution_path=arm, size_elements=4**10)
        rows.append(row)
    return rows


def gpu_high_rank_permute_cases(gpu):
    """#3015 / #3019 (benchmark #590): CUDA rank > 24 permutation materialization."""
    issues = ("#3015", "#3019")
    intent = (
        "tenferro-rs #3015 / #3019 (tenferro-benchmark #590): materialize a rank-25 "
        "axis-reversed [2; 25] f64 CUDA tensor (2^25 elements = 256 MiB per operand, "
        "perm = [24, ..., 0]) through public TensorStructural::transpose. Rank 25 "
        "exceeds the former hard-coded VENDOR_PERMUTATION_MAX_RANK = 24 gate so "
        "coalesced high-rank views route to cutensorPermute (up to MAX_TENSOR_MODES) "
        "instead of the slower catalogue device-geometry fallback. Reference arm: "
        "pytorch-cuda x.permute(...).contiguous() on the identical logical tensor. "
        "Fixtures, H2D upload, engine/plan initialization and verification stay outside "
        "timing; intrinsic output allocation and batch-edge device synchronization "
        "stay inside. Throughput regime (byte-bound materialization)."
    )
    target = "permute_reverse_25d_2_f64"
    rows = []
    for arm, backend in (("transpose", "tenferro-cuda"), ("pytorch", "pytorch-cuda")):
        row = case(
            target if arm == "transpose" else f"{target}_pytorch",
            issues, "high_rank_permute", {"rank": 25, "dim": 2},
            arm=arm, backend=backend, dtype="f64",
            reference_for=None if arm == "transpose" else target,
            profiles=gpu, intent=intent,
        )
        row.update(regime="throughput", execution_path=arm, size_elements=1 << 25)
        rows.append(row)
    return rows


def gpu_cutensor_workspace_cases(gpu):
    """#2998 / #3010 (benchmark #591): cuTENSOR per-call workspace borrow and retention."""
    issues = ("#2998", "#3010")
    rows = []
    for dtype in ("f64", "c64"):
        target = f"cutensor_workspace_borrow_{dtype}_n512"
        borrow_intent = (
            f"tenferro-rs #2998 / #3010 (tenferro-benchmark #591): repeated 512x512x512 "
            f"{dtype} cuTENSOR contraction (dot_general) on one CUDA handle. #3010 "
            "replaced the handle-retained contraction workspace with a per-call borrowed "
            "workspace (one pooled allocation plus stream-ordered cuMemFreeAsync per "
            "launch); this latency companion watches that per-call borrow/release "
            "overhead against pytorch-cuda torch.matmul, with c64 as the complex64 "
            "user-workload control. Fixtures, H2D upload, engine/plan initialization "
            "and correctness checks are outside timing; batch-edge device "
            "synchronization is inside. Latency regime (per-call dispatch overhead, not "
            "GEMM throughput)."
        )
        for arm, backend in (("dot-general", "tenferro-cuda"), ("pytorch", "pytorch-cuda")):
            row = case(
                target if arm == "dot-general" else f"{target}_pytorch",
                issues, "cutensor_workspace_borrow", {"n": 512},
                arm=arm, backend=backend, dtype=dtype,
                reference_for=None if arm == "dot-general" else target,
                profiles=gpu, intent=borrow_intent,
            )
            row.update(regime="latency", execution_path=arm)
            rows.append(row)
        retention_target = f"cutensor_workspace_retention_{dtype}_shapes"
        shapes = [256, 512, 768, 1024]
        retention_intent = (
            f"tenferro-rs #2998 / #3010 (tenferro-benchmark #591): sequence of distinct "
            f"2-D square {dtype} cuTENSOR contractions (shapes {shapes}) on one CUDA "
            "handle, exercising handle-wide workspace retention vs per-call borrow/release "
            "(#3010) with c64 as the complex64 user-workload control. State diagnostic "
            "(bytes counter, no timing): records external device memory before, at peak, "
            "and after dropping outputs (driver free/used bytes for tenferro-cuda; "
            "torch.cuda.max_memory_allocated / memory_allocated for pytorch-cuda)."
        )
        for arm, backend in (("distinct-shapes", "tenferro-cuda"), ("pytorch", "pytorch-cuda")):
            row = case(
                retention_target if arm == "distinct-shapes" else f"{retention_target}_pytorch",
                issues, "cutensor_workspace_retention", {"shapes": shapes},
                arm=arm, backend=backend, dtype=dtype,
                scope="state_diagnostic",
                reference_for=None if arm == "distinct-shapes" else retention_target,
                profiles=gpu, intent=retention_intent,
            )
            row.update(regime="latency", execution_path=arm)
            rows.append(row)
    return rows


def gpu_single_axis_ops_cases(gpu):
    """#638: CUDA by-value axpby accumulation and single-axis rank-2 gather."""
    issues = ("#638",)
    rows = []
    axpby_intent = (
        "tenferro-benchmark #638 (tracks #3108): CUDA axpby_read_into_accum with alpha=0.5, "
        "beta=1 on contiguous 1-D f64 vectors of length 1,048,576 (8 MiB), updating a "
        "caller-owned destination y <- 0.5*x + y through the public "
        "Engine::axpby_read_into_accum / TensorRead / TensorWrite path. The "
        "pytorch-cuda reference is torch.Tensor.add_ on the identical seeded destination "
        "and source. Fixture construction, fixture H2D uploads, per-batch destination "
        "seeding/restoration, engine initialization and correctness checks stay outside "
        "the timer; the timed operation is the single public call (including any internal "
        "coefficient upload) plus the batch-edge device synchronization, with outputs retained. "
        "Throughput regime: an 8 MiB bandwidth/launch-path vector update, not a small per-call "
        "latency probe.")
    axpby_params = {"n": 1048576, "shape": [1048576], "alpha": 0.5, "beta": 1.0}
    axpby_target = "axpby_read_into_accum_f64_n1048576"
    for cid, arm, backend, ref in (
        (axpby_target, "tenferro", "tenferro-cuda", None),
        (f"{axpby_target}_pytorch", "pytorch", "pytorch-cuda", axpby_target),
    ):
        row = case(
            cid, issues, "axpby_read_into_accum", axpby_params, arm=arm,
            backend=backend, dtype="f64", reference_for=ref, profiles=gpu,
            intent=axpby_intent)
        row.update(regime="throughput", size_elements=1048576)
        rows.append(row)

    gather_intent = (
        "tenferro-benchmark #638 (tracks #3109): public rank-2 [1024, 1024] f64 CUDA "
        "single-axis gather selecting every other slice (half-size output, 4 MiB), "
        "with a prepared i64 index tensor and the public gather read path. The "
        "workload is emitted for both layout classes and paired by native memory "
        "access pattern (#626): contiguous_axis uses col-major axis 1 against "
        "row-major dim 0, strided_axis uses col-major axis 0 against row-major dim 1; "
        "the pytorch-cuda reference is torch.index_select on the equivalent native "
        "layout. Fixture construction, index construction, H2D uploads, engine "
        "initialization and correctness checks stay outside the timer; the timed "
        "operation is the single public gather call plus the batch-edge device "
        "synchronization, with outputs retained. Throughput regime: an 8 MiB input and "
        "4 MiB output copy, not a per-call dispatch probe.")
    for cls, col_axis, row_axis in (
        ("contiguous_axis", 1, 0),
        ("strided_axis", 0, 1),
    ):
        gather_params = {"shape": [1024, 1024], "axis": col_axis, "layout_class": cls}
        gather_target = f"gather_{cls}_f64_n1048576"
        for arm, backend, axis in (
            ("tenferro", "tenferro-cuda", col_axis),
            ("pytorch", "pytorch-cuda", row_axis),
        ):
            cid = gather_target if arm == "tenferro" else f"{gather_target}_pytorch"
            params = dict(gather_params, axis=axis)
            row = case(
                cid, issues, "gather_single_axis", params, arm=arm, backend=backend,
                dtype="f64", reference_for=None if arm == "tenferro" else gather_target,
                profiles=gpu, intent=gather_intent)
            row.update(regime="throughput", layout_class=cls, size_elements=1024 * 1024)
            rows.append(row)
    return rows


def generate_gpu_cases():
    """gpu/perf_issues (CUDA): run by benchmark_gpu_perf_issues on the local device."""
    rows = []
    gpu = ("nvidia-gpu",)
    for direction in ("up", "down"):
        for size in (8, 4 << 10, 64 << 10, 1 << 20, 16 << 20, 256 << 20):
            for arm, backend, ref in (("tenferro", "tenferro-cuda", None),
                                      ("cudarc-pageable", "cudarc", "tenferro"),
                                      ("cudarc-pinned", "cudarc", "tenferro")):
                rows.append(case(
                    f"transfer_{direction}_f64_{arm}_{size}B", ("#2009",), "transfer",
                    {"bytes": size, "direction": direction}, arm=arm, backend=backend, dtype="f64",
                    reference_for=ref and f"transfer_{direction}_f64_{ref}_{size}B", profiles=gpu,
                    intent=("tenferro-rs #2009: host-device transfer of one f64 buffer (8 B to "
                            "256 MiB), upload_tensor + runtime synchronize / download_tensor, vs "
                            "plain cudarc memcpy from pageable and pinned host memory on the same "
                            "device. Every call includes its own synchronize; the transfer is the "
                            "declared operation. The cudarc arms reuse one preallocated "
                            "destination while the tenferro arms allocate their output, so the "
                            "cudarc rows are an output-reuse lower bound for the transport, not an "
                            "allocation-equivalent comparison.")))
            if direction == "down":
                # Download-only allocation-equivalence arms: tenferro-into reuses
                # one caller-owned Vec, and cudarc-pageable-fresh first-touches a
                # new Vec per call to match download_tensor. Both are references
                # for the existing tenferro download case, so the dashboard
                # compares the fresh-allocation route against reuse and against
                # the allocation-equivalent cudarc arm.
                for arm, backend, ref in (("tenferro-into", "tenferro-cuda", "tenferro"),
                                          ("cudarc-pageable-fresh", "cudarc", "tenferro")):
                    rows.append(case(
                        f"transfer_{direction}_f64_{arm}_{size}B", ("#2009",), "transfer",
                        {"bytes": size, "direction": direction}, arm=arm, backend=backend,
                        dtype="f64",
                        reference_for=ref and f"transfer_{direction}_f64_{ref}_{size}B", profiles=gpu,
                        intent=("tenferro-rs #2009 allocation-equivalence arms for the download "
                                "direction: `tenferro-into` reuses one caller-owned pinned host "
                                "buffer through download_pending (tenferro-gpu v0.8.0's reusable "
                                "download route, replacing download_tensor_into), and "
                                "`cudarc-pageable-fresh` allocates a fresh pageable Vec per "
                                "memcpy_dtoh call. Every call includes its own synchronize; both "
                                "are references for the tenferro download case, which allocates "
                                "its output through download_tensor.")))
    for elements in (0, 16, 512, 32768, 2 << 20):
        for arm, ref in (("alloc-zero-within-callback", None), ("alloc-zero-per-callback", None),
                         ("host-zero-upload", "alloc-zero-per-callback")):
            rows.append(case(
                f"alloc_zero_f64_{arm}_{elements}el", ("#1887",), "alloc_zero", {"elements": elements},
                arm=arm, backend="tenferro-cuda", dtype="f64",
                scope="session_entry_diagnostic" if arm == "alloc-zero-per-callback" else "steady_state",
                reference_for=ref and f"alloc_zero_f64_{ref}_{elements}el", profiles=gpu,
                intent=("tenferro-rs #1887: zero-filled output allocation (0, 16 elements, 4 KiB, "
                        "256 KiB, 16 MiB) many times inside one entered raw scope and once per "
                        "raw-scope entry, vs uploading a host zero buffer. tenferro-gpu v0.8.0 "
                        "zero-fills the raw `alloc_output`, which replaces the removed "
                        "`alloc_zero_output`; the separate `alloc_output + fill_zero_write` arm "
                        "has no equivalent, because a fill-write entry no longer exists and the "
                        "allocation is already zeroed. Each batch ends with one device "
                        "synchronize. Scope and output-retention container preparation are "
                        "outside the shared-scope timer; per-callback arms explicitly include "
                        "raw-scope entry/exit and are session-entry diagnostics, not operation "
                        "comparisons.")))
    for n in (8, 16, 32, 64):
        for arm, ref in (("loop", None), ("batched", "loop")):
            rows.append(case(
                f"small_blocks_gemm_f64_{arm}_n{n}_count256", ("#1885",), "small_blocks",
                {"n": n, "count": 256}, arm=arm, backend="tenferro-cuda", dtype="f64",
                reference_for=ref and f"small_blocks_gemm_f64_{ref}_n{n}_count256", profiles=gpu,
                intent=("tenferro-rs #1885 §3.1/§3.2: 256 independent n x n GEMMs submitted one "
                        "dot_general per block vs one batched dot_general call (the reference); "
                        "the submission cost of many small blocks.")))
    for op in ("qr", "svd"):
        for batch in (16, 256):
            for arm, ref in (("loop", None), ("batched", "loop")):
                rows.append(case(
                    f"batched_{op}_f64_{arm}_n32_b{batch}", ("#1885",), "batched_factorization",
                    {"op": op, "n": 32, "batch": batch}, arm=arm, backend="tenferro-cuda", dtype="f64",
                    reference_for=ref and f"batched_{op}_f64_{ref}_n32_b{batch}", profiles=gpu,
                    intent=("tenferro-rs #1885 §3.3: batch x (32 x 32) QR / SVD as a per-matrix "
                            "loop vs one call on a [n, n, batch] tensor (whose CUDA implementation "
                            "may itself loop with per-block info syncs). Time only; the sync count "
                            "per block has no public counter and is reported as unavailable.")))
    for live in (16, 256, 1024):
        rows.append(case(
            f"qr_live_buffers_f64_n32_live{live}", ("#1885",), "batched_factorization",
            {"op": "qr", "n": 32, "batch": 1, "live_buffers": live}, arm="loop",
            backend="tenferro-cuda", dtype="f64",
            reference_for=None if live == 16 else "qr_live_buffers_f64_n32_live16", profiles=gpu,
            intent=("tenferro-rs #1885 §3.3 addendum: host cost of one 32 x 32 QR while 16 / 256 / "
                    "1024 other device buffers are resident; the 16-buffer case is the reference.")))
    for arm in ("to-contiguous", "copy-into"):
        rows.append(case(
            f"first_call_transpose_{arm}_f64_layouts_r2-12_c5-7", ("#1885",), "first_call_layouts",
            {"max_rows": 12, "cols": [5, 7]}, arm=arm, backend="tenferro-cuda", dtype="f64",
            scope="first_call_diagnostic", profiles=gpu,
            intent=("tenferro-rs #1885 §3.4 addendum: first and second call of a materializing "
                    "transpose (TensorViewCanonicalization::to_contiguous, or copy_into a compact "
                    "destination, of a transposed device view) for 22 distinct [r, c] layouts after "
                    "one warm-up layout, in one cold process. A first-call (NVRTC compile) "
                    "diagnostic, never a steady-state row; the second call is the warm reference.")))
    rows += gpu_cholesky_staging_cases(gpu)
    rows += gpu_dispatch_regression_cases(gpu)
    rows += gpu_latency_cases(gpu)
    rows += gpu_memory_cases(gpu)
    rows += gpu_linalg_driver_cases(gpu)
    rows += gpu_contraction_cases(gpu)
    rows += gpu_borrowed_input_cases(gpu)
    rows += gpu_shape_stream_cases(gpu)
    rows += gpu_matrix_norm_cases(gpu)
    rows += gpu_wide_reduction_cases(gpu)
    rows += gpu_high_rank_permute_cases(gpu)
    rows += gpu_cutensor_workspace_cases(gpu)
    rows += gpu_single_axis_ops_cases(gpu)
    return rows


def gpu_shape_stream_cases(gpu):
    rows = []
    for n in (16, 64):
        for mode in ("fixed-warm", "mixed-warm", "fresh", "capacity-thrash", "equal-shape-strides"):
            for instrument in (False, True):
                suffix = "counters" if instrument else "latency"
                rows.append(case(
                    f"shape_stream_f64_n{n}_{mode}_{suffix}", ("#1873", "#1805"),
                    "shape_stream", {"n": n, "instrument": instrument}, arm=mode,
                    backend="tenferro-cuda", dtype="f64", profiles=gpu,
                    scope="counter_diagnostic" if instrument else "shape_stream_diagnostic",
                    reference_for=None if mode == "fixed-warm" else f"shape_stream_f64_n{n}_fixed-warm_{suffix}",
                    intent=("tenferro-rs #1873 / #1805; benchmark #107: entire ordered batched-contraction shape stream, "
                            "with the CUDA extension-owned caches reset before each sequence; "
                            "fixed/mixed and stride streams explicitly warm their keys, fresh and "
                            "72-key capacity-thrashing streams include planning. Retain every output "
                            "through native synchronization; verify every element outside timing. "
                            "Counter passes have no clocks and observe enqueue/completion/drop "
                            "separately, reporting the runtime's public allocation, launch and "
                            "artifact/module cache counters (tenferro-gpu v0.8.0 removed the "
                            "cuTENSOR plan/workspace counters and their capacity knob). This is "
                            "workflow latency, not steady-state throughput or a "
                            "baseline/candidate regression claim.")))
    return rows


def gpu_borrowed_input_cases(gpu):
    """#1925: a borrowed read view must reuse the buffer's memoized device address."""
    rows = []
    for n in (8, 32):
        for arm, ref in (("owned-input", None), ("view-input", "owned-input")):
            rows.append(case(
                f"borrowed_input_gemm_f64_n{n}_{arm}", ("#1925",), "borrowed_input_gemm",
                {"n": n}, arm=arm, backend="tenferro-cuda", dtype="f64",
                scope="issue_workflow_diagnostic",
                reference_for=ref and f"borrowed_input_gemm_f64_n{n}_{ref}", profiles=gpu,
                intent=("tenferro-rs #1925: one small in-session dot_general_read with a borrowed "
                        "transposed input view against the same contraction with owned inputs "
                        "(the issue measured 36.6 -> 19.7 us at 8x8 with owned operands at "
                        "18.5 us). A borrowed read view must reuse the buffer's memoized device "
                        "address rather than resolving a new one, and must not cost a blocking "
                        "resource round trip per operand. The view is metadata-only and is built "
                        "outside the clock, so a sample is one isolated call.")))
    return rows


# ---------------------------------------------------------------------------
# #2078 / #2079: raw-session entry and eager per-op host cost
# ---------------------------------------------------------------------------

def gpu_latency_cases(gpu):
    """Workloads of #2078 (raw-session entry) and #2079 (decode-sized eager ops)."""
    rows = []
    for arm, ref in (("empty-idle", None),
                     ("empty-behind-queued-gemm", "sync-behind-queued-gemm"),
                     ("sync-behind-queued-gemm", None)):
        rows.append(case(
            f"raw_scope_entry_f64_{arm}", ("#2078",), "raw_scope_entry",
            {"gemm_n": 4096, "queued_gemms": 4}, arm=arm,
            backend="tenferro-cuda", dtype="f64", scope="session_entry_diagnostic",
            reference_for=ref and f"raw_scope_entry_f64_{ref}", profiles=gpu,
            intent=("tenferro-rs #2078: entering a raw CUDA session "
                    "(CudaExecSession::with_raw) with an empty closure, on an idle device and "
                    "behind queued device work (4 x 4096^3 f64 GEMMs enqueued first). The issue "
                    "measures the second empty scope after the GEMMs, which blocks for the whole "
                    "device time; the sync arm is the explicit barrier it is compared with. The idle "
                    "arm runs many scopes in one timed interval; the queued arms hold one scope per "
                    "batch (the retention precondition caps the batch), so their per-op number is that "
                    "call. A raw scope must return in microseconds and leave queued work in flight.")))
    for op, shape in (("add", {"hidden": 1024, "tokens": 8}),
                      ("dot_general", {"in": 1024, "out": 1024, "len": 8})):
        label = f"{shape.get('hidden', shape.get('in'))}x{shape.get('tokens', shape.get('len'))}"
        arms = [("eager-session", "steady_state", None),
                ("eager-per-call", "session_entry_diagnostic", "eager-session"),
                ("eager-session-streaming", "steady_state", "eager-session")]
        # The floor is the elementwise add with its output allocation removed;
        # there is no equivalent preallocated dot_general row in the runner.
        if op == "add":
            arms.append(("launch-only-floor", "steady_state", "eager-session"))
        for arm, scope, ref in arms:
            rows.append(case(
                f"eager_op_f32_{op}_decode_{arm}", ("#2079",), "eager_op",
                dict(shape, op=op), arm=arm, backend="tenferro-cuda", dtype="f32", scope=scope,
                reference_for=ref and f"eager_op_f32_{op}_decode_{ref}", profiles=gpu,
                intent=(f"tenferro-rs #2079 ({label} f32, decode-sized): the host-side cost of one "
                        "eager op on CUDA. `eager-session` times the op in one reused "
                        "with_eager_session with a single device synchronize at the batch edge, "
                        "so the per-op nanoseconds are the host dispatch the issue measured "
                        "(11.5 us per add, 41.3 us per GEMM) plus the amortized wait; "
                        "`eager-per-call` enters a session per operation, the diagnostic that "
                        "separates session entry from dispatch. The GPU work of one decode-shaped "
                        "op is a small fraction of the host cost, so these are latency rows, not "
                        "throughput. "
                        + ("`launch-only-floor` runs the same elementwise kernel through "
                           "`add_read_into` on a reused output, i.e. with the per-op output "
                           "allocation removed: the floor the eager per-op cost is compared "
                           "against. " if op == "add" else "")
                        + ("`eager-session-streaming` drops each result before the next op, the way a "
                           "decode loop consumes intermediates, so the output pool can hand the buffer "
                           "back."))))
    return rows


# ---------------------------------------------------------------------------
# #2080 / #2081 / #2082 / #2083 / #1924: table-sized materialization,
# device memory, per-session vendor handles and vendor churn
# ---------------------------------------------------------------------------

def gpu_memory_cases(gpu):
    """Workloads of #2080 (gather), #2081 (freed memory), #2082 (reshape), #2083, #1924."""
    rows = []
    for vocab in (8192, 65536, 248320):
        for arm, ref, backend in (("eager-gather", None, "tenferro-cuda"),
                                  ("cudarc-row-copies", "eager-gather", "cudarc")):
            rows.append(case(
                f"gather_embedding_f32_vocab{vocab}_{arm}", ("#2080",), "gather_table",
                {"vocab": vocab, "hidden": 1024, "tokens": 8}, arm=arm,
                backend=backend, dtype="f32",
                reference_for=ref and f"gather_embedding_f32_vocab{vocab}_{ref}", profiles=gpu,
                intent=("tenferro-rs #2080: an embedding lookup (8 token ids, hidden=1024, f32) "
                        "from a [vocab, hidden] table, vs the 8 device-to-device row copies the "
                        "same selection needs, into a freshly allocated destination so the two "
                        "arms have the same output policy. The issue measures 0.23 / 1.67 / 6.3 ms at vocab "
                        "8192 / 65536 / 248320, i.e. time proportional to the table because the "
                        "whole table is permuted first; the row-copy arm shows the O(tokens) cost "
                        "the lookup is expected to have.")))
    for arm, ref in (("constant", None), ("op-output", "constant")):
        rows.append(case(
            f"reshape_constant_f32_64M_{arm}", ("#2082",), "reshape_materialize",
            {"elements": 1 << 26, "rows": 1 << 16, "cols": 1 << 10}, arm=arm,
            backend="tenferro-cuda", dtype="f32",
            reference_for=ref and f"reshape_constant_f32_64M_{ref}", profiles=gpu,
            intent=("tenferro-rs #2082: reshape of a 256 MiB f32 device tensor from [2^26] to "
                    "[2^16, 2^10]. The issue measured the reshape of an uploaded constant as a "
                    "cuTENSOR permute copy plus a new 256 MiB buffer (0.5-0.65 ms) while the "
                    "reshape of an op output (e.g. add) was a metadata-only view (0.04 ms); "
                    "`constant` reshapes the uploaded constant and `op-output` reshapes an "
                    "elementwise result, with the op-output arm as the reference the constant "
                    "route has to reach. A compact reshape must be a view, not a device copy.")))
    for arm, ref in (("create-destroy", None), ("reused", "create-destroy")):
        rows.append(case(
            f"vendor_handle_cublas_f64_{arm}", ("#2083",), "vendor_handle",
            {"arm": arm}, arm=arm, backend="tenferro-cuda", dtype="f64",
            scope="session_entry_diagnostic",
            reference_for=ref and f"vendor_handle_cublas_f64_{ref}", profiles=gpu,
            intent=("tenferro-rs #2083: the documented raw-session pattern creates and destroys "
                    "a cuBLAS handle in every session (cublasCreate + cublasDestroy, 0.45 ms and "
                    "10 MiB per session on the issue's card); the reused arm keeps one handle. "
                    "Both arms are per-iteration inside the raw scope. tenferro-gpu v0.8.0 no "
                    "longer lends a runtime-owned cuBLAS handle to a raw scope, so the former "
                    "`runtime-handle` arm has no public equivalent and is not generated.")))
    for cycles in (8, 64):
        rows.append(case(
            f"vendor_churn_f64_cycles{cycles}", ("#1924",), "vendor_churn",
            {"cycles": cycles, "gemm_n": 256}, arm="backend-cycle", backend="tenferro-cuda",
            dtype="f64", scope="state_diagnostic", profiles=gpu,
            intent=("tenferro-rs #1924: creating and dropping a CudaBackend (which dlopens and "
                    "unloads the vendor libraries) N times. The issue measured host RSS growing "
                    "410 -> 3114 MB over 50 cycles, so process RSS is recorded before, per cycle "
                    "and after as the primary observable, with the driver free device bytes kept "
                    "as supplementary. A state diagnostic, not a timing row.")))
    for arm in ("alloc-free", "runtime-recreate", "driver-alloc-after-free"):
        rows.append(case(
            f"pool_retention_f64_{arm}", ("#2081",), "pool_retention",
            {"arm": arm, "gib": 1, "count": 8, "probe_gib": 6}, arm=arm,
            backend="tenferro-cuda", dtype="f64", scope="state_diagnostic", profiles=gpu,
            intent=("tenferro-rs #2081: device memory of dropped CUDA tensors (and of a dropped "
                    "runtime) is never returned to the driver. The issue's sequence: eight 1 GiB "
                    "tensors alive at the high-water mark (one of them downloaded and compared "
                    "with its host payload), then all dropped. The driver free memory is reported "
                    "before, at the high-water mark, after the drops, and after recreating the "
                    "runtime; `driver-alloc-after-free` adds the synchronous 6 GiB driver "
                    "allocation the issue could not serve. State diagnostic: bytes, not "
                    "nanoseconds. A caller must see the memory back or get an Err, never a panic "
                    "with Ok from alloc_output. tenferro-gpu v0.8.0's kernel-catalogue cutover "
                    "removed the explicit `CudaRuntime::trim_memory`, so the former "
                    "`trim-after-drop` arm (an explicit trim between the drops and the reading, "
                    "without recreating the runtime) has no public equivalent and is not "
                    "generated.")))
    return rows


# ---------------------------------------------------------------------------
# #1839 / #1846 / #1849 / #1852 / #1923: CUDA linalg driver and batch knees
# ---------------------------------------------------------------------------

def gpu_linalg_driver_cases(gpu):
    """Workloads of the cuSOLVER driver-selection issues."""
    rows = []
    for n in (64, 256, 1024):
        for driver in ("auto", "jacobi", "qr-based", "polar"):
            rows.append(case(
                f"svd_driver_c64_n{n}_{driver}", ("#1839", "#1849", "#1720"), "svd_driver",
                {"n": n, "driver": driver}, arm=driver, backend="tenferro-cuda", dtype="c64",
                reference_for=None if driver == "auto" else f"svd_driver_c64_n{n}_auto",
                profiles=gpu,
                intent=("tenferro-rs #1839 / #1849: full SVD of a complex f64 matrix with an "
                        "explicit public driver on a DMRG-like c64 input. `auto` is the backend "
                        "policy; the issue compared the Jacobi driver (`jacobi`, at both "
                        "dimensions <= 1024) with the QR-based driver (`qr-based`), and `polar` "
                        "is the polar-decomposition driver added in #1849 (explicit-only).")))
    for dtype in ("f64", "c64"):
        for n in (16, 32, 128):
            for driver in ("auto", "divide-and-conquer", "jacobi"):
                rows.append(case(
                    f"eigh_batched_{dtype}_n{n}_{driver}", ("#1846", "#1852", "#1923"),
                    "eigh_driver", {"n": n, "batch": 64, "driver": driver}, arm=driver,
                    backend="tenferro-cuda", dtype=dtype,
                    reference_for=None if driver == "auto" else f"eigh_batched_{dtype}_n{n}_auto",
                    profiles=gpu,
                    intent=("tenferro-rs #1846 / #1852 / #1923: batched Hermitian "
                            "eigendecomposition of 64 n x n items with an explicit public driver. "
                            "Auto selects the batched divide-and-conquer path (about 100x to 280x "
                            "faster than the previous per-matrix loop on the issue's card); "
                            "`divide-and-conquer` and `jacobi` are the explicit drivers, and "
                            "#1852 records the Jacobi n <= 32 knee, so n=32 is the row that "
                            "matters and n=16 / n=128 bracket it. #1923 is the c64 coverage.")))
    return rows


# ---------------------------------------------------------------------------
# #1898 / #1873 / #1805 / #1949: contraction shape and plan/route lifetime
# ---------------------------------------------------------------------------

def gpu_contraction_cases(gpu):
    """Workloads of the degenerate-contraction and route-lifetime issues."""
    rows = []
    for arm, ref in (("dot-general", None), ("multiply", "dot-general")):
        rows.append(case(
            f"hadamard_f32_1024x1024_{arm}", ("#1898",), "hadamard_dot_general",
            {"rows": 1024, "cols": 1024}, arm=arm, backend="tenferro-cuda", dtype="f32",
            reference_for=ref and f"hadamard_f32_1024x1024_{ref}", profiles=gpu,
            intent=("tenferro-rs #1898: a pure Hadamard product routed through dot_general "
                    "(every axis is a batch axis) vs the elementwise multiply. On the CPU backend "
                    "the former degenerated to one 1x1x1 GEMM per element (23x); the CUDA arm checks "
                    "whether the same shape routing holds on the device.")))
    for arm, ref, distinct in (("distinct-plans", None, 72),
                               ("repeated-plan", "distinct-plans", 72),
                               ("below-capacity-varying-workspace", "repeated-plan", 48)):
        rows.append(case(
            f"contraction_plan_churn_f64_{arm}", ("#1873", "#1805"), "contraction_plan_churn",
            {"distinct": distinct, "n": 64}, arm=arm, backend="tenferro-cuda", dtype="f64",
            scope="issue_workflow_diagnostic",
            reference_for=ref and f"contraction_plan_churn_f64_{ref}", profiles=gpu,
            intent=("tenferro-rs #1873 / #1805: a cuTENSOR per-plan workspace can evict the "
                    "contraction-plan cache, and raw-session resources are dropped when a plan is "
                    "evicted. `distinct-plans` fills the cache with 72 distinct small shapes and "
                    "then re-runs the first (more than the backend's 64-plan capacity, so the "
                    "churn really evicts); `repeated-plan` runs the same number of contractions of "
                    "one shape. The timed operation is the re-run alone, with the churn as its "
                    "untimed precondition. A re-run after churn must not cost more than the "
                    "repeated shape. A cache miss reconstructs the contraction plan and its "
                    "workspace inside the call, and the precondition cannot be batched, so this "
                    "is one isolated call per sample: a cache-miss diagnostic, not a steady-state "
                    "operation row. `below-capacity-varying-workspace` is the detector for the "
                    "fix: 48 distinct shapes (below the 64-plan capacity) with varying workspace "
                    "sizes must not evict a plan, so its re-run must not cost more than the "
                    "repeated shape.")))
    for arm, ref in (("owned-dst", None), ("borrowed-dst", "owned-dst")):
        rows.append(case(
            f"dot_general_destination_f64_{arm}", ("#1949",), "owned_destination",
            {"n": 512}, arm=arm, backend="tenferro-cuda", dtype="f64",
            scope="issue_workflow_diagnostic",
            reference_for=ref and f"dot_general_destination_f64_{ref}", profiles=gpu,
            intent=("tenferro-rs #1949: the owned-destination memo fast path for raw CUDA vendor "
                    "calls, where a vendor write to a memoized address can overtake a queued "
                    "CubeCL read (the skipped get_resource round trip is what flushes). "
                    "Both arms write one caller-provided destination that is reused by every "
                    "call: `owned-dst` through the owned-tensor write route the memo covers, "
                    "`borrowed-dst` through the borrowed-view route, which keeps the resource "
                    "round trip. The fix must not add a blocking round trip, so the owned arm "
                    "must stay at or below the borrowed one. The destination handle is built per "
                    "call and the precondition cannot be batched, so this is one isolated call "
                    "per sample: a route-lifetime diagnostic, not a steady-state operation row, "
                    "and it reports the destination contents it actually wrote.")))
    return rows


# ---------------------------------------------------------------------------
# cpu/einsum instances (#1865, #1863)
# ---------------------------------------------------------------------------

LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def omeinsum_binary(rank_a, rank_b, contracted, batch):
    """Index layout of omeinsum-rs benches/support/binary.rs (all extents 2)."""
    left = rank_a - contracted - batch
    right = rank_b - contracted - batch
    it = iter(LETTERS)
    lft = [next(it) for _ in range(left)]
    con = [next(it) for _ in range(contracted)]
    rgt = [next(it) for _ in range(right)]
    bat = [next(it) for _ in range(batch)]
    a, b, c = lft + con + bat, con + rgt + bat, lft + rgt + bat
    return "".join(a) + "," + "".join(b) + "->" + "".join(c), [[2] * len(a), [2] * len(b)]


def einsum_instance(name, fmt, shapes, intent):
    inputs, output = fmt.split("->")
    labels = inputs.split(",")
    extents = {}
    for operand, shape in zip(labels, shapes):
        for label, extent in zip(operand, shape):
            extents[label] = extent
    size = math.prod(extents[ch] for ch in output) if output else 1
    flops = math.prod(extents.values())
    path = {"path": [[0, 1]], "log2_size": round(math.log2(size), 4),
            "log10_flops": round(math.log10(2 * flops), 4)}
    return {
        "name": name,
        "format_string": fmt,
        "shapes": shapes,
        "dtype": "float64",
        "num_tensors": 2,
        "paths": {"opt_size": path, "opt_flops": dict(path)},
        "format_string_colmajor": ",".join(op[::-1] for op in labels) + "->" + output[::-1],
        "shapes_colmajor": [list(reversed(s)) for s in shapes],
        "format_string_rowmajor": fmt,
        "intent": intent,
    }


def einsum_instances():
    out = {}
    for name, ra, rb, con, bat in (("matmul_10x10", 10, 10, 5, 0),
                                   ("batched_matmul_8x8_batch_4", 8, 8, 4, 4),
                                   ("high_d_12x12_contract_4_batch_4", 12, 12, 4, 4)):
        fmt, shapes = omeinsum_binary(ra, rb, con, bat)
        out[f"bin_omeinsum_{name}"] = einsum_instance(
            f"bin_omeinsum_{name}", fmt, shapes,
            f"tenferro-rs #1865: omeinsum-rs binary scenario {name} (rank {ra} x rank {rb}, "
            f"{con} contracted and {bat} batch modes, every extent 2), originally f32; this suite "
            "is f64. Small, batched, materialization-heavy contraction; PyTorch is the reference.")
    out["bin_permuted_r4_abcd_dbef_acef_d32"] = einsum_instance(
        "bin_permuted_r4_abcd_dbef_acef_d32", "abcd,dbef->acef", [[32] * 4, [32] * 4],
        "tenferro-rs #1863: representative standard contraction (permuted rank-4 abcd,dbef->acef "
        "at extent 32, 2 GFLOP) for the t1 vs t4/t8 thread-scaling question; the reference is the "
        "same row at 1 thread (run_all.sh 1 / 4, optionally 8).")
    return out


def render(cases, *, suite_id=SUITE_ID, manifest_version=MANIFEST_VERSION,
           source="data/instances/perf_issues.json", device="cpu"):
    full = [c["id"] for c in cases]
    quick = [c["id"] for c in cases if c["measurement_scope"] not in DIAGNOSTIC_SCOPES]
    if device == "gpu":
        # Preserve the existing quick allocation controls while correcting their
        # timing classification. This does not move IDs between quick/full.
        quick += [c["id"] for c in cases if c["kind"] == "alloc_zero"
                  and c["arm"] == "alloc-zero-per-callback"]
        quick += [c["id"] for c in cases if c["kind"] == "shape_stream"
                  and not c["params"]["instrument"]
                  and c["arm"] in ("fixed-warm", "mixed-warm", "fresh")]
        quick_set = set(quick)
        quick = [c["id"] for c in cases if c["id"] in quick_set]
    header = "# Generated by scripts/generate_perf_issue_cases.py; do not edit.\n"
    instances = json.dumps(cases, indent=1, ensure_ascii=False) + "\n"
    manifest = header + (
        "# quick: steady-state operation rows and their reference arms; full adds the\n"
        "# explicitly labelled diagnostics (per-call session entry, eager AD workflows,\n"
        "# counter runs). Bump MANIFEST_VERSION in the generator on any change.\n"
        + ("# GPU quick also includes fixed/mixed/fresh sequence and allocation-entry controls.\n"
           if device == "gpu" else "")
    ) + yaml.safe_dump({
        "manifest_version": manifest_version, "suite_id": suite_id,
        "source": source,
        "generated_by": "scripts/generate_perf_issue_cases.py",
        "coverage": {"quick": quick, "full": full},
    }, sort_keys=False, width=100)
    issues = sorted({i for c in cases for i in c["issues"]}, key=lambda s: int(s[1:]))
    suite = header + yaml.safe_dump({
        "schema_version": 1,
        "suite_id": suite_id,
        "title": f"Workloads of open and resolved tenferro-rs performance issues ({device.upper()})",
        "description": (
            "One case family per open or resolved tenferro-rs performance issue ("
            + ", ".join(issues)
            + "), each with its reference arm(s); the issue numbers are recorded per case in "
            + source + ". Workloads are added when an issue is opened; "
            "perf-fix PRs report numbers from these cases. Steady-state rows and labelled "
            "diagnostics are reported separately."
            + (" #1865 and #1863 live in cpu/einsum." if device == "cpu" else
               " Timed batches end with a device synchronize, never a result download, except "
               "where the download is the declared operation (#2009).")),
        "defaults": {
            "regime": "latency",
            "device": {"kind": "cpu" if device == "cpu" else "cuda", "ordinal": 0},
            "run": {"warmups": 3, "runs": 15 if device == "cpu" else 7, "min_runtime_ms": 2,
                    "timing_scope": "steady_state_host_api" if device == "cpu"
                    else "steady_state_host_api_plus_device_sync"},
            "effort": {"scan": {"warmups": 1, "runs": 3}},
            "verify": {"reference": "independent f64 scalar references, residuals and analytic gradients",
                       "rtol": 1.0e-4, "atol": 0},
        },
        "backends": sorted({c["backend"] for c in cases}),
        "problems": {"source": source, "include": full},
    }, sort_keys=False, width=100)
    return instances, manifest, suite


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if checked-in files are stale")
    args = parser.parse_args()
    instances, manifest, suite = render(generate_cases())
    files = [(INSTANCES, instances), (MANIFEST, manifest), (SUITE, suite)]
    gpu = render(generate_gpu_cases(), suite_id=GPU_SUITE_ID, manifest_version=GPU_MANIFEST_VERSION,
                 source="data/instances/gpu_perf_issues.json", device="gpu")
    files += list(zip((GPU_INSTANCES, GPU_MANIFEST, GPU_SUITE), gpu))
    for name, inst in einsum_instances().items():
        files.append((ROOT / f"data/instances/{name}.json", json.dumps(inst, indent=2) + "\n"))
    if args.check:
        stale = [p for p, text in files if not p.exists() or p.read_text() != text]
        for path in stale:
            print(f"stale: {path.relative_to(ROOT)}", file=sys.stderr)
        return 1 if stale else 0
    for path, text in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
