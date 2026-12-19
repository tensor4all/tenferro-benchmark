# Which CPU suites measure an eager arm

The CPU dashboard draws a `tenferro-rs eager mode` bar beside the trace and reference bars for
every case it finds. Where the eager bar is absent, that is a property of the **measurement**, not
of the rendering: no eager row was recorded. This page is the one place that says, per suite, why.
A case whose eager arm is missing here is not a lost measurement and does not need chasing.

Evidence for every row is one of three things: the suite declaration in `benchmarks/cpu/<suite>.yaml`,
the registration in `src/bin/publication_gate.rs` / `src/bin/benchmark_cpu_public_api.rs`, or the
backend set of a committed `result/<profile>/cpu/<suite>.summary.json`.

## Matrix

| suite (page) | declared backends (`*.yaml`) | eager rows in the committed summaries | eager status |
|---|---|---|---|
| `cpu/einsum` | `tenferro-trace, tenferro-eager, pytorch-cpu, jax-cpu, omeinsum-jl` | zen5 144 / amd 96 / mac 96 (every case) | **measured** |
| `cpu/cpu_ops` | `tenferro-eager, tenferro-trace, pytorch-cpu, jax-cpu` | zen5 897 / amd 248 / mac 248 — all three carry both arms on every case (28/28); zen5 has three thread rows (1/4/8T), amd and mac two (1/4T) | **measured** |
| `cpu/linalg_jvp_vjp` (derived from the CPU-ops CSV) | — (not a suite file; `render_run.py` selects the `_jvp`/`_vjp` rows) | zen5 **240** eager / 240 trace; amd and mac **100 / 100** (all ten cases on both arms) | **measured** on all three profiles |
| `cpu/public_api` | `tenferro-direct, tenferro-eager, tenferro-trace, pytorch-cpu, jax-cpu, julia-base, strided-jl` | zen5 78 / amd 78 / mac 78; 22 cases have both arms, **96 have trace only** | **partial by design** |
| `cpu/permutation` | `tenferro-rs, hptt, strided-rs, julia-base, strided-jl, memcpy` | 0 (no `tenferro-eager`/`-trace` arm exists) | **not applicable**: the axis is different arms |
| `cpu/fft` | `tenferro-fft-immediate, tenferro-fft-executor-cached, pytorch-cpu` | 0 | **not applicable** |
| `cpu/session_matrix` | `tenferro-blas-shared-session, tenferro-faer-shared-session, pytorch-python-loop` | 0 | **not applicable** |
| `cpu/small_work`, `cpu/overhead_smoke` | `tenferro-rs` | 0 | **not applicable** |
| `cpu/perf_issues` | per-case references (`benchmarks/cpu/perf_issues.yaml`) | 0 | **not applicable** |
| `cpu/libtorch_reference` (ad-hoc, not a target profile) | `tenferro-rs, libtorch-cpp` | 0 (never ingested) | **not applicable**: same-host ratio against one C++ ATen reference |
| `cpu/latency` (evo2 maintained, first recording pending) | `tenferro-rs, libtorch-cpp` | 0 (first recording is a separate records PR) | **not applicable**: four fixed `exp` arms at 1T/8T against the LibTorch C++ CPU reference |

The eager/trace axis exists only in `cpu/einsum`, `cpu/cpu_ops` (+ its derived `linalg_jvp_vjp`
page) and `cpu/public_api`. In the other suites the "missing eager bar" is not a missing arm: those
suite pages measure other arms (`tenferro-rs`, `tenferro-fft-*`, `*-shared-session`, or a per-case
reference), and the dashboard's default eager+trace rule does not describe them.

## Why `linalg_jvp_vjp` gained an eager arm

`src/bin/publication_gate.rs` registered the AD cases only through
`push_linalg_jvp_vjp_trace_benches`. That was a **registration gap, not a capability gap**: every op
the ten cases differentiate (`svd`, `qr`, `eigh`, `lu`, `solve`) has an eager entry point in
`tenferro-linalg` (`EagerSessionLinalgExt`), the derivatives come from `EagerRuntime::jvp` / `vjp`,
and `tenferro-linalg`'s own integration tests assert gradients on that surface. Since
tenferro-benchmark #307 the same ten case ids are also registered on the eager arm
(`push_linalg_jvp_vjp_eager_benches`, called from the eager drivers `run_small_latency` and
`run_large_throughput`, the latter on the `large_linalg_jvp_vjp_sizes` grid the trace arm uses), so
both arms of `cpu/linalg_jvp_vjp` come from the same CPU-ops CSV rows.
Sharing the ids matters: `render_run.py` derives that page from the rows named `_jvp`/`_vjp`, so a
renamed eager case would add no arm.

Since tenferro-rs 0.12 the borrowed `EagerSession` carries `jvp` and `vjp` itself, so an eager AD
row is timed like a backward row (`measure_eager`): one borrowed session is entered outside the
clock and encloses every sample, fixtures are restored per sample outside the clock, and one sample
is **one** forward pass plus one `jvp`/`vjp` call that returns `(output, derivative)` together. This
is the eager counterpart of the trace arm's forward-and-derivative program run. Fixtures and tensor
wrapping stay outside the clock, as for every other suite.

The first 0.12 harness (`03f0f80`, collected in the 2026-11-24 zen5-cpu runs) computed the
derivative in one session and then recomputed the output in a second one, so its eager JVP/VJP
cells timed two forward passes; the 256x256 4T `grad_sum_svd_s_vjp` and `grad_sum_eigh_vjp` cells
read as a ~1.95x slowdown that a single-pass re-measurement does not reproduce (tenferro-benchmark
#517). Through `benchmarks/cell-corrections.yaml`, `grad_sum_svd_s_vjp` is withdrawn (not
distinguishable from the 2026-11-12 cell) and `grad_sum_eigh_vjp` prints its single-pass
re-measurement. The other eager JVP/VJP cells of those runs carry the same second forward.
They are historical: the maintained `evo2-zen5-16c` baseline recorded on 2026-12-12 at pin
`d87a554b` re-collected all 240 `cpu/linalg_jvp_vjp` cells (10 cases x 8 sizes x 1/4/8T)
with the corrected `eager_session_policy`, and `#612` pinned that one-forward harness across
the full 80-cell registration grid; read the maintained evo2 page instead of those old
zen5-cpu eager JVP/VJP rows.

The eager call also carries the AD preparation it performs itself (the eager VJP caches its prepared
derivative, the eager JVP re-prepares per call), because the public eager API exposes no separate
prepare step to move outside the clock; the trace arm compiles and prepares outside it. Read the
eager number as what a program pays per `jvp`/`vjp` call, not as a prepared-program steady state.
`scripts/format_linalg_ad_results.py` states both facts beside the table and heads the eager column
`tenferro-rs eager per call, incl. AD prepare (ms)`, so the two columns are not read as the same
measurement; `scripts/ci/tests/test_linalg_ad_backends.py` keeps that note and that heading.
The raw sample record says it too: an eager AD row writes
`eager_session_policy: borrowed_session_outside_timing_one_forward_and_derivative_with_eager_ad_prepare`
(`forward_and_derivative_inside_timing_with_eager_ad_prepare` before #517), where a primal
row writes `borrowed_session_outside_timing_for_primal`. The row is therefore self-describing
rather than setup-inclusive by accident (`src/bin/publication_gate.rs`).

The amd-cpu and mac-cpu summaries carry all ten eager JVP/VJP cases (100 rows each), and the
zen5-cpu collection of 2026-11-12 at tenferro-rs `9a850b06` (v0.10.0-22) fills the column there too:
240 eager / 240 trace rows, all ten cases on both arms, so the eager bar is on every case of all
three published pages. Before that collection the zen5 summary held the trace arm only, because it
predated #311; nothing was dropped, the arm had never been measured.

The `_backward` cases (`grad_sum_matmul_backward`, `grad_sum_*_backward`) are the eager arm's
reverse-mode counterpart. Since #471 they are timed like the primal rows: inside the borrowed
session the closure runs the forward pass and then `session.backward(&loss)`
(`EagerSession::backward`, tenferro-rs 0.12). Before timing, one pass on a fresh fixture must reproduce scalar
reference gradients (`check_sum_*_grads` in `src/bin/publication_gate.rs`), otherwise the row is
`error: gradient mismatch`; accumulated gradients are cleared after every sample, outside timing,
and the row writes `borrowed_session_outside_timing_grads_cleared_outside_timing`. A backward
sample holds one operation, not a calibrated batch: the reverse pass scans every live
gradient slot of the shared runtime, so N retained fixtures would add O(N) work to each call
(2x2 `grad_sum_matmul`: ~87 us/op at N = 128 against ~37 us/op at N = 1). Runs recorded
before #471 (including the zen5-cpu collection of 2026-11-12) still show
`unsupported: eager backward has no borrowed-session API` for these cases until they are
re-collected.

## Why `public_api` has eager for 22 cases and direct for the rest

`src/bin/benchmark_cpu_public_api.rs` has separate execution filters. The direct/API-time route
labels its rows `tenferro-direct`, except `lstsq` and `svd_full`, which are labelled
`tenferro-eager` (lines ~1022 and ~1044). The eager filter registers a small set of ops
(`erf`, `gelu`, `gelu_tanh`, `householder_qr`, `layer_norm`, `log_softmax`, `lstsq`,
`masked_log_softmax_axis1`, `masked_softmax`, `rank_revealing_qr`, `rank_revealing_qr_deficient`,
`reduce_mean`, ...). The other 96 ops (views, `abs`, `add`, `batched_*`, `cast_*`, ...) have only
a direct/API-time route, so their eager bar cannot exist.

## Rule for the reader and for the dashboard

1. An absent eager bar means "this suite or case declares no eager arm". It never means "the run
   dropped a measurement" — a dropped measurement is a defect and would be visible as a row with a
   `status` other than `ok`, not as a missing backend.
2. When eager *is* declared and a case still lacks it, that is a bug: report it against the suite,
   not against the page.
3. `scripts/format_linalg_ad_results.py` keeps every backend it is given (declared order first, then
   any other), so a future eager measurement for JVP/VJP renders instead of being silently dropped.
   That behaviour is covered by `scripts/ci/tests/test_linalg_ad_backends.py`.
