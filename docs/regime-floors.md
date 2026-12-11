# Regime Floors: What May Be Called `throughput`

A case's **regime** is its workload class: `throughput` (compute- or
bandwidth-bound) or `latency` (dominated by per-call launch, dispatch and
synchronization). The dashboard publishes one page per regime and never mixes
them, so the regime decides which page a case's bars appear on.

Two rules keep that page honest. Both are enforced at load time, in
`scripts/regime_policy.py`, by `scripts/generate_dashboard.py` and by
`scripts/validate_benchmark_suite.py`; both fail closed.

## 1. No implicit regime

A case's regime comes from its own `regime` or from its suite's
`defaults.regime`. There is **no fallback**. Before this rule the dashboard
defaulted an undeclared case to `throughput`, so every undeclared suite (13 GPU
suites, including `gpu/linalg_jvp_vjp` at n=256) published its cases as
throughput — including cases that measure per-call framework overhead.

Where a case lives:

| declaration | where |
|---|---|
| inline problems (`benchmarks/gpu/*.yaml`) | `regime:` on the problem |
| catalogue suites (`problems: {source, include}`) | `regime:` on the instance record in `data/instances/*.json` |
| suite-wide | `defaults.regime` in the suite YAML |

Declaring a case `latency` is not a demotion of its numbers: it moves the row to
the page that describes what it measures.

## 2. A throughput case must be large enough to be one

The case's **declared working set**, in scalar elements, must reach its family
floor. The working set is derived from the declaration (`n` for a 1-D
elementwise case, `prod(shape)` for an instance record, `m*n` for a matmul,
`batch*m*n` for a batched matmul, `nnz` for a sparse case, an explicit
`size_elements` where the shape lives outside the declaration). A case that
declares `throughput` below its floor is a load error:

```
gpu/dense_throughput: case 'elementwise_chain_f64_1k_throughput' declares
`throughput` at 1,024 elements, below the elementwise floor of 262,144 elements.
At this size the measurement is per-call framework overhead: declare the case
`latency` (see docs/regime-floors.md).
```

### How a floor is derived

A throughput case must be on the linear part of its cost curve: doubling the
work has to move the measured time. Fitting the published medians of one family
to `t = F + c·n` (F = per-call fixed cost, c = marginal cost per element), the
time gained by doubling `n` is `c·n`, and the case stops being a constant when
that is at least 10% of its own time:

```
c·n ≥ 0.1·(F + c·n)   ⇔   n ≥ F / (9c)
```

The evidence column below names the size pair that fixes `F` and `c` for each
family. Where only one size was ever published, the floor sits at that size and
is marked **provisional** — conservative, not measured.

### The table

| family | floor (elements) | provisional | evidence |
|---|---|---|---|
| `dense` | 65,536 | no | `dense_svd_f64_256` is 65,536 elements and takes 12.0 ms, ~900× the 13 µs dispatch scale, so a 256² factorisation is compute; `dense_batched_matmul_f64_b16_32` is 16,384 elements and takes 13 µs, so it is overhead. |
| `einsum` | 1,048,576 | yes | the only published einsum case is a 3072³ binary contraction (9.4e6 elements, 3.17 ms). |
| `elementwise` | 262,144 | yes | the two `elementwise_chain` points fit `t = 69.6 µs + 27.9 ps·n` (1k = 69.6 µs, 1M = 99.6 µs in deferred-batch mode): 1000× the elements buys 1.43× the time, and the 10% doubling criterion is met only above `n ≈ 2.8e5`. 2^18 sits just under it (the gain there is ~9.8%) and is kept because it is the size the published `reuse_contraction` cases are measured at — moving those is a separate decision, hence *provisional*. At 1M the fixed share is still ~70%: the floor is a minimum, not a promise of purity. |
| `fft` | 1,048,576 | yes | only the 1M point is published (0.063–0.135 ms); the 1k point was never measured. |
| `linalg` | 65,536 | yes | the same backend and dtype — `tenferro-cuda-direct` f64 cholesky at 32² (1,024 elements, 77.7 µs) and 512² (262,144 elements, 419.4 µs) — fits ≈1.31 ns/element plus a **≈76 µs fixed term**, i.e. 18% of the 512² call is still fixed (an earlier version of this row compared a PyTorch f32 32² point with a JAX f64 512² one, which is not a cost curve). 2^16 keeps every 512² case and excludes the 32²/64×32 catalogue entries; the floor is *provisional* because two sizes are all the evidence there is. |
| `linalg_ad` | 1,048,576 | yes | QR JVP costs 0.68 ms per call at n=4 (16 elements) and 2.87 ms at n=256 (65,536), both single-call `tenferro-cuda-trace`: 4,096× the elements buys 4.2× the time, and a two-point fit puts ≈24% of the 65,536-element call in a fixed term — the AD wrapper, not the 256² factorisation it wraps (tens of µs). (The `linalg_ad_throughput` suite reports 1.43 ms for the same n=256 case in deferred-batch mode; that is a different timing contract. The 0.37 ms quoted earlier here was the JAX arm.) The matrix now declares n=4096 rows (16,777,216 elements, 16× the floor) in `gpu/linalg_jvp_vjp` (all ten operations) and `gpu/linalg_ad_throughput` (the QR JVP; its VJP would be a K=1 deferred row and lives in `gpu/linalg_jvp_vjp` instead), and the first of those rows were measured on the A100 on 2026-11-12 (run `43215416006`, tenferro-rs `9a850b06`): 4096 QR JVP is 143.9 ms (trace) / 191.9 ms (eager) against 85.2 ms (PyTorch) and 84.6 ms (JAX), LU JVP 224.4 / 265.7 against 90.1 / 48.2, and solve JVP 42.8 / 43.7 against 22.0 / 21.6. Every measured row is hundreds to thousands of times the 0.1 ms per-call floor, so those rows are measured work rather than dispatch. The 4096 SVD and Eigh rows are recorded as `unsupported`: their cuSOLVER workspace (411 MB and 541 MB) exceeds the CUDA runtime's pending-resource budget, so this runtime cannot run them at that size. The floor value is unchanged: the crossing between 65,536 and 1,048,576 elements is still **extrapolated from the two smaller sizes**, and 2^20 remains a conservative bound rather than a measured crossing. |
| `permutation` | 1,048,576 | no | every published pattern is 3.9e8–5.4e8 elements (5.0–8.4 ms). |
| `sampled_einsum` | 1,048,576 | yes | the only declared workload is `n30m14` (tenferro-rs#2675): its plan holds **2^31 live elements** at 10 bitstrings (16 GiB in c64) and **3.2e9** at 100 and 1000 (24 GiB), and one 100-bitstring execution took ~420 s at 16 threads on the host (`cpu/sampled_einsum`, tenferro-rs#2850) — six orders of magnitude above the 0.1 ms dispatch scale. The floor is the `einsum` family's 2^20 and stays *provisional* because **no sampled-einsum row has been measured on a device yet** (`gpu/sampled_einsum` declares its rows and records none). |
| `sparse` | 1,048,576 (nnz) | yes | spmv at 6.7e7 nnz takes 2.26 ms and spmm at 4.2e6 nnz takes 16.3 ms; the floor is a factor of 4 below the smallest published case, which is why it is marked *provisional*. |
| `tensornetwork` | 1,048,576 | yes | the single case is a whole-network contraction at 78 ms. The fixture is an external submodule, so its element count is not derivable; the case declares `floor_exempt` with the reason instead of inventing a size. |

`perf_issues` is a diagnostic catalogue with `defaults.regime: latency`, and the
latest published summary contains no throughput case. Its *catalogue* is not
that clean: `data/instances/gpu_perf_issues.json` declares six cholesky controls
as `throughput` at 262,144 elements (family `linalg`), so any of them that is
collected is judged by the `linalg` floor, not by the suite default. The suite's
no-throughput-case notice describes the published summary, not the catalogue.

### What the floors moved

The cases below keep their ids, their numbers and their bars; only their page
changed. (One later change did remove cases: `gpu/linalg_jvp_vjp` dropped its
n=512 rows when the AD matrix became n=256/4096 — see the last two rows, whose
ids are current, and read the `{256,512}` row as history.)

| suite | case | elements | was | now |
|---|---|---|---|---|
| `gpu/linalg_jvp_vjp` | 10 × `linalg_ad_large_grad_sum_*_{jvp,vjp}_f64_{256,512}` | 65,536 / 262,144 | throughput (undeclared) | latency |
| `gpu/linalg_jvp_vjp` | 10 × `linalg_ad_large_grad_sum_*_{jvp,vjp}_f64_4096` | 16,777,216 | latency (suite default) | throughput |
| `gpu/linalg_ad_throughput` | `linalg_ad_large_grad_sum_qr_jvp_f64_256`, `..._qr_vjp_f64_256` | 65,536 | throughput | latency |
| `gpu/linalg_ad_throughput` | `linalg_ad_large_grad_sum_qr_jvp_f64_4096` | 16,777,216 | latency (suite default) | throughput |
| `gpu/dense_throughput` | `dense_batched_matmul_f64_b16_32_throughput` | 16,384 | throughput | latency |
| `gpu/dense_throughput` | `elementwise_chain_f64_1k_throughput` | 1,024 | throughput | latency |
| `gpu/reuse_contraction` | 12 × `dot_general_*_s256`, `einsum_plan_*_s256` | ≤ 65,536 | throughput | latency |
| `gpu/structural` | `embed_diag_default_f64_n1024` | 1,024 | throughput | latency |
| `gpu/*` catalogue | 439 records at 1,024–131,072 elements | below floor | inherited suite default | `latency` on the record |

`gpu/linalg_ad_throughput` keeps its suite id and its deferred-batch timing mode
(`defaults.measure: deferred_batch`) for trend continuity: the suite id names the
collection, `regime` names the workload class, and the AD runner selects its
route from `measure` (falling back to `regime` for suites that do not declare
one). Its two n=256 cases are latency rows and its n=4096 JVP case is a
throughput row, and the page shows the two in separate sections.

## Timing mode is not regime

| field | meaning | who reads it |
|---|---|---|
| `regime` | workload class → page | dashboard, validator |
| `measure` | timing route: `deferred_batch` (one retirement per K calls) or `per_call` | the AD runner |

A case can be `latency` and `deferred_batch`: that is exactly what the two
n=256 `gpu/linalg_ad_throughput` cases are, and the suite page labels the
amortization in the latency section. The same suite's n=4096 JVP case is
`throughput` and `deferred_batch`.

## Adding a case

1. Declare `regime` (on the problem or the instance record) or rely on an
   explicit `defaults.regime` in the suite. Never leave it out.
2. If it is `throughput`, check its working set against the table. Below the
   floor, declare it `latency` — or, if you believe the floor is wrong, change
   the floor *with* evidence in the same pull request.
3. `uv run python scripts/validate_benchmark_suite.py benchmarks/gpu/<suite>.yaml`
   fails on both mistakes.
4. If the suite is generated (`benchmarks/gpu/linalg_jvp_vjp.yaml`,
   `benchmarks/gpu/linalg_ad_latency.yaml`), change its generator, not the YAML:
   `run_gpu_linalg_jvp_vjp.sh` rewrites both from their seeds before every
   collection, so a hand edit is lost and a generator that declares nothing stops
   the run at load time. Those generators declare each case through
   `regime_policy.regime_for_case()`, which derives the regime from the case's
   size and its family floor; a size change then moves the case across the floor
   without a second edit.

## Out of scope: the CPU catalogues

The rule is enforced for `gpu/` suites. The CPU catalogues still mix size
classes (their `throughput` default is marked provisional in each YAML) and
their floors are a follow-up: enforcing today's table on them would move several
hundred cases, which is a separate decision about what the CPU pages are for.
The CPU throughput banner therefore states the size range it actually holds,
how many of those cases sit below their (provisional) family floor and how many
carry no floor at all, and it claims "each at or above its family floor" only
when every row supports it. All three counts are derived from the rows the page
actually renders, so the sentence cannot claim more than the table shows.

## A measured case that no manifest declares

A summary can contain a case the suite YAML does not declare — a stale report, a
renamed case, or a suite id that drifted. Three rules apply, and none of them is
"assume it is throughput":

- **It keeps the placement its suite declares**, because that placement is a
  property of the report, not of the declaration we failed to find. The CPU
  catalogues are where this matters: 2,151 of their 2,322 published throughput
  cases have no matching manifest id (the report names drifted from the
  catalogue), and moving them to the latency page would change what those pages
  publish. That move is part of the CPU-catalogue decision, not of this rule.
- **No family floor applies to it**, and the suite page names it. The
  throughput banner counts those rows and claims "each at or above its family
  floor" only when every row supports it.
- **A policed (`gpu/`) suite is stricter**: a measured case with no manifest
  entry is an error at load, because every measured case there is expected to be
  declared.

The suite-id mismatch fallback is narrower than it looks: it only applies to a
report whose *suite id* has no manifest at all (`result/zen5-cpu/cpu/linalg_jvp_vjp`
is a `cpu/einsum` run). When the suite has a manifest, a case missing from it is
not an invitation to borrow another suite's declaration and floor — a CPU
declaration checked against nothing would otherwise clear a GPU floor.
