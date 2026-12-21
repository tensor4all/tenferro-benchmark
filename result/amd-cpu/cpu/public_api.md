# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261221_184931/run.yaml`
- Timestamp: `2026-12-21T18:49:31.507905+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261221_184931`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

## CPU Information

- Model: `AMD EPYC 9V45 96-Core Processor`
- Vendor: `AuthenticAMD`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1024-azure-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3`
- Container: `devcontainer`

## Thread Environments

### Threads: 1

- OMP_NUM_THREADS: `1`
- OMP_THREAD_LIMIT: `1`
- OMP_DYNAMIC: `FALSE`
- RAYON_NUM_THREADS: `1`
- OPENBLAS_NUM_THREADS: `1`
- GOTO_NUM_THREADS: `1`
- MKL_NUM_THREADS: `1`
- VECLIB_MAXIMUM_THREADS: `1`
- VECLIB_NUM_THREADS: `1`
- NUMEXPR_NUM_THREADS: `1`
- BLIS_NUM_THREADS: `1`
- XLA_FLAGS: `--xla_cpu_multi_thread_eigen=false --xla_cpu_experimental_ynn_fusion_type= intra_op_parallelism_threads=1`
- JULIA_NUM_THREADS: `1`

### Threads: 4

- OMP_NUM_THREADS: `4`
- OMP_THREAD_LIMIT: `4`
- OMP_DYNAMIC: `FALSE`
- RAYON_NUM_THREADS: `4`
- OPENBLAS_NUM_THREADS: `4`
- GOTO_NUM_THREADS: `4`
- MKL_NUM_THREADS: `4`
- VECLIB_MAXIMUM_THREADS: `4`
- VECLIB_NUM_THREADS: `4`
- NUMEXPR_NUM_THREADS: `4`
- BLIS_NUM_THREADS: `4`
- XLA_FLAGS: `--xla_cpu_multi_thread_eigen=true --xla_cpu_experimental_ynn_fusion_type= intra_op_parallelism_threads=4`
- JULIA_NUM_THREADS: `4`

## Timing Discipline

- Input fixture tensors are created during warmup and outside the measured region for tenferro-rs, PyTorch, and JAX.
- The tenferro-rs direct column measures immediate public operations (normally concrete `Tensor + CpuBackend`; `lstsq`/`svd_full` use `EagerTensor` because no concrete spelling exists). It is not labeled as the `EagerTensor` call layer.
- tenferro-rs trace graphs are constructed and compiled outside the measured region; each compiled graph is reused for every warmup and timed run.
- JAX functions are compiled with `jax.jit` during warmup, outside the measured region; timed calls include dispatch through `jax.block_until_ready`.
- Allocation-returning API rows create their output tensor inside each timed call.
- `cpu/output_reuse` rows allocate the destination during warmup and reuse it; tenferro-rs `*_into` is compared with PyTorch `out=`/`copy_`.
- Trace mode is `unsupported` for caller-output rows because compiled tenferro-rs graphs own their output tensors; JAX is shown as missing because it has no equivalent mutable `out=` API.
- PyTorch view-producing indexing operations are cloned inside the timed region to match tenferro-rs owned, materialized outputs.
- `reshape` compares materialized outputs: PyTorch clones its reshape view inside timing to match tenferro-rs' output-sized write; JAX has value semantics and no public strided-view contract.
- `cpu/view_metadata` separately compares concrete tenferro-rs, PyTorch, and Julia (`julia-base`) view creation without an output-sized copy; trace mode is unsupported and JAX is missing because neither exposes the same concrete strided-view contract.
- Julia `cpu/view_metadata` rows are `reshape`/`transpose`/`@view` lazy wrappers with no output-sized copy; `broadcast_in_dim_view` has no natural Base spelling and stays missing for Julia.
- Julia `cpu/output_reuse` rows use broadcast-into (`.=`), `mul!`, and `copyto!` with destinations allocated during warmup and reused, the same reuse discipline as the tenferro-rs `_into`/PyTorch `out=` rows above.
- Rust, PyTorch, and JAX fixtures contain identical logical values. Python/JAX reconstruct the Rust column-major fixture in each framework's native layout before timing.
- Compact Householder QR and RRQR use explicit fixture/session setup; QR extraction and reconstruction/orthogonality checks are untimed. RRQR retains Q, R, permutation and numerical rank; JAX's three-output pivoted QR and PyTorch's unpivoted QR are not equivalent and are unsupported. Compact trace state and caller-output trace solve are unsupported.
- The gap cases use explicit setup and numerical validation outside sampling. Axis-wise sum-of-squares and PyTorch/Julia masked log-softmax compositions are excluded from direct operation comparisons.
- PyTorch complex conjugation uses `torch.conj_physical` to match tenferro-rs physical output rather than the lazy conjugate view from `torch.conj`.
- `dot_general_with_conj` instead uses PyTorch's lazy conjugate view so conjugation can be handled by the contraction, matching tenferro-rs' conjugation flags; trace is unsupported because there is no equivalent public traced API. Julia's `dot_general_with_conj` row materializes the conjugate before the GEMM instead, since Julia has no lazy conj-without-transpose spelling that BLAS can fuse.
- `pad` has no natural Base spelling and stays missing for Julia.
- `dynamic_update_slice` reports trace mode as `unsupported` because tenferro-rs does not currently expose a corresponding `TracedTensor` API.
- `full_piv_lu` and `full_piv_lu_solve` are excluded because PyTorch has no direct public full-pivot equivalent; substituting `torch.linalg.solve` would compare different algorithms.
- `cpu/linalg_batched` rows use a batch of 1024 matrices with one rhs column. `batched_lu_factor` times the packed LU factorization alone. `batched_lu_solve` reuses LU factors prepared during warmup, outside the measured region, and times only the solve (tenferro-rs `LinalgBackend::lu_solve_prepared`, PyTorch `torch.linalg.lu_solve`, JAX `jax.scipy.linalg.lu_solve`, Julia `LAPACK.getrs!`). `batched_triangular_solve` times a lower-triangular solve.
- Trace mode is `unsupported` for `batched_lu_factor` and `batched_lu_solve` because `LinalgOp` is not public, so a trace cannot hold a bare LU factor or prepared solve. The traced solve (LU factor plus prepared solve) and its backward are measured by the `cpu/cpu_ops` `batched_solve` and `grad_sum_batched_solve_backward` rows.
- Julia has no batched LAPACK entry point, so the Julia `cpu/linalg_batched` rows loop the per-matrix LAPACK call over the batch axis and allocate their outputs inside the timed call.
- The tenferro-rs runner builds its direct `CpuBackend`, the trace runtime, and the eager runtime with exactly `--num-threads` workers, and it fails at startup when a thread environment variable disagrees with that count or when the backend execution scope reports a different Rayon thread count.
- `svd_full` remains in the table even when the selected tenferro-rs provider reports it as unsupported.
- Julia is column-major, like tenferro-rs, so the `julia-base`/`strided-jl` columns need no PyTorch/JAX-style layout reconstruction to keep the same logical fixture values.
- Julia warmup runs move JIT compilation outside the measured region, the same way PyTorch/JAX warmups do.
- Julia factorization rows materialize their factors inside the timed call (`cholesky` returns the factor matrix, `lu` returns P/L/U, `qr` returns Q/R). A Julia `Factorization` keeps its factors packed in LAPACK's working storage, so timing the compact object would compare strictly less work than the tenferro-rs and PyTorch columns, which return separate materialized tensors.
- Julia dense linalg rows run through Julia's own BLAS/LAPACK (libblastrampoline, by default OpenBLAS), recorded as `julia.blas_provider` in the run metadata. When that differs from the provider tenferro-rs and PyTorch link against (Accelerate on macOS), those rows partly compare BLAS implementations rather than framework overhead; read them together with the recorded providers.
- The Julia `lstsq` row uses `qr(a) \ rhs` rather than `a \ rhs`: the bare backslash runs a column-pivoted, rank-revealing QR (the LAPACK `gelsy` algorithm), while the PyTorch row selects the `gels` driver, so the unpivoted spelling is the like-for-like comparison.
- `julia-base` uses the natural Base/LinearAlgebra spelling and `strided-jl` the natural Strided.jl (`@strided`) spelling; each is populated only for rows where that spelling naturally applies (reductions and dense linalg have no natural Strided.jl spelling, so `strided-jl` covers elementwise/chain/transpose rows, the elementwise `cpu/output_reuse` `_into` rows, and the elementwise `cpu/complex` rows conj/mul/div/exp/log).
- Strided.jl (https://github.com/Jutho/Strided.jl) is prior art for tenferro-rs' strided-rs kernel layer; the `strided-jl` column credits that lineage directly in the report.

## Threads: 1 4

- CSV: `data/results/amd-cpu/cpu/public_api/20261221_184931/cpu_public_api_t1_20261221_184931.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261221_184931/cpu_public_api_t4_20261221_184931.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 1 | `448x448` | 1.778 ± 0.011 | - | 1.699 ± 0.016 | - | 4.838 ± 0.148 | 2.571 ± 0.032 | 2.673 ± 0.397 | - |
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 1.078 ± 0.085 | - | 1.046 ± 0.007 | - | 1.835 ± 0.011 | 2.012 ± 0.093 | 1.902 ± 1.621 | - |
| cpu/complex | `conj` | - | c64 | 1 | `16777216` | 108.420 ± 2.481 | - | 106.635 ± 2.460 | - | 102.633 ± 1.335 | 103.268 ± 2.384 | 127.110 ± 2.923 | 136.333 ± 11.617 |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 33.700 ± 0.925 | - | 33.860 ± 1.300 | - | 34.712 ± 1.876 | 58.245 ± 1.332 | 123.815 ± 2.126 | 70.626 ± 2.807 |
| cpu/complex | `div` | - | c64 | 1 | `8388608` | 78.650 ± 0.832 | - | 84.402 ± 1.686 | - | 78.234 ± 1.782 | 79.178 ± 2.667 | 101.869 ± 0.973 | 102.749 ± 3.828 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 30.072 ± 0.210 | - | 30.310 ± 1.048 | - | 26.821 ± 1.009 | 40.609 ± 1.060 | 104.662 ± 13.839 | 49.204 ± 8.997 |
| cpu/complex | `dot_general` | - | c64 | 1 | `640x640` | 20.275 ± 0.197 | - | 19.763 ± 0.206 | - | 48.216 ± 0.783 | 56.193 ± 2.440 | 29.967 ± 0.411 | - |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 10.592 ± 0.130 | - | 10.552 ± 0.244 | - | 26.438 ± 0.276 | 23.511 ± 0.149 | 13.813 ± 0.196 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 1 | `640x640` | 19.666 ± 0.267 | - | unsupported | - | 48.018 ± 1.006 | 62.915 ± 1.712 | 30.437 ± 4.498 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 10.667 ± 0.130 | - | unsupported | - | 26.340 ± 0.306 | 25.153 ± 2.169 | 16.758 ± 3.516 | - |
| cpu/complex | `eig` | - | c64 | 1 | `112x112` | 4.651 ± 0.056 | - | 4.628 ± 0.052 | - | 9.687 ± 0.052 | 9.141 ± 0.166 | 9.728 ± 0.106 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 5.523 ± 0.038 | - | 5.595 ± 0.079 | - | 9.178 ± 0.084 | 12.374 ± 0.315 | 12.243 ± 0.112 | - |
| cpu/complex | `exp` | - | c64 | 1 | `4194304` | 58.649 ± 0.836 | - | 58.252 ± 1.119 | - | 89.889 ± 2.174 | 72.707 ± 0.518 | 71.320 ± 13.308 | 65.365 ± 3.371 |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 22.625 ± 7.218 | - | 21.786 ± 0.214 | - | 32.900 ± 0.912 | 38.397 ± 1.087 | 73.810 ± 12.130 | 32.962 ± 8.057 |
| cpu/complex | `log` | - | c64 | 1 | `4194304` | 74.161 ± 0.448 | - | 76.746 ± 1.030 | - | 114.804 ± 5.009 | 131.961 ± 1.490 | 107.081 ± 3.273 | 115.912 ± 32.413 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 35.141 ± 0.473 | - | 34.945 ± 0.470 | - | 47.174 ± 1.039 | 54.780 ± 1.392 | 107.533 ± 13.546 | 57.921 ± 31.890 |
| cpu/complex | `mul` | - | c64 | 1 | `8388608` | 55.998 ± 1.626 | - | 54.702 ± 0.860 | - | 60.279 ± 0.711 | 59.584 ± 1.058 | 67.263 ± 0.863 | 73.271 ± 1.151 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 19.681 ± 0.551 | - | 19.943 ± 0.903 | - | 20.385 ± 0.907 | 31.600 ± 1.284 | 65.375 ± 1.113 | 32.588 ± 2.846 |
| cpu/complex | `norm_fro` | - | c64 | 1 | `2048x1536` | 1.442 ± 0.046 | - | 13.626 ± 0.070 | - | 15.351 ± 0.103 | 14.841 ± 0.190 | 3.884 ± 0.132 | - |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.648 ± 0.059 | - | 6.420 ± 0.076 | - | 7.162 ± 0.070 | 2.441 ± 0.193 | 3.986 ± 0.041 | - |
| cpu/complex | `qr` | - | c64 | 1 | `256x256` | 3.659 ± 0.015 | - | 3.757 ± 0.036 | - | 8.573 ± 0.051 | 5.196 ± 0.076 | 6.370 ± 0.171 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 2.289 ± 0.010 | - | 2.224 ± 0.016 | - | 4.546 ± 0.088 | 4.875 ± 0.067 | 5.803 ± 0.100 | - |
| cpu/complex | `solve` | - | c64 | 1 | `384x384,rhs=8` | 2.235 ± 0.018 | - | 2.167 ± 0.022 | - | 5.088 ± 0.053 | 3.101 ± 0.025 | 3.145 ± 0.038 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 1.447 ± 0.067 | - | 1.385 ± 0.031 | - | 2.571 ± 0.014 | 2.631 ± 1.010 | 2.165 ± 0.125 | - |
| cpu/complex | `svd` | - | c64 | 1 | `160x160` | 3.330 ± 0.089 | - | 3.268 ± 0.080 | - | 6.522 ± 0.046 | 3.777 ± 0.046 | 3.960 ± 0.261 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 3.180 ± 0.055 | - | 3.183 ± 0.067 | - | 4.321 ± 0.027 | 4.092 ± 0.122 | 3.822 ± 0.091 | - |
| cpu/complex | `tensordot` | - | c64 | 1 | `640x640` | 19.579 ± 0.302 | - | 19.859 ± 0.489 | - | 46.177 ± 0.313 | 57.387 ± 0.816 | 27.504 ± 0.511 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 10.637 ± 0.075 | - | 10.504 ± 0.054 | - | 25.764 ± 0.527 | 24.059 ± 0.922 | 12.789 ± 0.172 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 1 | `1024x1024` | 21.333 ± 0.372 | - | unsupported | - | 46.318 ± 1.376 | 44.160 ± 1.777 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 12.455 ± 0.056 | - | unsupported | - | 23.451 ± 0.210 | 24.317 ± 0.237 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 1 | `33554432` | 98.402 ± 1.600 | - | 94.557 ± 1.881 | - | 103.739 ± 2.065 | 105.355 ± 1.415 | 112.103 ± 2.949 | 145.909 ± 1.571 |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 35.311 ± 1.183 | - | 34.508 ± 1.000 | - | 34.036 ± 0.697 | 54.268 ± 1.762 | 121.936 ± 41.082 | 73.600 ± 9.135 |
| cpu/elementwise_reduction | `add` | - | f64 | 1 | `33554432` | 107.261 ± 4.920 | - | 103.997 ± 2.302 | - | 109.819 ± 2.847 | 124.730 ± 0.864 | 121.203 ± 13.069 | 175.278 ± 7.323 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 38.670 ± 1.527 | - | 36.810 ± 0.743 | - | 37.308 ± 0.361 | 62.643 ± 4.640 | 129.362 ± 3.818 | 83.530 ± 1.929 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 1 | `4194304` | 10.881 ± 0.228 | - | 31.537 ± 0.208 | - | 56.691 ± 1.018 | 37.552 ± 1.005 | 56.461 ± 12.104 | 60.216 ± 10.442 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 6.229 ± 0.241 | - | 14.885 ± 0.255 | - | 25.432 ± 1.166 | 20.176 ± 0.373 | 55.818 ± 12.963 | 25.297 ± 11.084 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 1 | `8388608` | 7.820 ± 0.359 | - | 7.791 ± 0.208 | - | 30.232 ± 0.906 | 36.873 ± 1.076 | 28.200 ± 9.915 | 49.091 ± 23.934 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 5.806 ± 0.118 | - | 6.169 ± 0.026 | - | 10.808 ± 0.633 | 17.857 ± 0.491 | 39.829 ± 13.099 | 16.995 ± 20.696 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 1 | `33554432` | 15.715 ± 0.182 | - | 15.058 ± 0.214 | - | 39.740 ± 1.397 | 36.391 ± 1.188 | 15.700 ± 0.393 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 12.666 ± 0.228 | - | 12.368 ± 0.541 | - | 15.166 ± 0.175 | 19.411 ± 0.215 | 16.060 ± 0.256 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 1 | `8388608` | 10.333 ± 0.172 | - | 10.394 ± 0.034 | - | 48.624 ± 1.849 | 100.191 ± 2.453 | 54.396 ± 16.442 | 65.348 ± 11.656 |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 4.646 ± 0.045 | - | 4.720 ± 0.080 | - | 16.696 ± 0.301 | 51.537 ± 1.346 | 66.676 ± 13.657 | 24.495 ± 17.220 |
| cpu/elementwise_reduction | `div` | - | f64 | 1 | `33554432` | 108.859 ± 3.477 | - | 107.245 ± 2.483 | - | 109.942 ± 4.193 | 121.740 ± 2.958 | 123.394 ± 2.476 | 177.411 ± 6.671 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 36.990 ± 0.487 | - | 35.894 ± 0.734 | - | 36.757 ± 0.828 | 62.550 ± 0.744 | 129.520 ± 3.008 | 82.023 ± 0.810 |
| cpu/elementwise_reduction | `exp` | - | f64 | 1 | `8388608` | 5.217 ± 0.105 | - | 5.272 ± 0.021 | - | 38.359 ± 0.728 | 31.534 ± 0.679 | 59.823 ± 11.150 | 64.139 ± 10.235 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 2.954 ± 0.124 | - | 2.922 ± 0.138 | - | 12.636 ± 0.437 | 16.716 ± 0.516 | 52.234 ± 15.332 | 21.328 ± 20.305 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 1 | `4194304` | 7.534 ± 0.042 | - | 7.618 ± 0.214 | - | 18.347 ± 0.321 | 17.225 ± 0.229 | 29.129 ± 10.711 | 31.505 ± 12.349 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 3.177 ± 0.017 | - | 3.202 ± 0.039 | - | 6.327 ± 0.172 | 9.724 ± 0.142 | 28.095 ± 0.290 | 12.234 ± 13.046 |
| cpu/elementwise_reduction | `log` | - | f64 | 1 | `8388608` | 9.968 ± 0.052 | - | 9.910 ± 0.038 | - | 45.303 ± 0.883 | 52.297 ± 0.365 | 58.982 ± 17.697 | 63.088 ± 21.526 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 4.742 ± 0.042 | - | 4.850 ± 0.015 | - | 14.185 ± 0.229 | 27.159 ± 0.300 | 63.149 ± 17.717 | 25.748 ± 21.001 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 1 | `4194304` | 5.370 ± 0.021 | - | 5.382 ± 0.041 | - | 18.196 ± 0.174 | 26.075 ± 0.259 | 34.101 ± 11.609 | 36.866 ± 10.920 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 2.519 ± 0.029 | - | 2.554 ± 0.019 | - | 6.479 ± 0.220 | 14.280 ± 0.182 | 33.558 ± 0.594 | 13.956 ± 11.148 |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 1 | `1024x64` | 0.167 ± 0.003 | 0.170 ± 0.006 | unsupported | - | unsupported | 0.355 ± 0.011 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.099 ± 0.038 | 0.102 ± 0.003 | unsupported | - | unsupported | 0.285 ± 0.021 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 1 | `1024x64` | 0.157 ± 0.002 | 0.158 ± 0.003 | unsupported | - | unsupported | 0.313 ± 0.003 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.095 ± 0.003 | 0.094 ± 0.003 | unsupported | - | unsupported | 0.257 ± 0.026 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 1 | `33554432` | 112.181 ± 1.308 | - | 109.818 ± 3.923 | - | 112.401 ± 2.452 | 123.678 ± 2.426 | 125.564 ± 1.619 | 183.153 ± 4.404 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 40.728 ± 1.608 | - | 40.081 ± 0.454 | - | 37.334 ± 0.827 | 61.654 ± 0.818 | 133.481 ± 7.466 | 83.338 ± 0.417 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 1 | `33554432` | 110.520 ± 2.527 | - | 109.574 ± 0.772 | - | 109.972 ± 4.308 | 120.713 ± 3.028 | 131.842 ± 33.990 | 184.872 ± 6.251 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 40.840 ± 0.745 | - | 39.987 ± 0.608 | - | 36.938 ± 0.733 | 63.229 ± 2.014 | 136.746 ± 40.495 | 84.814 ± 17.782 |
| cpu/elementwise_reduction | `mul` | - | f64 | 1 | `33554432` | 106.917 ± 0.809 | - | 108.926 ± 2.300 | - | 108.156 ± 2.182 | 124.146 ± 6.517 | 120.815 ± 4.580 | 171.846 ± 3.147 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 37.980 ± 1.120 | - | 36.967 ± 0.918 | - | 38.348 ± 23.249 | 62.357 ± 0.517 | 129.393 ± 3.242 | 84.790 ± 3.677 |
| cpu/elementwise_reduction | `neg` | - | f64 | 1 | `33554432` | 98.566 ± 6.541 | - | 100.068 ± 1.348 | - | 101.073 ± 3.053 | 109.187 ± 4.058 | 114.796 ± 42.647 | 143.561 ± 3.302 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 35.584 ± 1.471 | - | 34.811 ± 0.885 | - | 32.898 ± 2.779 | 57.767 ± 2.476 | 121.612 ± 50.191 | 72.969 ± 7.575 |
| cpu/elementwise_reduction | `pow` | - | f64 | 1 | `4194304` | 41.903 ± 0.632 | - | 41.331 ± 0.706 | - | 30.422 ± 0.593 | 56.409 ± 2.125 | 112.353 ± 5.582 | 88.110 ± 10.763 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 19.793 ± 0.573 | - | 19.685 ± 0.112 | - | 11.358 ± 6.062 | 29.257 ± 1.116 | 121.183 ± 5.845 | 35.145 ± 11.417 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 1 | `8192x4096` | 13.195 ± 0.972 | - | 13.421 ± 0.093 | - | 8.636 ± 0.054 | 57.194 ± 0.541 | 12.784 ± 0.419 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 5.796 ± 0.034 | - | 6.052 ± 0.233 | - | 5.317 ± 0.207 | 29.935 ± 0.823 | 12.439 ± 0.420 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.707 ± 0.019 | - | 1.659 ± 0.011 | - | 0.976 ± 0.029 | 3.700 ± 0.030 | 1.501 ± 0.119 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.735 ± 0.017 | - | 0.755 ± 0.015 | - | 0.389 ± 0.054 | 2.314 ± 0.981 | 1.228 ± 0.183 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.428 ± 0.078 | - | 1.453 ± 0.143 | - | 2.726 ± 0.030 | 1.535 ± 0.029 | 0.931 ± 0.045 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.629 ± 0.014 | - | 0.601 ± 0.032 | - | 0.961 ± 0.189 | 1.465 ± 0.098 | 0.933 ± 0.065 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 1 | `8192x4096` | 12.152 ± 0.089 | - | 12.053 ± 0.098 | - | 8.668 ± 0.035 | 56.797 ± 1.030 | 11.843 ± 0.142 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 6.025 ± 0.276 | - | 6.023 ± 0.511 | - | 5.314 ± 0.223 | 30.530 ± 0.517 | 12.569 ± 0.823 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.542 ± 0.007 | - | 1.566 ± 0.035 | - | 0.824 ± 0.044 | 3.737 ± 0.052 | 1.503 ± 0.059 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.726 ± 0.010 | - | 0.733 ± 0.019 | - | 0.352 ± 0.031 | 2.970 ± 0.053 | 1.081 ± 0.023 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.397 ± 0.078 | - | 1.467 ± 0.034 | - | 2.465 ± 0.060 | 1.470 ± 0.068 | 0.924 ± 0.066 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.605 ± 0.041 | - | 0.656 ± 0.034 | - | 0.927 ± 0.018 | 1.466 ± 0.132 | 1.036 ± 0.036 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 1 | `8192x4096` | 7.088 ± 0.234 | - | 6.941 ± 0.134 | - | 6.715 ± 0.227 | 27.783 ± 0.316 | 7.240 ± 0.333 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 6.289 ± 0.319 | - | 6.323 ± 0.245 | - | 5.274 ± 0.194 | 15.379 ± 0.124 | 7.741 ± 0.870 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.880 ± 0.050 | - | 0.873 ± 0.107 | - | 0.809 ± 0.034 | 1.157 ± 0.045 | 0.776 ± 0.057 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.363 ± 0.053 | - | 0.363 ± 0.033 | - | 0.345 ± 0.044 | 0.978 ± 0.022 | 0.783 ± 0.042 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.272 ± 0.099 | - | 1.222 ± 0.081 | - | 2.326 ± 0.113 | 1.300 ± 0.057 | 0.898 ± 0.100 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.670 ± 0.038 | - | 0.721 ± 0.032 | - | 1.103 ± 0.071 | 1.573 ± 0.772 | 0.815 ± 0.116 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 1 | `8192x4096` | 7.187 ± 0.180 | - | 7.292 ± 0.261 | - | 7.035 ± 0.116 | 22.556 ± 0.745 | 7.283 ± 0.191 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 6.114 ± 0.255 | - | 6.323 ± 0.085 | - | 5.495 ± 0.373 | 11.272 ± 0.133 | 8.194 ± 0.645 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.919 ± 0.066 | - | 0.873 ± 0.061 | - | 0.638 ± 0.046 | 1.081 ± 0.029 | 0.781 ± 0.045 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.320 ± 0.056 | - | 0.370 ± 0.097 | - | 0.291 ± 0.045 | 0.630 ± 0.026 | 0.780 ± 0.083 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.784 ± 0.042 | 0.724 ± 0.011 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.288 ± 0.023 | 0.301 ± 0.020 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.215 ± 0.022 | 1.191 ± 0.032 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.629 ± 0.019 | 0.636 ± 0.024 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.280 ± 0.102 | - | 1.250 ± 0.116 | - | 2.299 ± 0.049 | 1.360 ± 0.043 | 0.965 ± 0.081 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.680 ± 0.077 | - | 0.691 ± 0.049 | - | 1.070 ± 0.029 | 0.834 ± 0.030 | 0.834 ± 0.048 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 1 | `8388608` | 32.008 ± 0.428 | - | 26.706 ± 0.385 | - | 46.691 ± 1.707 | 61.874 ± 0.298 | 54.466 ± 10.109 | 63.939 ± 10.633 |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 11.182 ± 0.198 | - | 11.475 ± 0.228 | - | 17.332 ± 0.532 | 29.101 ± 0.633 | 66.353 ± 15.920 | 34.832 ± 13.018 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 1 | `33554432` | 105.812 ± 2.248 | - | 100.467 ± 4.307 | - | 116.928 ± 1.961 | 171.584 ± 2.863 | 220.182 ± 6.455 | 221.382 ± 27.827 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 33.975 ± 1.660 | - | 33.709 ± 0.582 | - | 35.960 ± 0.291 | 89.198 ± 1.202 | 220.158 ± 3.185 | 92.634 ± 3.191 |
| cpu/elementwise_reduction | `select` | - | f64 | 1 | `33554432` | 108.714 ± 2.535 | - | 109.572 ± 1.815 | - | 129.438 ± 4.107 | 146.266 ± 1.776 | 125.532 ± 2.721 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 37.612 ± 2.899 | - | 37.169 ± 1.884 | - | 43.694 ± 1.325 | 65.452 ± 1.425 | 141.408 ± 15.321 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 1 | `33554432` | 102.365 ± 2.355 | - | 101.653 ± 0.213 | - | 110.890 ± 2.633 | 114.527 ± 2.123 | 117.828 ± 14.073 | 143.840 ± 4.267 |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 35.942 ± 0.962 | - | 35.210 ± 1.448 | - | 37.668 ± 1.524 | 58.016 ± 2.604 | 127.913 ± 22.154 | 73.428 ± 2.945 |
| cpu/elementwise_reduction | `sin` | - | f64 | 1 | `8388608` | 7.513 ± 0.068 | - | 7.549 ± 0.103 | - | 50.304 ± 1.219 | 101.432 ± 2.181 | 53.709 ± 14.198 | 55.964 ± 16.485 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 3.665 ± 0.073 | - | 3.769 ± 0.092 | - | 17.033 ± 0.348 | 52.858 ± 1.253 | 64.142 ± 13.040 | 33.106 ± 14.792 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 1 | `33554432` | 101.557 ± 2.745 | - | 102.213 ± 3.657 | - | 161.524 ± 2.360 | 107.774 ± 3.878 | 179.827 ± 4.546 | 178.507 ± 2.587 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 33.306 ± 0.597 | - | 33.036 ± 1.464 | - | 52.447 ± 0.526 | 56.154 ± 1.237 | 187.267 ± 4.943 | 76.041 ± 2.940 |
| cpu/elementwise_reduction | `sub` | - | f64 | 1 | `33554432` | 108.722 ± 1.249 | - | 103.656 ± 1.419 | - | 109.459 ± 3.824 | 122.790 ± 2.003 | 121.620 ± 2.084 | 182.903 ± 12.494 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 38.306 ± 1.078 | - | 37.555 ± 2.135 | - | 36.448 ± 0.529 | 61.750 ± 2.159 | 129.861 ± 5.501 | 82.610 ± 18.788 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 1 | `8388608` | 18.618 ± 0.561 | - | 18.644 ± 0.219 | - | 62.070 ± 1.739 | 30.577 ± 1.590 | 71.513 ± 11.113 | 75.745 ± 11.210 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 10.637 ± 0.350 | - | 10.594 ± 0.369 | - | 22.751 ± 0.496 | 16.033 ± 0.263 | 64.984 ± 16.077 | 26.530 ± 17.450 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 1 | `33554432` | 106.593 ± 1.232 | 108.293 ± 2.014 | unsupported | - | 130.992 ± 2.101 | 148.920 ± 1.393 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 37.397 ± 1.904 | 37.082 ± 0.969 | unsupported | - | 42.291 ± 1.903 | 68.067 ± 1.608 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 1 | `1048576+1048576` | 0.590 ± 0.028 | - | 0.615 ± 0.023 | - | 0.571 ± 0.087 | 0.716 ± 0.029 | 6.840 ± 3.207 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.290 ± 0.038 | - | 0.302 ± 0.040 | - | 0.324 ± 0.028 | 0.753 ± 0.063 | 1.238 ± 0.157 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 1 | `4194304 -> 2097152` | 0.660 ± 0.076 | - | 0.671 ± 0.072 | - | 0.592 ± 0.034 | 0.623 ± 0.036 | 1.084 ± 1.511 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.311 ± 0.082 | - | 0.285 ± 0.040 | - | 0.286 ± 0.027 | 0.390 ± 0.089 | 1.380 ± 1.655 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 1 | `2097152` | 0.949 ± 0.122 | - | unsupported | - | 0.938 ± 0.038 | 0.932 ± 0.197 | 7.452 ± 8.660 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.473 ± 0.026 | - | unsupported | - | 0.578 ± 0.097 | 0.811 ± 0.078 | 7.401 ± 9.182 | - |
| cpu/indexing_layout | `gather` | - | f64 | 1 | `262144` | 0.222 ± 0.003 | - | 0.223 ± 0.001 | - | 0.483 ± 0.011 | 0.270 ± 0.063 | 1.111 ± 0.107 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.234 ± 0.017 | - | 0.218 ± 0.011 | - | 0.248 ± 0.031 | 0.252 ± 0.019 | 1.188 ± 3.840 | - |
| cpu/indexing_layout | `pad` | - | f64 | 1 | `2097152` | 0.519 ± 0.033 | - | 0.639 ± 0.034 | - | 0.932 ± 0.140 | 0.720 ± 0.008 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.343 ± 0.048 | - | 0.298 ± 0.090 | - | 0.480 ± 0.043 | 0.457 ± 0.025 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 1 | `2097152` | 0.572 ± 0.037 | - | 0.600 ± 0.013 | - | 0.606 ± 0.036 | 0.613 ± 0.035 | 0.988 ± 13.393 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.276 ± 0.027 | - | 0.293 ± 0.038 | - | 0.313 ± 0.029 | 0.384 ± 0.032 | 5.877 ± 9.163 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 1 | `262144` | 0.506 ± 0.021 | - | 0.510 ± 0.010 | - | 0.287 ± 0.009 | 0.241 ± 0.012 | 1.217 ± 0.073 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 0.852 ± 0.011 | - | 0.870 ± 0.048 | - | 0.306 ± 0.016 | 0.297 ± 0.028 | 1.149 ± 0.068 | - |
| cpu/indexing_layout | `slice` | - | f64 | 1 | `4194304 -> 2096128` | 1.214 ± 0.049 | - | 0.001 ± 0.000 | - | 1.365 ± 0.197 | 1.053 ± 0.026 | 8.504 ± 0.395 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.642 ± 0.046 | - | 0.001 ± 0.000 | - | 0.686 ± 0.133 | 0.787 ± 0.047 | 8.806 ± 0.919 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x2x2` | 0.065 ± 0.000 | - | 0.066 ± 0.000 | - | 0.056 ± 0.000 | 0.076 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x4x4` | 0.111 ± 0.002 | - | 0.111 ± 0.000 | - | 0.080 ± 0.000 | 0.120 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x8x8` | 0.223 ± 0.009 | - | 0.244 ± 0.009 | - | 0.206 ± 0.010 | 0.233 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x128x128` | 0.026 ± 0.000 | - | 0.028 ± 0.001 | - | 0.134 ± 0.002 | 0.088 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x128x128` | 0.215 ± 0.010 | - | 0.223 ± 0.004 | - | 1.096 ± 0.014 | 0.567 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x2x2` | 0.002 ± 0.001 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x32x32` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.026 ± 0.000 | 0.039 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.065 ± 0.000 | - | 0.086 ± 0.002 | - | 0.058 ± 0.000 | 0.075 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.113 ± 0.000 | - | 0.141 ± 0.001 | - | 0.088 ± 0.000 | 0.120 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.096 ± 0.001 | - | 0.099 ± 0.002 | - | 0.220 ± 0.001 | 0.269 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.045 ± 0.001 | - | 0.049 ± 0.001 | - | 0.116 ± 0.002 | 0.085 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.176 ± 0.013 | - | 0.138 ± 0.007 | - | 0.943 ± 0.018 | 0.996 ± 1.256 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.019 ± 0.002 | - | 0.020 ± 0.000 | - | 0.035 ± 0.000 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x2x2` | 0.367 ± 0.011 | - | 0.370 ± 0.010 | - | 0.540 ± 0.011 | 0.645 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x4x4` | 1.687 ± 0.009 | - | 1.699 ± 0.012 | - | 1.821 ± 0.012 | 2.216 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x8x8` | 5.230 ± 0.052 | - | 5.237 ± 0.025 | - | 5.502 ± 0.213 | 7.331 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x128x128` | 1.306 ± 0.149 | - | 1.289 ± 0.017 | - | 2.715 ± 0.009 | 2.018 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.002 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x32x32` | 0.068 ± 0.001 | - | 0.069 ± 0.001 | - | 0.090 ± 0.002 | 0.114 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.002 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x8x8` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | - | 0.022 ± 0.001 | 0.046 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x8x8` | 0.022 ± 0.000 | - | 0.022 ± 0.000 | - | 0.027 ± 0.001 | 0.052 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x128x128` | 10.431 ± 0.331 | - | 10.315 ± 0.095 | - | 21.214 ± 0.210 | 15.951 ± 0.319 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x32x32` | 0.542 ± 0.020 | - | 0.536 ± 0.008 | - | 0.693 ± 0.018 | 0.747 ± 0.099 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x4x4` | 0.014 ± 0.000 | - | 0.016 ± 0.000 | - | 0.019 ± 0.000 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x8x8` | 0.042 ± 0.000 | - | 0.043 ± 0.000 | - | 0.048 ± 0.000 | 0.081 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.172 ± 0.012 | - | 0.173 ± 0.009 | - | 0.743 ± 0.009 | 0.696 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.616 ± 0.014 | - | 0.600 ± 0.644 | - | 1.781 ± 0.020 | 2.170 ± 0.209 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 1.796 ± 0.089 | - | 1.756 ± 0.029 | - | 6.903 ± 0.031 | 4.959 ± 0.113 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 1.328 ± 0.047 | - | 1.300 ± 0.383 | - | 1.710 ± 0.022 | 2.996 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.067 ± 0.001 | - | 0.086 ± 0.002 | - | 0.115 ± 0.004 | 0.139 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.011 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | 0.022 ± 0.000 | - | 0.021 ± 0.000 | 0.045 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.009 ± 0.002 | - | 0.012 ± 0.000 | - | 0.016 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.022 ± 0.000 | - | 0.028 ± 0.002 | - | 0.026 ± 0.000 | 0.052 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 4.236 ± 0.076 | - | 4.336 ± 0.268 | - | 13.209 ± 0.260 | 19.122 ± 1.262 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.218 ± 0.012 | - | 0.239 ± 0.013 | - | 0.874 ± 0.012 | 1.299 ± 0.727 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | 0.021 ± 0.000 | - | 0.019 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.043 ± 0.000 | - | 0.053 ± 0.002 | - | 0.047 ± 0.004 | 0.083 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x2x2` | 0.347 ± 0.010 | - | 0.345 ± 0.009 | - | 0.290 ± 0.007 | 0.254 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x4x4` | 1.537 ± 0.011 | - | 1.529 ± 0.031 | - | 1.510 ± 0.014 | 1.534 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x8x8` | 4.625 ± 0.048 | - | 4.592 ± 0.037 | - | 4.727 ± 0.065 | 5.054 ± 0.113 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x128x128` | 1.009 ± 0.012 | - | 1.064 ± 0.007 | - | 1.158 ± 0.016 | 1.070 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x32x32` | 0.063 ± 0.001 | - | 0.062 ± 0.002 | - | 0.066 ± 0.002 | 0.092 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.018 ± 0.001 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x8x8` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.023 ± 0.001 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x128x128` | 7.903 ± 0.210 | - | 7.972 ± 0.192 | - | 9.197 ± 0.228 | 8.408 ± 0.230 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x32x32` | 0.467 ± 0.009 | - | 0.469 ± 0.007 | - | 0.483 ± 0.008 | 0.579 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x4x4` | 0.013 ± 0.000 | - | 0.014 ± 0.002 | - | 0.016 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x8x8` | 0.037 ± 0.000 | - | 0.038 ± 0.000 | - | 0.039 ± 0.000 | 0.065 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.342 ± 0.013 | - | 0.502 ± 0.009 | - | 0.471 ± 0.009 | 0.267 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 0.551 ± 0.009 | - | 0.547 ± 0.011 | - | 1.493 ± 0.019 | 1.371 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 1.567 ± 0.024 | - | 1.583 ± 0.018 | - | 6.168 ± 0.086 | 3.113 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 1.001 ± 0.009 | - | 1.329 ± 0.260 | - | 0.886 ± 0.042 | 1.330 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.063 ± 0.001 | - | 0.077 ± 0.003 | - | 0.087 ± 0.001 | 0.086 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.010 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.013 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.015 ± 0.000 | - | 0.020 ± 0.000 | - | 0.018 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | - | 0.015 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.020 ± 0.000 | - | 0.026 ± 0.000 | - | 0.022 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 3.328 ± 0.097 | - | 3.343 ± 0.135 | - | 6.762 ± 0.204 | 11.619 ± 3.465 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.189 ± 0.011 | - | 0.194 ± 0.009 | - | 0.651 ± 0.009 | 0.312 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.013 ± 0.000 | - | 0.019 ± 0.003 | - | 0.022 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.038 ± 0.000 | - | 0.048 ± 0.002 | - | 0.040 ± 0.000 | 0.064 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x2x2` | 0.262 ± 0.007 | - | 0.262 ± 0.007 | - | 0.166 ± 0.006 | 0.264 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x4x4` | 1.008 ± 0.001 | - | 0.995 ± 0.009 | - | 0.758 ± 0.014 | 1.529 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x8x8` | 2.982 ± 0.040 | - | 2.923 ± 0.080 | - | 2.392 ± 0.019 | 5.058 ± 0.082 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x128x128` | 0.436 ± 0.007 | - | 0.440 ± 0.012 | - | 0.481 ± 0.008 | 1.023 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x32x32` | 0.032 ± 0.001 | - | 0.032 ± 0.000 | - | 0.031 ± 0.001 | 0.097 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | - | 0.006 ± 0.001 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x8x8` | 0.011 ± 0.003 | - | 0.010 ± 0.000 | - | 0.014 ± 0.002 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.001 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.016 ± 0.001 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x128x128` | 3.560 ± 0.086 | - | 3.599 ± 0.051 | - | 3.885 ± 0.020 | 7.814 ± 0.145 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x32x32` | 0.244 ± 0.004 | - | 0.247 ± 0.010 | - | 0.195 ± 0.009 | 0.566 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x8x8` | 0.024 ± 0.001 | - | 0.024 ± 0.000 | - | 0.024 ± 0.001 | 0.064 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.265 ± 0.016 | - | 0.388 ± 0.010 | - | 0.257 ± 0.005 | 0.263 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 0.365 ± 0.010 | - | 0.374 ± 0.650 | - | 0.790 ± 0.157 | 1.383 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 0.984 ± 0.006 | - | 0.977 ± 0.008 | - | 2.787 ± 0.045 | 3.090 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.432 ± 0.019 | - | 0.546 ± 0.010 | - | 0.527 ± 0.018 | 1.262 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.001 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.033 ± 0.001 | - | 0.041 ± 0.002 | - | 0.038 ± 0.002 | 0.090 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.010 ± 0.000 | - | 0.014 ± 0.000 | - | 0.013 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.013 ± 0.000 | - | 0.017 ± 0.000 | - | 0.015 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.229 ± 0.030 | - | 1.251 ± 0.027 | - | 4.093 ± 0.042 | 10.655 ± 1.315 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.095 ± 0.001 | - | 0.098 ± 0.002 | - | 0.232 ± 0.008 | 0.335 ± 0.064 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.025 ± 0.000 | - | 0.031 ± 0.000 | - | 0.024 ± 0.000 | 0.062 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x2x2` | 0.091 ± 0.001 | - | 0.092 ± 0.000 | - | 0.124 ± 0.001 | 0.091 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x4x4` | 0.174 ± 0.001 | - | 0.173 ± 0.025 | - | 0.171 ± 0.017 | 0.162 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x8x8` | 0.461 ± 0.021 | - | 0.458 ± 0.012 | - | 0.381 ± 0.010 | 0.410 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x128x128` | 0.091 ± 0.002 | - | 0.091 ± 0.001 | - | 0.126 ± 0.001 | 0.142 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x32x32` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.014 ± 0.001 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x64x24` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.016 ± 0.001 | 0.032 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.001 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.001 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x8x8` | 0.005 ± 0.002 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x128x128` | 0.696 ± 0.020 | - | 0.741 ± 0.024 | - | 0.978 ± 0.007 | 1.008 ± 0.059 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x32x32` | 0.039 ± 0.000 | - | 0.040 ± 0.001 | - | 0.059 ± 0.001 | 0.073 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.098 ± 0.001 | - | 0.147 ± 0.009 | - | 0.101 ± 0.001 | 0.091 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.179 ± 0.002 | - | 0.291 ± 0.010 | - | 0.139 ± 0.001 | 0.148 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.230 ± 0.010 | - | 0.233 ± 0.004 | - | 0.263 ± 0.008 | 0.493 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.139 ± 0.005 | - | 0.130 ± 0.002 | - | 0.139 ± 0.003 | 0.154 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.008 ± 0.000 | - | 0.012 ± 0.001 | - | 0.021 ± 0.001 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.009 ± 0.000 | - | 0.013 ± 0.000 | - | 0.022 ± 0.002 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.002 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.015 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.015 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.016 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.015 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.015 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.016 ± 0.000 | 0.013 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.336 ± 0.024 | - | 0.328 ± 0.013 | - | 0.451 ± 0.015 | 0.758 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.031 ± 0.000 | - | 0.034 ± 0.001 | - | 0.042 ± 0.001 | 0.113 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.016 ± 0.000 | 0.016 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.006 ± 0.000 | - | 0.010 ± 0.002 | - | 0.018 ± 0.000 | 0.019 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x2x2` | 0.198 ± 0.005 | - | 0.199 ± 0.003 | - | 0.147 ± 0.010 | 0.206 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x4x4` | 0.470 ± 0.012 | - | 0.475 ± 0.011 | - | 0.403 ± 0.007 | 0.578 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x8x8` | 1.282 ± 0.016 | - | 1.321 ± 0.009 | - | 1.039 ± 0.008 | 1.548 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x128x128` | 0.233 ± 0.011 | - | 0.236 ± 0.002 | - | 0.491 ± 0.013 | 0.425 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x32x32` | 0.018 ± 0.001 | - | 0.018 ± 0.000 | - | 0.018 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x64x24` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.021 ± 0.000 | 0.036 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x128x128` | 1.925 ± 0.047 | - | 1.899 ± 0.048 | - | 3.909 ± 0.084 | 3.248 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x32x32` | 0.112 ± 0.001 | - | 0.115 ± 0.004 | - | 0.123 ± 0.023 | 0.147 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.006 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.012 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.203 ± 0.016 | - | 0.275 ± 0.010 | - | 0.207 ± 0.003 | 0.205 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.193 ± 0.002 | - | 0.200 ± 0.009 | - | 0.510 ± 0.008 | 0.596 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.502 ± 0.012 | - | 0.506 ± 0.666 | - | 1.346 ± 0.024 | 0.965 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.227 ± 0.008 | - | 0.296 ± 0.013 | - | 0.382 ± 0.012 | 0.559 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.019 ± 0.001 | - | 0.023 ± 0.002 | - | 0.027 ± 0.000 | 0.031 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.015 ± 0.000 | - | 0.021 ± 0.000 | - | 0.030 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.001 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | - | 0.011 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 0.892 ± 0.009 | - | 0.899 ± 0.015 | - | 2.992 ± 0.021 | 5.994 ± 0.458 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.062 ± 0.003 | - | 0.062 ± 0.002 | - | 0.172 ± 0.001 | 0.202 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.012 ± 0.000 | - | 0.017 ± 0.003 | - | 0.017 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.128 ± 0.001 | - | 0.101 ± 0.000 | - | 0.063 ± 0.001 | 0.206 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.193 ± 0.001 | - | 0.165 ± 0.001 | - | 0.089 ± 0.001 | 0.299 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.500 ± 0.011 | - | 0.471 ± 0.018 | - | 0.315 ± 0.010 | 0.602 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x128x128,rhs=1` | 0.056 ± 0.001 | - | 0.057 ± 0.001 | - | 0.105 ± 0.001 | 0.129 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.011 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x32x32,rhs=1` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.017 ± 0.000 | 0.035 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.003 | - | 0.011 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x128x128,rhs=1` | 0.429 ± 0.013 | - | 0.440 ± 0.011 | - | 0.799 ± 0.021 | 0.740 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x32x32,rhs=1` | 0.035 ± 0.000 | - | 0.036 ± 0.000 | - | 0.057 ± 0.000 | 0.081 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.014 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.129 ± 0.002 | - | 0.151 ± 0.003 | - | 0.081 ± 0.001 | 0.211 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.110 ± 0.011 | - | 0.105 ± 0.006 | - | 0.109 ± 0.001 | 0.290 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.234 ± 0.013 | - | 0.231 ± 0.008 | - | 0.279 ± 0.009 | 0.643 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.083 ± 0.004 | - | 0.082 ± 0.004 | - | 0.123 ± 0.003 | 0.126 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.000 | 0.007 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | - | 0.024 ± 0.001 | 0.025 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.000 | 0.009 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.018 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | - | 0.018 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.268 ± 0.052 | - | 0.241 ± 0.014 | - | 0.394 ± 0.015 | 0.529 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.028 ± 0.000 | - | 0.032 ± 0.001 | - | 0.042 ± 0.001 | 0.116 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.018 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.011 ± 0.000 | - | 0.020 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x2x2` | 0.954 ± 0.007 | - | 0.949 ± 0.006 | - | 1.223 ± 0.036 | 1.456 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x4x4` | 3.141 ± 0.029 | - | 3.113 ± 0.031 | - | 4.096 ± 0.032 | 3.863 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x8x8` | 9.510 ± 0.158 | - | 9.438 ± 0.048 | - | 13.187 ± 0.530 | 11.407 ± 0.181 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x128x128` | 2.419 ± 0.027 | - | 2.425 ± 0.041 | - | 4.604 ± 0.051 | 3.111 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x32x32` | 0.126 ± 0.003 | - | 0.129 ± 0.012 | - | 0.174 ± 0.009 | 0.173 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x64x24` | 0.094 ± 0.001 | - | 0.095 ± 0.001 | - | 0.152 ± 0.010 | 0.158 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.020 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.001 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x8x8` | 0.028 ± 0.000 | - | 0.029 ± 0.000 | - | 0.044 ± 0.001 | 0.043 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x4x4` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.022 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x8x8` | 0.037 ± 0.000 | - | 0.038 ± 0.000 | - | 0.056 ± 0.000 | 0.055 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x128x128` | 18.689 ± 0.365 | - | 18.637 ± 0.260 | - | 37.524 ± 1.083 | 24.809 ± 0.566 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x2x2` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.015 ± 0.001 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x32x32` | 0.980 ± 0.015 | - | 0.991 ± 0.009 | - | 1.335 ± 0.020 | 1.210 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x4x4` | 0.026 ± 0.000 | - | 0.027 ± 0.000 | - | 0.039 ± 0.001 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x8x8` | 0.073 ± 0.000 | - | 0.074 ± 0.014 | - | 0.105 ± 0.000 | 0.119 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 0.357 ± 0.011 | - | 0.354 ± 0.011 | - | 1.087 ± 0.482 | 1.499 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 1.042 ± 0.004 | - | 1.043 ± 0.014 | - | 3.946 ± 0.028 | 1.959 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 3.018 ± 0.017 | - | 3.043 ± 0.032 | - | 14.330 ± 0.038 | 6.149 ± 0.096 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 2.400 ± 0.031 | - | 2.399 ± 0.023 | - | 3.481 ± 0.212 | 3.597 ± 0.090 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.126 ± 0.002 | - | 0.149 ± 0.012 | - | 0.210 ± 0.010 | 0.155 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.092 ± 0.003 | - | 0.112 ± 0.001 | - | 0.180 ± 0.007 | 0.157 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.011 ± 0.000 | - | 0.015 ± 0.002 | - | 0.019 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.013 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.012 ± 0.003 | - | 0.015 ± 0.003 | - | 0.017 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.029 ± 0.000 | - | 0.036 ± 0.002 | - | 0.043 ± 0.000 | 0.045 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.015 ± 0.004 | - | 0.019 ± 0.000 | - | 0.021 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.038 ± 0.000 | - | 0.046 ± 0.002 | - | 0.056 ± 0.000 | 0.056 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 8.468 ± 0.086 | - | 8.470 ± 0.207 | - | 27.492 ± 6.109 | 35.553 ± 39.995 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.010 ± 0.000 | - | 0.014 ± 0.000 | - | 0.020 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.356 ± 0.013 | - | 0.366 ± 0.014 | - | 1.574 ± 0.006 | 0.542 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.027 ± 0.002 | - | 0.034 ± 0.002 | - | 0.036 ± 0.000 | 0.042 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.073 ± 0.000 | - | 0.090 ± 0.003 | - | 0.103 ± 0.001 | 0.128 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x2x2` | 0.760 ± 0.006 | - | 0.762 ± 0.004 | - | 0.851 ± 0.008 | 0.920 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x4x4` | 2.504 ± 0.024 | - | 2.516 ± 0.025 | - | 3.543 ± 0.030 | 3.105 ± 0.062 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x8x8` | 7.976 ± 0.152 | - | 7.934 ± 0.064 | - | 11.845 ± 0.134 | 9.716 ± 0.296 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x128x128` | 1.534 ± 0.016 | - | 1.525 ± 0.011 | - | 2.092 ± 0.053 | 1.697 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x32x32` | 0.102 ± 0.003 | - | 0.102 ± 0.001 | - | 0.124 ± 0.005 | 0.128 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x64x24` | 0.071 ± 0.002 | - | 0.071 ± 0.001 | - | 0.096 ± 0.001 | 0.126 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.019 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x4x4` | 0.010 ± 0.000 | - | 0.010 ± 0.000 | - | 0.016 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x8x8` | 0.024 ± 0.000 | - | 0.025 ± 0.000 | - | 0.038 ± 0.000 | 0.038 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x2x2` | 0.006 ± 0.003 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.019 ± 0.000 | 0.022 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x8x8` | 0.032 ± 0.000 | - | 0.033 ± 0.000 | - | 0.048 ± 0.001 | 0.046 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x128x128` | 11.886 ± 0.177 | - | 12.084 ± 0.192 | - | 16.318 ± 0.167 | 12.970 ± 0.130 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x2x2` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x32x32` | 0.792 ± 0.009 | - | 0.791 ± 0.010 | - | 0.944 ± 0.008 | 0.895 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x4x4` | 0.021 ± 0.000 | - | 0.022 ± 0.000 | - | 0.032 ± 0.000 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x8x8` | 0.062 ± 0.005 | - | 0.063 ± 0.000 | - | 0.092 ± 0.001 | 0.097 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.753 ± 0.007 | - | 1.019 ± 0.020 | - | 1.120 ± 0.327 | 0.951 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 0.829 ± 0.005 | - | 0.836 ± 0.009 | - | 3.424 ± 0.050 | 1.508 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 2.428 ± 0.008 | - | 2.381 ± 0.028 | - | 13.306 ± 0.115 | 5.166 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 1.455 ± 0.006 | - | 1.535 ± 0.215 | - | 1.952 ± 0.063 | 2.239 ± 0.839 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.100 ± 0.002 | - | 0.112 ± 0.001 | - | 0.155 ± 0.007 | 0.140 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.071 ± 0.001 | - | 0.084 ± 0.003 | - | 0.123 ± 0.003 | 0.120 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.010 ± 0.004 | - | 0.013 ± 0.000 | - | 0.017 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | - | 0.016 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.024 ± 0.000 | - | 0.029 ± 0.000 | - | 0.036 ± 0.000 | 0.037 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.013 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.012 ± 0.000 | - | 0.016 ± 0.000 | - | 0.019 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.031 ± 0.000 | - | 0.038 ± 0.002 | - | 0.046 ± 0.000 | 0.046 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 5.032 ± 0.033 | - | 5.119 ± 0.093 | - | 15.396 ± 0.342 | 18.079 ± 4.422 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | - | 0.017 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.252 ± 0.011 | - | 0.251 ± 0.005 | - | 1.198 ± 0.013 | 0.492 ± 0.105 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.021 ± 0.000 | - | 0.028 ± 0.000 | - | 0.032 ± 0.000 | 0.033 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.060 ± 0.000 | - | 0.074 ± 0.002 | - | 0.089 ± 0.003 | 0.094 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x2x2` | 0.396 ± 0.024 | - | unsupported | - | 0.227 ± 0.005 | 0.489 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x4x4` | 1.596 ± 0.015 | - | unsupported | - | 1.486 ± 0.015 | 1.917 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x8x8` | 4.602 ± 0.051 | - | unsupported | - | 4.106 ± 0.047 | 5.039 ± 0.844 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x128x128` | 0.904 ± 0.008 | - | unsupported | - | 0.873 ± 0.027 | 0.821 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.005 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x32x32` | 0.045 ± 0.002 | - | unsupported | - | 0.046 ± 0.001 | 0.049 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x64x24` | 0.032 ± 0.001 | - | unsupported | - | 0.038 ± 0.001 | 0.042 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | unsupported | - | 0.009 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.001 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | unsupported | - | 0.018 ± 0.002 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x8x8` | 0.019 ± 0.000 | - | unsupported | - | 0.022 ± 0.001 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x128x128` | 7.331 ± 0.211 | - | unsupported | - | 6.853 ± 0.072 | 6.460 ± 0.072 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x32x32` | 0.335 ± 0.007 | - | unsupported | - | 0.319 ± 0.008 | 0.361 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x4x4` | 0.013 ± 0.000 | - | unsupported | - | 0.016 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x8x8` | 0.036 ± 0.000 | - | unsupported | - | 0.036 ± 0.001 | 0.045 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.388 ± 0.012 | - | unsupported | - | 0.350 ± 0.009 | 0.507 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 0.539 ± 0.011 | - | unsupported | - | 1.431 ± 0.016 | 1.061 ± 0.174 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.444 ± 0.016 | - | unsupported | - | 5.126 ± 0.037 | 2.630 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 0.984 ± 0.009 | - | unsupported | - | 0.968 ± 0.020 | 1.010 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.051 ± 0.002 | - | unsupported | - | 0.054 ± 0.003 | 0.052 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.040 ± 0.002 | - | unsupported | - | 0.047 ± 0.002 | 0.057 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.009 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | - | 0.013 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | unsupported | - | 0.016 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | unsupported | - | 0.015 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.023 ± 0.000 | - | unsupported | - | 0.020 ± 0.000 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 2.481 ± 0.005 | - | unsupported | - | 7.501 ± 0.013 | 8.399 ± 0.177 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.120 ± 0.002 | - | unsupported | - | 0.380 ± 0.057 | 0.262 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.013 ± 0.000 | - | unsupported | - | 0.022 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.042 ± 0.002 | - | unsupported | - | 0.035 ± 0.000 | 0.045 ± 0.002 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.961 ± 0.014 | - | unsupported | - | 0.852 ± 0.004 | 2.742 ± 0.075 | 2.087 ± 0.068 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.079 ± 0.000 | - | unsupported | - | 0.038 ± 0.001 | 0.091 ± 0.005 | 0.104 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.137 ± 0.001 | - | unsupported | - | 0.056 ± 0.001 | 0.135 ± 0.002 | 0.170 ± 0.011 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.347 ± 0.017 | - | unsupported | - | 0.182 ± 0.002 | 0.352 ± 0.003 | 0.638 ± 0.016 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.451 ± 0.013 | - | unsupported | - | 0.387 ± 0.009 | 0.808 ± 0.033 | 2.120 ± 0.190 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.116 ± 0.005 | - | unsupported | - | 0.041 ± 0.003 | 0.085 ± 0.004 | 0.078 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.204 ± 0.012 | - | unsupported | - | 0.053 ± 0.006 | 0.142 ± 0.003 | 0.134 ± 0.006 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.197 ± 0.028 | - | unsupported | - | 0.121 ± 0.001 | 0.389 ± 0.009 | 0.573 ± 0.018 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.456 ± 0.020 | - | unsupported | - | 0.285 ± 0.009 | 0.582 ± 0.021 | 0.293 ± 0.011 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.036 ± 0.000 | - | unsupported | - | 0.027 ± 0.000 | 0.145 ± 0.002 | 0.048 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.045 ± 0.000 | - | unsupported | - | 0.034 ± 0.000 | 0.174 ± 0.012 | 0.076 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.149 ± 0.001 | - | unsupported | - | 0.129 ± 0.000 | 0.271 ± 0.013 | 0.138 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.226 ± 0.012 | - | unsupported | - | 0.365 ± 0.010 | 0.695 ± 0.046 | 0.337 ± 0.013 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.055 ± 0.002 | - | unsupported | - | 0.046 ± 0.001 | 0.154 ± 0.005 | 0.049 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.069 ± 0.002 | - | unsupported | - | 0.060 ± 0.002 | 0.187 ± 0.003 | 0.085 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.099 ± 0.002 | - | unsupported | - | 0.161 ± 0.007 | 0.294 ± 0.019 | 0.162 ± 0.006 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.243 ± 0.010 | - | 0.240 ± 0.010 | - | 0.158 ± 0.002 | 0.281 ± 0.018 | 0.203 ± 0.044 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.039 ± 0.020 | - | 0.029 ± 0.001 | - | 0.049 ± 0.000 | 0.060 ± 0.001 | 0.041 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.033 ± 0.000 | - | 0.034 ± 0.000 | - | 0.060 ± 0.001 | 0.075 ± 0.001 | 0.056 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.092 ± 0.003 | - | 0.097 ± 0.002 | - | 0.093 ± 0.001 | 0.123 ± 0.001 | 0.091 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.111 ± 0.004 | - | 0.112 ± 0.007 | - | 0.184 ± 0.011 | 0.350 ± 0.062 | 0.242 ± 0.015 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.041 ± 0.002 | - | 0.042 ± 0.002 | - | 0.077 ± 0.002 | 0.067 ± 0.001 | 0.044 ± 0.008 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.033 ± 0.000 | - | 0.051 ± 0.002 | - | 0.091 ± 0.002 | 0.086 ± 0.001 | 0.065 ± 0.006 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.051 ± 0.000 | - | 0.053 ± 0.002 | - | 0.118 ± 0.002 | 0.148 ± 0.010 | 0.116 ± 0.008 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 1 | `1536x1536` | 17.923 ± 0.371 | - | 19.558 ± 0.803 | - | 58.525 ± 1.426 | 58.880 ± 1.085 | 38.878 ± 6.945 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 10.648 ± 0.078 | - | 10.754 ± 0.283 | - | 22.710 ± 0.783 | 48.978 ± 8.015 | 31.453 ± 5.319 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 1 | `1024x1024` | 12.020 ± 0.490 | - | 9.568 ± 0.319 | - | 22.129 ± 0.586 | 15.701 ± 0.657 | 13.552 ± 0.210 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 8.743 ± 0.178 | - | 5.700 ± 1.081 | - | 9.279 ± 0.094 | 10.146 ± 0.934 | 7.586 ± 0.566 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 1 | `160x160` | 5.044 ± 0.088 | - | 4.897 ± 0.058 | - | 6.225 ± 0.110 | 5.526 ± 0.075 | 6.038 ± 2.911 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 6.143 ± 0.302 | - | 6.061 ± 0.088 | - | 7.166 ± 0.175 | 8.990 ± 0.933 | 7.344 ± 0.224 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 1 | `192x192` | 6.389 ± 0.162 | - | 6.303 ± 0.033 | - | 6.742 ± 0.078 | 6.897 ± 0.059 | 7.107 ± 0.075 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 7.953 ± 0.134 | - | 7.819 ± 0.217 | - | 8.107 ± 0.164 | 10.429 ± 0.333 | 9.108 ± 0.165 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 1 | `512x512` | 8.917 ± 0.045 | - | 9.204 ± 0.128 | - | 14.151 ± 0.155 | 23.935 ± 0.669 | 9.753 ± 0.896 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 8.263 ± 0.069 | - | 8.386 ± 0.093 | - | 11.831 ± 0.125 | 24.989 ± 3.053 | 8.894 ± 0.084 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `256x128` | 0.167 ± 0.002 | 0.167 ± 0.003 | unsupported | - | 0.407 ± 0.003 | 0.507 ± 0.037 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `768x384` | 2.994 ± 0.119 | 2.903 ± 0.063 | unsupported | - | 6.888 ± 0.342 | 5.782 ± 0.185 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.189 ± 0.005 | 0.195 ± 0.013 | unsupported | - | 0.362 ± 0.006 | 0.788 ± 1.797 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 2.140 ± 0.068 | 2.257 ± 0.065 | unsupported | - | 4.132 ± 0.022 | 6.466 ± 0.182 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 1 | `768x768` | 16.720 ± 0.216 | - | 17.216 ± 0.555 | - | 35.077 ± 0.365 | 24.386 ± 0.099 | 18.093 ± 0.361 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 9.255 ± 0.287 | - | 9.207 ± 0.113 | - | 17.914 ± 0.102 | 15.851 ± 0.698 | 11.031 ± 1.261 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 1 | `768x384,rhs=16` | - | 8.098 ± 0.081 | 7.896 ± 0.060 | - | 7.434 ± 0.223 | 38.293 ± 1.560 | 4.671 ± 0.108 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 5.495 ± 0.107 | 5.274 ± 0.067 | - | 4.893 ± 0.126 | 37.503 ± 0.861 | 4.419 ± 0.149 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 1 | `1024x1024` | 12.160 ± 0.262 | - | 11.818 ± 0.198 | - | 30.482 ± 0.551 | 23.810 ± 0.409 | 19.037 ± 11.664 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 8.766 ± 0.250 | - | 8.691 ± 0.170 | - | 12.959 ± 0.198 | 19.985 ± 9.825 | 15.224 ± 13.526 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 1 | `2048x2048` | 0.818 ± 0.051 | - | 0.802 ± 0.073 | - | 1.123 ± 0.100 | 3.811 ± 0.087 | 2.626 ± 0.050 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.297 ± 0.026 | - | 0.338 ± 0.060 | - | 0.996 ± 0.036 | 2.697 ± 0.390 | 2.574 ± 0.016 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 1 | `512x256` | 8.860 ± 0.282 | - | 8.646 ± 0.226 | - | 16.676 ± 0.591 | 12.791 ± 0.256 | 13.121 ± 0.302 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 9.422 ± 0.205 | - | 9.102 ± 0.157 | - | 13.342 ± 0.195 | 13.992 ± 1.272 | 12.172 ± 0.971 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 1 | `512x256` | 8.628 ± 0.129 | - | 8.628 ± 0.096 | - | 16.537 ± 0.306 | 12.640 ± 0.300 | 12.891 ± 0.362 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 9.278 ± 0.122 | - | 9.321 ± 0.101 | - | 13.172 ± 6.897 | 14.425 ± 0.618 | 12.196 ± 0.298 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `256x128` | 0.676 ± 0.014 | 0.719 ± 0.015 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `768x384` | 13.736 ± 0.649 | 13.385 ± 0.372 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.594 ± 0.034 | 0.587 ± 0.009 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 8.175 ± 1.148 | 8.186 ± 0.932 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `256x128` | 0.672 ± 0.025 | 0.719 ± 0.005 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `768x384` | 13.602 ± 0.380 | 13.615 ± 0.446 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.603 ± 0.038 | 0.580 ± 0.018 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 8.162 ± 0.314 | 7.947 ± 0.784 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 1 | `1024x1024` | 11.737 ± 0.451 | - | 9.644 ± 0.263 | - | 22.296 ± 0.762 | 15.189 ± 0.318 | 13.609 ± 0.592 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 9.106 ± 0.444 | - | 5.805 ± 0.088 | - | 9.295 ± 0.102 | 9.397 ± 0.101 | 7.548 ± 0.334 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 1 | `768x384` | - | 28.250 ± 0.296 | 27.798 ± 0.691 | - | 50.237 ± 0.621 | 40.254 ± 0.526 | 41.322 ± 8.317 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 17.491 ± 0.218 | 17.219 ± 0.743 | - | 30.293 ± 0.530 | 35.049 ± 1.002 | 38.131 ± 2.249 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 1 | `4096x4096,rhs=64` | 15.678 ± 0.234 | - | 15.487 ± 0.234 | - | 26.655 ± 0.522 | 124.140 ± 0.972 | 19.872 ± 0.441 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 9.627 ± 0.223 | - | 9.285 ± 0.108 | - | 19.055 ± 0.197 | 107.961 ± 5.600 | 12.958 ± 0.794 | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `1024x64` | 0.053 ± 0.001 | 0.053 ± 0.002 | 0.053 ± 0.001 | 1 | 0.083 ± 0.001 | 0.032 ± 0.003 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `4096x256` | 0.807 ± 0.016 | 0.847 ± 0.017 | 0.843 ± 0.017 | 1 | 1.276 ± 0.015 | 1.167 ± 0.037 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.035 ± 0.002 | 0.036 ± 0.001 | 0.037 ± 0.000 | 1 | 0.057 ± 0.056 | 0.026 ± 0.001 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.373 ± 0.007 | 0.370 ± 0.002 | 0.372 ± 0.010 | 1 | 0.751 ± 0.011 | 0.840 ± 0.129 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `1024x64` | 0.025 ± 0.001 | 0.025 ± 0.000 | 0.026 ± 0.000 | 1 | 0.024 ± 0.001 | 0.177 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `4096x256` | 0.396 ± 0.005 | 0.407 ± 0.003 | 0.405 ± 0.022 | 1 | 1.023 ± 0.044 | 2.141 ± 0.044 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.022 ± 0.000 | 0.022 ± 0.006 | 0.024 ± 0.002 | 1 | 0.071 ± 0.004 | 0.113 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.194 ± 0.002 | 0.207 ± 0.089 | 0.202 ± 0.007 | 1 | 0.382 ± 0.005 | 0.899 ± 0.097 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `1024x64` | 0.090 ± 0.001 | 0.089 ± 0.001 | 0.090 ± 0.000 | 1 | 0.095 ± 0.001 | 0.142 ± 0.004 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `4096x256` | 1.394 ± 0.024 | 1.407 ± 0.023 | 1.414 ± 0.035 | 1 | 2.181 ± 0.053 | 1.563 ± 0.023 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.045 ± 0.009 | 0.045 ± 0.004 | 0.045 ± 0.000 | 1 | 0.056 ± 0.001 | 0.100 ± 0.007 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 0.564 ± 0.009 | 0.558 ± 0.009 | 0.553 ± 0.025 | 1 | 0.764 ± 0.034 | 0.872 ± 0.084 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.028 ± 0.000 | 0.028 ± 0.001 | 0.093 ± 0.001 | 11 | 0.080 ± 0.001 | 0.144 ± 0.004 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.326 ± 0.001 | 0.334 ± 0.005 | 0.518 ± 0.017 | 11 | 0.754 ± 0.021 | 1.567 ± 0.076 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.023 ± 0.001 | 0.024 ± 0.001 | 0.111 ± 0.004 | 11 | 0.054 ± 0.002 | 0.134 ± 0.009 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.136 ± 0.005 | 0.139 ± 0.006 | 0.559 ± 0.018 | 11 | 0.550 ± 0.007 | 1.009 ± 0.033 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.025 ± 0.003 | 0.026 ± 0.001 | 0.041 ± 0.003 | 11 | 0.165 ± 0.005 | 0.129 ± 0.006 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.544 ± 0.028 | 0.687 ± 0.131 | 0.489 ± 0.028 | 11 | 1.226 ± 0.039 | 1.478 ± 0.041 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.030 ± 0.004 | 0.032 ± 0.001 | 0.096 ± 0.019 | 11 | 0.180 ± 0.018 | 0.126 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.247 ± 0.005 | 0.253 ± 0.021 | 0.375 ± 0.018 | 11 | 1.357 ± 0.100 | 0.935 ± 0.031 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.074 ± 0.001 | 0.075 ± 0.001 | 0.131 ± 0.001 | 10 | 0.037 ± 0.001 | 0.210 ± 0.003 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.876 ± 0.005 | 0.867 ± 0.010 | 0.967 ± 0.011 | 10 | 0.531 ± 0.004 | 2.664 ± 0.084 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.048 ± 0.001 | 0.048 ± 0.001 | 0.133 ± 0.004 | 10 | 0.037 ± 0.002 | 0.195 ± 0.003 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.386 ± 0.004 | 0.387 ± 0.012 | 0.670 ± 0.029 | 10 | 0.447 ± 0.019 | 1.629 ± 0.089 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.060 ± 0.005 | 0.058 ± 0.005 | 0.055 ± 0.001 | 10 | 0.038 ± 0.004 | 0.158 ± 0.003 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.940 ± 0.027 | 0.968 ± 0.018 | 0.697 ± 0.020 | 10 | 0.693 ± 0.012 | 1.812 ± 0.043 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.039 ± 0.001 | 0.039 ± 0.001 | 0.107 ± 0.000 | 10 | 0.086 ± 0.003 | 0.143 ± 0.003 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.405 ± 0.006 | 0.412 ± 0.014 | 0.474 ± 0.372 | 10 | 0.549 ± 0.006 | 1.036 ± 0.053 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.128 ± 0.003 | 0.128 ± 0.002 | 0.170 ± 0.007 | 13 | unsupported | 0.220 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 1.881 ± 0.014 | 1.874 ± 0.020 | 1.405 ± 0.027 | 13 | unsupported | 3.397 ± 0.073 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.074 ± 0.001 | 0.074 ± 0.005 | 0.182 ± 0.005 | 13 | unsupported | 0.218 ± 0.010 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.862 ± 0.011 | 0.858 ± 0.013 | 1.057 ± 0.052 | 13 | unsupported | 2.149 ± 0.155 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.113 ± 0.003 | 0.113 ± 0.002 | 0.074 ± 0.004 | 13 | unsupported | 0.166 ± 0.010 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.945 ± 0.024 | 1.915 ± 0.031 | 1.042 ± 0.068 | 13 | unsupported | 2.727 ± 0.126 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.074 ± 0.002 | 0.074 ± 0.003 | 0.153 ± 0.004 | 13 | unsupported | 0.169 ± 0.005 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.906 ± 0.012 | 0.893 ± 0.040 | 0.669 ± 0.077 | 13 | unsupported | 1.621 ± 0.082 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.009 ± 0.001 | 0.010 ± 0.000 | 0.010 ± 0.003 | 3 | 0.009 ± 0.000 | 0.034 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.075 ± 0.001 | 0.070 ± 0.001 | 0.077 ± 0.007 | 3 | 0.047 ± 0.003 | 0.221 ± 0.007 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.018 ± 0.000 | 0.019 ± 0.000 | 0.019 ± 0.001 | 3 | 0.009 ± 0.000 | 0.027 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.060 ± 0.007 | 0.062 ± 0.006 | 0.052 ± 0.005 | 3 | 0.046 ± 0.017 | 0.144 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.002 | 3 | 0.010 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.066 ± 0.008 | 0.085 ± 0.005 | 0.070 ± 0.005 | 3 | 0.154 ± 0.001 | 0.141 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.018 ± 0.000 | 0.018 ± 0.001 | 0.019 ± 0.000 | 3 | 0.013 ± 0.003 | 0.021 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.063 ± 0.007 | 0.058 ± 0.003 | 0.060 ± 0.004 | 3 | 0.083 ± 0.007 | 0.100 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.015 ± 0.002 | 0.015 ± 0.003 | 0.048 ± 0.002 | 7 | 0.030 ± 0.003 | 0.149 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.200 ± 0.004 | 0.200 ± 0.008 | 0.272 ± 0.031 | 7 | 0.367 ± 0.018 | 1.632 ± 0.021 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.020 ± 0.001 | 0.020 ± 0.001 | 0.059 ± 0.003 | 7 | 0.068 ± 0.003 | 0.125 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.104 ± 0.008 | 0.104 ± 0.035 | 0.302 ± 0.052 | 7 | 0.443 ± 0.014 | 1.010 ± 0.058 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.014 ± 0.003 | 0.014 ± 0.003 | 0.022 ± 0.002 | 7 | 0.113 ± 0.003 | 0.143 ± 0.007 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.388 ± 0.010 | 0.402 ± 0.028 | 0.265 ± 0.011 | 7 | 0.913 ± 0.009 | 1.571 ± 0.040 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.024 ± 0.001 | 0.025 ± 0.001 | 0.049 ± 0.001 | 7 | 0.187 ± 0.045 | 0.123 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.176 ± 0.013 | 0.178 ± 0.011 | 0.193 ± 0.010 | 7 | 1.828 ± 0.042 | 0.937 ± 0.050 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `1024x64` | 0.018 ± 0.000 | 0.018 ± 0.000 | 0.019 ± 0.000 | 1 | 0.020 ± 0.002 | 0.140 ± 0.007 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `4096x256` | 0.278 ± 0.002 | 0.294 ± 0.004 | 0.297 ± 0.002 | 1 | 1.043 ± 0.011 | 1.373 ± 0.020 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.019 ± 0.000 | 0.019 ± 0.001 | 0.020 ± 0.001 | 1 | 0.050 ± 0.000 | 0.103 ± 0.004 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.143 ± 0.002 | 0.150 ± 0.004 | 0.148 ± 0.003 | 1 | 0.374 ± 0.020 | 0.846 ± 0.132 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `1024x64` | 0.019 ± 0.001 | 0.018 ± 0.000 | 0.019 ± 0.001 | 1 | 0.021 ± 0.001 | 0.142 ± 0.008 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `4096x256` | 0.299 ± 0.004 | 0.302 ± 0.005 | 0.311 ± 0.005 | 1 | 1.030 ± 0.033 | 1.407 ± 0.036 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.019 ± 0.000 | 0.020 ± 0.001 | 0.021 ± 0.000 | 1 | 0.065 ± 0.005 | 0.102 ± 0.002 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.152 ± 0.009 | 0.153 ± 0.001 | 0.156 ± 0.004 | 1 | 0.376 ± 0.028 | 0.812 ± 0.027 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.031 ± 0.003 | 0.027 ± 0.002 | 0.146 ± 0.003 | 9 | 0.045 ± 0.001 | 0.202 ± 0.004 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.412 ± 0.007 | 0.362 ± 0.007 | 1.047 ± 0.040 | 9 | 0.596 ± 0.005 | 2.579 ± 0.085 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.026 ± 0.001 | 0.026 ± 0.001 | 0.131 ± 0.002 | 9 | 0.040 ± 0.002 | 0.197 ± 0.005 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.193 ± 0.004 | 0.197 ± 0.009 | 0.749 ± 0.051 | 9 | 0.225 ± 0.028 | 1.622 ± 0.052 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.032 ± 0.008 | 0.032 ± 0.006 | 0.054 ± 0.002 | 9 | 0.087 ± 0.001 | 0.151 ± 0.006 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.572 ± 0.009 | 0.571 ± 0.018 | 0.725 ± 0.036 | 9 | 1.794 ± 0.038 | 1.791 ± 0.036 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.030 ± 0.001 | 0.031 ± 0.002 | 0.109 ± 0.037 | 9 | 0.087 ± 0.002 | 0.137 ± 0.005 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.276 ± 0.004 | 0.248 ± 0.027 | 0.457 ± 0.023 | 9 | 0.649 ± 0.037 | 1.061 ± 0.099 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `1024x64` | 0.078 ± 0.002 | 0.079 ± 0.001 | 0.079 ± 0.001 | 1 | 0.085 ± 0.001 | 0.259 ± 0.002 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `4096x256` | 1.250 ± 0.018 | 1.264 ± 0.012 | 1.263 ± 0.012 | 1 | 2.120 ± 0.025 | 3.523 ± 0.095 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.042 ± 0.001 | 0.043 ± 0.010 | 0.044 ± 0.001 | 1 | 0.109 ± 0.002 | 0.171 ± 0.004 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 0.516 ± 0.005 | 0.510 ± 0.145 | 0.509 ± 0.003 | 1 | 0.723 ± 0.005 | 1.924 ± 0.364 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.456 ± 0.006 | 0.482 ± 0.007 | 0.472 ± 0.008 | 43 | 0.224 ± 0.003 | 0.147 ± 0.007 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 8.276 ± 0.240 | 8.572 ± 0.107 | 8.875 ± 0.595 | 49 | 5.192 ± 0.089 | 1.405 ± 0.029 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.397 ± 0.017 | 0.408 ± 0.011 | 0.396 ± 0.010 | 43 | 0.224 ± 0.009 | 0.112 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 5.779 ± 0.072 | 5.917 ± 0.230 | 5.891 ± 0.167 | 49 | 2.075 ± 0.132 | 0.827 ± 0.009 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.491 ± 0.008 | 0.496 ± 0.013 | 0.487 ± 0.015 | 43 | 0.309 ± 0.004 | 0.189 ± 0.007 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 8.564 ± 0.296 | 9.081 ± 0.311 | 8.875 ± 0.381 | 49 | 5.649 ± 0.074 | 2.257 ± 0.078 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.395 ± 0.022 | 0.405 ± 0.018 | 0.396 ± 0.055 | 43 | 0.326 ± 0.006 | 0.131 ± 0.005 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 5.883 ± 0.258 | 5.828 ± 0.655 | 5.877 ± 0.391 | 49 | 2.212 ± 0.055 | 1.117 ± 0.238 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 1 | `33554432` | 20.405 ± 1.617 | - | unsupported | - | 22.148 ± 1.147 | - | 20.583 ± 0.279 | 76.785 ± 1.655 |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 18.812 ± 0.316 | - | unsupported | - | 17.672 ± 0.246 | - | 22.392 ± 0.887 | 29.856 ± 0.767 |
| cpu/output_reuse | `conj_into` | - | c64 | 1 | `16777216` | 14.729 ± 0.959 | - | unsupported | - | 14.876 ± 0.755 | - | 14.477 ± 0.746 | 14.632 ± 0.199 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 12.894 ± 0.270 | - | unsupported | - | 12.229 ± 0.276 | - | 15.164 ± 0.386 | 15.365 ± 1.258 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 1 | `33554432` | 13.322 ± 0.390 | - | unsupported | - | 15.631 ± 0.733 | - | 13.756 ± 0.437 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 12.961 ± 0.770 | - | unsupported | - | 12.393 ± 0.382 | - | 13.543 ± 0.168 | - |
| cpu/output_reuse | `div_into` | - | f64 | 1 | `33554432` | 20.719 ± 0.571 | - | unsupported | - | 22.185 ± 0.910 | - | 20.988 ± 0.519 | 77.242 ± 1.517 |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 18.503 ± 0.508 | - | unsupported | - | 17.433 ± 0.182 | - | 23.487 ± 0.754 | 33.614 ± 3.788 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 1 | `1024x1024` | 21.174 ± 0.436 | - | unsupported | - | 45.817 ± 2.195 | - | 26.109 ± 0.488 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 12.015 ± 0.103 | - | unsupported | - | 22.612 ± 7.831 | - | 13.324 ± 0.345 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 1 | `1024x1024` | 22.834 ± 0.365 | - | unsupported | - | 43.630 ± 0.836 | - | 26.595 ± 0.445 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 11.948 ± 0.138 | - | unsupported | - | 23.193 ± 0.355 | - | 12.803 ± 0.230 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 1 | `33554432` | 20.805 ± 1.127 | - | unsupported | - | 22.303 ± 0.594 | - | 20.720 ± 0.610 | 78.521 ± 1.869 |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 19.496 ± 1.420 | - | unsupported | - | 17.640 ± 0.181 | - | 22.886 ± 1.702 | 32.250 ± 7.062 |
| cpu/output_reuse | `neg_into` | - | f64 | 1 | `33554432` | 13.998 ± 0.292 | - | unsupported | - | 15.600 ± 0.172 | - | 14.568 ± 0.227 | 66.162 ± 2.205 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 13.107 ± 0.412 | - | unsupported | - | 12.583 ± 0.327 | - | 16.296 ± 1.405 | 24.245 ± 2.813 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `256x256,rhs=16` | 0.296 ± 0.003 | unsupported | unsupported | - | 0.664 ± 0.006 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `768x768,rhs=16` | 4.544 ± 0.109 | unsupported | unsupported | - | 10.677 ± 0.226 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.280 ± 0.004 | unsupported | unsupported | - | 0.416 ± 0.003 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 2.911 ± 0.049 | unsupported | unsupported | - | 4.897 ± 0.180 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 1 | `33554432` | 20.557 ± 0.379 | - | unsupported | - | 22.179 ± 0.499 | - | 20.310 ± 0.451 | 77.541 ± 1.405 |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 18.826 ± 0.475 | - | unsupported | - | 17.451 ± 0.313 | - | 22.908 ± 0.972 | 31.388 ± 5.961 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 1 | `8192x1 -> 8192x4096` | 93.489 ± 1.347 | - | 0.001 ± 0.000 | - | 93.867 ± 3.929 | 91.668 ± 1.538 | 122.225 ± 1.036 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 37.611 ± 0.624 | - | 0.001 ± 0.000 | - | 28.745 ± 0.875 | 52.316 ± 1.560 | 117.139 ± 5.630 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 1 | `33554432` | 51.709 ± 1.188 | - | 52.781 ± 0.416 | - | 54.043 ± 2.944 | 56.708 ± 2.256 | 63.921 ± 0.955 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 19.755 ± 0.440 | - | 19.530 ± 0.621 | - | 19.764 ± 0.724 | 32.588 ± 0.701 | 64.980 ± 3.269 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 1 | `8192 -> 8192x8192` | 182.144 ± 3.313 | - | 182.074 ± 2.802 | - | 184.128 ± 4.470 | 192.823 ± 4.601 | 237.487 ± 5.937 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 59.979 ± 1.535 | - | 59.684 ± 0.950 | - | 56.755 ± 2.051 | 104.079 ± 1.597 | 231.691 ± 3.945 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 1 | `8388608x2x2 -> 8388608x2` | 48.747 ± 0.246 | - | 48.748 ± 0.831 | - | 60.389 ± 6.826 | 50.529 ± 1.254 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 17.224 ± 0.763 | - | 17.582 ± 2.841 | - | 22.690 ± 0.379 | 29.444 ± 1.485 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 1 | `33554432 -> 8192x4096` | 115.670 ± 1.123 | - | 0.001 ± 0.000 | - | 99.596 ± 2.966 | 100.120 ± 2.341 | 141.124 ± 1.507 | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 34.159 ± 0.754 | - | 0.001 ± 0.000 | - | 33.324 ± 0.544 | 39.056 ± 1.344 | 146.411 ± 6.487 | - |
| cpu/structural_shape | `transpose` | - | f64 | 1 | `4096x4096` | 75.605 ± 3.524 | - | 0.001 ± 0.000 | - | 60.534 ± 0.779 | 62.444 ± 1.598 | 177.443 ± 14.478 | 117.527 ± 0.362 |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 26.147 ± 0.660 | - | 0.001 ± 0.000 | - | 61.379 ± 1.069 | 35.881 ± 1.202 | 168.697 ± 3.355 | 49.728 ± 2.799 |
| cpu/structural_shape | `tril` | - | f64 | 1 | `4096x4096` | 49.425 ± 0.906 | - | 49.634 ± 1.644 | - | 60.116 ± 1.333 | 55.818 ± 1.713 | 75.061 ± 2.640 | - |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 17.813 ± 0.531 | - | 17.873 ± 0.516 | - | 19.254 ± 0.448 | 31.450 ± 0.710 | 73.705 ± 1.889 | - |
| cpu/structural_shape | `triu` | - | f64 | 1 | `4096x4096` | 49.408 ± 0.517 | - | 48.760 ± 0.493 | - | 56.702 ± 1.449 | 57.333 ± 2.962 | 74.583 ± 2.070 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 17.485 ± 0.420 | - | 17.548 ± 0.334 | - | 18.476 ± 1.059 | 31.990 ± 0.799 | 71.661 ± 8.510 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 1 | `33554432 -> 8192x4096` | 0.001 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 4 | `33554432 -> 8192x4096` | 0.001 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 4 | `4194304 -> 2096128` | 0.001 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | - | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | - | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Trace launch counts

Per-operation trace launch and elementwise-region counters recorded on a steady-state untimed pass.

| suite | benchmark | dtype | threads | shape | backend | launches/op | planned commands | submissions/op | planned regions (ops) | fused/op | fallback/op |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 5.685796 | 355362.25 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 2.665996 | 166624.75 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 2.724783 | 170298.94 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 4.562583 | 285161.44 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 1.591624 | 99476.50 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 1.635769 | 102235.56 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 5.010320 | 313145.00 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 2.514881 | 157180.06 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 2.524966 | 157810.38 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 4.112169 | 257010.56 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 1.518855 | 94928.44 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 1.509591 | 94349.44 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 12.543167 | 783947.94 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 11.582368 | 723898.00 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 4.605989 | 287874.31 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 4.810844 | 300677.75 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 19.442199 | 1215137.44 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 19.049035 | 1190564.69 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 10.059141 | 628696.31 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 10.174103 | 635881.44 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.119311 | 507456.94 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 6.509140 | 406821.25 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 2.676989 | 167311.81 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 2.665001 | 166562.56 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 92.518586 | 5782411.62 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 110.202567 | 6887660.44 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 47.900769 | 2993798.06 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 46.455922 | 2903495.12 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 12.611197 | 788199.81 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 5.795196 | 362199.75 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 3.020040 | 188752.50 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 3.126209 | 195388.06 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 103.455587 | 6465974.19 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 66.104804 | 4131550.25 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 34.243615 | 2140225.94 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 36.106381 | 2256648.81 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 10.819163 | 676197.69 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 11.499385 | 718711.56 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 219.776431 | 13736026.94 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 214.160165 | 13385010.31 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 9.501979 | 593873.69 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 9.394970 | 587185.62 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 130.792959 | 8174559.94 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 130.973728 | 8185858.00 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 10.744452 | 671528.25 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 11.511402 | 719462.62 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 217.631036 | 13601939.75 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 217.841810 | 13615113.12 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 9.646575 | 602910.94 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 9.286438 | 580402.38 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 130.598759 | 8162422.44 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 127.147867 | 7946741.69 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.056534 | 32133.34 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.319188 | 83112.31 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.389696 | 52964.00 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.407602 | 53243.78 |
| erf | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.369836 | 52653.69 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.334221 | 1166777.62 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.207175 | 1275896.88 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.457960 | 807245.00 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.772999 | 846624.88 |
| erf | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 6.747912 | 843489.00 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.667433 | 26053.64 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.620243 | 56566.30 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.267519 | 35429.98 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.273618 | 35525.28 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.356291 | 36817.05 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.719577 | 839947.12 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.006705 | 750838.12 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.986406 | 373300.75 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.963813 | 370476.62 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.972375 | 371546.88 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.341667 | 177213.55 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.515546 | 23680.41 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.580472 | 24694.88 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.600012 | 25000.19 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.633261 | 25519.70 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.129159 | 2141144.88 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.183552 | 1022944.00 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.165992 | 395749.00 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.259931 | 407491.38 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.243036 | 405379.50 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.246097 | 113220.27 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.552098 | 71126.53 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.419665 | 22182.27 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.421278 | 22207.47 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.526795 | 23856.17 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.193620 | 899202.50 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.056055 | 382006.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.554905 | 194363.12 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.654692 | 206836.50 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.615634 | 201954.25 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.064104 | 141626.62 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.077687 | 94963.86 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.737840 | 89653.75 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.715267 | 89301.05 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.780123 | 90314.42 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.505113 | 1563139.12 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 17.451029 | 2181378.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 11.148080 | 1393510.00 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 11.253527 | 1406690.88 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 11.310602 | 1413825.25 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.369778 | 99527.78 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.599732 | 56245.81 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.849596 | 44524.94 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.872831 | 44887.98 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.895725 | 45245.70 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.977449 | 872181.12 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.113534 | 764191.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.509374 | 563671.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.466661 | 558332.62 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.422676 | 552834.50 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.241573 | 144399.58 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.140072 | 80313.62 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.790805 | 27981.33 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.791456 | 27991.50 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.930595 | 92665.55 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.538773 | 1567346.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.030447 | 753805.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.606930 | 325866.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.674300 | 334287.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.141693 | 517711.62 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.592674 | 134260.53 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.436850 | 53700.78 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.496851 | 23388.30 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.548998 | 24203.09 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.097936 | 110905.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.074346 | 1009293.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.397437 | 549679.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.090575 | 136321.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.114842 | 139355.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.471392 | 558924.00 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.264848 | 129138.25 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.539921 | 164686.27 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.629485 | 25460.70 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.658758 | 25918.09 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.623494 | 40992.09 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.825020 | 1478127.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.804396 | 1225549.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.354320 | 544290.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.494146 | 686768.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.913324 | 489165.50 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.054977 | 125859.02 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.502377 | 179724.64 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.902896 | 29732.75 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.054100 | 32095.31 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.130595 | 95790.55 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.476749 | 934593.62 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 10.859207 | 1357400.88 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.979750 | 247468.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.022794 | 252849.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.996545 | 374568.12 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.435236 | 209925.56 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 2.340665 | 36572.89 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.730330 | 73911.41 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.795687 | 74932.61 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 8.385258 | 131019.66 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 21.312069 | 2664008.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.249637 | 531204.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.005605 | 875700.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.932737 | 866592.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.732347 | 966543.38 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.492330 | 195192.66 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.348882 | 36701.28 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.065327 | 47895.73 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.049154 | 47643.03 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 8.536881 | 133388.77 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 13.034443 | 1629305.38 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.576949 | 447118.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.089869 | 386233.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.099113 | 387389.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.361030 | 670128.75 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.110844 | 157981.94 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 2.441174 | 38143.34 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.808157 | 59502.45 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.740406 | 58443.84 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.490254 | 54535.22 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.496429 | 1812053.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.544233 | 693029.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.518519 | 939814.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.744174 | 968021.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 5.573164 | 696645.50 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.140447 | 142819.48 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.496643 | 85885.05 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.518523 | 39351.92 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.477271 | 38707.36 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.870799 | 107356.23 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.290656 | 1036332.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.395694 | 549461.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.243857 | 405482.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.292318 | 411539.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.795661 | 474457.62 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.090532 | 220164.56 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.161405 | 127521.95 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 8.163739 | 127558.42 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 10.854813 | 169606.45 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 27.178816 | 3397352.00 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 15.048625 | 1881078.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 14.993192 | 1874149.00 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 11.239927 | 1404990.88 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.974727 | 218355.11 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.707134 | 73548.97 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.744110 | 74126.72 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 11.658213 | 182159.58 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 17.192480 | 2149060.00 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.892080 | 861510.00 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.866362 | 858295.25 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 8.458962 | 1057370.25 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.603207 | 165675.11 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 7.200836 | 112513.06 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 7.224992 | 112890.50 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.706584 | 73540.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 21.816330 | 2727041.25 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 15.558243 | 1944780.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 15.317094 | 1914636.75 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 8.334442 | 1041805.25 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.846618 | 169478.41 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.711040 | 73610.00 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.736628 | 74009.81 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 9.820083 | 153438.80 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 12.968184 | 1621023.00 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.247139 | 905892.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.146518 | 893314.75 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.354368 | 669296.00 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.162742 | 33792.84 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.582147 | 9096.05 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.584871 | 9138.61 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.630379 | 9849.67 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.655686 | 10245.09 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.771288 | 221411.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.377792 | 47224.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.603017 | 75377.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.560133 | 70016.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.616598 | 77074.75 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.753852 | 27403.94 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.584739 | 9136.55 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.166138 | 18220.91 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.225145 | 19142.89 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.238615 | 19353.36 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.155474 | 144434.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.371872 | 46484.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.476413 | 59551.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.499467 | 62433.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.418217 | 52277.12 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.808665 | 28260.39 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.611801 | 9559.39 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.412324 | 6442.56 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.452503 | 7070.36 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.480375 | 7505.86 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.130043 | 141255.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.232054 | 154006.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.525552 | 65694.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.682936 | 85367.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.561556 | 70194.50 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.321430 | 20647.34 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.811276 | 12676.19 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.137144 | 17767.88 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.180680 | 18448.12 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.189192 | 18581.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.798244 | 99780.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.665338 | 83167.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.507700 | 63462.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.464315 | 58039.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.482081 | 60260.12 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.519096 | 148735.88 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.916172 | 29940.19 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.948992 | 14828.00 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.988250 | 15441.41 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.040124 | 47501.94 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.058107 | 1632263.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 2.937524 | 367190.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.603977 | 200497.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.597037 | 199629.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.177681 | 272210.12 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.986304 | 124786.00 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.353582 | 68024.72 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.297864 | 20279.12 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.275481 | 19929.39 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.781235 | 59081.80 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.083690 | 1010461.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.545092 | 443136.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.834634 | 104329.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.832461 | 104057.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.412755 | 301594.38 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.134050 | 142719.53 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.204195 | 112565.55 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.887651 | 13869.55 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.909834 | 14216.16 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.390589 | 21727.95 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.565703 | 1570712.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.302842 | 912855.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.105361 | 388170.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.219882 | 402485.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.119694 | 264961.75 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.840505 | 122507.89 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.960312 | 186879.88 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.539011 | 24047.05 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.570137 | 24533.39 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.158240 | 49347.50 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.499553 | 937444.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 14.620050 | 1827506.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.411914 | 176489.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.420046 | 177505.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.545182 | 193147.75 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.958900 | 139982.81 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.273246 | 19894.47 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.128860 | 17638.44 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.131033 | 17672.39 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.186857 | 18544.64 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.987222 | 1373402.75 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.344813 | 1043101.62 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.223319 | 277914.88 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.352511 | 294063.88 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.376056 | 297007.00 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.620039 | 103438.11 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.200749 | 50011.70 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.211746 | 18933.53 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.247910 | 19498.59 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.304194 | 20378.03 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.766767 | 845845.88 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.991220 | 373902.50 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.147493 | 143436.62 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.201252 | 150156.50 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.187492 | 148436.50 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.070323 | 141723.80 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.342359 | 20974.36 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.206606 | 18853.22 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.169231 | 18269.23 |
| silu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.198744 | 18730.38 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.255852 | 1406981.50 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.242150 | 1030268.75 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.395234 | 299404.25 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.416406 | 302050.75 |
| silu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.487642 | 310955.25 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.529064 | 102016.62 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.158944 | 64983.50 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.230854 | 19232.09 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.267910 | 19811.09 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.373607 | 21462.61 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.492380 | 811547.50 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.004209 | 375526.12 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.212229 | 151528.62 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.226390 | 153298.75 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.249864 | 156233.00 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.956433 | 202444.27 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 2.894229 | 45222.33 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.973177 | 30830.89 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.728653 | 27010.20 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 9.359110 | 146236.09 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 20.629162 | 2578645.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.764312 | 595539.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.298439 | 412304.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.898283 | 362285.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 8.379370 | 1047421.25 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.585146 | 196642.91 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.535560 | 39618.12 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.677710 | 26214.22 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.682908 | 26295.44 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 8.414819 | 131481.55 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 12.972280 | 1621535.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.802205 | 225275.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.547554 | 193444.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.574713 | 196839.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.992993 | 749124.12 |
| softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.660340 | 150942.81 |
| softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.559476 | 86866.81 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.031124 | 31736.31 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.022170 | 31596.41 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.448173 | 53877.70 |
| softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.327317 | 1790914.62 |
| softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.352155 | 1794019.38 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.576781 | 572097.62 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.571794 | 571474.25 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 5.796406 | 724550.75 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.787145 | 137299.14 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.586436 | 87288.06 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.942574 | 30352.72 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.973080 | 30829.38 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.959391 | 108740.48 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.490603 | 1061325.38 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.188902 | 648612.75 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.207157 | 275894.62 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.985490 | 248186.25 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.652870 | 456608.75 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.584819 | 259137.80 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.429603 | 84837.55 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.968666 | 77635.41 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.063767 | 79121.36 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.065339 | 79145.92 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 28.181360 | 3522670.00 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 16.958065 | 2119758.12 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.998700 | 1249837.50 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.111477 | 1263934.62 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 10.106821 | 1263352.62 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.975409 | 171490.77 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.995551 | 109305.48 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.717629 | 42462.95 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.772792 | 43324.88 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.844439 | 44444.36 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.395494 | 1924436.75 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.787250 | 723406.25 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.130525 | 516315.62 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.083185 | 510398.13 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.071037 | 508879.62 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.433950 | 147405.47 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 14.310574 | 223602.72 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 29.168047 | 455750.73 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 30.874636 | 482416.19 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 30.185591 | 471649.86 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.238998 | 1404874.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 41.535924 | 5191990.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 66.208619 | 8276077.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 68.577324 | 8572165.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 71.002236 | 8875279.50 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.195192 | 112424.88 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 14.312533 | 223633.33 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 25.439617 | 397494.02 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 26.118319 | 408098.73 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 25.353000 | 396140.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.612387 | 826548.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 16.599367 | 2074920.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 46.229365 | 5778670.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 47.338006 | 5917250.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 47.127262 | 5890907.75 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.125638 | 189463.09 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 19.778945 | 309046.02 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 31.434149 | 491158.58 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 31.714236 | 495534.94 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 31.153891 | 486779.55 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.055179 | 2256897.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 45.191987 | 5648998.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 68.508932 | 8563616.50 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 72.647507 | 9080938.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 71.001295 | 8875161.88 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.401391 | 131271.73 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 20.876505 | 326195.39 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 25.298820 | 395294.06 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 25.950462 | 405475.97 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 25.344337 | 396005.27 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.938059 | 1117257.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 17.694081 | 2211760.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 47.061835 | 5882729.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 46.624243 | 5828030.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 47.019782 | 5877472.75 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 10.616605 | 663537.81 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 4.736921 | 296057.56 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 170.830173 | 10676885.81 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 72.697436 | 4543589.75 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 6.659772 | 416235.75 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 4.477265 | 279829.06 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 78.359905 | 4897494.06 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 46.576066 | 2911004.12 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.017065 | 1066.56 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001522 | 95.12 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.017876 | 1117.25 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001693 | 105.81 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000120 | 7.50 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.016044 | 1002.75 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.008542 | 533.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000380 | 23.75 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.016765 | 1047.81 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.009103 | 568.94 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000241 | 15.06 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.016474 | 1029.62 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.007711 | 481.94 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000380 | 23.75 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.016894 | 1055.88 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.008923 | 557.69 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000081 | 5.06 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.015403 | 962.69 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.004687 | 292.94 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000081 | 5.06 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.015232 | 952.00 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.004978 | 311.12 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 15.351 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/norm_fro` (c64, threads=4, shape=`2048x1536`): `tenferro-direct` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 7.162 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 14.4x faster than the slowest successful cell (`julia-base`, 66.676 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 14.1x faster than the slowest successful cell (`julia-base`, 66.676 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=1, shape=`8388608`): `tenferro-direct` is 12.3x faster than the slowest successful cell (`strided-jl`, 64.139 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=1, shape=`8388608`): `tenferro-trace` is 12.2x faster than the slowest successful cell (`strided-jl`, 64.139 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 17.7x faster than the slowest successful cell (`julia-base`, 52.234 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 17.9x faster than the slowest successful cell (`julia-base`, 52.234 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 13.3x faster than the slowest successful cell (`julia-base`, 63.149 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 13.0x faster than the slowest successful cell (`julia-base`, 63.149 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 13.3x faster than the slowest successful cell (`julia-base`, 33.558 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 13.1x faster than the slowest successful cell (`julia-base`, 33.558 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `pytorch-cpu` is 10.7x faster than the slowest successful cell (`julia-base`, 121.183 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=1, shape=`8388608`): `tenferro-direct` is 13.5x faster than the slowest successful cell (`jax-cpu`, 101.432 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=1, shape=`8388608`): `tenferro-trace` is 13.4x faster than the slowest successful cell (`jax-cpu`, 101.432 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 17.5x faster than the slowest successful cell (`julia-base`, 64.142 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 17.0x faster than the slowest successful cell (`julia-base`, 64.142 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=1, shape=`1048576+1048576`): `pytorch-cpu` is 12.0x faster than the slowest successful cell (`julia-base`, 6.840 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=1, shape=`1048576+1048576`): `tenferro-direct` is 11.6x faster than the slowest successful cell (`julia-base`, 6.840 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=1, shape=`1048576+1048576`): `tenferro-trace` is 11.1x faster than the slowest successful cell (`julia-base`, 6.840 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 12.8x faster than the slowest successful cell (`julia-base`, 7.401 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 15.6x faster than the slowest successful cell (`julia-base`, 7.401 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 15.3x faster than the slowest successful cell (`julia-base`, 5.877 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 18.8x faster than the slowest successful cell (`julia-base`, 5.877 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 21.3x faster than the slowest successful cell (`julia-base`, 5.877 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 20.1x faster than the slowest successful cell (`julia-base`, 5.877 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 7932.8x faster than the slowest successful cell (`julia-base`, 8.504 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `jax-cpu` is 11.2x faster than the slowest successful cell (`julia-base`, 8.806 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 12.8x faster than the slowest successful cell (`julia-base`, 8.806 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 13.7x faster than the slowest successful cell (`julia-base`, 8.806 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 6372.0x faster than the slowest successful cell (`julia-base`, 8.806 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 12.7x faster than the slowest successful cell (`jax-cpu`, 0.024 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-direct` is 11.2x faster than the slowest successful cell (`jax-cpu`, 107.961 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`jax-cpu`, 107.961 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_contiguous_axis` (f32, threads=1, shape=`1024x64`): `tenferro-direct` is 10.0x faster than the slowest successful cell (`jax-cpu`, 0.149 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=1, shape=`1024x64`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`jax-cpu`, 0.143 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=1, shape=`1024x64`): `tenferro-eager` is 10.0x faster than the slowest successful cell (`jax-cpu`, 0.143 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 1.828 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-eager` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 1.828 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 118435.2x faster than the slowest successful cell (`julia-base`, 122.225 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 84760.8x faster than the slowest successful cell (`julia-base`, 117.139 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 138221.0x faster than the slowest successful cell (`julia-base`, 141.124 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 105941.5x faster than the slowest successful cell (`julia-base`, 146.411 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 180879.4x faster than the slowest successful cell (`julia-base`, 177.443 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 128579.8x faster than the slowest successful cell (`julia-base`, 168.697 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 11.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 125.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 43.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 68.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 44.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 192.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 190.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 15642.7 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 156.4x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 12133.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 30.3x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 260111.9 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2601.1x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 194236.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 485.6x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 262914.3 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2629.1x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 194236.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 485.6x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 136817.3 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1368.2x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 102300.1 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 255.8x faster than the bound.
