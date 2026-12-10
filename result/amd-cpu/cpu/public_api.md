# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261210_185740/run.yaml`
- Timestamp: `2026-12-10T18:57:40.530080+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261210_185740`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

## CPU Information

- Model: `AMD EPYC 7763 64-Core Processor`
- Vendor: `AuthenticAMD`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1020-azure-x86_64-with-glibc2.39`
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

- CSV: `data/results/amd-cpu/cpu/public_api/20261210_185740/cpu_public_api_t1_20261210_185740.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261210_185740/cpu_public_api_t4_20261210_185740.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 1 | `448x448` | 3.703 ± 0.059 | - | 3.584 ± 0.008 | 4.538 ± 0.048 | 3.807 ± 0.015 | 3.755 ± 0.496 | - |
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 2.548 ± 0.062 | - | 2.582 ± 0.021 | 2.347 ± 0.913 | 3.994 ± 4.416 | 6.557 ± 3.092 | - |
| cpu/complex | `conj` | c64 | 1 | `16777216` | 129.914 ± 4.774 | - | 129.615 ± 2.920 | 121.753 ± 2.544 | 130.136 ± 2.282 | 149.628 ± 3.492 | 151.795 ± 2.766 |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 41.827 ± 0.990 | - | 41.694 ± 1.110 | 41.744 ± 0.841 | 66.087 ± 1.919 | 149.050 ± 2.397 | 61.999 ± 0.539 |
| cpu/complex | `div` | c64 | 1 | `8388608` | 107.001 ± 1.974 | - | 113.363 ± 2.127 | 95.275 ± 1.400 | 96.784 ± 1.498 | 135.215 ± 5.418 | 140.115 ± 2.102 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 44.421 ± 0.923 | - | 43.631 ± 0.716 | 31.431 ± 1.955 | 49.017 ± 0.499 | 132.549 ± 10.648 | 62.083 ± 3.425 |
| cpu/complex | `dot_general` | c64 | 1 | `640x640` | 46.798 ± 0.542 | - | 47.044 ± 0.316 | 42.070 ± 0.156 | 66.986 ± 0.346 | 46.759 ± 0.257 | - |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 23.694 ± 0.263 | - | 23.689 ± 0.095 | 28.937 ± 0.126 | 29.435 ± 0.645 | 23.683 ± 0.416 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 1 | `640x640` | 47.244 ± 0.213 | - | unsupported | 42.520 ± 0.180 | 67.252 ± 0.574 | 47.240 ± 5.050 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 23.691 ± 0.167 | - | unsupported | 29.283 ± 1.335 | 29.705 ± 2.045 | 27.372 ± 4.334 | - |
| cpu/complex | `eig` | c64 | 1 | `112x112` | 7.455 ± 0.034 | - | 7.507 ± 0.058 | 11.521 ± 0.034 | 11.864 ± 0.045 | 11.901 ± 0.176 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 10.352 ± 0.052 | - | 10.311 ± 0.029 | 13.986 ± 0.026 | 17.646 ± 0.895 | 17.942 ± 0.093 | - |
| cpu/complex | `exp` | c64 | 1 | `4194304` | 71.151 ± 0.255 | - | 71.419 ± 4.480 | 108.162 ± 1.166 | 105.488 ± 2.710 | 88.041 ± 20.983 | 84.436 ± 4.782 |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 31.473 ± 0.400 | - | 31.045 ± 0.067 | 42.899 ± 0.473 | 52.446 ± 0.201 | 84.890 ± 11.579 | 38.373 ± 1.279 |
| cpu/complex | `log` | c64 | 1 | `4194304` | 115.976 ± 0.210 | - | 115.873 ± 0.699 | 153.394 ± 0.784 | 177.294 ± 1.126 | 152.707 ± 0.972 | 157.712 ± 6.558 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 49.748 ± 0.790 | - | 49.561 ± 0.502 | 63.559 ± 0.443 | 72.552 ± 1.904 | 148.842 ± 3.239 | 63.829 ± 12.905 |
| cpu/complex | `mul` | c64 | 1 | `8388608` | 73.044 ± 1.869 | - | 72.544 ± 2.130 | 69.802 ± 0.448 | 72.074 ± 1.854 | 80.843 ± 0.696 | 81.327 ± 2.988 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 25.657 ± 0.524 | - | 24.479 ± 1.395 | 23.596 ± 0.531 | 36.149 ± 0.612 | 78.678 ± 0.573 | 35.736 ± 2.531 |
| cpu/complex | `norm_fro` | c64 | 1 | `2048x1536` | 2.272 ± 0.036 | - | 20.923 ± 0.112 | 24.260 ± 0.131 | 15.962 ± 0.144 | 4.251 ± 0.039 | - |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 1.113 ± 0.106 | - | 9.409 ± 0.629 | 11.233 ± 0.034 | 2.353 ± 0.506 | 4.221 ± 0.074 | - |
| cpu/complex | `qr` | c64 | 1 | `256x256` | 7.485 ± 0.018 | - | 7.415 ± 0.049 | 9.673 ± 0.029 | 7.566 ± 0.034 | 9.062 ± 0.266 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 4.461 ± 0.036 | - | 4.480 ± 0.047 | 5.654 ± 0.050 | 6.849 ± 0.154 | 9.201 ± 4.556 | - |
| cpu/complex | `solve` | c64 | 1 | `384x384,rhs=8` | 4.524 ± 0.019 | - | 4.605 ± 0.043 | 5.541 ± 0.065 | 5.040 ± 0.014 | 4.973 ± 0.089 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 3.325 ± 0.921 | - | 3.208 ± 0.034 | 3.592 ± 0.090 | 4.664 ± 0.148 | 4.667 ± 0.412 | - |
| cpu/complex | `svd` | c64 | 1 | `160x160` | 6.424 ± 0.044 | - | 6.473 ± 0.065 | 7.649 ± 0.063 | 5.440 ± 0.068 | 5.448 ± 0.135 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 6.471 ± 0.046 | - | 6.658 ± 0.141 | 5.871 ± 0.064 | 5.989 ± 0.150 | 6.959 ± 0.405 | - |
| cpu/complex | `tensordot` | c64 | 1 | `640x640` | 47.069 ± 0.688 | - | 46.594 ± 0.176 | 42.293 ± 0.240 | 66.762 ± 0.289 | 44.086 ± 0.251 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 23.705 ± 0.140 | - | 23.672 ± 0.224 | 29.002 ± 0.331 | 29.501 ± 0.530 | 22.405 ± 0.099 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 1 | `1024x1024` | 48.516 ± 0.254 | - | unsupported | 50.680 ± 0.646 | 61.568 ± 0.437 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 23.135 ± 0.271 | - | unsupported | 25.927 ± 0.175 | 34.623 ± 0.396 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 1 | `33554432` | 125.445 ± 3.784 | - | 126.056 ± 3.652 | 124.380 ± 0.882 | 126.815 ± 0.749 | 144.393 ± 4.906 | 156.933 ± 2.497 |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 42.166 ± 2.119 | - | 40.995 ± 0.870 | 42.452 ± 0.659 | 65.404 ± 0.535 | 143.738 ± 27.970 | 64.846 ± 2.430 |
| cpu/elementwise_reduction | `add` | f64 | 1 | `33554432` | 137.081 ± 3.275 | - | 134.523 ± 4.238 | 137.575 ± 2.716 | 139.023 ± 1.330 | 152.107 ± 5.095 | 170.204 ± 27.234 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 46.005 ± 1.077 | - | 45.199 ± 0.527 | 47.344 ± 1.452 | 72.856 ± 1.557 | 153.707 ± 4.537 | 72.989 ± 1.438 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 1 | `4194304` | 27.810 ± 0.324 | - | 57.742 ± 0.467 | 76.531 ± 0.385 | 51.561 ± 0.502 | 80.377 ± 8.181 | 86.005 ± 9.744 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 12.841 ± 0.345 | - | 26.377 ± 1.161 | 33.577 ± 1.754 | 26.092 ± 0.139 | 80.910 ± 9.759 | 32.462 ± 10.739 |
| cpu/elementwise_reduction | `clamp` | f64 | 1 | `8388608` | 10.866 ± 0.199 | - | 11.197 ± 0.446 | 35.596 ± 1.164 | 39.820 ± 0.433 | 37.275 ± 9.406 | 42.705 ± 8.094 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 8.168 ± 0.253 | - | 7.746 ± 0.149 | 27.884 ± 1.675 | 22.237 ± 0.419 | 42.756 ± 9.850 | 15.282 ± 16.153 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 1 | `33554432` | 24.149 ± 2.676 | - | 23.120 ± 1.401 | 53.873 ± 0.876 | 43.601 ± 0.306 | 25.439 ± 1.018 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 24.380 ± 0.633 | - | 24.249 ± 0.987 | 21.831 ± 0.665 | 25.142 ± 1.294 | 23.304 ± 0.460 | - |
| cpu/elementwise_reduction | `cos` | f64 | 1 | `8388608` | 28.273 ± 0.130 | - | 28.616 ± 0.073 | 56.636 ± 1.134 | 108.214 ± 0.432 | 74.713 ± 8.581 | 71.538 ± 9.712 |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 11.885 ± 0.819 | - | 11.982 ± 0.172 | 22.116 ± 0.271 | 54.967 ± 0.362 | 67.353 ± 14.445 | 29.709 ± 15.542 |
| cpu/elementwise_reduction | `div` | f64 | 1 | `33554432` | 138.100 ± 1.743 | - | 138.027 ± 3.449 | 134.040 ± 3.910 | 146.499 ± 1.776 | 153.286 ± 37.479 | 163.730 ± 5.445 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 46.146 ± 1.596 | - | 45.759 ± 0.569 | 46.921 ± 1.702 | 75.835 ± 1.785 | 155.544 ± 3.929 | 70.695 ± 5.684 |
| cpu/elementwise_reduction | `exp` | f64 | 1 | `8388608` | 20.457 ± 0.050 | - | 20.608 ± 0.161 | 44.331 ± 1.073 | 41.393 ± 0.419 | 63.431 ± 12.890 | 69.638 ± 12.524 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 8.437 ± 0.044 | - | 8.653 ± 0.024 | 33.560 ± 1.677 | 21.932 ± 1.024 | 76.486 ± 13.357 | 27.898 ± 18.096 |
| cpu/elementwise_reduction | `expm1` | f64 | 1 | `4194304` | 20.662 ± 0.130 | - | 20.501 ± 0.103 | 32.199 ± 0.461 | 27.633 ± 0.358 | 39.004 ± 8.652 | 40.971 ± 10.266 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 8.108 ± 0.028 | - | 8.116 ± 0.010 | 11.692 ± 0.143 | 14.182 ± 0.149 | 38.375 ± 10.161 | 16.210 ± 10.272 |
| cpu/elementwise_reduction | `log` | f64 | 1 | `8388608` | 25.392 ± 0.039 | - | 25.608 ± 0.047 | 50.425 ± 0.854 | 65.392 ± 0.839 | 84.386 ± 12.943 | 90.890 ± 14.713 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 10.912 ± 0.009 | - | 10.602 ± 0.061 | 36.889 ± 1.617 | 33.562 ± 1.488 | 84.124 ± 12.418 | 53.855 ± 17.518 |
| cpu/elementwise_reduction | `log1p` | f64 | 1 | `4194304` | 13.263 ± 0.028 | - | 13.263 ± 0.032 | 32.805 ± 0.465 | 37.246 ± 0.027 | 46.181 ± 8.752 | 50.253 ± 8.860 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 5.650 ± 0.034 | - | 5.646 ± 0.015 | 11.933 ± 0.146 | 18.897 ± 0.271 | 47.245 ± 11.405 | 20.734 ± 10.353 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 1 | `1024x64` | 0.313 ± 0.023 | 0.329 ± 0.005 | unsupported | unsupported | 0.516 ± 0.004 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.353 ± 0.009 | 0.402 ± 0.007 | unsupported | unsupported | 0.422 ± 0.029 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 1 | `33554432` | 140.535 ± 1.435 | - | 144.274 ± 3.125 | 134.619 ± 1.315 | 142.269 ± 2.066 | 159.996 ± 28.449 | 173.735 ± 4.484 |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 45.657 ± 1.104 | - | 45.450 ± 0.253 | 47.592 ± 0.629 | 75.048 ± 1.228 | 156.706 ± 9.781 | 72.557 ± 0.887 |
| cpu/elementwise_reduction | `minimum` | f64 | 1 | `33554432` | 139.889 ± 4.941 | - | 142.088 ± 5.599 | 134.548 ± 0.852 | 139.782 ± 2.776 | 160.243 ± 8.778 | 171.908 ± 1.210 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 45.756 ± 0.732 | - | 46.144 ± 31.312 | 47.368 ± 1.435 | 74.370 ± 1.175 | 158.070 ± 1.547 | 72.327 ± 6.505 |
| cpu/elementwise_reduction | `mul` | f64 | 1 | `33554432` | 136.703 ± 2.071 | - | 135.945 ± 3.821 | 134.977 ± 1.548 | 142.910 ± 1.118 | 151.972 ± 4.048 | 172.032 ± 2.415 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 46.569 ± 12.173 | - | 45.242 ± 0.218 | 47.973 ± 1.439 | 72.011 ± 0.569 | 154.835 ± 2.895 | 69.300 ± 0.271 |
| cpu/elementwise_reduction | `neg` | f64 | 1 | `33554432` | 124.497 ± 4.096 | - | 126.348 ± 4.860 | 123.794 ± 1.008 | 127.515 ± 1.723 | 141.533 ± 27.436 | 163.626 ± 4.686 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 42.528 ± 1.680 | - | 40.997 ± 2.105 | 42.734 ± 8.364 | 66.270 ± 0.511 | 144.831 ± 15.099 | 64.071 ± 1.767 |
| cpu/elementwise_reduction | `pow` | f64 | 1 | `4194304` | 58.267 ± 0.125 | - | 58.330 ± 0.264 | 63.533 ± 0.706 | 74.366 ± 0.118 | 125.904 ± 0.176 | 122.984 ± 14.616 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 23.537 ± 1.149 | - | 23.904 ± 0.048 | 22.331 ± 0.313 | 37.473 ± 0.188 | 129.029 ± 8.895 | 49.707 ± 15.133 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 1 | `8192x4096` | 17.010 ± 0.138 | - | 16.899 ± 0.190 | 12.274 ± 0.233 | 26.961 ± 0.327 | 12.845 ± 0.202 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 7.440 ± 0.276 | - | 7.576 ± 0.207 | 7.374 ± 0.092 | 14.297 ± 0.227 | 13.481 ± 0.393 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 1 | `2048x2048` | 2.053 ± 0.052 | - | 2.047 ± 0.139 | 24.364 ± 0.203 | 2.442 ± 0.031 | 1.121 ± 0.055 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 0.842 ± 0.055 | - | 0.835 ± 0.016 | 11.147 ± 0.231 | 1.568 ± 0.062 | 1.581 ± 0.071 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 1 | `2048x2048` | 2.578 ± 0.045 | - | 2.603 ± 0.024 | 4.087 ± 0.038 | 2.545 ± 0.327 | 1.443 ± 0.130 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 1.357 ± 0.035 | - | 1.319 ± 0.064 | 2.302 ± 0.020 | 1.367 ± 0.022 | 1.701 ± 0.062 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 1 | `8192x4096` | 16.914 ± 0.514 | - | 16.671 ± 0.403 | 12.357 ± 0.166 | 26.650 ± 0.444 | 12.779 ± 0.601 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 7.735 ± 0.247 | - | 7.762 ± 0.256 | 7.006 ± 0.326 | 14.406 ± 0.295 | 13.926 ± 0.219 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 1 | `2048x2048` | 2.083 ± 0.050 | - | 2.074 ± 0.029 | 24.230 ± 0.454 | 2.494 ± 0.057 | 1.312 ± 0.097 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 0.812 ± 0.080 | - | 0.805 ± 0.019 | 10.774 ± 3.420 | 1.513 ± 0.049 | 1.554 ± 0.047 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 1 | `4096x4096` | 10.567 ± 0.121 | - | 10.556 ± 0.052 | 16.225 ± 0.132 | 12.129 ± 0.770 | 6.535 ± 0.044 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 5.503 ± 0.546 | - | 5.661 ± 0.201 | 8.767 ± 0.034 | 6.731 ± 1.372 | 7.172 ± 0.199 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 1 | `8192x4096` | 11.538 ± 0.330 | - | 11.757 ± 0.256 | 11.029 ± 0.452 | 20.512 ± 0.422 | 10.935 ± 0.144 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 6.877 ± 0.205 | - | 6.673 ± 0.181 | 7.253 ± 0.391 | 11.251 ± 0.241 | 11.940 ± 0.299 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 1 | `2048x2048` | 1.163 ± 0.030 | - | 1.115 ± 0.074 | 2.086 ± 0.050 | 2.025 ± 0.013 | 0.967 ± 0.195 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.483 ± 0.057 | - | 0.545 ± 0.225 | 1.129 ± 0.089 | 1.153 ± 0.667 | 1.213 ± 0.101 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 1 | `2048x2048` | 1.409 ± 0.130 | - | 1.385 ± 0.194 | 0.960 ± 0.095 | 3.303 ± 0.255 | 1.082 ± 0.140 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 0.704 ± 0.054 | - | 0.730 ± 0.033 | 0.428 ± 0.084 | 1.291 ± 0.139 | 1.370 ± 0.063 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 1 | `8192x4096` | 11.814 ± 0.190 | - | 12.098 ± 0.292 | 11.528 ± 0.221 | 20.733 ± 0.121 | 10.999 ± 0.229 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 6.582 ± 0.290 | - | 6.761 ± 0.146 | 8.119 ± 4.791 | 11.268 ± 0.171 | 12.097 ± 0.244 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 1 | `2048x2048` | 1.194 ± 0.096 | - | 1.345 ± 0.238 | 2.086 ± 0.042 | 2.027 ± 0.035 | 0.949 ± 0.073 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 0.466 ± 0.120 | - | 0.567 ± 0.227 | 1.037 ± 0.088 | 1.793 ± 0.726 | 1.184 ± 0.204 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 1 | `2048x2048` | 1.371 ± 0.095 | - | 1.409 ± 0.108 | 0.898 ± 0.007 | 3.187 ± 0.336 | 1.103 ± 0.038 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 0.714 ± 0.024 | - | 0.757 ± 0.041 | 0.438 ± 0.041 | 1.729 ± 0.160 | 1.425 ± 0.025 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 1 | `2048x2048` | 1.227 ± 0.043 | 1.220 ± 0.044 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 0.503 ± 0.084 | 0.424 ± 0.045 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 1 | `8388608` | 37.180 ± 0.067 | - | 37.572 ± 0.433 | 55.645 ± 0.422 | 72.204 ± 0.849 | 71.162 ± 13.933 | 78.870 ± 7.906 |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 18.004 ± 0.158 | - | 17.873 ± 0.309 | 20.777 ± 0.297 | 42.494 ± 5.016 | 70.568 ± 13.020 | 34.072 ± 11.992 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 1 | `33554432` | 147.039 ± 1.154 | - | 148.233 ± 4.198 | 148.007 ± 1.083 | 249.004 ± 1.558 | 265.557 ± 6.728 | 267.994 ± 1.233 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 47.975 ± 2.046 | - | 47.536 ± 0.301 | 48.683 ± 3.693 | 127.206 ± 1.767 | 268.447 ± 3.184 | 113.697 ± 42.532 |
| cpu/elementwise_reduction | `select` | f64 | 1 | `33554432` | 142.527 ± 2.645 | - | 138.421 ± 2.795 | 145.783 ± 5.678 | 155.706 ± 0.988 | 161.713 ± 3.262 | - |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 49.001 ± 0.762 | - | 48.329 ± 1.137 | 54.281 ± 2.169 | 82.981 ± 1.734 | 156.922 ± 30.885 | - |
| cpu/elementwise_reduction | `sign` | f64 | 1 | `33554432` | 128.701 ± 0.854 | - | 130.487 ± 1.835 | 126.814 ± 1.416 | 130.151 ± 1.346 | 146.310 ± 3.289 | 150.656 ± 1.912 |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 41.332 ± 0.513 | - | 41.105 ± 0.360 | 42.654 ± 0.837 | 66.101 ± 1.181 | 146.944 ± 2.770 | 84.891 ± 25.421 |
| cpu/elementwise_reduction | `sin` | f64 | 1 | `8388608` | 24.442 ± 0.043 | - | 24.931 ± 0.026 | 57.445 ± 1.349 | 107.374 ± 0.656 | 64.819 ± 17.033 | 77.868 ± 9.214 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 10.295 ± 0.026 | - | 10.313 ± 0.198 | 22.882 ± 0.904 | 54.954 ± 0.269 | 74.073 ± 9.097 | 37.306 ± 10.993 |
| cpu/elementwise_reduction | `sqrt` | f64 | 1 | `33554432` | 135.623 ± 2.368 | - | 136.721 ± 4.068 | 189.087 ± 1.552 | 136.538 ± 1.887 | 216.831 ± 6.015 | 224.691 ± 1.588 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 44.812 ± 1.825 | - | 44.431 ± 0.242 | 70.004 ± 3.309 | 69.807 ± 1.123 | 219.469 ± 7.306 | 92.557 ± 33.519 |
| cpu/elementwise_reduction | `sub` | f64 | 1 | `33554432` | 135.620 ± 3.455 | - | 136.888 ± 3.237 | 136.647 ± 1.023 | 141.521 ± 1.358 | 152.532 ± 1.472 | 169.324 ± 4.324 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 45.872 ± 0.740 | - | 45.655 ± 1.250 | 47.851 ± 0.862 | 72.828 ± 2.686 | 157.041 ± 4.284 | 69.310 ± 0.607 |
| cpu/elementwise_reduction | `tanh` | f64 | 1 | `8388608` | 51.577 ± 0.373 | - | 52.090 ± 0.082 | 76.370 ± 0.866 | 39.941 ± 0.540 | 79.510 ± 13.308 | 89.947 ± 11.932 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 20.485 ± 0.216 | - | 20.512 ± 0.028 | 28.785 ± 0.166 | 20.985 ± 0.689 | 86.142 ± 14.194 | 34.794 ± 15.626 |
| cpu/elementwise_reduction | `where_select` | f64 | 1 | `33554432` | 140.441 ± 0.702 | 140.348 ± 2.448 | unsupported | 147.447 ± 3.792 | 155.554 ± 0.860 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 48.636 ± 0.624 | 48.457 ± 0.157 | unsupported | 53.089 ± 1.458 | 84.232 ± 2.859 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 1 | `1048576+1048576` | 0.965 ± 0.105 | - | 0.976 ± 0.144 | 0.970 ± 0.043 | 0.893 ± 0.184 | 7.799 ± 4.299 | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 0.570 ± 0.153 | - | 0.531 ± 0.119 | 0.409 ± 0.046 | 1.073 ± 0.155 | 8.062 ± 4.122 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 1 | `4194304 -> 2097152` | 1.366 ± 0.372 | - | 1.061 ± 0.211 | 1.017 ± 0.068 | 1.006 ± 0.318 | 8.117 ± 1.329 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 0.595 ± 0.241 | - | 0.567 ± 0.157 | 0.402 ± 0.056 | 0.656 ± 0.224 | 1.764 ± 1.412 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 1 | `2097152` | 1.314 ± 0.148 | - | unsupported | 1.359 ± 0.275 | 1.346 ± 0.209 | 4.673 ± 10.622 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 0.755 ± 0.229 | - | unsupported | 0.710 ± 0.050 | 1.156 ± 0.234 | 5.201 ± 8.697 | - |
| cpu/indexing_layout | `gather` | f64 | 1 | `262144` | 0.419 ± 0.039 | - | 0.487 ± 0.085 | 0.689 ± 0.017 | 0.457 ± 0.021 | 1.261 ± 0.042 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.364 ± 0.049 | - | 0.408 ± 0.039 | 0.360 ± 0.015 | 0.412 ± 0.065 | 1.332 ± 0.067 | - |
| cpu/indexing_layout | `pad` | f64 | 1 | `2097152` | 1.128 ± 0.196 | - | 1.258 ± 0.219 | 1.427 ± 0.076 | 1.021 ± 0.096 | - | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 0.551 ± 0.161 | - | 0.679 ± 0.292 | 0.595 ± 0.068 | 1.067 ± 0.038 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 1 | `2097152` | 0.955 ± 0.132 | - | 1.020 ± 0.102 | 0.865 ± 0.087 | 0.829 ± 0.139 | 1.698 ± 11.523 | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 0.667 ± 0.166 | - | 0.545 ± 0.111 | 0.513 ± 0.120 | 0.660 ± 0.173 | 8.488 ± 8.745 | - |
| cpu/indexing_layout | `scatter` | f64 | 1 | `262144` | 0.799 ± 0.025 | - | 0.924 ± 0.014 | 0.463 ± 0.044 | 0.479 ± 0.025 | 1.377 ± 0.085 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 1.204 ± 0.047 | - | 1.319 ± 0.039 | 0.634 ± 0.035 | 0.519 ± 0.053 | 1.459 ± 0.073 | - |
| cpu/indexing_layout | `slice` | f64 | 1 | `4194304 -> 2096128` | 1.988 ± 0.170 | - | 0.004 ± 0.001 | 1.836 ± 0.053 | 1.468 ± 0.118 | 9.999 ± 2.871 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 1.051 ± 0.146 | - | 0.003 ± 0.000 | 0.913 ± 0.173 | 0.983 ± 0.179 | 10.068 ± 1.731 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x2x2` | 0.075 ± 0.000 | - | 0.077 ± 0.000 | 0.075 ± 0.001 | 0.110 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x4x4` | 0.134 ± 0.000 | - | 0.136 ± 0.001 | 0.127 ± 0.007 | 0.149 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x8x8` | 0.256 ± 0.012 | - | 0.261 ± 0.011 | 0.281 ± 0.009 | 0.323 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x128x128` | 0.050 ± 0.000 | - | 0.053 ± 0.000 | 0.147 ± 0.002 | 0.118 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.002 | 0.041 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.013 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x128x128` | 0.399 ± 0.010 | - | 0.393 ± 0.028 | 1.159 ± 0.013 | 0.681 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x32x32` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | 0.038 ± 0.001 | 0.066 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.028 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.076 ± 0.000 | - | 0.116 ± 0.001 | 0.085 ± 0.002 | 0.099 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.131 ± 0.001 | - | 0.190 ± 0.012 | 0.123 ± 0.002 | 0.143 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.256 ± 0.011 | - | 0.379 ± 0.011 | 0.339 ± 0.014 | 0.360 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.058 ± 0.002 | - | 0.100 ± 0.001 | 0.177 ± 0.004 | 0.136 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.001 | 0.013 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.010 ± 0.001 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.010 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.001 | 0.011 ± 0.000 | 0.014 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.001 | 0.009 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.240 ± 0.015 | - | 0.241 ± 0.004 | 1.379 ± 0.027 | 1.169 ± 2.489 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.010 ± 0.002 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.020 ± 0.000 | - | 0.037 ± 0.003 | 0.059 ± 0.002 | 0.050 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.000 | 0.020 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x2x2` | 0.544 ± 0.011 | - | 0.538 ± 0.010 | 0.718 ± 0.014 | 0.885 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x4x4` | 2.137 ± 0.026 | - | 2.200 ± 0.021 | 2.160 ± 0.007 | 2.693 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x8x8` | 6.635 ± 0.027 | - | 6.671 ± 0.038 | 6.505 ± 0.016 | 8.893 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x128x128` | 2.413 ± 0.012 | - | 2.425 ± 0.011 | 3.288 ± 0.311 | 2.656 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | 0.023 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x32x32` | 0.103 ± 0.004 | - | 0.106 ± 0.001 | 0.121 ± 0.005 | 0.200 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.002 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.001 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x8x8` | 0.021 ± 0.000 | - | 0.023 ± 0.000 | 0.030 ± 0.002 | 0.069 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x2x2` | 0.004 ± 0.001 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x4x4` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.018 ± 0.001 | 0.034 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x8x8` | 0.027 ± 0.000 | - | 0.030 ± 0.002 | 0.035 ± 0.001 | 0.077 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x128x128` | 19.510 ± 0.114 | - | 19.469 ± 0.141 | 25.740 ± 0.177 | 20.457 ± 0.153 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.001 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x32x32` | 0.819 ± 0.008 | - | 0.828 ± 0.001 | 0.872 ± 0.002 | 0.965 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x4x4` | 0.018 ± 0.000 | - | 0.021 ± 0.000 | 0.026 ± 0.001 | 0.046 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x8x8` | 0.053 ± 0.000 | - | 0.055 ± 0.000 | 0.060 ± 0.001 | 0.145 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.542 ± 0.010 | - | 0.866 ± 0.003 | 0.743 ± 0.427 | 1.008 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 0.863 ± 0.002 | - | 0.872 ± 0.002 | 2.137 ± 0.008 | 2.642 ± 0.084 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 2.471 ± 0.011 | - | 2.487 ± 0.019 | 9.300 ± 0.021 | 5.909 ± 0.150 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 2.407 ± 0.018 | - | 2.429 ± 0.018 | 2.268 ± 0.049 | 3.498 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.008 ± 0.001 | 0.013 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.104 ± 0.006 | - | 0.160 ± 0.012 | 0.175 ± 0.016 | 0.173 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.012 | 0.027 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.016 ± 0.001 | 0.016 ± 0.001 | 0.036 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.001 | 0.016 ± 0.001 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.009 ± 0.000 | - | 0.016 ± 0.001 | 0.028 ± 0.013 | 0.039 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.022 ± 0.014 | - | 0.033 ± 0.003 | 0.029 ± 0.003 | 0.069 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.010 ± 0.005 | 0.018 ± 0.002 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.011 ± 0.000 | - | 0.019 ± 0.000 | 0.018 ± 0.000 | 0.043 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.028 ± 0.003 | - | 0.042 ± 0.002 | 0.035 ± 0.001 | 0.074 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 8.243 ± 0.097 | - | 8.262 ± 0.108 | 17.779 ± 0.095 | 29.814 ± 6.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | 0.013 ± 0.000 | 0.022 ± 0.001 | 0.031 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.354 ± 0.012 | - | 0.355 ± 0.014 | 1.247 ± 0.014 | 1.451 ± 0.666 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.019 ± 0.001 | - | 0.031 ± 0.002 | 0.026 ± 0.001 | 0.046 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.054 ± 0.000 | - | 0.080 ± 0.004 | 0.060 ± 0.002 | 0.119 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x2x2` | 0.505 ± 0.029 | - | 0.504 ± 0.021 | 0.519 ± 0.009 | 0.442 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x4x4` | 1.937 ± 0.002 | - | 1.970 ± 0.023 | 1.973 ± 0.005 | 1.951 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x8x8` | 6.466 ± 0.047 | - | 6.448 ± 0.028 | 5.726 ± 0.037 | 6.451 ± 0.081 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x128x128` | 1.745 ± 0.009 | - | 1.681 ± 0.005 | 1.375 ± 0.026 | 1.505 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x32x32` | 0.084 ± 0.001 | - | 0.087 ± 0.007 | 0.091 ± 0.006 | 0.178 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | 0.023 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.001 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x8x8` | 0.020 ± 0.001 | - | 0.022 ± 0.000 | 0.026 ± 0.001 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.002 | 0.029 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x8x8` | 0.026 ± 0.000 | - | 0.028 ± 0.000 | 0.031 ± 0.001 | 0.058 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x128x128` | 13.928 ± 0.043 | - | 14.041 ± 0.052 | 10.762 ± 0.089 | 11.356 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x32x32` | 0.670 ± 0.009 | - | 0.678 ± 0.010 | 0.630 ± 0.013 | 0.781 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x4x4` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | 0.024 ± 0.000 | 0.037 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x8x8` | 0.051 ± 0.000 | - | 0.054 ± 0.001 | 0.053 ± 0.001 | 0.091 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.486 ± 0.020 | - | 0.780 ± 0.010 | 0.795 ± 0.088 | 0.451 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 1.970 ± 0.009 | - | 1.978 ± 0.048 | 1.924 ± 0.004 | 1.293 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 2.307 ± 0.016 | - | 2.310 ± 0.023 | 8.469 ± 0.016 | 3.714 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 1.661 ± 0.011 | - | 1.733 ± 0.510 | 1.175 ± 0.015 | 1.786 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.084 ± 0.002 | - | 0.125 ± 0.002 | 0.135 ± 0.006 | 0.150 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | 0.031 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.015 ± 0.001 | 0.014 ± 0.001 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.001 | 0.014 ± 0.001 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.014 ± 0.006 | - | 0.015 ± 0.000 | 0.014 ± 0.001 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.021 ± 0.000 | - | 0.032 ± 0.002 | 0.026 ± 0.001 | 0.049 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.003 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.014 ± 0.007 | - | 0.017 ± 0.000 | 0.016 ± 0.001 | 0.035 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.027 ± 0.001 | - | 0.039 ± 0.003 | 0.031 ± 0.003 | 0.047 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 5.702 ± 0.037 | - | 5.261 ± 0.024 | 9.117 ± 0.151 | 16.031 ± 5.414 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.018 ± 0.001 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.272 ± 0.015 | - | 0.280 ± 0.015 | 0.926 ± 0.018 | 0.479 ± 0.121 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.018 ± 0.000 | - | 0.028 ± 0.003 | 0.023 ± 0.001 | 0.037 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.052 ± 0.000 | - | 0.075 ± 0.001 | 0.053 ± 0.000 | 0.103 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x2x2` | 0.353 ± 0.017 | - | 0.349 ± 0.010 | 0.238 ± 0.014 | 0.481 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x4x4` | 1.571 ± 0.010 | - | 1.578 ± 0.005 | 0.945 ± 0.002 | 1.978 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x8x8` | 4.923 ± 0.020 | - | 4.933 ± 0.051 | 2.882 ± 0.004 | 6.486 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x128x128` | 0.918 ± 0.016 | - | 0.934 ± 0.027 | 0.547 ± 0.012 | 1.482 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.010 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x32x32` | 0.082 ± 0.013 | - | 0.094 ± 0.015 | 0.041 ± 0.002 | 0.156 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.011 ± 0.001 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | 0.028 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.011 ± 0.001 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.002 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.001 | 0.019 ± 0.002 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | 0.018 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x8x8` | 0.020 ± 0.000 | - | 0.022 ± 0.000 | 0.021 ± 0.000 | 0.040 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x128x128` | 7.194 ± 0.045 | - | 7.222 ± 0.012 | 4.279 ± 0.017 | 11.148 ± 0.065 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x32x32` | 0.614 ± 0.024 | - | 0.519 ± 0.100 | 0.243 ± 0.013 | 0.775 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x4x4` | 0.013 ± 0.001 | - | 0.015 ± 0.000 | 0.017 ± 0.001 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x8x8` | 0.039 ± 0.001 | - | 0.041 ± 0.000 | 0.033 ± 0.000 | 0.113 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.354 ± 0.012 | - | 0.603 ± 0.014 | 0.400 ± 0.009 | 0.450 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 1.576 ± 0.011 | - | 1.591 ± 0.234 | 0.948 ± 0.003 | 1.272 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 1.713 ± 0.009 | - | 1.719 ± 0.018 | 3.681 ± 0.040 | 3.644 ± 0.063 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 0.889 ± 0.007 | - | 1.153 ± 0.166 | 0.692 ± 0.016 | 1.745 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.014 ± 0.003 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.062 ± 0.001 | - | 0.083 ± 0.002 | 0.054 ± 0.004 | 0.154 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.005 ± 0.003 | - | 0.008 ± 0.004 | 0.016 ± 0.001 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.012 ± 0.001 | 0.013 ± 0.001 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.015 ± 0.001 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.011 ± 0.001 | - | 0.012 ± 0.000 | 0.018 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.016 ± 0.000 | - | 0.024 ± 0.001 | 0.019 ± 0.001 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.016 ± 0.001 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.013 ± 0.005 | - | 0.014 ± 0.000 | 0.020 ± 0.002 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.020 ± 0.000 | - | 0.030 ± 0.003 | 0.035 ± 0.004 | 0.042 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 2.453 ± 0.010 | - | 2.468 ± 0.022 | 5.193 ± 6.126 | 14.986 ± 1.553 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.009 ± 0.071 | - | 0.010 ± 0.001 | 0.017 ± 0.001 | 0.016 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.175 ± 0.003 | - | 0.181 ± 0.015 | 0.321 ± 0.016 | 0.423 ± 0.093 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.014 ± 0.006 | - | 0.022 ± 0.000 | 0.025 ± 0.002 | 0.038 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.040 ± 0.000 | - | 0.055 ± 0.002 | 0.033 ± 0.001 | 0.088 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x2x2` | 0.230 ± 0.031 | - | 0.139 ± 0.004 | 0.190 ± 0.015 | 0.129 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x4x4` | 0.295 ± 0.019 | - | 0.299 ± 0.027 | 0.255 ± 0.014 | 0.211 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x8x8` | 0.764 ± 0.037 | - | 0.780 ± 0.017 | 0.545 ± 0.011 | 0.630 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x128x128` | 0.131 ± 0.016 | - | 0.134 ± 0.022 | 0.176 ± 0.005 | 0.235 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.010 ± 0.006 | 0.014 ± 0.005 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x32x32` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | 0.026 ± 0.001 | 0.086 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.001 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x64x24` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.028 ± 0.001 | 0.077 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.016 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.018 ± 0.001 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.042 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.008 ± 0.001 | 0.016 ± 0.001 | 0.023 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.017 ± 0.003 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.046 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x128x128` | 1.035 ± 0.023 | - | 1.042 ± 0.016 | 1.305 ± 0.019 | 1.297 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x2x2` | 0.006 ± 0.001 | - | 0.009 ± 0.001 | 0.017 ± 0.006 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x32x32` | 0.065 ± 0.009 | - | 0.066 ± 0.000 | 0.091 ± 0.027 | 0.153 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.001 | 0.032 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.020 ± 0.000 | 0.042 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.138 ± 0.001 | - | 0.256 ± 0.011 | 0.170 ± 0.006 | 0.122 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.267 ± 0.012 | - | 0.473 ± 0.012 | 0.234 ± 0.019 | 0.222 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.325 ± 0.016 | - | 0.332 ± 0.013 | 0.383 ± 0.020 | 0.640 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.210 ± 0.003 | - | 0.215 ± 0.020 | 0.226 ± 0.017 | 0.204 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.025 ± 0.002 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.012 ± 0.000 | - | 0.020 ± 0.001 | 0.038 ± 0.001 | 0.033 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.023 ± 0.007 | 0.024 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.013 ± 0.000 | - | 0.023 ± 0.003 | 0.043 ± 0.001 | 0.055 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.007 ± 0.002 | - | 0.009 ± 0.000 | 0.023 ± 0.004 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.007 ± 0.001 | - | 0.008 ± 0.000 | 0.026 ± 0.004 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.005 ± 0.002 | - | 0.009 ± 0.000 | 0.026 ± 0.004 | 0.024 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.029 ± 0.004 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.026 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.026 ± 0.007 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.011 ± 0.002 | - | 0.012 ± 0.000 | 0.029 ± 0.005 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.513 ± 0.016 | - | 0.516 ± 0.030 | 0.706 ± 0.033 | 0.847 ± 0.195 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.027 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.064 ± 0.005 | - | 0.108 ± 0.001 | 0.078 ± 0.001 | 0.160 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.028 ± 0.001 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.009 ± 0.000 | - | 0.016 ± 0.000 | 0.031 ± 0.006 | 0.020 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x2x2` | 0.226 ± 0.010 | - | 0.229 ± 0.011 | 0.222 ± 0.010 | 0.320 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x4x4` | 0.681 ± 0.011 | - | 0.690 ± 0.028 | 0.524 ± 0.008 | 0.860 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x8x8` | 2.208 ± 0.016 | - | 2.187 ± 0.015 | 1.376 ± 0.019 | 2.352 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x128x128` | 0.472 ± 0.014 | - | 0.471 ± 0.011 | 0.571 ± 0.014 | 0.668 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x32x32` | 0.029 ± 0.000 | - | 0.031 ± 0.000 | 0.027 ± 0.001 | 0.071 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.026 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x64x24` | 0.026 ± 0.001 | - | 0.028 ± 0.000 | 0.029 ± 0.002 | 0.089 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.020 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.033 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.026 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.029 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x8x8` | 0.010 ± 0.000 | - | 0.012 ± 0.001 | 0.011 ± 0.000 | 0.036 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x128x128` | 3.702 ± 0.027 | - | 3.706 ± 0.067 | 4.470 ± 0.051 | 4.733 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.008 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x32x32` | 0.219 ± 0.000 | - | 0.224 ± 0.039 | 0.174 ± 0.003 | 0.227 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.033 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x8x8` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | 0.016 ± 0.000 | 0.047 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.229 ± 0.025 | - | 0.368 ± 0.023 | 0.321 ± 0.013 | 0.324 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.680 ± 0.010 | - | 1.004 ± 0.002 | 0.760 ± 0.012 | 0.863 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.883 ± 0.005 | - | 0.885 ± 0.003 | 2.024 ± 0.007 | 1.359 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.464 ± 0.012 | - | 0.752 ± 0.014 | 0.520 ± 0.070 | 0.973 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.027 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.031 ± 0.000 | - | 0.050 ± 0.003 | 0.044 ± 0.000 | 0.080 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.008 ± 0.001 | 0.011 ± 0.001 | 0.021 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.027 ± 0.000 | - | 0.046 ± 0.003 | 0.047 ± 0.000 | 0.070 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.000 | 0.026 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.009 ± 0.006 | - | 0.015 ± 0.000 | 0.016 ± 0.001 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.008 ± 0.001 | 0.011 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.000 | 0.026 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.011 ± 0.000 | - | 0.018 ± 0.001 | 0.018 ± 0.000 | 0.029 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 1.838 ± 0.053 | - | 1.838 ± 0.016 | 3.771 ± 0.060 | 7.979 ± 1.088 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.001 | 0.012 ± 0.001 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.117 ± 0.001 | - | 0.125 ± 0.002 | 0.292 ± 0.014 | 0.348 ± 0.057 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.008 ± 0.000 | - | 0.014 ± 0.001 | 0.015 ± 0.001 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.019 ± 0.000 | - | 0.030 ± 0.002 | 0.026 ± 0.001 | 0.047 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.184 ± 0.009 | - | 0.140 ± 0.006 | 0.099 ± 0.001 | 0.279 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.308 ± 0.022 | - | 0.271 ± 0.018 | 0.141 ± 0.001 | 0.382 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.797 ± 0.011 | - | 0.760 ± 0.014 | 0.416 ± 0.023 | 0.796 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x128x128,rhs=1` | 0.094 ± 0.001 | - | 0.118 ± 0.040 | 0.148 ± 0.003 | 0.176 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x32x32,rhs=1` | 0.008 ± 0.000 | - | 0.013 ± 0.003 | 0.030 ± 0.003 | 0.055 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.018 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.001 | 0.018 ± 0.001 | 0.017 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.019 ± 0.001 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.020 ± 0.001 | 0.021 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.018 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.020 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x128x128,rhs=1` | 0.723 ± 0.012 | - | 0.767 ± 0.007 | 1.024 ± 0.030 | 0.998 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.018 ± 0.001 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x32x32,rhs=1` | 0.049 ± 0.001 | - | 0.062 ± 0.020 | 0.081 ± 0.001 | 0.135 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.018 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x8x8,rhs=1` | 0.008 ± 0.000 | - | 0.013 ± 0.001 | 0.021 ± 0.001 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.203 ± 0.004 | - | 0.264 ± 0.012 | 0.131 ± 0.003 | 0.282 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.315 ± 0.010 | - | 0.439 ± 0.013 | 0.173 ± 0.017 | 0.395 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.377 ± 0.019 | - | 0.385 ± 0.013 | 0.375 ± 0.013 | 0.840 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.146 ± 0.001 | - | 0.185 ± 0.078 | 0.204 ± 0.017 | 0.179 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.026 ± 0.003 | 0.015 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.009 ± 0.000 | - | 0.025 ± 0.005 | 0.043 ± 0.003 | 0.062 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.006 ± 0.001 | - | 0.012 ± 0.001 | 0.026 ± 0.004 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.027 ± 0.003 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.005 ± 0.000 | - | 0.013 ± 0.001 | 0.026 ± 0.003 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.027 ± 0.001 | 0.021 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.005 ± 0.004 | - | 0.016 ± 0.000 | 0.029 ± 0.004 | 0.022 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.026 ± 0.003 | 0.021 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.007 ± 0.000 | - | 0.014 ± 0.000 | 0.027 ± 0.003 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.016 ± 0.001 | 0.029 ± 0.002 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.373 ± 0.022 | - | 0.461 ± 0.017 | 0.574 ± 0.016 | 0.796 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.014 ± 0.000 | 0.029 ± 0.003 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.050 ± 0.002 | - | 0.104 ± 0.040 | 0.073 ± 0.001 | 0.188 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.009 ± 0.000 | - | 0.015 ± 0.000 | 0.030 ± 0.004 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.009 ± 0.000 | - | 0.021 ± 0.002 | 0.033 ± 0.004 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x2x2` | 1.187 ± 0.022 | - | 1.179 ± 0.003 | 1.554 ± 0.054 | 2.050 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x4x4` | 3.575 ± 0.045 | - | 3.594 ± 0.054 | 5.215 ± 0.046 | 5.108 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x8x8` | 11.128 ± 0.052 | - | 11.036 ± 0.061 | 15.964 ± 0.411 | 14.883 ± 0.201 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x128x128` | 4.187 ± 0.024 | - | 4.204 ± 0.021 | 5.621 ± 0.057 | 4.201 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.014 ± 0.001 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x32x32` | 0.179 ± 0.003 | - | 0.181 ± 0.004 | 0.236 ± 0.017 | 0.262 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.019 ± 0.001 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x64x24` | 0.156 ± 0.019 | - | 0.158 ± 0.013 | 0.208 ± 0.009 | 0.224 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x8x8` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.032 ± 0.001 | 0.053 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.017 ± 0.002 | 0.032 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.029 ± 0.001 | 0.053 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x8x8` | 0.034 ± 0.000 | - | 0.036 ± 0.000 | 0.062 ± 0.002 | 0.073 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.020 ± 0.005 | 0.042 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x4x4` | 0.016 ± 0.000 | - | 0.019 ± 0.000 | 0.034 ± 0.001 | 0.048 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x8x8` | 0.045 ± 0.020 | - | 0.046 ± 0.000 | 0.078 ± 0.001 | 0.088 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x128x128` | 33.659 ± 0.233 | - | 34.657 ± 0.812 | 44.198 ± 0.121 | 33.639 ± 0.289 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x2x2` | 0.012 ± 0.000 | - | 0.014 ± 0.001 | 0.025 ± 0.001 | 0.054 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x32x32` | 1.403 ± 0.028 | - | 1.403 ± 0.015 | 1.642 ± 0.013 | 1.572 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x4x4` | 0.030 ± 0.001 | - | 0.032 ± 0.000 | 0.056 ± 0.001 | 0.072 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x8x8` | 0.087 ± 0.001 | - | 0.090 ± 0.005 | 0.140 ± 0.003 | 0.163 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 1.179 ± 0.005 | - | 1.196 ± 0.761 | 1.511 ± 0.011 | 2.035 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 1.422 ± 0.017 | - | 1.431 ± 0.020 | 5.133 ± 0.018 | 2.762 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 4.229 ± 0.015 | - | 4.276 ± 0.012 | 18.623 ± 0.141 | 7.570 ± 1.281 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 4.210 ± 0.051 | - | 4.218 ± 0.054 | 4.680 ± 0.047 | 5.043 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.010 ± 0.002 | 0.019 ± 0.001 | 0.029 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.182 ± 0.005 | - | 0.269 ± 0.014 | 0.329 ± 0.014 | 0.242 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.007 ± 0.000 | - | 0.014 ± 0.001 | 0.019 ± 0.002 | 0.034 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.228 ± 0.020 | - | 0.227 ± 0.015 | 0.288 ± 0.014 | 0.219 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.014 ± 0.000 | - | 0.024 ± 0.001 | 0.031 ± 0.003 | 0.047 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.007 ± 0.000 | - | 0.013 ± 0.000 | 0.025 ± 0.004 | 0.035 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.014 ± 0.000 | - | 0.024 ± 0.003 | 0.030 ± 0.005 | 0.045 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.035 ± 0.000 | - | 0.054 ± 0.003 | 0.063 ± 0.001 | 0.077 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.008 ± 0.000 | - | 0.015 ± 0.000 | 0.026 ± 0.003 | 0.035 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.017 ± 0.000 | - | 0.029 ± 0.004 | 0.034 ± 0.001 | 0.048 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.045 ± 0.001 | - | 0.071 ± 0.003 | 0.079 ± 0.003 | 0.091 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 15.984 ± 0.283 | - | 15.771 ± 0.202 | 36.467 ± 0.290 | 83.609 ± 15.493 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.012 ± 0.000 | - | 0.022 ± 0.001 | 0.037 ± 0.003 | 0.042 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 0.601 ± 0.018 | - | 0.605 ± 0.016 | 2.337 ± 0.016 | 0.874 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.031 ± 0.000 | - | 0.050 ± 0.003 | 0.056 ± 0.008 | 0.071 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.087 ± 0.001 | - | 0.132 ± 0.002 | 0.141 ± 0.005 | 0.181 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x2x2` | 0.963 ± 0.002 | - | 0.968 ± 0.003 | 1.054 ± 0.005 | 1.358 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x4x4` | 3.207 ± 0.050 | - | 3.217 ± 0.046 | 4.427 ± 0.021 | 4.066 ± 0.118 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x8x8` | 10.685 ± 0.021 | - | 10.720 ± 0.071 | 14.181 ± 0.077 | 12.272 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x128x128` | 2.290 ± 0.053 | - | 2.266 ± 0.015 | 2.478 ± 0.052 | 2.413 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.001 | 0.026 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x32x32` | 0.134 ± 0.002 | - | 0.135 ± 0.002 | 0.168 ± 0.007 | 0.219 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.018 ± 0.001 | 0.029 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x64x24` | 0.096 ± 0.002 | - | 0.098 ± 0.002 | 0.139 ± 0.026 | 0.174 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x8x8` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.028 ± 0.001 | 0.041 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.016 ± 0.002 | 0.035 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.028 ± 0.001 | 0.049 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x8x8` | 0.032 ± 0.000 | - | 0.035 ± 0.005 | 0.053 ± 0.001 | 0.063 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.017 ± 0.001 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x4x4` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | 0.031 ± 0.001 | 0.042 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x8x8` | 0.043 ± 0.000 | - | 0.045 ± 0.002 | 0.066 ± 0.004 | 0.074 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x128x128` | 18.245 ± 0.075 | - | 18.031 ± 0.141 | 19.418 ± 0.080 | 18.714 ± 0.188 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x2x2` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.020 ± 0.001 | 0.043 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x32x32` | 1.037 ± 0.006 | - | 1.051 ± 0.004 | 1.162 ± 0.005 | 1.182 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x4x4` | 0.028 ± 0.001 | - | 0.030 ± 0.000 | 0.048 ± 0.001 | 0.060 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x8x8` | 0.084 ± 0.001 | - | 0.087 ± 0.007 | 0.120 ± 0.004 | 0.140 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.990 ± 0.043 | - | 1.037 ± 0.624 | 1.043 ± 0.423 | 1.336 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 3.250 ± 0.006 | - | 3.302 ± 0.016 | 4.409 ± 0.107 | 2.138 ± 0.350 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 3.956 ± 0.020 | - | 3.959 ± 0.015 | 16.909 ± 0.078 | 6.284 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 2.249 ± 0.015 | - | 2.252 ± 0.021 | 2.776 ± 0.011 | 3.175 ± 0.862 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.010 ± 0.001 | 0.018 ± 0.001 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.136 ± 0.005 | - | 0.198 ± 0.004 | 0.248 ± 0.014 | 0.212 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.018 ± 0.001 | 0.030 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.096 ± 0.007 | - | 0.148 ± 0.003 | 0.199 ± 0.016 | 0.166 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.013 ± 0.000 | - | 0.023 ± 0.001 | 0.028 ± 0.004 | 0.040 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.022 ± 0.004 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.013 ± 0.001 | - | 0.022 ± 0.002 | 0.027 ± 0.001 | 0.040 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.033 ± 0.000 | - | 0.050 ± 0.003 | 0.052 ± 0.001 | 0.061 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.007 ± 0.000 | - | 0.014 ± 0.000 | 0.024 ± 0.005 | 0.031 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.016 ± 0.000 | - | 0.026 ± 0.003 | 0.031 ± 0.008 | 0.043 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.044 ± 0.000 | - | 0.066 ± 0.003 | 0.065 ± 0.001 | 0.085 ± 0.077 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 8.100 ± 0.119 | - | 8.188 ± 0.057 | 21.782 ± 0.265 | 26.428 ± 12.188 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.011 ± 0.000 | - | 0.020 ± 0.001 | 0.031 ± 0.004 | 0.035 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 0.414 ± 0.013 | - | 0.425 ± 0.018 | 1.764 ± 0.659 | 0.755 ± 0.062 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.029 ± 0.002 | - | 0.045 ± 0.003 | 0.047 ± 0.001 | 0.060 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.085 ± 0.003 | - | 0.124 ± 0.001 | 0.120 ± 0.002 | 0.157 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x2x2` | 0.598 ± 0.023 | - | unsupported | 0.353 ± 0.011 | 0.748 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x4x4` | 2.027 ± 0.030 | - | unsupported | 1.938 ± 0.005 | 2.701 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x8x8` | 5.558 ± 0.034 | - | unsupported | 5.319 ± 0.056 | 6.793 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x128x128` | 1.208 ± 0.027 | - | unsupported | 1.142 ± 0.006 | 1.113 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | 0.009 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x32x32` | 0.060 ± 0.004 | - | unsupported | 0.061 ± 0.002 | 0.075 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | 0.012 ± 0.001 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x64x24` | 0.048 ± 0.004 | - | unsupported | 0.054 ± 0.002 | 0.069 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | 0.015 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | 0.011 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | 0.016 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x8x8` | 0.017 ± 0.000 | - | unsupported | 0.026 ± 0.000 | 0.036 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | 0.011 ± 0.001 | 0.019 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | 0.017 ± 0.000 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x8x8` | 0.023 ± 0.000 | - | unsupported | 0.031 ± 0.001 | 0.044 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x128x128` | 9.757 ± 0.401 | - | unsupported | 8.947 ± 0.064 | 8.464 ± 0.079 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | unsupported | 0.012 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x32x32` | 0.465 ± 0.014 | - | unsupported | 0.421 ± 0.012 | 0.476 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x4x4` | 0.016 ± 0.000 | - | unsupported | 0.024 ± 0.000 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x8x8` | 0.044 ± 0.000 | - | unsupported | 0.051 ± 0.001 | 0.072 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.575 ± 0.005 | - | unsupported | 0.581 ± 0.015 | 0.756 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 1.979 ± 0.012 | - | unsupported | 1.928 ± 0.007 | 1.430 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 1.961 ± 0.017 | - | unsupported | 7.655 ± 0.012 | 3.538 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 1.448 ± 0.264 | - | unsupported | 1.455 ± 0.011 | 1.434 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | unsupported | 0.014 ± 0.001 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.079 ± 0.003 | - | unsupported | 0.088 ± 0.024 | 0.075 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | 0.017 ± 0.002 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.069 ± 0.003 | - | unsupported | 0.078 ± 0.002 | 0.072 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | unsupported | 0.015 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | unsupported | 0.016 ± 0.003 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | unsupported | 0.023 ± 0.004 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.018 ± 0.000 | - | unsupported | 0.026 ± 0.003 | 0.036 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | 0.016 ± 0.001 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | unsupported | 0.026 ± 0.001 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.023 ± 0.000 | - | unsupported | 0.032 ± 0.000 | 0.043 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 3.251 ± 0.019 | - | unsupported | 11.185 ± 0.015 | 11.718 ± 0.188 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | unsupported | 0.018 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.170 ± 0.002 | - | unsupported | 0.421 ± 0.012 | 0.257 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.017 ± 0.000 | - | unsupported | 0.025 ± 0.001 | 0.051 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.044 ± 0.000 | - | unsupported | 0.051 ± 0.001 | 0.074 ± 0.011 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x16x16,rhs=1` | 1.503 ± 0.003 | - | unsupported | 0.948 ± 0.004 | 3.479 ± 0.099 | 2.541 ± 0.118 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x2x2,rhs=1` | 0.108 ± 0.001 | - | unsupported | 0.059 ± 0.001 | 0.132 ± 0.005 | 0.126 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x4x4,rhs=1` | 0.198 ± 0.011 | - | unsupported | 0.084 ± 0.002 | 0.180 ± 0.005 | 0.217 ± 0.014 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x8x8,rhs=1` | 0.521 ± 0.014 | - | unsupported | 0.243 ± 0.012 | 0.497 ± 0.010 | 0.728 ± 0.082 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.717 ± 0.014 | - | unsupported | 0.481 ± 0.013 | 1.106 ± 0.014 | 2.593 ± 0.970 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.193 ± 0.004 | - | unsupported | 0.060 ± 0.002 | 0.120 ± 0.007 | 0.095 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.336 ± 0.013 | - | unsupported | 0.079 ± 0.004 | 0.181 ± 0.009 | 0.186 ± 0.020 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.233 ± 0.014 | - | unsupported | 0.156 ± 0.010 | 0.532 ± 0.014 | 0.691 ± 0.011 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.580 ± 0.011 | - | unsupported | 0.378 ± 0.013 | 0.844 ± 0.021 | 0.412 ± 0.018 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.055 ± 0.000 | - | unsupported | 0.045 ± 0.001 | 0.211 ± 0.008 | 0.067 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.070 ± 0.000 | - | unsupported | 0.061 ± 0.003 | 0.245 ± 0.007 | 0.107 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.223 ± 0.009 | - | unsupported | 0.167 ± 0.002 | 0.372 ± 0.013 | 0.202 ± 0.006 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.322 ± 0.010 | - | unsupported | 0.562 ± 0.024 | 0.841 ± 0.089 | 0.417 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.095 ± 0.002 | - | unsupported | 0.074 ± 0.002 | 0.205 ± 0.003 | 0.079 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.129 ± 0.003 | - | unsupported | 0.099 ± 0.001 | 0.243 ± 0.012 | 0.106 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.361 ± 0.011 | - | unsupported | 0.227 ± 0.002 | 0.420 ± 0.024 | 0.202 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.306 ± 0.008 | - | 0.298 ± 0.010 | 0.196 ± 0.003 | 0.411 ± 0.047 | 0.250 ± 0.008 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.039 ± 0.000 | - | 0.041 ± 0.001 | 0.074 ± 0.005 | 0.076 ± 0.003 | 0.052 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.047 ± 0.000 | - | 0.049 ± 0.000 | 0.087 ± 0.001 | 0.100 ± 0.020 | 0.078 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.126 ± 0.001 | - | 0.128 ± 0.001 | 0.123 ± 0.001 | 0.199 ± 0.030 | 0.132 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.139 ± 0.003 | - | 0.144 ± 0.004 | 0.256 ± 0.012 | 0.496 ± 0.054 | 0.256 ± 0.009 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.068 ± 0.002 | - | 0.072 ± 0.003 | 0.125 ± 0.009 | 0.100 ± 0.024 | 0.053 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.047 ± 0.000 | - | 0.085 ± 0.003 | 0.143 ± 0.007 | 0.107 ± 0.005 | 0.079 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.126 ± 0.004 | - | 0.209 ± 0.014 | 0.179 ± 0.012 | 0.222 ± 0.031 | 0.133 ± 0.001 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 1 | `1536x1536` | 40.650 ± 0.693 | - | 44.865 ± 0.999 | 62.305 ± 0.278 | 59.785 ± 0.100 | 51.547 ± 4.441 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 24.185 ± 0.092 | - | 24.181 ± 0.355 | 25.164 ± 0.183 | 58.791 ± 2.977 | 45.213 ± 4.177 | - |
| cpu/linalg_uncovered | `det` | f64 | 1 | `1024x1024` | 21.946 ± 1.137 | - | 20.544 ± 0.416 | 26.685 ± 0.386 | 21.703 ± 0.353 | 21.278 ± 2.194 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 17.372 ± 0.090 | - | 12.959 ± 0.326 | 11.354 ± 0.294 | 13.994 ± 1.725 | 14.467 ± 5.645 | - |
| cpu/linalg_uncovered | `eig` | f64 | 1 | `160x160` | 7.221 ± 0.056 | - | 7.230 ± 0.008 | 7.979 ± 0.089 | 8.057 ± 0.041 | 8.224 ± 0.085 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 10.104 ± 0.062 | - | 10.185 ± 0.115 | 10.555 ± 0.087 | 11.625 ± 0.445 | 11.613 ± 0.031 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 1 | `192x192` | 8.873 ± 0.081 | - | 8.900 ± 0.097 | 8.804 ± 0.017 | 9.529 ± 0.812 | 9.348 ± 0.476 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 12.908 ± 0.104 | - | 12.874 ± 0.372 | 11.866 ± 0.414 | 14.178 ± 0.101 | 13.814 ± 0.055 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 1 | `512x512` | 19.554 ± 0.236 | - | 19.882 ± 0.157 | 19.386 ± 0.086 | 38.570 ± 0.159 | 15.015 ± 0.436 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 19.948 ± 0.123 | - | 19.875 ± 0.101 | 15.324 ± 0.447 | 33.206 ± 1.094 | 12.354 ± 0.486 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `256x128` | 0.327 ± 0.001 | 0.349 ± 0.008 | unsupported | 0.616 ± 0.003 | 0.741 ± 0.087 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `768x384` | 6.320 ± 0.174 | 6.462 ± 0.257 | unsupported | 8.771 ± 0.182 | 9.610 ± 0.074 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.363 ± 0.002 | 0.390 ± 0.015 | unsupported | 0.520 ± 0.004 | 1.232 ± 0.068 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 4.231 ± 0.216 | 4.379 ± 0.090 | unsupported | 5.678 ± 0.037 | 9.682 ± 0.163 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 1 | `768x768` | 31.637 ± 0.267 | - | 31.784 ± 0.110 | 42.987 ± 0.380 | 31.488 ± 0.140 | 27.712 ± 2.113 | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 19.134 ± 0.138 | - | 18.435 ± 0.056 | 21.712 ± 0.271 | 20.283 ± 0.287 | 16.170 ± 0.207 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 1 | `768x384,rhs=16` | - | 15.379 ± 0.123 | 15.185 ± 0.058 | 9.354 ± 0.065 | 56.884 ± 0.455 | 9.909 ± 0.826 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 10.401 ± 0.086 | 9.957 ± 0.115 | 6.187 ± 0.141 | 54.868 ± 0.830 | 8.828 ± 0.255 | - |
| cpu/linalg_uncovered | `lu` | f64 | 1 | `1024x1024` | 21.858 ± 0.063 | - | 21.927 ± 0.072 | 33.710 ± 0.338 | 33.521 ± 0.661 | 25.475 ± 20.832 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 17.114 ± 0.388 | - | 17.395 ± 0.294 | 16.079 ± 0.202 | 24.713 ± 4.415 | 25.325 ± 7.922 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 1 | `2048x2048` | 1.228 ± 0.097 | - | 1.111 ± 0.089 | 1.375 ± 0.058 | 20.390 ± 0.241 | 2.744 ± 0.019 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 0.755 ± 0.218 | - | 0.763 ± 0.186 | 1.360 ± 0.060 | 3.129 ± 0.740 | 2.708 ± 0.015 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 1 | `512x256` | 16.189 ± 0.247 | - | 16.801 ± 0.192 | 20.413 ± 0.364 | 20.013 ± 0.181 | 21.503 ± 0.634 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 19.420 ± 0.180 | - | 19.901 ± 0.103 | 16.442 ± 0.502 | 21.236 ± 0.780 | 18.403 ± 4.088 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 1 | `512x256` | 16.147 ± 0.233 | - | 16.736 ± 0.115 | 20.305 ± 0.320 | 20.016 ± 0.041 | 19.766 ± 1.615 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 19.572 ± 0.191 | - | 19.971 ± 0.141 | 16.589 ± 0.422 | 20.951 ± 1.874 | 18.291 ± 1.892 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `256x128` | 1.004 ± 0.020 | 1.092 ± 0.014 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `768x384` | 23.566 ± 1.451 | 21.088 ± 0.343 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 1.029 ± 0.025 | 1.108 ± 0.011 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 13.496 ± 0.991 | 13.249 ± 0.986 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `256x128` | 1.009 ± 0.021 | 1.025 ± 0.013 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `768x384` | 22.518 ± 0.217 | 21.308 ± 0.435 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 1.035 ± 0.010 | 1.022 ± 0.022 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 13.348 ± 0.822 | 14.077 ± 0.661 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 1 | `1024x1024` | 21.785 ± 0.065 | - | 20.571 ± 0.377 | 26.775 ± 0.201 | 21.797 ± 0.296 | 21.199 ± 0.313 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 17.107 ± 0.073 | - | 12.943 ± 0.322 | 11.474 ± 0.108 | 14.021 ± 0.149 | 12.521 ± 0.315 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 1 | `768x384` | - | 53.475 ± 0.320 | 53.257 ± 0.629 | 62.739 ± 0.473 | 66.564 ± 0.657 | 67.463 ± 3.741 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 56.161 ± 0.503 | 55.862 ± 0.419 | 38.184 ± 0.681 | 52.807 ± 1.925 | 57.168 ± 8.474 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 1 | `4096x4096,rhs=64` | 35.549 ± 0.121 | - | 36.699 ± 0.308 | 30.754 ± 0.549 | 128.961 ± 3.103 | 30.182 ± 1.401 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 18.769 ± 0.263 | - | 18.578 ± 0.288 | 24.271 ± 5.405 | 119.344 ± 14.018 | 19.964 ± 0.265 | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | 0.140 ± 0.012 | 0.141 ± 0.000 | unsupported | 0.159 ± 0.029 | 0.147 ± 0.004 | - | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | 2.226 ± 0.010 | 2.216 ± 0.005 | unsupported | 1.603 ± 0.015 | 0.425 ± 0.640 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.082 ± 0.000 | 0.082 ± 0.001 | unsupported | 0.078 ± 0.003 | 0.128 ± 0.021 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 0.907 ± 0.003 | 0.912 ± 0.044 | unsupported | 1.026 ± 0.017 | 0.579 ± 0.436 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | 0.078 ± 0.000 | 0.079 ± 0.000 | unsupported | 0.136 ± 0.011 | 0.231 ± 0.006 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | 1.245 ± 0.002 | 1.239 ± 0.005 | unsupported | 1.826 ± 0.010 | 2.678 ± 0.072 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.047 ± 0.000 | 0.048 ± 0.022 | unsupported | 0.100 ± 0.004 | 0.160 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 0.601 ± 0.005 | 0.571 ± 0.003 | unsupported | 0.726 ± 0.019 | 1.121 ± 0.042 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | 0.197 ± 0.001 | 0.197 ± 0.001 | unsupported | 0.285 ± 0.001 | 0.193 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | 3.138 ± 0.010 | 3.123 ± 0.010 | unsupported | 4.421 ± 0.023 | 1.844 ± 0.018 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.088 ± 0.008 | 0.088 ± 0.003 | unsupported | 0.108 ± 0.002 | 0.145 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 1.230 ± 0.003 | 1.193 ± 0.005 | unsupported | 1.551 ± 0.014 | 0.977 ± 0.010 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `1024x64` | 0.057 ± 0.004 | 0.080 ± 0.003 | unsupported | 0.160 ± 0.003 | 0.190 ± 0.003 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `4096x256` | 0.629 ± 0.020 | 0.666 ± 0.076 | unsupported | 0.902 ± 0.019 | 1.924 ± 0.063 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.140 ± 0.002 | 0.183 ± 0.003 | unsupported | 0.069 ± 0.002 | 0.182 ± 0.003 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 0.520 ± 0.015 | 0.549 ± 0.822 | unsupported | 0.677 ± 0.007 | 1.111 ± 0.024 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `1024x64` | 0.131 ± 0.003 | 0.146 ± 0.002 | unsupported | 0.131 ± 0.000 | 0.231 ± 0.007 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `4096x256` | 1.656 ± 0.021 | 1.713 ± 0.083 | unsupported | 1.215 ± 0.010 | 2.246 ± 0.018 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.209 ± 0.004 | 0.240 ± 0.002 | unsupported | 0.063 ± 0.001 | 0.209 ± 0.010 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 1.015 ± 0.015 | 1.057 ± 0.024 | unsupported | 0.777 ± 0.013 | 1.713 ± 0.275 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `1024x64` | 0.149 ± 0.006 | 0.168 ± 0.003 | unsupported | unsupported | 0.253 ± 0.013 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `4096x256` | 1.898 ± 0.087 | 1.981 ± 0.049 | unsupported | unsupported | 3.256 ± 0.080 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.242 ± 0.001 | 0.285 ± 0.001 | unsupported | unsupported | 0.244 ± 0.009 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 1.229 ± 0.026 | 1.291 ± 0.042 | unsupported | unsupported | 1.888 ± 0.076 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `1024x64` | 0.011 ± 0.001 | 0.016 ± 0.001 | unsupported | 0.013 ± 0.000 | 0.049 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `4096x256` | 0.107 ± 0.002 | 0.110 ± 0.014 | unsupported | 0.090 ± 0.003 | 0.248 ± 0.003 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.029 ± 0.000 | 0.038 ± 0.002 | unsupported | 0.015 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.115 ± 0.024 | 0.099 ± 0.010 | unsupported | 0.082 ± 0.015 | 0.179 ± 0.007 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `1024x64` | 0.031 ± 0.004 | 0.043 ± 0.003 | unsupported | 0.105 ± 0.002 | 0.194 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `4096x256` | 0.342 ± 0.021 | 0.365 ± 0.052 | unsupported | 0.505 ± 0.043 | 1.683 ± 0.016 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.074 ± 0.003 | 0.097 ± 0.002 | unsupported | 0.103 ± 0.003 | 0.159 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 0.261 ± 0.008 | 0.303 ± 0.011 | unsupported | 0.618 ± 0.018 | 1.051 ± 0.085 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | 0.054 ± 0.001 | 0.054 ± 0.000 | unsupported | 0.118 ± 0.005 | 0.200 ± 0.005 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | 0.890 ± 0.003 | 0.864 ± 0.002 | unsupported | 1.815 ± 0.009 | 1.756 ± 0.024 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.036 ± 0.000 | 0.037 ± 0.001 | unsupported | 0.096 ± 0.002 | 0.141 ± 0.013 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.420 ± 0.002 | 0.399 ± 0.003 | unsupported | 0.732 ± 0.035 | 0.963 ± 0.064 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | 0.056 ± 0.000 | 0.056 ± 0.001 | unsupported | 0.123 ± 0.001 | 0.178 ± 0.024 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | 0.913 ± 0.009 | 0.892 ± 0.003 | unsupported | 1.850 ± 0.019 | 1.769 ± 0.022 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.037 ± 0.000 | 0.038 ± 0.001 | unsupported | 0.100 ± 0.001 | 0.141 ± 0.005 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 0.439 ± 0.001 | 0.415 ± 0.003 | unsupported | 0.752 ± 0.025 | 0.954 ± 0.014 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `1024x64` | 0.130 ± 0.003 | 0.147 ± 0.007 | unsupported | 0.140 ± 0.001 | 0.225 ± 0.005 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `4096x256` | 1.654 ± 0.059 | 1.702 ± 0.058 | unsupported | 1.157 ± 0.010 | 2.235 ± 0.035 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.205 ± 0.007 | 0.235 ± 0.001 | unsupported | 0.062 ± 0.001 | 0.204 ± 0.003 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 1.012 ± 0.028 | 1.062 ± 0.031 | unsupported | 0.482 ± 0.006 | 1.292 ± 0.054 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | 0.183 ± 0.001 | 0.183 ± 0.002 | unsupported | 0.274 ± 0.002 | 0.315 ± 0.006 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | 2.911 ± 0.004 | 2.902 ± 0.019 | unsupported | 4.300 ± 0.014 | 4.036 ± 0.057 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.083 ± 0.009 | 0.083 ± 0.009 | unsupported | 0.202 ± 0.002 | 0.212 ± 0.002 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 1.169 ± 0.001 | 1.145 ± 0.026 | unsupported | 1.577 ± 0.013 | 2.062 ± 0.036 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `1024x64` | 0.746 ± 0.008 | 1.313 ± 0.005 | unsupported | 0.264 ± 0.002 | 0.238 ± 0.018 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `4096x256` | 19.163 ± 0.345 | 29.149 ± 0.756 | unsupported | 5.458 ± 0.042 | 2.302 ± 0.032 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 0.946 ± 0.027 | 1.695 ± 0.053 | unsupported | 0.264 ± 0.012 | 0.177 ± 0.019 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 10.049 ± 0.523 | 22.529 ± 1.414 | unsupported | 2.520 ± 0.013 | 1.215 ± 0.017 | - | - |
| cpu/output_reuse | `add_into` | f64 | 1 | `33554432` | 29.799 ± 0.286 | - | unsupported | 29.574 ± 0.768 | - | 34.021 ± 1.089 | 42.807 ± 2.029 |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 25.182 ± 0.830 | - | unsupported | 22.106 ± 0.595 | - | 36.607 ± 4.798 | 32.763 ± 9.448 |
| cpu/output_reuse | `conj_into` | c64 | 1 | `16777216` | 22.807 ± 0.223 | - | unsupported | 24.641 ± 0.843 | - | 23.228 ± 0.334 | 26.951 ± 0.833 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 17.495 ± 1.596 | - | unsupported | 15.595 ± 0.431 | - | 24.358 ± 0.961 | 19.197 ± 0.475 |
| cpu/output_reuse | `copy_read_into` | f64 | 1 | `33554432` | 14.346 ± 0.233 | - | unsupported | 24.086 ± 0.384 | - | 15.846 ± 0.208 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 16.083 ± 0.750 | - | unsupported | 15.716 ± 0.401 | - | 16.442 ± 0.215 | - |
| cpu/output_reuse | `div_into` | f64 | 1 | `33554432` | 30.280 ± 0.984 | - | unsupported | 29.111 ± 0.256 | - | 31.309 ± 0.886 | 38.945 ± 0.316 |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 24.162 ± 0.928 | - | unsupported | 22.287 ± 0.440 | - | 31.502 ± 0.651 | 25.976 ± 0.616 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 1 | `1024x1024` | 48.708 ± 0.211 | - | unsupported | 50.519 ± 0.348 | - | 49.040 ± 1.754 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 22.915 ± 0.223 | - | unsupported | 26.103 ± 0.438 | - | 23.577 ± 0.124 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 1 | `1024x1024` | 48.707 ± 0.202 | - | unsupported | 50.291 ± 0.326 | - | 48.264 ± 0.190 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 22.943 ± 0.072 | - | unsupported | 25.893 ± 0.448 | - | 23.357 ± 0.051 | - |
| cpu/output_reuse | `mul_into` | f64 | 1 | `33554432` | 29.532 ± 0.439 | - | unsupported | 29.207 ± 0.347 | - | 32.223 ± 0.753 | 39.287 ± 0.588 |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 23.499 ± 0.674 | - | unsupported | 22.036 ± 3.844 | - | 29.171 ± 2.071 | 26.344 ± 2.210 |
| cpu/output_reuse | `neg_into` | f64 | 1 | `33554432` | 23.295 ± 0.378 | - | unsupported | 23.442 ± 0.637 | - | 26.063 ± 0.653 | 28.138 ± 1.034 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 16.986 ± 2.084 | - | unsupported | 15.336 ± 0.105 | - | 23.331 ± 0.348 | 17.373 ± 0.229 |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `256x256,rhs=16` | 0.545 ± 0.004 | unsupported | unsupported | 0.900 ± 0.010 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `768x768,rhs=16` | 9.157 ± 0.088 | unsupported | unsupported | 12.944 ± 0.045 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 0.604 ± 0.001 | unsupported | unsupported | 0.620 ± 0.003 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 6.439 ± 1.615 | unsupported | unsupported | 6.763 ± 0.120 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 1 | `33554432` | 29.642 ± 0.303 | - | unsupported | 29.975 ± 0.751 | - | 32.964 ± 0.633 | 39.740 ± 0.499 |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 26.030 ± 1.170 | - | unsupported | 21.744 ± 0.275 | - | 31.434 ± 1.312 | 25.416 ± 2.330 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 1 | `8192x1 -> 8192x4096` | 110.539 ± 3.018 | - | 0.002 ± 0.000 | 111.074 ± 0.981 | 108.301 ± 3.022 | 135.493 ± 3.815 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 45.689 ± 0.271 | - | 0.002 ± 0.000 | 35.659 ± 1.263 | 56.354 ± 0.885 | 140.888 ± 4.864 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 1 | `33554432` | 69.312 ± 1.653 | - | 69.896 ± 1.509 | 70.631 ± 1.411 | 71.116 ± 0.594 | 78.128 ± 1.008 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 23.524 ± 0.220 | - | 23.320 ± 0.420 | 23.391 ± 0.342 | 36.330 ± 0.493 | 82.498 ± 1.603 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 1 | `8192 -> 8192x8192` | 219.950 ± 1.522 | - | 219.544 ± 1.563 | 222.746 ± 2.503 | 225.767 ± 2.552 | 254.952 ± 4.535 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 72.157 ± 0.423 | - | 73.590 ± 4.292 | 71.137 ± 0.138 | 113.522 ± 0.909 | 260.863 ± 10.363 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 1 | `8388608x2x2 -> 8388608x2` | 62.159 ± 2.548 | - | 61.546 ± 1.876 | 75.242 ± 3.489 | 68.376 ± 1.505 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 20.709 ± 0.647 | - | 20.933 ± 0.163 | 24.598 ± 0.612 | 35.334 ± 0.556 | - | - |
| cpu/structural_shape | `reshape` | f64 | 1 | `33554432 -> 8192x4096` | 137.426 ± 3.488 | - | 0.002 ± 0.000 | 126.906 ± 1.863 | 122.085 ± 1.080 | 154.900 ± 2.927 | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 41.833 ± 0.639 | - | 0.002 ± 0.000 | 40.822 ± 0.446 | 51.536 ± 2.745 | 161.810 ± 2.523 | - |
| cpu/structural_shape | `transpose` | f64 | 1 | `4096x4096` | 90.799 ± 0.983 | - | 0.002 ± 0.000 | 79.822 ± 0.715 | 85.266 ± 0.380 | 215.620 ± 10.290 | 130.983 ± 1.014 |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 31.433 ± 0.724 | - | 0.002 ± 0.000 | 82.122 ± 1.399 | 43.734 ± 0.510 | 216.616 ± 2.145 | 53.175 ± 2.353 |
| cpu/structural_shape | `tril` | f64 | 1 | `4096x4096` | 60.693 ± 1.052 | - | 60.833 ± 2.003 | 67.101 ± 1.390 | 65.948 ± 0.987 | 81.677 ± 1.596 | - |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 21.813 ± 0.388 | - | 21.909 ± 0.988 | 23.648 ± 0.467 | 33.821 ± 0.953 | 84.596 ± 1.753 | - |
| cpu/structural_shape | `triu` | f64 | 1 | `4096x4096` | 60.075 ± 0.846 | - | 59.710 ± 1.571 | 66.067 ± 0.935 | 65.954 ± 1.276 | 82.924 ± 10.019 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 21.203 ± 0.239 | - | 20.840 ± 0.343 | 22.538 ± 0.310 | 33.848 ± 0.538 | 83.211 ± 14.094 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | f64 | 1 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | f64 | 4 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.249863 | 515616.44 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 5.000405 | 312525.31 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 5.264527 | 329032.94 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 6.747193 | 421699.56 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 5.641951 | 352621.94 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 6.427796 | 401737.25 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 19.639361 | 1227460.06 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 19.527973 | 1220498.31 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 8.051321 | 503207.56 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 6.786007 | 424125.44 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 11.848462 | 740528.88 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 9.861426 | 616339.12 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 5.238227 | 327389.19 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 5.581409 | 348838.06 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 153.764757 | 9610297.31 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 140.331585 | 8770724.06 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 101.124547 | 6320284.19 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 103.391880 | 6461992.50 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 19.716589 | 1232286.81 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 8.321741 | 520108.81 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 5.805337 | 362833.56 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 6.245643 | 390352.69 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 154.910181 | 9681886.31 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 90.840294 | 5677518.38 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 67.698095 | 4231130.94 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 70.064068 | 4379004.25 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 16.068654 | 1004290.87 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 17.474968 | 1092185.50 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 377.059924 | 23566245.25 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 337.405801 | 21087862.56 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 16.463407 | 1028962.94 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 17.726685 | 1107917.81 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 215.943823 | 13496488.94 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 211.986718 | 13249169.88 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 16.149594 | 1009349.62 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 16.407606 | 1025475.38 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 360.291162 | 22518197.62 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 340.922969 | 21307685.56 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 16.552514 | 1034532.12 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 16.350867 | 1021929.19 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 213.562848 | 13347678.00 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 225.231481 | 14076967.56 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.430552 | 147352.38 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.149534 | 158586.47 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.944109 | 139751.70 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.005443 | 140710.05 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 3.396446 | 424555.75 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.821985 | 1602748.12 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 17.808175 | 2226021.88 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 17.731102 | 2216387.75 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.161147 | 127517.92 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.986938 | 77920.91 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.230300 | 81723.44 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.242884 | 81920.06 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.631265 | 578908.12 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.205544 | 1025693.00 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.253361 | 906670.12 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.297955 | 912244.38 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.762599 | 230665.61 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.720025 | 136250.39 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.969012 | 77640.81 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.076763 | 79324.42 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 21.424896 | 2678112.00 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.604288 | 1825536.00 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.960347 | 1245043.38 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.909282 | 1238660.25 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.259550 | 160305.47 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.401596 | 100024.94 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.992427 | 46756.67 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.071776 | 47996.50 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.970584 | 1121323.00 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.809697 | 726212.12 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.804817 | 600602.12 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.569646 | 571205.75 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.329630 | 192650.47 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 18.236476 | 284944.94 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.576233 | 196503.64 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.621426 | 197209.78 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.748802 | 1843600.25 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 35.364476 | 4420559.50 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 25.100579 | 3137572.38 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 24.984913 | 3123114.12 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.273717 | 144901.83 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.933632 | 108338.00 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.604291 | 87567.05 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.608388 | 87631.06 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.813431 | 976678.88 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.407942 | 1550992.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.837079 | 1229634.88 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.543269 | 1192908.62 |
| layer_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.166616 | 190103.38 |
| layer_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.270890 | 160482.66 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.660543 | 57195.98 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.110857 | 79857.14 |
| layer_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.393946 | 1924243.25 |
| layer_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.216790 | 902098.75 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.029264 | 628658.00 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.331738 | 666467.25 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.649869 | 182029.20 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.424564 | 69133.81 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 8.951681 | 139870.02 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 11.702352 | 182849.25 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.888871 | 1111108.88 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.416191 | 677023.88 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.157354 | 519669.25 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.395004 | 549375.50 |
| log_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.755775 | 230558.98 |
| log_softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.412189 | 131440.45 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.374570 | 130852.66 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.331534 | 145805.22 |
| log_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.970292 | 2246286.50 |
| log_softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.717747 | 1214718.38 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.249548 | 1656193.50 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.704336 | 1713042.00 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.352582 | 208634.09 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.052628 | 63322.31 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 13.389608 | 209212.62 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 15.341274 | 239707.41 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 13.702657 | 1712832.12 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.215097 | 776887.12 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.118281 | 1014785.12 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.453869 | 1056733.62 |
| masked_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.176095 | 252751.48 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 9.529313 | 148895.52 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 10.747844 | 167935.06 |
| masked_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 26.046097 | 3255762.12 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 15.187089 | 1898386.12 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 15.851789 | 1981473.62 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.632876 | 244263.69 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 15.462973 | 241608.95 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 18.216178 | 284627.78 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.103075 | 1887884.38 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.829315 | 1228664.38 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 10.329391 | 1291173.88 |
| reduce_mean | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 3.142663 | 49104.11 |
| reduce_mean | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.861799 | 13465.61 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.723800 | 11309.38 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.004292 | 15692.06 |
| reduce_mean | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.985945 | 248243.12 |
| reduce_mean | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.723791 | 90473.88 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.853181 | 106647.62 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.877335 | 109666.88 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.456943 | 38389.73 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.929861 | 14529.08 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.875594 | 29306.16 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.412851 | 37700.80 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.435042 | 179380.25 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.654846 | 81855.75 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.916716 | 114589.50 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.790520 | 98815.00 |
| rms_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.411302 | 193926.59 |
| rms_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.711203 | 104862.55 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.974360 | 30849.38 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.728887 | 42638.86 |
| rms_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.465198 | 1683149.75 |
| rms_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.039329 | 504916.13 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.732083 | 341510.38 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.916266 | 364533.25 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.191220 | 159237.81 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.607772 | 103246.44 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.734304 | 73973.50 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.211470 | 97054.22 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.405458 | 1050682.25 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.947504 | 618438.00 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.086740 | 260842.50 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.425905 | 303238.12 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.792173 | 199877.70 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.534751 | 117730.48 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.438105 | 53720.39 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.481376 | 54396.50 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.045801 | 1755725.12 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.518462 | 1814807.75 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.116776 | 889597.00 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.909199 | 863649.88 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.014072 | 140844.88 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.167548 | 96367.94 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.307964 | 36061.94 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.345976 | 36655.88 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.703817 | 962977.12 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.853119 | 731639.88 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.361574 | 420196.75 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.195012 | 399376.50 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.396362 | 178068.16 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.843237 | 122550.58 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.580120 | 55939.38 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.608763 | 56386.92 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.149475 | 1768684.38 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.802573 | 1850321.62 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.302172 | 912771.50 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.133327 | 891665.88 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.016777 | 140887.14 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.430961 | 100483.77 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.368938 | 37014.66 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.413022 | 37703.47 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.632854 | 954106.75 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.013660 | 751707.50 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.514200 | 439275.00 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.321449 | 415181.12 |
| softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.393239 | 224894.36 |
| softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.933764 | 139590.06 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.306043 | 129781.92 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.395754 | 146808.66 |
| softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.881526 | 2235190.75 |
| softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.252189 | 1156523.62 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.233698 | 1654212.25 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.615900 | 1701987.50 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.072940 | 204264.69 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.953793 | 61778.02 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 13.136413 | 205256.45 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 15.049618 | 235150.28 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.334854 | 1291856.75 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.853125 | 481640.62 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.097722 | 1012215.25 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.496589 | 1062073.62 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 20.160468 | 315007.31 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 17.519557 | 273743.08 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 11.687516 | 182617.44 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 11.735916 | 183373.69 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 32.285265 | 4035658.13 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 34.400203 | 4300025.38 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 23.285044 | 2910630.50 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 23.218650 | 2902331.25 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.569638 | 212025.59 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 12.952943 | 202389.73 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.300171 | 82815.17 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.300040 | 82813.12 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.497360 | 2062170.00 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.615501 | 1576937.62 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.354305 | 1169288.12 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.156985 | 1144623.12 |
| take_along_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.234328 | 238036.38 |
| take_along_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 16.871336 | 263614.62 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 47.727806 | 745746.97 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 84.062986 | 1313484.16 |
| take_along_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.414680 | 2301835.00 |
| take_along_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 43.667023 | 5458377.88 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 153.305109 | 19163138.62 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 233.195156 | 29149394.50 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.342713 | 177229.89 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 16.877530 | 263711.41 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 60.566408 | 946350.12 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 108.466718 | 1694792.47 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.723281 | 1215410.12 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 20.159746 | 2519968.25 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 80.391742 | 10048967.75 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 180.230169 | 22528771.12 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 14.401705 | 900106.56 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 8.716465 | 544779.06 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 207.102798 | 12943924.88 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 146.508673 | 9156792.06 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 9.912761 | 619547.56 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 9.662285 | 603892.81 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 108.209926 | 6763120.38 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 103.016785 | 6438549.06 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.023954 | 1497.12 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002805 | 175.31 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.023825 | 1489.06 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002565 | 160.31 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000121 | 7.56 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.022983 | 1436.44 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.007865 | 491.56 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000210 | 13.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.022181 | 1386.31 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.007214 | 450.88 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000160 | 10.00 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.022963 | 1435.19 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.006071 | 379.44 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000190 | 11.88 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.022552 | 1409.50 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.005932 | 370.75 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.021370 | 1335.62 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.004058 | 253.62 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000111 | 6.94 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.020889 | 1305.56 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003186 | 199.12 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 24.260 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/norm_fro` (c64, threads=4, shape=`2048x1536`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 11.233 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 21.7x faster than the slowest successful cell (`pytorch-cpu`, 24.364 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 11.9x faster than the slowest successful cell (`pytorch-cpu`, 24.364 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 11.9x faster than the slowest successful cell (`pytorch-cpu`, 24.364 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 13.2x faster than the slowest successful cell (`pytorch-cpu`, 11.147 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 13.3x faster than the slowest successful cell (`pytorch-cpu`, 11.147 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 18.5x faster than the slowest successful cell (`pytorch-cpu`, 24.230 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 24.230 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 24.230 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 13.3x faster than the slowest successful cell (`pytorch-cpu`, 10.774 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 13.4x faster than the slowest successful cell (`pytorch-cpu`, 10.774 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 19.7x faster than the slowest successful cell (`julia-base`, 8.062 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 14.2x faster than the slowest successful cell (`julia-base`, 8.062 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 15.2x faster than the slowest successful cell (`julia-base`, 8.062 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 12.9x faster than the slowest successful cell (`julia-base`, 8.488 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 16.5x faster than the slowest successful cell (`julia-base`, 8.488 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 12.7x faster than the slowest successful cell (`julia-base`, 8.488 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 15.6x faster than the slowest successful cell (`julia-base`, 8.488 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 2834.9x faster than the slowest successful cell (`julia-base`, 9.999 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `jax-cpu` is 10.2x faster than the slowest successful cell (`julia-base`, 10.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 11.0x faster than the slowest successful cell (`julia-base`, 10.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 3864.7x faster than the slowest successful cell (`julia-base`, 10.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 11.8x faster than the slowest successful cell (`jax-cpu`, 0.041 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x4x4`): `tenferro-direct` is 10.0x faster than the slowest successful cell (`jax-cpu`, 0.013 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`jax-cpu`, 0.024 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=1, shape=`1x2x2`): `tenferro-direct` is 12.5x faster than the slowest successful cell (`jax-cpu`, 0.027 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=1, shape=`1x4x4`): `tenferro-direct` is 10.0x faster than the slowest successful cell (`jax-cpu`, 0.026 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `pytorch-cpu` is 14.8x faster than the slowest successful cell (`jax-cpu`, 20.390 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 16.6x faster than the slowest successful cell (`jax-cpu`, 20.390 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 18.4x faster than the slowest successful cell (`jax-cpu`, 20.390 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=1, shape=`4096x256`): `jax-cpu` is 12.7x faster than the slowest successful cell (`tenferro-eager`, 29.149 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 18.5x faster than the slowest successful cell (`tenferro-eager`, 22.529 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 80987.9x faster than the slowest successful cell (`julia-base`, 135.493 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 58363.0x faster than the slowest successful cell (`julia-base`, 140.888 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 93765.4x faster than the slowest successful cell (`julia-base`, 154.900 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 65140.7x faster than the slowest successful cell (`julia-base`, 161.810 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 139740.6x faster than the slowest successful cell (`julia-base`, 215.620 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 90445.1x faster than the slowest successful cell (`julia-base`, 216.616 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 179.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 106.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 143.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 117.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 190.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 186.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 4754.5 GB/s at 0.004 ms. The conservative physical lower bound is 0.168 ms, so the cell is 47.5x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 6437.2 GB/s at 0.003 ms. The conservative physical lower bound is 0.042 ms, so the cell is 16.1x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 160451.6 GB/s at 0.002 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1604.5x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 111199.4 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 278.0x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 162491.2 GB/s at 0.002 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1624.9x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 108065.8 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 270.2x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 86984.9 GB/s at 0.002 ms. The conservative physical lower bound is 1.342 ms, so the cell is 869.8x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 56040.8 GB/s at 0.002 ms. The conservative physical lower bound is 0.336 ms, so the cell is 140.1x faster than the bound.
