# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261219_184037/run.yaml`
- Timestamp: `2026-12-19T18:40:37.038597+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261219_184037`.

- tenferro-rs commit: `52861eea99e507c87c6e1d780b6b3b1df8e39ab2`

## CPU Information

- Model: `INTEL(R) XEON(R) PLATINUM 8573C`
- Vendor: `GenuineIntel`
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

- CSV: `data/results/amd-cpu/cpu/public_api/20261219_184037/cpu_public_api_t1_20261219_184037.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261219_184037/cpu_public_api_t4_20261219_184037.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 1 | `448x448` | 2.240 ± 0.014 | - | 2.240 ± 0.019 | - | 2.482 ± 0.022 | 2.927 ± 0.069 | 3.025 ± 0.191 | - |
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 1.699 ± 0.021 | - | 1.732 ± 0.022 | - | 1.417 ± 0.026 | 2.532 ± 0.663 | 2.323 ± 0.197 | - |
| cpu/complex | `conj` | - | c64 | 1 | `16777216` | 99.339 ± 0.710 | - | 99.300 ± 0.759 | - | 99.345 ± 0.528 | 97.237 ± 7.772 | 104.752 ± 1.005 | 120.168 ± 0.852 |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 35.835 ± 0.685 | - | 35.827 ± 0.621 | - | 36.067 ± 0.776 | 53.347 ± 0.477 | 104.372 ± 0.513 | 49.004 ± 1.711 |
| cpu/complex | `div` | - | c64 | 1 | `8388608` | 80.271 ± 0.383 | - | 80.050 ± 0.330 | - | 72.407 ± 0.586 | 75.576 ± 0.805 | 90.240 ± 1.052 | 91.871 ± 0.206 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 35.316 ± 0.222 | - | 34.936 ± 0.529 | - | 25.646 ± 0.551 | 39.111 ± 0.403 | 88.607 ± 1.423 | 43.086 ± 1.118 |
| cpu/complex | `dot_general` | - | c64 | 1 | `640x640` | 22.549 ± 0.178 | - | 22.330 ± 0.094 | - | 19.374 ± 0.044 | 59.904 ± 0.237 | 22.154 ± 0.168 | - |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 11.463 ± 0.061 | - | 11.451 ± 0.032 | - | 10.011 ± 0.041 | 30.241 ± 0.238 | 11.309 ± 0.635 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 1 | `640x640` | 22.360 ± 0.049 | - | unsupported | - | 19.841 ± 0.034 | 66.968 ± 0.183 | 23.106 ± 3.314 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 11.456 ± 0.034 | - | unsupported | - | 10.318 ± 0.812 | 31.348 ± 0.788 | 14.339 ± 3.053 | - |
| cpu/complex | `eig` | - | c64 | 1 | `112x112` | 5.328 ± 0.057 | - | 5.311 ± 0.060 | - | 8.547 ± 0.052 | 9.701 ± 0.022 | 9.520 ± 0.128 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 8.244 ± 0.084 | - | 8.351 ± 0.056 | - | 8.839 ± 0.023 | 15.563 ± 0.062 | 15.831 ± 0.052 | - |
| cpu/complex | `exp` | - | c64 | 1 | `4194304` | 44.353 ± 0.420 | - | 45.044 ± 1.636 | - | 85.155 ± 0.930 | 81.250 ± 0.565 | 60.614 ± 9.208 | 59.125 ± 1.290 |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 20.885 ± 0.157 | - | 20.866 ± 0.080 | - | 37.436 ± 0.230 | 41.770 ± 1.085 | 60.497 ± 6.629 | 28.188 ± 3.777 |
| cpu/complex | `log` | - | c64 | 1 | `4194304` | 78.568 ± 0.226 | - | 78.389 ± 0.130 | - | 112.730 ± 0.346 | 166.977 ± 1.270 | 96.734 ± 3.480 | 100.276 ± 10.527 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 34.765 ± 0.172 | - | 34.767 ± 0.447 | - | 47.644 ± 0.509 | 65.935 ± 0.516 | 98.887 ± 1.571 | 48.018 ± 7.430 |
| cpu/complex | `mul` | - | c64 | 1 | `8388608` | 57.547 ± 0.538 | - | 56.548 ± 0.974 | - | 56.613 ± 0.155 | 59.072 ± 0.678 | 59.751 ± 0.619 | 63.724 ± 0.534 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 21.431 ± 0.172 | - | 21.399 ± 0.556 | - | 21.374 ± 0.214 | 31.217 ± 0.863 | 60.220 ± 0.264 | 28.584 ± 1.971 |
| cpu/complex | `norm_fro` | - | c64 | 1 | `2048x1536` | 1.646 ± 0.016 | - | 13.682 ± 0.021 | - | 13.240 ± 0.114 | 9.087 ± 0.052 | 2.271 ± 0.046 | - |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.739 ± 0.012 | - | 5.888 ± 0.055 | - | 6.725 ± 0.008 | 2.206 ± 0.586 | 2.403 ± 0.037 | - |
| cpu/complex | `qr` | - | c64 | 1 | `256x256` | 4.085 ± 0.026 | - | 4.136 ± 0.073 | - | 3.719 ± 0.022 | 4.458 ± 0.026 | 5.000 ± 0.172 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 2.632 ± 0.028 | - | 2.642 ± 0.023 | - | 2.519 ± 0.020 | 5.803 ± 0.072 | 4.979 ± 0.046 | - |
| cpu/complex | `solve` | - | c64 | 1 | `384x384,rhs=8` | 2.752 ± 0.022 | - | 2.688 ± 0.058 | - | 2.472 ± 0.018 | 3.428 ± 0.023 | 3.372 ± 0.079 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 2.227 ± 0.022 | - | 2.136 ± 0.021 | - | 1.704 ± 0.024 | 2.994 ± 0.809 | 2.625 ± 0.012 | - |
| cpu/complex | `svd` | - | c64 | 1 | `160x160` | 3.972 ± 0.038 | - | 3.965 ± 0.024 | - | 2.963 ± 0.015 | 3.916 ± 0.018 | 3.910 ± 0.048 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 3.988 ± 0.046 | - | 3.965 ± 0.056 | - | 3.078 ± 0.026 | 5.904 ± 0.410 | 6.114 ± 0.234 | - |
| cpu/complex | `tensordot` | - | c64 | 1 | `640x640` | 22.323 ± 0.031 | - | 22.379 ± 0.069 | - | 19.425 ± 0.034 | 59.851 ± 0.075 | 20.537 ± 0.120 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 11.474 ± 0.028 | - | 11.505 ± 0.093 | - | 10.020 ± 0.022 | 30.022 ± 0.169 | 10.384 ± 4.192 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 1 | `1024x1024` | 21.279 ± 0.077 | - | unsupported | - | 20.128 ± 0.441 | 55.173 ± 0.123 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 13.501 ± 0.096 | - | unsupported | - | 10.248 ± 0.025 | 27.440 ± 0.374 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 1 | `33554432` | 97.246 ± 0.793 | - | 97.787 ± 0.095 | - | 99.191 ± 1.569 | 102.667 ± 0.806 | 104.772 ± 1.412 | 125.569 ± 1.847 |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 36.434 ± 0.915 | - | 35.502 ± 0.961 | - | 35.381 ± 0.131 | 55.429 ± 1.397 | 106.376 ± 1.257 | 52.138 ± 1.558 |
| cpu/elementwise_reduction | `add` | - | f64 | 1 | `33554432` | 110.869 ± 0.497 | - | 109.905 ± 0.560 | - | 113.165 ± 0.468 | 123.862 ± 0.287 | 117.257 ± 8.173 | 132.069 ± 0.681 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 42.043 ± 1.152 | - | 42.098 ± 1.133 | - | 43.349 ± 0.646 | 67.005 ± 0.406 | 117.571 ± 2.993 | 57.287 ± 3.187 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 1 | `4194304` | 13.706 ± 0.257 | - | 38.441 ± 0.651 | - | 33.331 ± 1.109 | 47.534 ± 0.687 | 54.180 ± 4.100 | 55.309 ± 6.166 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 6.656 ± 0.823 | - | 14.952 ± 0.489 | - | 19.429 ± 2.312 | 24.205 ± 0.289 | 54.203 ± 5.281 | 24.139 ± 6.667 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 1 | `8388608` | 12.425 ± 0.385 | - | 11.391 ± 1.346 | - | 31.387 ± 1.631 | 35.840 ± 1.277 | 30.952 ± 3.652 | 36.338 ± 3.717 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 5.750 ± 0.580 | - | 5.522 ± 0.900 | - | 11.342 ± 0.630 | 19.263 ± 0.658 | 33.616 ± 4.302 | 12.570 ± 8.705 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 1 | `33554432` | 33.135 ± 0.411 | - | 32.141 ± 0.860 | - | 58.541 ± 1.532 | 43.106 ± 0.288 | 33.249 ± 1.004 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 16.089 ± 0.300 | - | 16.043 ± 0.848 | - | 21.287 ± 0.562 | 21.770 ± 0.425 | 32.919 ± 0.359 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 1 | `8388608` | 11.908 ± 0.088 | - | 11.995 ± 0.376 | - | 25.268 ± 1.086 | 64.966 ± 0.294 | 48.982 ± 3.562 | 50.782 ± 3.416 |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 5.481 ± 0.026 | - | 5.474 ± 0.036 | - | 10.331 ± 0.031 | 33.920 ± 0.671 | 50.000 ± 4.799 | 21.757 ± 7.121 |
| cpu/elementwise_reduction | `div` | - | f64 | 1 | `33554432` | 111.358 ± 0.414 | - | 111.888 ± 2.000 | - | 113.343 ± 0.540 | 148.684 ± 0.787 | 117.670 ± 7.118 | 134.376 ± 0.561 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 42.524 ± 1.110 | - | 42.599 ± 0.619 | - | 42.179 ± 0.863 | 78.899 ± 1.959 | 122.872 ± 4.100 | 54.241 ± 6.305 |
| cpu/elementwise_reduction | `exp` | - | f64 | 1 | `8388608` | 7.296 ± 0.069 | - | 7.357 ± 0.076 | - | 21.400 ± 1.964 | 26.469 ± 2.216 | 45.654 ± 6.715 | 47.830 ± 5.688 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 3.524 ± 0.018 | - | 3.533 ± 0.036 | - | 8.815 ± 0.154 | 16.000 ± 0.320 | 46.987 ± 6.079 | 20.848 ± 8.610 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 1 | `4194304` | 10.203 ± 0.024 | - | 10.241 ± 0.075 | - | 16.800 ± 0.158 | 15.566 ± 0.284 | 26.441 ± 3.784 | 28.276 ± 6.247 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 4.612 ± 0.015 | - | 4.603 ± 0.036 | - | 7.882 ± 0.051 | 10.170 ± 0.492 | 26.416 ± 5.400 | 13.034 ± 5.359 |
| cpu/elementwise_reduction | `log` | - | f64 | 1 | `8388608` | 12.754 ± 0.088 | - | 12.861 ± 0.092 | - | 22.539 ± 0.351 | 57.620 ± 0.401 | 60.600 ± 5.131 | 64.174 ± 6.190 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 5.928 ± 0.003 | - | 5.952 ± 0.018 | - | 9.945 ± 0.218 | 30.964 ± 0.514 | 61.155 ± 6.707 | 26.532 ± 7.922 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 1 | `4194304` | 6.095 ± 0.024 | - | 6.098 ± 0.012 | - | 14.153 ± 0.205 | 35.549 ± 0.879 | 32.443 ± 3.860 | 35.427 ± 5.425 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 2.908 ± 0.006 | - | 2.912 ± 0.006 | - | 7.065 ± 0.265 | 19.719 ± 0.230 | 32.787 ± 5.633 | 14.542 ± 5.811 |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 1 | `1024x64` | 0.232 ± 0.004 | 0.234 ± 0.010 | unsupported | - | unsupported | 0.414 ± 0.022 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.160 ± 0.012 | 0.164 ± 0.011 | unsupported | - | unsupported | 0.333 ± 0.023 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 1 | `1024x64` | 0.167 ± 0.002 | 0.177 ± 0.013 | unsupported | - | unsupported | 0.373 ± 0.016 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.165 ± 0.002 | 0.184 ± 0.003 | unsupported | - | unsupported | 0.303 ± 0.026 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 1 | `33554432` | 111.435 ± 1.618 | - | 110.159 ± 1.277 | - | 114.744 ± 0.345 | 131.382 ± 1.798 | 123.148 ± 6.947 | 137.151 ± 0.381 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 43.661 ± 0.798 | - | 42.436 ± 0.367 | - | 42.206 ± 0.979 | 68.774 ± 0.800 | 124.496 ± 0.886 | 54.805 ± 1.013 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 1 | `33554432` | 110.666 ± 0.843 | - | 109.396 ± 0.609 | - | 114.824 ± 0.345 | 129.504 ± 0.332 | 125.047 ± 5.116 | 136.309 ± 1.284 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 42.324 ± 1.192 | - | 42.199 ± 1.304 | - | 42.520 ± 2.972 | 69.133 ± 1.330 | 123.077 ± 1.353 | 55.763 ± 2.186 |
| cpu/elementwise_reduction | `mul` | - | f64 | 1 | `33554432` | 110.899 ± 0.608 | - | 110.372 ± 0.507 | - | 112.321 ± 0.634 | 126.246 ± 0.385 | 118.573 ± 1.237 | 132.280 ± 0.413 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 41.624 ± 0.365 | - | 41.945 ± 0.860 | - | 43.004 ± 0.491 | 66.677 ± 0.848 | 120.220 ± 1.166 | 56.276 ± 5.263 |
| cpu/elementwise_reduction | `neg` | - | f64 | 1 | `33554432` | 97.742 ± 0.861 | - | 97.528 ± 0.377 | - | 97.797 ± 0.873 | 102.242 ± 0.693 | 108.335 ± 7.940 | 122.229 ± 2.150 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 35.926 ± 0.585 | - | 35.937 ± 1.187 | - | 36.582 ± 2.231 | 55.179 ± 0.814 | 107.404 ± 1.603 | 53.763 ± 3.746 |
| cpu/elementwise_reduction | `pow` | - | f64 | 1 | `4194304` | 57.285 ± 0.130 | - | 57.742 ± 1.020 | - | 28.410 ± 0.236 | 66.888 ± 2.924 | 101.956 ± 0.205 | 76.291 ± 12.612 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 24.227 ± 0.168 | - | 24.286 ± 0.079 | - | 11.881 ± 0.096 | 34.284 ± 0.201 | 101.863 ± 9.572 | 34.440 ± 10.643 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 1 | `8192x4096` | 32.212 ± 0.372 | - | 34.966 ± 0.274 | - | 18.259 ± 1.889 | 76.427 ± 0.365 | 27.616 ± 1.555 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 8.648 ± 0.703 | - | 9.033 ± 0.821 | - | 5.892 ± 0.851 | 38.393 ± 0.082 | 26.111 ± 0.748 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.792 ± 0.054 | - | 1.790 ± 0.028 | - | 0.966 ± 0.013 | 4.328 ± 0.167 | 1.400 ± 0.014 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.794 ± 0.009 | - | 0.799 ± 0.007 | - | 0.551 ± 0.021 | 2.297 ± 0.058 | 1.285 ± 0.008 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.007 ± 0.020 | - | 1.012 ± 0.032 | - | 1.665 ± 0.006 | 1.533 ± 0.011 | 1.117 ± 0.009 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.563 ± 0.018 | - | 0.601 ± 0.014 | - | 0.851 ± 0.011 | 1.441 ± 0.020 | 1.053 ± 0.012 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 1 | `8192x4096` | 30.272 ± 1.300 | - | 34.834 ± 0.724 | - | 17.928 ± 0.254 | 76.350 ± 0.161 | 26.024 ± 0.450 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 8.906 ± 0.464 | - | 8.940 ± 1.349 | - | 5.833 ± 0.351 | 38.496 ± 0.063 | 24.178 ± 1.487 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.781 ± 0.026 | - | 1.771 ± 0.006 | - | 0.963 ± 0.001 | 4.312 ± 0.022 | 1.421 ± 0.011 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.781 ± 0.018 | - | 0.790 ± 0.005 | - | 0.538 ± 0.012 | 2.299 ± 0.025 | 1.302 ± 0.028 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.011 ± 0.013 | - | 1.011 ± 0.001 | - | 1.668 ± 0.005 | 1.534 ± 0.011 | 1.109 ± 0.032 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.559 ± 0.013 | - | 0.600 ± 0.018 | - | 0.848 ± 0.008 | 0.879 ± 0.004 | 1.054 ± 0.009 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 1 | `8192x4096` | 11.971 ± 1.765 | - | 11.017 ± 0.741 | - | 13.809 ± 1.170 | 36.680 ± 0.107 | 12.890 ± 2.445 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 5.160 ± 0.620 | - | 5.263 ± 0.475 | - | 5.010 ± 0.277 | 18.463 ± 0.124 | 13.318 ± 1.931 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.033 ± 0.004 | - | 1.036 ± 0.001 | - | 1.056 ± 0.013 | 1.328 ± 0.015 | 1.067 ± 0.003 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.541 ± 0.011 | - | 0.557 ± 0.012 | - | 0.552 ± 0.011 | 0.792 ± 0.018 | 1.044 ± 0.012 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.014 ± 0.020 | - | 1.004 ± 0.011 | - | 1.125 ± 0.007 | 1.139 ± 0.006 | 1.051 ± 0.003 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.562 ± 0.042 | - | 0.565 ± 0.021 | - | 0.750 ± 0.010 | 0.676 ± 0.026 | 1.030 ± 0.002 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 1 | `8192x4096` | 12.011 ± 2.260 | - | 13.521 ± 2.762 | - | 13.556 ± 3.099 | 20.834 ± 1.623 | 12.561 ± 2.299 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 5.289 ± 0.684 | - | 5.199 ± 0.574 | - | 5.086 ± 0.745 | 10.606 ± 0.784 | 12.247 ± 1.195 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.035 ± 0.018 | - | 1.037 ± 0.002 | - | 1.057 ± 0.001 | 1.204 ± 0.004 | 1.069 ± 0.010 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.513 ± 0.013 | - | 0.556 ± 0.008 | - | 0.553 ± 0.011 | 0.708 ± 0.031 | 1.055 ± 0.024 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.045 ± 0.004 | 1.045 ± 0.005 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.523 ± 0.004 | 0.551 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 0.967 ± 0.003 | 0.967 ± 0.004 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.512 ± 0.005 | 0.525 ± 0.010 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.002 ± 0.015 | - | 1.005 ± 0.002 | - | 1.122 ± 0.007 | 1.137 ± 0.003 | 1.052 ± 0.004 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.517 ± 0.011 | - | 0.557 ± 0.012 | - | 0.738 ± 0.014 | 0.666 ± 0.016 | 1.032 ± 0.004 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 1 | `8388608` | 33.198 ± 0.588 | - | 31.931 ± 1.260 | - | 46.837 ± 0.763 | 58.496 ± 0.853 | 56.296 ± 11.284 | 59.174 ± 3.545 |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 12.215 ± 0.114 | - | 12.087 ± 0.133 | - | 18.660 ± 0.177 | 30.851 ± 2.147 | 60.340 ± 11.763 | 31.816 ± 4.281 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 1 | `33554432` | 131.267 ± 0.146 | - | 131.350 ± 1.921 | - | 132.962 ± 3.988 | 184.512 ± 0.757 | 186.675 ± 2.169 | 189.823 ± 7.363 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 42.089 ± 0.633 | - | 42.224 ± 0.368 | - | 63.981 ± 24.665 | 98.087 ± 0.892 | 189.240 ± 1.145 | 77.501 ± 15.332 |
| cpu/elementwise_reduction | `select` | - | f64 | 1 | `33554432` | 114.769 ± 0.936 | - | 114.423 ± 0.773 | - | 128.115 ± 1.111 | 119.593 ± 0.465 | 128.096 ± 7.630 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 45.841 ± 0.435 | - | 46.345 ± 0.949 | - | 45.587 ± 1.340 | 64.698 ± 1.020 | 122.274 ± 2.658 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 1 | `33554432` | 100.135 ± 0.974 | - | 99.959 ± 0.572 | - | 105.357 ± 1.339 | 107.354 ± 0.394 | 111.284 ± 1.038 | 123.196 ± 1.322 |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 37.049 ± 0.469 | - | 37.131 ± 1.384 | - | 35.647 ± 0.959 | 57.965 ± 1.170 | 108.371 ± 1.115 | 50.605 ± 0.683 |
| cpu/elementwise_reduction | `sin` | - | f64 | 1 | `8388608` | 9.706 ± 0.055 | - | 10.233 ± 0.458 | - | 24.650 ± 0.805 | 64.903 ± 0.337 | 46.589 ± 6.634 | 53.116 ± 5.131 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 4.569 ± 0.028 | - | 4.577 ± 0.052 | - | 10.209 ± 0.094 | 34.345 ± 0.591 | 48.198 ± 4.611 | 21.318 ± 6.678 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 1 | `33554432` | 111.567 ± 0.319 | - | 110.665 ± 0.402 | - | 106.718 ± 0.713 | 114.132 ± 0.566 | 146.085 ± 1.311 | 155.720 ± 5.239 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 39.170 ± 0.577 | - | 39.118 ± 0.355 | - | 37.535 ± 0.795 | 62.140 ± 1.027 | 151.770 ± 1.448 | 63.016 ± 0.923 |
| cpu/elementwise_reduction | `sub` | - | f64 | 1 | `33554432` | 110.315 ± 0.628 | - | 110.293 ± 0.602 | - | 114.233 ± 0.814 | 124.856 ± 0.443 | 116.842 ± 0.634 | 133.024 ± 4.575 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 41.841 ± 0.840 | - | 41.720 ± 4.163 | - | 42.623 ± 0.703 | 65.960 ± 0.471 | 116.448 ± 0.369 | 54.648 ± 7.953 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 1 | `8388608` | 27.211 ± 0.250 | - | 27.318 ± 0.260 | - | 29.224 ± 0.247 | 25.862 ± 2.161 | 55.468 ± 6.636 | 60.109 ± 5.017 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 11.990 ± 0.041 | - | 11.967 ± 0.054 | - | 12.059 ± 0.072 | 15.240 ± 0.463 | 56.557 ± 7.417 | 25.011 ± 6.716 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 1 | `33554432` | 114.933 ± 0.804 | 115.240 ± 0.757 | unsupported | - | 128.409 ± 1.179 | 120.121 ± 0.367 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 45.932 ± 0.698 | 45.748 ± 1.215 | unsupported | - | 45.618 ± 0.696 | 64.144 ± 0.856 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 1 | `1048576+1048576` | 1.069 ± 0.004 | - | 1.080 ± 0.003 | - | 1.079 ± 0.004 | 1.102 ± 0.004 | 5.272 ± 3.990 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.566 ± 0.012 | - | 0.572 ± 0.011 | - | 0.601 ± 0.017 | 1.101 ± 0.003 | 6.364 ± 4.753 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 1 | `4194304 -> 2097152` | 1.078 ± 0.006 | - | 1.084 ± 0.006 | - | 1.065 ± 0.002 | 1.096 ± 0.009 | 1.256 ± 0.027 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.560 ± 0.012 | - | 0.564 ± 0.012 | - | 0.568 ± 0.013 | 1.138 ± 0.008 | 6.711 ± 4.600 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 1 | `2097152` | 1.608 ± 0.015 | - | unsupported | - | 1.657 ± 0.005 | 1.531 ± 0.016 | 5.995 ± 5.700 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.836 ± 0.002 | - | unsupported | - | 0.865 ± 0.030 | 1.292 ± 0.277 | 5.802 ± 3.266 | - |
| cpu/indexing_layout | `gather` | - | f64 | 1 | `262144` | 0.498 ± 0.023 | - | 0.510 ± 0.022 | - | 0.749 ± 0.009 | 0.366 ± 0.015 | 1.047 ± 0.074 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.350 ± 0.020 | - | 0.341 ± 0.038 | - | 0.425 ± 0.011 | 0.222 ± 0.011 | 1.065 ± 0.100 | - |
| cpu/indexing_layout | `pad` | - | f64 | 1 | `2097152` | 1.085 ± 0.004 | - | 1.094 ± 0.010 | - | 1.655 ± 0.011 | 1.098 ± 0.012 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.571 ± 0.012 | - | 0.576 ± 0.013 | - | 0.865 ± 0.015 | 1.145 ± 0.019 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 1 | `2097152` | 1.072 ± 0.015 | - | 1.072 ± 0.008 | - | 1.074 ± 0.019 | 1.101 ± 0.016 | 6.270 ± 10.534 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.564 ± 0.012 | - | 0.569 ± 0.012 | - | 0.569 ± 0.011 | 1.137 ± 0.006 | 4.929 ± 6.999 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 1 | `262144` | 0.740 ± 0.025 | - | 0.818 ± 0.007 | - | 1.240 ± 0.027 | 0.699 ± 0.018 | 1.925 ± 0.101 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 0.901 ± 0.031 | - | 0.929 ± 0.005 | - | 1.025 ± 0.010 | 0.659 ± 0.039 | 1.762 ± 0.120 | - |
| cpu/indexing_layout | `slice` | - | f64 | 1 | `4194304 -> 2096128` | 1.595 ± 0.013 | - | 0.001 ± 0.000 | - | 1.587 ± 0.010 | 1.623 ± 0.006 | 6.219 ± 1.288 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.824 ± 0.009 | - | 0.001 ± 0.000 | - | 0.833 ± 0.006 | 0.850 ± 0.041 | 6.142 ± 4.119 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x2x2` | 0.061 ± 0.004 | - | 0.063 ± 0.001 | - | 0.071 ± 0.001 | 0.082 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x4x4` | 0.107 ± 0.002 | - | 0.109 ± 0.001 | - | 0.084 ± 0.000 | 0.118 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x8x8` | 0.206 ± 0.006 | - | 0.215 ± 0.004 | - | 0.282 ± 0.007 | 0.236 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x128x128` | 0.031 ± 0.001 | - | 0.031 ± 0.003 | - | 0.119 ± 0.001 | 0.094 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.004 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.033 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x128x128` | 0.250 ± 0.013 | - | 0.262 ± 0.030 | - | 0.945 ± 0.003 | 0.586 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x32x32` | 0.016 ± 0.001 | - | 0.017 ± 0.000 | - | 0.027 ± 0.001 | 0.052 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.036 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.062 ± 0.001 | - | 0.087 ± 0.003 | - | 0.052 ± 0.002 | 0.074 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.107 ± 0.008 | - | 0.139 ± 0.003 | - | 0.093 ± 0.000 | 0.117 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.077 ± 0.001 | - | 0.079 ± 0.001 | - | 0.271 ± 0.010 | 0.260 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.058 ± 0.019 | - | 0.061 ± 0.006 | - | 0.097 ± 0.003 | 0.120 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.133 ± 0.003 | - | 0.123 ± 0.004 | - | 0.662 ± 0.010 | 0.888 ± 2.583 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | - | 0.042 ± 0.002 | 0.040 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.007 ± 0.004 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x2x2` | 0.390 ± 0.007 | - | 0.387 ± 0.007 | - | 0.560 ± 0.008 | 0.656 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x4x4` | 1.646 ± 0.011 | - | 1.632 ± 0.021 | - | 1.896 ± 0.016 | 2.193 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x8x8` | 5.355 ± 0.032 | - | 5.278 ± 0.012 | - | 5.968 ± 0.022 | 7.493 ± 0.076 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x128x128` | 1.503 ± 0.017 | - | 1.505 ± 0.014 | - | 1.326 ± 0.033 | 2.064 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x32x32` | 0.072 ± 0.003 | - | 0.071 ± 0.001 | - | 0.079 ± 0.006 | 0.138 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x8x8` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | - | 0.023 ± 0.001 | 0.075 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.001 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.013 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x8x8` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | - | 0.029 ± 0.000 | 0.076 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x128x128` | 12.057 ± 0.265 | - | 12.195 ± 0.100 | - | 10.439 ± 0.073 | 16.024 ± 0.156 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x32x32` | 0.563 ± 0.008 | - | 0.560 ± 0.022 | - | 0.588 ± 0.010 | 0.749 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x4x4` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.021 ± 0.002 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x8x8` | 0.044 ± 0.000 | - | 0.044 ± 0.001 | - | 0.052 ± 0.001 | 0.097 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.207 ± 0.007 | - | 0.210 ± 0.003 | - | 0.560 ± 0.185 | 0.664 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.671 ± 0.006 | - | 0.677 ± 0.029 | - | 1.897 ± 0.011 | 2.520 ± 0.167 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 2.041 ± 0.014 | - | 2.041 ± 0.008 | - | 6.981 ± 0.009 | 5.591 ± 0.590 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 1.512 ± 0.041 | - | 1.523 ± 0.048 | - | 1.171 ± 0.020 | 3.232 ± 0.069 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.074 ± 0.002 | - | 0.087 ± 0.001 | - | 0.102 ± 0.006 | 0.139 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.011 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.018 ± 0.000 | - | 0.024 ± 0.004 | - | 0.023 ± 0.000 | 0.059 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.006 ± 0.002 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.023 ± 0.000 | - | 0.031 ± 0.000 | - | 0.029 ± 0.000 | 0.060 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 5.198 ± 0.022 | - | 5.178 ± 0.019 | - | 9.119 ± 0.045 | 26.979 ± 8.664 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.005 ± 0.002 | - | 0.008 ± 0.000 | - | 0.014 ± 0.002 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.225 ± 0.008 | - | 0.230 ± 0.007 | - | 0.763 ± 0.011 | 0.788 ± 0.054 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | 0.020 ± 0.000 | - | 0.020 ± 0.001 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.044 ± 0.004 | - | 0.053 ± 0.000 | - | 0.052 ± 0.001 | 0.090 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x2x2` | 0.361 ± 0.009 | - | 0.369 ± 0.028 | - | 0.385 ± 0.012 | 0.341 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x4x4` | 1.458 ± 0.020 | - | 1.475 ± 0.020 | - | 1.501 ± 0.008 | 1.567 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x8x8` | 4.600 ± 0.036 | - | 4.600 ± 0.021 | - | 4.408 ± 0.042 | 5.236 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x128x128` | 1.126 ± 0.012 | - | 1.159 ± 0.146 | - | 0.746 ± 0.019 | 1.056 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x32x32` | 0.061 ± 0.001 | - | 0.062 ± 0.001 | - | 0.052 ± 0.001 | 0.112 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.001 | - | 0.010 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x8x8` | 0.015 ± 0.001 | - | 0.016 ± 0.001 | - | 0.018 ± 0.000 | 0.029 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x8x8` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.023 ± 0.000 | 0.033 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x128x128` | 8.988 ± 0.027 | - | 8.989 ± 0.034 | - | 5.903 ± 0.043 | 8.157 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x32x32` | 0.481 ± 0.009 | - | 0.497 ± 0.019 | - | 0.368 ± 0.012 | 0.574 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.017 ± 0.000 | 0.022 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x8x8` | 0.037 ± 0.001 | - | 0.039 ± 0.000 | - | 0.039 ± 0.001 | 0.091 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.362 ± 0.006 | - | 0.535 ± 0.010 | - | 0.520 ± 0.142 | 0.367 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 0.599 ± 0.012 | - | 0.601 ± 0.012 | - | 1.502 ± 0.008 | 1.099 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 1.772 ± 0.003 | - | 1.777 ± 0.013 | - | 5.355 ± 0.007 | 3.485 ± 0.465 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 1.174 ± 0.011 | - | 1.150 ± 0.169 | - | 0.770 ± 0.020 | 1.445 ± 0.588 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.064 ± 0.002 | - | 0.074 ± 0.008 | - | 0.069 ± 0.007 | 0.091 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.008 ± 0.001 | - | 0.010 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.006 ± 0.001 | - | 0.012 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.016 ± 0.001 | - | 0.024 ± 0.000 | - | 0.018 ± 0.000 | 0.028 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.011 ± 0.000 | - | 0.011 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.020 ± 0.002 | - | 0.025 ± 0.000 | - | 0.022 ± 0.000 | 0.031 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 3.679 ± 0.018 | - | 3.596 ± 0.027 | - | 6.071 ± 0.052 | 11.721 ± 1.991 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.199 ± 0.012 | - | 0.201 ± 0.008 | - | 0.492 ± 0.012 | 0.347 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.013 ± 0.000 | - | 0.018 ± 0.003 | - | 0.017 ± 0.003 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.038 ± 0.000 | - | 0.052 ± 0.002 | - | 0.039 ± 0.000 | 0.066 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x2x2` | 0.284 ± 0.005 | - | 0.284 ± 0.006 | - | 0.174 ± 0.010 | 0.353 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x4x4` | 1.019 ± 0.008 | - | 1.032 ± 0.013 | - | 0.809 ± 0.001 | 1.593 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x8x8` | 2.965 ± 0.006 | - | 2.990 ± 0.033 | - | 2.467 ± 0.011 | 5.341 ± 0.073 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x128x128` | 0.452 ± 0.008 | - | 0.450 ± 0.006 | - | 0.382 ± 0.008 | 1.055 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x32x32` | 0.034 ± 0.000 | - | 0.035 ± 0.000 | - | 0.031 ± 0.001 | 0.152 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.014 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.003 | - | 0.016 ± 0.000 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x128x128` | 3.586 ± 0.023 | - | 3.582 ± 0.028 | - | 3.050 ± 0.007 | 7.896 ± 0.064 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x32x32` | 0.251 ± 0.002 | - | 0.259 ± 0.007 | - | 0.198 ± 0.010 | 0.595 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x8x8` | 0.024 ± 0.000 | - | 0.025 ± 0.000 | - | 0.025 ± 0.000 | 0.097 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.283 ± 0.005 | - | 0.422 ± 0.011 | - | 0.251 ± 0.005 | 0.318 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 0.426 ± 0.011 | - | 0.430 ± 0.006 | - | 0.815 ± 0.006 | 1.452 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 1.117 ± 0.011 | - | 1.131 ± 0.015 | - | 2.735 ± 0.004 | 3.359 ± 0.063 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.454 ± 0.007 | - | 0.550 ± 0.009 | - | 0.533 ± 0.011 | 1.363 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.002 | - | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.034 ± 0.000 | - | 0.043 ± 0.003 | - | 0.036 ± 0.001 | 0.091 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.024 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.013 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.013 ± 0.000 | - | 0.017 ± 0.000 | - | 0.016 ± 0.000 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.317 ± 0.007 | - | 1.321 ± 0.109 | - | 4.190 ± 0.027 | 11.990 ± 1.009 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.103 ± 0.001 | - | 0.105 ± 0.003 | - | 0.220 ± 0.023 | 0.347 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.009 ± 0.000 | - | 0.013 ± 0.000 | - | 0.016 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.024 ± 0.000 | - | 0.031 ± 0.000 | - | 0.025 ± 0.000 | 0.077 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x2x2` | 0.102 ± 0.001 | - | 0.104 ± 0.001 | - | 0.150 ± 0.002 | 0.108 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x4x4` | 0.205 ± 0.015 | - | 0.200 ± 0.019 | - | 0.190 ± 0.002 | 0.168 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x8x8` | 0.516 ± 0.015 | - | 0.523 ± 0.017 | - | 0.613 ± 0.020 | 0.490 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x128x128` | 0.107 ± 0.002 | - | 0.105 ± 0.007 | - | 0.109 ± 0.001 | 0.169 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x32x32` | 0.009 ± 0.000 | - | 0.010 ± 0.001 | - | 0.015 ± 0.001 | 0.042 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x64x24` | 0.009 ± 0.001 | - | 0.010 ± 0.001 | - | 0.016 ± 0.001 | 0.042 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.001 | 0.034 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.035 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x128x128` | 0.804 ± 0.022 | - | 0.837 ± 0.013 | - | 0.962 ± 0.015 | 1.063 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x32x32` | 0.047 ± 0.001 | - | 0.046 ± 0.000 | - | 0.058 ± 0.000 | 0.088 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.038 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.013 ± 0.000 | 0.039 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.103 ± 0.001 | - | 0.146 ± 0.002 | - | 0.129 ± 0.007 | 0.109 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.203 ± 0.007 | - | 0.273 ± 0.009 | - | 0.163 ± 0.016 | 0.169 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.261 ± 0.009 | - | 0.248 ± 0.004 | - | 0.351 ± 0.020 | 0.685 ± 0.063 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.173 ± 0.003 | - | 0.176 ± 0.002 | - | 0.119 ± 0.002 | 0.157 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.014 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.009 ± 0.000 | - | 0.017 ± 0.001 | - | 0.022 ± 0.001 | 0.041 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.015 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.011 ± 0.002 | - | 0.017 ± 0.001 | - | 0.023 ± 0.001 | 0.044 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.004 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.002 | - | 0.006 ± 0.000 | - | 0.016 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.005 ± 0.002 | - | 0.007 ± 0.000 | - | 0.016 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.018 ± 0.001 | 0.022 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.016 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.005 ± 0.002 | - | 0.007 ± 0.000 | - | 0.019 ± 0.000 | 0.028 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.352 ± 0.009 | - | 0.359 ± 0.014 | - | 0.476 ± 0.021 | 0.881 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.002 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.034 ± 0.005 | - | 0.042 ± 0.002 | - | 0.054 ± 0.001 | 0.129 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.002 | - | 0.018 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.007 ± 0.000 | - | 0.012 ± 0.000 | - | 0.023 ± 0.002 | 0.041 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x2x2` | 0.211 ± 0.006 | - | 0.214 ± 0.008 | - | 0.171 ± 0.005 | 0.245 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x4x4` | 0.500 ± 0.005 | - | 0.503 ± 0.004 | - | 0.561 ± 0.008 | 0.627 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x8x8` | 1.295 ± 0.019 | - | 1.294 ± 0.005 | - | 1.331 ± 0.022 | 1.665 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x128x128` | 0.245 ± 0.008 | - | 0.251 ± 0.006 | - | 0.295 ± 0.010 | 0.505 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x32x32` | 0.017 ± 0.003 | - | 0.018 ± 0.001 | - | 0.013 ± 0.000 | 0.073 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x64x24` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.014 ± 0.001 | 0.057 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x128x128` | 2.004 ± 0.050 | - | 2.015 ± 0.074 | - | 2.407 ± 0.024 | 3.805 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x32x32` | 0.107 ± 0.005 | - | 0.110 ± 0.003 | - | 0.076 ± 0.002 | 0.175 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.210 ± 0.013 | - | 0.306 ± 0.007 | - | 0.232 ± 0.006 | 0.249 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.228 ± 0.002 | - | 0.230 ± 0.008 | - | 0.730 ± 0.040 | 0.611 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.560 ± 0.011 | - | 0.562 ± 0.008 | - | 1.587 ± 0.006 | 1.122 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.263 ± 0.020 | - | 0.311 ± 0.007 | - | 0.281 ± 0.017 | 1.130 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.016 ± 0.001 | - | 0.023 ± 0.004 | - | 0.021 ± 0.001 | 0.040 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.015 ± 0.000 | - | 0.025 ± 0.000 | - | 0.023 ± 0.001 | 0.037 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.002 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.004 ± 0.001 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.006 ± 0.001 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.005 ± 0.002 | - | 0.006 ± 0.001 | - | 0.010 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | - | 0.015 ± 0.002 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 0.946 ± 0.006 | - | 0.940 ± 0.024 | - | 2.133 ± 0.031 | 10.011 ± 0.806 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.001 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.067 ± 0.001 | - | 0.066 ± 0.005 | - | 0.110 ± 0.002 | 0.166 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.012 ± 0.000 | - | 0.017 ± 0.000 | - | 0.021 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.126 ± 0.008 | - | 0.103 ± 0.004 | - | 0.066 ± 0.002 | 0.216 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.192 ± 0.006 | - | 0.167 ± 0.002 | - | 0.087 ± 0.001 | 0.292 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.534 ± 0.090 | - | 0.488 ± 0.017 | - | 0.582 ± 0.013 | 0.614 ± 0.073 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x128x128,rhs=1` | 0.057 ± 0.006 | - | 0.058 ± 0.004 | - | 0.083 ± 0.002 | 0.131 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x2x2,rhs=1` | 0.003 ± 0.001 | - | 0.003 ± 0.000 | - | 0.011 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x32x32,rhs=1` | 0.006 ± 0.002 | - | 0.008 ± 0.000 | - | 0.017 ± 0.001 | 0.042 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x128x128,rhs=1` | 0.430 ± 0.023 | - | 0.467 ± 0.009 | - | 0.625 ± 0.015 | 0.838 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x32x32,rhs=1` | 0.034 ± 0.001 | - | 0.036 ± 0.001 | - | 0.054 ± 0.001 | 0.088 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.016 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.127 ± 0.002 | - | 0.160 ± 0.004 | - | 0.102 ± 0.002 | 0.211 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.116 ± 0.002 | - | 0.127 ± 0.002 | - | 0.156 ± 0.008 | 0.308 ± 0.168 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.260 ± 0.008 | - | 0.262 ± 0.015 | - | 0.417 ± 0.013 | 0.805 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.117 ± 0.003 | - | 0.107 ± 0.006 | - | 0.093 ± 0.003 | 0.119 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.004 ± 0.001 | - | 0.006 ± 0.001 | - | 0.016 ± 0.001 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.006 ± 0.000 | - | 0.010 ± 0.001 | - | 0.023 ± 0.001 | 0.031 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.018 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.019 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.020 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.228 ± 0.003 | - | 0.275 ± 0.009 | - | 0.344 ± 0.013 | 0.699 ± 0.141 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.019 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.026 ± 0.001 | - | 0.040 ± 0.003 | - | 0.048 ± 0.007 | 0.108 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.019 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.024 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x2x2` | 0.857 ± 0.018 | - | 0.855 ± 0.003 | - | 1.147 ± 0.012 | 1.540 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x4x4` | 2.982 ± 0.017 | - | 2.983 ± 0.013 | - | 4.211 ± 0.009 | 4.137 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x8x8` | 9.368 ± 0.027 | - | 9.391 ± 0.091 | - | 13.556 ± 0.055 | 11.950 ± 0.101 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x128x128` | 2.732 ± 0.014 | - | 2.731 ± 0.014 | - | 2.292 ± 0.015 | 3.056 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x32x32` | 0.138 ± 0.011 | - | 0.133 ± 0.002 | - | 0.146 ± 0.012 | 0.196 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x4x4` | 0.006 ± 0.001 | - | 0.007 ± 0.001 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x64x24` | 0.097 ± 0.001 | - | 0.100 ± 0.002 | - | 0.120 ± 0.005 | 0.180 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.020 ± 0.001 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x4x4` | 0.012 ± 0.000 | - | 0.012 ± 0.000 | - | 0.019 ± 0.001 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x8x8` | 0.030 ± 0.000 | - | 0.030 ± 0.001 | - | 0.046 ± 0.001 | 0.050 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x4x4` | 0.015 ± 0.000 | - | 0.015 ± 0.001 | - | 0.023 ± 0.000 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x8x8` | 0.037 ± 0.000 | - | 0.038 ± 0.000 | - | 0.059 ± 0.002 | 0.058 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x128x128` | 21.689 ± 0.084 | - | 21.627 ± 0.162 | - | 18.040 ± 0.040 | 23.862 ± 0.103 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x2x2` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.016 ± 0.000 | 0.027 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x32x32` | 1.019 ± 0.022 | - | 1.033 ± 0.015 | - | 1.089 ± 0.021 | 1.181 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x4x4` | 0.025 ± 0.001 | - | 0.026 ± 0.000 | - | 0.040 ± 0.001 | 0.044 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x8x8` | 0.073 ± 0.000 | - | 0.075 ± 0.002 | - | 0.111 ± 0.002 | 0.132 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 0.383 ± 0.014 | - | 0.396 ± 0.008 | - | 1.120 ± 0.009 | 1.536 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 1.127 ± 0.003 | - | 1.133 ± 0.002 | - | 4.204 ± 0.042 | 2.310 ± 0.348 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 3.331 ± 0.013 | - | 3.330 ± 0.014 | - | 14.520 ± 0.807 | 5.103 ± 1.164 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 2.761 ± 0.016 | - | 2.742 ± 0.035 | - | 2.721 ± 0.030 | 5.989 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.134 ± 0.003 | - | 0.153 ± 0.003 | - | 0.144 ± 0.005 | 0.169 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.099 ± 0.001 | - | 0.116 ± 0.002 | - | 0.152 ± 0.002 | 0.158 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.020 ± 0.002 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.014 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.011 ± 0.000 | - | 0.015 ± 0.000 | - | 0.019 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.029 ± 0.000 | - | 0.036 ± 0.002 | - | 0.046 ± 0.001 | 0.063 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.016 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.014 ± 0.000 | - | 0.023 ± 0.000 | - | 0.023 ± 0.000 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.038 ± 0.001 | - | 0.046 ± 0.004 | - | 0.059 ± 0.002 | 0.068 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 9.921 ± 0.034 | - | 9.933 ± 0.034 | - | 21.328 ± 0.163 | 65.928 ± 43.836 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.009 ± 0.000 | - | 0.014 ± 0.002 | - | 0.022 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.389 ± 0.008 | - | 0.394 ± 0.007 | - | 1.089 ± 0.062 | 0.554 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.030 ± 0.002 | - | 0.037 ± 0.002 | - | 0.039 ± 0.001 | 0.048 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.073 ± 0.000 | - | 0.088 ± 0.001 | - | 0.110 ± 0.002 | 0.139 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x2x2` | 0.679 ± 0.005 | - | 0.681 ± 0.010 | - | 0.893 ± 0.004 | 0.986 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x4x4` | 2.406 ± 0.056 | - | 2.374 ± 0.012 | - | 3.505 ± 0.025 | 3.107 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x8x8` | 7.679 ± 0.036 | - | 7.633 ± 0.083 | - | 10.154 ± 0.192 | 9.603 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x128x128` | 1.519 ± 0.011 | - | 1.558 ± 0.016 | - | 1.413 ± 0.034 | 1.707 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x32x32` | 0.099 ± 0.004 | - | 0.100 ± 0.001 | - | 0.097 ± 0.004 | 0.142 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x64x24` | 0.069 ± 0.002 | - | 0.071 ± 0.003 | - | 0.106 ± 0.061 | 0.125 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.017 ± 0.001 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.017 ± 0.000 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x8x8` | 0.023 ± 0.000 | - | 0.024 ± 0.000 | - | 0.034 ± 0.001 | 0.039 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.020 ± 0.000 | 0.026 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x8x8` | 0.031 ± 0.000 | - | 0.032 ± 0.000 | - | 0.042 ± 0.000 | 0.048 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x128x128` | 12.176 ± 0.118 | - | 12.334 ± 0.013 | - | 11.237 ± 0.066 | 13.567 ± 0.103 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x32x32` | 0.772 ± 0.013 | - | 0.774 ± 0.006 | - | 0.718 ± 0.012 | 0.849 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x4x4` | 0.021 ± 0.000 | - | 0.022 ± 0.000 | - | 0.034 ± 0.002 | 0.036 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x8x8` | 0.060 ± 0.000 | - | 0.061 ± 0.001 | - | 0.080 ± 0.002 | 0.107 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.679 ± 0.012 | - | 0.861 ± 0.243 | - | 0.871 ± 0.008 | 0.970 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 0.927 ± 0.003 | - | 0.933 ± 0.017 | - | 3.468 ± 0.010 | 1.784 ± 0.114 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 2.709 ± 0.074 | - | 2.657 ± 0.064 | - | 11.285 ± 0.028 | 4.948 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 1.556 ± 0.014 | - | 1.538 ± 0.023 | - | 1.561 ± 0.014 | 2.872 ± 0.186 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.101 ± 0.001 | - | 0.114 ± 0.004 | - | 0.099 ± 0.009 | 0.130 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.072 ± 0.017 | - | 0.083 ± 0.002 | - | 0.086 ± 0.005 | 0.128 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.011 ± 0.000 | - | 0.014 ± 0.001 | - | 0.016 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.001 | - | 0.013 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.010 ± 0.000 | - | 0.016 ± 0.001 | - | 0.017 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.024 ± 0.000 | - | 0.030 ± 0.002 | - | 0.033 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.015 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.012 ± 0.000 | - | 0.020 ± 0.000 | - | 0.020 ± 0.001 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.031 ± 0.000 | - | 0.039 ± 0.000 | - | 0.043 ± 0.001 | 0.052 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 5.351 ± 0.020 | - | 5.354 ± 0.161 | - | 12.253 ± 0.046 | 21.941 ± 10.708 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | - | 0.020 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.274 ± 0.007 | - | 0.278 ± 0.009 | - | 0.721 ± 0.082 | 0.415 ± 0.087 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.021 ± 0.000 | - | 0.028 ± 0.000 | - | 0.033 ± 0.005 | 0.037 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.060 ± 0.000 | - | 0.077 ± 0.011 | - | 0.081 ± 0.002 | 0.097 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x2x2` | 0.390 ± 0.010 | - | unsupported | - | 0.254 ± 0.012 | 0.575 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x4x4` | 1.579 ± 0.014 | - | unsupported | - | 1.446 ± 0.010 | 1.953 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x8x8` | 4.581 ± 0.030 | - | unsupported | - | 3.733 ± 0.031 | 4.971 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x128x128` | 0.947 ± 0.007 | - | unsupported | - | 0.772 ± 0.014 | 0.918 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x32x32` | 0.045 ± 0.001 | - | unsupported | - | 0.038 ± 0.001 | 0.052 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x64x24` | 0.033 ± 0.000 | - | unsupported | - | 0.030 ± 0.001 | 0.045 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | unsupported | - | 0.017 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x8x8` | 0.019 ± 0.000 | - | unsupported | - | 0.021 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x128x128` | 7.532 ± 0.040 | - | unsupported | - | 6.114 ± 0.022 | 7.465 ± 0.757 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x32x32` | 0.337 ± 0.008 | - | unsupported | - | 0.264 ± 0.008 | 0.369 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x4x4` | 0.013 ± 0.000 | - | unsupported | - | 0.017 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x8x8` | 0.038 ± 0.002 | - | unsupported | - | 0.034 ± 0.000 | 0.046 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.391 ± 0.008 | - | unsupported | - | 0.379 ± 0.009 | 0.559 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 0.618 ± 0.005 | - | unsupported | - | 1.437 ± 0.007 | 1.164 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.639 ± 0.032 | - | unsupported | - | 5.066 ± 0.020 | 2.617 ± 1.215 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 1.012 ± 0.066 | - | unsupported | - | 0.886 ± 0.004 | 1.535 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.051 ± 0.002 | - | unsupported | - | 0.038 ± 0.001 | 0.052 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.039 ± 0.002 | - | unsupported | - | 0.038 ± 0.000 | 0.064 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.010 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | unsupported | - | 0.017 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.010 ± 0.004 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.023 ± 0.000 | - | unsupported | - | 0.021 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 2.488 ± 0.013 | - | unsupported | - | 6.898 ± 0.007 | 13.993 ± 1.405 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.011 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.128 ± 0.004 | - | unsupported | - | 0.272 ± 0.008 | 0.224 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.014 ± 0.000 | - | unsupported | - | 0.017 ± 0.000 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.044 ± 0.002 | - | unsupported | - | 0.034 ± 0.001 | 0.046 ± 0.000 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x16x16,rhs=1` | 1.076 ± 0.042 | - | unsupported | - | 1.259 ± 0.011 | 2.908 ± 0.132 | 2.139 ± 0.085 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.080 ± 0.001 | - | unsupported | - | 0.041 ± 0.001 | 0.094 ± 0.012 | 0.078 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.136 ± 0.004 | - | unsupported | - | 0.053 ± 0.001 | 0.147 ± 0.004 | 0.127 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.332 ± 0.010 | - | unsupported | - | 0.356 ± 0.010 | 0.369 ± 0.011 | 0.549 ± 0.012 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.568 ± 0.009 | - | unsupported | - | 0.480 ± 0.018 | 1.098 ± 0.170 | 2.105 ± 0.709 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.113 ± 0.002 | - | unsupported | - | 0.046 ± 0.001 | 0.093 ± 0.011 | 0.080 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.180 ± 0.003 | - | unsupported | - | 0.064 ± 0.003 | 0.136 ± 0.006 | 0.137 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.187 ± 0.005 | - | unsupported | - | 0.146 ± 0.003 | 0.544 ± 0.021 | 0.589 ± 0.036 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.467 ± 0.013 | - | unsupported | - | 0.461 ± 0.004 | 0.780 ± 0.007 | 0.265 ± 0.014 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.038 ± 0.001 | - | unsupported | - | 0.028 ± 0.001 | 0.154 ± 0.002 | 0.046 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.048 ± 0.000 | - | unsupported | - | 0.036 ± 0.001 | 0.187 ± 0.011 | 0.069 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.164 ± 0.003 | - | unsupported | - | 0.223 ± 0.006 | 0.302 ± 0.012 | 0.118 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.255 ± 0.006 | - | unsupported | - | 0.532 ± 0.027 | 1.028 ± 0.066 | 0.268 ± 0.021 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.051 ± 0.001 | - | unsupported | - | 0.044 ± 0.002 | 0.145 ± 0.002 | 0.053 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.066 ± 0.001 | - | unsupported | - | 0.061 ± 0.000 | 0.195 ± 0.011 | 0.075 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.107 ± 0.001 | - | unsupported | - | 0.266 ± 0.007 | 0.307 ± 0.010 | 0.126 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.260 ± 0.017 | - | 0.250 ± 0.012 | - | 0.237 ± 0.014 | 0.385 ± 0.020 | 0.161 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.028 ± 0.000 | - | 0.029 ± 0.000 | - | 0.060 ± 0.001 | 0.065 ± 0.001 | 0.042 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.035 ± 0.001 | - | 0.036 ± 0.000 | - | 0.070 ± 0.001 | 0.078 ± 0.010 | 0.059 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.096 ± 0.006 | - | 0.093 ± 0.001 | - | 0.119 ± 0.003 | 0.134 ± 0.005 | 0.093 ± 0.008 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.101 ± 0.003 | - | 0.103 ± 0.003 | - | 0.265 ± 0.008 | 0.556 ± 0.127 | 0.157 ± 0.010 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.038 ± 0.002 | - | 0.041 ± 0.001 | - | 0.076 ± 0.001 | 0.076 ± 0.006 | 0.038 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.035 ± 0.000 | - | 0.052 ± 0.000 | - | 0.094 ± 0.002 | 0.080 ± 0.001 | 0.055 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.055 ± 0.006 | - | 0.052 ± 0.005 | - | 0.150 ± 0.009 | 0.163 ± 0.024 | 0.088 ± 0.001 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 1 | `1536x1536` | 18.075 ± 0.044 | - | 18.597 ± 0.048 | - | 32.168 ± 0.068 | 42.149 ± 0.155 | 35.781 ± 11.847 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 11.935 ± 0.051 | - | 11.892 ± 0.066 | - | 14.896 ± 0.106 | 39.990 ± 11.736 | 30.318 ± 8.519 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 1 | `1024x1024` | 14.062 ± 0.045 | - | 10.755 ± 0.026 | - | 11.589 ± 0.072 | 14.683 ± 0.140 | 13.802 ± 5.497 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 10.577 ± 0.218 | - | 6.989 ± 0.037 | - | 5.539 ± 0.095 | 10.942 ± 0.834 | 8.813 ± 0.897 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 1 | `160x160` | 5.177 ± 0.015 | - | 5.189 ± 0.028 | - | 4.879 ± 0.111 | 5.731 ± 0.015 | 5.627 ± 0.094 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 8.142 ± 1.231 | - | 8.054 ± 0.015 | - | 7.028 ± 0.084 | 9.424 ± 0.106 | 9.272 ± 0.052 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 1 | `192x192` | 6.498 ± 0.032 | - | 6.504 ± 0.039 | - | 6.123 ± 0.009 | 7.119 ± 0.030 | 6.823 ± 0.052 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 9.696 ± 0.270 | - | 9.742 ± 0.030 | - | 7.967 ± 0.040 | 11.627 ± 0.473 | 11.415 ± 0.009 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 1 | `512x512` | 9.238 ± 0.075 | - | 9.411 ± 0.087 | - | 10.151 ± 0.023 | 22.698 ± 0.067 | 9.519 ± 0.132 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 9.668 ± 0.085 | - | 9.550 ± 0.050 | - | 9.927 ± 0.074 | 21.992 ± 3.747 | 9.461 ± 0.485 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `256x128` | 0.179 ± 0.010 | 0.175 ± 0.005 | unsupported | - | 0.236 ± 0.005 | 0.605 ± 0.034 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `768x384` | 3.143 ± 0.033 | 3.198 ± 0.021 | unsupported | - | 4.212 ± 0.081 | 6.356 ± 0.176 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.233 ± 0.001 | 0.236 ± 0.003 | unsupported | - | 0.190 ± 0.001 | 1.534 ± 0.369 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 2.780 ± 0.263 | 2.785 ± 0.054 | unsupported | - | 2.636 ± 0.006 | 9.368 ± 0.240 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 1 | `768x768` | 17.204 ± 0.155 | - | 16.847 ± 0.048 | - | 15.596 ± 0.029 | 30.843 ± 0.154 | 19.470 ± 0.369 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 13.010 ± 0.062 | - | 12.121 ± 0.068 | - | 8.185 ± 0.059 | 17.994 ± 0.267 | 12.414 ± 0.698 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 1 | `768x384,rhs=16` | - | 8.991 ± 0.025 | 8.813 ± 0.066 | - | 4.200 ± 0.038 | 35.473 ± 0.294 | 4.493 ± 0.017 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 5.984 ± 0.038 | 5.831 ± 0.023 | - | 2.854 ± 0.020 | 41.909 ± 0.930 | 4.610 ± 0.863 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 1 | `1024x1024` | 14.306 ± 0.295 | - | 14.030 ± 0.155 | - | 17.709 ± 0.050 | 23.484 ± 0.115 | 27.828 ± 19.181 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 10.535 ± 0.283 | - | 10.380 ± 0.077 | - | 9.490 ± 0.110 | 18.153 ± 0.213 | 22.975 ± 11.726 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 1 | `2048x2048` | 1.038 ± 0.003 | - | 1.066 ± 0.002 | - | 1.044 ± 0.023 | 13.374 ± 0.676 | 1.524 ± 0.014 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.506 ± 0.015 | - | 0.559 ± 0.015 | - | 1.041 ± 0.045 | 10.480 ± 0.622 | 1.599 ± 0.014 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 1 | `512x256` | 9.400 ± 0.055 | - | 9.406 ± 0.034 | - | 16.204 ± 0.031 | 11.744 ± 0.062 | 13.048 ± 0.277 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 10.164 ± 0.048 | - | 10.147 ± 0.077 | - | 44.221 ± 0.953 | 16.544 ± 0.726 | 15.950 ± 1.981 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 1 | `512x256` | 9.391 ± 0.021 | - | 9.402 ± 0.067 | - | 16.192 ± 0.025 | 11.778 ± 0.064 | 13.058 ± 0.218 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 10.148 ± 0.020 | - | 10.129 ± 0.080 | - | 44.193 ± 0.079 | 16.168 ± 2.161 | 15.855 ± 1.037 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `256x128` | 0.703 ± 0.013 | 0.724 ± 0.029 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `768x384` | 16.134 ± 0.628 | 15.658 ± 0.069 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.834 ± 0.044 | 0.843 ± 0.014 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 9.973 ± 0.612 | 10.084 ± 1.046 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `256x128` | 0.716 ± 0.016 | 0.724 ± 0.014 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `768x384` | 16.053 ± 0.046 | 16.088 ± 0.103 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.845 ± 0.045 | 0.808 ± 0.012 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 10.110 ± 0.339 | 9.676 ± 0.457 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 1 | `1024x1024` | 14.076 ± 0.166 | - | 10.578 ± 0.031 | - | 11.617 ± 0.023 | 14.665 ± 0.168 | 13.973 ± 0.656 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 10.524 ± 0.085 | - | 6.977 ± 0.040 | - | 5.549 ± 0.121 | 10.069 ± 0.228 | 8.720 ± 0.738 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 1 | `768x384` | - | 30.059 ± 0.112 | 29.991 ± 0.221 | - | 69.203 ± 0.161 | 38.061 ± 0.066 | 42.650 ± 7.956 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 22.134 ± 0.262 | 22.134 ± 0.176 | - | 163.165 ± 1.996 | 45.329 ± 0.709 | 50.311 ± 7.115 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 1 | `4096x4096,rhs=64` | 17.314 ± 0.394 | - | 17.421 ± 0.150 | - | 13.398 ± 0.045 | 114.771 ± 6.913 | 17.596 ± 0.302 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 11.426 ± 0.083 | - | 11.583 ± 0.130 | - | 7.169 ± 0.124 | 127.572 ± 22.133 | 12.448 ± 0.423 | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `1024x64` | 0.068 ± 0.001 | 0.068 ± 0.001 | 0.068 ± 0.001 | 1 | 0.068 ± 0.018 | 0.025 ± 0.011 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `4096x256` | 1.082 ± 0.015 | 1.130 ± 0.009 | 1.091 ± 0.027 | 1 | 0.529 ± 0.013 | 0.871 ± 0.305 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.038 ± 0.000 | 0.039 ± 0.022 | 0.040 ± 0.000 | 1 | 0.043 ± 0.055 | 0.101 ± 0.005 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.513 ± 0.004 | 0.512 ± 0.001 | 0.524 ± 0.004 | 1 | 0.268 ± 0.002 | 0.362 ± 0.296 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `1024x64` | 0.033 ± 0.000 | 0.032 ± 0.001 | 0.035 ± 0.002 | 1 | 0.058 ± 0.022 | 0.180 ± 0.020 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `4096x256` | 0.517 ± 0.024 | 0.561 ± 0.010 | 0.542 ± 0.004 | 1 | 0.928 ± 0.135 | 1.954 ± 0.083 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.021 ± 0.000 | 0.021 ± 0.000 | 0.024 ± 0.010 | 1 | 0.063 ± 0.003 | 0.125 ± 0.006 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.271 ± 0.002 | 0.271 ± 0.002 | 0.279 ± 0.003 | 1 | 0.468 ± 0.019 | 0.917 ± 0.021 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `1024x64` | 0.112 ± 0.001 | 0.112 ± 0.001 | 0.113 ± 0.002 | 1 | 0.147 ± 0.001 | 0.130 ± 0.013 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `4096x256` | 1.701 ± 0.003 | 1.944 ± 0.121 | 1.749 ± 0.026 | 1 | 2.504 ± 0.119 | 1.368 ± 0.141 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.050 ± 0.000 | 0.051 ± 0.001 | 0.052 ± 0.001 | 1 | 0.071 ± 0.001 | 0.107 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 0.776 ± 0.005 | 0.743 ± 0.095 | 0.784 ± 0.009 | 1 | 1.044 ± 0.022 | 0.827 ± 0.031 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.106 ± 0.006 | 0.112 ± 0.011 | 0.119 ± 0.001 | 11 | 0.111 ± 0.001 | 0.154 ± 0.003 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.875 ± 0.247 | 0.843 ± 0.220 | 0.840 ± 0.048 | 11 | 0.734 ± 0.006 | 2.002 ± 0.061 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.080 ± 0.006 | 0.084 ± 0.005 | 0.085 ± 0.006 | 11 | 0.054 ± 0.001 | 0.152 ± 0.008 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.603 ± 0.071 | 0.620 ± 0.086 | 0.602 ± 0.078 | 11 | 0.704 ± 0.011 | 1.317 ± 0.069 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.047 ± 0.006 | 0.047 ± 0.002 | 0.049 ± 0.001 | 11 | 0.151 ± 0.003 | 0.137 ± 0.000 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.886 ± 0.234 | 0.919 ± 0.247 | 0.895 ± 0.049 | 11 | 1.556 ± 0.007 | 1.840 ± 0.106 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.089 ± 0.001 | 0.085 ± 0.060 | 0.085 ± 0.005 | 11 | 0.112 ± 0.001 | 0.125 ± 0.009 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.605 ± 0.055 | 0.584 ± 0.065 | 0.583 ± 0.042 | 11 | 1.839 ± 0.036 | 1.143 ± 0.060 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.161 ± 0.002 | 0.165 ± 0.008 | 0.163 ± 0.000 | 10 | 0.071 ± 0.000 | 0.214 ± 0.024 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 1.424 ± 0.219 | 1.467 ± 0.201 | 1.436 ± 0.027 | 10 | 0.696 ± 0.002 | 3.182 ± 0.112 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.113 ± 0.006 | 0.117 ± 0.006 | 0.114 ± 0.001 | 10 | 0.045 ± 0.003 | 0.207 ± 0.009 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.854 ± 0.020 | 0.866 ± 0.088 | 0.854 ± 0.002 | 10 | 0.317 ± 0.003 | 1.904 ± 0.175 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.067 ± 0.018 | 0.065 ± 0.002 | 0.063 ± 0.002 | 10 | 0.072 ± 0.001 | 0.159 ± 0.002 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.185 ± 0.081 | 1.220 ± 0.233 | 1.209 ± 0.027 | 10 | 0.997 ± 0.008 | 2.175 ± 0.062 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.107 ± 0.003 | 0.109 ± 0.006 | 0.109 ± 0.021 | 10 | 0.092 ± 0.003 | 0.157 ± 0.002 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.712 ± 0.105 | 0.774 ± 0.079 | 0.751 ± 0.025 | 10 | 0.852 ± 0.011 | 1.305 ± 0.023 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.191 ± 0.006 | 0.194 ± 0.009 | 0.194 ± 0.003 | 11 | unsupported | 0.239 ± 0.014 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 1.927 ± 0.075 | 1.933 ± 0.231 | 1.945 ± 0.154 | 11 | unsupported | 4.203 ± 0.104 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.123 ± 0.006 | 0.127 ± 0.006 | 0.126 ± 0.005 | 11 | unsupported | 0.248 ± 0.022 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 1.200 ± 0.013 | 1.202 ± 0.035 | 1.202 ± 0.039 | 11 | unsupported | 2.435 ± 0.053 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.082 ± 0.015 | 0.085 ± 0.003 | 0.086 ± 0.001 | 11 | unsupported | 0.170 ± 0.003 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.516 ± 0.079 | 1.550 ± 0.180 | 1.529 ± 0.073 | 11 | unsupported | 3.188 ± 0.079 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.131 ± 0.006 | 0.132 ± 0.003 | 0.133 ± 0.005 | 11 | unsupported | 0.176 ± 0.012 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.952 ± 0.047 | 0.997 ± 0.124 | 0.997 ± 0.052 | 11 | unsupported | 1.960 ± 0.110 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.012 ± 0.000 | 0.012 ± 0.000 | 0.013 ± 0.001 | 3 | 0.010 ± 0.001 | 0.055 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.135 ± 0.002 | 0.137 ± 0.002 | 0.138 ± 0.001 | 3 | 0.136 ± 0.003 | 0.225 ± 0.004 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.014 ± 0.001 | 0.015 ± 0.002 | 0.014 ± 0.003 | 3 | 0.011 ± 0.001 | 0.030 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.059 ± 0.003 | 0.061 ± 0.002 | 0.061 ± 0.003 | 3 | 0.049 ± 0.003 | 0.175 ± 0.004 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.010 ± 0.001 | 0.011 ± 0.000 | 0.011 ± 0.000 | 3 | 0.008 ± 0.000 | 0.023 ± 0.006 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.145 ± 0.004 | 0.137 ± 0.001 | 0.147 ± 0.001 | 3 | 0.140 ± 0.002 | 0.168 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.013 ± 0.000 | 0.013 ± 0.001 | 0.014 ± 0.001 | 3 | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.076 ± 0.003 | 0.078 ± 0.003 | 0.077 ± 0.002 | 3 | 0.081 ± 0.002 | 0.132 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.064 ± 0.012 | 0.069 ± 0.001 | 0.066 ± 0.015 | 7 | 0.061 ± 0.001 | 0.134 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.457 ± 0.247 | 0.457 ± 0.274 | 0.428 ± 0.065 | 7 | 0.736 ± 0.005 | 1.877 ± 0.009 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.042 ± 0.004 | 0.044 ± 0.005 | 0.045 ± 0.003 | 7 | 0.072 ± 0.002 | 0.137 ± 0.007 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.310 ± 0.052 | 0.319 ± 0.075 | 0.314 ± 0.075 | 7 | 0.369 ± 0.003 | 1.253 ± 0.064 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.027 ± 0.001 | 0.027 ± 0.000 | 0.028 ± 0.000 | 7 | 0.100 ± 0.002 | 0.128 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.471 ± 0.236 | 0.474 ± 0.181 | 0.455 ± 0.039 | 7 | 1.577 ± 0.005 | 1.758 ± 0.038 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.044 ± 0.001 | 0.044 ± 0.002 | 0.042 ± 0.004 | 7 | 0.144 ± 0.005 | 0.115 ± 0.010 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.284 ± 0.067 | 0.294 ± 0.061 | 0.302 ± 0.059 | 7 | 2.007 ± 0.194 | 1.166 ± 0.102 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `1024x64` | 0.025 ± 0.000 | 0.025 ± 0.000 | 0.026 ± 0.001 | 1 | 0.057 ± 0.000 | 0.147 ± 0.015 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `4096x256` | 0.393 ± 0.064 | 0.432 ± 0.033 | 0.417 ± 0.008 | 1 | 1.021 ± 0.046 | 1.407 ± 0.017 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.019 ± 0.009 | 0.018 ± 0.014 | 0.019 ± 0.002 | 1 | 0.054 ± 0.002 | 0.103 ± 0.008 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.207 ± 0.010 | 0.207 ± 0.006 | 0.215 ± 0.004 | 1 | 0.479 ± 0.006 | 0.831 ± 0.031 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `1024x64` | 0.027 ± 0.000 | 0.026 ± 0.000 | 0.028 ± 0.001 | 1 | 0.059 ± 0.000 | 0.141 ± 0.003 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `4096x256` | 0.408 ± 0.037 | 0.458 ± 0.038 | 0.443 ± 0.010 | 1 | 1.039 ± 0.077 | 1.453 ± 0.058 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.018 ± 0.000 | 0.018 ± 0.000 | 0.019 ± 0.004 | 1 | 0.055 ± 0.002 | 0.115 ± 0.015 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.218 ± 0.003 | 0.218 ± 0.004 | 0.227 ± 0.002 | 1 | 0.487 ± 0.018 | 0.829 ± 0.038 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.043 ± 0.003 | 0.043 ± 0.001 | 0.185 ± 0.002 | 9 | 0.080 ± 0.001 | 0.204 ± 0.016 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.621 ± 0.119 | 0.624 ± 0.098 | 1.582 ± 0.027 | 9 | 0.794 ± 0.003 | 2.896 ± 0.125 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.034 ± 0.000 | 0.034 ± 0.009 | 0.111 ± 0.001 | 9 | 0.044 ± 0.002 | 0.219 ± 0.011 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.289 ± 0.041 | 0.290 ± 0.022 | 0.989 ± 0.012 | 9 | 0.289 ± 0.003 | 1.939 ± 0.089 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.067 ± 0.001 | 0.068 ± 0.003 | 0.072 ± 0.003 | 9 | 0.089 ± 0.000 | 0.157 ± 0.014 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.167 ± 0.002 | 1.205 ± 0.032 | 1.193 ± 0.020 | 9 | 1.623 ± 0.008 | 1.950 ± 0.277 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.104 ± 0.004 | 0.101 ± 0.003 | 0.101 ± 0.001 | 9 | 0.091 ± 0.000 | 0.144 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.716 ± 0.013 | 0.749 ± 0.023 | 0.754 ± 0.012 | 9 | 0.487 ± 0.008 | 1.277 ± 0.073 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `1024x64` | 0.080 ± 0.001 | 0.080 ± 0.001 | 0.081 ± 0.001 | 1 | 0.128 ± 0.000 | 0.242 ± 0.010 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `4096x256` | 1.229 ± 0.004 | 1.350 ± 0.027 | 1.276 ± 0.006 | 1 | 2.163 ± 0.204 | 3.090 ± 0.200 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.040 ± 0.000 | 0.040 ± 0.001 | 0.041 ± 0.002 | 1 | 0.096 ± 0.003 | 0.158 ± 0.009 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 0.590 ± 0.001 | 0.574 ± 0.002 | 0.600 ± 0.011 | 1 | 0.909 ± 0.008 | 1.662 ± 0.025 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.640 ± 0.003 | 0.651 ± 0.013 | 0.630 ± 0.007 | 43 | 0.273 ± 0.002 | 0.148 ± 0.007 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 9.829 ± 0.188 | 9.993 ± 0.274 | 10.027 ± 0.066 | 49 | 5.216 ± 0.237 | 1.535 ± 0.052 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.440 ± 0.015 | 0.462 ± 0.014 | 0.437 ± 0.006 | 43 | 0.212 ± 0.005 | 0.127 ± 0.007 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 5.662 ± 0.033 | 5.745 ± 0.517 | 5.704 ± 0.069 | 49 | 2.517 ± 0.028 | 0.867 ± 0.018 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.641 ± 0.004 | 0.650 ± 0.014 | 0.633 ± 0.006 | 43 | 0.313 ± 0.001 | 0.169 ± 0.011 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 10.394 ± 0.215 | 10.618 ± 0.129 | 10.644 ± 0.393 | 49 | 5.348 ± 0.081 | 1.783 ± 0.030 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.464 ± 0.004 | 0.481 ± 0.006 | 0.470 ± 0.045 | 43 | 0.257 ± 0.003 | 0.114 ± 0.003 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 5.988 ± 0.026 | 6.117 ± 0.110 | 6.103 ± 0.025 | 49 | 2.561 ± 0.005 | 1.006 ± 0.018 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 1 | `33554432` | 54.867 ± 0.821 | - | unsupported | - | 52.590 ± 0.303 | - | 53.547 ± 1.474 | 58.774 ± 0.620 |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 24.198 ± 0.429 | - | unsupported | - | 24.362 ± 0.578 | - | 53.782 ± 0.900 | 26.232 ± 2.905 |
| cpu/output_reuse | `conj_into` | - | c64 | 1 | `16777216` | 43.036 ± 0.428 | - | unsupported | - | 38.839 ± 0.922 | - | 38.081 ± 1.487 | 44.172 ± 0.294 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 17.560 ± 0.398 | - | unsupported | - | 16.714 ± 0.466 | - | 38.468 ± 0.266 | 18.662 ± 0.410 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 1 | `33554432` | 18.164 ± 0.771 | - | unsupported | - | 40.401 ± 0.497 | - | 17.880 ± 2.160 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 17.489 ± 0.623 | - | unsupported | - | 17.516 ± 0.467 | - | 22.449 ± 0.246 | - |
| cpu/output_reuse | `div_into` | - | f64 | 1 | `33554432` | 55.748 ± 0.291 | - | unsupported | - | 51.622 ± 0.563 | - | 54.183 ± 0.483 | 58.374 ± 0.331 |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 24.195 ± 0.313 | - | unsupported | - | 23.485 ± 0.425 | - | 53.187 ± 0.666 | 25.518 ± 0.327 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 1 | `1024x1024` | 22.496 ± 0.059 | - | unsupported | - | 20.093 ± 0.009 | - | 21.576 ± 0.031 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 13.031 ± 0.077 | - | unsupported | - | 10.208 ± 0.326 | - | 10.972 ± 0.100 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 1 | `1024x1024` | 22.677 ± 0.048 | - | unsupported | - | 20.097 ± 0.043 | - | 21.280 ± 0.084 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 13.016 ± 0.038 | - | unsupported | - | 10.218 ± 0.017 | - | 10.746 ± 0.040 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 1 | `33554432` | 54.607 ± 0.383 | - | unsupported | - | 51.209 ± 0.764 | - | 53.397 ± 1.195 | 58.260 ± 0.791 |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 23.519 ± 0.405 | - | unsupported | - | 23.025 ± 0.252 | - | 53.477 ± 0.753 | 26.603 ± 1.735 |
| cpu/output_reuse | `neg_into` | - | f64 | 1 | `33554432` | 39.310 ± 0.659 | - | unsupported | - | 38.211 ± 0.582 | - | 38.916 ± 0.753 | 41.286 ± 0.402 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 17.044 ± 0.923 | - | unsupported | - | 16.656 ± 0.283 | - | 39.961 ± 0.442 | 17.890 ± 0.268 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `256x256,rhs=16` | 0.309 ± 0.003 | unsupported | unsupported | - | 0.370 ± 0.004 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `768x768,rhs=16` | 5.132 ± 0.011 | unsupported | unsupported | - | 6.185 ± 0.017 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.412 ± 0.003 | unsupported | unsupported | - | 0.312 ± 0.003 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 3.964 ± 0.066 | unsupported | unsupported | - | 3.167 ± 0.028 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 1 | `33554432` | 55.621 ± 0.732 | - | unsupported | - | 52.609 ± 0.790 | - | 54.269 ± 1.127 | 58.745 ± 0.539 |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 23.248 ± 0.218 | - | unsupported | - | 24.274 ± 5.148 | - | 53.394 ± 0.661 | 25.386 ± 2.608 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 1 | `8192x1 -> 8192x4096` | 90.243 ± 0.764 | - | 0.001 ± 0.000 | - | 88.589 ± 0.372 | 87.815 ± 0.261 | 102.247 ± 2.072 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 38.391 ± 0.792 | - | 0.001 ± 0.000 | - | 30.241 ± 0.217 | 48.033 ± 1.056 | 99.375 ± 1.491 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 1 | `33554432` | 56.613 ± 0.922 | - | 57.131 ± 0.670 | - | 59.841 ± 0.807 | 59.070 ± 1.142 | 62.265 ± 0.492 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 21.835 ± 0.555 | - | 22.577 ± 0.582 | - | 22.671 ± 0.551 | 32.235 ± 0.905 | 63.657 ± 0.685 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 1 | `8192 -> 8192x8192` | 179.357 ± 1.455 | - | 178.905 ± 0.486 | - | 177.729 ± 1.610 | 181.297 ± 1.377 | 195.686 ± 3.722 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 61.487 ± 0.768 | - | 62.550 ± 1.238 | - | 61.737 ± 1.569 | 96.399 ± 2.428 | 195.480 ± 1.249 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 1 | `8388608x2x2 -> 8388608x2` | 47.984 ± 4.980 | - | 46.794 ± 1.591 | - | 66.140 ± 0.256 | 53.795 ± 1.421 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 17.907 ± 0.301 | - | 17.369 ± 0.574 | - | 23.988 ± 0.092 | 29.956 ± 0.406 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 1 | `33554432 -> 8192x4096` | 133.200 ± 0.609 | - | 0.001 ± 0.000 | - | 99.166 ± 0.283 | 108.879 ± 1.224 | 141.302 ± 1.679 | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 35.780 ± 1.050 | - | 0.001 ± 0.000 | - | 35.937 ± 0.494 | 42.153 ± 0.650 | 140.649 ± 0.999 | - |
| cpu/structural_shape | `transpose` | - | f64 | 1 | `4096x4096` | 83.538 ± 2.711 | - | 0.001 ± 0.000 | - | 63.760 ± 1.317 | 72.987 ± 1.714 | 204.267 ± 12.512 | 77.594 ± 1.542 |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 29.990 ± 0.955 | - | 0.001 ± 0.000 | - | 63.526 ± 1.486 | 35.959 ± 1.747 | 204.764 ± 4.467 | 31.634 ± 0.475 |
| cpu/structural_shape | `tril` | - | f64 | 1 | `4096x4096` | 47.611 ± 0.210 | - | 45.917 ± 0.775 | - | 54.287 ± 0.576 | 51.061 ± 0.696 | 65.104 ± 4.124 | - |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 18.673 ± 0.769 | - | 18.142 ± 0.412 | - | 20.216 ± 0.481 | 26.598 ± 1.269 | 61.979 ± 2.974 | - |
| cpu/structural_shape | `triu` | - | f64 | 1 | `4096x4096` | 46.858 ± 0.888 | - | 46.583 ± 1.120 | - | 50.678 ± 0.649 | 50.211 ± 0.391 | 65.203 ± 4.680 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 18.535 ± 0.501 | - | 18.400 ± 0.512 | - | 18.851 ± 0.155 | 27.226 ± 0.703 | 62.556 ± 5.973 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 1 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 4 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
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
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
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
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 6.629628 | 414351.75 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 3.706437 | 231652.31 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 3.748855 | 234303.44 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 5.331696 | 333231.00 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.562264 | 160141.50 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.627141 | 164196.31 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 5.966759 | 372922.44 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 2.664166 | 166510.38 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 2.836574 | 177285.88 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 4.849909 | 303119.31 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.635107 | 164694.19 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.939124 | 183695.25 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 16.721052 | 1045065.75 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 16.721941 | 1045121.31 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 8.372986 | 523311.62 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 8.815887 | 550992.94 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 15.465492 | 966593.25 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 15.476115 | 967257.19 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 8.191637 | 511977.31 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 8.403011 | 525188.19 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 9.681523 | 605095.19 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 3.769515 | 235594.69 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 2.869735 | 179358.44 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 2.807472 | 175467.00 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 101.702641 | 6356415.06 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 67.397694 | 4212355.88 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 50.283664 | 3142729.00 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 51.174121 | 3198382.56 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 24.545126 | 1534070.38 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 3.043536 | 190221.00 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 3.727289 | 232955.56 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 3.779541 | 236221.31 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 149.880529 | 9367533.06 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 42.181538 | 2636346.12 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 44.478725 | 2779920.31 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 44.558368 | 2784898.00 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 11.247934 | 702995.88 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 11.583049 | 723940.56 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 258.137715 | 16133607.19 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 250.529230 | 15658076.88 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 13.348876 | 834304.75 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 13.486419 | 842901.19 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 159.567834 | 9972989.62 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 161.350055 | 10084378.44 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 11.458960 | 716185.00 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 11.589795 | 724362.19 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 256.844164 | 16052760.25 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 257.404021 | 16087751.31 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 13.512120 | 844507.50 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 12.931269 | 808204.31 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 161.755017 | 10109688.56 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 154.815161 | 9675947.56 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.619308 | 25301.69 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.338192 | 67784.25 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.324975 | 67577.73 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.350994 | 67984.28 |
| erf | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.377274 | 68394.91 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 6.968834 | 871104.25 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.235095 | 529386.88 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.657972 | 1082246.50 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.036714 | 1129589.25 |
| erf | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 8.730751 | 1091343.88 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.446030 | 100719.22 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.747950 | 42936.72 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.450490 | 38288.91 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.520416 | 39381.50 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.565018 | 40078.41 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.897481 | 362185.12 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.144177 | 268022.12 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.100673 | 512584.12 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.096599 | 512074.88 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.192251 | 524031.37 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.504460 | 179757.19 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.684741 | 57574.08 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.122851 | 33169.55 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.077183 | 32455.98 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.245900 | 35092.19 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.631098 | 1953887.25 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.421629 | 927703.62 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.138085 | 517260.63 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.487812 | 560976.50 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.336466 | 542058.25 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.980210 | 124690.78 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.056481 | 63382.52 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.345166 | 21018.22 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.369084 | 21391.94 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.512673 | 23635.52 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.339446 | 917430.75 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.746656 | 468332.00 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.170016 | 271252.00 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.168078 | 271009.75 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.230585 | 278823.12 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.341087 | 130329.48 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.400416 | 146881.50 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 7.153731 | 111777.05 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 7.154601 | 111790.64 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 7.230184 | 112971.62 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.947923 | 1368490.38 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 20.033738 | 2504217.25 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.609769 | 1701221.12 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 15.554453 | 1944306.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.989558 | 1748694.75 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.864454 | 107257.09 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.557048 | 71203.88 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.226451 | 50413.30 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.285126 | 51330.09 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.333718 | 52089.34 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.617468 | 827183.50 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.352672 | 1044084.00 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.209433 | 776179.12 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.941663 | 742707.88 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.268388 | 783548.50 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.868254 | 154191.47 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.131781 | 111434.08 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.757301 | 105582.83 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 7.150015 | 111718.98 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 7.612402 | 118943.78 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.016453 | 2002056.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.875188 | 734398.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.997162 | 874645.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.744563 | 843070.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 6.717703 | 839712.88 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.742701 | 152229.70 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.450694 | 53917.09 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.149608 | 80462.62 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.346122 | 83533.16 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.442701 | 85042.20 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.539478 | 1317434.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.635862 | 704482.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.826304 | 603288.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.960178 | 620022.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.815718 | 601964.75 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.774152 | 137096.12 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.692020 | 151437.81 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.994061 | 46782.20 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.015686 | 47120.09 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.120724 | 48761.31 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.720772 | 1840096.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.449841 | 1556230.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.088069 | 886008.62 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.351512 | 918939.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.161287 | 895160.88 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.018143 | 125283.48 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.190732 | 112355.19 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.708034 | 89188.03 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.452056 | 85188.38 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.426225 | 84784.77 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.145625 | 1143203.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 14.711498 | 1838937.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.842602 | 605325.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.668371 | 583546.38 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.667820 | 583477.50 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.691544 | 213930.38 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.538472 | 70913.62 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 10.288118 | 160751.84 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 10.548128 | 164814.50 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 10.449399 | 163271.86 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.457911 | 3182238.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.568441 | 696055.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 11.395842 | 1424480.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 11.735798 | 1466974.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 11.485942 | 1435742.75 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.218426 | 206537.91 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.900137 | 45314.64 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.215749 | 112746.08 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.460089 | 116563.89 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.272421 | 113631.58 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.230664 | 1903833.00 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.536967 | 317120.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.829498 | 853687.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.924809 | 865601.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.828288 | 853536.00 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.155910 | 158686.09 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.611594 | 72056.16 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.256323 | 66505.05 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.151172 | 64862.06 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.009943 | 62655.36 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.402618 | 2175327.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.975326 | 996915.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.476909 | 1184613.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.759985 | 1219998.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.670865 | 1208858.12 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.029687 | 156713.86 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.899166 | 92174.47 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.841765 | 106902.58 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.002404 | 109412.56 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.971291 | 108926.42 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.440601 | 1305075.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.816824 | 852103.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.693193 | 711649.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.195439 | 774429.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.004335 | 750541.88 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.311431 | 239241.11 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.244186 | 191315.41 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.398278 | 193723.09 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 12.413493 | 193960.83 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 33.626560 | 4203320.00 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 15.415633 | 1926954.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 15.467613 | 1933451.62 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 15.557928 | 1944741.00 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.900003 | 248437.55 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.894415 | 123350.23 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 8.139912 | 127186.13 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 8.034581 | 125540.33 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 19.478575 | 2434821.88 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.600670 | 1200083.75 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.616396 | 1202049.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 9.618087 | 1202260.88 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.850769 | 169543.27 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.245691 | 81963.92 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.419226 | 84675.41 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.475590 | 85556.09 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.504113 | 3188014.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 12.128556 | 1516069.50 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 12.396545 | 1549568.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 12.233790 | 1529223.75 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.265560 | 176024.38 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 8.399107 | 131236.05 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 8.471058 | 132360.28 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 8.520537 | 133133.39 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.677657 | 1959707.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.619169 | 952396.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.973916 | 996739.50 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 7.974735 | 996841.88 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 3.546759 | 55418.11 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.628822 | 9825.34 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.758920 | 11858.12 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.792905 | 12389.14 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.812770 | 12699.53 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.797963 | 224745.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.085641 | 135705.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.083930 | 135491.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.095824 | 136978.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 1.106915 | 138364.38 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.911826 | 29872.28 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.693066 | 10829.16 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.869492 | 13585.81 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.949855 | 14841.48 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.905276 | 14144.94 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.397419 | 174677.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.391037 | 48879.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.472387 | 59048.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.488215 | 61026.88 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.490993 | 61374.12 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.473378 | 23021.53 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.533743 | 8339.73 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.662196 | 10346.81 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.672581 | 10509.08 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.720160 | 11252.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.344853 | 168106.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.120816 | 140102.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.158240 | 144780.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.094557 | 136819.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 1.172809 | 146601.12 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 0.815802 | 12746.91 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.599088 | 9360.75 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.807031 | 12609.86 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.844375 | 13193.36 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.879165 | 13736.95 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.058677 | 132334.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.644457 | 80557.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.608080 | 76010.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.620660 | 77582.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.616482 | 77060.25 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.562729 | 133792.64 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.923818 | 61309.66 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.108969 | 64202.64 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.442262 | 69410.34 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.215468 | 65866.69 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.016518 | 1877064.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.889208 | 736151.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.653556 | 456694.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.652767 | 456595.88 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.420053 | 427506.62 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.796433 | 137444.27 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.614839 | 72106.86 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.697391 | 42146.73 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.803922 | 43811.28 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.868064 | 44813.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.020050 | 1252506.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.949020 | 368627.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.479546 | 309943.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.548086 | 318510.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.508931 | 313616.38 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.161633 | 127525.52 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.368392 | 99506.12 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.728625 | 27009.77 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.753788 | 27402.94 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.802362 | 28161.91 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.060934 | 1757616.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.616229 | 1577028.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.770746 | 471343.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.795127 | 474390.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.636404 | 454550.50 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.387700 | 115432.81 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.192336 | 143630.25 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.826079 | 44157.48 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.792110 | 43626.72 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.718058 | 42469.66 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.329307 | 1166163.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 16.052067 | 2006508.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.275581 | 284447.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.348315 | 293539.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.417263 | 302157.88 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.423434 | 147241.16 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.633910 | 56779.84 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.614062 | 25219.72 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.628303 | 25442.23 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.663142 | 25986.59 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.253183 | 1406647.88 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.165308 | 1020663.50 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.140743 | 392592.88 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.459626 | 432453.25 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.339738 | 417467.25 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.596612 | 103072.06 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.455982 | 53999.72 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.222337 | 19099.02 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.130767 | 17668.23 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.191647 | 18619.48 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.648021 | 831002.62 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.834210 | 479276.25 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.655476 | 206934.50 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.659172 | 207396.50 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.722633 | 215329.12 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.014283 | 140848.17 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.798828 | 59356.69 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.706600 | 26665.62 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.661101 | 25954.70 |
| silu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.763588 | 27556.06 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.621678 | 1452709.75 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.311139 | 1038892.38 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.261238 | 407654.75 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.667619 | 458452.38 |
| silu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.543924 | 442990.50 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.330481 | 114538.77 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.495914 | 54623.66 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.126639 | 17603.73 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.143748 | 17871.06 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.226627 | 19166.05 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.628626 | 828578.25 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.892497 | 486562.12 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.740560 | 217570.00 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.746693 | 218336.62 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.812084 | 226510.50 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.056799 | 204012.48 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.102051 | 79719.55 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.747298 | 42926.53 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.745029 | 42891.08 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 11.826266 | 184785.41 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 23.166313 | 2895789.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.355843 | 794480.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.965460 | 620682.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.989492 | 623686.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 12.658021 | 1582252.62 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.012914 | 218951.78 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.799753 | 43746.14 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.164869 | 33826.08 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.183072 | 34110.50 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.105508 | 111023.56 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.513810 | 1939226.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.312067 | 289008.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.313716 | 289214.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.321931 | 290241.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 7.913011 | 989126.38 |
| softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.067347 | 157302.30 |
| softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.668848 | 88575.75 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.259216 | 66550.25 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.378939 | 68420.92 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.603234 | 71925.53 |
| softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.596829 | 1949603.62 |
| softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.983103 | 1622887.88 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.334059 | 1166757.38 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.637525 | 1204690.62 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.543619 | 1192952.38 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.217941 | 144030.33 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.803412 | 90678.31 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.645891 | 103842.05 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.476673 | 101198.02 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.483107 | 101298.55 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.218828 | 1277353.50 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.893705 | 486713.12 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.730443 | 716305.38 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.994533 | 749316.62 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.030957 | 753869.62 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.456794 | 241512.41 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.207203 | 128237.55 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.124048 | 80063.25 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.131528 | 80180.12 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.179329 | 80927.02 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 24.723281 | 3090410.12 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 17.307996 | 2163499.50 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.833749 | 1229218.62 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.802973 | 1350371.62 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 10.207187 | 1275898.38 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.124559 | 158196.23 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.148913 | 96076.77 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.534085 | 39595.08 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.560690 | 40010.78 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.639921 | 41248.77 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 13.292806 | 1661600.75 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.274848 | 909356.00 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.723910 | 590488.75 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.588309 | 573538.62 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.799274 | 599909.25 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.461599 | 147837.48 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 17.454116 | 272720.56 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 40.940437 | 639694.33 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 41.632206 | 650503.22 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 40.305682 | 629776.28 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.278739 | 1534842.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 41.726188 | 5215773.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 78.630167 | 9828770.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 79.944811 | 9993101.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 80.215154 | 10026894.25 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.121244 | 126894.44 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 13.598308 | 212473.56 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 28.137211 | 439643.92 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 29.546014 | 461656.47 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 27.993172 | 437393.31 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.933758 | 866719.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 20.136369 | 2517046.12 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 45.297994 | 5662249.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 45.956139 | 5744517.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 45.633758 | 5704219.75 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.840144 | 169377.25 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 20.037538 | 313086.53 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 41.001585 | 640649.77 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 41.580014 | 649687.72 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 40.527530 | 633242.66 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.266856 | 1783357.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 42.785600 | 5348200.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 83.153206 | 10394150.75 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 84.940222 | 10617527.75 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 85.154186 | 10644273.25 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.277822 | 113715.97 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 16.418132 | 256533.31 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 29.682934 | 463795.84 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 30.800855 | 481263.36 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 30.075245 | 469925.70 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.049718 | 1006214.75 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 20.486326 | 2560790.75 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 47.900816 | 5987602.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 48.939706 | 6117463.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 48.824818 | 6103102.25 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 5.922391 | 370149.44 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 4.942299 | 308893.69 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 98.960801 | 6185050.06 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 82.112405 | 5132025.31 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 4.992165 | 312010.31 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 6.587725 | 411732.81 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 50.678738 | 3167421.12 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 63.424025 | 3964001.56 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.016051 | 1003.19 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001895 | 118.44 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.017386 | 1086.62 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001880 | 117.50 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000172 | 10.75 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.016205 | 1012.81 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.006831 | 426.94 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000312 | 19.50 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.015952 | 997.00 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.006487 | 405.44 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000287 | 17.94 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.016813 | 1050.81 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.004953 | 309.56 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000527 | 32.94 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.016523 | 1032.69 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.005126 | 320.38 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000174 | 10.88 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.015906 | 994.12 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003878 | 242.38 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000075 | 4.69 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.015457 | 966.06 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.004002 | 250.13 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 13.3x faster than the slowest successful cell (`julia-base`, 46.987 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 13.3x faster than the slowest successful cell (`julia-base`, 46.987 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`julia-base`, 61.155 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`julia-base`, 61.155 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 11.3x faster than the slowest successful cell (`julia-base`, 32.787 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 11.3x faster than the slowest successful cell (`julia-base`, 32.787 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`julia-base`, 48.198 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`julia-base`, 48.198 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 10.6x faster than the slowest successful cell (`julia-base`, 6.364 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 11.2x faster than the slowest successful cell (`julia-base`, 6.364 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 11.1x faster than the slowest successful cell (`julia-base`, 6.364 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `pytorch-cpu` is 11.8x faster than the slowest successful cell (`julia-base`, 6.711 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-direct` is 12.0x faster than the slowest successful cell (`julia-base`, 6.711 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-trace` is 11.9x faster than the slowest successful cell (`julia-base`, 6.711 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 5674.3x faster than the slowest successful cell (`julia-base`, 6.219 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 4526.2x faster than the slowest successful cell (`julia-base`, 6.142 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 12.7x faster than the slowest successful cell (`jax-cpu`, 0.034 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 19.3x faster than the slowest successful cell (`jax-cpu`, 0.033 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 12.2x faster than the slowest successful cell (`jax-cpu`, 0.033 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 14.5x faster than the slowest successful cell (`jax-cpu`, 0.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x128x128`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`jax-cpu`, 10.011 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x128x128`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`jax-cpu`, 10.011 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `pytorch-cpu` is 14.7x faster than the slowest successful cell (`jax-cpu`, 41.909 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `pytorch-cpu` is 12.8x faster than the slowest successful cell (`jax-cpu`, 13.374 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 12.9x faster than the slowest successful cell (`jax-cpu`, 13.374 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 12.5x faster than the slowest successful cell (`jax-cpu`, 13.374 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `pytorch-cpu` is 10.1x faster than the slowest successful cell (`jax-cpu`, 10.480 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 20.7x faster than the slowest successful cell (`jax-cpu`, 10.480 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 18.7x faster than the slowest successful cell (`jax-cpu`, 10.480 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `julia-base` is 10.2x faster than the slowest successful cell (`jax-cpu`, 127.572 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `pytorch-cpu` is 17.8x faster than the slowest successful cell (`jax-cpu`, 127.572 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-direct` is 11.2x faster than the slowest successful cell (`jax-cpu`, 127.572 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`jax-cpu`, 127.572 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 92531.4x faster than the slowest successful cell (`julia-base`, 102.247 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 73502.5x faster than the slowest successful cell (`julia-base`, 99.375 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 124714.5x faster than the slowest successful cell (`julia-base`, 141.302 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 107283.7x faster than the slowest successful cell (`julia-base`, 140.649 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 206329.9x faster than the slowest successful cell (`julia-base`, 204.267 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 172651.3x faster than the slowest successful cell (`julia-base`, 204.764 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 92.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 49.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 58.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 31.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 90.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 193.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 15300.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 153.0x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 12357.4 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 30.9x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 242928.0 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2429.3x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 198546.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 496.4x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 236924.5 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2369.2x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 204756.3 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 511.9x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 135573.5 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1355.7x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 113168.4 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 282.9x faster than the bound.
