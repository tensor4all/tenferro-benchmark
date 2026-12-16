# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261216_183736/run.yaml`
- Timestamp: `2026-12-16T18:37:36.726160+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261216_183736`.

- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`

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

- CSV: `data/results/amd-cpu/cpu/public_api/20261216_183736/cpu_public_api_t1_20261216_183736.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261216_183736/cpu_public_api_t4_20261216_183736.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 1 | `448x448` | 1.563 ± 0.011 | - | 1.551 ± 0.010 | - | 3.711 ± 0.037 | 2.094 ± 0.012 | 2.061 ± 0.132 | - |
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 0.895 ± 0.019 | - | 0.963 ± 0.021 | - | 1.518 ± 0.038 | 1.475 ± 0.073 | 1.851 ± 2.330 | - |
| cpu/complex | `conj` | - | c64 | 1 | `16777216` | 91.101 ± 0.973 | - | 93.114 ± 3.111 | - | 85.241 ± 0.831 | 85.448 ± 0.715 | 96.042 ± 0.967 | 110.117 ± 10.320 |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 28.522 ± 2.444 | - | 28.159 ± 0.678 | - | 29.027 ± 3.479 | 46.804 ± 1.400 | 103.783 ± 2.352 | 52.657 ± 0.906 |
| cpu/complex | `div` | - | c64 | 1 | `8388608` | 70.710 ± 1.351 | - | 80.787 ± 4.182 | - | 68.137 ± 1.247 | 65.941 ± 1.769 | 81.975 ± 0.849 | 83.601 ± 0.542 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 25.862 ± 0.886 | - | 25.139 ± 0.272 | - | 23.197 ± 2.150 | 33.820 ± 0.471 | 84.745 ± 30.992 | 41.722 ± 2.691 |
| cpu/complex | `dot_general` | - | c64 | 1 | `640x640` | 16.829 ± 0.049 | - | 16.853 ± 0.281 | - | 37.360 ± 0.241 | 45.042 ± 0.560 | 23.056 ± 0.239 | - |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 8.726 ± 0.146 | - | 8.798 ± 0.145 | - | 22.074 ± 0.122 | 18.704 ± 0.128 | 11.510 ± 0.093 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 1 | `640x640` | 17.299 ± 0.286 | - | unsupported | - | 37.695 ± 0.547 | 50.112 ± 0.543 | 23.233 ± 3.769 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 8.744 ± 0.129 | - | unsupported | - | 22.715 ± 0.186 | 19.477 ± 1.442 | 14.339 ± 3.365 | - |
| cpu/complex | `eig` | - | c64 | 1 | `112x112` | 4.070 ± 0.029 | - | 4.052 ± 0.016 | - | 7.561 ± 0.028 | 7.572 ± 0.083 | 7.595 ± 0.084 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 4.709 ± 0.051 | - | 4.714 ± 0.042 | - | 7.756 ± 0.160 | 9.346 ± 0.412 | 9.640 ± 0.075 | - |
| cpu/complex | `exp` | - | c64 | 1 | `4194304` | 50.634 ± 0.596 | - | 50.856 ± 5.341 | - | 72.953 ± 0.526 | 62.311 ± 1.979 | 57.446 ± 11.905 | 53.742 ± 2.211 |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 18.390 ± 0.122 | - | 18.603 ± 0.729 | - | 26.659 ± 0.680 | 31.111 ± 0.275 | 57.533 ± 11.129 | 26.903 ± 1.914 |
| cpu/complex | `log` | - | c64 | 1 | `4194304` | 66.514 ± 0.579 | - | 68.109 ± 2.113 | - | 94.267 ± 32.776 | 109.834 ± 1.545 | 82.933 ± 0.274 | 89.620 ± 11.790 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 29.192 ± 0.722 | - | 29.007 ± 0.777 | - | 36.892 ± 0.660 | 42.815 ± 2.446 | 87.042 ± 1.603 | 47.234 ± 9.912 |
| cpu/complex | `mul` | - | c64 | 1 | `8388608` | 50.140 ± 1.722 | - | 48.288 ± 0.688 | - | 51.020 ± 0.744 | 51.118 ± 1.745 | 54.986 ± 1.086 | 61.755 ± 0.776 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 18.805 ± 4.586 | - | 17.423 ± 0.637 | - | 17.935 ± 0.264 | 26.683 ± 0.360 | 56.322 ± 1.312 | 30.034 ± 2.098 |
| cpu/complex | `norm_fro` | - | c64 | 1 | `2048x1536` | 1.379 ± 0.087 | - | 11.996 ± 0.144 | - | 12.221 ± 0.194 | 12.008 ± 0.951 | 3.039 ± 0.008 | - |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.531 ± 0.024 | - | 5.313 ± 0.120 | - | 5.875 ± 0.084 | 1.923 ± 0.060 | 3.073 ± 0.031 | - |
| cpu/complex | `qr` | - | c64 | 1 | `256x256` | 3.179 ± 0.023 | - | 3.205 ± 0.037 | - | 6.650 ± 0.145 | 4.075 ± 0.026 | 5.170 ± 0.101 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 1.946 ± 0.050 | - | 1.880 ± 0.013 | - | 3.809 ± 0.048 | 3.998 ± 1.392 | 4.882 ± 0.139 | - |
| cpu/complex | `solve` | - | c64 | 1 | `384x384,rhs=8` | 1.939 ± 0.110 | - | 1.919 ± 0.009 | - | 3.977 ± 0.034 | 2.515 ± 0.015 | 2.438 ± 0.036 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 1.220 ± 0.007 | - | 1.186 ± 0.041 | - | 2.195 ± 0.065 | 1.935 ± 0.113 | 2.505 ± 0.147 | - |
| cpu/complex | `svd` | - | c64 | 1 | `160x160` | 2.812 ± 0.014 | - | 2.811 ± 0.019 | - | 5.075 ± 0.060 | 3.038 ± 0.007 | 3.054 ± 0.105 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 2.682 ± 0.017 | - | 2.714 ± 0.015 | - | 3.629 ± 0.793 | 3.182 ± 0.052 | 3.561 ± 0.263 | - |
| cpu/complex | `tensordot` | - | c64 | 1 | `640x640` | 17.213 ± 0.150 | - | 17.102 ± 0.160 | - | 37.429 ± 0.650 | 44.413 ± 0.493 | 21.095 ± 0.293 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 8.719 ± 0.146 | - | 8.916 ± 0.177 | - | 22.093 ± 0.106 | 19.071 ± 0.519 | 10.682 ± 0.220 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 1 | `1024x1024` | 17.381 ± 0.108 | - | unsupported | - | 37.240 ± 0.246 | 35.608 ± 0.411 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 9.803 ± 0.041 | - | unsupported | - | 19.794 ± 6.444 | 18.407 ± 0.269 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 1 | `33554432` | 86.154 ± 0.606 | - | 84.004 ± 1.188 | - | 81.063 ± 2.616 | 91.063 ± 1.851 | 100.407 ± 32.642 | 124.382 ± 5.827 |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 28.911 ± 0.478 | - | 28.677 ± 1.005 | - | 29.233 ± 0.730 | 46.801 ± 0.802 | 100.349 ± 1.960 | 57.494 ± 4.712 |
| cpu/elementwise_reduction | `add` | - | f64 | 1 | `33554432` | 91.644 ± 0.896 | - | 91.281 ± 0.254 | - | 92.107 ± 0.869 | 108.376 ± 5.880 | 107.387 ± 8.238 | 155.231 ± 0.375 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 32.414 ± 1.844 | - | 31.314 ± 0.764 | - | 31.652 ± 0.482 | 53.595 ± 1.266 | 105.629 ± 1.851 | 67.719 ± 0.813 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 1 | `4194304` | 8.878 ± 0.268 | - | 26.540 ± 0.216 | - | 46.386 ± 0.423 | 32.657 ± 1.161 | 44.546 ± 8.094 | 48.178 ± 9.219 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 5.189 ± 0.033 | - | 13.138 ± 6.406 | - | 20.629 ± 0.428 | 16.139 ± 0.436 | 45.777 ± 2.450 | 20.055 ± 12.430 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 1 | `8388608` | 6.991 ± 0.055 | - | 6.924 ± 0.039 | - | 26.112 ± 0.089 | 29.674 ± 0.286 | 25.148 ± 8.117 | 40.265 ± 8.282 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 5.214 ± 0.017 | - | 5.575 ± 2.723 | - | 9.403 ± 0.321 | 15.444 ± 0.374 | 33.843 ± 9.181 | 16.275 ± 12.636 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 1 | `33554432` | 14.363 ± 3.827 | - | 14.100 ± 0.310 | - | 31.570 ± 0.271 | 29.594 ± 0.790 | 14.331 ± 0.056 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 11.560 ± 0.135 | - | 11.617 ± 0.094 | - | 13.896 ± 0.955 | 19.200 ± 0.421 | 17.418 ± 11.210 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 1 | `8388608` | 8.459 ± 0.075 | - | 8.488 ± 0.040 | - | 40.522 ± 0.234 | 79.919 ± 1.940 | 48.906 ± 8.202 | 50.331 ± 7.874 |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 3.491 ± 0.029 | - | 3.509 ± 0.064 | - | 14.252 ± 0.146 | 41.522 ± 0.583 | 50.812 ± 9.255 | 18.694 ± 9.031 |
| cpu/elementwise_reduction | `div` | - | f64 | 1 | `33554432` | 95.846 ± 1.980 | - | 93.211 ± 2.614 | - | 91.556 ± 0.752 | 99.051 ± 7.170 | 110.641 ± 26.524 | 156.170 ± 0.826 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 30.575 ± 0.601 | - | 30.091 ± 1.396 | - | 31.293 ± 0.574 | 53.079 ± 0.511 | 109.628 ± 1.993 | 66.495 ± 3.393 |
| cpu/elementwise_reduction | `exp` | - | f64 | 1 | `8388608` | 4.373 ± 0.027 | - | 4.442 ± 0.073 | - | 32.955 ± 0.129 | 25.912 ± 0.784 | 41.645 ± 12.575 | 43.695 ± 12.428 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 2.493 ± 0.130 | - | 2.481 ± 0.159 | - | 12.253 ± 0.433 | 13.801 ± 0.331 | 41.088 ± 12.015 | 18.955 ± 14.892 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 1 | `4194304` | 6.241 ± 0.066 | - | 6.226 ± 0.016 | - | 15.267 ± 0.373 | 14.228 ± 0.265 | 23.058 ± 7.970 | 25.769 ± 9.782 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 2.541 ± 0.019 | - | 2.537 ± 0.012 | - | 5.312 ± 0.077 | 9.516 ± 0.449 | 23.401 ± 0.235 | 10.266 ± 11.676 |
| cpu/elementwise_reduction | `log` | - | f64 | 1 | `8388608` | 8.262 ± 0.067 | - | 8.505 ± 0.043 | - | 35.350 ± 0.146 | 43.780 ± 0.698 | 48.181 ± 11.791 | 51.438 ± 12.230 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 3.758 ± 0.136 | - | 3.758 ± 0.034 | - | 11.862 ± 0.338 | 21.991 ± 0.122 | 47.524 ± 12.084 | 29.073 ± 18.663 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 1 | `4194304` | 4.353 ± 0.018 | - | 4.367 ± 0.012 | - | 15.610 ± 0.474 | 20.920 ± 12.008 | 27.026 ± 8.605 | 37.107 ± 9.870 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 2.003 ± 0.008 | - | 2.042 ± 0.008 | - | 5.160 ± 0.226 | 11.764 ± 0.262 | 27.262 ± 1.290 | 12.426 ± 11.839 |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 1 | `1024x64` | 0.149 ± 0.004 | 0.146 ± 0.001 | unsupported | - | unsupported | 0.297 ± 0.005 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.145 ± 0.003 | 0.148 ± 0.004 | unsupported | - | unsupported | 0.211 ± 0.039 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 1 | `1024x64` | 0.095 ± 0.004 | 0.098 ± 0.004 | unsupported | - | unsupported | 0.267 ± 0.013 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.131 ± 0.007 | 0.128 ± 0.004 | unsupported | - | unsupported | 0.180 ± 0.005 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 1 | `33554432` | 96.766 ± 2.245 | - | 96.188 ± 2.671 | - | 93.122 ± 1.092 | 101.397 ± 0.992 | 118.150 ± 45.566 | 155.925 ± 14.587 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 34.446 ± 0.097 | - | 33.922 ± 0.318 | - | 32.861 ± 0.220 | 54.597 ± 1.263 | 112.528 ± 1.833 | 66.458 ± 5.990 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 1 | `33554432` | 95.766 ± 0.637 | - | 96.554 ± 0.758 | - | 96.024 ± 3.555 | 101.145 ± 1.942 | 113.977 ± 9.367 | 158.009 ± 1.457 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 34.359 ± 0.710 | - | 33.282 ± 1.026 | - | 33.157 ± 15.060 | 54.051 ± 4.586 | 117.928 ± 44.867 | 68.271 ± 1.605 |
| cpu/elementwise_reduction | `mul` | - | f64 | 1 | `33554432` | 93.346 ± 2.931 | - | 91.326 ± 0.952 | - | 91.227 ± 1.873 | 103.669 ± 0.722 | 106.759 ± 0.760 | 156.507 ± 6.929 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 31.431 ± 0.873 | - | 30.453 ± 0.356 | - | 33.967 ± 6.711 | 54.170 ± 8.631 | 108.137 ± 41.023 | 67.630 ± 1.530 |
| cpu/elementwise_reduction | `neg` | - | f64 | 1 | `33554432` | 85.876 ± 0.685 | - | 83.451 ± 3.997 | - | 82.539 ± 2.007 | 92.195 ± 8.634 | 97.221 ± 1.232 | 126.951 ± 1.830 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 28.432 ± 0.540 | - | 28.927 ± 0.713 | - | 28.744 ± 0.682 | 46.849 ± 21.710 | 97.991 ± 1.760 | 58.397 ± 1.841 |
| cpu/elementwise_reduction | `pow` | - | f64 | 1 | `4194304` | 34.630 ± 0.541 | - | 34.305 ± 0.284 | - | 25.140 ± 0.426 | 43.961 ± 0.635 | 94.380 ± 1.737 | 68.984 ± 20.537 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 15.345 ± 0.104 | - | 15.304 ± 0.154 | - | 9.011 ± 0.107 | 22.774 ± 0.372 | 94.145 ± 0.778 | 27.711 ± 14.641 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 1 | `8192x4096` | 11.335 ± 0.062 | - | 10.912 ± 0.083 | - | 7.099 ± 0.096 | 46.453 ± 0.525 | 10.762 ± 0.044 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 5.286 ± 0.046 | - | 5.255 ± 0.088 | - | 5.080 ± 0.328 | 24.287 ± 0.260 | 11.536 ± 0.168 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.382 ± 0.011 | - | 1.340 ± 0.010 | - | 0.820 ± 0.056 | 3.014 ± 0.036 | 1.028 ± 0.032 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.585 ± 0.015 | - | 0.595 ± 0.024 | - | 0.303 ± 0.074 | 2.397 ± 0.590 | 0.960 ± 0.176 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.232 ± 0.060 | - | 1.207 ± 0.039 | - | 2.214 ± 0.148 | 1.308 ± 0.034 | 0.641 ± 0.066 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.533 ± 0.013 | - | 0.526 ± 0.034 | - | 0.939 ± 0.076 | 0.775 ± 0.042 | 0.703 ± 0.195 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 1 | `8192x4096` | 10.264 ± 0.041 | - | 10.293 ± 0.157 | - | 6.967 ± 0.035 | 46.635 ± 0.283 | 10.689 ± 0.028 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 5.365 ± 0.093 | - | 5.438 ± 0.023 | - | 5.052 ± 0.131 | 23.704 ± 0.580 | 11.688 ± 0.208 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.286 ± 0.012 | - | 1.280 ± 0.005 | - | 0.714 ± 0.018 | 3.015 ± 0.049 | 1.013 ± 0.034 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.575 ± 0.021 | - | 0.587 ± 0.035 | - | 0.265 ± 0.060 | 2.389 ± 0.757 | 0.916 ± 0.106 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.291 ± 0.041 | - | 1.215 ± 0.035 | - | 2.103 ± 0.015 | 1.293 ± 0.036 | 0.622 ± 0.051 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.466 ± 0.036 | - | 0.492 ± 0.049 | - | 0.835 ± 0.104 | 1.189 ± 0.012 | 0.678 ± 0.028 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 1 | `8192x4096` | 6.753 ± 0.036 | - | 6.636 ± 0.137 | - | 6.277 ± 0.245 | 23.122 ± 0.507 | 6.602 ± 0.105 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 5.734 ± 0.135 | - | 5.974 ± 0.167 | - | 5.394 ± 0.162 | 12.127 ± 0.218 | 6.607 ± 0.181 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.673 ± 0.065 | - | 0.671 ± 0.074 | - | 0.548 ± 0.022 | 0.941 ± 0.008 | 0.526 ± 0.049 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.276 ± 0.022 | - | 0.291 ± 0.065 | - | 0.244 ± 0.035 | 0.547 ± 0.039 | 0.633 ± 0.078 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.119 ± 0.049 | - | 1.152 ± 0.073 | - | 1.821 ± 0.023 | 1.144 ± 0.020 | 0.624 ± 0.032 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.516 ± 0.056 | - | 0.586 ± 0.036 | - | 0.903 ± 0.012 | 0.783 ± 0.627 | 0.776 ± 0.121 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 1 | `8192x4096` | 6.725 ± 0.046 | - | 6.765 ± 0.121 | - | 6.115 ± 0.032 | 19.008 ± 0.108 | 6.518 ± 0.041 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 5.901 ± 0.110 | - | 5.704 ± 0.078 | - | 5.697 ± 0.248 | 9.952 ± 0.038 | 6.450 ± 0.108 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.795 ± 0.119 | - | 0.710 ± 0.092 | - | 0.540 ± 0.019 | 0.875 ± 0.011 | 0.530 ± 0.041 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.276 ± 0.032 | - | 0.275 ± 0.088 | - | 0.230 ± 0.028 | 0.723 ± 0.026 | 0.564 ± 0.044 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.716 ± 0.010 | 0.670 ± 0.008 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.250 ± 0.018 | 0.261 ± 0.012 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.165 ± 0.008 | 0.832 ± 0.032 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.521 ± 0.013 | 0.541 ± 0.019 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.128 ± 0.018 | - | 1.157 ± 0.066 | - | 1.856 ± 0.017 | 1.146 ± 0.012 | 0.582 ± 0.079 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.545 ± 0.099 | - | 0.551 ± 0.054 | - | 0.894 ± 0.031 | 1.376 ± 0.017 | 0.754 ± 0.071 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 1 | `8388608` | 27.682 ± 0.896 | - | 23.671 ± 1.029 | - | 39.906 ± 0.301 | 46.455 ± 0.652 | 49.955 ± 15.708 | 58.939 ± 4.643 |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 10.882 ± 1.111 | - | 9.368 ± 0.113 | - | 17.569 ± 0.318 | 24.230 ± 0.489 | 54.282 ± 12.736 | 29.108 ± 10.992 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 1 | `33554432` | 87.171 ± 1.325 | - | 85.787 ± 1.844 | - | 98.964 ± 1.570 | 137.212 ± 3.378 | 182.283 ± 2.743 | 183.676 ± 9.502 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 28.497 ± 0.798 | - | 28.141 ± 0.145 | - | 30.853 ± 0.859 | 73.344 ± 2.025 | 183.871 ± 13.458 | 86.770 ± 21.195 |
| cpu/elementwise_reduction | `select` | - | f64 | 1 | `33554432` | 93.790 ± 1.470 | - | 94.052 ± 0.838 | - | 101.656 ± 3.544 | 110.605 ± 3.414 | 112.173 ± 38.273 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 32.961 ± 2.069 | - | 31.916 ± 0.341 | - | 37.941 ± 1.512 | 59.948 ± 1.382 | 111.808 ± 12.181 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 1 | `33554432` | 91.185 ± 1.020 | - | 90.111 ± 3.603 | - | 93.056 ± 0.238 | 95.180 ± 0.776 | 103.102 ± 6.402 | 128.814 ± 14.966 |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 29.297 ± 0.554 | - | 29.414 ± 2.572 | - | 31.776 ± 0.515 | 49.444 ± 0.229 | 102.137 ± 30.577 | 57.847 ± 4.122 |
| cpu/elementwise_reduction | `sin` | - | f64 | 1 | `8388608` | 6.238 ± 0.044 | - | 6.238 ± 0.069 | - | 41.372 ± 0.523 | 80.083 ± 0.299 | 44.351 ± 13.752 | 54.704 ± 10.968 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 2.815 ± 0.013 | - | 2.819 ± 0.013 | - | 14.667 ± 0.405 | 41.360 ± 0.806 | 44.632 ± 8.947 | 18.580 ± 11.453 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 1 | `33554432` | 87.789 ± 3.595 | - | 86.901 ± 1.448 | - | 131.037 ± 1.621 | 89.297 ± 0.701 | 151.667 ± 2.559 | 151.924 ± 5.456 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 28.696 ± 0.546 | - | 28.153 ± 0.313 | - | 43.242 ± 0.773 | 47.849 ± 1.906 | 151.016 ± 2.231 | 65.476 ± 8.596 |
| cpu/elementwise_reduction | `sub` | - | f64 | 1 | `33554432` | 92.034 ± 2.101 | - | 88.984 ± 0.623 | - | 91.201 ± 1.131 | 104.849 ± 1.327 | 109.825 ± 2.261 | 155.628 ± 6.399 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 31.947 ± 1.394 | - | 30.733 ± 1.307 | - | 32.680 ± 4.020 | 53.960 ± 1.197 | 111.565 ± 2.140 | 65.372 ± 2.256 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 1 | `8388608` | 15.262 ± 0.224 | - | 15.342 ± 0.283 | - | 52.795 ± 0.285 | 25.138 ± 1.293 | 50.580 ± 13.054 | 59.767 ± 14.702 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 9.197 ± 0.801 | - | 8.884 ± 0.121 | - | 19.011 ± 4.307 | 13.692 ± 0.305 | 53.182 ± 13.031 | 21.673 ± 16.859 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 1 | `33554432` | 93.924 ± 0.939 | 93.629 ± 0.541 | unsupported | - | 102.539 ± 0.574 | 108.648 ± 3.800 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 31.719 ± 6.566 | 31.984 ± 15.945 | unsupported | - | 37.870 ± 0.592 | 60.593 ± 1.123 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 1 | `1048576+1048576` | 0.677 ± 0.030 | - | 0.672 ± 0.018 | - | 0.444 ± 0.022 | 0.557 ± 0.024 | 5.513 ± 2.542 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.235 ± 0.031 | - | 0.240 ± 0.043 | - | 0.253 ± 0.021 | 0.622 ± 0.021 | 5.768 ± 5.458 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 1 | `4194304 -> 2097152` | 0.641 ± 0.066 | - | 0.637 ± 0.031 | - | 0.509 ± 0.040 | 0.490 ± 0.021 | 12.223 ± 12.293 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.223 ± 0.033 | - | 0.265 ± 0.053 | - | 0.206 ± 0.028 | 0.305 ± 0.075 | 1.267 ± 0.995 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 1 | `2097152` | 0.919 ± 0.017 | - | unsupported | - | 0.807 ± 0.087 | 0.842 ± 0.157 | 3.698 ± 9.459 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.451 ± 0.027 | - | unsupported | - | 0.440 ± 0.048 | 0.682 ± 0.091 | 4.665 ± 6.694 | - |
| cpu/indexing_layout | `gather` | - | f64 | 1 | `262144` | 0.189 ± 0.004 | - | 0.190 ± 0.003 | - | 0.369 ± 0.016 | 0.193 ± 0.004 | 0.860 ± 0.078 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.161 ± 0.014 | - | 0.165 ± 0.007 | - | 0.192 ± 0.007 | 0.142 ± 0.013 | 0.815 ± 0.090 | - |
| cpu/indexing_layout | `pad` | - | f64 | 1 | `2097152` | 0.590 ± 0.063 | - | 0.626 ± 0.053 | - | 0.649 ± 0.041 | 0.628 ± 0.021 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.224 ± 0.029 | - | 0.239 ± 0.075 | - | 0.376 ± 0.017 | 0.622 ± 0.018 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 1 | `2097152` | 0.561 ± 0.020 | - | 0.564 ± 0.022 | - | 0.500 ± 0.037 | 0.515 ± 0.035 | 6.218 ± 12.059 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.220 ± 0.030 | - | 0.240 ± 0.034 | - | 0.222 ± 0.054 | 0.306 ± 0.048 | 4.785 ± 7.713 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 1 | `262144` | 0.411 ± 0.024 | - | 0.425 ± 0.005 | - | 0.208 ± 0.002 | 0.201 ± 0.004 | 1.013 ± 0.159 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 0.653 ± 0.011 | - | 0.639 ± 0.009 | - | 0.239 ± 0.007 | 0.248 ± 0.043 | 0.994 ± 0.085 | - |
| cpu/indexing_layout | `slice` | - | f64 | 1 | `4194304 -> 2096128` | 1.088 ± 0.044 | - | 0.001 ± 0.000 | - | 1.134 ± 0.090 | 0.878 ± 0.073 | 7.169 ± 3.975 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.580 ± 0.051 | - | 0.001 ± 0.000 | - | 0.615 ± 0.058 | 0.751 ± 0.076 | 7.425 ± 1.424 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x2x2` | 0.054 ± 0.000 | - | 0.055 ± 0.000 | - | 0.047 ± 0.000 | 0.066 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x4x4` | 0.091 ± 0.001 | - | 0.095 ± 0.000 | - | 0.066 ± 0.000 | 0.095 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x8x8` | 0.183 ± 0.001 | - | 0.203 ± 0.000 | - | 0.173 ± 0.000 | 0.191 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x128x128` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | - | 0.110 ± 0.002 | 0.080 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x32x32` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.001 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x128x128` | 0.173 ± 0.000 | - | 0.185 ± 0.008 | - | 0.892 ± 0.004 | 0.439 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x32x32` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.022 ± 0.000 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.025 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.052 ± 0.000 | - | 0.068 ± 0.002 | - | 0.046 ± 0.000 | 0.058 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.089 ± 0.000 | - | 0.112 ± 0.001 | - | 0.069 ± 0.000 | 0.101 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.076 ± 0.000 | - | 0.072 ± 0.000 | - | 0.169 ± 0.002 | 0.202 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.037 ± 0.000 | - | 0.037 ± 0.000 | - | 0.088 ± 0.001 | 0.069 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.108 ± 0.006 | - | 0.113 ± 0.001 | - | 0.734 ± 0.007 | 0.998 ± 1.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.015 ± 0.000 | - | 0.015 ± 0.000 | - | 0.027 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x2x2` | 0.320 ± 0.007 | - | 0.322 ± 0.007 | - | 0.880 ± 0.899 | 0.540 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x4x4` | 1.445 ± 0.016 | - | 1.444 ± 0.005 | - | 1.492 ± 0.047 | 1.782 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x8x8` | 4.501 ± 0.038 | - | 4.490 ± 0.033 | - | 4.442 ± 0.030 | 5.992 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x128x128` | 1.107 ± 0.004 | - | 1.115 ± 0.003 | - | 2.178 ± 0.008 | 1.629 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x32x32` | 0.057 ± 0.001 | - | 0.059 ± 0.000 | - | 0.072 ± 0.001 | 0.102 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x8x8` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.017 ± 0.000 | 0.043 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.003 | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x8x8` | 0.018 ± 0.000 | - | 0.019 ± 0.000 | - | 0.021 ± 0.000 | 0.049 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x128x128` | 9.000 ± 0.075 | - | 9.146 ± 0.104 | - | 17.132 ± 0.403 | 12.759 ± 0.174 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x32x32` | 0.448 ± 0.010 | - | 0.463 ± 0.007 | - | 0.556 ± 0.005 | 0.619 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x8x8` | 0.036 ± 0.000 | - | 0.037 ± 0.000 | - | 0.038 ± 0.000 | 0.071 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.138 ± 0.001 | - | 0.138 ± 0.000 | - | 0.598 ± 0.008 | 0.547 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.471 ± 0.008 | - | 0.477 ± 0.010 | - | 1.408 ± 0.012 | 1.498 ± 0.064 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 1.394 ± 0.019 | - | 1.388 ± 0.015 | - | 5.529 ± 0.006 | 3.949 ± 0.127 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 1.032 ± 0.003 | - | 1.036 ± 0.291 | - | 1.387 ± 0.033 | 1.924 ± 0.119 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.055 ± 0.001 | - | 0.069 ± 0.002 | - | 0.092 ± 0.002 | 0.112 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.014 ± 0.000 | - | 0.018 ± 0.002 | - | 0.016 ± 0.000 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.013 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.018 ± 0.000 | - | 0.022 ± 0.002 | - | 0.020 ± 0.000 | 0.036 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 3.460 ± 0.121 | - | 3.480 ± 0.118 | - | 10.810 ± 0.149 | 14.572 ± 4.477 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.176 ± 0.003 | - | 0.181 ± 0.001 | - | 0.705 ± 0.009 | 0.995 ± 0.200 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.012 ± 0.000 | - | 0.016 ± 0.000 | - | 0.015 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.034 ± 0.000 | - | 0.042 ± 0.002 | - | 0.037 ± 0.000 | 0.059 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x2x2` | 0.283 ± 0.007 | - | 0.285 ± 0.008 | - | 0.242 ± 0.004 | 0.212 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x4x4` | 1.252 ± 0.038 | - | 1.243 ± 0.009 | - | 1.273 ± 0.059 | 1.178 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x8x8` | 3.849 ± 0.062 | - | 3.827 ± 0.077 | - | 3.844 ± 0.006 | 4.048 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x128x128` | 0.835 ± 0.003 | - | 0.896 ± 0.008 | - | 0.911 ± 0.013 | 0.824 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x32x32` | 0.051 ± 0.001 | - | 0.052 ± 0.001 | - | 0.052 ± 0.001 | 0.075 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.019 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x8x8` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | - | 0.019 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x128x128` | 6.670 ± 0.050 | - | 6.780 ± 0.127 | - | 7.104 ± 0.045 | 6.465 ± 0.172 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x32x32` | 0.389 ± 0.011 | - | 0.388 ± 0.006 | - | 0.386 ± 0.007 | 0.469 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x8x8` | 0.031 ± 0.000 | - | 0.032 ± 0.000 | - | 0.047 ± 0.002 | 0.051 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.274 ± 0.006 | - | 0.405 ± 0.008 | - | 0.363 ± 0.007 | 0.214 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 0.421 ± 0.007 | - | 0.427 ± 0.008 | - | 1.154 ± 0.010 | 1.088 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 1.227 ± 0.026 | - | 1.227 ± 0.006 | - | 4.683 ± 0.076 | 2.463 ± 0.747 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 0.876 ± 0.008 | - | 1.011 ± 0.209 | - | 0.695 ± 0.043 | 1.018 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.050 ± 0.002 | - | 0.061 ± 0.002 | - | 0.066 ± 0.001 | 0.068 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.012 ± 0.003 | - | 0.016 ± 0.000 | - | 0.014 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.016 ± 0.001 | - | 0.020 ± 0.000 | - | 0.017 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 2.488 ± 0.094 | - | 2.789 ± 0.388 | - | 5.312 ± 0.089 | 8.129 ± 0.144 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.150 ± 0.003 | - | 0.149 ± 0.002 | - | 0.504 ± 0.009 | 0.266 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.011 ± 0.003 | - | 0.015 ± 0.000 | - | 0.017 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.030 ± 0.000 | - | 0.037 ± 0.002 | - | 0.030 ± 0.000 | 0.051 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x2x2` | 0.237 ± 0.007 | - | 0.236 ± 0.010 | - | 0.127 ± 0.001 | 0.214 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x4x4` | 0.929 ± 0.004 | - | 0.935 ± 0.004 | - | 0.636 ± 0.008 | 1.190 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x8x8` | 2.684 ± 0.014 | - | 2.695 ± 0.028 | - | 2.003 ± 0.006 | 4.134 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x128x128` | 0.401 ± 0.008 | - | 0.394 ± 0.007 | - | 0.389 ± 0.007 | 0.845 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x32x32` | 0.030 ± 0.001 | - | 0.030 ± 0.000 | - | 0.025 ± 0.000 | 0.074 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x8x8` | 0.009 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.012 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x128x128` | 3.184 ± 0.020 | - | 3.150 ± 0.012 | - | 3.122 ± 0.033 | 6.506 ± 0.099 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x32x32` | 0.224 ± 0.001 | - | 0.222 ± 0.000 | - | 0.163 ± 0.001 | 0.465 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x8x8` | 0.022 ± 0.000 | - | 0.022 ± 0.000 | - | 0.020 ± 0.000 | 0.051 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.218 ± 0.006 | - | 0.299 ± 0.006 | - | 0.213 ± 0.006 | 0.206 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 0.298 ± 0.007 | - | 0.298 ± 0.009 | - | 0.637 ± 0.131 | 0.777 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 0.787 ± 0.011 | - | 0.783 ± 0.003 | - | 2.259 ± 0.011 | 2.448 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.362 ± 0.005 | - | 0.443 ± 0.008 | - | 0.421 ± 0.009 | 0.998 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.027 ± 0.001 | - | 0.034 ± 0.002 | - | 0.030 ± 0.002 | 0.073 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.001 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.010 ± 0.002 | - | 0.011 ± 0.000 | - | 0.011 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.011 ± 0.000 | - | 0.014 ± 0.000 | - | 0.012 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.040 ± 0.036 | - | 1.087 ± 0.112 | - | 3.255 ± 0.162 | 8.004 ± 0.081 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.078 ± 0.001 | - | 0.077 ± 0.001 | - | 0.186 ± 0.007 | 0.248 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.008 ± 0.001 | - | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.020 ± 0.000 | - | 0.025 ± 0.002 | - | 0.020 ± 0.000 | 0.043 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x2x2` | 0.079 ± 0.001 | - | 0.079 ± 0.000 | - | 0.101 ± 0.001 | 0.078 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x4x4` | 0.146 ± 0.001 | - | 0.147 ± 0.001 | - | 0.140 ± 0.005 | 0.124 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x8x8` | 0.405 ± 0.008 | - | 0.407 ± 0.007 | - | 0.313 ± 0.008 | 0.339 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x128x128` | 0.072 ± 0.001 | - | 0.071 ± 0.000 | - | 0.104 ± 0.005 | 0.117 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x32x32` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x64x24` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.027 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x128x128` | 0.546 ± 0.016 | - | 0.535 ± 0.010 | - | 0.798 ± 0.008 | 0.806 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x32x32` | 0.035 ± 0.000 | - | 0.036 ± 0.000 | - | 0.048 ± 0.000 | 0.060 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.077 ± 0.000 | - | 0.115 ± 0.000 | - | 0.086 ± 0.000 | 0.070 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.139 ± 0.001 | - | 0.226 ± 0.005 | - | 0.114 ± 0.001 | 0.116 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.189 ± 0.003 | - | 0.183 ± 0.003 | - | 0.217 ± 0.003 | 0.374 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.097 ± 0.002 | - | 0.098 ± 0.001 | - | 0.118 ± 0.003 | 0.106 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.017 ± 0.000 | 0.022 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.007 ± 0.000 | - | 0.010 ± 0.002 | - | 0.018 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.001 | 0.009 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.012 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.264 ± 0.016 | - | 0.272 ± 0.011 | - | 0.382 ± 0.010 | 0.579 ± 0.063 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.024 ± 0.000 | - | 0.026 ± 0.000 | - | 0.035 ± 0.000 | 0.117 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.014 ± 0.000 | 0.010 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.015 ± 0.000 | 0.016 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x2x2` | 0.166 ± 0.007 | - | 0.164 ± 0.002 | - | 0.121 ± 0.000 | 0.163 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x4x4` | 0.435 ± 0.007 | - | 0.420 ± 0.011 | - | 0.329 ± 0.006 | 0.451 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x8x8` | 1.179 ± 0.060 | - | 1.143 ± 0.011 | - | 0.860 ± 0.003 | 1.235 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x128x128` | 0.197 ± 0.002 | - | 0.199 ± 0.016 | - | 0.399 ± 0.009 | 0.341 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x32x32` | 0.015 ± 0.001 | - | 0.015 ± 0.000 | - | 0.015 ± 0.000 | 0.037 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x64x24` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.017 ± 0.000 | 0.032 ± 0.174 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x128x128` | 1.566 ± 0.034 | - | 1.543 ± 0.039 | - | 3.171 ± 0.042 | 2.631 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x32x32` | 0.093 ± 0.001 | - | 0.093 ± 0.001 | - | 0.101 ± 0.000 | 0.114 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x4x4` | 0.005 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.156 ± 0.000 | - | 0.217 ± 0.006 | - | 0.156 ± 0.010 | 0.164 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.160 ± 0.000 | - | 0.161 ± 0.001 | - | 0.391 ± 0.009 | 0.450 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.404 ± 0.010 | - | 0.402 ± 0.012 | - | 1.052 ± 0.010 | 0.741 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.187 ± 0.004 | - | 0.234 ± 0.009 | - | 0.297 ± 0.003 | 0.999 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.014 ± 0.002 | - | 0.018 ± 0.001 | - | 0.021 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.013 ± 0.001 | - | 0.017 ± 0.000 | - | 0.022 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 0.742 ± 0.027 | - | 0.717 ± 0.022 | - | 2.342 ± 0.116 | 4.999 ± 1.985 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.048 ± 0.002 | - | 0.048 ± 0.001 | - | 0.134 ± 0.001 | 0.114 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.012 ± 0.003 | - | 0.014 ± 0.000 | - | 0.013 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.105 ± 0.001 | - | 0.082 ± 0.003 | - | 0.053 ± 0.000 | 0.166 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.154 ± 0.008 | - | 0.135 ± 0.005 | - | 0.075 ± 0.000 | 0.227 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.399 ± 0.007 | - | 0.386 ± 0.008 | - | 0.269 ± 0.008 | 0.470 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x128x128,rhs=1` | 0.048 ± 0.001 | - | 0.047 ± 0.001 | - | 0.088 ± 0.001 | 0.094 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x2x2,rhs=1` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.006 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x32x32,rhs=1` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.014 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x4x4,rhs=1` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x128x128,rhs=1` | 0.357 ± 0.010 | - | 0.357 ± 0.009 | - | 0.649 ± 0.007 | 0.572 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x32x32,rhs=1` | 0.029 ± 0.000 | - | 0.030 ± 0.000 | - | 0.047 ± 0.000 | 0.060 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.100 ± 0.000 | - | 0.117 ± 0.005 | - | 0.065 ± 0.016 | 0.165 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.079 ± 0.001 | - | 0.082 ± 0.001 | - | 0.086 ± 0.003 | 0.232 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.181 ± 0.001 | - | 0.178 ± 0.004 | - | 0.219 ± 0.002 | 0.514 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.066 ± 0.000 | - | 0.062 ± 0.002 | - | 0.098 ± 0.001 | 0.115 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.006 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.018 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.001 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.014 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.002 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.014 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.192 ± 0.014 | - | 0.199 ± 0.010 | - | 0.306 ± 0.023 | 0.438 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.014 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.021 ± 0.000 | - | 0.023 ± 0.000 | - | 0.033 ± 0.000 | 0.090 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.014 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.016 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x2x2` | 0.811 ± 0.005 | - | 0.823 ± 0.010 | - | 0.957 ± 0.003 | 1.218 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x4x4` | 2.730 ± 0.012 | - | 2.709 ± 0.017 | - | 3.336 ± 0.044 | 3.324 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x8x8` | 8.134 ± 0.040 | - | 8.168 ± 0.029 | - | 10.394 ± 0.181 | 9.734 ± 0.144 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x128x128` | 2.029 ± 0.198 | - | 1.966 ± 0.021 | - | 3.756 ± 0.043 | 2.504 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x32x32` | 0.109 ± 0.002 | - | 0.110 ± 0.000 | - | 0.140 ± 0.002 | 0.136 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x64x24` | 0.078 ± 0.001 | - | 0.079 ± 0.001 | - | 0.125 ± 0.002 | 0.131 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.015 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x8x8` | 0.024 ± 0.000 | - | 0.025 ± 0.000 | - | 0.035 ± 0.000 | 0.037 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.018 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x8x8` | 0.032 ± 0.000 | - | 0.033 ± 0.000 | - | 0.046 ± 0.000 | 0.046 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x128x128` | 15.454 ± 0.110 | - | 15.472 ± 0.082 | - | 30.501 ± 0.592 | 19.952 ± 0.226 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x2x2` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x32x32` | 0.848 ± 0.004 | - | 0.842 ± 0.002 | - | 1.088 ± 0.012 | 0.951 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x4x4` | 0.023 ± 0.000 | - | 0.024 ± 0.000 | - | 0.031 ± 0.000 | 0.033 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x8x8` | 0.063 ± 0.000 | - | 0.064 ± 0.001 | - | 0.085 ± 0.000 | 0.097 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 0.280 ± 0.013 | - | 0.277 ± 0.009 | - | 0.913 ± 0.377 | 1.205 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 0.822 ± 0.007 | - | 0.816 ± 0.029 | - | 3.196 ± 0.132 | 1.567 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 2.332 ± 0.040 | - | 2.384 ± 0.015 | - | 11.892 ± 0.278 | 4.860 ± 0.250 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 1.843 ± 0.010 | - | 1.824 ± 0.054 | - | 2.887 ± 0.011 | 2.979 ± 0.057 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.001 | - | 0.005 ± 0.000 | - | 0.008 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.100 ± 0.001 | - | 0.117 ± 0.001 | - | 0.170 ± 0.005 | 0.138 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.075 ± 0.001 | - | 0.090 ± 0.001 | - | 0.150 ± 0.005 | 0.123 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | - | 0.015 ± 0.001 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.022 ± 0.000 | - | 0.027 ± 0.002 | - | 0.034 ± 0.000 | 0.036 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.011 ± 0.000 | - | 0.015 ± 0.000 | - | 0.021 ± 0.007 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.029 ± 0.000 | - | 0.036 ± 0.002 | - | 0.044 ± 0.000 | 0.047 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 6.585 ± 0.081 | - | 6.546 ± 0.058 | - | 22.633 ± 0.280 | 26.928 ± 15.988 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.016 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.284 ± 0.010 | - | 0.291 ± 0.011 | - | 1.299 ± 0.012 | 0.679 ± 0.173 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.021 ± 0.000 | - | 0.027 ± 0.000 | - | 0.030 ± 0.001 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.057 ± 0.001 | - | 0.069 ± 0.002 | - | 0.083 ± 0.001 | 0.087 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x2x2` | 0.649 ± 0.009 | - | 0.653 ± 0.012 | - | 0.680 ± 0.004 | 0.749 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x4x4` | 2.193 ± 0.007 | - | 2.187 ± 0.011 | - | 2.794 ± 0.047 | 2.476 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x8x8` | 6.780 ± 0.046 | - | 6.819 ± 0.085 | - | 9.347 ± 0.112 | 7.776 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x128x128` | 1.299 ± 0.011 | - | 1.324 ± 0.006 | - | 1.637 ± 0.026 | 1.357 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x32x32` | 0.087 ± 0.002 | - | 0.087 ± 0.001 | - | 0.095 ± 0.001 | 0.106 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x64x24` | 0.060 ± 0.001 | - | 0.061 ± 0.000 | - | 0.076 ± 0.001 | 0.096 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x8x8` | 0.021 ± 0.000 | - | 0.021 ± 0.000 | - | 0.035 ± 0.001 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.015 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x8x8` | 0.027 ± 0.000 | - | 0.028 ± 0.000 | - | 0.037 ± 0.000 | 0.037 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x128x128` | 10.274 ± 0.104 | - | 10.389 ± 0.059 | - | 12.933 ± 0.084 | 10.371 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x32x32` | 0.676 ± 0.007 | - | 0.676 ± 0.008 | - | 0.742 ± 0.002 | 0.729 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x4x4` | 0.019 ± 0.003 | - | 0.020 ± 0.003 | - | 0.026 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x8x8` | 0.053 ± 0.000 | - | 0.054 ± 0.000 | - | 0.072 ± 0.000 | 0.078 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.625 ± 0.025 | - | 0.816 ± 0.005 | - | 0.872 ± 0.250 | 0.754 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 0.680 ± 0.005 | - | 0.704 ± 0.032 | - | 2.688 ± 0.013 | 1.210 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 1.966 ± 0.007 | - | 1.964 ± 0.102 | - | 10.683 ± 0.105 | 3.979 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 1.174 ± 0.010 | - | 1.236 ± 0.191 | - | 1.602 ± 0.012 | 1.653 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.002 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.080 ± 0.001 | - | 0.091 ± 0.001 | - | 0.127 ± 0.003 | 0.099 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.005 ± 0.001 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.056 ± 0.001 | - | 0.066 ± 0.001 | - | 0.099 ± 0.005 | 0.136 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.009 ± 0.002 | - | 0.010 ± 0.000 | - | 0.013 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.010 ± 0.002 | - | 0.011 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.019 ± 0.001 | - | 0.023 ± 0.000 | - | 0.028 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.012 ± 0.003 | - | 0.014 ± 0.000 | - | 0.015 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.025 ± 0.002 | - | 0.030 ± 0.002 | - | 0.036 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 4.029 ± 0.095 | - | 4.035 ± 0.084 | - | 12.682 ± 0.111 | 14.445 ± 2.912 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.013 ± 0.001 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.209 ± 0.005 | - | 0.220 ± 0.018 | - | 0.959 ± 0.014 | 0.314 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.018 ± 0.000 | - | 0.023 ± 0.000 | - | 0.025 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.049 ± 0.000 | - | 0.058 ± 0.002 | - | 0.070 ± 0.000 | 0.078 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x2x2` | 0.339 ± 0.019 | - | unsupported | - | 0.185 ± 0.002 | 0.406 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x4x4` | 1.324 ± 0.011 | - | unsupported | - | 1.204 ± 0.006 | 1.541 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x8x8` | 3.760 ± 0.018 | - | unsupported | - | 3.317 ± 0.037 | 4.086 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x128x128` | 0.749 ± 0.007 | - | unsupported | - | 0.711 ± 0.017 | 0.693 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | unsupported | - | 0.004 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x32x32` | 0.037 ± 0.001 | - | unsupported | - | 0.036 ± 0.001 | 0.041 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | unsupported | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x64x24` | 0.027 ± 0.001 | - | unsupported | - | 0.030 ± 0.000 | 0.035 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x8x8` | 0.012 ± 0.000 | - | unsupported | - | 0.013 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x8x8` | 0.016 ± 0.000 | - | unsupported | - | 0.017 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x128x128` | 6.005 ± 0.085 | - | unsupported | - | 5.493 ± 0.094 | 5.350 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x32x32` | 0.275 ± 0.012 | - | unsupported | - | 0.259 ± 0.001 | 0.294 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x4x4` | 0.011 ± 0.000 | - | unsupported | - | 0.013 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x8x8` | 0.030 ± 0.000 | - | unsupported | - | 0.029 ± 0.000 | 0.036 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.321 ± 0.013 | - | unsupported | - | 0.288 ± 0.008 | 0.395 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 0.445 ± 0.008 | - | unsupported | - | 1.190 ± 0.002 | 0.788 ± 0.141 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.190 ± 0.008 | - | unsupported | - | 4.361 ± 0.041 | 2.076 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 0.784 ± 0.005 | - | unsupported | - | 0.809 ± 0.009 | 0.831 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.006 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.042 ± 0.002 | - | unsupported | - | 0.045 ± 0.001 | 0.041 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.032 ± 0.002 | - | unsupported | - | 0.039 ± 0.002 | 0.047 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.007 ± 0.002 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.014 ± 0.000 | - | unsupported | - | 0.013 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | unsupported | - | 0.012 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.019 ± 0.000 | - | unsupported | - | 0.017 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 1.984 ± 0.025 | - | unsupported | - | 6.253 ± 0.045 | 6.626 ± 0.363 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.097 ± 0.002 | - | unsupported | - | 0.322 ± 0.072 | 0.174 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.011 ± 0.000 | - | unsupported | - | 0.019 ± 0.002 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.035 ± 0.002 | - | unsupported | - | 0.029 ± 0.000 | 0.036 ± 0.004 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.783 ± 0.015 | - | unsupported | - | 0.707 ± 0.007 | 2.209 ± 0.076 | 1.589 ± 0.099 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.064 ± 0.001 | - | unsupported | - | 0.033 ± 0.002 | 0.068 ± 0.002 | 0.082 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.110 ± 0.001 | - | unsupported | - | 0.048 ± 0.001 | 0.110 ± 0.002 | 0.131 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.289 ± 0.014 | - | unsupported | - | 0.163 ± 0.002 | 0.286 ± 0.017 | 0.432 ± 0.178 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.347 ± 0.012 | - | unsupported | - | 0.306 ± 0.009 | 0.653 ± 0.018 | 1.634 ± 0.095 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.091 ± 0.001 | - | unsupported | - | 0.038 ± 0.017 | 0.068 ± 0.002 | 0.074 ± 0.012 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.165 ± 0.011 | - | unsupported | - | 0.045 ± 0.041 | 0.104 ± 0.001 | 0.111 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.145 ± 0.012 | - | unsupported | - | 0.099 ± 0.001 | 0.329 ± 0.026 | 0.471 ± 0.043 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.361 ± 0.008 | - | unsupported | - | 0.251 ± 0.002 | 0.467 ± 0.010 | 0.221 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.029 ± 0.000 | - | unsupported | - | 0.024 ± 0.000 | 0.122 ± 0.002 | 0.035 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.036 ± 0.000 | - | unsupported | - | 0.030 ± 0.000 | 0.140 ± 0.003 | 0.057 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.121 ± 0.004 | - | unsupported | - | 0.113 ± 0.001 | 0.217 ± 0.008 | 0.105 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.179 ± 0.004 | - | unsupported | - | 0.297 ± 0.008 | 0.488 ± 0.019 | 0.228 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.044 ± 0.002 | - | unsupported | - | 0.037 ± 0.002 | 0.113 ± 0.003 | 0.036 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.054 ± 0.002 | - | unsupported | - | 0.048 ± 0.002 | 0.141 ± 0.003 | 0.059 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.076 ± 0.000 | - | unsupported | - | 0.129 ± 0.001 | 0.241 ± 0.021 | 0.109 ± 0.005 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.195 ± 0.002 | - | 0.195 ± 0.009 | - | 0.136 ± 0.000 | 0.219 ± 0.006 | 0.134 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | - | 0.042 ± 0.000 | 0.051 ± 0.000 | 0.027 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.026 ± 0.000 | - | 0.027 ± 0.000 | - | 0.052 ± 0.002 | 0.063 ± 0.001 | 0.039 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.074 ± 0.001 | - | 0.078 ± 0.000 | - | 0.078 ± 0.001 | 0.104 ± 0.001 | 0.067 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.084 ± 0.001 | - | 0.083 ± 0.001 | - | 0.150 ± 0.002 | 0.258 ± 0.015 | 0.135 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.033 ± 0.001 | - | 0.035 ± 0.001 | - | 0.061 ± 0.002 | 0.052 ± 0.001 | 0.027 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.027 ± 0.000 | - | 0.041 ± 0.002 | - | 0.073 ± 0.001 | 0.065 ± 0.000 | 0.039 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.041 ± 0.000 | - | 0.042 ± 0.000 | - | 0.096 ± 0.001 | 0.125 ± 0.015 | 0.069 ± 0.004 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 1 | `1536x1536` | 14.398 ± 0.091 | - | 15.351 ± 0.124 | - | 47.670 ± 0.901 | 46.556 ± 0.115 | 31.691 ± 6.416 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 10.416 ± 0.853 | - | 8.502 ± 0.213 | - | 18.606 ± 0.166 | 35.298 ± 0.966 | 31.895 ± 7.235 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 1 | `1024x1024` | 9.444 ± 0.064 | - | 7.674 ± 0.097 | - | 16.833 ± 0.161 | 11.965 ± 0.051 | 10.798 ± 2.437 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 7.157 ± 0.228 | - | 4.365 ± 0.099 | - | 7.220 ± 0.107 | 7.819 ± 0.771 | 6.847 ± 2.796 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 1 | `160x160` | 4.189 ± 0.023 | - | 4.182 ± 0.056 | - | 5.213 ± 0.068 | 4.333 ± 0.012 | 4.578 ± 0.065 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 4.774 ± 0.021 | - | 4.696 ± 0.031 | - | 5.780 ± 0.143 | 6.297 ± 0.167 | 5.944 ± 0.119 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 1 | `192x192` | 5.414 ± 0.022 | - | 5.362 ± 0.061 | - | 5.661 ± 0.019 | 5.462 ± 0.107 | 5.537 ± 0.022 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 6.132 ± 0.088 | - | 6.165 ± 0.363 | - | 6.408 ± 0.160 | 7.927 ± 2.643 | 7.752 ± 0.123 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 1 | `512x512` | 7.444 ± 0.108 | - | 7.470 ± 0.042 | - | 11.792 ± 0.074 | 19.371 ± 0.330 | 8.262 ± 0.063 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 6.631 ± 0.019 | - | 6.528 ± 0.035 | - | 10.390 ± 1.492 | 19.095 ± 0.985 | 7.415 ± 0.154 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `256x128` | 0.135 ± 0.002 | 0.135 ± 0.003 | unsupported | - | 0.413 ± 0.019 | 0.422 ± 0.011 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `768x384` | 2.387 ± 0.026 | 2.413 ± 0.033 | unsupported | - | 5.868 ± 0.039 | 4.686 ± 0.062 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.148 ± 0.006 | 0.149 ± 0.001 | unsupported | - | 0.299 ± 0.007 | 0.637 ± 0.033 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 1.803 ± 0.118 | 1.775 ± 0.151 | unsupported | - | 3.459 ± 0.091 | 4.961 ± 0.305 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 1 | `768x768` | 12.715 ± 0.302 | - | 13.248 ± 0.348 | - | 27.974 ± 0.152 | 19.260 ± 0.122 | 14.201 ± 2.146 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 7.748 ± 0.437 | - | 7.241 ± 0.110 | - | 13.817 ± 0.183 | 12.235 ± 0.313 | 9.111 ± 0.328 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 1 | `768x384,rhs=16` | - | 6.486 ± 0.051 | 6.408 ± 0.027 | - | 5.871 ± 0.040 | 28.964 ± 0.247 | 3.598 ± 0.078 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 4.486 ± 0.158 | 4.242 ± 0.058 | - | 3.747 ± 0.132 | 30.470 ± 0.907 | 3.298 ± 0.169 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 1 | `1024x1024` | 9.370 ± 0.111 | - | 9.163 ± 0.070 | - | 21.946 ± 0.659 | 19.301 ± 0.257 | 12.490 ± 10.687 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 7.375 ± 0.542 | - | 7.365 ± 0.097 | - | 10.432 ± 0.253 | 15.097 ± 0.650 | 22.305 ± 9.138 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 1 | `2048x2048` | 0.675 ± 0.069 | - | 0.575 ± 0.025 | - | 0.835 ± 0.022 | 15.301 ± 0.107 | 2.008 ± 0.004 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.219 ± 0.028 | - | 0.267 ± 0.024 | - | 0.812 ± 0.027 | 2.295 ± 0.242 | 2.100 ± 0.014 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 1 | `512x256` | 6.727 ± 0.157 | - | 6.624 ± 0.036 | - | 13.022 ± 0.217 | 10.531 ± 0.314 | 11.443 ± 3.466 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 7.527 ± 0.159 | - | 7.377 ± 0.069 | - | 10.543 ± 0.162 | 11.962 ± 0.735 | 11.507 ± 1.783 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 1 | `512x256` | 6.641 ± 0.183 | - | 6.669 ± 0.038 | - | 13.055 ± 0.393 | 10.363 ± 0.039 | 9.873 ± 1.653 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 7.298 ± 0.053 | - | 7.258 ± 0.064 | - | 10.521 ± 0.186 | 11.852 ± 0.408 | 11.561 ± 4.503 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `256x128` | 0.542 ± 0.010 | 0.559 ± 0.005 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `768x384` | 11.244 ± 0.436 | 10.694 ± 0.195 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.482 ± 0.006 | 0.485 ± 0.003 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 6.771 ± 0.302 | 6.567 ± 0.644 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `256x128` | 0.552 ± 0.011 | 0.558 ± 0.007 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `768x384` | 10.891 ± 0.044 | 11.205 ± 0.215 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.480 ± 0.006 | 0.494 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 6.358 ± 0.600 | 6.607 ± 0.701 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 1 | `1024x1024` | 9.452 ± 0.156 | - | 7.586 ± 0.032 | - | 16.487 ± 0.399 | 11.991 ± 0.033 | 10.635 ± 1.685 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 7.254 ± 0.247 | - | 4.342 ± 0.055 | - | 7.371 ± 0.097 | 7.337 ± 0.174 | 6.836 ± 0.598 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 1 | `768x384` | - | 22.569 ± 0.426 | 22.135 ± 0.695 | - | 38.793 ± 0.517 | 30.845 ± 0.113 | 30.584 ± 0.980 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 13.522 ± 0.125 | 13.550 ± 2.820 | - | 24.699 ± 0.902 | 28.910 ± 1.089 | 28.487 ± 8.427 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 1 | `4096x4096,rhs=64` | 13.032 ± 0.128 | - | 13.383 ± 0.244 | - | 21.749 ± 0.183 | 101.920 ± 1.939 | 15.915 ± 0.517 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 8.416 ± 0.286 | - | 8.848 ± 0.870 | - | 15.131 ± 0.232 | 90.996 ± 2.458 | 11.842 ± 0.238 | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `1024x64` | 0.045 ± 0.000 | 0.045 ± 0.000 | 0.045 ± 0.000 | 1 | 0.113 ± 0.023 | 0.107 ± 0.006 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `4096x256` | 0.735 ± 0.021 | 0.738 ± 0.011 | 0.708 ± 0.004 | 1 | 1.691 ± 0.019 | 1.004 ± 0.484 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.028 ± 0.000 | 0.028 ± 0.001 | 0.029 ± 0.001 | 1 | 0.087 ± 0.059 | 0.077 ± 0.012 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.290 ± 0.021 | 0.297 ± 0.021 | 0.295 ± 0.002 | 1 | 0.628 ± 0.007 | 0.611 ± 0.287 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `1024x64` | 0.021 ± 0.000 | 0.022 ± 0.001 | 0.067 ± 0.002 | 8 | 0.075 ± 0.011 | 0.144 ± 0.008 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `4096x256` | 0.327 ± 0.007 | 0.344 ± 0.004 | 1.095 ± 0.019 | 8 | 0.866 ± 0.015 | 1.698 ± 0.018 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.017 ± 0.000 | 0.018 ± 0.001 | 0.083 ± 0.002 | 8 | 0.057 ± 0.025 | 0.091 ± 0.001 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.157 ± 0.001 | 0.158 ± 0.002 | 0.545 ± 0.007 | 8 | 0.340 ± 0.013 | 0.681 ± 0.015 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `1024x64` | 0.076 ± 0.000 | 0.077 ± 0.000 | 0.107 ± 0.001 | 6 | 0.126 ± 0.001 | 0.125 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `4096x256` | 1.183 ± 0.014 | 1.205 ± 0.012 | 1.649 ± 0.084 | 6 | 1.857 ± 0.023 | 1.242 ± 0.052 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.035 ± 0.000 | 0.036 ± 0.000 | 0.067 ± 0.002 | 6 | 0.048 ± 0.001 | 0.084 ± 0.001 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 0.445 ± 0.007 | 0.445 ± 0.003 | 0.706 ± 0.014 | 6 | 0.650 ± 0.016 | 0.683 ± 0.020 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.075 ± 0.003 | 0.074 ± 0.004 | 0.080 ± 0.001 | 11 | 0.113 ± 0.001 | 0.120 ± 0.004 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.414 ± 0.009 | 0.449 ± 0.028 | 0.440 ± 0.009 | 11 | 1.195 ± 0.017 | 1.295 ± 0.016 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.079 ± 0.001 | 0.081 ± 0.002 | 0.085 ± 0.004 | 11 | 0.047 ± 0.001 | 0.108 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.425 ± 0.066 | 0.430 ± 0.056 | 0.435 ± 0.072 | 11 | 0.479 ± 0.012 | 0.791 ± 0.028 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.031 ± 0.003 | 0.032 ± 0.003 | 0.037 ± 0.001 | 11 | 0.143 ± 0.001 | 0.108 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.374 ± 0.010 | 0.369 ± 0.023 | 0.390 ± 0.018 | 11 | 1.567 ± 0.025 | 1.195 ± 0.024 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.066 ± 0.003 | 0.069 ± 0.002 | 0.070 ± 0.002 | 11 | 0.145 ± 0.055 | 0.100 ± 0.001 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.263 ± 0.026 | 0.270 ± 0.011 | 0.273 ± 0.008 | 11 | 1.073 ± 0.020 | 0.748 ± 0.034 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.104 ± 0.004 | 0.107 ± 0.003 | 0.110 ± 0.004 | 10 | 0.073 ± 0.001 | 0.172 ± 0.003 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.786 ± 0.012 | 0.804 ± 0.025 | 0.799 ± 0.017 | 10 | 0.971 ± 0.008 | 2.080 ± 0.043 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.101 ± 0.002 | 0.102 ± 0.003 | 0.104 ± 0.017 | 10 | 0.034 ± 0.002 | 0.155 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.541 ± 0.012 | 0.624 ± 0.008 | 0.545 ± 0.095 | 10 | 0.399 ± 0.017 | 1.230 ± 0.159 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.043 ± 0.004 | 0.045 ± 0.003 | 0.046 ± 0.000 | 10 | 0.067 ± 0.000 | 0.132 ± 0.042 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.517 ± 0.019 | 0.578 ± 0.018 | 0.564 ± 0.013 | 10 | 1.091 ± 0.024 | 1.500 ± 0.028 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.084 ± 0.005 | 0.084 ± 0.004 | 0.087 ± 0.004 | 10 | 0.071 ± 0.001 | 0.112 ± 0.001 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.345 ± 0.018 | 0.379 ± 0.008 | 0.355 ± 0.030 | 10 | 0.495 ± 0.016 | 0.847 ± 0.019 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.130 ± 0.004 | 0.134 ± 0.003 | 0.136 ± 0.000 | 11 | unsupported | 0.181 ± 0.003 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.995 ± 0.018 | 0.988 ± 0.036 | 0.993 ± 0.012 | 11 | unsupported | 2.745 ± 0.028 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.122 ± 0.002 | 0.123 ± 0.005 | 0.122 ± 0.003 | 11 | unsupported | 0.177 ± 0.007 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.722 ± 0.013 | 0.733 ± 0.011 | 0.720 ± 0.011 | 11 | unsupported | 1.515 ± 0.006 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.051 ± 0.004 | 0.052 ± 0.004 | 0.055 ± 0.002 | 11 | unsupported | 0.139 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.648 ± 0.027 | 0.652 ± 0.028 | 0.675 ± 0.039 | 11 | unsupported | 2.081 ± 0.023 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.098 ± 0.003 | 0.100 ± 0.003 | 0.106 ± 0.011 | 11 | unsupported | 0.122 ± 0.006 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.459 ± 0.144 | 0.811 ± 0.483 | 0.463 ± 0.008 | 11 | unsupported | 1.251 ± 0.069 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.000 | 3 | 0.008 ± 0.000 | 0.032 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.058 ± 0.001 | 0.059 ± 0.001 | 0.059 ± 0.001 | 3 | 0.039 ± 0.002 | 0.179 ± 0.003 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.015 ± 0.000 | 0.016 ± 0.000 | 0.016 ± 0.000 | 3 | 0.008 ± 0.000 | 0.022 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.040 ± 0.002 | 0.041 ± 0.001 | 0.040 ± 0.002 | 3 | 0.032 ± 0.010 | 0.161 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.000 | 3 | 0.008 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.054 ± 0.001 | 0.055 ± 0.001 | 0.052 ± 0.001 | 3 | 0.116 ± 0.001 | 0.097 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.015 ± 0.000 | 0.015 ± 0.000 | 0.016 ± 0.000 | 3 | 0.008 ± 0.000 | 0.017 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.048 ± 0.001 | 0.048 ± 0.002 | 0.048 ± 0.002 | 3 | 0.079 ± 0.002 | 0.071 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.039 ± 0.003 | 0.039 ± 0.003 | 0.041 ± 0.002 | 7 | 0.067 ± 0.000 | 0.122 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.220 ± 0.006 | 0.220 ± 0.005 | 0.222 ± 0.006 | 7 | 0.837 ± 0.010 | 1.265 ± 0.034 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.041 ± 0.001 | 0.043 ± 0.003 | 0.044 ± 0.001 | 7 | 0.054 ± 0.001 | 0.100 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.235 ± 0.020 | 0.234 ± 0.393 | 0.230 ± 0.023 | 7 | 0.394 ± 0.010 | 0.799 ± 0.067 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.017 ± 0.003 | 0.018 ± 0.004 | 0.019 ± 0.001 | 7 | 0.094 ± 0.001 | 0.117 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.202 ± 0.004 | 0.207 ± 0.014 | 0.212 ± 0.006 | 7 | 1.288 ± 0.073 | 1.224 ± 0.020 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.035 ± 0.003 | 0.036 ± 0.003 | 0.039 ± 0.002 | 7 | 0.122 ± 0.005 | 0.094 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.140 ± 0.017 | 0.143 ± 0.005 | 0.143 ± 0.008 | 7 | 1.473 ± 0.033 | 0.813 ± 0.105 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `1024x64` | 0.015 ± 0.000 | 0.015 ± 0.000 | 0.057 ± 0.003 | 9 | 0.060 ± 0.001 | 0.118 ± 0.004 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `4096x256` | 0.230 ± 0.004 | 0.246 ± 0.004 | 1.024 ± 0.014 | 9 | 0.849 ± 0.020 | 1.120 ± 0.191 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.015 ± 0.000 | 0.016 ± 0.001 | 0.119 ± 0.010 | 9 | 0.040 ± 0.004 | 0.082 ± 0.003 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.113 ± 0.004 | 0.116 ± 0.009 | 0.655 ± 0.023 | 9 | 0.327 ± 0.059 | 0.617 ± 0.046 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `1024x64` | 0.016 ± 0.000 | 0.016 ± 0.000 | 0.064 ± 0.001 | 10 | 0.060 ± 0.002 | 0.117 ± 0.003 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `4096x256` | 0.243 ± 0.004 | 0.261 ± 0.003 | 1.123 ± 0.028 | 10 | 0.876 ± 0.014 | 1.122 ± 0.060 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.016 ± 0.000 | 0.015 ± 0.000 | 0.134 ± 0.028 | 10 | 0.042 ± 0.002 | 0.084 ± 0.002 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.120 ± 0.005 | 0.121 ± 0.001 | 0.726 ± 0.438 | 10 | 0.326 ± 0.048 | 0.963 ± 0.296 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.023 ± 0.001 | 0.023 ± 0.001 | 0.126 ± 0.001 | 9 | 0.082 ± 0.000 | 0.172 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.342 ± 0.007 | 0.336 ± 0.004 | 0.883 ± 0.011 | 9 | 0.463 ± 0.003 | 2.056 ± 0.030 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.020 ± 0.000 | 0.020 ± 0.000 | 0.106 ± 0.001 | 9 | 0.034 ± 0.002 | 0.148 ± 0.004 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.159 ± 0.002 | 0.148 ± 0.003 | 0.695 ± 0.151 | 9 | 0.184 ± 0.005 | 1.313 ± 0.182 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.041 ± 0.001 | 0.042 ± 0.001 | 0.045 ± 0.001 | 9 | 0.115 ± 0.001 | 0.132 ± 0.001 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.539 ± 0.019 | 0.527 ± 0.005 | 0.559 ± 0.042 | 9 | 1.394 ± 0.024 | 1.415 ± 0.015 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.083 ± 0.003 | 0.084 ± 0.001 | 0.085 ± 0.002 | 9 | 0.075 ± 0.001 | 0.107 ± 0.003 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.345 ± 0.071 | 0.356 ± 0.014 | 0.365 ± 0.017 | 9 | 0.501 ± 0.008 | 0.825 ± 0.055 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `1024x64` | 0.067 ± 0.000 | 0.067 ± 0.001 | 0.077 ± 0.007 | 7 | 0.117 ± 0.001 | 0.221 ± 0.001 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `4096x256` | 1.071 ± 0.016 | 1.052 ± 0.007 | 1.199 ± 0.014 | 7 | 1.738 ± 0.011 | 2.849 ± 0.036 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.033 ± 0.000 | 0.033 ± 0.000 | 0.110 ± 0.003 | 7 | 0.069 ± 0.002 | 0.132 ± 0.022 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 0.413 ± 0.006 | 0.413 ± 0.003 | 0.690 ± 0.020 | 7 | 0.616 ± 0.050 | 1.492 ± 0.021 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.405 ± 0.008 | 0.384 ± 0.008 | 0.385 ± 0.007 | 43 | 0.192 ± 0.002 | 0.125 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 6.855 ± 0.124 | 7.078 ± 0.309 | 7.395 ± 0.061 | 49 | 3.995 ± 0.079 | 1.167 ± 0.043 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.330 ± 0.027 | 0.332 ± 0.005 | 0.331 ± 0.035 | 43 | 0.143 ± 0.005 | 0.080 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 4.570 ± 0.046 | 4.930 ± 0.136 | 4.916 ± 0.806 | 49 | 1.701 ± 0.033 | 0.635 ± 0.046 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.411 ± 0.027 | 0.404 ± 0.016 | 0.463 ± 0.123 | 43 | 0.272 ± 0.003 | 0.153 ± 0.014 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 7.572 ± 0.046 | 7.727 ± 0.096 | 7.221 ± 0.372 | 49 | 3.828 ± 0.037 | 1.861 ± 0.393 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.319 ± 0.007 | 0.328 ± 0.006 | 0.314 ± 0.004 | 43 | 0.187 ± 0.008 | 0.098 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 4.751 ± 1.462 | 4.763 ± 0.408 | 4.684 ± 0.503 | 49 | 1.823 ± 0.146 | 0.968 ± 0.069 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 1 | `33554432` | 19.132 ± 0.321 | - | unsupported | - | 19.022 ± 0.168 | - | 18.969 ± 0.216 | 66.768 ± 1.224 |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 17.480 ± 0.248 | - | unsupported | - | 16.778 ± 0.127 | - | 20.627 ± 0.685 | 28.785 ± 2.980 |
| cpu/output_reuse | `conj_into` | - | c64 | 1 | `16777216` | 13.005 ± 0.091 | - | unsupported | - | 12.725 ± 0.253 | - | 12.652 ± 0.060 | 13.030 ± 0.036 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 11.987 ± 0.233 | - | unsupported | - | 11.759 ± 0.050 | - | 14.575 ± 0.487 | 15.182 ± 4.451 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 1 | `33554432` | 12.131 ± 0.090 | - | unsupported | - | 19.820 ± 8.566 | - | 11.959 ± 0.073 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 12.001 ± 0.379 | - | unsupported | - | 11.764 ± 0.189 | - | 12.885 ± 0.489 | - |
| cpu/output_reuse | `div_into` | - | f64 | 1 | `33554432` | 19.266 ± 0.543 | - | unsupported | - | 21.483 ± 9.111 | - | 19.102 ± 0.196 | 64.937 ± 0.720 |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 18.607 ± 8.621 | - | unsupported | - | 17.317 ± 0.300 | - | 19.165 ± 0.561 | 28.878 ± 0.391 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 1 | `1024x1024` | 16.883 ± 0.366 | - | unsupported | - | 36.018 ± 0.592 | - | 20.039 ± 0.262 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 9.853 ± 0.136 | - | unsupported | - | 17.881 ± 0.179 | - | 10.781 ± 0.113 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 1 | `1024x1024` | 17.993 ± 0.392 | - | unsupported | - | 36.571 ± 0.636 | - | 20.071 ± 0.144 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 9.826 ± 0.032 | - | unsupported | - | 17.797 ± 0.378 | - | 10.413 ± 0.073 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 1 | `33554432` | 19.079 ± 0.124 | - | unsupported | - | 19.219 ± 0.220 | - | 19.214 ± 0.300 | 66.938 ± 1.172 |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 17.748 ± 0.959 | - | unsupported | - | 17.270 ± 0.636 | - | 20.172 ± 5.578 | 28.203 ± 1.892 |
| cpu/output_reuse | `neg_into` | - | f64 | 1 | `33554432` | 13.526 ± 0.738 | - | unsupported | - | 12.787 ± 0.159 | - | 12.738 ± 0.310 | 55.872 ± 1.359 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 12.505 ± 0.575 | - | unsupported | - | 11.740 ± 0.557 | - | 14.880 ± 0.258 | 19.613 ± 0.827 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `256x256,rhs=16` | 0.238 ± 0.001 | unsupported | unsupported | - | 0.557 ± 0.007 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `768x768,rhs=16` | 3.703 ± 0.075 | unsupported | unsupported | - | 8.368 ± 0.086 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.234 ± 0.006 | unsupported | unsupported | - | 0.331 ± 0.008 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 2.448 ± 0.042 | unsupported | unsupported | - | 4.205 ± 0.050 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 1 | `33554432` | 19.117 ± 0.236 | - | unsupported | - | 19.100 ± 0.108 | - | 19.255 ± 0.083 | 67.730 ± 1.755 |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 17.421 ± 0.193 | - | unsupported | - | 16.785 ± 0.530 | - | 20.859 ± 1.026 | 28.306 ± 0.587 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 1 | `8192x1 -> 8192x4096` | 79.004 ± 0.837 | - | 0.001 ± 0.000 | - | 78.209 ± 0.458 | 78.724 ± 10.749 | 99.240 ± 1.841 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 30.726 ± 0.539 | - | 0.001 ± 0.000 | - | 25.005 ± 11.962 | 41.738 ± 1.073 | 99.486 ± 4.284 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 1 | `33554432` | 45.086 ± 0.575 | - | 45.039 ± 0.597 | - | 49.747 ± 0.740 | 51.489 ± 2.097 | 52.132 ± 0.779 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 16.596 ± 0.946 | - | 16.914 ± 7.701 | - | 16.850 ± 0.369 | 27.550 ± 0.625 | 52.575 ± 7.488 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 1 | `8192 -> 8192x8192` | 154.573 ± 3.716 | - | 154.183 ± 0.303 | - | 158.325 ± 1.587 | 156.444 ± 1.899 | 190.352 ± 4.637 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 47.608 ± 1.204 | - | 47.672 ± 0.349 | - | 48.397 ± 2.510 | 85.701 ± 0.982 | 194.044 ± 31.902 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 1 | `8388608x2x2 -> 8388608x2` | 42.005 ± 0.781 | - | 42.190 ± 0.361 | - | 59.666 ± 1.090 | 43.591 ± 0.149 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 14.454 ± 0.241 | - | 14.058 ± 0.615 | - | 19.783 ± 0.661 | 24.301 ± 0.599 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 1 | `33554432 -> 8192x4096` | 99.086 ± 0.570 | - | 0.001 ± 0.000 | - | 84.885 ± 1.310 | 90.307 ± 1.695 | 118.837 ± 0.553 | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 29.506 ± 0.417 | - | 0.001 ± 0.000 | - | 30.386 ± 12.267 | 33.271 ± 1.351 | 123.065 ± 0.920 | - |
| cpu/structural_shape | `transpose` | - | f64 | 1 | `4096x4096` | 65.233 ± 1.822 | - | 0.001 ± 0.000 | - | 51.581 ± 0.808 | 52.200 ± 1.250 | 140.168 ± 9.112 | 96.744 ± 2.119 |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 22.991 ± 0.533 | - | 0.001 ± 0.000 | - | 52.632 ± 0.461 | 28.586 ± 1.014 | 135.658 ± 2.099 | 39.589 ± 2.268 |
| cpu/structural_shape | `tril` | - | f64 | 1 | `4096x4096` | 43.730 ± 0.624 | - | 42.708 ± 0.461 | - | 50.205 ± 8.361 | 46.756 ± 1.034 | 61.507 ± 0.960 | - |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 14.741 ± 0.184 | - | 14.712 ± 0.036 | - | 16.979 ± 5.248 | 26.117 ± 2.877 | 62.804 ± 0.458 | - |
| cpu/structural_shape | `triu` | - | f64 | 1 | `4096x4096` | 42.181 ± 0.569 | - | 42.232 ± 0.615 | - | 47.573 ± 1.129 | 47.622 ± 2.468 | 61.579 ± 0.989 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 15.180 ± 0.562 | - | 14.950 ± 0.266 | - | 15.793 ± 1.488 | 25.715 ± 0.481 | 66.663 ± 15.019 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 1 | `33554432 -> 8192x4096` | 0.001 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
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
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 8 | 5 | 5 | 1 (4) | 0 | 1 |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 8 | 5 | 5 | 1 (4) | 0 | 1 |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 8 | 5 | 5 | 1 (4) | 0 | 1 |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 8 | 5 | 5 | 1 (4) | 0 | 1 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 6 | 6 | 6 | 1 (8) | 1 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 6 | 6 | 6 | 1 (8) | 1 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 6 | 6 | 6 | 1 (8) | 1 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 6 | 6 | 6 | 1 (8) | 1 | 0 |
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
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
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
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 4.757755 | 297359.69 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 2.379048 | 148690.50 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 2.331185 | 145699.06 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 3.383888 | 211493.00 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.325428 | 145339.25 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.375083 | 148442.69 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 4.275916 | 267244.75 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 1.517725 | 94857.81 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 1.569984 | 98124.00 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 2.884142 | 180258.88 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.098014 | 131125.88 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.046416 | 127901.00 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 11.459911 | 716244.44 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 10.727393 | 670462.06 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 3.995235 | 249702.19 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 4.173074 | 260817.12 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 18.633479 | 1164592.44 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 13.315988 | 832249.25 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 8.329363 | 520585.19 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 8.659081 | 541192.56 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 6.758849 | 422428.06 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 6.605858 | 412866.12 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 2.163954 | 135247.12 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 2.166238 | 135389.88 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 74.971644 | 4685727.75 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 93.894431 | 5868401.94 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 38.184805 | 2386550.31 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 38.600014 | 2412500.88 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 10.198605 | 637412.81 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 4.786991 | 299186.94 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 2.374793 | 148424.56 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 2.378639 | 148664.94 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 79.376941 | 4961058.81 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 55.338166 | 3458635.38 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 28.842609 | 1802663.06 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 28.398617 | 1774913.56 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 8.672103 | 542006.44 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 8.951937 | 559496.06 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 179.904171 | 11244010.69 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 171.106266 | 10694141.62 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 7.709084 | 481817.75 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 7.752619 | 484538.69 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 108.341832 | 6771364.50 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 105.066556 | 6566659.75 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 8.829352 | 551834.50 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 8.924816 | 557801.00 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 174.250936 | 10890683.50 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 179.281910 | 11205119.38 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 7.678528 | 479908.00 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 7.905551 | 494096.94 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 101.734475 | 6358404.69 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 105.717551 | 6607346.94 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.833162 | 106768.16 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.251015 | 113297.11 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.866225 | 44784.77 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.866475 | 44788.67 |
| erf | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.876531 | 44945.80 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 8.029152 | 1003644.00 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 13.524009 | 1690501.12 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.879833 | 734979.12 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.907844 | 738480.50 |
| erf | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 5.660932 | 707616.50 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.949005 | 77328.20 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.555244 | 86800.69 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.780323 | 27817.55 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.783809 | 27872.02 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.856729 | 29011.39 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.884838 | 610604.75 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.020625 | 627578.12 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.321421 | 290177.62 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.373451 | 296681.38 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.356946 | 294618.25 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.247837 | 144497.45 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.783477 | 74741.83 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.336341 | 20880.33 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.379677 | 21557.45 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.316158 | 67439.97 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.585672 | 1698209.00 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.924591 | 865573.88 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.614614 | 326826.75 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.752372 | 344046.50 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 8.759898 | 1094987.25 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.813277 | 90832.45 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.646186 | 56971.66 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.092583 | 17071.61 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.129929 | 17655.14 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.338736 | 83417.75 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.451405 | 681425.62 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.721327 | 340165.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.257993 | 157249.12 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.265785 | 158223.12 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.359715 | 544964.38 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.005126 | 125080.09 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.075133 | 126173.95 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.894182 | 76471.59 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.926340 | 76974.06 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 6.820555 | 106571.17 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.937871 | 1242233.88 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.857239 | 1857154.88 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.466176 | 1183272.00 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.638697 | 1204837.12 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.193213 | 1649151.62 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.404083 | 84438.80 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.082564 | 48165.06 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.240319 | 35004.98 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.284607 | 35696.98 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.294276 | 67098.06 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.461721 | 682715.12 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.197713 | 649714.12 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.557742 | 444717.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.561768 | 445221.00 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.646572 | 705821.50 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.691000 | 120171.88 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.233318 | 113020.59 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.798647 | 74978.86 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.739858 | 74060.28 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.112131 | 79877.05 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.362029 | 1295253.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.557650 | 1194706.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.308979 | 413622.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.592262 | 449032.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.517458 | 439682.25 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.914077 | 108032.45 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.001792 | 46903.00 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.072093 | 79251.45 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.166045 | 80719.45 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.412548 | 84571.06 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.325918 | 790739.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.834171 | 479271.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.396658 | 424582.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.436669 | 429583.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.480616 | 435077.00 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.905622 | 107900.34 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.176673 | 143385.52 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.953425 | 30522.27 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.053004 | 32078.19 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.345757 | 36652.45 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.557122 | 1194640.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.538015 | 1567251.88 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.990643 | 373830.38 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.955961 | 369495.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.117017 | 389627.12 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.374752 | 99605.50 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.302643 | 145353.80 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.223710 | 65995.47 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.441900 | 69404.69 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.488590 | 70134.22 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.981998 | 747749.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.581993 | 1072749.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.107739 | 263467.38 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.156974 | 269621.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.180528 | 272566.00 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.004455 | 171944.61 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.657116 | 72767.44 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.682887 | 104420.11 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.870902 | 107357.84 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 7.057853 | 110278.95 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.643591 | 2080448.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.770202 | 971275.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.284290 | 785536.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.429542 | 803692.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 6.395149 | 799393.62 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.940205 | 155315.70 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.197655 | 34338.36 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.488095 | 101376.48 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.543580 | 102243.44 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.681168 | 104393.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.841305 | 1230163.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.188634 | 398579.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.331733 | 541466.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.988287 | 623535.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.363280 | 545410.00 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.460184 | 132190.38 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.268757 | 66699.33 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.769448 | 43272.62 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.864472 | 44757.38 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.954879 | 46169.98 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.002536 | 1500317.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.726932 | 1090866.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.136071 | 517008.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.627091 | 578386.38 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.512496 | 564062.00 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.173820 | 112090.94 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.537264 | 70894.75 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.356604 | 83696.94 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.345677 | 83526.20 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.591690 | 87370.16 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.776980 | 847122.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.962774 | 495346.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.758002 | 344750.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.032748 | 379093.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.842079 | 355259.88 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.579746 | 180933.53 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.346313 | 130411.14 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 8.567217 | 133862.77 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 8.697504 | 135898.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 21.957313 | 2744664.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.962220 | 995277.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.905273 | 988159.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.941188 | 992648.50 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.345255 | 177269.61 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.780000 | 121562.50 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.860892 | 122826.44 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.824367 | 122255.73 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 12.120862 | 1515107.75 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.775958 | 721994.75 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.862329 | 732791.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.763059 | 720382.38 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.886499 | 138851.55 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.257106 | 50892.28 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.356286 | 52441.97 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.532363 | 55193.17 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.647781 | 2080972.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.182328 | 647791.00 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.214878 | 651859.75 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 5.400140 | 675017.50 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.779586 | 121556.03 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.273851 | 98028.92 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.413042 | 100203.78 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.780768 | 105949.50 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.011502 | 1251437.75 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.671203 | 458900.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.484499 | 810562.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.701149 | 462643.62 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.059918 | 32186.22 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.485886 | 7591.97 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.504964 | 7890.06 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.515500 | 8054.69 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.553677 | 8651.20 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.430505 | 178813.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.315548 | 39443.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.467907 | 58488.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.469200 | 58650.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.472030 | 59003.75 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.377914 | 21529.91 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.501108 | 7829.81 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.971810 | 15184.53 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.049657 | 16400.89 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.018891 | 15920.17 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.285244 | 160655.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.256037 | 32004.63 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.320876 | 40109.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.331541 | 41442.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.320936 | 40117.00 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.560041 | 24375.64 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.501260 | 7832.19 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.380316 | 5942.44 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.419705 | 6557.89 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.420767 | 6574.48 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 0.773771 | 96721.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.931902 | 116487.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.431248 | 53906.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.439000 | 54875.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.414472 | 51809.00 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.085401 | 16959.39 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.539926 | 8436.34 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.941725 | 14714.45 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.950538 | 14852.16 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.000554 | 15633.66 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.569021 | 71127.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.628922 | 78615.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.381818 | 47727.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.387146 | 48393.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.380726 | 47590.75 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.810070 | 122032.34 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.281096 | 66892.12 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.467932 | 38561.44 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.505929 | 39155.14 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.635997 | 41187.45 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.119412 | 1264926.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.696726 | 837090.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.761869 | 220233.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.758303 | 219787.88 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 1.776300 | 222037.50 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.407401 | 100115.64 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.477431 | 54334.86 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.627906 | 41061.03 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.741136 | 42830.25 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.832305 | 44254.77 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.393369 | 799171.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.152159 | 394019.88 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.879964 | 234995.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.869218 | 233652.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.842508 | 230313.50 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.505659 | 117275.92 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.013400 | 93959.38 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.103870 | 17247.97 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.133094 | 17704.59 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.194016 | 18656.50 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.788051 | 1223506.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.306715 | 1288339.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.619731 | 202466.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.655787 | 206973.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 1.699724 | 212465.50 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.035749 | 94308.58 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.835864 | 122435.38 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.247069 | 35110.45 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.331617 | 36431.52 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.490337 | 38911.52 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.501283 | 812660.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 11.784657 | 1473082.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.116008 | 139501.00 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.142438 | 142804.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.145053 | 143131.62 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.583408 | 118490.75 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.824173 | 59752.70 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.964328 | 15067.62 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.956626 | 14947.28 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.633986 | 56781.03 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 8.956716 | 1119589.50 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.790588 | 848823.50 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.839993 | 229999.12 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.968707 | 246088.38 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 8.193421 | 1024177.63 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.254081 | 82095.02 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.568956 | 40139.94 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.948715 | 14823.67 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.020104 | 15939.12 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.629201 | 119206.27 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.933852 | 616731.50 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.613965 | 326745.62 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.907623 | 113452.88 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.929336 | 116167.00 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.238776 | 654847.00 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.489336 | 117020.88 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.847429 | 60116.08 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.000383 | 15630.98 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.017018 | 15890.91 |
| silu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.113451 | 64272.67 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 8.973712 | 1121714.00 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.004752 | 875594.00 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.942247 | 242780.88 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.087406 | 260925.75 |
| silu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 8.980221 | 1122527.62 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.400238 | 84378.72 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.686164 | 41971.31 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.994084 | 15532.56 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.960813 | 15012.70 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 8.592929 | 134264.52 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.704328 | 963041.00 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.606564 | 325820.50 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.962036 | 120254.50 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.971500 | 121437.50 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.808938 | 726117.25 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.976924 | 171514.44 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.242963 | 81921.30 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.445927 | 22592.61 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.452086 | 22688.84 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 8.073911 | 126154.86 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.450748 | 2056343.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 3.703370 | 462921.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.732811 | 341601.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.691597 | 336449.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.065973 | 883246.62 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.474650 | 148041.41 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.203073 | 34423.02 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.285655 | 20088.36 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.298364 | 20286.94 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.769121 | 105767.52 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.505800 | 1313225.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.472507 | 184063.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.273326 | 159165.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.183270 | 147908.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.561183 | 695147.88 |
| softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.445472 | 131960.50 |
| softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.379931 | 115311.42 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.624980 | 41015.31 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.689948 | 42030.44 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.891313 | 45176.77 |
| softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.320754 | 1415094.25 |
| softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.153818 | 1394227.25 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.312481 | 539060.12 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.218337 | 527292.12 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.474999 | 559374.88 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.821908 | 106592.31 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.784267 | 74754.17 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.289121 | 82642.52 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.359077 | 83735.58 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.465919 | 85404.98 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.597339 | 824667.38 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.004908 | 500613.50 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.757491 | 344686.38 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.849691 | 356211.38 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.919306 | 364913.25 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.150236 | 221097.44 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.487523 | 116992.55 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.278090 | 66845.16 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.257049 | 66516.39 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.950948 | 77358.56 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 22.794480 | 2849310.00 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 13.904034 | 1738004.25 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.568910 | 1071113.75 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.414606 | 1051825.75 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.590614 | 1198826.75 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.417782 | 131527.84 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.395440 | 68678.75 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.113898 | 33029.66 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.111995 | 32999.92 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.016634 | 109634.91 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.935332 | 1491916.50 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.928696 | 616087.00 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.306903 | 413362.88 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.300824 | 412603.00 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.523015 | 690376.88 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.030605 | 125478.20 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 12.261066 | 191579.16 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 25.934572 | 405227.69 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 24.594455 | 384288.36 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 24.641256 | 385019.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.334104 | 1166763.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 31.956755 | 3994594.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 54.841989 | 6855248.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 56.621041 | 7077630.12 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 59.157639 | 7394704.88 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.140756 | 80324.31 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.177845 | 143403.83 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 21.145930 | 330405.16 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 21.225671 | 331651.11 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 21.162905 | 330670.39 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.077169 | 634646.12 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 13.607165 | 1700895.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 36.558666 | 4569833.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 39.440366 | 4930045.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 39.324170 | 4915521.25 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.811881 | 153310.64 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 17.379410 | 271553.28 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 26.294517 | 410851.83 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 25.840951 | 403764.86 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 29.619996 | 462812.44 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.891703 | 1861462.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 30.627661 | 3828457.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 60.577897 | 7572237.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 61.817803 | 7727225.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 57.766125 | 7220765.62 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.283464 | 98179.12 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.968716 | 187011.19 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 20.417588 | 319024.81 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 21.011937 | 328311.52 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 20.124644 | 314447.56 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.743903 | 967987.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 14.583843 | 1822980.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 38.010533 | 4751316.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 38.107490 | 4763436.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 37.474722 | 4684340.25 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 8.914906 | 557181.62 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 3.810414 | 238150.88 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 133.888913 | 8368057.06 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 59.242453 | 3702653.31 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 5.289402 | 330587.62 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 3.747430 | 234214.38 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 67.277488 | 4204843.00 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 39.160580 | 2447536.25 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.013701 | 856.31 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001522 | 95.12 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.014272 | 892.00 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001433 | 89.56 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.012789 | 799.31 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.008052 | 503.25 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000180 | 11.25 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.013110 | 819.38 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.007782 | 486.38 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000140 | 8.75 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.013481 | 842.56 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.006990 | 436.88 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000410 | 25.62 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.013580 | 848.75 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.006871 | 429.44 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000070 | 4.38 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.012669 | 791.81 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.004758 | 297.38 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000070 | 4.38 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.012869 | 804.31 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.004287 | 267.94 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=4, shape=`2048x1536`): `tenferro-direct` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 5.875 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 14.6x faster than the slowest successful cell (`julia-base`, 50.812 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 14.5x faster than the slowest successful cell (`julia-base`, 50.812 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 16.5x faster than the slowest successful cell (`julia-base`, 41.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 16.6x faster than the slowest successful cell (`julia-base`, 41.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 12.6x faster than the slowest successful cell (`julia-base`, 47.524 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 12.6x faster than the slowest successful cell (`julia-base`, 47.524 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 13.6x faster than the slowest successful cell (`julia-base`, 27.262 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 13.4x faster than the slowest successful cell (`julia-base`, 27.262 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `pytorch-cpu` is 10.4x faster than the slowest successful cell (`julia-base`, 94.145 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=1, shape=`8388608`): `tenferro-direct` is 12.8x faster than the slowest successful cell (`jax-cpu`, 80.083 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=1, shape=`8388608`): `tenferro-trace` is 12.8x faster than the slowest successful cell (`jax-cpu`, 80.083 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 15.9x faster than the slowest successful cell (`julia-base`, 44.632 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 15.8x faster than the slowest successful cell (`julia-base`, 44.632 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=1, shape=`1048576+1048576`): `pytorch-cpu` is 12.4x faster than the slowest successful cell (`julia-base`, 5.513 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 22.8x faster than the slowest successful cell (`julia-base`, 5.768 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 24.5x faster than the slowest successful cell (`julia-base`, 5.768 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 24.1x faster than the slowest successful cell (`julia-base`, 5.768 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `jax-cpu` is 24.9x faster than the slowest successful cell (`julia-base`, 12.223 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `pytorch-cpu` is 24.0x faster than the slowest successful cell (`julia-base`, 12.223 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `tenferro-direct` is 19.1x faster than the slowest successful cell (`julia-base`, 12.223 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `tenferro-trace` is 19.2x faster than the slowest successful cell (`julia-base`, 12.223 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 10.6x faster than the slowest successful cell (`julia-base`, 4.665 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`julia-base`, 4.665 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=1, shape=`2097152`): `jax-cpu` is 12.1x faster than the slowest successful cell (`julia-base`, 6.218 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=1, shape=`2097152`): `pytorch-cpu` is 12.4x faster than the slowest successful cell (`julia-base`, 6.218 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=1, shape=`2097152`): `tenferro-direct` is 11.1x faster than the slowest successful cell (`julia-base`, 6.218 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=1, shape=`2097152`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`julia-base`, 6.218 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 15.6x faster than the slowest successful cell (`julia-base`, 4.785 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 21.6x faster than the slowest successful cell (`julia-base`, 4.785 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 21.8x faster than the slowest successful cell (`julia-base`, 4.785 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 19.9x faster than the slowest successful cell (`julia-base`, 4.785 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 8326.6x faster than the slowest successful cell (`julia-base`, 7.169 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 12.1x faster than the slowest successful cell (`julia-base`, 7.425 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 12.8x faster than the slowest successful cell (`julia-base`, 7.425 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 6501.5x faster than the slowest successful cell (`julia-base`, 7.425 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 12.3x faster than the slowest successful cell (`jax-cpu`, 0.025 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 15.6x faster than the slowest successful cell (`jax-cpu`, 0.023 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 11.3x faster than the slowest successful cell (`jax-cpu`, 0.025 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `pytorch-cpu` is 18.3x faster than the slowest successful cell (`jax-cpu`, 15.301 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 22.7x faster than the slowest successful cell (`jax-cpu`, 15.301 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 26.6x faster than the slowest successful cell (`jax-cpu`, 15.301 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`jax-cpu`, 2.295 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-direct` is 10.8x faster than the slowest successful cell (`jax-cpu`, 90.996 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`jax-cpu`, 90.996 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 1.473 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-eager` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 1.473 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 1.473 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 84748.3x faster than the slowest successful cell (`julia-base`, 99.240 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 86359.5x faster than the slowest successful cell (`julia-base`, 99.486 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 128890.3x faster than the slowest successful cell (`julia-base`, 118.837 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 107856.8x faster than the slowest successful cell (`julia-base`, 123.065 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 166470.5x faster than the slowest successful cell (`julia-base`, 140.168 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 136751.9x faster than the slowest successful cell (`julia-base`, 135.658 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 114.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 74.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 93.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 32.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 198.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 201.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 19476.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 194.8x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 14683.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 36.7x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 229236.1 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2292.4x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 233016.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 582.5x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 291144.7 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2911.4x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 235263.3 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 588.2x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 159403.5 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1594.0x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 135300.1 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 338.3x faster than the bound.
