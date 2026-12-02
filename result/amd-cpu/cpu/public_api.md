# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261202_184045/run.yaml`
- Timestamp: `2026-12-02T18:40:45.725960+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261202_184045`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

## CPU Information

- Model: `Intel(R) Xeon(R) 6973P-C`
- Vendor: `GenuineIntel`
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

- CSV: `data/results/amd-cpu/cpu/public_api/20261202_184045/cpu_public_api_t1_20261202_184045.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261202_184045/cpu_public_api_t4_20261202_184045.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 1 | `448x448` | 2.486 ± 0.068 | - | 2.520 ± 0.070 | 2.786 ± 0.057 | 3.438 ± 0.120 | 3.675 ± 1.566 | - |
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 1.845 ± 0.048 | - | 1.827 ± 0.060 | 1.441 ± 0.051 | 2.993 ± 0.347 | 2.631 ± 1.920 | - |
| cpu/complex | `conj` | c64 | 1 | `16777216` | 96.084 ± 3.767 | - | 93.607 ± 2.305 | 97.941 ± 2.208 | 92.970 ± 0.490 | 99.203 ± 2.544 | 109.197 ± 3.355 |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 35.821 ± 1.289 | - | 35.605 ± 1.136 | 34.636 ± 0.619 | 51.851 ± 0.775 | 97.954 ± 0.241 | 43.825 ± 7.481 |
| cpu/complex | `div` | c64 | 1 | `8388608` | 128.083 ± 1.056 | - | 124.867 ± 0.527 | 135.574 ± 0.822 | 135.994 ± 3.131 | 123.552 ± 1.683 | 135.402 ± 2.598 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 32.861 ± 1.409 | - | 30.800 ± 0.210 | 25.492 ± 0.359 | 69.036 ± 0.072 | 129.378 ± 2.730 | 40.494 ± 2.697 |
| cpu/complex | `dot_general` | c64 | 1 | `640x640` | 22.521 ± 0.661 | - | 22.829 ± 0.470 | 20.390 ± 1.744 | 65.507 ± 1.633 | 25.328 ± 0.776 | - |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 12.154 ± 0.675 | - | 12.534 ± 0.408 | 10.686 ± 0.358 | 33.703 ± 0.653 | 14.080 ± 0.560 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 1 | `640x640` | 25.274 ± 1.141 | - | unsupported | 21.215 ± 0.828 | 71.019 ± 3.296 | 25.653 ± 2.788 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 12.962 ± 0.593 | - | unsupported | 12.146 ± 0.950 | 34.290 ± 0.695 | 15.645 ± 2.538 | - |
| cpu/complex | `eig` | c64 | 1 | `112x112` | 5.817 ± 0.057 | - | 5.796 ± 0.068 | 9.814 ± 0.163 | 8.900 ± 0.130 | 8.921 ± 0.104 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 7.662 ± 0.058 | - | 8.757 ± 0.285 | 8.945 ± 0.143 | 12.305 ± 0.421 | 13.461 ± 0.405 | - |
| cpu/complex | `exp` | c64 | 1 | `4194304` | 47.375 ± 3.513 | - | 42.798 ± 5.264 | 90.508 ± 3.319 | 82.499 ± 2.279 | 63.038 ± 12.078 | 61.941 ± 1.303 |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 20.052 ± 0.416 | - | 19.836 ± 0.496 | 33.430 ± 1.609 | 39.285 ± 0.456 | 65.591 ± 2.876 | 26.717 ± 6.714 |
| cpu/complex | `log` | c64 | 1 | `4194304` | 74.319 ± 2.743 | - | 74.647 ± 1.796 | 116.668 ± 1.705 | 158.020 ± 8.432 | 88.541 ± 5.374 | 92.919 ± 17.636 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 34.604 ± 2.733 | - | 32.809 ± 1.938 | 43.520 ± 3.489 | 60.157 ± 1.803 | 91.416 ± 2.990 | 42.338 ± 10.317 |
| cpu/complex | `mul` | c64 | 1 | `8388608` | 56.579 ± 1.474 | - | 56.207 ± 0.567 | 59.832 ± 2.487 | 57.075 ± 0.273 | 59.144 ± 4.037 | 61.376 ± 0.762 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 21.826 ± 0.372 | - | 21.911 ± 1.154 | 20.364 ± 0.428 | 30.863 ± 0.386 | 58.418 ± 0.722 | 26.198 ± 1.364 |
| cpu/complex | `norm_fro` | c64 | 1 | `2048x1536` | 1.981 ± 0.098 | - | 15.691 ± 1.963 | 13.848 ± 3.806 | 11.197 ± 1.172 | 2.746 ± 0.821 | - |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 0.882 ± 0.007 | - | 5.713 ± 0.591 | 6.083 ± 0.333 | 2.625 ± 1.073 | 2.352 ± 0.201 | - |
| cpu/complex | `qr` | c64 | 1 | `256x256` | 4.492 ± 0.050 | - | 4.163 ± 0.022 | 4.326 ± 0.023 | 5.047 ± 0.034 | 5.746 ± 0.056 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 2.861 ± 0.083 | - | 2.792 ± 0.057 | 2.933 ± 0.101 | 5.963 ± 0.118 | 5.241 ± 0.058 | - |
| cpu/complex | `solve` | c64 | 1 | `384x384,rhs=8` | 2.833 ± 0.029 | - | 3.098 ± 0.104 | 2.990 ± 0.040 | 4.244 ± 0.039 | 3.648 ± 0.056 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 2.562 ± 0.057 | - | 2.597 ± 0.579 | 1.968 ± 0.067 | 2.900 ± 0.091 | 2.788 ± 0.138 | - |
| cpu/complex | `svd` | c64 | 1 | `160x160` | 5.034 ± 0.101 | - | 4.962 ± 0.086 | 3.409 ± 0.091 | 4.419 ± 0.056 | 4.461 ± 0.061 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 4.846 ± 0.067 | - | 5.103 ± 0.068 | 3.363 ± 0.063 | 5.941 ± 0.103 | 5.968 ± 0.210 | - |
| cpu/complex | `tensordot` | c64 | 1 | `640x640` | 23.116 ± 0.470 | - | 22.964 ± 0.313 | 21.132 ± 1.211 | 65.663 ± 1.145 | 24.316 ± 1.062 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 12.252 ± 0.562 | - | 11.559 ± 0.557 | 11.659 ± 0.269 | 33.971 ± 1.198 | 13.625 ± 1.075 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 1 | `1024x1024` | 24.657 ± 0.937 | - | unsupported | 24.498 ± 0.403 | 53.514 ± 0.325 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 13.867 ± 0.441 | - | unsupported | 11.933 ± 0.258 | 26.408 ± 0.208 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 1 | `33554432` | 97.899 ± 2.422 | - | 98.530 ± 2.062 | 99.301 ± 4.290 | 96.376 ± 0.610 | 98.917 ± 1.364 | 111.505 ± 1.545 |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 35.992 ± 0.887 | - | 34.753 ± 0.948 | 34.754 ± 3.193 | 55.761 ± 1.394 | 103.536 ± 4.774 | 46.416 ± 0.997 |
| cpu/elementwise_reduction | `add` | f64 | 1 | `33554432` | 107.449 ± 1.145 | - | 109.138 ± 6.267 | 119.034 ± 0.840 | 130.163 ± 9.452 | 112.487 ± 8.614 | 124.930 ± 0.607 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 42.800 ± 1.329 | - | 43.233 ± 0.902 | 42.248 ± 1.474 | 68.449 ± 0.449 | 110.981 ± 7.503 | 51.391 ± 2.209 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 1 | `4194304` | 35.004 ± 0.327 | - | 45.633 ± 1.392 | 61.597 ± 0.160 | 49.686 ± 2.909 | 47.958 ± 3.311 | 53.376 ± 4.556 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 7.032 ± 0.204 | - | 18.264 ± 0.190 | 20.872 ± 0.807 | 22.980 ± 0.753 | 48.939 ± 5.234 | 25.064 ± 5.807 |
| cpu/elementwise_reduction | `clamp` | f64 | 1 | `8388608` | 15.140 ± 0.255 | - | 15.708 ± 0.390 | 33.180 ± 1.048 | 35.187 ± 1.173 | 32.161 ± 3.325 | 36.273 ± 3.062 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 6.523 ± 0.335 | - | 7.515 ± 0.460 | 11.734 ± 0.530 | 19.417 ± 0.405 | 34.910 ± 4.338 | 12.550 ± 5.735 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 1 | `33554432` | 33.205 ± 0.453 | - | 33.157 ± 0.205 | 56.515 ± 1.156 | 47.291 ± 1.499 | 31.042 ± 0.422 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 16.477 ± 3.104 | - | 16.406 ± 0.195 | 19.970 ± 0.174 | 22.542 ± 0.159 | 29.838 ± 0.068 | - |
| cpu/elementwise_reduction | `cos` | f64 | 1 | `8388608` | 18.595 ± 0.374 | - | 18.021 ± 0.721 | 32.556 ± 0.192 | 64.023 ± 1.414 | 50.602 ± 3.261 | 52.171 ± 3.443 |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 6.017 ± 0.146 | - | 6.216 ± 0.140 | 10.655 ± 0.270 | 33.420 ± 0.292 | 51.816 ± 5.258 | 21.962 ± 10.567 |
| cpu/elementwise_reduction | `div` | f64 | 1 | `33554432` | 108.136 ± 2.031 | - | 109.063 ± 0.727 | 111.743 ± 3.095 | 144.886 ± 4.028 | 118.981 ± 2.278 | 126.579 ± 1.391 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 41.750 ± 0.711 | - | 41.406 ± 0.970 | 41.311 ± 0.880 | 77.041 ± 0.877 | 120.040 ± 6.059 | 55.494 ± 5.083 |
| cpu/elementwise_reduction | `exp` | f64 | 1 | `8388608` | 14.255 ± 0.823 | - | 15.614 ± 0.733 | 28.448 ± 1.167 | 48.421 ± 0.356 | 48.921 ± 4.842 | 56.300 ± 7.370 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 4.080 ± 0.154 | - | 4.135 ± 0.083 | 9.184 ± 0.193 | 22.967 ± 1.637 | 53.844 ± 6.752 | 21.821 ± 8.041 |
| cpu/elementwise_reduction | `expm1` | f64 | 1 | `4194304` | 20.704 ± 8.220 | - | 13.259 ± 12.020 | 32.637 ± 0.241 | 17.415 ± 0.872 | 27.333 ± 3.636 | 29.021 ± 6.387 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 4.568 ± 0.316 | - | 4.332 ± 0.138 | 8.032 ± 0.729 | 10.952 ± 1.753 | 25.295 ± 5.292 | 11.152 ± 5.691 |
| cpu/elementwise_reduction | `log` | f64 | 1 | `8388608` | 37.650 ± 1.406 | - | 44.143 ± 1.000 | 31.419 ± 0.446 | 59.832 ± 0.282 | 62.322 ± 6.412 | 66.922 ± 6.774 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 6.525 ± 0.136 | - | 6.477 ± 0.198 | 10.285 ± 0.184 | 32.913 ± 0.508 | 64.304 ± 6.287 | 25.372 ± 9.995 |
| cpu/elementwise_reduction | `log1p` | f64 | 1 | `4194304` | 8.579 ± 1.558 | - | 8.506 ± 2.800 | 28.836 ± 0.417 | 37.086 ± 1.756 | 32.320 ± 2.868 | 32.720 ± 4.780 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 2.823 ± 0.020 | - | 2.872 ± 0.034 | 7.061 ± 0.206 | 19.465 ± 0.528 | 29.469 ± 5.506 | 12.961 ± 5.490 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 1 | `1024x64` | 0.171 ± 0.035 | 0.181 ± 0.037 | unsupported | unsupported | 0.403 ± 0.011 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.164 ± 0.022 | 0.180 ± 0.015 | unsupported | unsupported | 0.340 ± 0.014 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 1 | `33554432` | 105.234 ± 3.022 | - | 106.607 ± 5.262 | 112.744 ± 1.053 | 134.685 ± 5.431 | 117.716 ± 1.143 | 130.382 ± 2.003 |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 42.338 ± 0.931 | - | 40.475 ± 0.161 | 40.912 ± 0.742 | 69.297 ± 1.954 | 117.288 ± 4.202 | 53.638 ± 4.362 |
| cpu/elementwise_reduction | `minimum` | f64 | 1 | `33554432` | 104.223 ± 0.876 | - | 104.198 ± 0.648 | 113.577 ± 6.005 | 145.390 ± 6.917 | 119.167 ± 8.709 | 132.579 ± 5.446 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 41.635 ± 1.272 | - | 40.690 ± 0.429 | 41.106 ± 0.919 | 70.640 ± 0.910 | 120.116 ± 6.098 | 52.125 ± 3.005 |
| cpu/elementwise_reduction | `mul` | f64 | 1 | `33554432` | 108.766 ± 0.921 | - | 111.281 ± 3.703 | 114.863 ± 1.724 | 128.721 ± 3.815 | 122.523 ± 18.297 | 135.801 ± 1.228 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 44.122 ± 2.191 | - | 41.732 ± 1.065 | 41.575 ± 1.990 | 68.590 ± 0.587 | 114.521 ± 1.993 | 52.281 ± 7.363 |
| cpu/elementwise_reduction | `neg` | f64 | 1 | `33554432` | 92.870 ± 1.499 | - | 93.549 ± 3.134 | 97.437 ± 3.291 | 97.870 ± 1.479 | 99.425 ± 2.409 | 114.139 ± 0.590 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 35.645 ± 0.739 | - | 35.032 ± 0.842 | 34.604 ± 0.292 | 54.041 ± 1.127 | 102.334 ± 2.494 | 44.812 ± 1.496 |
| cpu/elementwise_reduction | `pow` | f64 | 1 | `4194304` | 50.298 ± 0.899 | - | 51.319 ± 0.779 | 33.811 ± 0.037 | 59.225 ± 0.481 | 91.933 ± 0.273 | 67.614 ± 8.429 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 23.634 ± 0.786 | - | 25.021 ± 2.439 | 11.432 ± 0.169 | 30.934 ± 0.268 | 92.385 ± 4.191 | 30.522 ± 10.729 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 1 | `8192x4096` | 24.351 ± 0.492 | - | 20.358 ± 0.641 | 19.409 ± 0.243 | 78.280 ± 0.845 | 26.658 ± 0.227 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 8.246 ± 0.482 | - | 8.458 ± 0.516 | 5.982 ± 0.190 | 35.721 ± 0.234 | 27.447 ± 0.098 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 1 | `2048x2048` | 1.746 ± 0.170 | - | 1.670 ± 0.163 | 32.021 ± 0.611 | 1.630 ± 0.050 | 1.392 ± 0.092 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 0.753 ± 0.021 | - | 0.741 ± 0.021 | 11.978 ± 0.118 | 0.836 ± 0.027 | 1.383 ± 0.066 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 1 | `2048x2048` | 1.200 ± 0.219 | - | 1.183 ± 0.019 | 2.264 ± 0.583 | 4.301 ± 0.098 | 1.190 ± 0.050 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 0.571 ± 0.016 | - | 0.630 ± 0.012 | 0.904 ± 0.019 | 2.287 ± 1.343 | 1.149 ± 0.019 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 1 | `8192x4096` | 31.463 ± 1.652 | - | 26.841 ± 1.439 | 19.206 ± 0.302 | 72.149 ± 4.599 | 22.503 ± 0.152 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 8.593 ± 0.381 | - | 8.406 ± 0.190 | 5.842 ± 0.072 | 37.667 ± 1.794 | 22.792 ± 0.325 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 1 | `2048x2048` | 1.706 ± 0.114 | - | 1.842 ± 0.061 | 31.294 ± 0.248 | 1.574 ± 0.005 | 1.328 ± 0.038 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 0.720 ± 0.019 | - | 0.722 ± 0.007 | 12.445 ± 0.071 | 1.394 ± 0.010 | 1.342 ± 0.022 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 1 | `4096x4096` | 7.907 ± 0.448 | - | 7.925 ± 0.658 | 24.252 ± 3.037 | 38.363 ± 0.236 | 8.948 ± 0.347 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 2.651 ± 0.424 | - | 2.572 ± 0.159 | 5.411 ± 5.221 | 16.809 ± 2.006 | 8.425 ± 1.480 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 1 | `8192x4096` | 15.969 ± 0.150 | - | 17.134 ± 0.245 | 18.490 ± 0.066 | 29.319 ± 0.483 | 16.285 ± 0.492 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 7.917 ± 0.147 | - | 8.128 ± 0.189 | 7.307 ± 0.396 | 13.604 ± 0.467 | 16.364 ± 0.535 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 1 | `2048x2048` | 1.142 ± 0.013 | - | 1.157 ± 0.022 | 1.790 ± 0.006 | 1.262 ± 0.014 | 1.129 ± 0.005 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.599 ± 0.014 | - | 0.603 ± 0.020 | 0.785 ± 0.013 | 0.757 ± 0.660 | 1.129 ± 0.011 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 1 | `2048x2048` | 1.153 ± 0.025 | - | 1.158 ± 0.020 | 1.175 ± 0.019 | 1.284 ± 0.055 | 1.131 ± 0.017 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 0.626 ± 0.020 | - | 0.612 ± 0.028 | 0.601 ± 0.014 | 0.935 ± 0.504 | 1.131 ± 0.017 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 1 | `8192x4096` | 16.175 ± 0.170 | - | 16.715 ± 0.178 | 18.537 ± 0.097 | 20.024 ± 0.584 | 17.174 ± 0.439 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 7.601 ± 0.325 | - | 8.209 ± 0.129 | 7.026 ± 0.379 | 10.000 ± 0.163 | 16.387 ± 0.550 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 1 | `2048x2048` | 1.139 ± 0.009 | - | 1.146 ± 0.015 | 1.793 ± 0.007 | 1.251 ± 0.009 | 1.133 ± 0.012 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 0.502 ± 0.018 | - | 0.603 ± 0.013 | 0.798 ± 0.016 | 0.728 ± 0.678 | 1.128 ± 0.010 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 1 | `2048x2048` | 1.150 ± 0.003 | - | 1.165 ± 0.015 | 1.174 ± 0.016 | 1.262 ± 0.018 | 1.130 ± 0.007 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 0.567 ± 0.023 | - | 0.625 ± 0.023 | 0.603 ± 0.017 | 1.278 ± 0.621 | 1.128 ± 0.001 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 1 | `2048x2048` | 1.150 ± 0.007 | 1.143 ± 0.006 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 0.532 ± 0.003 | 0.599 ± 0.002 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 1 | `8388608` | 32.826 ± 0.247 | - | 31.696 ± 0.643 | 65.385 ± 4.080 | 66.666 ± 4.693 | 61.098 ± 11.464 | 67.419 ± 3.677 |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 10.536 ± 0.340 | - | 11.614 ± 0.174 | 18.262 ± 0.587 | 34.880 ± 0.957 | 65.067 ± 8.789 | 28.119 ± 5.480 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 1 | `33554432` | 133.794 ± 2.090 | - | 134.352 ± 2.173 | 134.173 ± 1.909 | 185.871 ± 5.407 | 187.860 ± 7.793 | 183.361 ± 2.040 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 41.605 ± 0.979 | - | 41.449 ± 0.995 | 37.892 ± 1.907 | 137.582 ± 0.216 | 192.869 ± 11.813 | 76.360 ± 14.223 |
| cpu/elementwise_reduction | `select` | f64 | 1 | `33554432` | 112.182 ± 6.370 | - | 108.673 ± 1.403 | 130.772 ± 3.543 | 127.533 ± 2.834 | 117.560 ± 3.375 | - |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 44.019 ± 0.580 | - | 43.585 ± 0.620 | 44.979 ± 1.235 | 64.335 ± 3.887 | 114.543 ± 2.630 | - |
| cpu/elementwise_reduction | `sign` | f64 | 1 | `33554432` | 101.366 ± 1.445 | - | 96.585 ± 3.403 | 102.678 ± 1.900 | 102.705 ± 3.156 | 102.015 ± 1.372 | 119.187 ± 2.191 |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 35.317 ± 0.606 | - | 35.337 ± 0.452 | 36.160 ± 0.993 | 59.136 ± 1.548 | 105.299 ± 3.706 | 46.191 ± 0.484 |
| cpu/elementwise_reduction | `sin` | f64 | 1 | `8388608` | 16.677 ± 4.464 | - | 17.329 ± 0.595 | 32.905 ± 0.818 | 63.630 ± 1.675 | 50.126 ± 8.628 | 53.588 ± 2.783 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 5.107 ± 0.100 | - | 5.110 ± 0.060 | 10.595 ± 0.090 | 34.997 ± 0.672 | 55.366 ± 3.676 | 24.433 ± 6.042 |
| cpu/elementwise_reduction | `sqrt` | f64 | 1 | `33554432` | 111.373 ± 1.315 | - | 111.557 ± 0.238 | 122.506 ± 0.599 | 114.448 ± 2.659 | 174.200 ± 1.252 | 178.955 ± 8.976 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 40.016 ± 1.261 | - | 38.583 ± 0.480 | 37.910 ± 0.511 | 63.362 ± 1.973 | 177.145 ± 2.137 | 57.682 ± 20.268 |
| cpu/elementwise_reduction | `sub` | f64 | 1 | `33554432` | 110.506 ± 0.839 | - | 116.617 ± 2.111 | 119.055 ± 0.658 | 129.299 ± 2.089 | 112.896 ± 2.253 | 133.575 ± 1.703 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 42.744 ± 0.961 | - | 42.191 ± 3.162 | 41.709 ± 0.564 | 68.591 ± 1.409 | 111.181 ± 2.989 | 52.239 ± 1.315 |
| cpu/elementwise_reduction | `tanh` | f64 | 1 | `8388608` | 53.242 ± 0.431 | - | 53.715 ± 0.626 | 34.559 ± 0.078 | 41.275 ± 1.101 | 57.172 ± 6.324 | 62.363 ± 7.227 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 12.319 ± 0.151 | - | 12.133 ± 0.347 | 12.303 ± 0.247 | 17.683 ± 0.182 | 59.533 ± 4.837 | 24.056 ± 7.607 |
| cpu/elementwise_reduction | `where_select` | f64 | 1 | `33554432` | 113.803 ± 5.937 | 109.558 ± 4.537 | unsupported | 128.733 ± 0.779 | 121.358 ± 9.664 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 44.284 ± 0.915 | 45.164 ± 2.457 | unsupported | 43.744 ± 0.508 | 65.212 ± 1.067 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 1 | `1048576+1048576` | 1.131 ± 0.008 | - | 1.140 ± 0.005 | 1.176 ± 0.048 | 1.152 ± 0.005 | 2.017 ± 4.775 | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 0.595 ± 0.016 | - | 0.601 ± 0.014 | 0.608 ± 0.013 | 1.147 ± 0.006 | 5.951 ± 4.842 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 1 | `4194304 -> 2097152` | 1.129 ± 0.011 | - | 1.138 ± 0.002 | 1.229 ± 0.121 | 1.162 ± 0.019 | 1.448 ± 1.562 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 0.588 ± 0.010 | - | 0.598 ± 0.013 | 0.596 ± 0.006 | 1.179 ± 0.019 | 5.682 ± 4.291 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 1 | `2097152` | 1.701 ± 0.018 | - | unsupported | 1.878 ± 0.097 | 1.772 ± 0.010 | 6.473 ± 13.064 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 0.880 ± 0.001 | - | unsupported | 0.914 ± 0.011 | 1.302 ± 0.098 | 3.815 ± 7.883 | - |
| cpu/indexing_layout | `gather` | f64 | 1 | `262144` | 0.472 ± 0.033 | - | 0.630 ± 0.016 | 0.860 ± 0.011 | 0.397 ± 0.046 | 1.053 ± 0.081 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.296 ± 0.079 | - | 0.407 ± 0.015 | 0.358 ± 0.020 | 0.242 ± 0.015 | 0.975 ± 0.642 | - |
| cpu/indexing_layout | `pad` | f64 | 1 | `2097152` | 1.130 ± 0.010 | - | 1.153 ± 0.093 | 1.835 ± 0.022 | 1.159 ± 0.029 | - | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 0.589 ± 0.008 | - | 0.600 ± 0.016 | 0.904 ± 0.008 | 1.161 ± 0.509 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 1 | `2097152` | 1.135 ± 0.026 | - | 1.137 ± 0.020 | 1.186 ± 0.010 | 1.168 ± 0.014 | 2.124 ± 6.748 | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 0.590 ± 0.013 | - | 0.598 ± 0.014 | 0.602 ± 0.015 | 1.173 ± 0.018 | 5.187 ± 7.162 | - |
| cpu/indexing_layout | `scatter` | f64 | 1 | `262144` | 0.691 ± 0.010 | - | 0.958 ± 0.006 | 0.850 ± 0.009 | 0.639 ± 0.021 | 1.794 ± 0.087 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 0.869 ± 0.021 | - | 1.016 ± 0.006 | 0.690 ± 0.015 | 0.812 ± 0.142 | 1.379 ± 0.564 | - |
| cpu/indexing_layout | `slice` | f64 | 1 | `4194304 -> 2096128` | 1.742 ± 0.013 | - | 0.001 ± 0.000 | 2.260 ± 0.847 | 1.735 ± 0.059 | 6.943 ± 1.421 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 0.877 ± 0.004 | - | 0.001 ± 0.000 | 0.888 ± 0.009 | 1.748 ± 0.018 | 6.055 ± 3.216 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x2x2` | 0.059 ± 0.000 | - | 0.062 ± 0.000 | 0.055 ± 0.001 | 0.083 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x4x4` | 0.098 ± 0.002 | - | 0.099 ± 0.002 | 0.071 ± 0.002 | 0.133 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x8x8` | 0.194 ± 0.014 | - | 0.189 ± 0.007 | 0.273 ± 0.010 | 0.223 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x128x128` | 0.039 ± 0.000 | - | 0.040 ± 0.000 | 0.126 ± 0.001 | 0.106 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x32x32` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.051 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.002 | 0.003 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.056 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x128x128` | 0.293 ± 0.026 | - | 0.284 ± 0.029 | 0.967 ± 0.023 | 0.569 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x32x32` | 0.014 ± 0.004 | - | 0.019 ± 0.000 | 0.027 ± 0.006 | 0.062 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.056 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.059 ± 0.027 | - | 0.084 ± 0.003 | 0.048 ± 0.002 | 0.069 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.106 ± 0.002 | - | 0.125 ± 0.004 | 0.091 ± 0.005 | 0.133 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.072 ± 0.001 | - | 0.076 ± 0.002 | 0.273 ± 0.011 | 0.252 ± 0.053 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.056 ± 0.001 | - | 0.056 ± 0.000 | 0.098 ± 0.001 | 0.139 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.006 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.006 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.059 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.169 ± 0.002 | - | 0.168 ± 0.005 | 0.726 ± 0.018 | 2.246 ± 0.600 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.015 ± 0.001 | - | 0.017 ± 0.000 | 0.037 ± 0.001 | 0.078 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.003 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x2x2` | 0.377 ± 0.023 | - | 0.359 ± 0.019 | 0.571 ± 0.038 | 0.584 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x4x4` | 1.679 ± 0.057 | - | 1.676 ± 0.015 | 1.848 ± 0.051 | 1.849 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x8x8` | 5.883 ± 0.167 | - | 5.605 ± 0.264 | 5.701 ± 0.056 | 6.643 ± 0.153 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x128x128` | 1.683 ± 0.247 | - | 1.535 ± 0.059 | 1.556 ± 0.053 | 2.306 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x32x32` | 0.093 ± 0.007 | - | 0.094 ± 0.003 | 0.091 ± 0.009 | 0.148 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x8x8` | 0.007 ± 0.004 | - | 0.011 ± 0.000 | 0.014 ± 0.002 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x8x8` | 0.017 ± 0.000 | - | 0.021 ± 0.000 | 0.026 ± 0.001 | 0.065 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x4x4` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.012 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x8x8` | 0.022 ± 0.002 | - | 0.024 ± 0.000 | 0.031 ± 0.001 | 0.079 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x128x128` | 14.148 ± 0.768 | - | 13.071 ± 0.633 | 12.254 ± 0.493 | 18.477 ± 0.232 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x2x2` | 0.005 ± 0.001 | - | 0.006 ± 0.000 | 0.010 ± 0.003 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x32x32` | 0.714 ± 0.061 | - | 0.680 ± 0.008 | 0.592 ± 0.018 | 1.086 ± 0.085 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x4x4` | 0.014 ± 0.003 | - | 0.016 ± 0.001 | 0.019 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x8x8` | 0.044 ± 0.000 | - | 0.046 ± 0.001 | 0.053 ± 0.000 | 0.078 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.168 ± 0.003 | - | 0.169 ± 0.005 | 0.566 ± 0.149 | 0.570 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 0.623 ± 0.010 | - | 0.629 ± 0.008 | 1.886 ± 0.027 | 2.317 ± 0.359 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 1.973 ± 0.026 | - | 1.922 ± 0.050 | 6.575 ± 0.236 | 5.508 ± 0.195 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 1.685 ± 0.119 | - | 1.738 ± 0.065 | 1.217 ± 0.026 | 3.069 ± 0.254 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.092 ± 0.001 | - | 0.106 ± 0.010 | 0.098 ± 0.001 | 0.158 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.005 ± 0.001 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | 0.014 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.018 ± 0.003 | - | 0.023 ± 0.002 | 0.026 ± 0.000 | 0.040 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.024 ± 0.003 | - | 0.032 ± 0.001 | 0.031 ± 0.000 | 0.047 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 5.914 ± 0.136 | - | 5.797 ± 0.165 | 9.671 ± 0.432 | 22.993 ± 3.842 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.277 ± 0.008 | - | 0.281 ± 0.007 | 0.729 ± 0.023 | 1.015 ± 2.099 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | 0.022 ± 0.000 | 0.022 ± 0.001 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.046 ± 0.003 | - | 0.056 ± 0.000 | 0.055 ± 0.001 | 0.074 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x2x2` | 0.332 ± 0.020 | - | 0.339 ± 0.009 | 0.331 ± 0.011 | 0.295 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x4x4` | 1.488 ± 0.014 | - | 1.480 ± 0.010 | 1.366 ± 0.030 | 1.274 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x8x8` | 4.933 ± 0.023 | - | 4.938 ± 0.049 | 4.054 ± 0.081 | 4.291 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x128x128` | 1.122 ± 0.013 | - | 1.157 ± 0.031 | 0.800 ± 0.009 | 1.100 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x32x32` | 0.069 ± 0.006 | - | 0.069 ± 0.003 | 0.061 ± 0.005 | 0.099 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.002 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.002 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.004 | 0.008 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x8x8` | 0.016 ± 0.000 | - | 0.017 ± 0.004 | 0.018 ± 0.002 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.004 | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x8x8` | 0.020 ± 0.000 | - | 0.021 ± 0.000 | 0.022 ± 0.001 | 0.027 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x128x128` | 10.274 ± 0.557 | - | 9.901 ± 0.263 | 6.832 ± 0.095 | 8.505 ± 0.176 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x32x32` | 0.524 ± 0.009 | - | 0.526 ± 0.009 | 0.410 ± 0.029 | 0.539 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x4x4` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.015 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x8x8` | 0.040 ± 0.000 | - | 0.041 ± 0.000 | 0.038 ± 0.000 | 0.065 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.372 ± 0.007 | - | 0.471 ± 0.012 | 0.477 ± 0.021 | 0.263 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 0.558 ± 0.011 | - | 0.569 ± 0.017 | 1.453 ± 0.022 | 1.102 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 1.669 ± 0.034 | - | 1.756 ± 0.031 | 5.045 ± 0.083 | 2.976 ± 0.082 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 1.280 ± 0.054 | - | 1.293 ± 0.084 | 0.801 ± 0.021 | 1.341 ± 0.710 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.002 ± 0.001 | - | 0.006 ± 0.001 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.074 ± 0.001 | - | 0.083 ± 0.001 | 0.068 ± 0.002 | 0.099 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | 0.023 ± 0.000 | 0.020 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.013 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.022 ± 0.000 | - | 0.029 ± 0.000 | 0.024 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 4.134 ± 0.175 | - | 4.518 ± 0.108 | 6.200 ± 0.308 | 10.834 ± 0.693 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.208 ± 0.015 | - | 0.213 ± 0.021 | 0.459 ± 0.016 | 0.380 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.014 ± 0.000 | - | 0.018 ± 0.000 | 0.018 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.042 ± 0.000 | - | 0.050 ± 0.000 | 0.041 ± 0.009 | 0.060 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x2x2` | 0.252 ± 0.023 | - | 0.235 ± 0.007 | 0.159 ± 0.006 | 0.270 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x4x4` | 1.236 ± 0.008 | - | 1.208 ± 0.016 | 0.756 ± 0.013 | 1.313 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x8x8` | 3.810 ± 0.130 | - | 3.951 ± 0.234 | 2.309 ± 0.027 | 4.462 ± 0.144 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x128x128` | 0.724 ± 0.012 | - | 0.706 ± 0.018 | 0.398 ± 0.021 | 1.191 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.006 ± 0.001 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x32x32` | 0.051 ± 0.002 | - | 0.053 ± 0.003 | 0.031 ± 0.001 | 0.116 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.002 | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x8x8` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | 0.015 ± 0.001 | 0.023 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x8x8` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | 0.017 ± 0.001 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x128x128` | 5.606 ± 0.153 | - | 5.598 ± 0.186 | 3.023 ± 0.146 | 8.566 ± 0.128 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.005 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x32x32` | 0.406 ± 0.021 | - | 0.399 ± 0.014 | 0.201 ± 0.014 | 0.576 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x4x4` | 0.010 ± 0.004 | - | 0.011 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x8x8` | 0.030 ± 0.001 | - | 0.032 ± 0.000 | 0.025 ± 0.000 | 0.081 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.234 ± 0.005 | - | 0.330 ± 0.009 | 0.235 ± 0.011 | 0.263 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 0.442 ± 0.040 | - | 0.441 ± 0.024 | 0.773 ± 0.004 | 0.915 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 1.320 ± 0.124 | - | 1.319 ± 0.089 | 2.563 ± 0.058 | 3.111 ± 0.114 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 0.718 ± 0.011 | - | 0.754 ± 0.022 | 0.501 ± 0.015 | 1.255 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.002 | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.050 ± 0.001 | - | 0.057 ± 0.003 | 0.034 ± 0.002 | 0.094 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | 0.018 ± 0.000 | 0.014 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.016 ± 0.000 | - | 0.028 ± 0.000 | 0.017 ± 0.000 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 1.874 ± 0.043 | - | 1.904 ± 0.040 | 3.936 ± 0.131 | 10.879 ± 1.699 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.139 ± 0.005 | - | 0.142 ± 0.005 | 0.216 ± 0.019 | 0.353 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.011 ± 0.000 | - | 0.014 ± 0.000 | 0.014 ± 0.003 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.046 ± 0.002 | - | 0.037 ± 0.000 | 0.026 ± 0.001 | 0.070 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x2x2` | 0.092 ± 0.002 | - | 0.093 ± 0.002 | 0.120 ± 0.002 | 0.095 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x4x4` | 0.192 ± 0.012 | - | 0.189 ± 0.010 | 0.154 ± 0.002 | 0.156 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x8x8` | 0.516 ± 0.009 | - | 0.510 ± 0.016 | 0.611 ± 0.144 | 0.452 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x128x128` | 0.099 ± 0.002 | - | 0.104 ± 0.007 | 0.111 ± 0.007 | 0.171 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x2x2` | 0.002 ± 0.002 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x32x32` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.014 ± 0.000 | 0.040 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x64x24` | 0.009 ± 0.000 | - | 0.011 ± 0.001 | 0.021 ± 0.002 | 0.042 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x8x8` | 0.003 ± 0.001 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x8x8` | 0.006 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.041 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.048 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x128x128` | 0.818 ± 0.043 | - | 0.813 ± 0.025 | 0.960 ± 0.016 | 1.094 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x32x32` | 0.047 ± 0.001 | - | 0.045 ± 0.002 | 0.057 ± 0.001 | 0.092 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.037 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.042 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.093 ± 0.007 | - | 0.140 ± 0.007 | 0.095 ± 0.005 | 0.097 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.188 ± 0.008 | - | 0.249 ± 0.008 | 0.119 ± 0.003 | 0.162 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.199 ± 0.012 | - | 0.247 ± 0.008 | 0.325 ± 0.020 | 0.630 ± 0.074 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.152 ± 0.008 | - | 0.147 ± 0.015 | 0.110 ± 0.005 | 0.145 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.005 ± 0.002 | - | 0.006 ± 0.000 | 0.012 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.009 ± 0.001 | - | 0.011 ± 0.000 | 0.018 ± 0.001 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.004 ± 0.002 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.010 ± 0.001 | - | 0.014 ± 0.001 | 0.022 ± 0.001 | 0.033 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.007 ± 0.002 | 0.013 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.004 ± 0.001 | - | 0.004 ± 0.000 | 0.013 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.005 ± 0.002 | - | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.006 ± 0.000 | - | 0.006 ± 0.000 | 0.016 ± 0.000 | 0.040 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.005 ± 0.002 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.001 | 0.040 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.366 ± 0.014 | - | 0.359 ± 0.019 | 0.469 ± 0.029 | 0.861 ± 0.156 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.003 | 0.014 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.029 ± 0.003 | - | 0.036 ± 0.004 | 0.048 ± 0.004 | 0.115 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.001 | 0.039 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.019 ± 0.000 | 0.042 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x2x2` | 0.232 ± 0.008 | - | 0.229 ± 0.015 | 0.143 ± 0.003 | 0.221 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x4x4` | 0.559 ± 0.015 | - | 0.563 ± 0.008 | 0.534 ± 0.008 | 0.531 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x8x8` | 1.758 ± 0.032 | - | 1.684 ± 0.029 | 1.269 ± 0.024 | 1.419 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x128x128` | 0.360 ± 0.010 | - | 0.369 ± 0.016 | 0.321 ± 0.011 | 0.474 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.002 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x32x32` | 0.026 ± 0.001 | - | 0.026 ± 0.000 | 0.015 ± 0.003 | 0.047 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.002 | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x64x24` | 0.026 ± 0.001 | - | 0.027 ± 0.000 | 0.014 ± 0.003 | 0.046 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.004 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.002 | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.004 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x128x128` | 2.716 ± 0.020 | - | 2.805 ± 0.076 | 2.476 ± 0.144 | 3.671 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.004 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x32x32` | 0.176 ± 0.012 | - | 0.177 ± 0.006 | 0.081 ± 0.003 | 0.149 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | 0.014 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.239 ± 0.029 | - | 0.294 ± 0.008 | 0.212 ± 0.008 | 0.341 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.222 ± 0.011 | - | 0.222 ± 0.017 | 0.693 ± 0.049 | 0.527 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.611 ± 0.010 | - | 0.601 ± 0.012 | 1.522 ± 0.033 | 0.961 ± 0.054 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.398 ± 0.012 | - | 0.421 ± 0.015 | 0.300 ± 0.018 | 1.993 ± 0.892 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.027 ± 0.000 | - | 0.033 ± 0.000 | 0.023 ± 0.000 | 0.060 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.032 ± 0.006 | - | 0.039 ± 0.001 | 0.021 ± 0.001 | 0.047 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.010 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.017 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 1.364 ± 0.018 | - | 1.432 ± 0.061 | 2.216 ± 0.047 | 9.239 ± 0.771 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.084 ± 0.003 | - | 0.087 ± 0.005 | 0.110 ± 0.003 | 0.184 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.016 ± 0.000 | - | 0.023 ± 0.000 | 0.022 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.123 ± 0.007 | - | 0.096 ± 0.007 | 0.064 ± 0.001 | 0.211 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.184 ± 0.021 | - | 0.169 ± 0.004 | 0.083 ± 0.001 | 0.259 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.488 ± 0.014 | - | 0.490 ± 0.012 | 0.607 ± 0.020 | 0.626 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x128x128,rhs=1` | 0.070 ± 0.003 | - | 0.071 ± 0.005 | 0.092 ± 0.001 | 0.146 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.001 | - | 0.004 ± 0.003 | 0.010 ± 0.001 | 0.007 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x32x32,rhs=1` | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.017 ± 0.000 | 0.046 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x4x4,rhs=1` | 0.001 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.013 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x128x128,rhs=1` | 0.543 ± 0.021 | - | 0.633 ± 0.052 | 0.697 ± 0.033 | 0.890 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x32x32,rhs=1` | 0.033 ± 0.002 | - | 0.038 ± 0.002 | 0.053 ± 0.001 | 0.088 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x4x4,rhs=1` | 0.003 ± 0.003 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.017 ± 0.012 | 0.018 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.134 ± 0.009 | - | 0.165 ± 0.004 | 0.090 ± 0.000 | 0.191 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.108 ± 0.010 | - | 0.143 ± 0.010 | 0.141 ± 0.037 | 0.244 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.221 ± 0.008 | - | 0.264 ± 0.014 | 0.424 ± 0.017 | 0.847 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.106 ± 0.004 | - | 0.134 ± 0.010 | 0.100 ± 0.005 | 0.133 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.003 ± 0.002 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.021 ± 0.000 | 0.031 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.001 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.001 | 0.009 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.002 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.002 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.020 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.005 ± 0.001 | - | 0.010 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.020 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.269 ± 0.013 | - | 0.361 ± 0.034 | 0.376 ± 0.022 | 0.695 ± 0.069 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.024 ± 0.002 | - | 0.037 ± 0.007 | 0.049 ± 0.001 | 0.114 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.024 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x2x2` | 0.817 ± 0.050 | - | 0.809 ± 0.006 | 1.095 ± 0.059 | 1.332 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x4x4` | 3.000 ± 0.015 | - | 3.017 ± 0.025 | 3.923 ± 0.211 | 4.051 ± 0.242 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x8x8` | 9.996 ± 0.056 | - | 9.941 ± 0.241 | 12.858 ± 0.365 | 11.255 ± 0.122 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x128x128` | 3.196 ± 0.096 | - | 3.357 ± 0.160 | 2.463 ± 0.082 | 3.273 ± 0.091 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x32x32` | 0.147 ± 0.013 | - | 0.151 ± 0.008 | 0.152 ± 0.009 | 0.189 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.002 | 0.016 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x64x24` | 0.152 ± 0.011 | - | 0.145 ± 0.008 | 0.125 ± 0.007 | 0.162 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x8x8` | 0.014 ± 0.001 | - | 0.012 ± 0.000 | 0.022 ± 0.003 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | 0.017 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | 0.020 ± 0.002 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x8x8` | 0.030 ± 0.000 | - | 0.031 ± 0.000 | 0.046 ± 0.001 | 0.051 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.024 ± 0.000 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x8x8` | 0.039 ± 0.000 | - | 0.041 ± 0.000 | 0.058 ± 0.005 | 0.060 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x128x128` | 25.470 ± 0.293 | - | 28.912 ± 1.368 | 20.478 ± 1.212 | 24.794 ± 0.260 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x2x2` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x32x32` | 1.195 ± 0.048 | - | 1.225 ± 0.080 | 1.134 ± 0.014 | 1.125 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x4x4` | 0.025 ± 0.000 | - | 0.027 ± 0.002 | 0.041 ± 0.001 | 0.051 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x8x8` | 0.079 ± 0.005 | - | 0.078 ± 0.002 | 0.105 ± 0.006 | 0.129 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 0.332 ± 0.013 | - | 0.340 ± 0.013 | 1.019 ± 0.015 | 1.363 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 1.096 ± 0.010 | - | 1.068 ± 0.013 | 3.935 ± 0.028 | 1.906 ± 0.154 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 3.324 ± 0.084 | - | 3.299 ± 0.062 | 14.704 ± 0.137 | 6.613 ± 0.362 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 3.403 ± 0.080 | - | 3.352 ± 0.039 | 2.844 ± 0.065 | 4.992 ± 1.072 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.153 ± 0.002 | - | 0.169 ± 0.002 | 0.167 ± 0.009 | 0.168 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.153 ± 0.014 | - | 0.160 ± 0.005 | 0.157 ± 0.006 | 0.153 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.015 ± 0.000 | - | 0.015 ± 0.000 | 0.020 ± 0.002 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.001 | 0.015 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.014 ± 0.000 | - | 0.017 ± 0.000 | 0.018 ± 0.002 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.031 ± 0.000 | - | 0.039 ± 0.000 | 0.045 ± 0.000 | 0.046 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.017 ± 0.000 | - | 0.018 ± 0.001 | 0.022 ± 0.001 | 0.029 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.041 ± 0.000 | - | 0.050 ± 0.000 | 0.059 ± 0.000 | 0.058 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 11.687 ± 0.079 | - | 11.725 ± 0.602 | 22.423 ± 0.629 | 66.704 ± 36.330 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.019 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 0.485 ± 0.025 | - | 0.443 ± 0.009 | 1.289 ± 0.096 | 0.575 ± 0.066 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.026 ± 0.000 | - | 0.032 ± 0.000 | 0.039 ± 0.000 | 0.048 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.080 ± 0.004 | - | 0.095 ± 0.001 | 0.108 ± 0.005 | 0.145 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x2x2` | 0.697 ± 0.011 | - | 0.706 ± 0.016 | 0.769 ± 0.022 | 0.879 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x4x4` | 2.665 ± 0.020 | - | 2.608 ± 0.049 | 3.250 ± 0.012 | 2.789 ± 0.162 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x8x8` | 8.651 ± 0.037 | - | 8.715 ± 0.017 | 9.909 ± 0.237 | 9.020 ± 0.072 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x128x128` | 1.945 ± 0.104 | - | 1.971 ± 0.078 | 1.577 ± 0.061 | 1.844 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x2x2` | 0.004 ± 0.002 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x32x32` | 0.111 ± 0.003 | - | 0.111 ± 0.005 | 0.099 ± 0.007 | 0.141 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x64x24` | 0.093 ± 0.001 | - | 0.095 ± 0.006 | 0.079 ± 0.006 | 0.121 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.001 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x4x4` | 0.012 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x8x8` | 0.027 ± 0.001 | - | 0.027 ± 0.000 | 0.034 ± 0.000 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x8x8` | 0.035 ± 0.000 | - | 0.036 ± 0.000 | 0.043 ± 0.001 | 0.051 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x128x128` | 15.391 ± 0.425 | - | 16.374 ± 0.182 | 12.597 ± 0.921 | 14.184 ± 0.127 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.002 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x32x32` | 0.844 ± 0.004 | - | 0.844 ± 0.009 | 0.719 ± 0.010 | 0.828 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x4x4` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | 0.031 ± 0.007 | 0.034 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x8x8` | 0.069 ± 0.000 | - | 0.070 ± 0.000 | 0.076 ± 0.001 | 0.109 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.693 ± 0.021 | - | 0.849 ± 0.135 | 0.756 ± 0.016 | 0.881 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 0.902 ± 0.013 | - | 0.889 ± 0.020 | 3.230 ± 0.020 | 1.461 ± 0.241 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 2.779 ± 0.050 | - | 2.873 ± 0.032 | 10.229 ± 0.115 | 4.878 ± 0.223 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 2.048 ± 0.063 | - | 2.066 ± 0.051 | 1.492 ± 0.026 | 2.995 ± 0.141 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.003 ± 0.002 | - | 0.005 ± 0.002 | 0.010 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.116 ± 0.005 | - | 0.128 ± 0.002 | 0.095 ± 0.008 | 0.143 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.007 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.095 ± 0.007 | - | 0.103 ± 0.007 | 0.082 ± 0.002 | 0.116 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.017 ± 0.001 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.010 ± 0.000 | - | 0.014 ± 0.000 | 0.016 ± 0.002 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.029 ± 0.000 | - | 0.033 ± 0.000 | 0.034 ± 0.000 | 0.039 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.013 ± 0.000 | - | 0.017 ± 0.002 | 0.020 ± 0.000 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.037 ± 0.003 | - | 0.040 ± 0.000 | 0.042 ± 0.000 | 0.053 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 6.086 ± 0.091 | - | 5.969 ± 0.171 | 12.014 ± 0.630 | 22.914 ± 10.059 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.008 ± 0.000 | - | 0.011 ± 0.002 | 0.015 ± 0.001 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 0.333 ± 0.027 | - | 0.341 ± 0.017 | 0.701 ± 0.026 | 0.428 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.023 ± 0.001 | - | 0.028 ± 0.000 | 0.033 ± 0.001 | 0.034 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.068 ± 0.001 | - | 0.080 ± 0.000 | 0.076 ± 0.001 | 0.132 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x2x2` | 0.449 ± 0.010 | - | unsupported | 0.229 ± 0.026 | 0.495 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x4x4` | 1.850 ± 0.038 | - | unsupported | 1.303 ± 0.037 | 1.756 ± 0.057 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x8x8` | 5.184 ± 0.113 | - | unsupported | 3.440 ± 0.090 | 4.386 ± 0.110 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x128x128` | 1.157 ± 0.038 | - | unsupported | 0.743 ± 0.019 | 0.857 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x32x32` | 0.056 ± 0.002 | - | unsupported | 0.041 ± 0.006 | 0.049 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x64x24` | 0.048 ± 0.002 | - | unsupported | 0.032 ± 0.003 | 0.043 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x8x8` | 0.017 ± 0.000 | - | unsupported | 0.018 ± 0.001 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x4x4` | 0.008 ± 0.000 | - | unsupported | 0.011 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x8x8` | 0.022 ± 0.003 | - | unsupported | 0.021 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x128x128` | 8.468 ± 0.034 | - | unsupported | 5.753 ± 0.081 | 6.705 ± 0.103 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x32x32` | 0.437 ± 0.008 | - | unsupported | 0.254 ± 0.011 | 0.350 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x4x4` | 0.015 ± 0.000 | - | unsupported | 0.015 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x8x8` | 0.043 ± 0.000 | - | unsupported | 0.033 ± 0.003 | 0.040 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.450 ± 0.007 | - | unsupported | 0.341 ± 0.012 | 0.493 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 0.619 ± 0.013 | - | unsupported | 1.383 ± 0.056 | 0.920 ± 0.157 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 1.690 ± 0.203 | - | unsupported | 4.780 ± 0.198 | 2.768 ± 0.987 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 1.128 ± 0.070 | - | unsupported | 0.870 ± 0.007 | 1.470 ± 0.081 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.002 ± 0.003 | - | unsupported | 0.007 ± 0.000 | 0.008 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.062 ± 0.005 | - | unsupported | 0.041 ± 0.009 | 0.048 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.060 ± 0.001 | - | unsupported | 0.036 ± 0.003 | 0.052 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | 0.009 ± 0.001 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | 0.013 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.018 ± 0.000 | - | unsupported | 0.017 ± 0.002 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | 0.009 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | unsupported | 0.015 ± 0.002 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.024 ± 0.000 | - | unsupported | 0.020 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 2.936 ± 0.117 | - | unsupported | 6.235 ± 0.230 | 12.993 ± 0.374 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.151 ± 0.004 | - | unsupported | 0.286 ± 0.014 | 0.206 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | unsupported | 0.016 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.045 ± 0.004 | - | unsupported | 0.033 ± 0.004 | 0.040 ± 0.003 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x16x16,rhs=1` | 1.067 ± 0.017 | - | unsupported | 1.279 ± 0.049 | 2.780 ± 0.041 | 2.051 ± 0.219 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x2x2,rhs=1` | 0.081 ± 0.001 | - | unsupported | 0.038 ± 0.002 | 0.079 ± 0.002 | 0.094 ± 0.007 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x4x4,rhs=1` | 0.133 ± 0.006 | - | unsupported | 0.050 ± 0.008 | 0.143 ± 0.003 | 0.142 ± 0.013 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x8x8,rhs=1` | 0.325 ± 0.032 | - | unsupported | 0.358 ± 0.037 | 0.344 ± 0.012 | 0.410 ± 0.154 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.493 ± 0.003 | - | unsupported | 0.505 ± 0.033 | 1.127 ± 0.044 | 1.465 ± 0.660 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.104 ± 0.008 | - | unsupported | 0.037 ± 0.005 | 0.076 ± 0.011 | 0.067 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.166 ± 0.007 | - | unsupported | 0.059 ± 0.010 | 0.116 ± 0.031 | 0.113 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.152 ± 0.019 | - | unsupported | 0.144 ± 0.006 | 0.532 ± 0.048 | 0.512 ± 0.046 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.450 ± 0.013 | - | unsupported | 0.478 ± 0.011 | 0.701 ± 0.015 | 0.274 ± 0.058 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.037 ± 0.001 | - | unsupported | 0.026 ± 0.000 | 0.145 ± 0.008 | 0.042 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.046 ± 0.000 | - | unsupported | 0.033 ± 0.001 | 0.168 ± 0.011 | 0.065 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.156 ± 0.002 | - | unsupported | 0.225 ± 0.004 | 0.284 ± 0.020 | 0.115 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.230 ± 0.014 | - | unsupported | 0.533 ± 0.017 | 0.959 ± 0.081 | 0.244 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.045 ± 0.000 | - | unsupported | 0.039 ± 0.000 | 0.133 ± 0.003 | 0.041 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.056 ± 0.000 | - | unsupported | 0.054 ± 0.001 | 0.159 ± 0.002 | 0.061 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.091 ± 0.002 | - | unsupported | 0.271 ± 0.008 | 0.263 ± 0.010 | 0.113 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.225 ± 0.010 | - | 0.263 ± 0.022 | 0.233 ± 0.019 | 0.341 ± 0.036 | 0.153 ± 0.008 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.026 ± 0.000 | - | 0.026 ± 0.000 | 0.049 ± 0.001 | 0.061 ± 0.005 | 0.035 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.030 ± 0.000 | - | 0.031 ± 0.000 | 0.068 ± 0.001 | 0.064 ± 0.008 | 0.050 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.091 ± 0.004 | - | 0.087 ± 0.002 | 0.118 ± 0.001 | 0.116 ± 0.023 | 0.080 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.092 ± 0.002 | - | 0.101 ± 0.008 | 0.268 ± 0.021 | 0.710 ± 0.245 | 0.153 ± 0.004 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.033 ± 0.001 | - | 0.035 ± 0.000 | 0.067 ± 0.002 | 0.055 ± 0.001 | 0.035 ± 0.005 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.030 ± 0.002 | - | 0.043 ± 0.001 | 0.099 ± 0.002 | 0.067 ± 0.003 | 0.049 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.046 ± 0.001 | - | 0.047 ± 0.000 | 0.150 ± 0.005 | 0.147 ± 0.010 | 0.079 ± 0.004 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 1 | `1536x1536` | 21.224 ± 1.193 | - | 22.599 ± 2.730 | 45.850 ± 2.050 | 58.027 ± 1.006 | 40.258 ± 11.198 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 18.006 ± 1.338 | - | 17.436 ± 0.340 | 17.530 ± 0.458 | 48.474 ± 8.096 | 34.425 ± 5.893 | - |
| cpu/linalg_uncovered | `det` | f64 | 1 | `1024x1024` | 15.111 ± 0.495 | - | 14.043 ± 0.782 | 13.961 ± 0.470 | 16.180 ± 0.327 | 17.257 ± 1.727 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 12.116 ± 0.357 | - | 9.675 ± 0.521 | 6.380 ± 0.131 | 10.297 ± 0.887 | 9.864 ± 1.636 | - |
| cpu/linalg_uncovered | `eig` | f64 | 1 | `160x160` | 7.089 ± 0.488 | - | 7.221 ± 0.148 | 5.346 ± 0.146 | 5.886 ± 0.159 | 5.754 ± 0.410 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 9.322 ± 1.229 | - | 8.902 ± 0.297 | 6.694 ± 0.232 | 8.477 ± 0.287 | 8.630 ± 0.234 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 1 | `192x192` | 9.165 ± 0.035 | - | 8.642 ± 0.299 | 6.866 ± 0.239 | 6.719 ± 0.219 | 6.541 ± 0.134 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 11.375 ± 0.471 | - | 11.121 ± 0.158 | 7.576 ± 0.320 | 9.822 ± 0.075 | 9.663 ± 0.317 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 1 | `512x512` | 13.366 ± 0.145 | - | 13.335 ± 0.717 | 10.615 ± 0.057 | 24.518 ± 0.874 | 9.499 ± 0.555 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 13.788 ± 0.569 | - | 13.683 ± 0.392 | 9.465 ± 0.304 | 20.122 ± 0.794 | 9.076 ± 0.539 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `256x128` | 0.291 ± 0.010 | 0.298 ± 0.014 | unsupported | 0.256 ± 0.008 | 0.564 ± 0.021 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `768x384` | 4.814 ± 0.232 | 4.827 ± 0.182 | unsupported | 4.736 ± 0.094 | 6.526 ± 0.446 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.372 ± 0.013 | 0.380 ± 0.023 | unsupported | 0.190 ± 0.011 | 1.587 ± 0.083 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 4.310 ± 0.146 | 4.353 ± 0.379 | unsupported | 2.778 ± 0.085 | 9.111 ± 0.503 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 1 | `768x768` | 20.153 ± 0.337 | - | 19.862 ± 1.300 | 18.182 ± 0.672 | 34.417 ± 0.373 | 21.970 ± 1.209 | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 13.497 ± 0.389 | - | 12.867 ± 0.157 | 9.208 ± 0.303 | 20.909 ± 0.973 | 13.520 ± 0.398 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 1 | `768x384,rhs=16` | - | 11.262 ± 0.161 | 11.075 ± 0.165 | 5.541 ± 0.075 | 44.074 ± 1.061 | 5.394 ± 0.147 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 7.740 ± 0.303 | 7.339 ± 0.250 | 2.983 ± 0.158 | 41.609 ± 2.456 | 4.876 ± 0.113 | - |
| cpu/linalg_uncovered | `lu` | f64 | 1 | `1024x1024` | 14.539 ± 0.227 | - | 14.627 ± 0.373 | 23.341 ± 0.530 | 29.766 ± 0.363 | 27.092 ± 14.229 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 11.224 ± 0.576 | - | 11.807 ± 0.547 | 11.018 ± 0.234 | 23.708 ± 1.122 | 22.757 ± 10.650 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 1 | `2048x2048` | 1.252 ± 0.033 | - | 1.162 ± 0.034 | 1.177 ± 0.016 | 13.336 ± 1.769 | 1.566 ± 0.291 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 0.595 ± 0.016 | - | 0.608 ± 0.017 | 1.163 ± 0.011 | 9.281 ± 1.193 | 1.916 ± 0.846 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 1 | `512x256` | 10.879 ± 0.109 | - | 10.762 ± 0.561 | 17.099 ± 0.636 | 12.340 ± 0.271 | 15.765 ± 1.906 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 12.511 ± 0.229 | - | 12.355 ± 0.351 | 45.929 ± 7.883 | 16.992 ± 1.559 | 21.983 ± 1.775 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 1 | `512x256` | 10.607 ± 0.683 | - | 10.761 ± 0.264 | 18.002 ± 0.833 | 12.700 ± 0.639 | 14.612 ± 0.609 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 11.917 ± 0.379 | - | 12.037 ± 0.278 | 44.314 ± 1.640 | 16.630 ± 0.422 | 18.112 ± 2.038 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `256x128` | 0.958 ± 0.052 | 1.056 ± 0.020 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `768x384` | 18.459 ± 0.184 | 18.486 ± 0.638 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 1.195 ± 0.040 | 1.208 ± 0.005 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 12.816 ± 0.624 | 12.799 ± 0.883 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `256x128` | 0.963 ± 0.012 | 0.894 ± 0.045 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `768x384` | 17.695 ± 0.161 | 18.834 ± 0.742 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 1.133 ± 0.031 | 1.133 ± 0.008 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 11.810 ± 0.381 | 14.882 ± 2.046 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 1 | `1024x1024` | 14.163 ± 0.191 | - | 13.887 ± 0.088 | 13.479 ± 0.848 | 16.757 ± 0.161 | 16.379 ± 0.381 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 11.777 ± 0.581 | - | 9.382 ± 0.361 | 6.352 ± 0.218 | 10.781 ± 0.537 | 9.897 ± 0.718 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 1 | `768x384` | - | 33.940 ± 2.208 | 32.814 ± 3.467 | 81.078 ± 4.225 | 44.534 ± 5.522 | 46.608 ± 12.069 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 26.334 ± 1.053 | 25.954 ± 0.444 | 158.592 ± 4.692 | 44.189 ± 1.255 | 50.130 ± 8.638 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 1 | `4096x4096,rhs=64` | 20.242 ± 0.465 | - | 20.961 ± 0.857 | 16.950 ± 0.132 | 148.751 ± 10.678 | 19.952 ± 0.525 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 13.739 ± 0.341 | - | 14.481 ± 0.675 | 8.427 ± 0.356 | 137.209 ± 9.615 | 13.458 ± 0.577 | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | 0.070 ± 0.001 | 0.066 ± 0.003 | unsupported | 0.069 ± 0.016 | 0.025 ± 0.013 | - | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | 1.093 ± 0.010 | 1.100 ± 0.031 | unsupported | 0.603 ± 0.011 | 0.784 ± 0.107 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.037 ± 0.002 | 0.040 ± 0.003 | unsupported | 0.082 ± 0.050 | 0.039 ± 0.025 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 0.492 ± 0.011 | 0.499 ± 0.003 | unsupported | 0.274 ± 0.012 | 0.399 ± 0.231 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | 0.032 ± 0.001 | 0.033 ± 0.002 | unsupported | 0.062 ± 0.021 | 0.179 ± 0.012 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | 0.529 ± 0.041 | 0.547 ± 0.056 | unsupported | 1.236 ± 0.057 | 1.999 ± 0.058 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.022 ± 0.001 | 0.022 ± 0.001 | unsupported | 0.049 ± 0.019 | 0.116 ± 0.005 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 0.264 ± 0.005 | 0.268 ± 0.005 | unsupported | 0.490 ± 0.013 | 0.864 ± 0.062 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | 0.102 ± 0.003 | 0.107 ± 0.001 | unsupported | 0.143 ± 0.004 | 0.133 ± 0.016 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | 1.738 ± 0.048 | 1.661 ± 0.033 | unsupported | 2.719 ± 0.028 | 1.459 ± 0.113 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.052 ± 0.001 | 0.051 ± 0.004 | unsupported | 0.069 ± 0.002 | 0.115 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 0.737 ± 0.016 | 0.734 ± 0.008 | unsupported | 0.998 ± 0.022 | 0.864 ± 0.039 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `1024x64` | 0.049 ± 0.004 | 0.058 ± 0.006 | unsupported | 0.109 ± 0.001 | 0.140 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `4096x256` | 1.013 ± 0.203 | 1.048 ± 0.198 | unsupported | 0.825 ± 0.016 | 1.870 ± 0.031 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.091 ± 0.009 | 0.102 ± 0.008 | unsupported | 0.052 ± 0.002 | 0.145 ± 0.033 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 0.578 ± 0.087 | 0.635 ± 0.099 | unsupported | 0.270 ± 0.008 | 1.219 ± 0.106 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `1024x64` | 0.067 ± 0.007 | 0.079 ± 0.016 | unsupported | 0.070 ± 0.003 | 0.212 ± 0.013 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `4096x256` | 1.268 ± 0.172 | 1.320 ± 0.155 | unsupported | 0.939 ± 0.014 | 2.858 ± 0.042 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.113 ± 0.008 | 0.118 ± 0.003 | unsupported | 0.045 ± 0.002 | 0.198 ± 0.008 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 0.726 ± 0.068 | 0.775 ± 0.057 | unsupported | 0.327 ± 0.013 | 1.843 ± 0.103 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `1024x64` | 0.082 ± 0.011 | 0.093 ± 0.008 | unsupported | unsupported | 0.230 ± 0.008 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `4096x256` | 1.696 ± 0.225 | 1.762 ± 0.458 | unsupported | unsupported | 4.451 ± 0.086 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.127 ± 0.007 | 0.151 ± 0.010 | unsupported | unsupported | 0.233 ± 0.005 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 1.030 ± 0.061 | 1.072 ± 0.102 | unsupported | unsupported | 2.613 ± 0.188 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `1024x64` | 0.008 ± 0.001 | 0.011 ± 0.000 | unsupported | 0.010 ± 0.001 | 0.055 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `4096x256` | 0.162 ± 0.002 | 0.165 ± 0.005 | unsupported | 0.161 ± 0.005 | 0.231 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.012 ± 0.003 | 0.016 ± 0.007 | unsupported | 0.009 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.075 ± 0.005 | 0.083 ± 0.006 | unsupported | 0.054 ± 0.005 | 0.208 ± 0.015 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `1024x64` | 0.027 ± 0.003 | 0.034 ± 0.004 | unsupported | 0.063 ± 0.002 | 0.130 ± 0.008 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `4096x256` | 0.542 ± 0.208 | 0.525 ± 0.210 | unsupported | 0.911 ± 0.119 | 1.730 ± 0.039 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.048 ± 0.003 | 0.055 ± 0.011 | unsupported | 0.070 ± 0.004 | 0.120 ± 0.008 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 0.311 ± 0.093 | 0.305 ± 0.086 | unsupported | 0.397 ± 0.004 | 1.253 ± 0.124 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | 0.024 ± 0.001 | 0.024 ± 0.001 | unsupported | 0.055 ± 0.001 | 0.150 ± 0.003 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | 0.425 ± 0.071 | 0.436 ± 0.064 | unsupported | 0.966 ± 0.124 | 1.387 ± 0.052 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.017 ± 0.001 | 0.017 ± 0.001 | unsupported | 0.055 ± 0.004 | 0.109 ± 0.003 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.210 ± 0.016 | 0.203 ± 0.017 | unsupported | 0.464 ± 0.016 | 0.848 ± 0.030 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | 0.025 ± 0.000 | 0.026 ± 0.001 | unsupported | 0.056 ± 0.001 | 0.150 ± 0.001 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | 0.459 ± 0.052 | 0.443 ± 0.092 | unsupported | 0.942 ± 0.116 | 1.430 ± 0.042 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.018 ± 0.002 | 0.018 ± 0.003 | unsupported | 0.057 ± 0.003 | 0.121 ± 0.014 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 0.209 ± 0.011 | 0.211 ± 0.014 | unsupported | 0.471 ± 0.007 | 0.841 ± 0.052 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `1024x64` | 0.061 ± 0.002 | 0.082 ± 0.013 | unsupported | 0.077 ± 0.005 | 0.220 ± 0.011 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `4096x256` | 1.273 ± 0.042 | 1.293 ± 0.042 | unsupported | 0.909 ± 0.014 | 2.640 ± 0.050 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.103 ± 0.013 | 0.114 ± 0.006 | unsupported | 0.051 ± 0.011 | 0.197 ± 0.010 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 0.727 ± 0.040 | 0.784 ± 0.024 | unsupported | 0.292 ± 0.004 | 1.796 ± 0.195 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | 0.073 ± 0.001 | 0.077 ± 0.000 | unsupported | 0.121 ± 0.002 | 0.230 ± 0.009 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | 1.237 ± 0.006 | 1.192 ± 0.025 | unsupported | 2.399 ± 0.105 | 2.906 ± 0.118 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.041 ± 0.002 | 0.042 ± 0.002 | unsupported | 0.107 ± 0.001 | 0.154 ± 0.006 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 0.552 ± 0.002 | 0.561 ± 0.012 | unsupported | 0.869 ± 0.004 | 1.489 ± 0.053 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `1024x64` | 0.612 ± 0.033 | 1.077 ± 0.057 | unsupported | 0.252 ± 0.020 | 0.150 ± 0.001 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `4096x256` | 10.222 ± 0.122 | 18.450 ± 1.105 | unsupported | 6.527 ± 0.110 | 1.510 ± 0.043 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 0.455 ± 0.009 | 0.933 ± 0.020 | unsupported | 0.250 ± 0.009 | 0.116 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 5.519 ± 0.084 | 13.715 ± 0.705 | unsupported | 2.520 ± 0.235 | 0.848 ± 0.094 | - | - |
| cpu/output_reuse | `add_into` | f64 | 1 | `33554432` | 51.514 ± 0.486 | - | unsupported | 50.505 ± 0.274 | - | 47.746 ± 0.182 | 48.714 ± 0.616 |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 24.731 ± 0.488 | - | unsupported | 24.781 ± 1.273 | - | 47.299 ± 0.346 | 24.650 ± 0.994 |
| cpu/output_reuse | `conj_into` | c64 | 1 | `16777216` | 44.073 ± 0.445 | - | unsupported | 38.751 ± 0.376 | - | 36.274 ± 0.307 | 39.662 ± 1.203 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 18.529 ± 0.431 | - | unsupported | 16.992 ± 0.355 | - | 36.174 ± 0.065 | 16.104 ± 0.278 |
| cpu/output_reuse | `copy_read_into` | f64 | 1 | `33554432` | 21.682 ± 0.290 | - | unsupported | 38.160 ± 0.356 | - | 20.811 ± 0.446 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 17.668 ± 0.159 | - | unsupported | 17.166 ± 0.306 | - | 20.996 ± 0.302 | - |
| cpu/output_reuse | `div_into` | f64 | 1 | `33554432` | 50.392 ± 0.255 | - | unsupported | 48.960 ± 0.284 | - | 48.136 ± 0.453 | 48.823 ± 1.231 |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 23.760 ± 0.492 | - | unsupported | 23.954 ± 0.141 | - | 47.020 ± 0.353 | 24.064 ± 0.364 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 1 | `1024x1024` | 25.662 ± 1.739 | - | unsupported | 25.752 ± 0.186 | - | 26.583 ± 1.589 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 14.139 ± 0.801 | - | unsupported | 11.956 ± 0.279 | - | 14.396 ± 0.270 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 1 | `1024x1024` | 27.588 ± 0.873 | - | unsupported | 23.699 ± 1.204 | - | 25.573 ± 0.291 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 14.564 ± 0.302 | - | unsupported | 11.981 ± 2.985 | - | 13.687 ± 0.310 | - |
| cpu/output_reuse | `mul_into` | f64 | 1 | `33554432` | 52.426 ± 0.140 | - | unsupported | 49.166 ± 0.611 | - | 48.187 ± 0.398 | 49.690 ± 1.752 |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 24.531 ± 0.063 | - | unsupported | 23.693 ± 0.550 | - | 47.693 ± 0.817 | 29.183 ± 0.665 |
| cpu/output_reuse | `neg_into` | f64 | 1 | `33554432` | 40.715 ± 0.577 | - | unsupported | 37.929 ± 0.214 | - | 37.452 ± 1.045 | 37.851 ± 0.159 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 17.404 ± 0.236 | - | unsupported | 16.488 ± 0.181 | - | 36.021 ± 0.264 | 15.998 ± 0.314 |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `256x256,rhs=16` | 0.414 ± 0.012 | unsupported | unsupported | 0.394 ± 0.004 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `768x768,rhs=16` | 6.523 ± 0.062 | unsupported | unsupported | 7.154 ± 0.756 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 0.453 ± 0.009 | unsupported | unsupported | 0.372 ± 0.011 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 4.776 ± 0.357 | unsupported | unsupported | 3.688 ± 0.201 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 1 | `33554432` | 52.051 ± 0.194 | - | unsupported | 50.233 ± 0.432 | - | 48.130 ± 0.170 | 49.383 ± 0.400 |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 24.587 ± 2.912 | - | unsupported | 24.433 ± 0.787 | - | 47.308 ± 0.101 | 24.461 ± 1.796 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 1 | `8192x1 -> 8192x4096` | 83.273 ± 0.415 | - | 0.001 ± 0.000 | 91.062 ± 0.285 | 83.746 ± 1.732 | 91.876 ± 2.208 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 35.914 ± 1.354 | - | 0.001 ± 0.000 | 30.053 ± 0.094 | 45.636 ± 0.509 | 92.928 ± 1.960 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 1 | `33554432` | 57.932 ± 2.768 | - | 57.924 ± 2.217 | 64.875 ± 0.515 | 62.113 ± 0.573 | 60.261 ± 0.467 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 22.307 ± 0.242 | - | 22.646 ± 0.321 | 22.304 ± 0.503 | 33.429 ± 0.751 | 60.002 ± 1.954 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 1 | `8192 -> 8192x8192` | 165.805 ± 5.757 | - | 166.155 ± 5.379 | 170.645 ± 4.772 | 170.295 ± 3.061 | 180.129 ± 12.504 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 57.922 ± 1.013 | - | 60.053 ± 3.429 | 60.195 ± 3.364 | 91.683 ± 2.506 | 180.191 ± 8.029 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 1 | `8388608x2x2 -> 8388608x2` | 48.327 ± 2.279 | - | 45.637 ± 0.509 | 62.404 ± 1.642 | 51.957 ± 0.545 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 17.398 ± 0.319 | - | 17.407 ± 0.379 | 23.947 ± 0.679 | 29.014 ± 0.253 | - | - |
| cpu/structural_shape | `reshape` | f64 | 1 | `33554432 -> 8192x4096` | 152.557 ± 0.434 | - | 0.001 ± 0.000 | 105.479 ± 0.328 | 102.660 ± 1.158 | 160.662 ± 1.503 | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 34.981 ± 1.614 | - | 0.001 ± 0.000 | 35.431 ± 0.315 | 40.484 ± 1.119 | 159.834 ± 1.218 | - |
| cpu/structural_shape | `transpose` | f64 | 1 | `4096x4096` | 124.318 ± 14.956 | - | 0.001 ± 0.000 | 72.196 ± 0.414 | 78.574 ± 1.939 | 217.718 ± 11.083 | 78.192 ± 1.613 |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 36.540 ± 1.905 | - | 0.001 ± 0.000 | 64.757 ± 1.088 | 36.350 ± 0.714 | 213.197 ± 6.706 | 35.033 ± 1.918 |
| cpu/structural_shape | `tril` | f64 | 1 | `4096x4096` | 45.176 ± 1.995 | - | 45.404 ± 3.116 | 52.707 ± 0.615 | 51.182 ± 1.480 | 68.987 ± 4.005 | - |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 18.632 ± 0.395 | - | 18.574 ± 0.244 | 21.295 ± 0.718 | 26.258 ± 0.170 | 66.975 ± 1.978 | - |
| cpu/structural_shape | `triu` | f64 | 1 | `4096x4096` | 47.781 ± 1.898 | - | 44.887 ± 1.108 | 47.086 ± 1.448 | 47.999 ± 0.462 | 67.108 ± 1.757 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 18.765 ± 0.166 | - | 18.245 ± 0.424 | 18.360 ± 0.841 | 26.539 ± 0.532 | 63.593 ± 2.592 | - |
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
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 6.441421 | 402588.81 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 2.739084 | 171192.75 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 2.892779 | 180798.69 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 5.445600 | 340350.00 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.624165 | 164010.31 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.872075 | 179504.69 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 18.404881 | 1150305.06 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 18.280584 | 1142536.50 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 8.513970 | 532123.12 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 9.590353 | 599397.06 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 9.017922 | 563620.12 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 4.095024 | 255939.00 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 4.654298 | 290893.62 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 4.764879 | 297804.94 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 104.409360 | 6525585.00 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 75.781807 | 4736362.94 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 77.023624 | 4813976.50 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 77.229006 | 4826812.88 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 25.388553 | 1586784.56 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 3.032833 | 189552.06 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 5.959444 | 372465.25 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 6.074649 | 379665.56 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 145.782513 | 9111407.06 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 44.443320 | 2777707.50 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 68.956324 | 4309770.25 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 69.643583 | 4352723.94 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 15.325142 | 957821.38 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 16.902344 | 1056396.50 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 295.345080 | 18459067.50 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 295.782501 | 18486406.31 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 19.119803 | 1194987.69 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 19.324393 | 1207774.56 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 205.051846 | 12815740.38 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 204.776464 | 12798529.00 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 15.403408 | 962713.00 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 14.303974 | 893998.38 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 283.112318 | 17694519.88 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 301.341213 | 18833825.81 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 18.125558 | 1132847.38 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 18.120062 | 1132503.88 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 188.962797 | 11810174.81 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 238.111494 | 14881968.38 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.584248 | 24753.88 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.403951 | 68811.73 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.449255 | 69519.61 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.239811 | 66247.05 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 6.271930 | 783991.25 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.825204 | 603150.50 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.741074 | 1092634.25 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.797492 | 1099686.50 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.486672 | 38854.25 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.250493 | 82038.95 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.399199 | 37487.48 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.549558 | 39836.84 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.189277 | 398659.62 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.188192 | 273524.00 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.937240 | 492155.00 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.992669 | 499083.62 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.473660 | 179275.94 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.976570 | 62133.91 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.072773 | 32387.08 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.128110 | 33251.72 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.989745 | 1998718.12 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.890482 | 1236310.25 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.233926 | 529240.75 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.376288 | 547036.00 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.442237 | 116284.95 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.129515 | 48898.67 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.389761 | 21715.02 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.405084 | 21954.44 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.912890 | 864111.25 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.919447 | 489930.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.112560 | 264070.00 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.140846 | 267605.75 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.490361 | 132661.89 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.161210 | 143143.91 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.545919 | 102279.98 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.817899 | 106529.67 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.670112 | 1458764.00 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 21.748676 | 2718584.50 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.901934 | 1737741.75 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.291402 | 1661425.25 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.361275 | 115019.92 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.434784 | 69293.50 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.307701 | 51682.83 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.248582 | 50759.09 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.910722 | 863840.25 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.983110 | 997888.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.893893 | 736736.62 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.868542 | 733567.75 |
| layer_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.973577 | 140212.14 |
| layer_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.988065 | 109188.52 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.126306 | 48848.53 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.711824 | 57997.25 |
| layer_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.958426 | 1869803.25 |
| layer_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.600996 | 825124.50 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.102057 | 1012757.12 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.380158 | 1047519.75 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.256657 | 144635.27 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.318661 | 51854.08 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.795581 | 90555.95 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.505464 | 101647.88 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.750322 | 1218790.25 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.159065 | 269883.12 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.622520 | 577815.00 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.080560 | 635070.00 |
| log_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.573017 | 212078.39 |
| log_softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.509032 | 70453.62 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.271525 | 66742.58 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.055094 | 78985.84 |
| log_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 22.861326 | 2857665.75 |
| log_softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.515428 | 939428.50 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.145202 | 1268150.25 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.563645 | 1320455.62 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.682835 | 198169.30 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.859410 | 44678.28 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.210460 | 112663.44 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.571614 | 118306.47 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.741714 | 1842714.25 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.619946 | 327493.25 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.804774 | 725596.75 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.197143 | 774642.88 |
| masked_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.734467 | 230226.05 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.246424 | 81975.38 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.926083 | 92595.05 |
| masked_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 35.610376 | 4451297.00 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.564333 | 1695541.62 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 14.094560 | 1761820.00 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.895788 | 232746.69 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 8.128075 | 127001.17 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 9.652678 | 150823.09 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 20.903498 | 2612937.25 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.238316 | 1029789.50 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.575630 | 1071953.75 |
| reduce_mean | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 3.539551 | 55305.48 |
| reduce_mean | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.612774 | 9574.59 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.516355 | 8068.05 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.699339 | 10927.17 |
| reduce_mean | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.846734 | 230841.75 |
| reduce_mean | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.288342 | 161042.75 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.294703 | 161837.88 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.319197 | 164899.62 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.835107 | 28673.55 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.575183 | 8987.23 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.786671 | 12291.73 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.018688 | 15917.00 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.661247 | 207655.88 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.429377 | 53672.12 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.601740 | 75217.50 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.660868 | 82608.50 |
| rms_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.298076 | 129657.44 |
| rms_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.002383 | 62537.23 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.738826 | 27169.16 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.162795 | 33793.67 |
| rms_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.842794 | 1730349.25 |
| rms_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.291128 | 911391.00 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.339498 | 542437.25 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.197923 | 524740.38 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.684821 | 120075.33 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.477004 | 69953.19 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.048631 | 47634.86 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.501311 | 54707.98 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.024308 | 1253038.50 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.177767 | 397220.88 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.486972 | 310871.50 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.443873 | 305484.12 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.610170 | 150158.91 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.526752 | 55105.50 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.508637 | 23572.45 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.536569 | 24008.89 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.098201 | 1387275.12 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.725181 | 965647.62 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.402283 | 425285.38 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.489888 | 436236.00 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.000231 | 109378.61 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.546267 | 55410.42 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.082482 | 16913.78 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.116027 | 17437.92 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.783595 | 847949.38 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.709167 | 463645.88 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.681242 | 210155.25 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.626220 | 203277.50 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.628011 | 150437.67 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.580380 | 55943.44 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.571486 | 24554.47 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.651469 | 25804.20 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.442181 | 1430272.62 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.535914 | 941989.25 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.670034 | 458754.25 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.543421 | 442927.62 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.742618 | 120978.41 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.667206 | 57300.09 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.138245 | 17785.08 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.153698 | 18026.53 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.725525 | 840690.62 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.767624 | 470953.00 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.675207 | 209400.88 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.689903 | 211237.88 |
| softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.052504 | 219570.38 |
| softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.906912 | 76670.50 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.919111 | 61236.11 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.230773 | 81730.83 |
| softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 21.116828 | 2639603.50 |
| softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.272917 | 909114.62 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.187749 | 1273468.62 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.347906 | 1293488.25 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.604514 | 196945.53 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.279771 | 51246.42 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.567095 | 102610.86 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.269415 | 113584.61 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.364967 | 1795620.88 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.335368 | 291921.00 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.812115 | 726514.38 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.270023 | 783752.88 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.728193 | 230128.02 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.759589 | 121243.58 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.701567 | 73461.98 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.945334 | 77270.84 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 23.250831 | 2906353.88 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 19.188848 | 2398606.00 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.897720 | 1237215.00 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.535819 | 1191977.38 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.861935 | 154092.73 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.823353 | 106614.89 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.606117 | 40720.58 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.710878 | 42357.47 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.908466 | 1488558.25 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.950058 | 868757.25 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.413463 | 551682.88 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.485653 | 560706.62 |
| take_along_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.628645 | 150447.58 |
| take_along_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 16.126539 | 251977.17 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 39.178544 | 612164.75 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 68.898923 | 1076545.67 |
| take_along_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.076897 | 1509612.12 |
| take_along_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 52.215843 | 6526980.38 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 81.776285 | 10222035.62 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 147.600305 | 18450038.12 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.409132 | 115767.69 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 15.986337 | 249786.52 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 29.113878 | 454904.34 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 59.686187 | 932596.67 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.785052 | 848131.50 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 20.163763 | 2520470.38 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 44.151002 | 5518875.25 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 109.717420 | 13714677.50 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 6.298016 | 393626.00 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 6.627764 | 414235.25 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 114.460349 | 7153771.81 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 104.374077 | 6523379.81 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 5.953457 | 372091.06 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 7.242981 | 452686.31 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 59.000626 | 3687539.12 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 76.409742 | 4775608.88 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.012522 | 782.62 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001652 | 103.25 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.014631 | 914.44 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001699 | 106.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000093 | 5.81 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.011924 | 745.25 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.007010 | 438.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000099 | 6.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.014485 | 905.31 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.006788 | 424.25 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000233 | 14.56 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.012276 | 767.25 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.005408 | 338.00 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000267 | 16.69 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.014116 | 882.25 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.005690 | 355.62 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000322 | 20.12 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.011345 | 709.06 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.004047 | 252.94 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000284 | 17.75 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.013709 | 856.81 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003898 | 243.62 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 13.2x faster than the slowest successful cell (`julia-base`, 53.844 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 13.0x faster than the slowest successful cell (`julia-base`, 53.844 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`julia-base`, 29.469 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`julia-base`, 29.469 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `jax-cpu` is 19.7x faster than the slowest successful cell (`pytorch-cpu`, 32.021 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 23.0x faster than the slowest successful cell (`pytorch-cpu`, 32.021 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 18.3x faster than the slowest successful cell (`pytorch-cpu`, 32.021 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 19.2x faster than the slowest successful cell (`pytorch-cpu`, 32.021 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `jax-cpu` is 14.3x faster than the slowest successful cell (`pytorch-cpu`, 11.978 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 15.9x faster than the slowest successful cell (`pytorch-cpu`, 11.978 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 16.2x faster than the slowest successful cell (`pytorch-cpu`, 11.978 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `jax-cpu` is 19.9x faster than the slowest successful cell (`pytorch-cpu`, 31.294 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 23.6x faster than the slowest successful cell (`pytorch-cpu`, 31.294 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 18.3x faster than the slowest successful cell (`pytorch-cpu`, 31.294 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 17.0x faster than the slowest successful cell (`pytorch-cpu`, 31.294 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 17.3x faster than the slowest successful cell (`pytorch-cpu`, 12.445 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 17.2x faster than the slowest successful cell (`pytorch-cpu`, 12.445 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 10.8x faster than the slowest successful cell (`julia-base`, 55.366 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 10.8x faster than the slowest successful cell (`julia-base`, 55.366 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 10.0x faster than the slowest successful cell (`julia-base`, 5.951 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 6340.4x faster than the slowest successful cell (`julia-base`, 6.943 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 4855.3x faster than the slowest successful cell (`julia-base`, 6.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 20.3x faster than the slowest successful cell (`jax-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `pytorch-cpu` is 11.7x faster than the slowest successful cell (`jax-cpu`, 0.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 34.1x faster than the slowest successful cell (`jax-cpu`, 0.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 21.4x faster than the slowest successful cell (`jax-cpu`, 0.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 24.3x faster than the slowest successful cell (`jax-cpu`, 0.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-trace` is 16.6x faster than the slowest successful cell (`jax-cpu`, 0.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x8x8`): `tenferro-direct` is 31.0x faster than the slowest successful cell (`jax-cpu`, 0.059 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x8x8`): `tenferro-trace` is 16.2x faster than the slowest successful cell (`jax-cpu`, 0.059 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x128x128`): `tenferro-direct` is 13.3x faster than the slowest successful cell (`jax-cpu`, 2.246 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x128x128`): `tenferro-trace` is 13.4x faster than the slowest successful cell (`jax-cpu`, 2.246 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 11.7x faster than the slowest successful cell (`jax-cpu`, 0.048 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x4x4`): `tenferro-direct` is 10.0x faster than the slowest successful cell (`jax-cpu`, 0.037 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `pytorch-cpu` is 13.9x faster than the slowest successful cell (`jax-cpu`, 41.609 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `pytorch-cpu` is 11.3x faster than the slowest successful cell (`jax-cpu`, 13.336 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`jax-cpu`, 13.336 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 11.5x faster than the slowest successful cell (`jax-cpu`, 13.336 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 15.6x faster than the slowest successful cell (`jax-cpu`, 9.281 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 15.3x faster than the slowest successful cell (`jax-cpu`, 9.281 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `julia-base` is 10.2x faster than the slowest successful cell (`jax-cpu`, 137.209 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `pytorch-cpu` is 16.3x faster than the slowest successful cell (`jax-cpu`, 137.209 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=1, shape=`4096x256`): `jax-cpu` is 12.2x faster than the slowest successful cell (`tenferro-eager`, 18.450 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 16.2x faster than the slowest successful cell (`tenferro-eager`, 13.715 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 94135.6x faster than the slowest successful cell (`julia-base`, 91.876 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 83493.5x faster than the slowest successful cell (`julia-base`, 92.928 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 151997.7x faster than the slowest successful cell (`julia-base`, 160.662 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 133306.0x faster than the slowest successful cell (`julia-base`, 159.834 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 222615.7x faster than the slowest successful cell (`julia-base`, 217.718 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 173613.4x faster than the slowest successful cell (`julia-base`, 213.197 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 124.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 150.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 51.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 51.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 35.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 47.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 15314.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 153.1x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 13447.5 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 33.6x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 275036.3 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2750.4x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 241181.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 603.0x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 253959.8 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2539.6x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 223882.8 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 559.7x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 137236.9 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1372.4x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 109297.8 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 273.2x faster than the bound.
