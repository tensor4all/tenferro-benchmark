# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20270101_183544/run.yaml`
- Timestamp: `2027-01-01T18:35:44.471666+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20270101_183544`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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

- CSV: `data/results/amd-cpu/cpu/public_api/20270101_183544/cpu_public_api_t1_20270101_183544.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20270101_183544/cpu_public_api_t4_20270101_183544.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 1 | `448x448` | 1.352 ± 0.008 | - | 1.362 ± 0.010 | - | 3.464 ± 0.026 | 1.961 ± 0.004 | 1.932 ± 0.278 | - |
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 0.832 ± 0.007 | - | 0.907 ± 0.008 | - | 1.405 ± 0.015 | 1.400 ± 0.026 | 1.341 ± 1.942 | - |
| cpu/complex | `conj` | - | c64 | 1 | `16777216` | 85.378 ± 0.634 | - | 85.053 ± 0.343 | - | 79.768 ± 1.520 | 83.319 ± 6.487 | 96.996 ± 1.326 | 110.884 ± 7.182 |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 27.250 ± 1.056 | - | 27.304 ± 0.289 | - | 27.795 ± 0.666 | 42.970 ± 0.354 | 93.691 ± 0.226 | 53.367 ± 3.584 |
| cpu/complex | `div` | - | c64 | 1 | `8388608` | 67.266 ± 2.259 | - | 76.218 ± 2.155 | - | 64.455 ± 1.566 | 64.526 ± 1.792 | 79.447 ± 0.638 | 81.329 ± 1.513 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 24.813 ± 0.869 | - | 24.263 ± 0.132 | - | 19.883 ± 0.216 | 32.378 ± 2.553 | 77.935 ± 1.993 | 39.119 ± 11.013 |
| cpu/complex | `dot_general` | - | c64 | 1 | `640x640` | 15.541 ± 0.494 | - | 15.193 ± 0.121 | - | 34.640 ± 0.908 | 42.874 ± 0.812 | 21.483 ± 0.089 | - |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 8.211 ± 0.117 | - | 8.252 ± 0.052 | - | 20.400 ± 0.562 | 18.198 ± 0.867 | 10.068 ± 0.036 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 1 | `640x640` | 15.159 ± 0.025 | - | unsupported | - | 34.847 ± 0.083 | 47.830 ± 0.793 | 22.862 ± 5.710 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 8.172 ± 0.060 | - | unsupported | - | 20.338 ± 0.271 | 18.192 ± 0.974 | 12.224 ± 2.850 | - |
| cpu/complex | `eig` | - | c64 | 1 | `112x112` | 3.611 ± 0.042 | - | 3.602 ± 0.018 | - | 7.064 ± 0.020 | 7.112 ± 0.017 | 7.230 ± 0.189 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 4.455 ± 0.014 | - | 4.835 ± 0.005 | - | 7.093 ± 0.061 | 9.073 ± 0.329 | 8.802 ± 0.024 | - |
| cpu/complex | `exp` | - | c64 | 1 | `4194304` | 46.137 ± 0.596 | - | 46.175 ± 1.706 | - | 68.557 ± 1.899 | 57.064 ± 0.173 | 54.652 ± 11.198 | 50.763 ± 0.230 |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 17.907 ± 0.696 | - | 17.510 ± 0.101 | - | 26.054 ± 2.357 | 29.446 ± 0.345 | 51.364 ± 9.867 | 23.530 ± 7.654 |
| cpu/complex | `log` | - | c64 | 1 | `4194304` | 59.679 ± 0.284 | - | 59.988 ± 0.648 | - | 88.766 ± 1.039 | 101.216 ± 2.348 | 80.195 ± 2.287 | 84.651 ± 12.151 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 27.165 ± 0.044 | - | 28.583 ± 11.900 | - | 35.203 ± 1.198 | 40.219 ± 1.413 | 80.454 ± 2.046 | 31.498 ± 13.003 |
| cpu/complex | `mul` | - | c64 | 1 | `8388608` | 46.347 ± 0.112 | - | 45.816 ± 0.231 | - | 47.544 ± 0.801 | 49.451 ± 8.757 | 51.842 ± 0.603 | 59.040 ± 0.678 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 16.627 ± 0.126 | - | 16.670 ± 0.314 | - | 16.717 ± 0.267 | 25.166 ± 0.830 | 52.046 ± 0.709 | 27.379 ± 2.207 |
| cpu/complex | `norm_fro` | - | c64 | 1 | `2048x1536` | 1.251 ± 0.067 | - | 10.555 ± 0.026 | - | 11.310 ± 0.275 | 11.607 ± 0.222 | 2.817 ± 0.007 | - |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.598 ± 0.044 | - | 5.099 ± 0.060 | - | 5.554 ± 0.013 | 1.919 ± 0.354 | 2.828 ± 0.012 | - |
| cpu/complex | `qr` | - | c64 | 1 | `256x256` | 2.339 ± 0.514 | - | 3.147 ± 0.764 | - | 6.262 ± 0.035 | 3.965 ± 0.011 | 4.975 ± 1.740 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 1.564 ± 0.101 | - | 1.715 ± 0.019 | - | 3.501 ± 0.024 | 3.514 ± 0.097 | 3.759 ± 0.109 | - |
| cpu/complex | `solve` | - | c64 | 1 | `384x384,rhs=8` | 1.703 ± 0.012 | - | 1.672 ± 0.011 | - | 3.659 ± 0.012 | 2.403 ± 0.032 | 2.300 ± 0.013 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 1.151 ± 0.004 | - | 1.208 ± 0.005 | - | 1.986 ± 0.022 | 1.851 ± 0.013 | 1.640 ± 0.007 | - |
| cpu/complex | `svd` | - | c64 | 1 | `160x160` | 2.500 ± 0.227 | - | 3.115 ± 0.173 | - | 4.813 ± 0.013 | 2.868 ± 0.018 | 2.950 ± 0.110 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 2.414 ± 0.013 | - | 2.388 ± 0.012 | - | 3.316 ± 0.022 | 2.989 ± 0.020 | 3.105 ± 0.050 | - |
| cpu/complex | `tensordot` | - | c64 | 1 | `640x640` | 15.938 ± 0.273 | - | 15.123 ± 0.075 | - | 35.087 ± 0.953 | 42.679 ± 0.166 | 19.701 ± 0.244 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 8.175 ± 0.402 | - | 8.200 ± 0.096 | - | 20.193 ± 0.053 | 18.120 ± 1.031 | 9.320 ± 0.116 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 1 | `1024x1024` | 16.140 ± 0.129 | - | unsupported | - | 33.493 ± 0.161 | 34.370 ± 1.619 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 9.535 ± 0.098 | - | unsupported | - | 16.921 ± 1.820 | 17.363 ± 3.435 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 1 | `33554432` | 83.819 ± 1.243 | - | 82.136 ± 0.736 | - | 81.226 ± 2.101 | 86.978 ± 1.878 | 96.901 ± 25.130 | 134.836 ± 0.965 |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 27.196 ± 0.584 | - | 27.020 ± 0.321 | - | 27.711 ± 0.308 | 44.344 ± 0.222 | 94.938 ± 27.657 | 54.732 ± 0.541 |
| cpu/elementwise_reduction | `add` | - | f64 | 1 | `33554432` | 87.794 ± 2.339 | - | 87.629 ± 1.224 | - | 90.385 ± 1.345 | 101.737 ± 2.798 | 104.132 ± 6.411 | 151.821 ± 9.088 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 30.072 ± 0.325 | - | 30.401 ± 0.682 | - | 31.051 ± 1.231 | 51.897 ± 2.101 | 100.360 ± 3.868 | 73.169 ± 19.181 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 1 | `4194304` | 8.407 ± 0.240 | - | 9.481 ± 0.330 | - | 43.941 ± 1.991 | 30.778 ± 1.037 | 44.298 ± 13.335 | 46.824 ± 7.579 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 4.948 ± 0.051 | - | 4.298 ± 0.263 | - | 19.911 ± 0.936 | 15.740 ± 0.610 | 42.526 ± 7.869 | 18.561 ± 8.371 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 1 | `8388608` | 6.223 ± 0.077 | - | 6.255 ± 0.389 | - | 24.857 ± 0.253 | 29.771 ± 1.125 | 29.095 ± 7.568 | 40.435 ± 11.675 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 5.254 ± 0.098 | - | 5.747 ± 0.051 | - | 8.946 ± 0.219 | 15.021 ± 0.082 | 23.878 ± 8.450 | 13.146 ± 12.156 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 1 | `33554432` | 13.459 ± 0.644 | - | 13.568 ± 0.248 | - | 29.257 ± 0.524 | 27.923 ± 0.746 | 14.064 ± 0.116 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 11.607 ± 4.108 | - | 11.578 ± 0.104 | - | 13.687 ± 0.115 | 17.309 ± 0.140 | 13.835 ± 0.146 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 1 | `8388608` | 7.959 ± 0.025 | - | 8.339 ± 1.864 | - | 42.467 ± 2.288 | 79.845 ± 2.062 | 50.785 ± 8.793 | 45.455 ± 11.343 |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 3.283 ± 0.015 | - | 3.321 ± 0.017 | - | 12.485 ± 0.207 | 39.485 ± 1.481 | 45.398 ± 10.987 | 19.406 ± 12.616 |
| cpu/elementwise_reduction | `div` | - | f64 | 1 | `33554432` | 92.056 ± 0.915 | - | 91.383 ± 3.525 | - | 87.988 ± 0.912 | 99.492 ± 1.688 | 100.128 ± 2.487 | 148.921 ± 2.968 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 29.482 ± 0.130 | - | 28.930 ± 0.869 | - | 30.506 ± 0.949 | 51.329 ± 1.466 | 99.643 ± 3.847 | 61.840 ± 1.462 |
| cpu/elementwise_reduction | `exp` | - | f64 | 1 | `8388608` | 4.140 ± 0.021 | - | 4.162 ± 0.036 | - | 33.507 ± 0.077 | 24.877 ± 24.051 | 38.361 ± 10.860 | 41.903 ± 12.012 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 2.537 ± 0.356 | - | 2.451 ± 0.050 | - | 9.768 ± 0.354 | 12.904 ± 0.347 | 38.734 ± 12.465 | 16.407 ± 15.886 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 1 | `4194304` | 6.271 ± 0.054 | - | 6.073 ± 0.140 | - | 15.124 ± 0.119 | 14.392 ± 0.213 | 22.037 ± 8.986 | 23.478 ± 9.324 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 2.465 ± 0.019 | - | 2.495 ± 0.019 | - | 5.030 ± 0.125 | 7.449 ± 0.109 | 22.344 ± 7.986 | 9.107 ± 8.278 |
| cpu/elementwise_reduction | `log` | - | f64 | 1 | `8388608` | 7.861 ± 0.027 | - | 7.881 ± 0.012 | - | 35.437 ± 1.637 | 43.835 ± 0.333 | 45.750 ± 11.199 | 48.480 ± 15.955 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 3.530 ± 0.014 | - | 3.556 ± 0.021 | - | 11.122 ± 0.181 | 19.944 ± 0.215 | 45.604 ± 12.365 | 18.978 ± 15.864 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 1 | `4194304` | 4.172 ± 0.033 | - | 4.153 ± 0.034 | - | 14.996 ± 0.847 | 20.650 ± 0.556 | 25.991 ± 7.953 | 26.658 ± 7.962 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 1.929 ± 0.014 | - | 1.913 ± 0.016 | - | 4.986 ± 0.056 | 10.427 ± 0.068 | 25.695 ± 9.038 | 10.771 ± 8.013 |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 1 | `1024x64` | 0.076 ± 0.001 | 0.071 ± 0.001 | unsupported | - | unsupported | 0.301 ± 0.016 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.049 ± 0.001 | 0.059 ± 0.001 | unsupported | - | unsupported | 0.198 ± 0.007 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 1 | `1024x64` | 0.065 ± 0.002 | 0.060 ± 0.002 | unsupported | - | unsupported | 0.276 ± 0.016 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.044 ± 0.001 | 0.051 ± 0.001 | unsupported | - | unsupported | 0.170 ± 0.024 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 1 | `33554432` | 95.508 ± 3.422 | - | 95.604 ± 0.913 | - | 90.686 ± 2.215 | 100.070 ± 1.992 | 108.183 ± 19.966 | 152.054 ± 2.819 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 32.877 ± 0.464 | - | 32.856 ± 0.557 | - | 30.524 ± 1.064 | 51.587 ± 2.614 | 109.005 ± 1.284 | 63.673 ± 3.005 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 1 | `33554432` | 96.047 ± 3.693 | - | 96.664 ± 14.772 | - | 90.803 ± 1.989 | 99.484 ± 0.630 | 106.082 ± 24.295 | 155.847 ± 2.978 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 33.824 ± 1.736 | - | 32.001 ± 0.733 | - | 30.781 ± 0.895 | 51.746 ± 1.283 | 104.574 ± 1.964 | 63.113 ± 5.667 |
| cpu/elementwise_reduction | `mul` | - | f64 | 1 | `33554432` | 89.429 ± 4.658 | - | 90.644 ± 1.143 | - | 87.555 ± 0.911 | 101.860 ± 1.170 | 102.819 ± 16.059 | 149.700 ± 3.593 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 30.286 ± 0.664 | - | 29.572 ± 0.590 | - | 31.224 ± 3.068 | 52.036 ± 2.278 | 99.569 ± 6.422 | 61.612 ± 1.281 |
| cpu/elementwise_reduction | `neg` | - | f64 | 1 | `33554432` | 81.225 ± 0.963 | - | 83.004 ± 1.263 | - | 81.955 ± 2.632 | 88.342 ± 2.053 | 96.215 ± 4.936 | 135.735 ± 2.372 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 27.681 ± 0.279 | - | 27.154 ± 1.101 | - | 27.996 ± 0.632 | 44.996 ± 1.538 | 96.128 ± 24.167 | 54.657 ± 2.912 |
| cpu/elementwise_reduction | `pow` | - | f64 | 1 | `4194304` | 34.019 ± 1.195 | - | 32.541 ± 0.198 | - | 23.399 ± 0.170 | 43.586 ± 0.702 | 88.192 ± 0.636 | 64.846 ± 10.266 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 14.380 ± 0.098 | - | 14.407 ± 0.180 | - | 8.510 ± 0.030 | 21.677 ± 1.156 | 91.974 ± 8.376 | 26.033 ± 13.224 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 1 | `8192x4096` | 7.867 ± 0.084 | - | 7.903 ± 0.148 | - | 6.548 ± 0.100 | 46.599 ± 1.488 | 10.312 ± 0.267 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 5.546 ± 0.153 | - | 5.594 ± 0.067 | - | 4.970 ± 0.032 | 22.642 ± 0.230 | 10.262 ± 0.066 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.808 ± 0.017 | - | 0.826 ± 0.016 | - | 0.721 ± 0.041 | 2.940 ± 0.032 | 1.040 ± 0.200 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.250 ± 0.043 | - | 0.278 ± 0.020 | - | 0.247 ± 0.027 | 2.339 ± 0.751 | 0.956 ± 0.218 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 0.744 ± 0.031 | - | 0.820 ± 0.034 | - | 2.027 ± 0.014 | 1.264 ± 0.009 | 0.568 ± 0.034 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.402 ± 0.053 | - | 0.399 ± 0.026 | - | 0.787 ± 0.121 | 0.759 ± 0.019 | 0.630 ± 0.088 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 1 | `8192x4096` | 7.112 ± 0.125 | - | 7.164 ± 0.123 | - | 6.522 ± 0.039 | 45.702 ± 3.084 | 10.316 ± 0.223 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 5.911 ± 0.019 | - | 5.883 ± 0.074 | - | 4.982 ± 0.067 | 22.466 ± 0.027 | 10.276 ± 0.082 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.814 ± 0.021 | - | 0.847 ± 0.010 | - | 0.610 ± 0.010 | 2.972 ± 0.072 | 0.934 ± 0.137 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.261 ± 0.092 | - | 0.288 ± 0.019 | - | 0.221 ± 0.025 | 1.529 ± 0.020 | 0.917 ± 0.146 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 0.828 ± 0.077 | - | 0.847 ± 0.034 | - | 2.033 ± 0.026 | 1.298 ± 0.025 | 0.575 ± 0.067 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.404 ± 0.028 | - | 0.400 ± 0.027 | - | 0.764 ± 0.020 | 0.719 ± 0.013 | 0.623 ± 0.129 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 1 | `8192x4096` | 6.077 ± 0.042 | - | 6.069 ± 0.058 | - | 5.777 ± 0.026 | 22.738 ± 0.193 | 6.356 ± 0.022 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 5.200 ± 0.043 | - | 5.757 ± 0.051 | - | 5.032 ± 0.023 | 11.644 ± 0.286 | 6.214 ± 0.168 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.633 ± 0.046 | - | 0.653 ± 0.039 | - | 0.530 ± 0.022 | 0.959 ± 0.018 | 0.442 ± 0.073 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.220 ± 0.009 | - | 0.267 ± 0.033 | - | 0.228 ± 0.024 | 0.509 ± 0.034 | 0.543 ± 0.033 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 0.973 ± 0.072 | - | 0.964 ± 0.020 | - | 1.738 ± 0.021 | 1.155 ± 0.019 | 0.540 ± 0.065 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.461 ± 0.034 | - | 0.474 ± 0.035 | - | 0.850 ± 0.016 | 0.660 ± 0.014 | 0.654 ± 0.081 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 1 | `8192x4096` | 5.934 ± 0.046 | - | 6.986 ± 0.062 | - | 5.919 ± 0.170 | 18.952 ± 0.284 | 6.075 ± 0.075 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 5.588 ± 0.360 | - | 5.724 ± 0.062 | - | 5.310 ± 0.050 | 9.526 ± 0.108 | 6.173 ± 0.109 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.574 ± 0.037 | - | 0.621 ± 0.025 | - | 0.508 ± 0.016 | 0.888 ± 0.012 | 0.506 ± 0.042 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.220 ± 0.034 | - | 0.256 ± 0.028 | - | 0.221 ± 0.027 | 0.482 ± 0.024 | 0.550 ± 0.105 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.541 ± 0.022 | 0.571 ± 0.015 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.217 ± 0.010 | 0.235 ± 0.006 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 0.888 ± 0.007 | 0.708 ± 0.073 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.446 ± 0.006 | 0.463 ± 0.004 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 0.890 ± 0.042 | - | 0.970 ± 0.065 | - | 1.758 ± 0.012 | 1.141 ± 0.004 | 0.549 ± 0.148 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.451 ± 0.027 | - | 0.443 ± 0.025 | - | 0.833 ± 0.045 | 0.666 ± 0.026 | 0.591 ± 0.069 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 1 | `8388608` | 25.478 ± 0.376 | - | 21.643 ± 0.603 | - | 40.715 ± 1.434 | 45.109 ± 0.493 | 52.172 ± 17.213 | 55.493 ± 10.849 |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 8.603 ± 0.070 | - | 9.808 ± 0.252 | - | 12.854 ± 0.132 | 24.544 ± 0.602 | 43.605 ± 11.165 | 18.341 ± 9.784 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 1 | `33554432` | 84.548 ± 1.205 | - | 83.790 ± 0.340 | - | 93.599 ± 2.541 | 134.129 ± 5.459 | 169.816 ± 0.724 | 171.612 ± 36.437 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 26.783 ± 1.082 | - | 27.696 ± 1.265 | - | 29.581 ± 0.783 | 69.054 ± 2.430 | 170.646 ± 33.117 | 72.798 ± 29.704 |
| cpu/elementwise_reduction | `select` | - | f64 | 1 | `33554432` | 91.238 ± 1.520 | - | 89.890 ± 5.804 | - | 107.179 ± 9.508 | 106.922 ± 3.611 | 114.158 ± 46.023 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 31.699 ± 0.684 | - | 30.236 ± 0.805 | - | 36.070 ± 1.054 | 55.118 ± 0.902 | 106.955 ± 6.737 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 1 | `33554432` | 88.194 ± 3.279 | - | 87.417 ± 5.027 | - | 89.324 ± 0.400 | 92.100 ± 1.023 | 99.271 ± 2.111 | 138.120 ± 4.848 |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 28.342 ± 0.548 | - | 28.014 ± 0.856 | - | 30.454 ± 0.609 | 47.123 ± 0.618 | 97.774 ± 9.269 | 55.780 ± 0.947 |
| cpu/elementwise_reduction | `sin` | - | f64 | 1 | `8388608` | 5.945 ± 0.011 | - | 5.956 ± 0.021 | - | 43.669 ± 0.507 | 77.422 ± 1.842 | 51.614 ± 8.116 | 51.343 ± 8.695 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 2.645 ± 0.013 | - | 2.716 ± 0.021 | - | 12.842 ± 0.317 | 39.344 ± 1.618 | 43.018 ± 8.451 | 17.070 ± 11.474 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 1 | `33554432` | 85.313 ± 3.660 | - | 83.550 ± 3.263 | - | 123.615 ± 1.565 | 87.064 ± 2.859 | 140.534 ± 6.381 | 143.348 ± 16.984 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 26.985 ± 0.237 | - | 26.737 ± 0.610 | - | 40.346 ± 0.882 | 45.025 ± 1.729 | 143.387 ± 0.387 | 59.865 ± 3.803 |
| cpu/elementwise_reduction | `sub` | - | f64 | 1 | `33554432` | 90.848 ± 1.100 | - | 90.962 ± 0.912 | - | 89.941 ± 1.136 | 99.802 ± 0.721 | 104.130 ± 4.201 | 151.572 ± 0.784 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 30.423 ± 0.241 | - | 29.596 ± 0.571 | - | 30.215 ± 0.375 | 51.380 ± 0.304 | 100.323 ± 18.975 | 62.526 ± 0.543 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 1 | `8388608` | 15.305 ± 1.067 | - | 14.508 ± 0.129 | - | 54.361 ± 3.351 | 24.499 ± 0.058 | 47.656 ± 11.504 | 53.403 ± 13.596 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 7.812 ± 0.390 | - | 8.268 ± 0.671 | - | 17.449 ± 0.268 | 13.002 ± 0.136 | 49.131 ± 13.536 | 20.073 ± 15.985 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 1 | `33554432` | 89.518 ± 1.873 | 88.818 ± 0.163 | unsupported | - | 105.798 ± 5.939 | 107.639 ± 1.149 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 30.649 ± 4.078 | 30.189 ± 0.164 | unsupported | - | 35.847 ± 0.989 | 54.686 ± 1.090 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 1 | `1048576+1048576` | 0.557 ± 0.020 | - | 0.597 ± 0.021 | - | 0.416 ± 0.034 | 0.566 ± 0.009 | 5.017 ± 2.425 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.198 ± 0.020 | - | 0.211 ± 0.022 | - | 0.193 ± 0.033 | 0.568 ± 0.027 | 5.199 ± 2.539 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 1 | `4194304 -> 2097152` | 0.432 ± 0.024 | - | 0.518 ± 0.029 | - | 0.493 ± 0.031 | 0.509 ± 0.037 | 5.054 ± 2.441 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.193 ± 0.034 | - | 0.236 ± 0.012 | - | 0.209 ± 0.025 | 0.266 ± 0.015 | 5.188 ± 2.922 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 1 | `2097152` | 0.721 ± 0.040 | - | unsupported | - | 0.704 ± 0.081 | 0.809 ± 0.131 | 5.226 ± 3.456 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.420 ± 0.048 | - | unsupported | - | 0.419 ± 0.045 | 0.581 ± 0.043 | 11.524 ± 11.424 | - |
| cpu/indexing_layout | `gather` | - | f64 | 1 | `262144` | 0.190 ± 0.011 | - | 0.190 ± 0.001 | - | 0.346 ± 0.008 | 0.207 ± 0.065 | 0.794 ± 0.061 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.150 ± 0.003 | - | 0.165 ± 0.003 | - | 0.172 ± 0.005 | 0.124 ± 0.005 | 0.845 ± 0.093 | - |
| cpu/indexing_layout | `pad` | - | f64 | 1 | `2097152` | 0.463 ± 0.122 | - | 0.550 ± 0.034 | - | 0.637 ± 0.055 | 0.608 ± 0.027 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.204 ± 0.014 | - | 0.221 ± 0.035 | - | 0.287 ± 0.042 | 0.345 ± 0.012 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 1 | `2097152` | 0.487 ± 0.037 | - | 0.512 ± 0.032 | - | 0.446 ± 0.026 | 0.498 ± 0.027 | 0.827 ± 9.789 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.201 ± 0.025 | - | 0.219 ± 0.030 | - | 0.204 ± 0.028 | 0.437 ± 0.018 | 6.101 ± 7.730 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 1 | `262144` | 0.372 ± 0.010 | - | 0.376 ± 0.006 | - | 0.199 ± 0.007 | 0.198 ± 0.021 | 0.887 ± 0.152 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 0.536 ± 0.035 | - | 0.401 ± 0.015 | - | 0.223 ± 0.009 | 0.221 ± 0.051 | 0.945 ± 0.112 | - |
| cpu/indexing_layout | `slice` | - | f64 | 1 | `4194304 -> 2096128` | 0.991 ± 0.010 | - | 0.001 ± 0.000 | - | 1.196 ± 0.135 | 0.858 ± 0.195 | 6.762 ± 2.717 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.594 ± 0.038 | - | 0.001 ± 0.000 | - | 0.656 ± 0.036 | 0.625 ± 0.138 | 6.829 ± 3.404 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x2x2` | 0.060 ± 0.000 | - | 0.060 ± 0.000 | - | 0.042 ± 0.000 | 0.065 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x4x4` | 0.097 ± 0.001 | - | 0.098 ± 0.000 | - | 0.059 ± 0.000 | 0.099 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x8x8` | 0.186 ± 0.010 | - | 0.192 ± 0.001 | - | 0.150 ± 0.001 | 0.175 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x128x128` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | - | 0.099 ± 0.001 | 0.075 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x32x32` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x128x128` | 0.169 ± 0.001 | - | 0.172 ± 0.000 | - | 0.793 ± 0.006 | 0.420 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x32x32` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.019 ± 0.000 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.057 ± 0.000 | - | 0.059 ± 0.000 | - | 0.044 ± 0.000 | 0.056 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.093 ± 0.000 | - | 0.096 ± 0.001 | - | 0.068 ± 0.000 | 0.083 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.074 ± 0.000 | - | 0.078 ± 0.002 | - | 0.166 ± 0.001 | 0.191 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.034 ± 0.000 | - | 0.052 ± 0.000 | - | 0.087 ± 0.001 | 0.067 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.084 ± 0.000 | - | 0.110 ± 0.002 | - | 0.720 ± 0.011 | 0.730 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.012 ± 0.000 | - | 0.021 ± 0.005 | - | 0.026 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x2x2` | 0.347 ± 0.007 | - | 0.347 ± 0.005 | - | 0.397 ± 0.007 | 0.509 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x4x4` | 1.300 ± 0.004 | - | 1.301 ± 0.006 | - | 1.332 ± 0.006 | 1.690 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x8x8` | 3.957 ± 0.029 | - | 3.998 ± 0.014 | - | 4.077 ± 0.005 | 5.781 ± 0.114 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x128x128` | 0.640 ± 0.006 | - | 0.637 ± 0.006 | - | 1.965 ± 0.017 | 1.522 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x32x32` | 0.044 ± 0.001 | - | 0.045 ± 0.000 | - | 0.066 ± 0.000 | 0.094 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x8x8` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.016 ± 0.000 | 0.040 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x8x8` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | - | 0.019 ± 0.000 | 0.045 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x128x128` | 5.078 ± 0.007 | - | 5.063 ± 0.033 | - | 15.614 ± 0.075 | 13.032 ± 0.083 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x32x32` | 0.345 ± 0.006 | - | 0.343 ± 0.009 | - | 0.512 ± 0.006 | 0.586 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x8x8` | 0.032 ± 0.000 | - | 0.033 ± 0.000 | - | 0.035 ± 0.000 | 0.068 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.146 ± 0.001 | - | 0.161 ± 0.008 | - | 0.558 ± 0.006 | 0.551 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.467 ± 0.011 | - | 0.469 ± 0.018 | - | 1.328 ± 0.006 | 1.485 ± 0.067 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 1.360 ± 0.008 | - | 1.404 ± 0.014 | - | 5.123 ± 0.012 | 3.883 ± 0.069 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 0.662 ± 0.009 | - | 0.672 ± 0.022 | - | 1.272 ± 0.018 | 1.808 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.047 ± 0.003 | - | 0.047 ± 0.000 | - | 0.086 ± 0.001 | 0.085 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.005 ± 0.002 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.016 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | - | 0.019 ± 0.000 | 0.035 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 2.344 ± 0.013 | - | 2.328 ± 0.042 | - | 9.984 ± 0.048 | 13.989 ± 1.469 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.151 ± 0.002 | - | 0.153 ± 0.003 | - | 0.659 ± 0.008 | 0.976 ± 0.547 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.011 ± 0.000 | - | 0.013 ± 0.002 | - | 0.014 ± 0.002 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.032 ± 0.000 | - | 0.034 ± 0.000 | - | 0.035 ± 0.000 | 0.058 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x2x2` | 0.276 ± 0.007 | - | 0.280 ± 0.007 | - | 0.221 ± 0.001 | 0.206 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x4x4` | 1.156 ± 0.006 | - | 1.157 ± 0.005 | - | 1.155 ± 0.004 | 1.141 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x8x8` | 3.459 ± 0.007 | - | 3.465 ± 0.012 | - | 3.481 ± 0.005 | 4.070 ± 1.336 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x128x128` | 0.403 ± 0.011 | - | 0.398 ± 0.008 | - | 0.844 ± 0.006 | 0.841 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x32x32` | 0.041 ± 0.001 | - | 0.042 ± 0.001 | - | 0.047 ± 0.000 | 0.072 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x8x8` | 0.014 ± 0.000 | - | 0.016 ± 0.000 | - | 0.017 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x128x128` | 3.190 ± 0.015 | - | 3.185 ± 0.023 | - | 6.553 ± 0.011 | 6.345 ± 0.094 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x32x32` | 0.303 ± 0.006 | - | 0.305 ± 0.007 | - | 0.349 ± 0.006 | 0.457 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x8x8` | 0.028 ± 0.000 | - | 0.029 ± 0.000 | - | 0.030 ± 0.000 | 0.049 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.278 ± 0.005 | - | 0.281 ± 0.006 | - | 0.360 ± 0.007 | 0.205 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 0.410 ± 0.008 | - | 0.413 ± 0.006 | - | 1.138 ± 0.010 | 0.766 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 1.188 ± 0.009 | - | 1.214 ± 0.013 | - | 4.593 ± 0.009 | 2.736 ± 0.626 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 0.404 ± 0.011 | - | 0.400 ± 0.008 | - | 0.641 ± 0.019 | 1.003 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.001 | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.042 ± 0.000 | - | 0.042 ± 0.001 | - | 0.065 ± 0.001 | 0.066 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.002 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.002 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.001 | - | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.017 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 1.340 ± 0.013 | - | 1.368 ± 0.013 | - | 5.011 ± 0.279 | 7.997 ± 1.075 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.002 | - | 0.008 ± 0.000 | 0.008 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.124 ± 0.002 | - | 0.129 ± 0.006 | - | 0.478 ± 0.009 | 0.266 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.017 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.028 ± 0.000 | - | 0.030 ± 0.000 | - | 0.030 ± 0.000 | 0.044 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x2x2` | 0.225 ± 0.008 | - | 0.226 ± 0.004 | - | 0.117 ± 0.001 | 0.198 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x4x4` | 0.850 ± 0.005 | - | 0.834 ± 0.003 | - | 0.590 ± 0.014 | 1.134 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x8x8` | 2.321 ± 0.001 | - | 2.321 ± 0.005 | - | 1.835 ± 0.006 | 3.885 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x128x128` | 0.338 ± 0.005 | - | 0.341 ± 0.006 | - | 0.358 ± 0.007 | 0.805 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.007 ± 0.003 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x32x32` | 0.026 ± 0.001 | - | 0.027 ± 0.000 | - | 0.024 ± 0.000 | 0.074 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.012 ± 0.001 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x128x128` | 2.702 ± 0.010 | - | 2.755 ± 0.016 | - | 2.856 ± 0.011 | 6.281 ± 0.078 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x32x32` | 0.193 ± 0.000 | - | 0.196 ± 0.008 | - | 0.150 ± 0.001 | 0.438 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x8x8` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.018 ± 0.000 | 0.053 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.231 ± 0.013 | - | 0.231 ± 0.002 | - | 0.198 ± 0.011 | 0.192 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 0.300 ± 0.009 | - | 0.299 ± 0.007 | - | 0.594 ± 0.140 | 1.000 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 0.774 ± 0.008 | - | 0.761 ± 0.028 | - | 2.113 ± 0.002 | 2.246 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.339 ± 0.007 | - | 0.338 ± 0.006 | - | 0.405 ± 0.010 | 0.999 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.026 ± 0.001 | - | 0.027 ± 0.000 | - | 0.028 ± 0.002 | 0.066 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.001 | - | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.002 | - | 0.009 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.010 ± 0.000 | - | 0.013 ± 0.003 | - | 0.012 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 0.949 ± 0.012 | - | 0.971 ± 0.042 | - | 3.116 ± 0.112 | 7.340 ± 1.761 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.002 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.074 ± 0.001 | - | 0.084 ± 0.003 | - | 0.176 ± 0.008 | 0.235 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.018 ± 0.000 | 0.045 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x2x2` | 0.081 ± 0.000 | - | 0.081 ± 0.000 | - | 0.095 ± 0.050 | 0.072 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x4x4` | 0.139 ± 0.001 | - | 0.140 ± 0.002 | - | 0.129 ± 0.000 | 0.125 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x8x8` | 0.368 ± 0.005 | - | 0.371 ± 0.007 | - | 0.297 ± 0.072 | 0.314 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x128x128` | 0.067 ± 0.001 | - | 0.069 ± 0.001 | - | 0.096 ± 0.000 | 0.109 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.002 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x32x32` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x64x24` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.016 ± 0.001 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x128x128` | 0.512 ± 0.008 | - | 0.511 ± 0.007 | - | 0.960 ± 0.086 | 0.729 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x32x32` | 0.033 ± 0.000 | - | 0.035 ± 0.000 | - | 0.044 ± 0.000 | 0.066 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.076 ± 0.000 | - | 0.077 ± 0.000 | - | 0.079 ± 0.001 | 0.080 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.135 ± 0.002 | - | 0.133 ± 0.002 | - | 0.108 ± 0.000 | 0.118 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.168 ± 0.007 | - | 0.194 ± 0.007 | - | 0.178 ± 0.009 | 0.339 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.088 ± 0.001 | - | 0.099 ± 0.001 | - | 0.110 ± 0.003 | 0.111 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.016 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | - | 0.010 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.017 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.011 ± 0.001 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | - | 0.011 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.002 | - | 0.012 ± 0.001 | 0.013 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.012 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | - | 0.012 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.002 | - | 0.012 ± 0.000 | 0.008 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.225 ± 0.003 | - | 0.240 ± 0.006 | - | 0.349 ± 0.011 | 0.517 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.002 ± 0.001 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.023 ± 0.000 | - | 0.031 ± 0.004 | - | 0.032 ± 0.000 | 0.080 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.002 | - | 0.013 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.014 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x2x2` | 0.162 ± 0.000 | - | 0.163 ± 0.001 | - | 0.107 ± 0.000 | 0.163 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x4x4` | 0.375 ± 0.007 | - | 0.387 ± 0.006 | - | 0.293 ± 0.017 | 0.430 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x8x8` | 0.981 ± 0.001 | - | 0.955 ± 0.003 | - | 0.761 ± 0.004 | 1.199 ± 0.320 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x128x128` | 0.137 ± 0.002 | - | 0.139 ± 0.004 | - | 0.363 ± 0.005 | 0.334 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x32x32` | 0.012 ± 0.001 | - | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.032 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x64x24` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.016 ± 0.000 | 0.034 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x128x128` | 1.068 ± 0.024 | - | 1.072 ± 0.005 | - | 3.781 ± 1.691 | 2.522 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x32x32` | 0.072 ± 0.003 | - | 0.073 ± 0.002 | - | 0.091 ± 0.000 | 0.121 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.157 ± 0.000 | - | 0.159 ± 0.001 | - | 0.154 ± 0.002 | 0.159 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.153 ± 0.016 | - | 0.156 ± 0.009 | - | 0.387 ± 0.006 | 0.441 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.331 ± 0.009 | - | 0.343 ± 0.002 | - | 1.020 ± 0.003 | 0.714 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.136 ± 0.001 | - | 0.140 ± 0.003 | - | 0.291 ± 0.008 | 0.423 ± 0.061 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.011 ± 0.001 | - | 0.012 ± 0.000 | - | 0.021 ± 0.000 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | - | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.022 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.001 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.002 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 0.496 ± 0.003 | - | 0.511 ± 0.007 | - | 2.251 ± 0.038 | 3.434 ± 1.725 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.001 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.038 ± 0.001 | - | 0.051 ± 0.014 | - | 0.134 ± 0.001 | 0.157 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.002 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.013 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.109 ± 0.000 | - | 0.089 ± 0.002 | - | 0.046 ± 0.000 | 0.157 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.158 ± 0.002 | - | 0.137 ± 0.002 | - | 0.066 ± 0.000 | 0.216 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.403 ± 0.010 | - | 0.393 ± 0.007 | - | 0.236 ± 0.007 | 0.439 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x128x128,rhs=1` | 0.046 ± 0.001 | - | 0.046 ± 0.000 | - | 0.078 ± 0.000 | 0.098 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.006 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x32x32,rhs=1` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x4x4,rhs=1` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x128x128,rhs=1` | 0.336 ± 0.011 | - | 0.345 ± 0.014 | - | 0.585 ± 0.007 | 0.571 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x32x32,rhs=1` | 0.028 ± 0.000 | - | 0.029 ± 0.000 | - | 0.042 ± 0.000 | 0.062 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.103 ± 0.000 | - | 0.084 ± 0.000 | - | 0.061 ± 0.000 | 0.152 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.075 ± 0.001 | - | 0.088 ± 0.004 | - | 0.082 ± 0.000 | 0.223 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.175 ± 0.009 | - | 0.186 ± 0.007 | - | 0.199 ± 0.005 | 0.489 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.062 ± 0.001 | - | 0.074 ± 0.006 | - | 0.095 ± 0.001 | 0.080 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.012 ± 0.000 | 0.005 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.012 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.012 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.012 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | - | 0.012 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.012 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | - | 0.012 ± 0.002 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.155 ± 0.003 | - | 0.181 ± 0.006 | - | 0.301 ± 0.008 | 0.423 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.013 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.020 ± 0.001 | - | 0.031 ± 0.003 | - | 0.032 ± 0.000 | 0.075 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.002 | - | 0.013 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.015 ± 0.002 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x2x2` | 0.799 ± 0.003 | - | 0.804 ± 0.002 | - | 0.870 ± 0.021 | 1.184 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x4x4` | 2.261 ± 0.007 | - | 2.239 ± 0.007 | - | 3.121 ± 0.079 | 3.072 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x8x8` | 6.434 ± 0.010 | - | 6.375 ± 0.009 | - | 10.165 ± 0.255 | 8.952 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x128x128` | 1.531 ± 0.033 | - | 1.527 ± 0.006 | - | 3.625 ± 0.080 | 2.370 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x32x32` | 0.084 ± 0.001 | - | 0.083 ± 0.000 | - | 0.137 ± 0.002 | 0.127 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x64x24` | 0.066 ± 0.002 | - | 0.067 ± 0.001 | - | 0.116 ± 0.001 | 0.122 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.014 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x8x8` | 0.020 ± 0.000 | - | 0.021 ± 0.000 | - | 0.034 ± 0.000 | 0.034 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x4x4` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.016 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x8x8` | 0.026 ± 0.000 | - | 0.027 ± 0.000 | - | 0.044 ± 0.000 | 0.043 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x128x128` | 12.140 ± 0.130 | - | 12.171 ± 0.056 | - | 28.207 ± 1.315 | 18.727 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x2x2` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x32x32` | 0.650 ± 0.006 | - | 0.642 ± 0.007 | - | 1.061 ± 0.008 | 0.897 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x4x4` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | - | 0.028 ± 0.000 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x8x8` | 0.051 ± 0.000 | - | 0.052 ± 0.000 | - | 0.082 ± 0.000 | 0.119 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 0.280 ± 0.007 | - | 0.293 ± 0.006 | - | 0.858 ± 0.376 | 1.155 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 0.760 ± 0.005 | - | 0.775 ± 0.009 | - | 3.059 ± 0.020 | 1.461 ± 0.062 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 2.104 ± 0.003 | - | 2.122 ± 0.008 | - | 11.213 ± 0.028 | 4.541 ± 1.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 1.530 ± 0.008 | - | 1.533 ± 0.012 | - | 2.886 ± 3.008 | 2.651 ± 0.187 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.083 ± 0.003 | - | 0.083 ± 0.001 | - | 0.161 ± 0.003 | 0.128 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.068 ± 0.002 | - | 0.068 ± 0.001 | - | 0.142 ± 0.001 | 0.119 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.008 ± 0.001 | - | 0.009 ± 0.000 | - | 0.014 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.020 ± 0.000 | - | 0.021 ± 0.000 | - | 0.033 ± 0.000 | 0.034 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.016 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.026 ± 0.000 | - | 0.027 ± 0.000 | - | 0.043 ± 0.000 | 0.043 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 5.475 ± 0.056 | - | 5.541 ± 0.092 | - | 21.426 ± 0.116 | 41.442 ± 20.973 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.016 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.251 ± 0.004 | - | 0.265 ± 0.009 | - | 1.229 ± 0.008 | 0.489 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.028 ± 0.000 | 0.031 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.050 ± 0.000 | - | 0.052 ± 0.000 | - | 0.080 ± 0.000 | 0.087 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x2x2` | 0.657 ± 0.006 | - | 0.657 ± 0.005 | - | 0.633 ± 0.008 | 0.703 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x4x4` | 1.825 ± 0.007 | - | 1.818 ± 0.013 | - | 2.597 ± 0.006 | 2.444 ± 0.057 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x8x8` | 5.246 ± 0.027 | - | 5.235 ± 0.107 | - | 8.435 ± 0.023 | 7.286 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x128x128` | 0.967 ± 0.007 | - | 0.976 ± 0.005 | - | 1.488 ± 0.007 | 1.267 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x32x32` | 0.068 ± 0.001 | - | 0.069 ± 0.001 | - | 0.088 ± 0.002 | 0.101 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x64x24` | 0.048 ± 0.001 | - | 0.049 ± 0.000 | - | 0.071 ± 0.001 | 0.092 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.013 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x8x8` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | - | 0.027 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x8x8` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | - | 0.035 ± 0.000 | 0.035 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x128x128` | 7.559 ± 0.247 | - | 7.361 ± 0.156 | - | 11.806 ± 0.074 | 9.919 ± 0.356 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x32x32` | 0.527 ± 0.009 | - | 0.534 ± 0.005 | - | 0.681 ± 0.005 | 0.677 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x4x4` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | - | 0.024 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x8x8` | 0.042 ± 0.000 | - | 0.044 ± 0.000 | - | 0.067 ± 0.000 | 0.074 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.644 ± 0.005 | - | 0.642 ± 0.006 | - | 0.851 ± 0.244 | 0.690 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 0.625 ± 0.005 | - | 0.628 ± 0.018 | - | 2.590 ± 0.015 | 1.100 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 1.712 ± 0.007 | - | 1.740 ± 0.014 | - | 10.186 ± 0.020 | 3.707 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 0.901 ± 0.011 | - | 0.885 ± 0.005 | - | 1.520 ± 0.010 | 1.562 ± 0.063 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.064 ± 0.002 | - | 0.065 ± 0.002 | - | 0.119 ± 0.002 | 0.099 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.047 ± 0.001 | - | 0.048 ± 0.001 | - | 0.093 ± 0.003 | 0.127 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.002 | - | 0.012 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.002 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | - | 0.027 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.021 ± 0.000 | - | 0.023 ± 0.000 | - | 0.035 ± 0.000 | 0.034 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 2.970 ± 0.037 | - | 2.983 ± 0.018 | - | 11.924 ± 0.054 | 12.503 ± 1.577 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.013 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.182 ± 0.007 | - | 0.186 ± 0.007 | - | 0.910 ± 0.003 | 0.293 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | - | 0.024 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.041 ± 0.000 | - | 0.043 ± 0.001 | - | 0.067 ± 0.000 | 0.067 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x2x2` | 0.347 ± 0.005 | - | unsupported | - | 0.175 ± 0.005 | 0.369 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x4x4` | 1.284 ± 0.005 | - | unsupported | - | 1.141 ± 0.003 | 1.458 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x8x8` | 3.582 ± 0.007 | - | unsupported | - | 3.031 ± 0.008 | 3.761 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x128x128` | 0.739 ± 0.006 | - | unsupported | - | 0.658 ± 0.010 | 0.646 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | unsupported | - | 0.004 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x32x32` | 0.035 ± 0.001 | - | unsupported | - | 0.033 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | unsupported | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x64x24` | 0.026 ± 0.000 | - | unsupported | - | 0.035 ± 0.047 | 0.033 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x8x8` | 0.011 ± 0.000 | - | unsupported | - | 0.013 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x8x8` | 0.015 ± 0.000 | - | unsupported | - | 0.016 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x128x128` | 5.891 ± 0.009 | - | unsupported | - | 5.149 ± 0.016 | 5.016 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x32x32` | 0.264 ± 0.006 | - | unsupported | - | 0.237 ± 0.000 | 0.275 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x4x4` | 0.010 ± 0.000 | - | unsupported | - | 0.012 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x8x8` | 0.028 ± 0.000 | - | unsupported | - | 0.027 ± 0.000 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.351 ± 0.010 | - | unsupported | - | 0.280 ± 0.009 | 0.362 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 0.441 ± 0.009 | - | unsupported | - | 1.136 ± 0.005 | 0.734 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.113 ± 0.004 | - | unsupported | - | 4.041 ± 0.007 | 1.936 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 0.772 ± 0.006 | - | unsupported | - | 0.771 ± 0.013 | 0.772 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.041 ± 0.002 | - | unsupported | - | 0.043 ± 0.002 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | unsupported | - | 0.007 ± 0.002 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.030 ± 0.002 | - | unsupported | - | 0.036 ± 0.002 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.014 ± 0.000 | - | unsupported | - | 0.013 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | unsupported | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.018 ± 0.000 | - | unsupported | - | 0.016 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 1.767 ± 0.015 | - | unsupported | - | 5.947 ± 0.369 | 6.208 ± 0.138 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.008 ± 0.002 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.090 ± 0.001 | - | unsupported | - | 0.304 ± 0.041 | 0.159 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.011 ± 0.000 | - | unsupported | - | 0.017 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.034 ± 0.002 | - | unsupported | - | 0.027 ± 0.000 | 0.033 ± 0.001 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.748 ± 0.011 | - | unsupported | - | 0.622 ± 0.007 | 2.148 ± 0.020 | 1.545 ± 0.041 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.062 ± 0.000 | - | unsupported | - | 0.030 ± 0.001 | 0.065 ± 0.001 | 0.077 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.105 ± 0.002 | - | unsupported | - | 0.042 ± 0.001 | 0.103 ± 0.001 | 0.125 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.250 ± 0.017 | - | unsupported | - | 0.139 ± 0.001 | 0.260 ± 0.009 | 0.448 ± 0.082 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.329 ± 0.012 | - | unsupported | - | 0.283 ± 0.008 | 0.588 ± 0.079 | 1.515 ± 0.045 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.089 ± 0.002 | - | unsupported | - | 0.031 ± 0.001 | 0.058 ± 0.001 | 0.054 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.155 ± 0.002 | - | unsupported | - | 0.039 ± 0.001 | 0.096 ± 0.001 | 0.093 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.134 ± 0.004 | - | unsupported | - | 0.079 ± 0.001 | 0.305 ± 0.012 | 0.422 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.342 ± 0.009 | - | unsupported | - | 0.218 ± 0.001 | 0.472 ± 0.021 | 0.247 ± 0.010 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.032 ± 0.000 | - | unsupported | - | 0.021 ± 0.000 | 0.115 ± 0.001 | 0.037 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.038 ± 0.000 | - | unsupported | - | 0.027 ± 0.000 | 0.140 ± 0.002 | 0.063 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.133 ± 0.001 | - | unsupported | - | 0.099 ± 0.000 | 0.218 ± 0.011 | 0.120 ± 0.017 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.177 ± 0.001 | - | unsupported | - | 0.275 ± 0.006 | 0.519 ± 0.059 | 0.209 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.050 ± 0.002 | - | unsupported | - | 0.035 ± 0.001 | 0.104 ± 0.008 | 0.033 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.060 ± 0.001 | - | unsupported | - | 0.047 ± 0.002 | 0.128 ± 0.002 | 0.054 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.081 ± 0.000 | - | unsupported | - | 0.122 ± 0.001 | 0.218 ± 0.011 | 0.099 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.190 ± 0.010 | - | 0.188 ± 0.001 | - | 0.118 ± 0.003 | 0.211 ± 0.007 | 0.175 ± 0.024 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.025 ± 0.000 | - | 0.026 ± 0.000 | - | 0.038 ± 0.001 | 0.050 ± 0.001 | 0.030 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.029 ± 0.000 | - | 0.030 ± 0.000 | - | 0.046 ± 0.000 | 0.059 ± 0.002 | 0.044 ± 0.010 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.081 ± 0.000 | - | 0.084 ± 0.000 | - | 0.069 ± 0.001 | 0.099 ± 0.002 | 0.086 ± 0.005 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.085 ± 0.000 | - | 0.096 ± 0.007 | - | 0.139 ± 0.002 | 0.312 ± 0.023 | 0.123 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.040 ± 0.002 | - | 0.026 ± 0.000 | - | 0.058 ± 0.002 | 0.048 ± 0.002 | 0.025 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.029 ± 0.000 | - | 0.030 ± 0.000 | - | 0.069 ± 0.003 | 0.061 ± 0.002 | 0.035 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.043 ± 0.000 | - | 0.054 ± 0.001 | - | 0.090 ± 0.001 | 0.106 ± 0.002 | 0.062 ± 0.001 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 1 | `1536x1536` | 13.092 ± 0.136 | - | 13.574 ± 0.219 | - | 44.173 ± 0.080 | 44.639 ± 1.012 | 30.845 ± 5.723 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 8.177 ± 0.065 | - | 8.646 ± 0.062 | - | 17.322 ± 0.736 | 37.976 ± 12.255 | 26.722 ± 9.013 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 1 | `1024x1024` | 8.471 ± 0.134 | - | 6.943 ± 0.040 | - | 18.607 ± 0.499 | 11.798 ± 0.145 | 9.767 ± 2.234 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 6.725 ± 0.063 | - | 4.527 ± 0.082 | - | 6.825 ± 0.133 | 6.996 ± 1.089 | 5.730 ± 0.128 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 1 | `160x160` | 3.828 ± 0.016 | - | 3.797 ± 0.024 | - | 4.713 ± 0.032 | 4.218 ± 0.034 | 4.342 ± 0.103 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 4.488 ± 0.072 | - | 4.808 ± 0.021 | - | 5.758 ± 0.074 | 5.693 ± 0.153 | 5.389 ± 0.046 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 1 | `192x192` | 4.842 ± 0.027 | - | 4.711 ± 0.066 | - | 5.203 ± 0.015 | 5.385 ± 0.129 | 5.521 ± 0.083 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 5.609 ± 0.011 | - | 5.668 ± 0.015 | - | 6.110 ± 0.088 | 7.275 ± 0.109 | 6.913 ± 0.031 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 1 | `512x512` | 6.863 ± 0.016 | - | 6.783 ± 0.017 | - | 10.979 ± 0.249 | 18.609 ± 0.077 | 7.974 ± 0.138 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 6.262 ± 0.033 | - | 6.228 ± 0.034 | - | 8.586 ± 0.019 | 17.992 ± 2.560 | 6.377 ± 0.074 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `256x128` | 0.125 ± 0.005 | 0.129 ± 0.002 | unsupported | - | 0.377 ± 0.001 | 0.400 ± 0.014 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `768x384` | 2.194 ± 0.003 | 2.237 ± 0.070 | unsupported | - | 5.315 ± 0.175 | 4.387 ± 0.050 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.148 ± 0.007 | 0.233 ± 0.015 | unsupported | - | 0.285 ± 0.002 | 0.626 ± 0.026 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 1.909 ± 0.021 | 2.155 ± 0.142 | unsupported | - | 3.328 ± 0.113 | 4.344 ± 0.260 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 1 | `768x768` | 11.887 ± 0.096 | - | 11.947 ± 0.052 | - | 26.358 ± 0.524 | 18.464 ± 0.111 | 13.108 ± 0.244 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 7.400 ± 0.038 | - | 7.404 ± 0.070 | - | 12.868 ± 0.055 | 10.658 ± 0.948 | 7.803 ± 0.022 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 1 | `768x384,rhs=16` | - | 4.520 ± 0.022 | 4.566 ± 0.028 | - | 5.669 ± 0.049 | 27.663 ± 0.363 | 3.452 ± 0.053 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 3.177 ± 0.040 | 3.343 ± 0.036 | - | 3.438 ± 0.123 | 26.652 ± 3.420 | 3.093 ± 0.070 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 1 | `1024x1024` | 8.603 ± 0.119 | - | 8.496 ± 0.053 | - | 21.582 ± 0.799 | 18.385 ± 0.048 | 11.867 ± 7.244 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 6.492 ± 0.065 | - | 6.122 ± 0.076 | - | 9.390 ± 0.203 | 13.492 ± 3.151 | 14.289 ± 9.598 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 1 | `2048x2048` | 0.538 ± 0.038 | - | 0.605 ± 0.032 | - | 0.781 ± 0.038 | 14.631 ± 0.272 | 1.887 ± 0.003 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.227 ± 0.014 | - | 0.258 ± 0.173 | - | 0.784 ± 0.047 | 2.010 ± 0.016 | 1.879 ± 0.005 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 1 | `512x256` | 6.218 ± 0.055 | - | 6.272 ± 0.048 | - | 12.457 ± 0.373 | 9.942 ± 0.051 | 11.030 ± 1.898 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 6.985 ± 0.140 | - | 5.912 ± 0.019 | - | 9.637 ± 0.053 | 10.296 ± 0.454 | 9.757 ± 0.620 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 1 | `512x256` | 6.165 ± 0.025 | - | 6.243 ± 0.016 | - | 12.506 ± 0.171 | 10.050 ± 0.493 | 9.378 ± 0.205 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 6.925 ± 0.045 | - | 5.919 ± 0.027 | - | 9.613 ± 0.024 | 10.512 ± 0.087 | 9.693 ± 5.158 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `256x128` | 0.412 ± 0.014 | 0.436 ± 0.004 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `768x384` | 8.938 ± 0.615 | 8.629 ± 0.162 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.461 ± 0.038 | 0.471 ± 0.005 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 5.228 ± 0.542 | 5.024 ± 0.096 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `256x128` | 0.414 ± 0.011 | 0.416 ± 0.004 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `768x384` | 8.337 ± 0.567 | 8.566 ± 0.224 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.469 ± 0.039 | 0.471 ± 0.009 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 5.178 ± 0.159 | 5.061 ± 0.124 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 1 | `1024x1024` | 8.841 ± 0.132 | - | 6.982 ± 0.106 | - | 18.348 ± 0.027 | 11.557 ± 0.112 | 9.561 ± 0.312 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 6.631 ± 0.136 | - | 4.536 ± 0.044 | - | 6.742 ± 0.138 | 6.463 ± 0.493 | 5.781 ± 2.302 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 1 | `768x384` | - | 20.473 ± 0.325 | 20.797 ± 0.492 | - | 36.001 ± 0.411 | 29.048 ± 0.140 | 28.617 ± 0.346 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 13.634 ± 1.185 | 13.975 ± 0.167 | - | 22.457 ± 0.886 | 25.717 ± 1.746 | 26.532 ± 2.847 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 1 | `4096x4096,rhs=64` | 11.234 ± 0.019 | - | 11.202 ± 0.082 | - | 20.686 ± 0.295 | 98.482 ± 2.546 | 15.386 ± 0.902 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 7.323 ± 0.143 | - | 7.476 ± 0.225 | - | 14.101 ± 0.123 | 90.484 ± 1.774 | 11.234 ± 3.262 | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `1024x64` | 0.041 ± 0.000 | 0.041 ± 0.001 | 0.041 ± 0.000 | 1 | 0.062 ± 0.001 | 0.025 ± 0.004 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `4096x256` | 0.658 ± 0.009 | 0.696 ± 0.010 | 0.650 ± 0.014 | 1 | 1.019 ± 0.034 | 1.058 ± 0.571 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.026 ± 0.000 | 0.027 ± 0.008 | 0.033 ± 0.005 | 1 | 0.047 ± 0.002 | 0.020 ± 0.008 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.282 ± 0.009 | 0.287 ± 0.005 | 0.285 ± 0.002 | 1 | 0.628 ± 0.007 | 0.440 ± 0.443 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `1024x64` | 0.019 ± 0.000 | 0.019 ± 0.000 | 0.020 ± 0.000 | 1 | 0.067 ± 0.008 | 0.142 ± 0.004 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `4096x256` | 0.312 ± 0.003 | 0.314 ± 0.005 | 0.304 ± 0.002 | 1 | 0.826 ± 0.006 | 1.635 ± 0.034 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.016 ± 0.000 | 0.018 ± 0.002 | 0.018 ± 0.000 | 1 | 0.051 ± 0.022 | 0.083 ± 0.001 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.152 ± 0.003 | 0.157 ± 0.003 | 0.155 ± 0.010 | 1 | 0.308 ± 0.019 | 0.629 ± 0.061 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `1024x64` | 0.068 ± 0.000 | 0.068 ± 0.001 | 0.072 ± 0.000 | 1 | 0.074 ± 0.000 | 0.117 ± 0.006 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `4096x256` | 1.113 ± 0.003 | 1.173 ± 0.018 | 1.098 ± 0.031 | 1 | 1.722 ± 0.019 | 1.194 ± 0.010 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.033 ± 0.000 | 0.034 ± 0.000 | 0.035 ± 0.000 | 1 | 0.045 ± 0.001 | 0.081 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 0.429 ± 0.004 | 0.431 ± 0.006 | 0.430 ± 0.007 | 1 | 0.642 ± 0.019 | 0.627 ± 0.010 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.031 ± 0.002 | 0.031 ± 0.002 | 0.031 ± 0.000 | 1 | 0.064 ± 0.001 | 0.112 ± 0.003 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.256 ± 0.003 | 0.277 ± 0.004 | 0.254 ± 0.005 | 1 | 0.586 ± 0.003 | 1.236 ± 0.070 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.023 ± 0.001 | 0.034 ± 0.000 | 0.034 ± 0.000 | 1 | 0.043 ± 0.001 | 0.100 ± 0.003 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.116 ± 0.008 | 0.132 ± 0.003 | 0.130 ± 0.002 | 1 | 0.229 ± 0.023 | 0.747 ± 0.012 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.015 ± 0.003 | 0.015 ± 0.002 | 0.015 ± 0.000 | 1 | 0.132 ± 0.010 | 0.109 ± 0.009 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.310 ± 0.007 | 0.314 ± 0.008 | 0.300 ± 0.022 | 1 | 0.944 ± 0.012 | 1.121 ± 0.465 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.023 ± 0.001 | 0.025 ± 0.006 | 0.028 ± 0.006 | 1 | 0.082 ± 0.001 | 0.091 ± 0.001 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.174 ± 0.011 | 0.171 ± 0.003 | 0.173 ± 0.006 | 1 | 0.805 ± 0.012 | 0.687 ± 0.026 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.031 ± 0.001 | 0.031 ± 0.001 | 0.030 ± 0.000 | 1 | 0.025 ± 0.002 | 0.158 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.363 ± 0.002 | 0.365 ± 0.005 | 0.343 ± 0.003 | 1 | 0.403 ± 0.006 | 1.966 ± 0.022 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.034 ± 0.001 | 0.045 ± 0.000 | 0.046 ± 0.001 | 1 | 0.031 ± 0.002 | 0.151 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.177 ± 0.003 | 0.187 ± 0.002 | 0.188 ± 0.002 | 1 | 0.169 ± 0.007 | 1.182 ± 0.124 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.029 ± 0.003 | 0.029 ± 0.003 | 0.028 ± 0.000 | 1 | 0.022 ± 0.001 | 0.127 ± 0.001 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.427 ± 0.006 | 0.455 ± 0.008 | 0.441 ± 0.004 | 1 | 0.526 ± 0.012 | 1.410 ± 0.008 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.028 ± 0.001 | 0.036 ± 0.001 | 0.034 ± 0.001 | 1 | 0.070 ± 0.002 | 0.106 ± 0.003 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.236 ± 0.003 | 0.233 ± 0.005 | 0.238 ± 0.003 | 1 | 0.214 ± 0.002 | 0.778 ± 0.014 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.037 ± 0.001 | 0.044 ± 0.001 | 0.045 ± 0.000 | 1 | unsupported | 0.176 ± 0.004 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.416 ± 0.003 | 0.463 ± 0.035 | 0.422 ± 0.005 | 1 | unsupported | 2.610 ± 0.074 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.039 ± 0.001 | 0.050 ± 0.001 | 0.050 ± 0.000 | 1 | unsupported | 0.168 ± 0.009 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.218 ± 0.010 | 0.228 ± 0.004 | 0.225 ± 0.002 | 1 | unsupported | 1.692 ± 0.371 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.026 ± 0.003 | 0.026 ± 0.004 | 0.026 ± 0.000 | 1 | unsupported | 0.127 ± 0.001 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.457 ± 0.002 | 0.472 ± 0.008 | 0.459 ± 0.006 | 1 | unsupported | 2.035 ± 0.083 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.024 ± 0.001 | 0.033 ± 0.001 | 0.034 ± 0.000 | 1 | unsupported | 0.115 ± 0.006 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.244 ± 0.004 | 0.245 ± 0.005 | 0.249 ± 0.005 | 1 | unsupported | 1.473 ± 0.031 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.000 | 3 | 0.007 ± 0.000 | 0.027 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.043 ± 0.002 | 0.042 ± 0.001 | 0.043 ± 0.001 | 3 | 0.037 ± 0.002 | 0.169 ± 0.007 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.013 ± 0.000 | 0.024 ± 0.004 | 0.025 ± 0.001 | 3 | 0.007 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.035 ± 0.001 | 0.043 ± 0.012 | 0.049 ± 0.004 | 3 | 0.025 ± 0.004 | 0.100 ± 0.011 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.000 | 3 | 0.009 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.048 ± 0.001 | 0.048 ± 0.001 | 0.048 ± 0.002 | 3 | 0.131 ± 0.001 | 0.098 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.013 ± 0.000 | 0.024 ± 0.000 | 0.024 ± 0.001 | 3 | 0.008 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.041 ± 0.001 | 0.054 ± 0.002 | 0.055 ± 0.002 | 3 | 0.055 ± 0.002 | 0.080 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.016 ± 0.002 | 0.016 ± 0.003 | 0.016 ± 0.000 | 1 | 0.060 ± 0.001 | 0.115 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.141 ± 0.004 | 0.148 ± 0.005 | 0.143 ± 0.002 | 1 | 0.256 ± 0.008 | 1.225 ± 0.013 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.017 ± 0.002 | 0.027 ± 0.009 | 0.028 ± 0.007 | 1 | 0.052 ± 0.002 | 0.089 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.072 ± 0.017 | 0.084 ± 0.011 | 0.084 ± 0.012 | 1 | 0.142 ± 0.006 | 0.765 ± 0.069 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.008 ± 0.003 | 0.008 ± 0.003 | 0.009 ± 0.000 | 1 | 0.087 ± 0.001 | 0.113 ± 0.001 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.205 ± 0.017 | 0.239 ± 0.012 | 0.209 ± 0.008 | 1 | 0.685 ± 0.008 | 1.184 ± 0.013 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.017 ± 0.001 | 0.017 ± 0.001 | 0.017 ± 0.000 | 1 | 0.114 ± 0.006 | 0.090 ± 0.001 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.117 ± 0.029 | 0.132 ± 0.034 | 0.130 ± 0.008 | 1 | 0.781 ± 0.016 | 0.678 ± 0.004 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `1024x64` | 0.013 ± 0.000 | 0.013 ± 0.000 | 0.014 ± 0.000 | 1 | 0.054 ± 0.038 | 0.110 ± 0.008 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `4096x256` | 0.222 ± 0.001 | 0.224 ± 0.002 | 0.226 ± 0.008 | 1 | 0.794 ± 0.018 | 1.067 ± 0.016 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.014 ± 0.000 | 0.015 ± 0.000 | 0.016 ± 0.000 | 1 | 0.042 ± 0.002 | 0.074 ± 0.005 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.110 ± 0.001 | 0.113 ± 0.010 | 0.117 ± 0.402 | 1 | 0.303 ± 0.085 | 0.579 ± 0.025 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `1024x64` | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.015 ± 0.000 | 1 | 0.055 ± 0.001 | 0.113 ± 0.005 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `4096x256` | 0.250 ± 0.005 | 0.245 ± 0.005 | 0.231 ± 0.004 | 1 | 0.808 ± 0.008 | 1.094 ± 0.039 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.015 ± 0.009 | 0.016 ± 0.000 | 0.016 ± 0.000 | 1 | 0.053 ± 0.005 | 0.076 ± 0.002 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.116 ± 0.000 | 0.121 ± 0.005 | 0.118 ± 0.008 | 1 | 0.313 ± 0.007 | 0.712 ± 0.023 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.024 ± 0.001 | 0.026 ± 0.001 | 0.024 ± 0.000 | 1 | 0.033 ± 0.001 | 0.160 ± 0.006 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.290 ± 0.010 | 0.309 ± 0.008 | 0.288 ± 0.010 | 1 | 0.456 ± 0.012 | 1.923 ± 0.025 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.034 ± 0.001 | 0.043 ± 0.002 | 0.044 ± 0.000 | 1 | 0.032 ± 0.000 | 0.138 ± 0.001 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.162 ± 0.002 | 0.173 ± 0.002 | 0.170 ± 0.003 | 1 | 0.167 ± 0.001 | 1.160 ± 0.061 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.024 ± 0.003 | 0.024 ± 0.003 | 0.023 ± 0.000 | 1 | 0.064 ± 0.001 | 0.126 ± 0.001 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.387 ± 0.008 | 0.417 ± 0.016 | 0.409 ± 0.013 | 1 | 1.436 ± 0.020 | 1.334 ± 0.010 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.023 ± 0.000 | 0.031 ± 0.001 | 0.033 ± 0.001 | 1 | 0.072 ± 0.002 | 0.101 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.215 ± 0.042 | 0.210 ± 0.008 | 0.215 ± 0.014 | 1 | 0.468 ± 0.002 | 0.961 ± 0.202 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `1024x64` | 0.060 ± 0.000 | 0.060 ± 0.000 | 0.060 ± 0.000 | 1 | 0.110 ± 0.002 | 0.207 ± 0.011 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `4096x256` | 0.977 ± 0.290 | 0.964 ± 0.002 | 0.959 ± 0.023 | 1 | 1.666 ± 0.025 | 2.690 ± 0.096 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.033 ± 0.000 | 0.033 ± 0.001 | 0.033 ± 0.001 | 1 | 0.086 ± 0.002 | 0.125 ± 0.003 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 0.393 ± 0.001 | 0.397 ± 0.004 | 0.398 ± 0.005 | 1 | 0.607 ± 0.015 | 1.370 ± 0.009 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.358 ± 0.012 | 0.391 ± 0.018 | 0.382 ± 0.003 | 43 | 0.170 ± 0.005 | 0.110 ± 0.003 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 6.421 ± 0.322 | 7.755 ± 4.061 | 6.630 ± 0.537 | 49 | 3.704 ± 0.120 | 1.109 ± 0.018 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.278 ± 0.002 | 0.331 ± 0.014 | 0.332 ± 0.030 | 43 | 0.177 ± 0.008 | 0.076 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 4.359 ± 0.022 | 4.861 ± 0.804 | 4.518 ± 0.116 | 49 | 1.491 ± 0.067 | 0.615 ± 0.160 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.368 ± 0.001 | 0.397 ± 0.007 | 0.408 ± 0.011 | 43 | 0.249 ± 0.001 | 0.136 ± 0.004 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 6.555 ± 0.117 | 6.769 ± 1.765 | 6.874 ± 0.869 | 49 | 3.707 ± 0.027 | 1.736 ± 0.045 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.281 ± 0.002 | 0.316 ± 0.002 | 0.315 ± 0.015 | 43 | 0.264 ± 0.006 | 0.087 ± 0.018 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 4.165 ± 0.116 | 4.843 ± 0.483 | 4.676 ± 0.187 | 49 | 1.876 ± 0.046 | 0.905 ± 0.036 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 1 | `33554432` | 18.358 ± 0.095 | - | unsupported | - | 18.654 ± 0.064 | - | 18.373 ± 0.041 | 60.152 ± 0.465 |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 17.019 ± 0.169 | - | unsupported | - | 16.421 ± 0.085 | - | 18.350 ± 0.062 | 24.953 ± 0.594 |
| cpu/output_reuse | `conj_into` | - | c64 | 1 | `16777216` | 12.500 ± 0.097 | - | unsupported | - | 12.470 ± 0.040 | - | 12.420 ± 0.065 | 12.843 ± 0.216 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 11.560 ± 0.110 | - | unsupported | - | 11.501 ± 0.218 | - | 12.324 ± 0.032 | 11.273 ± 0.166 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 1 | `33554432` | 11.780 ± 0.100 | - | unsupported | - | 12.444 ± 0.113 | - | 11.826 ± 3.241 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 11.396 ± 0.105 | - | unsupported | - | 11.470 ± 0.189 | - | 12.083 ± 0.840 | - |
| cpu/output_reuse | `div_into` | - | f64 | 1 | `33554432` | 18.398 ± 0.096 | - | unsupported | - | 18.624 ± 0.145 | - | 18.472 ± 0.232 | 67.016 ± 0.490 |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 16.538 ± 0.064 | - | unsupported | - | 16.533 ± 0.108 | - | 18.239 ± 0.044 | 24.559 ± 1.221 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 1 | `1024x1024` | 15.869 ± 0.464 | - | unsupported | - | 33.444 ± 0.123 | - | 18.934 ± 0.059 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 9.545 ± 0.031 | - | unsupported | - | 16.805 ± 0.040 | - | 9.686 ± 0.042 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 1 | `1024x1024` | 18.685 ± 2.821 | - | unsupported | - | 33.391 ± 1.621 | - | 18.889 ± 0.932 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 9.549 ± 0.038 | - | unsupported | - | 16.729 ± 0.267 | - | 9.616 ± 0.024 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 1 | `33554432` | 18.378 ± 0.062 | - | unsupported | - | 18.635 ± 0.059 | - | 18.444 ± 0.041 | 60.472 ± 0.307 |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 18.666 ± 0.357 | - | unsupported | - | 16.468 ± 0.073 | - | 18.264 ± 0.079 | 24.498 ± 1.038 |
| cpu/output_reuse | `neg_into` | - | f64 | 1 | `33554432` | 12.407 ± 0.045 | - | unsupported | - | 12.461 ± 0.095 | - | 12.451 ± 0.188 | 52.129 ± 0.821 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 11.429 ± 0.071 | - | unsupported | - | 11.339 ± 0.134 | - | 12.384 ± 0.087 | 18.553 ± 0.186 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `256x256,rhs=16` | 0.226 ± 0.004 | unsupported | unsupported | - | 0.619 ± 0.171 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `768x768,rhs=16` | 3.436 ± 0.037 | unsupported | unsupported | - | 7.922 ± 0.382 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.228 ± 0.003 | unsupported | unsupported | - | 0.331 ± 0.001 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 2.389 ± 0.014 | unsupported | unsupported | - | 3.778 ± 0.112 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 1 | `33554432` | 18.352 ± 0.076 | - | unsupported | - | 18.662 ± 0.091 | - | 18.429 ± 0.071 | 60.311 ± 0.646 |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 17.088 ± 2.565 | - | unsupported | - | 16.394 ± 0.149 | - | 18.386 ± 0.025 | 25.368 ± 1.780 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 1 | `8192x1 -> 8192x4096` | 76.119 ± 1.038 | - | 0.001 ± 0.000 | - | 73.948 ± 0.911 | 76.474 ± 1.625 | 92.691 ± 5.088 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 29.111 ± 0.094 | - | 0.001 ± 0.000 | - | 22.592 ± 0.810 | 40.378 ± 1.119 | 93.133 ± 2.033 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 1 | `33554432` | 42.832 ± 0.380 | - | 43.498 ± 0.535 | - | 45.192 ± 0.295 | 50.391 ± 2.471 | 51.556 ± 13.909 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 15.919 ± 0.238 | - | 15.656 ± 0.164 | - | 16.174 ± 0.275 | 25.960 ± 1.967 | 51.977 ± 3.344 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 1 | `8192 -> 8192x8192` | 153.324 ± 4.411 | - | 149.734 ± 1.529 | - | 149.498 ± 1.897 | 156.577 ± 15.682 | 177.593 ± 4.947 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 45.436 ± 0.322 | - | 45.702 ± 1.149 | - | 46.036 ± 1.223 | 81.229 ± 2.100 | 178.808 ± 2.568 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 1 | `8388608x2x2 -> 8388608x2` | 42.216 ± 2.458 | - | 40.790 ± 0.240 | - | 52.397 ± 0.874 | 43.099 ± 1.301 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 13.996 ± 0.155 | - | 13.700 ± 0.136 | - | 18.800 ± 0.401 | 22.745 ± 0.500 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 1 | `33554432 -> 8192x4096` | 95.015 ± 1.835 | - | 0.001 ± 0.000 | - | 81.925 ± 3.126 | 87.497 ± 4.007 | 112.712 ± 19.869 | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 28.090 ± 0.739 | - | 0.001 ± 0.000 | - | 27.487 ± 1.128 | 31.929 ± 2.587 | 113.890 ± 1.259 | - |
| cpu/structural_shape | `transpose` | - | f64 | 1 | `4096x4096` | 59.303 ± 1.187 | - | 0.001 ± 0.000 | - | 48.874 ± 0.208 | 51.735 ± 1.833 | 127.313 ± 2.332 | 91.954 ± 2.432 |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 21.265 ± 0.340 | - | 0.001 ± 0.000 | - | 50.035 ± 1.986 | 27.002 ± 0.632 | 132.569 ± 11.024 | 36.741 ± 0.679 |
| cpu/structural_shape | `tril` | - | f64 | 1 | `4096x4096` | 41.083 ± 0.639 | - | 41.491 ± 1.903 | - | 47.128 ± 1.543 | 46.210 ± 2.747 | 58.061 ± 1.345 | - |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 13.917 ± 0.088 | - | 14.049 ± 0.264 | - | 16.030 ± 0.226 | 23.985 ± 0.682 | 57.447 ± 1.995 | - |
| cpu/structural_shape | `triu` | - | f64 | 1 | `4096x4096` | 40.031 ± 0.663 | - | 40.386 ± 1.143 | - | 45.695 ± 0.767 | 46.891 ± 1.794 | 57.914 ± 9.606 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 13.762 ± 0.041 | - | 13.730 ± 0.859 | - | 15.285 ± 0.413 | 23.634 ± 0.415 | 57.063 ± 0.260 | - |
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
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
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
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 4.812881 | 300805.06 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 1.223640 | 76477.50 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 1.141926 | 71370.38 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 3.165428 | 197839.25 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 0.787601 | 49225.06 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 0.949263 | 59328.94 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 4.410288 | 275643.00 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 1.035356 | 64709.75 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 0.960684 | 60042.75 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 2.715131 | 169695.69 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 0.701802 | 43862.62 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 0.821132 | 51320.75 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 8.655884 | 540992.75 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 9.132240 | 570765.00 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 3.474770 | 217173.12 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 3.759546 | 234971.62 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 14.211933 | 888245.81 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 11.325794 | 707862.12 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 7.143380 | 446461.25 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 7.401286 | 462580.38 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 6.404355 | 400272.19 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 6.024605 | 376537.81 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 2.007288 | 125455.50 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 2.060057 | 128753.56 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 70.197428 | 4387339.25 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 85.033764 | 5314610.25 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 35.107483 | 2194217.69 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 35.789549 | 2236846.81 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 10.018389 | 626149.31 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 4.563664 | 285229.00 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 2.373818 | 148363.62 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 3.721855 | 232615.94 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 69.496971 | 4343560.69 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 53.245735 | 3327858.44 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 30.541595 | 1908849.69 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 34.485845 | 2155365.31 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 6.584039 | 411502.44 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 6.980275 | 436267.19 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 143.003712 | 8937732.00 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 138.062103 | 8628881.44 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 7.379664 | 461229.00 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 7.533195 | 470824.69 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 83.644186 | 5227761.62 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 80.380230 | 5023764.38 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 6.618820 | 413676.25 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 6.653002 | 415812.62 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 133.384871 | 8336554.44 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 137.056792 | 8566049.50 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 7.504231 | 469014.44 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 7.538373 | 471148.31 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 82.852486 | 5178280.38 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 80.974453 | 5060903.31 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.592333 | 24880.20 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.954684 | 61791.94 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.633239 | 41144.36 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.610765 | 40793.20 |
| erf | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.598697 | 40604.64 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 8.463000 | 1057875.00 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.149318 | 1018664.75 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.266448 | 658306.00 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.565428 | 695678.50 |
| erf | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 5.196903 | 649612.88 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.302529 | 20352.02 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.985574 | 46649.59 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.668569 | 26071.39 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.724442 | 26944.41 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.110352 | 32974.25 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.523048 | 440381.00 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.024126 | 628015.75 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.256462 | 282057.75 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.298735 | 287341.88 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.282772 | 285346.50 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.068390 | 141693.59 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.305771 | 67277.67 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.212864 | 18951.00 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.222368 | 19099.50 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.250901 | 19545.33 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.078457 | 1634807.12 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.608122 | 826015.25 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.496584 | 312073.00 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.515683 | 314460.38 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.428462 | 303557.75 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.317822 | 83090.97 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.235580 | 50555.94 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.039092 | 16235.81 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.176960 | 18390.00 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.136659 | 17760.30 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.032046 | 629005.75 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.465035 | 308129.38 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.216779 | 152097.38 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.256118 | 157014.75 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.243409 | 155426.12 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.488625 | 117009.77 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.715257 | 73675.89 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.346365 | 67911.95 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.347206 | 67925.09 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.639805 | 72496.95 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.551696 | 1193962.00 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 13.778709 | 1722338.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.903787 | 1112973.38 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.384700 | 1173087.50 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 8.782685 | 1097835.62 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.193309 | 81145.45 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.869761 | 44840.02 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.136442 | 33381.91 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.193988 | 34281.06 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.245906 | 35092.28 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.018956 | 627369.50 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.135910 | 641988.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.433001 | 429125.12 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.448494 | 431061.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.437067 | 429633.38 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.159171 | 111862.05 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.071900 | 63623.44 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.010703 | 31417.23 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.998425 | 31225.39 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.015720 | 31495.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.891401 | 1236425.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.690600 | 586325.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.045766 | 255720.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.212927 | 276615.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.035770 | 254471.25 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.382086 | 99720.09 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.728718 | 42636.22 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.454336 | 22724.00 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.153117 | 33642.45 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.207058 | 34485.28 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.977027 | 747128.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.830121 | 228765.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.929948 | 116243.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.054145 | 131768.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.039272 | 129909.00 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.954423 | 108662.86 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.451513 | 132054.89 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.950599 | 14853.11 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.929989 | 14531.08 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.987124 | 15423.81 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 8.969434 | 1121179.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.553152 | 944144.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.478426 | 309803.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.511036 | 313879.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.400710 | 300088.75 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.840331 | 91255.17 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.251067 | 82047.92 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.496901 | 23389.08 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.604963 | 25077.55 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.799315 | 28114.30 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.497576 | 687197.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.442414 | 805301.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.388227 | 173528.38 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.365633 | 170704.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.380535 | 172566.88 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.090816 | 157669.00 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.608147 | 25127.30 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.994939 | 31170.92 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.011244 | 31425.69 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.910443 | 29850.67 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.725341 | 1965667.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 3.226870 | 403358.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.907972 | 363496.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.917627 | 364703.38 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.743365 | 342920.62 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.693945 | 151467.89 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.965082 | 30704.41 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.171925 | 33936.33 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.909824 | 45466.00 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.973079 | 46454.36 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.458842 | 1182355.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.350409 | 168801.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.412834 | 176604.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.496660 | 187082.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.502459 | 187807.38 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.125342 | 126958.47 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.383129 | 21611.39 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.845444 | 28835.06 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.879736 | 29370.88 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.784163 | 27877.55 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.282692 | 1410336.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.206072 | 525759.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.414624 | 426828.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.636398 | 454549.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.531670 | 441458.75 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.805929 | 106342.64 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.486919 | 70108.11 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.802881 | 28170.02 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.276182 | 35565.34 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.194199 | 34284.36 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.224439 | 778054.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.712905 | 214113.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.886877 | 235859.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.865084 | 233135.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.901098 | 237637.25 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.263619 | 175994.05 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.384174 | 37252.72 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.847781 | 44496.58 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.853360 | 44583.75 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 20.876997 | 2609624.62 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.328996 | 416124.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.706753 | 463344.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.377849 | 422231.12 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.739968 | 167812.00 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.484265 | 38816.64 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.179480 | 49679.38 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.224587 | 50384.17 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 13.538301 | 1692287.62 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.744813 | 218101.62 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.822360 | 227795.00 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.799224 | 224903.00 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.140716 | 127198.69 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.671884 | 26123.19 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.656581 | 25884.08 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.648959 | 25764.98 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.283130 | 2035391.25 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.655346 | 456918.25 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.779803 | 472475.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.671871 | 458983.88 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.370412 | 115162.69 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.564362 | 24443.16 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.103382 | 32865.34 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.152276 | 33629.31 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.785350 | 1473168.75 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.955109 | 244388.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.962781 | 245347.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.993267 | 249158.38 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.720145 | 26877.27 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.435515 | 6804.92 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.473462 | 7397.84 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.497388 | 7771.69 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.571900 | 8935.94 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.355818 | 169477.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.294853 | 36856.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.346311 | 43288.88 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.336516 | 42064.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.340242 | 42530.25 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.272303 | 19879.73 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.459060 | 7172.81 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.854845 | 13356.95 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.548588 | 24196.69 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.603050 | 25047.66 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.803087 | 100385.88 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.198578 | 24822.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.279470 | 34933.75 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.347362 | 43420.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.388314 | 48539.25 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.433003 | 22390.67 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.561684 | 8776.31 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.397297 | 6207.77 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.436316 | 6817.44 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.468895 | 7326.48 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 0.783828 | 97978.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.044560 | 130570.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.387032 | 48379.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.384247 | 48030.88 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.387703 | 48462.88 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 0.976608 | 15259.50 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.505379 | 7896.55 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.848695 | 13260.86 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.520085 | 23751.33 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.558532 | 24352.06 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.639331 | 79916.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.441815 | 55226.88 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.327452 | 40931.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.434313 | 54289.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.443267 | 55408.38 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.354343 | 114911.61 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.819321 | 59676.89 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.992121 | 15501.89 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.992432 | 15506.75 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.026534 | 16039.59 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.800775 | 1225096.88 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 2.050522 | 256315.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.131962 | 141495.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.185091 | 148136.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 1.140835 | 142604.38 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.678307 | 88723.55 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.353827 | 52403.55 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.101956 | 17218.06 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.726665 | 26979.14 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.773647 | 27713.23 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.119731 | 764966.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.139172 | 142396.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.575375 | 71921.88 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.670498 | 83812.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.668715 | 83589.38 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.201995 | 112531.17 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.574698 | 87104.66 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.540473 | 8444.89 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.500642 | 7822.53 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.564228 | 8816.06 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.469246 | 1183655.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.478193 | 684774.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.639004 | 204875.50 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.914138 | 239267.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 1.669140 | 208642.50 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.737797 | 89653.08 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.268036 | 113563.06 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.103830 | 17247.34 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.107735 | 17308.36 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.098802 | 17168.78 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.424997 | 678124.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.247671 | 780958.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.937650 | 117206.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.056779 | 132097.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.040103 | 130012.88 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.026081 | 109782.52 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.449255 | 53894.61 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.851540 | 13305.31 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.858190 | 13409.22 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.887294 | 13863.97 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 8.534127 | 1066765.88 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.349924 | 793740.50 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.773567 | 221695.88 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.792746 | 224093.25 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 1.806416 | 225802.00 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.712051 | 73625.80 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.674738 | 41792.78 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.888526 | 13883.22 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.943398 | 14740.59 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.001376 | 15646.50 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.635830 | 579478.75 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.423720 | 302965.00 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.883168 | 110396.00 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.905462 | 113182.75 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.934745 | 116843.12 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.227022 | 112922.22 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.519610 | 54993.91 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.894856 | 13982.12 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.901165 | 14080.70 |
| silu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.933854 | 14591.47 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 8.753407 | 1094175.88 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.464706 | 808088.25 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.996381 | 249547.62 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.956631 | 244578.88 |
| silu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 1.848850 | 231106.25 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.869883 | 76091.92 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.420257 | 53441.52 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.941936 | 14717.75 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.997079 | 15579.36 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.042036 | 16281.81 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.693561 | 711695.12 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.504141 | 313017.62 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.924540 | 115567.50 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.965982 | 120747.75 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.940364 | 117545.50 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.223235 | 159738.05 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 2.115499 | 33054.67 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.556390 | 24318.59 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.640427 | 25631.67 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.565865 | 24466.64 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.387614 | 1923451.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 3.644658 | 455582.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.320589 | 290073.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.472738 | 309092.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.306488 | 288311.00 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.862976 | 138484.00 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.023059 | 31610.30 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.200618 | 34384.66 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.778708 | 43417.31 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.811887 | 43935.73 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.280083 | 1160010.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.338762 | 167345.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.298472 | 162309.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.380926 | 172615.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.359273 | 169909.12 |
| softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.060715 | 125948.67 |
| softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.111139 | 64236.55 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.531713 | 23933.02 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.519645 | 23744.45 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.454407 | 22725.11 |
| softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.672525 | 1334065.62 |
| softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.491342 | 1436417.75 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.099570 | 387446.25 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.340002 | 417500.25 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.272901 | 409112.62 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.437209 | 100581.39 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.609524 | 72023.81 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.446835 | 22606.80 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.011554 | 31430.53 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.083262 | 32550.97 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.690564 | 961320.50 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.741995 | 467749.38 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.716951 | 214618.88 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.682849 | 210356.12 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.719846 | 214980.75 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.276134 | 207439.59 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.071689 | 110495.14 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.810619 | 59540.92 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.824781 | 59762.20 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.847675 | 60119.92 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 21.520886 | 2690110.75 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 13.324296 | 1665537.00 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.819717 | 977464.62 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.712736 | 964092.00 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.671344 | 958918.00 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.973751 | 124589.86 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.518118 | 86220.59 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.105385 | 32896.64 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.124494 | 33195.22 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.131654 | 33307.09 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.960160 | 1370020.00 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.859014 | 607376.75 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.145579 | 393197.38 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.174302 | 396787.75 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.182394 | 397799.25 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.014032 | 109594.25 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.867814 | 169809.59 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 22.919620 | 358119.06 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 25.050444 | 391413.19 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 24.435139 | 381799.05 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 8.868463 | 1108557.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 29.629402 | 3703675.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 51.371709 | 6421463.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 62.036163 | 7754520.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 53.037022 | 6629627.75 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.876141 | 76189.70 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.326953 | 176983.64 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 17.783083 | 277860.67 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 21.184546 | 331008.53 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 21.228963 | 331702.55 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.923352 | 615419.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 11.931605 | 1491450.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 34.868308 | 4358538.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 38.886698 | 4860837.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 36.147130 | 4518391.25 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.711343 | 136114.73 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 15.912547 | 248633.55 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 23.557209 | 368081.39 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 25.397025 | 396828.52 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 26.103147 | 407861.67 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.885756 | 1735719.50 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 29.655242 | 3706905.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 52.438552 | 6554819.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 54.150707 | 6768838.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 54.991111 | 6873888.88 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.583515 | 87242.42 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 16.880204 | 263753.19 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 18.013159 | 281455.61 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 20.195900 | 315560.94 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 20.156822 | 314950.34 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.239434 | 904929.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 15.011074 | 1876384.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 33.318378 | 4164797.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 38.742161 | 4842770.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 37.408726 | 4676090.75 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 9.897927 | 618620.44 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 3.608926 | 225557.88 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 126.756042 | 7922252.62 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 54.982610 | 3436413.12 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 5.298478 | 331154.88 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 3.653105 | 228319.06 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 60.451418 | 3778213.62 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 38.223605 | 2388975.31 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.013550 | 846.88 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001231 | 76.94 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.013100 | 818.75 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001262 | 78.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000140 | 8.75 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.012399 | 774.94 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.006920 | 432.50 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.012499 | 781.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.006730 | 420.62 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000151 | 9.44 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.013089 | 818.06 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.006360 | 397.50 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000211 | 13.19 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.012840 | 802.50 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.006740 | 421.25 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000070 | 4.38 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.012098 | 756.12 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003856 | 241.00 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000060 | 3.75 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.012059 | 753.69 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.004136 | 258.50 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/elementwise_reduction/cos` (f64, threads=1, shape=`8388608`): `tenferro-direct` is 10.0x faster than the slowest successful cell (`jax-cpu`, 79.845 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 13.8x faster than the slowest successful cell (`julia-base`, 45.398 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 13.7x faster than the slowest successful cell (`julia-base`, 45.398 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=1, shape=`8388608`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`strided-jl`, 41.903 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=1, shape=`8388608`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`strided-jl`, 41.903 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 15.3x faster than the slowest successful cell (`julia-base`, 38.734 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 15.8x faster than the slowest successful cell (`julia-base`, 38.734 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 12.9x faster than the slowest successful cell (`julia-base`, 45.604 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 12.8x faster than the slowest successful cell (`julia-base`, 45.604 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 13.3x faster than the slowest successful cell (`julia-base`, 25.695 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 13.4x faster than the slowest successful cell (`julia-base`, 25.695 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `pytorch-cpu` is 10.8x faster than the slowest successful cell (`julia-base`, 91.974 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=1, shape=`8388608`): `tenferro-direct` is 13.0x faster than the slowest successful cell (`jax-cpu`, 77.422 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=1, shape=`8388608`): `tenferro-trace` is 13.0x faster than the slowest successful cell (`jax-cpu`, 77.422 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 16.3x faster than the slowest successful cell (`julia-base`, 43.018 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 15.8x faster than the slowest successful cell (`julia-base`, 43.018 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=1, shape=`1048576+1048576`): `pytorch-cpu` is 12.1x faster than the slowest successful cell (`julia-base`, 5.017 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 27.0x faster than the slowest successful cell (`julia-base`, 5.199 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 26.3x faster than the slowest successful cell (`julia-base`, 5.199 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 24.7x faster than the slowest successful cell (`julia-base`, 5.199 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `pytorch-cpu` is 10.2x faster than the slowest successful cell (`julia-base`, 5.054 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `tenferro-direct` is 11.7x faster than the slowest successful cell (`julia-base`, 5.054 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `jax-cpu` is 19.5x faster than the slowest successful cell (`julia-base`, 5.188 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `pytorch-cpu` is 24.8x faster than the slowest successful cell (`julia-base`, 5.188 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-direct` is 26.9x faster than the slowest successful cell (`julia-base`, 5.188 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-trace` is 22.0x faster than the slowest successful cell (`julia-base`, 5.188 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `jax-cpu` is 19.8x faster than the slowest successful cell (`julia-base`, 11.524 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 27.5x faster than the slowest successful cell (`julia-base`, 11.524 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 27.4x faster than the slowest successful cell (`julia-base`, 11.524 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 14.0x faster than the slowest successful cell (`julia-base`, 6.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 30.0x faster than the slowest successful cell (`julia-base`, 6.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 30.4x faster than the slowest successful cell (`julia-base`, 6.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 27.9x faster than the slowest successful cell (`julia-base`, 6.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 8137.8x faster than the slowest successful cell (`julia-base`, 6.762 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `jax-cpu` is 10.9x faster than the slowest successful cell (`julia-base`, 6.829 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 10.4x faster than the slowest successful cell (`julia-base`, 6.829 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 11.5x faster than the slowest successful cell (`julia-base`, 6.829 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 8024.5x faster than the slowest successful cell (`julia-base`, 6.829 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 11.3x faster than the slowest successful cell (`jax-cpu`, 0.023 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 13.3x faster than the slowest successful cell (`jax-cpu`, 0.019 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `pytorch-cpu` is 18.7x faster than the slowest successful cell (`jax-cpu`, 14.631 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 27.2x faster than the slowest successful cell (`jax-cpu`, 14.631 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 24.2x faster than the slowest successful cell (`jax-cpu`, 14.631 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-direct` is 12.4x faster than the slowest successful cell (`jax-cpu`, 90.484 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-trace` is 12.1x faster than the slowest successful cell (`jax-cpu`, 90.484 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_contiguous_axis` (f32, threads=4, shape=`4096x256`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`jax-cpu`, 0.765 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=1, shape=`1024x64`): `tenferro-direct` is 13.3x faster than the slowest successful cell (`jax-cpu`, 0.113 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=1, shape=`1024x64`): `tenferro-eager` is 14.4x faster than the slowest successful cell (`jax-cpu`, 0.113 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=1, shape=`1024x64`): `tenferro-trace` is 12.8x faster than the slowest successful cell (`jax-cpu`, 0.113 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 106418.5x faster than the slowest successful cell (`julia-base`, 92.691 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 106804.2x faster than the slowest successful cell (`julia-base`, 93.133 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 127936.0x faster than the slowest successful cell (`julia-base`, 112.712 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 132276.9x faster than the slowest successful cell (`julia-base`, 113.890 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 165127.6x faster than the slowest successful cell (`julia-base`, 127.313 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 165504.5x faster than the slowest successful cell (`julia-base`, 132.569 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 11.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 86.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 111.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 90.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 61.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 189.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 188.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 20179.3 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 201.8x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 19705.1 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 49.3x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 308192.3 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 3081.9x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 307838.8 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 769.6x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 304694.0 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 3046.9x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 311771.7 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 779.4x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 174082.7 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1740.8x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 167562.7 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 418.9x faster than the bound.
