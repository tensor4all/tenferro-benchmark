# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20270102_185925/run.yaml`
- Timestamp: `2027-01-02T18:59:25.864069+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20270102_185925`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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

- CSV: `data/results/amd-cpu/cpu/public_api/20270102_185925/cpu_public_api_t1_20270102_185925.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20270102_185925/cpu_public_api_t4_20270102_185925.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 1 | `448x448` | 3.759 ± 0.011 | - | 3.728 ± 0.026 | - | 4.583 ± 0.057 | 3.875 ± 0.054 | 5.881 ± 2.181 | - |
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 2.291 ± 0.052 | - | 2.347 ± 0.033 | - | 2.251 ± 0.017 | 3.151 ± 1.229 | 3.562 ± 1.302 | - |
| cpu/complex | `conj` | - | c64 | 1 | `16777216` | 124.239 ± 3.000 | - | 124.435 ± 2.917 | - | 121.124 ± 1.545 | 125.677 ± 1.091 | 142.877 ± 1.977 | 152.082 ± 9.744 |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 40.362 ± 0.545 | - | 40.675 ± 0.998 | - | 69.837 ± 34.733 | 64.771 ± 0.406 | 143.306 ± 1.917 | 65.052 ± 3.281 |
| cpu/complex | `div` | - | c64 | 1 | `8388608` | 106.390 ± 2.239 | - | 113.717 ± 1.658 | - | 93.344 ± 0.494 | 93.201 ± 0.912 | 133.711 ± 2.404 | 204.805 ± 2.031 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 43.314 ± 0.397 | - | 42.589 ± 0.164 | - | 30.865 ± 0.789 | 47.186 ± 1.450 | 130.787 ± 6.512 | 63.370 ± 1.934 |
| cpu/complex | `dot_general` | - | c64 | 1 | `640x640` | 46.865 ± 0.356 | - | 46.802 ± 0.114 | - | 42.291 ± 0.107 | 68.075 ± 0.231 | 46.327 ± 0.127 | - |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 23.215 ± 0.189 | - | 23.280 ± 0.101 | - | 29.493 ± 1.126 | 29.394 ± 0.350 | 23.664 ± 0.265 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 1 | `640x640` | 46.885 ± 0.333 | - | unsupported | - | 42.721 ± 0.148 | 68.388 ± 0.105 | 47.215 ± 4.882 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 23.184 ± 0.039 | - | unsupported | - | 29.256 ± 0.097 | 29.898 ± 1.146 | 24.179 ± 5.184 | - |
| cpu/complex | `eig` | - | c64 | 1 | `112x112` | 7.458 ± 0.068 | - | 7.469 ± 0.056 | - | 11.599 ± 0.084 | 11.899 ± 0.013 | 11.907 ± 0.230 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 10.168 ± 0.020 | - | 8.679 ± 0.069 | - | 13.955 ± 0.039 | 17.397 ± 0.101 | 17.617 ± 0.066 | - |
| cpu/complex | `exp` | - | c64 | 1 | `4194304` | 71.475 ± 0.334 | - | 71.571 ± 0.202 | - | 107.927 ± 0.582 | 103.657 ± 2.082 | 83.150 ± 31.099 | 82.054 ± 1.043 |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 30.899 ± 0.551 | - | 31.013 ± 0.153 | - | 42.891 ± 0.330 | 52.276 ± 0.889 | 83.215 ± 6.263 | 36.862 ± 0.443 |
| cpu/complex | `log` | - | c64 | 1 | `4194304` | 115.783 ± 0.929 | - | 115.591 ± 0.256 | - | 153.014 ± 0.888 | 176.041 ± 1.812 | 149.548 ± 0.866 | 155.434 ± 4.134 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 49.630 ± 0.460 | - | 49.590 ± 0.085 | - | 63.190 ± 1.323 | 72.769 ± 4.039 | 148.341 ± 3.990 | 67.605 ± 14.860 |
| cpu/complex | `mul` | - | c64 | 1 | `8388608` | 70.624 ± 1.494 | - | 70.489 ± 1.566 | - | 68.993 ± 0.388 | 70.461 ± 1.010 | 76.708 ± 0.527 | 78.160 ± 1.522 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 24.662 ± 0.691 | - | 24.240 ± 0.672 | - | 23.154 ± 0.310 | 42.278 ± 1.699 | 76.242 ± 1.010 | 34.145 ± 0.782 |
| cpu/complex | `norm_fro` | - | c64 | 1 | `2048x1536` | 2.054 ± 0.053 | - | 20.691 ± 0.166 | - | 24.151 ± 0.126 | 16.723 ± 0.364 | 4.085 ± 0.025 | - |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.870 ± 0.067 | - | 9.165 ± 0.094 | - | 11.231 ± 0.063 | 2.392 ± 0.284 | 4.069 ± 0.038 | - |
| cpu/complex | `qr` | - | c64 | 1 | `256x256` | 6.061 ± 0.016 | - | 6.129 ± 0.047 | - | 9.485 ± 0.043 | 7.595 ± 0.024 | 9.570 ± 0.927 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 3.704 ± 0.022 | - | 3.931 ± 0.048 | - | 5.684 ± 0.015 | 6.834 ± 0.415 | 7.355 ± 0.205 | - |
| cpu/complex | `solve` | - | c64 | 1 | `384x384,rhs=8` | 4.469 ± 0.028 | - | 4.429 ± 0.027 | - | 5.472 ± 0.025 | 5.123 ± 0.021 | 4.923 ± 0.299 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 3.058 ± 0.026 | - | 3.256 ± 0.033 | - | 3.702 ± 0.073 | 4.633 ± 0.102 | 4.374 ± 0.080 | - |
| cpu/complex | `svd` | - | c64 | 1 | `160x160` | 6.240 ± 0.042 | - | 6.237 ± 0.056 | - | 7.674 ± 0.294 | 5.455 ± 0.023 | 5.939 ± 0.116 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 6.280 ± 0.034 | - | 6.201 ± 0.025 | - | 5.847 ± 0.060 | 6.078 ± 0.074 | 6.214 ± 0.183 | - |
| cpu/complex | `tensordot` | - | c64 | 1 | `640x640` | 47.091 ± 0.293 | - | 46.779 ± 0.302 | - | 42.358 ± 0.280 | 67.937 ± 0.259 | 43.945 ± 0.247 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 23.279 ± 0.463 | - | 23.281 ± 0.116 | - | 29.104 ± 2.077 | 29.590 ± 0.933 | 22.383 ± 0.089 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 1 | `1024x1024` | 49.040 ± 0.370 | - | unsupported | - | 49.661 ± 0.521 | 60.698 ± 5.825 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 22.895 ± 0.471 | - | unsupported | - | 25.165 ± 0.087 | 34.622 ± 0.377 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 1 | `33554432` | 121.265 ± 3.825 | - | 121.177 ± 2.762 | - | 120.678 ± 2.454 | 123.235 ± 1.611 | 141.173 ± 32.122 | 152.174 ± 2.975 |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 40.287 ± 0.302 | - | 39.898 ± 0.606 | - | 40.053 ± 0.518 | 64.851 ± 1.071 | 138.749 ± 1.513 | 65.329 ± 0.228 |
| cpu/elementwise_reduction | `add` | - | f64 | 1 | `33554432` | 131.881 ± 4.474 | - | 130.298 ± 4.016 | - | 133.488 ± 2.644 | 136.737 ± 1.059 | 149.811 ± 9.784 | 167.419 ± 3.906 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 45.027 ± 0.525 | - | 44.313 ± 0.351 | - | 44.640 ± 0.954 | 71.131 ± 1.144 | 147.396 ± 3.640 | 71.719 ± 1.404 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 1 | `4194304` | 27.915 ± 0.335 | - | 28.089 ± 0.173 | - | 75.699 ± 0.209 | 50.925 ± 0.232 | 87.796 ± 10.263 | 86.755 ± 10.177 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 12.498 ± 0.219 | - | 11.339 ± 0.047 | - | 32.290 ± 0.278 | 26.055 ± 1.423 | 81.295 ± 9.902 | 32.826 ± 10.317 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 1 | `8388608` | 9.241 ± 0.188 | - | 9.428 ± 0.268 | - | 35.016 ± 0.727 | 37.842 ± 1.945 | 35.500 ± 9.391 | 41.613 ± 10.142 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 6.647 ± 0.304 | - | 6.873 ± 0.248 | - | 12.207 ± 0.165 | 19.463 ± 0.539 | 35.062 ± 9.166 | 14.158 ± 16.580 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 1 | `33554432` | 21.696 ± 0.361 | - | 19.941 ± 0.164 | - | 53.114 ± 0.805 | 40.926 ± 0.295 | 22.999 ± 1.484 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 13.734 ± 0.159 | - | 14.019 ± 0.228 | - | 18.978 ± 0.299 | 23.407 ± 0.644 | 22.359 ± 1.148 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 1 | `8388608` | 27.724 ± 0.120 | - | 28.083 ± 0.044 | - | 55.428 ± 0.781 | 107.781 ± 0.644 | 69.233 ± 10.258 | 78.854 ± 9.166 |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 11.736 ± 0.018 | - | 11.882 ± 0.010 | - | 21.768 ± 0.181 | 54.218 ± 0.253 | 65.993 ± 13.640 | 28.862 ± 14.554 |
| cpu/elementwise_reduction | `div` | - | f64 | 1 | `33554432` | 132.602 ± 1.761 | - | 131.611 ± 3.709 | - | 131.186 ± 2.970 | 137.866 ± 2.437 | 153.039 ± 2.510 | 161.932 ± 5.281 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 44.146 ± 0.196 | - | 43.745 ± 0.943 | - | 43.706 ± 1.073 | 70.616 ± 0.416 | 150.566 ± 3.687 | 68.928 ± 13.557 |
| cpu/elementwise_reduction | `exp` | - | f64 | 1 | `8388608` | 20.591 ± 0.072 | - | 20.580 ± 0.065 | - | 44.013 ± 0.693 | 40.929 ± 0.965 | 63.610 ± 13.402 | 68.075 ± 12.122 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 8.442 ± 0.028 | - | 8.471 ± 0.029 | - | 16.405 ± 0.254 | 21.013 ± 0.415 | 62.643 ± 14.628 | 40.856 ± 29.069 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 1 | `4194304` | 20.624 ± 0.073 | - | 20.434 ± 0.108 | - | 31.506 ± 0.342 | 27.922 ± 0.175 | 37.550 ± 8.462 | 40.357 ± 11.068 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 8.096 ± 0.016 | - | 8.109 ± 0.054 | - | 11.649 ± 0.447 | 13.991 ± 0.039 | 37.626 ± 9.249 | 16.256 ± 9.978 |
| cpu/elementwise_reduction | `log` | - | f64 | 1 | `8388608` | 25.430 ± 0.100 | - | 25.806 ± 0.057 | - | 50.049 ± 0.749 | 65.590 ± 0.258 | 87.076 ± 12.504 | 89.060 ± 12.539 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 10.532 ± 0.770 | - | 10.687 ± 0.018 | - | 19.401 ± 0.249 | 32.833 ± 0.126 | 86.143 ± 13.148 | 38.024 ± 16.235 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 1 | `4194304` | 13.889 ± 0.011 | - | 13.912 ± 0.172 | - | 32.619 ± 0.072 | 37.063 ± 0.069 | 46.135 ± 8.894 | 50.467 ± 10.002 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 5.887 ± 0.012 | - | 5.914 ± 0.222 | - | 11.889 ± 0.619 | 18.653 ± 0.172 | 46.332 ± 9.702 | 20.665 ± 9.185 |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 1 | `1024x64` | 0.246 ± 0.001 | 0.252 ± 0.005 | unsupported | - | unsupported | 0.486 ± 0.007 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.137 ± 0.001 | 0.148 ± 0.002 | unsupported | - | unsupported | 0.349 ± 0.009 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 1 | `1024x64` | 0.259 ± 0.008 | 0.286 ± 0.006 | unsupported | - | unsupported | 0.513 ± 0.012 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.143 ± 0.002 | 0.157 ± 0.003 | unsupported | - | unsupported | 0.359 ± 0.016 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 1 | `33554432` | 135.636 ± 2.932 | - | 134.874 ± 3.759 | - | 132.312 ± 1.619 | 136.024 ± 0.694 | 154.846 ± 5.804 | 165.343 ± 5.834 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 44.955 ± 0.809 | - | 44.227 ± 1.989 | - | 43.892 ± 0.854 | 71.640 ± 0.623 | 154.994 ± 4.931 | 70.011 ± 7.021 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 1 | `33554432` | 135.812 ± 2.022 | - | 131.326 ± 2.915 | - | 132.975 ± 1.634 | 136.637 ± 1.243 | 150.978 ± 1.929 | 167.502 ± 2.246 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 44.449 ± 0.489 | - | 43.788 ± 0.458 | - | 44.368 ± 0.856 | 71.778 ± 1.400 | 156.808 ± 5.432 | 69.531 ± 2.367 |
| cpu/elementwise_reduction | `mul` | - | f64 | 1 | `33554432` | 133.492 ± 1.983 | - | 132.004 ± 3.941 | - | 131.892 ± 3.451 | 136.697 ± 0.948 | 148.811 ± 5.569 | 166.598 ± 1.104 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 44.833 ± 0.670 | - | 43.862 ± 0.459 | - | 44.926 ± 0.530 | 71.642 ± 0.590 | 151.197 ± 2.052 | 69.142 ± 2.192 |
| cpu/elementwise_reduction | `neg` | - | f64 | 1 | `33554432` | 120.444 ± 3.878 | - | 124.583 ± 7.454 | - | 119.465 ± 1.359 | 124.545 ± 1.414 | 139.764 ± 25.156 | 155.060 ± 2.449 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 40.070 ± 1.245 | - | 40.231 ± 1.106 | - | 39.838 ± 0.483 | 64.530 ± 0.490 | 139.802 ± 1.894 | 66.412 ± 11.255 |
| cpu/elementwise_reduction | `pow` | - | f64 | 1 | `4194304` | 58.398 ± 0.166 | - | 58.346 ± 0.082 | - | 63.034 ± 0.429 | 74.133 ± 0.130 | 125.423 ± 0.414 | 122.200 ± 15.687 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 23.527 ± 0.056 | - | 24.057 ± 0.241 | - | 21.862 ± 0.172 | 37.449 ± 0.502 | 125.846 ± 9.981 | 49.630 ± 17.513 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 1 | `8192x4096` | 12.205 ± 0.282 | - | 11.916 ± 0.130 | - | 11.816 ± 0.284 | 25.732 ± 1.006 | 12.993 ± 0.208 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 6.232 ± 0.194 | - | 6.207 ± 0.138 | - | 6.538 ± 0.120 | 13.586 ± 0.206 | 12.912 ± 0.238 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.223 ± 0.027 | - | 1.380 ± 0.079 | - | 1.066 ± 0.180 | 2.606 ± 0.356 | 1.170 ± 0.077 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.466 ± 0.062 | - | 0.523 ± 0.057 | - | 0.508 ± 0.040 | 1.558 ± 0.111 | 1.307 ± 0.056 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 2.520 ± 0.100 | - | 2.493 ± 0.082 | - | 2.365 ± 0.037 | 2.441 ± 0.065 | 1.333 ± 0.086 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.259 ± 0.022 | - | 1.351 ± 0.173 | - | 1.023 ± 0.062 | 1.511 ± 0.063 | 1.443 ± 0.084 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 1 | `8192x4096` | 12.305 ± 0.326 | - | 12.227 ± 0.179 | - | 11.716 ± 0.206 | 25.514 ± 0.368 | 13.007 ± 0.318 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 6.591 ± 0.534 | - | 6.236 ± 0.352 | - | 6.451 ± 0.252 | 13.698 ± 0.182 | 12.714 ± 0.329 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.187 ± 0.072 | - | 1.171 ± 0.066 | - | 1.073 ± 0.088 | 2.364 ± 0.126 | 1.200 ± 0.053 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.474 ± 0.039 | - | 0.511 ± 0.042 | - | 0.468 ± 0.105 | 1.433 ± 0.198 | 1.284 ± 0.152 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 2.481 ± 0.013 | - | 2.498 ± 0.059 | - | 2.370 ± 0.077 | 2.467 ± 0.034 | 1.307 ± 0.123 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.282 ± 0.061 | - | 1.324 ± 0.044 | - | 0.953 ± 0.054 | 1.341 ± 0.186 | 1.510 ± 0.176 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 1 | `8192x4096` | 10.929 ± 0.079 | - | 10.784 ± 0.219 | - | 10.596 ± 0.088 | 19.639 ± 0.292 | 10.955 ± 0.268 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 6.185 ± 0.189 | - | 6.240 ± 0.133 | - | 6.316 ± 0.098 | 10.819 ± 0.242 | 10.889 ± 0.205 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.100 ± 0.096 | - | 1.008 ± 0.163 | - | 0.870 ± 0.073 | 3.072 ± 0.432 | 0.915 ± 0.091 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.414 ± 0.046 | - | 0.409 ± 0.021 | - | 0.373 ± 0.082 | 1.669 ± 0.180 | 0.917 ± 0.074 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.284 ± 0.032 | - | 1.275 ± 0.038 | - | 2.022 ± 0.024 | 2.024 ± 0.024 | 0.998 ± 0.139 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.596 ± 0.069 | - | 0.632 ± 0.036 | - | 0.959 ± 0.065 | 1.777 ± 0.150 | 1.208 ± 0.038 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 1 | `8192x4096` | 10.854 ± 0.205 | - | 11.053 ± 0.451 | - | 10.787 ± 0.376 | 19.854 ± 0.203 | 11.131 ± 0.244 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 6.350 ± 0.262 | - | 6.268 ± 0.138 | - | 6.381 ± 0.155 | 10.693 ± 0.258 | 11.052 ± 0.257 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.096 ± 0.058 | - | 1.069 ± 0.108 | - | 0.781 ± 0.028 | 3.006 ± 0.378 | 0.915 ± 0.087 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.461 ± 0.043 | - | 0.471 ± 0.062 | - | 0.369 ± 0.109 | 1.628 ± 0.268 | 0.943 ± 0.091 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.128 ± 0.028 | 1.123 ± 0.069 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.393 ± 0.061 | 0.419 ± 0.009 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.192 ± 0.063 | 1.157 ± 0.081 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.605 ± 0.049 | 0.624 ± 0.025 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.131 ± 0.050 | - | 1.164 ± 0.070 | - | 1.994 ± 0.082 | 2.015 ± 0.044 | 1.034 ± 0.028 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.606 ± 0.032 | - | 0.633 ± 0.048 | - | 0.906 ± 0.034 | 1.133 ± 0.016 | 1.027 ± 0.026 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 1 | `8388608` | 37.361 ± 0.301 | - | 40.243 ± 4.487 | - | 55.350 ± 0.170 | 70.353 ± 1.329 | 70.340 ± 13.300 | 78.362 ± 8.711 |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 18.147 ± 1.246 | - | 18.183 ± 0.256 | - | 20.442 ± 0.864 | 37.271 ± 0.445 | 67.819 ± 13.546 | 42.641 ± 16.655 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 1 | `33554432` | 139.892 ± 4.211 | - | 145.570 ± 2.212 | - | 143.567 ± 0.742 | 247.641 ± 3.021 | 262.828 ± 4.098 | 262.957 ± 3.644 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 45.992 ± 0.334 | - | 45.855 ± 0.602 | - | 47.052 ± 0.771 | 125.439 ± 0.373 | 261.646 ± 4.440 | 111.324 ± 33.211 |
| cpu/elementwise_reduction | `select` | - | f64 | 1 | `33554432` | 136.874 ± 0.826 | - | 134.683 ± 3.429 | - | 140.096 ± 3.751 | 150.723 ± 1.929 | 153.055 ± 7.029 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 48.294 ± 0.775 | - | 46.945 ± 1.458 | - | 51.876 ± 2.114 | 80.407 ± 1.096 | 152.216 ± 2.925 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 1 | `33554432` | 124.559 ± 3.948 | - | 126.652 ± 2.954 | - | 123.411 ± 2.159 | 131.727 ± 1.964 | 140.241 ± 2.805 | 149.916 ± 3.864 |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 40.653 ± 0.718 | - | 40.316 ± 0.117 | - | 40.086 ± 0.423 | 67.236 ± 0.788 | 142.028 ± 3.884 | 63.407 ± 0.872 |
| cpu/elementwise_reduction | `sin` | - | f64 | 1 | `8388608` | 24.435 ± 0.055 | - | 24.888 ± 0.036 | - | 57.857 ± 0.388 | 107.208 ± 0.301 | 65.280 ± 15.575 | 68.647 ± 8.386 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 10.226 ± 0.024 | - | 10.427 ± 0.028 | - | 22.453 ± 0.395 | 53.976 ± 0.098 | 72.116 ± 8.947 | 36.982 ± 17.347 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 1 | `33554432` | 132.788 ± 3.948 | - | 131.395 ± 2.295 | - | 184.271 ± 0.764 | 135.461 ± 1.538 | 213.392 ± 3.787 | 220.930 ± 2.525 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 44.047 ± 0.364 | - | 44.279 ± 1.999 | - | 68.277 ± 0.687 | 69.141 ± 0.787 | 217.349 ± 1.047 | 92.792 ± 6.126 |
| cpu/elementwise_reduction | `sub` | - | f64 | 1 | `33554432` | 128.496 ± 4.299 | - | 131.449 ± 3.651 | - | 131.519 ± 2.878 | 136.246 ± 1.633 | 151.769 ± 6.358 | 167.373 ± 4.431 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 45.119 ± 0.460 | - | 44.230 ± 0.953 | - | 44.263 ± 0.727 | 71.482 ± 0.447 | 147.844 ± 26.310 | 72.072 ± 7.481 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 1 | `8388608` | 51.296 ± 0.143 | - | 51.706 ± 0.062 | - | 75.260 ± 1.180 | 38.923 ± 1.029 | 79.061 ± 13.630 | 88.027 ± 11.878 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 20.478 ± 0.114 | - | 20.599 ± 0.075 | - | 28.544 ± 0.852 | 19.775 ± 0.067 | 78.597 ± 14.974 | 36.081 ± 16.049 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 1 | `33554432` | 136.882 ± 3.580 | 134.490 ± 3.330 | unsupported | - | 143.596 ± 7.609 | 151.704 ± 3.561 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 46.287 ± 1.108 | 45.863 ± 0.231 | unsupported | - | 51.438 ± 1.908 | 80.039 ± 1.170 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 1 | `1048576+1048576` | 0.773 ± 0.029 | - | 0.775 ± 0.034 | - | 0.794 ± 0.021 | 0.814 ± 0.108 | 7.539 ± 3.997 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.360 ± 0.127 | - | 0.383 ± 0.089 | - | 0.344 ± 0.059 | 0.894 ± 0.109 | 7.452 ± 3.842 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 1 | `4194304 -> 2097152` | 0.828 ± 0.391 | - | 0.869 ± 0.074 | - | 0.814 ± 0.044 | 0.927 ± 0.437 | 1.404 ± 1.248 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.384 ± 0.114 | - | 0.416 ± 0.073 | - | 0.316 ± 0.041 | 0.717 ± 0.251 | 7.309 ± 4.008 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 1 | `2097152` | 1.179 ± 0.080 | - | unsupported | - | 1.369 ± 0.109 | 1.264 ± 0.158 | 7.800 ± 3.099 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.622 ± 0.107 | - | unsupported | - | 0.655 ± 0.077 | 0.943 ± 0.094 | 4.706 ± 8.362 | - |
| cpu/indexing_layout | `gather` | - | f64 | 1 | `262144` | 0.450 ± 0.039 | - | 0.450 ± 0.011 | - | 0.685 ± 0.012 | 0.415 ± 0.025 | 1.219 ± 0.041 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.410 ± 0.147 | - | 0.415 ± 0.081 | - | 0.350 ± 0.097 | 0.335 ± 0.036 | 1.196 ± 0.097 | - |
| cpu/indexing_layout | `pad` | - | f64 | 1 | `2097152` | 0.837 ± 0.142 | - | 0.821 ± 0.213 | - | 1.092 ± 0.028 | 1.018 ± 0.100 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.403 ± 0.131 | - | 0.417 ± 0.152 | - | 0.508 ± 0.034 | 0.628 ± 0.077 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 1 | `2097152` | 0.819 ± 0.037 | - | 0.823 ± 0.047 | - | 0.737 ± 0.047 | 0.898 ± 0.178 | 1.557 ± 10.918 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.354 ± 0.060 | - | 0.376 ± 0.031 | - | 0.340 ± 0.032 | 0.500 ± 0.091 | 8.157 ± 8.258 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 1 | `262144` | 0.824 ± 0.020 | - | 0.807 ± 0.004 | - | 0.466 ± 0.042 | 0.450 ± 0.020 | 1.392 ± 0.241 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 1.119 ± 0.016 | - | 0.882 ± 0.013 | - | 0.643 ± 0.015 | 0.493 ± 0.030 | 1.333 ± 0.046 | - |
| cpu/indexing_layout | `slice` | - | f64 | 1 | `4194304 -> 2096128` | 1.707 ± 0.096 | - | 0.001 ± 0.000 | - | 1.672 ± 0.049 | 1.460 ± 0.096 | 8.710 ± 5.341 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.765 ± 0.146 | - | 0.001 ± 0.000 | - | 0.774 ± 0.145 | 0.909 ± 0.163 | 9.233 ± 4.704 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x2x2` | 0.096 ± 0.000 | - | 0.097 ± 0.001 | - | 0.075 ± 0.001 | 0.111 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x4x4` | 0.155 ± 0.004 | - | 0.158 ± 0.018 | - | 0.119 ± 0.000 | 0.171 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x8x8` | 0.273 ± 0.022 | - | 0.280 ± 0.008 | - | 0.275 ± 0.011 | 0.341 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x128x128` | 0.045 ± 0.000 | - | 0.047 ± 0.001 | - | 0.150 ± 0.013 | 0.136 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.013 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.002 | 0.055 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.051 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x128x128` | 0.363 ± 0.010 | - | 0.384 ± 0.015 | - | 1.152 ± 0.002 | 0.714 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x32x32` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | - | 0.038 ± 0.002 | 0.085 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.015 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.054 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.096 ± 0.001 | - | 0.098 ± 0.002 | - | 0.085 ± 0.001 | 0.099 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.158 ± 0.010 | - | 0.157 ± 0.001 | - | 0.123 ± 0.001 | 0.150 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.275 ± 0.009 | - | 0.289 ± 0.026 | - | 0.349 ± 0.017 | 0.351 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.056 ± 0.001 | - | 0.058 ± 0.000 | - | 0.177 ± 0.003 | 0.123 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.001 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.001 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.006 | - | 0.011 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.220 ± 0.017 | - | 0.234 ± 0.004 | - | 1.378 ± 0.022 | 1.996 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.018 ± 0.005 | - | 0.020 ± 0.000 | - | 0.059 ± 0.002 | 0.054 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x2x2` | 0.604 ± 0.006 | - | 0.612 ± 0.009 | - | 0.720 ± 0.007 | 0.900 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x4x4` | 2.077 ± 0.019 | - | 2.075 ± 0.003 | - | 2.154 ± 1.300 | 2.702 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x8x8` | 6.440 ± 0.027 | - | 6.480 ± 0.019 | - | 6.519 ± 0.014 | 8.874 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x128x128` | 1.616 ± 0.019 | - | 1.625 ± 0.029 | - | 3.222 ± 0.015 | 2.629 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.026 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x32x32` | 0.077 ± 0.001 | - | 0.080 ± 0.001 | - | 0.121 ± 0.004 | 0.161 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.001 | 0.026 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.002 | - | 0.024 ± 0.001 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.001 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.016 ± 0.001 | 0.037 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x8x8` | 0.021 ± 0.001 | - | 0.023 ± 0.000 | - | 0.045 ± 0.001 | 0.068 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x4x4` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | - | 0.018 ± 0.001 | 0.036 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x8x8` | 0.027 ± 0.000 | - | 0.029 ± 0.000 | - | 0.054 ± 0.001 | 0.088 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x128x128` | 12.877 ± 0.042 | - | 12.884 ± 0.216 | - | 25.631 ± 0.099 | 20.479 ± 0.115 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.014 ± 0.001 | 0.029 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x32x32` | 0.608 ± 0.025 | - | 0.615 ± 0.012 | - | 0.871 ± 0.005 | 1.007 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x4x4` | 0.018 ± 0.000 | - | 0.021 ± 0.000 | - | 0.027 ± 0.003 | 0.052 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x8x8` | 0.052 ± 0.000 | - | 0.056 ± 0.000 | - | 0.095 ± 0.001 | 0.131 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.611 ± 0.006 | - | 0.612 ± 0.020 | - | 0.724 ± 0.423 | 0.919 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.874 ± 0.002 | - | 0.908 ± 0.008 | - | 2.130 ± 0.013 | 2.377 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 2.485 ± 0.016 | - | 2.507 ± 0.008 | - | 9.330 ± 0.063 | 5.841 ± 0.148 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 1.604 ± 0.007 | - | 1.642 ± 0.019 | - | 2.229 ± 0.037 | 3.450 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.005 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.077 ± 0.001 | - | 0.082 ± 0.001 | - | 0.177 ± 0.009 | 0.173 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.016 ± 0.001 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.000 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.016 ± 0.003 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.021 ± 0.000 | - | 0.024 ± 0.000 | - | 0.028 ± 0.001 | 0.085 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.017 ± 0.001 | 0.030 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | - | 0.017 ± 0.001 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.027 ± 0.000 | - | 0.030 ± 0.000 | - | 0.035 ± 0.001 | 0.094 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 5.899 ± 0.022 | - | 5.937 ± 0.031 | - | 17.619 ± 0.121 | 26.991 ± 7.293 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.004 | - | 0.021 ± 0.003 | 0.029 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.261 ± 0.020 | - | 0.300 ± 0.010 | - | 1.272 ± 0.020 | 1.646 ± 1.287 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.018 ± 0.000 | - | 0.021 ± 0.003 | - | 0.025 ± 0.001 | 0.046 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.052 ± 0.000 | - | 0.055 ± 0.003 | - | 0.061 ± 0.002 | 0.130 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x2x2` | 0.548 ± 0.013 | - | 0.551 ± 0.009 | - | 0.518 ± 0.010 | 0.441 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x4x4` | 1.902 ± 0.006 | - | 1.868 ± 0.040 | - | 1.986 ± 0.067 | 1.954 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x8x8` | 5.988 ± 0.032 | - | 5.964 ± 0.011 | - | 5.712 ± 0.038 | 6.477 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x128x128` | 0.882 ± 0.010 | - | 0.900 ± 0.028 | - | 1.351 ± 0.019 | 1.459 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.001 | 0.022 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x32x32` | 0.073 ± 0.003 | - | 0.076 ± 0.011 | - | 0.089 ± 0.006 | 0.164 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.001 | - | 0.015 ± 0.000 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.007 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.015 ± 0.001 | 0.032 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x8x8` | 0.019 ± 0.000 | - | 0.022 ± 0.000 | - | 0.026 ± 0.003 | 0.040 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | - | 0.017 ± 0.001 | 0.035 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x8x8` | 0.024 ± 0.000 | - | 0.027 ± 0.000 | - | 0.032 ± 0.001 | 0.048 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x128x128` | 6.969 ± 0.142 | - | 7.028 ± 0.185 | - | 10.548 ± 0.023 | 11.318 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.001 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x32x32` | 0.563 ± 0.014 | - | 0.571 ± 0.012 | - | 0.640 ± 0.044 | 0.736 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x4x4` | 0.016 ± 0.000 | - | 0.019 ± 0.000 | - | 0.024 ± 0.001 | 0.036 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x8x8` | 0.047 ± 0.000 | - | 0.050 ± 0.000 | - | 0.053 ± 0.002 | 0.119 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.550 ± 0.009 | - | 0.554 ± 0.008 | - | 0.796 ± 0.114 | 0.474 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 1.862 ± 0.021 | - | 1.860 ± 0.006 | - | 1.923 ± 0.005 | 1.874 ± 0.096 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 2.200 ± 0.013 | - | 2.235 ± 0.011 | - | 8.472 ± 0.024 | 3.659 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 0.888 ± 0.008 | - | 0.907 ± 0.020 | - | 1.164 ± 0.028 | 1.820 ± 0.205 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.002 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.072 ± 0.002 | - | 0.079 ± 0.013 | - | 0.138 ± 0.015 | 0.130 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.014 ± 0.001 | 0.034 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.001 | - | 0.014 ± 0.002 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.001 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | 0.022 ± 0.001 | - | 0.026 ± 0.001 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.015 ± 0.002 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | - | 0.016 ± 0.001 | 0.030 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.025 ± 0.000 | - | 0.028 ± 0.000 | - | 0.031 ± 0.001 | 0.048 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 3.047 ± 0.024 | - | 3.081 ± 0.018 | - | 8.996 ± 0.026 | 13.989 ± 1.354 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.018 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.225 ± 0.017 | - | 0.262 ± 0.019 | - | 0.944 ± 0.009 | 0.463 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.016 ± 0.000 | - | 0.019 ± 0.000 | - | 0.023 ± 0.000 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.048 ± 0.003 | - | 0.051 ± 0.000 | - | 0.052 ± 0.001 | 0.091 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x2x2` | 0.423 ± 0.019 | - | 0.430 ± 0.011 | - | 0.237 ± 0.013 | 0.442 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x4x4` | 1.377 ± 0.028 | - | 1.381 ± 0.006 | - | 0.946 ± 0.006 | 1.987 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x8x8` | 3.798 ± 0.013 | - | 3.807 ± 0.006 | - | 2.936 ± 0.056 | 6.451 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x128x128` | 0.620 ± 0.009 | - | 0.624 ± 0.008 | - | 0.555 ± 0.026 | 1.487 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.004 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x32x32` | 0.044 ± 0.000 | - | 0.048 ± 0.007 | - | 0.040 ± 0.001 | 0.157 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.013 ± 0.001 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.001 | 0.018 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.013 ± 0.001 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x8x8` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.019 ± 0.001 | 0.035 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.014 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x8x8` | 0.016 ± 0.001 | - | 0.018 ± 0.000 | - | 0.022 ± 0.000 | 0.040 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x128x128` | 4.900 ± 0.017 | - | 4.912 ± 0.020 | - | 4.275 ± 0.023 | 11.208 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x32x32` | 0.339 ± 0.008 | - | 0.341 ± 0.011 | - | 0.248 ± 0.022 | 0.770 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.017 ± 0.001 | 0.037 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x8x8` | 0.031 ± 0.008 | - | 0.033 ± 0.000 | - | 0.033 ± 0.005 | 0.100 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.427 ± 0.017 | - | 0.416 ± 0.016 | - | 0.396 ± 0.013 | 0.464 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 1.389 ± 0.021 | - | 1.383 ± 0.035 | - | 1.032 ± 0.165 | 1.865 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 1.390 ± 0.010 | - | 1.419 ± 0.017 | - | 3.672 ± 0.009 | 3.630 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.618 ± 0.006 | - | 0.622 ± 0.010 | - | 0.688 ± 0.019 | 1.797 ± 1.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.014 ± 0.005 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.045 ± 0.002 | - | 0.047 ± 0.001 | - | 0.056 ± 0.003 | 0.134 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.004 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.013 ± 0.001 | 0.021 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.015 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.018 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.019 ± 0.001 | 0.034 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.004 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.019 ± 0.002 | 0.025 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | - | 0.022 ± 0.000 | 0.049 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.778 ± 0.010 | - | 1.821 ± 0.028 | - | 5.169 ± 0.023 | 13.783 ± 0.361 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.017 ± 0.001 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.132 ± 0.009 | - | 0.164 ± 0.004 | - | 0.321 ± 0.011 | 0.442 ± 0.124 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.024 ± 0.004 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.031 ± 0.000 | - | 0.033 ± 0.000 | - | 0.032 ± 0.001 | 0.077 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x2x2` | 0.148 ± 0.001 | - | 0.149 ± 0.027 | - | 0.189 ± 0.003 | 0.130 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x4x4` | 0.301 ± 0.011 | - | 0.303 ± 0.012 | - | 0.254 ± 0.012 | 0.207 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x8x8` | 0.742 ± 0.018 | - | 0.750 ± 0.011 | - | 0.533 ± 0.011 | 0.584 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x128x128` | 0.124 ± 0.001 | - | 0.131 ± 0.015 | - | 0.175 ± 0.007 | 0.208 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.014 ± 0.001 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x32x32` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.026 ± 0.001 | 0.056 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.014 ± 0.000 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x64x24` | 0.012 ± 0.000 | - | 0.015 ± 0.000 | - | 0.029 ± 0.001 | 0.057 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.014 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.001 | 0.023 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.018 ± 0.001 | 0.034 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.003 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.001 | 0.025 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.018 ± 0.000 | 0.037 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x128x128` | 0.974 ± 0.015 | - | 0.978 ± 0.011 | - | 1.286 ± 0.043 | 1.290 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.001 | - | 0.017 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x32x32` | 0.063 ± 0.000 | - | 0.068 ± 0.000 | - | 0.088 ± 0.002 | 0.122 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.017 ± 0.001 | 0.034 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.020 ± 0.000 | 0.040 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.144 ± 0.016 | - | 0.152 ± 0.017 | - | 0.171 ± 0.004 | 0.114 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.313 ± 0.029 | - | 0.306 ± 0.041 | - | 0.231 ± 0.014 | 0.216 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.341 ± 0.015 | - | 1.203 ± 0.463 | - | 0.383 ± 0.013 | 0.626 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.207 ± 0.014 | - | 0.185 ± 0.009 | - | 0.223 ± 0.017 | 0.218 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.023 ± 0.004 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.011 ± 0.000 | - | 0.014 ± 0.001 | - | 0.038 ± 0.001 | 0.033 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.024 ± 0.004 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.012 ± 0.001 | - | 0.015 ± 0.001 | - | 0.041 ± 0.001 | 0.055 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.024 ± 0.001 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.001 | 0.024 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.029 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.001 | 0.027 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.005 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.028 ± 0.001 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 1.953 ± 0.026 | - | 1.392 ± 0.172 | - | 0.693 ± 0.027 | 0.838 ± 0.141 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.006 | - | 0.027 ± 0.001 | 0.021 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.063 ± 0.000 | - | 0.108 ± 0.001 | - | 0.077 ± 0.003 | 0.167 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.028 ± 0.001 | 0.018 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.003 | - | 0.031 ± 0.002 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x2x2` | 0.277 ± 0.011 | - | 0.282 ± 0.010 | - | 0.224 ± 0.010 | 0.348 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x4x4` | 1.194 ± 0.010 | - | 0.673 ± 0.027 | - | 0.523 ± 0.013 | 0.901 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x8x8` | 1.607 ± 0.011 | - | 1.606 ± 0.009 | - | 1.360 ± 0.025 | 2.354 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x128x128` | 0.287 ± 0.009 | - | 0.293 ± 0.015 | - | 0.567 ± 0.016 | 0.628 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.001 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x32x32` | 0.017 ± 0.000 | - | 0.019 ± 0.002 | - | 0.027 ± 0.001 | 0.069 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x64x24` | 0.015 ± 0.002 | - | 0.017 ± 0.000 | - | 0.029 ± 0.001 | 0.092 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.026 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.009 ± 0.000 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.007 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.011 ± 0.000 | 0.038 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x128x128` | 2.310 ± 0.017 | - | 2.311 ± 0.031 | - | 4.395 ± 0.024 | 4.695 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x32x32` | 0.114 ± 0.006 | - | 0.118 ± 0.004 | - | 0.174 ± 0.003 | 0.219 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.009 ± 0.000 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x8x8` | 0.014 ± 0.001 | - | 0.017 ± 0.000 | - | 0.016 ± 0.000 | 0.038 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.282 ± 0.008 | - | 0.282 ± 0.009 | - | 0.333 ± 0.017 | 0.333 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.662 ± 0.014 | - | 0.659 ± 0.011 | - | 0.759 ± 0.001 | 0.909 ± 0.273 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.648 ± 0.017 | - | 0.680 ± 0.042 | - | 2.013 ± 0.006 | 1.333 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.290 ± 0.024 | - | 0.294 ± 0.011 | - | 0.504 ± 0.018 | 0.961 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.017 ± 0.000 | - | 0.020 ± 0.000 | - | 0.044 ± 0.002 | 0.067 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.014 ± 0.000 | - | 0.017 ± 0.000 | - | 0.047 ± 0.001 | 0.073 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.028 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.016 ± 0.001 | 0.035 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.005 ± 0.002 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.013 ± 0.000 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.018 ± 0.002 | 0.037 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 1.134 ± 0.006 | - | 1.157 ± 0.012 | - | 3.735 ± 0.026 | 7.735 ± 1.057 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.064 ± 0.002 | - | 0.095 ± 0.003 | - | 0.291 ± 0.011 | 0.202 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.015 ± 0.000 | 0.029 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.014 ± 0.000 | - | 0.017 ± 0.000 | - | 0.026 ± 0.000 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.211 ± 0.018 | - | 0.172 ± 0.020 | - | 0.099 ± 0.003 | 0.456 ± 0.134 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.322 ± 0.018 | - | 0.287 ± 0.020 | - | 0.140 ± 0.001 | 0.385 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.870 ± 0.014 | - | 0.798 ± 0.024 | - | 0.407 ± 0.013 | 0.787 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x128x128,rhs=1` | 0.093 ± 0.006 | - | 0.134 ± 0.001 | - | 0.147 ± 0.001 | 0.181 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.018 ± 0.001 | 0.024 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x32x32,rhs=1` | 0.008 ± 0.001 | - | 0.012 ± 0.000 | - | 0.030 ± 0.001 | 0.054 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.018 ± 0.001 | 0.025 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.001 | 0.022 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.001 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.020 ± 0.004 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x4x4,rhs=1` | 0.007 ± 0.004 | - | 0.013 ± 0.001 | - | 0.018 ± 0.001 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.020 ± 0.000 | 0.023 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x128x128,rhs=1` | 0.714 ± 0.016 | - | 0.725 ± 0.040 | - | 1.019 ± 0.016 | 1.001 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x32x32,rhs=1` | 0.050 ± 0.000 | - | 0.074 ± 0.002 | - | 0.081 ± 0.004 | 0.123 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x4x4,rhs=1` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.019 ± 0.000 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x8x8,rhs=1` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.022 ± 0.001 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.214 ± 0.023 | - | 0.168 ± 0.003 | - | 0.131 ± 0.006 | 0.269 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.324 ± 0.014 | - | 0.320 ± 0.127 | - | 0.171 ± 0.014 | 0.387 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.403 ± 0.017 | - | 0.382 ± 0.011 | - | 0.391 ± 0.017 | 0.850 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.145 ± 0.002 | - | 0.182 ± 0.018 | - | 0.202 ± 0.003 | 0.176 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.026 ± 0.004 | 0.017 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.044 ± 0.004 | 0.039 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.028 ± 0.008 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.027 ± 0.003 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.002 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.027 ± 0.003 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.032 ± 0.004 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.002 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.027 ± 0.003 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.030 ± 0.003 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.354 ± 0.020 | - | 0.406 ± 0.010 | - | 0.577 ± 0.018 | 0.752 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.028 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.050 ± 0.000 | - | 0.073 ± 0.000 | - | 0.072 ± 0.001 | 0.164 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.029 ± 0.000 | 0.021 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.009 ± 0.000 | - | 0.011 ± 0.002 | - | 0.032 ± 0.001 | 0.026 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x2x2` | 1.247 ± 0.051 | - | 1.300 ± 0.156 | - | 1.544 ± 0.017 | 2.036 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x4x4` | 3.576 ± 0.016 | - | 3.658 ± 0.026 | - | 5.136 ± 0.030 | 5.142 ± 0.173 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x8x8` | 10.197 ± 0.011 | - | 10.372 ± 0.060 | - | 15.921 ± 0.037 | 14.739 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x128x128` | 3.898 ± 0.024 | - | 3.907 ± 0.031 | - | 5.554 ± 0.029 | 4.158 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.015 ± 0.001 | 0.034 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x32x32` | 0.154 ± 0.001 | - | 0.157 ± 0.005 | - | 0.234 ± 0.021 | 0.273 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x4x4` | 0.006 ± 0.000 | - | 0.010 ± 0.005 | - | 0.020 ± 0.001 | 0.042 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x64x24` | 0.123 ± 0.001 | - | 0.131 ± 0.011 | - | 0.203 ± 0.008 | 0.219 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x8x8` | 0.012 ± 0.000 | - | 0.016 ± 0.000 | - | 0.032 ± 0.013 | 0.045 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.019 ± 0.002 | 0.039 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x4x4` | 0.013 ± 0.000 | - | 0.017 ± 0.000 | - | 0.030 ± 0.001 | 0.042 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x8x8` | 0.032 ± 0.000 | - | 0.036 ± 0.000 | - | 0.064 ± 0.000 | 0.076 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x2x2` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.020 ± 0.009 | 0.043 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x4x4` | 0.016 ± 0.000 | - | 0.020 ± 0.000 | - | 0.035 ± 0.001 | 0.059 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x8x8` | 0.042 ± 0.002 | - | 0.046 ± 0.000 | - | 0.079 ± 0.002 | 0.088 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x128x128` | 31.050 ± 0.160 | - | 31.283 ± 0.179 | - | 44.162 ± 0.313 | 32.923 ± 0.100 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x2x2` | 0.012 ± 0.000 | - | 0.015 ± 0.000 | - | 0.026 ± 0.001 | 0.043 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x32x32` | 1.210 ± 0.011 | - | 1.209 ± 0.013 | - | 1.640 ± 0.033 | 1.528 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x4x4` | 0.030 ± 0.000 | - | 0.035 ± 0.005 | - | 0.057 ± 0.001 | 0.069 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x8x8` | 0.080 ± 0.000 | - | 0.085 ± 0.000 | - | 0.141 ± 0.012 | 0.196 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 1.248 ± 0.005 | - | 1.258 ± 0.007 | - | 1.509 ± 0.017 | 2.063 ± 0.067 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 1.485 ± 0.018 | - | 1.521 ± 0.016 | - | 5.062 ± 0.040 | 2.778 ± 0.066 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 4.128 ± 0.007 | - | 4.166 ± 0.012 | - | 18.571 ± 0.055 | 8.540 ± 2.832 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 3.884 ± 0.026 | - | 3.911 ± 0.032 | - | 4.599 ± 0.006 | 5.026 ± 0.166 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.029 ± 0.025 | 0.035 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.154 ± 0.005 | - | 0.161 ± 0.003 | - | 0.327 ± 0.020 | 0.234 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.020 ± 0.000 | 0.035 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.124 ± 0.012 | - | 0.133 ± 0.026 | - | 0.287 ± 0.011 | 0.220 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.013 ± 0.000 | - | 0.016 ± 0.000 | - | 0.032 ± 0.003 | 0.054 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.037 ± 0.023 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.013 ± 0.000 | - | 0.017 ± 0.000 | - | 0.030 ± 0.005 | 0.044 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.032 ± 0.000 | - | 0.036 ± 0.000 | - | 0.063 ± 0.001 | 0.076 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.027 ± 0.003 | 0.034 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.017 ± 0.000 | - | 0.020 ± 0.000 | - | 0.035 ± 0.001 | 0.059 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.042 ± 0.000 | - | 0.046 ± 0.001 | - | 0.080 ± 0.001 | 0.088 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 14.882 ± 0.258 | - | 21.383 ± 2.913 | - | 36.066 ± 0.173 | 57.981 ± 50.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.012 ± 0.001 | - | 0.015 ± 0.000 | - | 0.037 ± 0.004 | 0.052 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.539 ± 0.014 | - | 0.576 ± 0.020 | - | 2.331 ± 0.013 | 0.759 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.031 ± 0.000 | - | 0.034 ± 0.000 | - | 0.055 ± 0.001 | 0.085 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.081 ± 0.000 | - | 0.085 ± 0.001 | - | 0.141 ± 0.001 | 0.179 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x2x2` | 1.032 ± 0.007 | - | 1.035 ± 0.017 | - | 1.097 ± 0.002 | 1.355 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x4x4` | 2.863 ± 0.017 | - | 2.861 ± 0.016 | - | 4.353 ± 0.019 | 4.113 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x8x8` | 8.644 ± 0.016 | - | 8.651 ± 0.097 | - | 13.826 ± 0.036 | 12.247 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x128x128` | 1.941 ± 0.006 | - | 1.930 ± 0.007 | - | 2.445 ± 0.015 | 2.408 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.014 ± 0.002 | 0.029 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x32x32` | 0.119 ± 0.001 | - | 0.121 ± 0.001 | - | 0.167 ± 0.007 | 0.191 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.019 ± 0.001 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x64x24` | 0.082 ± 0.001 | - | 0.085 ± 0.001 | - | 0.133 ± 0.008 | 0.160 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x8x8` | 0.011 ± 0.000 | - | 0.014 ± 0.000 | - | 0.029 ± 0.001 | 0.039 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.017 ± 0.005 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x4x4` | 0.011 ± 0.000 | - | 0.014 ± 0.001 | - | 0.029 ± 0.001 | 0.040 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x8x8` | 0.027 ± 0.000 | - | 0.030 ± 0.001 | - | 0.054 ± 0.012 | 0.066 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x2x2` | 0.007 ± 0.001 | - | 0.009 ± 0.000 | - | 0.018 ± 0.000 | 0.032 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x4x4` | 0.014 ± 0.000 | - | 0.017 ± 0.000 | - | 0.032 ± 0.002 | 0.043 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x8x8` | 0.035 ± 0.000 | - | 0.039 ± 0.007 | - | 0.067 ± 0.002 | 0.073 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x128x128` | 15.531 ± 0.110 | - | 15.358 ± 0.098 | - | 19.414 ± 0.091 | 18.437 ± 0.067 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x2x2` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | - | 0.022 ± 0.000 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x32x32` | 0.936 ± 0.005 | - | 0.926 ± 0.003 | - | 1.160 ± 0.007 | 1.136 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x4x4` | 0.025 ± 0.000 | - | 0.028 ± 0.003 | - | 0.048 ± 0.000 | 0.059 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x8x8` | 0.068 ± 0.000 | - | 0.072 ± 0.001 | - | 0.119 ± 0.004 | 0.170 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 1.019 ± 0.004 | - | 1.025 ± 0.003 | - | 1.053 ± 0.019 | 1.308 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 2.837 ± 0.005 | - | 2.848 ± 0.007 | - | 4.289 ± 0.014 | 2.149 ± 0.145 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 3.379 ± 0.013 | - | 3.433 ± 0.019 | - | 16.695 ± 0.109 | 6.253 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 1.937 ± 0.056 | - | 1.948 ± 0.023 | - | 2.762 ± 0.033 | 3.059 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.017 ± 0.002 | 0.033 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.120 ± 0.009 | - | 0.122 ± 0.006 | - | 0.255 ± 0.019 | 0.209 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.018 ± 0.001 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.080 ± 0.001 | - | 0.086 ± 0.012 | - | 0.201 ± 0.067 | 0.183 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.011 ± 0.000 | - | 0.014 ± 0.000 | - | 0.027 ± 0.001 | 0.039 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.023 ± 0.003 | 0.035 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.012 ± 0.007 | - | 0.014 ± 0.000 | - | 0.027 ± 0.001 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.027 ± 0.000 | - | 0.030 ± 0.001 | - | 0.052 ± 0.004 | 0.062 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.024 ± 0.004 | 0.031 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.014 ± 0.000 | - | 0.017 ± 0.002 | - | 0.031 ± 0.004 | 0.045 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.035 ± 0.000 | - | 0.039 ± 0.000 | - | 0.065 ± 0.001 | 0.076 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 6.983 ± 0.058 | - | 7.071 ± 0.016 | - | 21.632 ± 1.226 | 27.962 ± 6.180 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.011 ± 0.001 | - | 0.013 ± 0.000 | - | 0.030 ± 0.004 | 0.034 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.383 ± 0.015 | - | 0.414 ± 0.020 | - | 1.769 ± 0.013 | 0.577 ± 0.075 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.025 ± 0.000 | - | 0.028 ± 0.000 | - | 0.047 ± 0.001 | 0.061 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.069 ± 0.000 | - | 0.072 ± 0.000 | - | 0.117 ± 0.003 | 0.157 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x2x2` | 0.619 ± 0.006 | - | unsupported | - | 0.356 ± 0.015 | 0.789 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x4x4` | 2.003 ± 0.017 | - | unsupported | - | 1.935 ± 0.027 | 2.760 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x8x8` | 5.389 ± 0.020 | - | unsupported | - | 5.293 ± 0.012 | 6.862 ± 0.078 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x128x128` | 1.132 ± 0.008 | - | unsupported | - | 1.144 ± 0.010 | 1.086 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.010 ± 0.001 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x32x32` | 0.051 ± 0.001 | - | unsupported | - | 0.063 ± 0.007 | 0.073 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.012 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x64x24` | 0.038 ± 0.001 | - | unsupported | - | 0.055 ± 0.004 | 0.072 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x8x8` | 0.010 ± 0.000 | - | unsupported | - | 0.016 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.017 ± 0.003 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x8x8` | 0.025 ± 0.001 | - | unsupported | - | 0.027 ± 0.001 | 0.040 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.018 ± 0.001 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x8x8` | 0.023 ± 0.000 | - | unsupported | - | 0.032 ± 0.001 | 0.053 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x128x128` | 9.044 ± 0.022 | - | unsupported | - | 8.934 ± 0.071 | 8.711 ± 1.484 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | unsupported | - | 0.013 ± 0.001 | 0.022 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x32x32` | 0.394 ± 0.009 | - | unsupported | - | 0.426 ± 0.014 | 0.473 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x4x4` | 0.017 ± 0.000 | - | unsupported | - | 0.025 ± 0.001 | 0.037 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x8x8` | 0.043 ± 0.000 | - | unsupported | - | 0.052 ± 0.001 | 0.070 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.634 ± 0.024 | - | unsupported | - | 0.582 ± 0.015 | 0.749 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 2.052 ± 0.017 | - | unsupported | - | 1.927 ± 0.006 | 1.419 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 6.328 ± 1.483 | - | unsupported | - | 7.671 ± 0.019 | 4.503 ± 0.744 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 1.299 ± 0.335 | - | unsupported | - | 1.443 ± 0.013 | 1.426 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.013 ± 0.001 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.070 ± 0.002 | - | unsupported | - | 0.089 ± 0.028 | 0.073 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | - | 0.016 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.052 ± 0.002 | - | unsupported | - | 0.078 ± 0.002 | 0.066 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.015 ± 0.001 | 0.027 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.015 ± 0.001 | 0.021 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.022 ± 0.002 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.018 ± 0.000 | - | unsupported | - | 0.026 ± 0.001 | 0.037 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.016 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.026 ± 0.003 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.023 ± 0.001 | - | unsupported | - | 0.031 ± 0.001 | 0.044 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 10.496 ± 8.729 | - | unsupported | - | 11.182 ± 0.188 | 11.396 ± 0.120 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | unsupported | - | 0.018 ± 0.003 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.171 ± 1.472 | - | unsupported | - | 0.422 ± 0.015 | 0.313 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.017 ± 0.000 | - | unsupported | - | 0.024 ± 0.001 | 0.046 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.044 ± 0.001 | - | unsupported | - | 0.052 ± 0.001 | 0.071 ± 0.014 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x16x16,rhs=1` | 1.498 ± 0.006 | - | unsupported | - | 0.956 ± 0.009 | 3.658 ± 0.478 | 2.513 ± 0.102 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.128 ± 0.002 | - | unsupported | - | 0.060 ± 0.002 | 0.132 ± 0.010 | 0.098 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.224 ± 0.005 | - | unsupported | - | 0.084 ± 0.002 | 0.201 ± 0.025 | 0.173 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.527 ± 0.011 | - | unsupported | - | 0.242 ± 0.002 | 0.522 ± 0.021 | 0.669 ± 0.013 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.717 ± 0.018 | - | unsupported | - | 0.494 ± 0.013 | 1.079 ± 0.012 | 2.527 ± 0.144 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.216 ± 0.003 | - | unsupported | - | 0.061 ± 0.002 | 0.112 ± 0.010 | 0.100 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.352 ± 0.013 | - | unsupported | - | 0.079 ± 0.001 | 0.184 ± 0.002 | 0.184 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.245 ± 0.012 | - | unsupported | - | 0.160 ± 0.007 | 0.525 ± 0.018 | 0.680 ± 0.006 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.604 ± 0.014 | - | unsupported | - | 0.370 ± 0.006 | 0.796 ± 0.018 | 0.408 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.064 ± 0.000 | - | unsupported | - | 0.045 ± 0.001 | 0.213 ± 0.020 | 0.066 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.078 ± 0.001 | - | unsupported | - | 0.061 ± 0.001 | 0.245 ± 0.007 | 0.106 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.261 ± 0.008 | - | unsupported | - | 0.166 ± 0.003 | 0.374 ± 0.025 | 0.200 ± 0.010 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.331 ± 0.011 | - | unsupported | - | 0.558 ± 0.012 | 0.879 ± 0.033 | 0.407 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.112 ± 0.000 | - | unsupported | - | 0.075 ± 0.002 | 0.197 ± 0.015 | 0.067 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.139 ± 0.001 | - | unsupported | - | 0.099 ± 0.002 | 0.234 ± 0.007 | 0.109 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.406 ± 0.016 | - | unsupported | - | 0.225 ± 0.003 | 0.375 ± 0.013 | 0.201 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.326 ± 0.010 | - | 0.322 ± 0.010 | - | 0.193 ± 0.013 | 0.384 ± 0.013 | 0.337 ± 0.015 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.049 ± 0.001 | - | 0.051 ± 0.001 | - | 0.074 ± 0.002 | 0.076 ± 0.006 | 0.051 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.058 ± 0.000 | - | 0.061 ± 0.000 | - | 0.088 ± 0.001 | 0.132 ± 0.025 | 0.078 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.152 ± 0.001 | - | 0.153 ± 0.001 | - | 0.122 ± 0.001 | 0.174 ± 0.014 | 0.131 ± 0.006 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.148 ± 0.001 | - | 0.174 ± 0.014 | - | 0.256 ± 0.016 | 0.411 ± 0.057 | 0.249 ± 0.010 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.084 ± 0.003 | - | 0.051 ± 0.000 | - | 0.124 ± 0.008 | 0.081 ± 0.023 | 0.052 ± 0.005 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.058 ± 0.000 | - | 0.061 ± 0.000 | - | 0.142 ± 0.007 | 0.109 ± 0.010 | 0.078 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.150 ± 0.001 | - | 0.155 ± 0.028 | - | 0.177 ± 0.004 | 0.216 ± 0.014 | 0.132 ± 0.000 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 1 | `1536x1536` | 44.035 ± 0.346 | - | 43.900 ± 0.163 | - | 59.861 ± 0.200 | 60.586 ± 0.436 | 50.354 ± 4.964 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 24.646 ± 0.191 | - | 24.829 ± 0.530 | - | 25.415 ± 0.527 | 56.357 ± 13.739 | 46.820 ± 15.192 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 1 | `1024x1024` | 21.844 ± 0.384 | - | 19.017 ± 0.111 | - | 24.867 ± 0.152 | 22.210 ± 0.189 | 20.985 ± 0.330 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 16.324 ± 0.149 | - | 11.866 ± 0.147 | - | 11.372 ± 0.797 | 13.986 ± 0.161 | 12.511 ± 2.448 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 1 | `160x160` | 6.858 ± 0.020 | - | 6.855 ± 0.027 | - | 7.947 ± 0.008 | 7.985 ± 0.090 | 8.254 ± 0.135 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 9.513 ± 0.033 | - | 7.517 ± 0.013 | - | 10.368 ± 0.022 | 11.639 ± 0.109 | 11.501 ± 0.180 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 1 | `192x192` | 8.155 ± 0.022 | - | 8.161 ± 0.061 | - | 8.777 ± 0.042 | 9.504 ± 0.111 | 9.133 ± 0.073 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 11.570 ± 0.024 | - | 9.191 ± 0.040 | - | 11.737 ± 0.039 | 14.277 ± 0.029 | 13.752 ± 0.066 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 1 | `512x512` | 15.252 ± 0.066 | - | 15.329 ± 0.112 | - | 19.503 ± 0.174 | 38.512 ± 0.177 | 14.672 ± 0.570 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 14.922 ± 0.059 | - | 15.031 ± 0.081 | - | 14.732 ± 0.127 | 32.384 ± 0.395 | 12.453 ± 0.979 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `256x128` | 0.322 ± 0.003 | 0.330 ± 0.002 | unsupported | - | 0.609 ± 0.003 | 0.747 ± 0.043 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `768x384` | 6.255 ± 0.011 | 6.224 ± 0.024 | unsupported | - | 8.709 ± 0.035 | 9.581 ± 0.086 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.369 ± 0.003 | 0.465 ± 0.008 | unsupported | - | 0.511 ± 0.004 | 1.311 ± 0.186 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 4.141 ± 0.266 | 4.519 ± 0.020 | unsupported | - | 5.659 ± 0.065 | 9.400 ± 0.345 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 1 | `768x768` | 32.151 ± 0.466 | - | 31.708 ± 0.140 | - | 42.569 ± 0.134 | 31.755 ± 0.286 | 27.976 ± 1.607 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 18.173 ± 0.175 | - | 17.910 ± 0.147 | - | 21.870 ± 0.131 | 19.796 ± 0.354 | 54.526 ± 13.751 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 1 | `768x384,rhs=16` | - | 11.849 ± 0.042 | 11.810 ± 0.038 | - | 9.051 ± 0.020 | 55.689 ± 0.182 | 10.525 ± 0.139 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 7.965 ± 0.115 | 8.102 ± 0.049 | - | 6.273 ± 0.016 | 54.015 ± 1.084 | 8.721 ± 0.121 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 1 | `1024x1024` | 21.625 ± 0.266 | - | 21.630 ± 0.123 | - | 32.517 ± 0.413 | 33.538 ± 0.273 | 24.703 ± 18.026 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 16.267 ± 0.142 | - | 14.897 ± 0.097 | - | 15.604 ± 0.174 | 24.773 ± 4.861 | 26.119 ± 11.588 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 1 | `2048x2048` | 0.991 ± 0.074 | - | 1.040 ± 0.139 | - | 1.292 ± 0.098 | 20.183 ± 0.221 | 2.692 ± 0.032 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.422 ± 0.041 | - | 0.469 ± 0.046 | - | 1.429 ± 0.032 | 12.213 ± 2.475 | 2.692 ± 0.040 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 1 | `512x256` | 16.334 ± 0.361 | - | 16.778 ± 0.071 | - | 19.774 ± 0.324 | 19.948 ± 0.079 | 21.390 ± 1.696 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 18.876 ± 0.134 | - | 15.796 ± 0.158 | - | 16.289 ± 0.089 | 56.969 ± 20.853 | 19.480 ± 8.058 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 1 | `512x256` | 16.553 ± 0.402 | - | 16.811 ± 0.436 | - | 19.713 ± 0.201 | 20.137 ± 0.111 | 19.437 ± 0.418 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 18.941 ± 0.164 | - | 15.867 ± 0.212 | - | 16.457 ± 0.190 | 56.705 ± 10.963 | 18.065 ± 4.060 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `256x128` | 0.891 ± 0.014 | 0.933 ± 0.005 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `768x384` | 19.430 ± 1.085 | 19.155 ± 0.080 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.911 ± 0.024 | 0.953 ± 0.005 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 12.472 ± 1.084 | 11.571 ± 0.721 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `256x128` | 0.897 ± 0.019 | 0.931 ± 0.005 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `768x384` | 18.675 ± 0.278 | 18.882 ± 0.267 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.898 ± 0.027 | 0.950 ± 0.004 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 12.346 ± 0.505 | 11.437 ± 0.073 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 1 | `1024x1024` | 21.630 ± 0.141 | - | 19.052 ± 0.105 | - | 24.828 ± 0.256 | 22.221 ± 0.104 | 20.942 ± 0.355 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 16.217 ± 0.110 | - | 11.902 ± 0.165 | - | 11.404 ± 0.227 | 14.212 ± 0.172 | 12.377 ± 0.104 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 1 | `768x384` | - | 52.458 ± 0.404 | 53.040 ± 0.321 | - | 61.211 ± 0.639 | 62.562 ± 0.356 | 64.152 ± 2.660 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 54.669 ± 0.409 | 53.133 ± 0.563 | - | 116.351 ± 19.861 | 52.588 ± 7.990 | 50.494 ± 11.535 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 1 | `4096x4096,rhs=64` | 34.627 ± 0.221 | - | 34.488 ± 0.815 | - | 30.302 ± 0.332 | 128.082 ± 1.731 | 29.563 ± 0.930 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 18.249 ± 0.363 | - | 19.098 ± 0.205 | - | 24.852 ± 2.187 | 113.489 ± 7.839 | 19.944 ± 0.398 | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `1024x64` | 0.139 ± 0.002 | 0.140 ± 0.001 | 0.140 ± 0.001 | 1 | 0.158 ± 0.028 | 0.036 ± 0.005 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `4096x256` | 2.314 ± 0.009 | 2.217 ± 0.007 | 2.216 ± 0.020 | 1 | 2.425 ± 0.028 | 2.021 ± 0.206 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.098 ± 0.001 | 0.104 ± 0.003 | 0.106 ± 0.006 | 1 | 0.077 ± 0.005 | 0.129 ± 0.012 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.908 ± 0.014 | 0.919 ± 0.011 | 0.926 ± 0.024 | 1 | 0.980 ± 0.015 | 0.451 ± 0.346 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `1024x64` | 0.078 ± 0.002 | 0.079 ± 0.000 | 0.081 ± 0.000 | 1 | 0.138 ± 0.001 | 0.254 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `4096x256` | 1.342 ± 0.005 | 1.260 ± 0.006 | 1.240 ± 0.017 | 1 | 1.751 ± 0.039 | 2.628 ± 0.024 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.046 ± 0.003 | 0.056 ± 0.006 | 0.062 ± 0.001 | 1 | 0.084 ± 0.001 | 0.159 ± 0.007 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.570 ± 0.004 | 0.585 ± 0.003 | 0.589 ± 0.006 | 1 | 0.698 ± 0.015 | 1.087 ± 0.028 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `1024x64` | 0.197 ± 0.001 | 0.197 ± 0.001 | 0.198 ± 0.001 | 1 | 0.283 ± 0.002 | 0.184 ± 0.004 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `4096x256` | 3.298 ± 0.002 | 3.147 ± 0.018 | 3.125 ± 0.009 | 1 | 4.401 ± 0.021 | 1.814 ± 0.022 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.085 ± 0.000 | 0.092 ± 0.009 | 0.100 ± 0.000 | 1 | 0.107 ± 0.001 | 0.139 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 1.191 ± 0.006 | 1.207 ± 0.006 | 1.209 ± 0.009 | 1 | 1.520 ± 0.014 | 0.964 ± 0.013 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.068 ± 0.001 | 0.069 ± 0.001 | 0.069 ± 0.000 | 1 | 0.160 ± 0.001 | 0.179 ± 0.008 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.523 ± 0.002 | 0.528 ± 0.009 | 0.526 ± 0.005 | 1 | 1.749 ± 0.022 | 1.821 ± 0.012 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.061 ± 0.001 | 0.062 ± 0.001 | 0.074 ± 0.001 | 1 | 0.067 ± 0.002 | 0.179 ± 0.004 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.194 ± 0.004 | 0.213 ± 0.004 | 0.215 ± 0.009 | 1 | 0.669 ± 0.052 | 1.288 ± 0.198 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.028 ± 0.004 | 0.023 ± 0.004 | 0.029 ± 0.002 | 1 | 0.211 ± 0.002 | 0.178 ± 0.006 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.551 ± 0.021 | 0.531 ± 0.026 | 0.486 ± 0.028 | 1 | 2.515 ± 0.094 | 1.940 ± 0.007 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.042 ± 0.009 | 0.044 ± 0.003 | 0.054 ± 0.000 | 1 | 0.158 ± 0.007 | 0.177 ± 0.003 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.281 ± 0.013 | 0.305 ± 0.111 | 0.285 ± 0.070 | 1 | 1.934 ± 0.113 | 1.199 ± 0.055 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.078 ± 0.001 | 0.077 ± 0.001 | 0.078 ± 0.000 | 1 | 0.134 ± 0.003 | 0.219 ± 0.008 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 1.013 ± 0.005 | 1.014 ± 0.005 | 1.004 ± 0.004 | 1 | 2.045 ± 0.027 | 2.239 ± 0.025 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.081 ± 0.008 | 0.091 ± 0.001 | 0.093 ± 0.000 | 1 | 0.062 ± 0.001 | 0.207 ± 0.003 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.482 ± 0.023 | 0.466 ± 0.002 | 0.474 ± 0.015 | 1 | 0.765 ± 0.005 | 1.666 ± 0.377 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.109 ± 0.004 | 0.108 ± 0.005 | 0.112 ± 0.002 | 1 | 0.132 ± 0.003 | 0.209 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.773 ± 0.025 | 1.801 ± 0.041 | 1.810 ± 0.050 | 1 | 2.322 ± 0.049 | 2.290 ± 0.043 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.078 ± 0.002 | 0.094 ± 0.004 | 0.097 ± 0.001 | 1 | 0.124 ± 0.003 | 0.197 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.876 ± 0.004 | 0.900 ± 0.123 | 0.894 ± 0.012 | 1 | 1.089 ± 0.031 | 1.382 ± 0.434 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.095 ± 0.001 | 0.097 ± 0.003 | 0.097 ± 0.001 | 1 | unsupported | 0.262 ± 0.004 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 1.159 ± 0.004 | 1.169 ± 0.028 | 1.140 ± 0.006 | 1 | unsupported | 3.145 ± 0.032 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.089 ± 0.001 | 0.099 ± 0.001 | 0.102 ± 0.001 | 1 | unsupported | 0.242 ± 0.003 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.540 ± 0.006 | 0.524 ± 0.002 | 0.528 ± 0.006 | 1 | unsupported | 1.854 ± 0.079 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.104 ± 0.001 | 0.103 ± 0.000 | 0.106 ± 0.000 | 1 | unsupported | 0.229 ± 0.016 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.731 ± 0.009 | 1.728 ± 0.023 | 1.707 ± 0.006 | 1 | unsupported | 3.182 ± 0.021 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.076 ± 0.003 | 0.091 ± 0.001 | 0.094 ± 0.001 | 1 | unsupported | 0.222 ± 0.004 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.846 ± 0.008 | 0.873 ± 0.009 | 0.869 ± 0.011 | 1 | unsupported | 1.812 ± 0.055 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.016 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.001 | 3 | 0.013 ± 0.000 | 0.049 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.094 ± 0.005 | 0.095 ± 0.004 | 0.096 ± 0.007 | 3 | 0.092 ± 0.007 | 0.221 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.030 ± 0.000 | 0.049 ± 0.001 | 0.053 ± 0.001 | 3 | 0.015 ± 0.000 | 0.038 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.104 ± 0.003 | 0.119 ± 0.009 | 0.114 ± 0.013 | 3 | 0.095 ± 0.002 | 0.170 ± 0.007 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.012 ± 0.000 | 0.014 ± 0.000 | 0.014 ± 0.001 | 3 | 0.015 ± 0.000 | 0.049 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.091 ± 0.010 | 0.086 ± 0.003 | 0.096 ± 0.014 | 3 | 0.169 ± 0.002 | 0.267 ± 0.003 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.026 ± 0.000 | 0.045 ± 0.001 | 0.048 ± 0.001 | 3 | 0.014 ± 0.000 | 0.037 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.091 ± 0.015 | 0.111 ± 0.012 | 0.111 ± 0.005 | 3 | 0.173 ± 0.024 | 0.181 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.034 ± 0.000 | 0.034 ± 0.001 | 0.036 ± 0.001 | 1 | 0.100 ± 0.002 | 0.164 ± 0.005 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.334 ± 0.026 | 0.323 ± 0.006 | 0.327 ± 0.014 | 1 | 1.385 ± 0.012 | 1.646 ± 0.022 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.041 ± 0.001 | 0.042 ± 0.001 | 0.055 ± 0.001 | 1 | 0.092 ± 0.004 | 0.149 ± 0.009 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.132 ± 0.015 | 0.148 ± 0.033 | 0.155 ± 0.029 | 1 | 0.633 ± 0.095 | 1.107 ± 0.114 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.017 ± 0.006 | 0.015 ± 0.003 | 0.018 ± 0.001 | 1 | 0.159 ± 0.001 | 0.164 ± 0.014 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.347 ± 0.019 | 0.379 ± 0.058 | 0.356 ± 0.032 | 1 | 2.247 ± 0.036 | 1.617 ± 0.017 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.032 ± 0.009 | 0.030 ± 0.003 | 0.043 ± 0.002 | 1 | 0.217 ± 0.000 | 0.158 ± 0.006 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.173 ± 0.036 | 0.220 ± 0.094 | 0.207 ± 0.062 | 1 | 2.742 ± 0.096 | 1.096 ± 0.029 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `1024x64` | 0.054 ± 0.000 | 0.055 ± 0.004 | 0.056 ± 0.002 | 1 | 0.119 ± 0.001 | 0.196 ± 0.030 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `4096x256` | 0.924 ± 0.003 | 0.879 ± 0.005 | 0.852 ± 0.004 | 1 | 1.808 ± 0.033 | 1.746 ± 0.038 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.127 ± 0.068 | 0.296 ± 0.046 | 0.315 ± 0.066 | 1 | 0.095 ± 0.001 | 0.134 ± 0.002 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.397 ± 0.005 | 0.413 ± 0.011 | 0.419 ± 0.087 | 1 | 0.686 ± 0.012 | 0.924 ± 0.016 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `1024x64` | 0.056 ± 0.002 | 0.056 ± 0.001 | 0.058 ± 0.000 | 1 | 0.121 ± 0.001 | 0.198 ± 0.006 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `4096x256` | 0.946 ± 0.005 | 0.907 ± 0.010 | 0.890 ± 0.009 | 1 | 1.829 ± 0.009 | 1.754 ± 0.036 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.127 ± 0.023 | 0.207 ± 0.229 | 0.052 ± 0.000 | 1 | 0.098 ± 0.001 | 0.139 ± 0.010 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.414 ± 0.004 | 0.433 ± 0.011 | 0.432 ± 0.008 | 1 | 0.712 ± 0.004 | 0.934 ± 0.025 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.068 ± 0.001 | 0.068 ± 0.000 | 0.067 ± 0.001 | 1 | 0.139 ± 0.001 | 0.239 ± 0.003 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.925 ± 0.006 | 0.933 ± 0.004 | 0.909 ± 0.006 | 1 | 1.229 ± 0.004 | 2.162 ± 0.013 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.077 ± 0.001 | 0.086 ± 0.000 | 0.090 ± 0.002 | 1 | 0.061 ± 0.001 | 0.206 ± 0.007 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.467 ± 0.007 | 0.459 ± 0.004 | 0.462 ± 0.006 | 1 | 0.499 ± 0.063 | 1.291 ± 0.032 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.069 ± 0.001 | 0.065 ± 0.001 | 0.071 ± 0.001 | 1 | 0.219 ± 0.002 | 0.228 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.155 ± 0.015 | 1.109 ± 0.025 | 1.079 ± 0.015 | 1 | 3.495 ± 0.067 | 2.238 ± 0.024 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.053 ± 0.003 | 0.069 ± 0.001 | 0.074 ± 0.002 | 1 | 0.134 ± 0.003 | 0.190 ± 0.001 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.589 ± 0.035 | 0.587 ± 0.034 | 0.582 ± 0.018 | 1 | 1.536 ± 0.066 | 1.272 ± 0.022 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `1024x64` | 0.193 ± 0.000 | 0.192 ± 0.000 | 0.193 ± 0.001 | 1 | 0.276 ± 0.002 | 0.338 ± 0.009 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `4096x256` | 3.087 ± 0.002 | 3.062 ± 0.009 | 3.048 ± 0.005 | 1 | 4.279 ± 0.018 | 4.009 ± 0.056 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.084 ± 0.003 | 0.096 ± 0.002 | 0.100 ± 0.000 | 1 | 0.170 ± 0.006 | 0.211 ± 0.014 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 1.170 ± 0.005 | 1.186 ± 0.017 | 1.191 ± 0.509 | 1 | 1.519 ± 0.033 | 2.051 ± 0.132 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.721 ± 0.022 | 0.763 ± 0.011 | 0.762 ± 0.009 | 43 | 0.265 ± 0.003 | 0.213 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 12.212 ± 0.064 | 13.888 ± 5.223 | 12.524 ± 0.855 | 49 | 5.700 ± 0.096 | 2.285 ± 0.080 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.933 ± 0.040 | 1.000 ± 0.039 | 1.031 ± 0.077 | 43 | 0.185 ± 0.005 | 0.154 ± 0.010 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 7.461 ± 0.042 | 8.421 ± 1.429 | 7.964 ± 0.200 | 49 | 2.363 ± 0.066 | 1.228 ± 0.031 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.755 ± 0.004 | 0.798 ± 0.008 | 0.794 ± 0.005 | 43 | 0.428 ± 0.002 | 0.323 ± 0.013 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 19.139 ± 0.120 | 20.360 ± 2.212 | 19.273 ± 0.897 | 49 | 8.535 ± 0.051 | 3.183 ± 0.073 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.923 ± 0.017 | 0.985 ± 0.009 | 0.979 ± 0.071 | 43 | 0.340 ± 0.002 | 0.214 ± 0.004 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 9.167 ± 0.154 | 9.528 ± 0.800 | 9.478 ± 1.342 | 49 | 2.995 ± 0.144 | 1.872 ± 0.244 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 1 | `33554432` | 28.746 ± 0.374 | - | unsupported | - | 25.839 ± 0.253 | - | 28.625 ± 0.526 | 39.538 ± 0.473 |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 21.471 ± 0.622 | - | unsupported | - | 20.788 ± 0.093 | - | 27.636 ± 0.718 | 21.142 ± 0.509 |
| cpu/output_reuse | `conj_into` | - | c64 | 1 | `16777216` | 21.320 ± 0.255 | - | unsupported | - | 25.681 ± 0.206 | - | 22.183 ± 0.639 | 23.633 ± 0.729 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 14.664 ± 0.453 | - | unsupported | - | 15.168 ± 0.751 | - | 21.657 ± 0.212 | 14.827 ± 0.463 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 1 | `33554432` | 13.963 ± 0.128 | - | unsupported | - | 21.170 ± 0.497 | - | 12.391 ± 0.249 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 14.703 ± 0.126 | - | unsupported | - | 15.271 ± 0.549 | - | 13.821 ± 0.461 | - |
| cpu/output_reuse | `div_into` | - | f64 | 1 | `33554432` | 26.207 ± 0.373 | - | unsupported | - | 26.240 ± 0.521 | - | 28.571 ± 0.609 | 37.892 ± 0.665 |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 21.376 ± 0.526 | - | unsupported | - | 20.904 ± 0.232 | - | 26.346 ± 0.948 | 21.724 ± 0.496 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 1 | `1024x1024` | 48.230 ± 0.470 | - | unsupported | - | 49.688 ± 0.418 | - | 47.664 ± 0.098 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 22.843 ± 0.157 | - | unsupported | - | 25.078 ± 0.123 | - | 23.325 ± 0.153 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 1 | `1024x1024` | 48.322 ± 0.164 | - | unsupported | - | 49.395 ± 0.069 | - | 47.316 ± 1.696 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 22.858 ± 0.246 | - | unsupported | - | 25.009 ± 0.133 | - | 23.195 ± 0.472 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 1 | `33554432` | 28.056 ± 0.371 | - | unsupported | - | 26.004 ± 0.441 | - | 28.370 ± 0.630 | 39.382 ± 0.504 |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 21.368 ± 0.446 | - | unsupported | - | 20.773 ± 0.408 | - | 27.490 ± 0.641 | 21.303 ± 0.633 |
| cpu/output_reuse | `neg_into` | - | f64 | 1 | `33554432` | 22.167 ± 0.341 | - | unsupported | - | 21.013 ± 0.621 | - | 21.300 ± 0.484 | 26.624 ± 0.608 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 15.214 ± 0.646 | - | unsupported | - | 14.640 ± 0.181 | - | 21.280 ± 0.524 | 15.191 ± 0.672 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `256x256,rhs=16` | 0.540 ± 0.002 | unsupported | unsupported | - | 0.901 ± 0.002 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `768x768,rhs=16` | 8.980 ± 0.047 | unsupported | unsupported | - | 12.478 ± 0.257 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.563 ± 0.001 | unsupported | unsupported | - | 0.609 ± 0.002 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 5.947 ± 0.067 | unsupported | unsupported | - | 6.772 ± 0.117 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 1 | `33554432` | 28.565 ± 0.755 | - | unsupported | - | 25.886 ± 0.325 | - | 29.267 ± 0.840 | 39.545 ± 0.422 |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 21.701 ± 0.115 | - | unsupported | - | 21.293 ± 0.735 | - | 27.330 ± 1.080 | 21.165 ± 0.319 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 1 | `8192x1 -> 8192x4096` | 108.111 ± 3.232 | - | 0.001 ± 0.000 | - | 109.295 ± 0.815 | 108.468 ± 4.212 | 133.122 ± 7.829 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 42.818 ± 0.215 | - | 0.002 ± 0.000 | - | 34.859 ± 0.261 | 55.423 ± 0.986 | 133.279 ± 4.668 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 1 | `33554432` | 65.321 ± 2.141 | - | 67.452 ± 2.390 | - | 68.010 ± 1.664 | 69.235 ± 0.575 | 74.775 ± 1.877 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 23.329 ± 1.124 | - | 22.512 ± 0.263 | - | 22.694 ± 0.133 | 35.895 ± 1.192 | 77.320 ± 2.907 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 1 | `8192 -> 8192x8192` | 214.397 ± 0.539 | - | 215.134 ± 1.681 | - | 217.868 ± 1.672 | 219.147 ± 3.728 | 249.867 ± 4.359 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 70.554 ± 0.598 | - | 70.301 ± 0.333 | - | 69.681 ± 2.066 | 110.859 ± 1.282 | 249.333 ± 3.392 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 1 | `8388608x2x2 -> 8388608x2` | 59.987 ± 1.948 | - | 60.647 ± 1.694 | - | 70.887 ± 2.576 | 67.472 ± 1.433 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 20.215 ± 0.263 | - | 20.288 ± 0.208 | - | 23.734 ± 0.847 | 35.206 ± 0.191 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 1 | `33554432 -> 8192x4096` | 134.689 ± 4.308 | - | 0.001 ± 0.000 | - | 123.695 ± 2.701 | 118.691 ± 1.280 | 151.934 ± 7.912 | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 40.788 ± 0.672 | - | 0.002 ± 0.000 | - | 40.100 ± 1.198 | 50.143 ± 6.144 | 154.023 ± 2.230 | - |
| cpu/structural_shape | `transpose` | - | f64 | 1 | `4096x4096` | 85.264 ± 3.894 | - | 0.001 ± 0.000 | - | 77.560 ± 0.328 | 83.512 ± 1.137 | 214.499 ± 4.298 | 128.656 ± 2.381 |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 29.796 ± 0.529 | - | 0.001 ± 0.000 | - | 77.526 ± 0.261 | 42.822 ± 0.778 | 213.877 ± 2.354 | 51.769 ± 1.491 |
| cpu/structural_shape | `tril` | - | f64 | 1 | `4096x4096` | 59.323 ± 0.402 | - | 58.768 ± 0.556 | - | 64.459 ± 0.654 | 64.133 ± 1.862 | 80.121 ± 1.179 | - |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 20.921 ± 0.279 | - | 20.769 ± 0.224 | - | 23.293 ± 0.135 | 32.819 ± 0.229 | 81.261 ± 4.485 | - |
| cpu/structural_shape | `triu` | - | f64 | 1 | `4096x4096` | 59.165 ± 0.522 | - | 58.079 ± 0.714 | - | 62.581 ± 0.710 | 64.864 ± 2.150 | 81.072 ± 1.470 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 20.301 ± 0.171 | - | 19.957 ± 0.370 | - | 22.420 ± 0.234 | 32.852 ± 0.142 | 80.852 ± 1.071 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.002 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.002 ± 0.000 | - | - | - |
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
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 7.774657 | 485916.06 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 3.937656 | 246103.50 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 4.029396 | 251837.25 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 5.580164 | 348760.25 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.191764 | 136985.25 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.371167 | 148197.94 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.206531 | 512908.19 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 4.141966 | 258872.88 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 4.580664 | 286291.50 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 5.736575 | 358535.94 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.281190 | 142574.38 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.510798 | 156924.88 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 18.041381 | 1127586.31 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 17.966131 | 1122883.19 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 6.288527 | 393032.94 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 6.698369 | 418648.06 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 19.068604 | 1191787.75 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 18.511927 | 1156995.44 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 9.679944 | 604996.50 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 9.980825 | 623801.56 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 11.951275 | 746954.69 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 9.745740 | 609108.75 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 5.151469 | 321966.81 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 5.280289 | 330018.06 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 153.297815 | 9581113.44 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 139.339534 | 8708720.88 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 100.083425 | 6255214.06 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 99.580189 | 6223761.81 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 20.977731 | 1311108.19 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 8.176509 | 511031.81 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 5.900592 | 368787.00 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 7.436444 | 464777.75 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 150.400649 | 9400040.56 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 90.546644 | 5659165.25 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 66.251538 | 4140721.12 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 72.297445 | 4518590.31 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 14.261566 | 891347.88 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 14.928699 | 933043.69 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 310.881255 | 19430078.44 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 306.483998 | 19155249.88 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 14.576845 | 911052.81 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 15.244619 | 952788.69 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 199.557520 | 12472345.00 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 185.132517 | 11570782.31 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 14.354842 | 897177.62 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 14.896518 | 931032.38 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 298.798217 | 18674888.56 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 302.110165 | 18881885.31 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 14.366373 | 897898.31 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 15.194065 | 949629.06 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 197.542143 | 12346383.94 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 182.998510 | 11437406.88 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.326055 | 36344.61 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.085435 | 157584.92 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.891157 | 138924.33 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 8.957171 | 139955.80 |
| erf | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 8.965266 | 140082.28 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.170453 | 2021306.62 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 19.402678 | 2425334.75 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 18.511793 | 2313974.12 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 17.734617 | 2216827.12 |
| erf | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 17.731260 | 2216407.50 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.230308 | 128598.56 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.912791 | 76762.36 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.288245 | 98253.83 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.649028 | 103891.06 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.775143 | 105861.61 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.605367 | 450670.88 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.836546 | 979568.25 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.260873 | 907609.12 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.349218 | 918652.25 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 7.406194 | 925774.25 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.225445 | 253522.58 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.827169 | 137924.52 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.019918 | 78436.22 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.061085 | 79079.45 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.168786 | 80762.28 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 21.023538 | 2627942.25 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.008690 | 1751086.25 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.735552 | 1341944.00 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.078478 | 1259809.75 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.917960 | 1239745.00 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.182274 | 159098.03 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.407372 | 84490.19 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.967980 | 46374.69 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.566164 | 55721.31 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.942956 | 61608.69 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.699098 | 1087387.25 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.583219 | 697902.38 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.562516 | 570314.50 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.680356 | 585044.50 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.710613 | 588826.62 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.756437 | 183694.33 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 18.116711 | 283073.61 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.607217 | 196987.77 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.585197 | 196643.70 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 12.684151 | 198189.86 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.515100 | 1814387.50 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 35.208259 | 4401032.38 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 26.387660 | 3298457.50 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 25.177637 | 3147204.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 24.996239 | 3124529.88 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.911948 | 139249.19 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.820875 | 106576.17 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.452479 | 85194.98 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.909820 | 92340.94 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.420342 | 100317.84 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.712599 | 964074.88 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.158076 | 1519759.50 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.527323 | 1190915.38 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.656344 | 1207043.00 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 9.671883 | 1208985.38 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.451369 | 178927.64 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.246195 | 160096.80 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.383152 | 68486.75 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.421915 | 69092.42 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.439678 | 69369.97 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.569460 | 1821182.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 13.994705 | 1749338.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.184801 | 523100.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.222873 | 527859.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.210880 | 526360.00 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.433525 | 178648.83 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.314547 | 67414.80 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.928850 | 61388.28 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.949919 | 61717.48 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.755910 | 74311.09 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.305048 | 1288131.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.349744 | 668718.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.551626 | 193953.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.706826 | 213353.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.718898 | 214862.25 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.379636 | 177806.81 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 13.477616 | 210587.75 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.772020 | 27687.81 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.494743 | 23355.36 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.832923 | 28639.42 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.517287 | 1939660.88 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 20.119457 | 2514932.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.404480 | 550560.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.251195 | 531399.38 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.889912 | 486239.00 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.348897 | 177326.52 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 10.129227 | 158269.17 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.697616 | 42150.25 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.840873 | 44388.64 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.426093 | 53532.70 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.589092 | 1198636.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 15.471455 | 1933931.88 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.244369 | 280546.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.440074 | 305009.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.281618 | 285202.25 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.044491 | 219445.17 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.578967 | 134046.36 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.966479 | 77601.23 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.929810 | 77028.28 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.973311 | 77707.98 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.910487 | 2238810.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 16.360779 | 2045097.38 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.104834 | 1013104.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.112708 | 1014088.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 8.032725 | 1004090.62 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.275085 | 207423.20 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.984562 | 62258.78 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.166485 | 80726.33 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.838227 | 91222.30 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.970504 | 93289.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 13.325095 | 1665636.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.118777 | 764847.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.854094 | 481761.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.728559 | 466069.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.789714 | 473714.25 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.347162 | 208549.41 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.439598 | 131868.72 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.969389 | 108896.70 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.935856 | 108372.75 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 7.171746 | 112058.53 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.320993 | 2290124.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 18.578889 | 2322361.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 14.183527 | 1772940.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 14.407474 | 1800934.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 14.481772 | 1810221.50 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.621037 | 197203.70 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.935371 | 123990.17 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.996369 | 78068.27 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.993336 | 93645.88 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.220410 | 97193.91 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.054887 | 1381860.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.710495 | 1088811.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.009604 | 876200.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.201081 | 900135.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 7.153753 | 894219.12 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.766343 | 261974.11 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.093798 | 95215.59 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.181802 | 96590.66 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 6.210786 | 97043.53 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.160207 | 3145025.88 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.271452 | 1158931.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.352472 | 1169059.00 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.123355 | 1140419.38 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.457279 | 241519.98 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.722252 | 89410.19 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.324183 | 98815.36 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.527672 | 101994.88 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.833707 | 1854213.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.316557 | 539569.62 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.188778 | 523597.25 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.225607 | 528200.88 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.644509 | 228820.45 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.649253 | 103894.58 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.592026 | 103000.41 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 6.782200 | 105971.88 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.457481 | 3182185.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.846119 | 1730764.88 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.820481 | 1727560.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.656155 | 1707019.38 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.209374 | 222021.47 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.845598 | 75712.47 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.816407 | 90881.36 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.001181 | 93768.45 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.492000 | 1811500.00 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.771449 | 846431.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.983405 | 872925.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.949792 | 868724.00 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 3.146433 | 49163.02 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.818365 | 12786.95 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.007446 | 15741.34 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.071024 | 16734.75 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.226965 | 19171.33 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.768516 | 221064.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.734698 | 91837.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.752171 | 94021.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.759634 | 94954.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.766237 | 95779.62 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.428042 | 37938.16 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.950491 | 14851.42 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.906372 | 29787.06 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.127677 | 48869.95 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.365701 | 52589.08 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.360484 | 170060.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.762780 | 95347.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.833827 | 104228.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.953169 | 119146.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.909187 | 113648.38 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 3.133329 | 48958.27 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.943578 | 14743.41 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.740319 | 11567.48 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.866173 | 13533.95 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.883535 | 13805.23 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 2.135499 | 266937.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.349693 | 168711.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.729147 | 91143.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.687230 | 85903.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.768321 | 96040.12 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.382197 | 37221.83 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.904785 | 14137.27 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.647740 | 25745.94 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.898850 | 45294.53 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.100056 | 48438.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.450843 | 181355.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.380161 | 172520.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.731134 | 91391.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.887566 | 110945.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.889019 | 111127.38 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.484057 | 163813.39 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.406810 | 100106.41 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.207191 | 34487.36 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.199146 | 34361.66 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.296867 | 35888.55 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.169932 | 1646241.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.079367 | 1384920.88 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.672275 | 334034.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.583440 | 322930.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.619707 | 327463.38 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.562880 | 149420.00 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.897185 | 92143.52 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.647443 | 41366.30 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.701884 | 42216.94 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.521902 | 55029.72 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.857108 | 1107138.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.062749 | 632843.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.059859 | 132482.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.186976 | 148372.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.237199 | 154649.88 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.506750 | 164167.97 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.206932 | 159483.31 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.101301 | 17207.83 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.989543 | 15461.61 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.152025 | 18000.39 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.936708 | 1617088.50 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 17.979142 | 2247392.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.779575 | 347446.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.030762 | 378845.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.850186 | 356273.25 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.084342 | 157567.84 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 13.858033 | 216531.77 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.036664 | 31822.88 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.919156 | 29986.81 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.729345 | 42646.02 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.765557 | 1095694.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 21.937640 | 2742205.00 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.384354 | 173044.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.759203 | 219900.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.653616 | 206702.00 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.512407 | 195506.36 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.598611 | 118728.30 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.449814 | 53903.34 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.509455 | 54835.23 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.579977 | 55937.14 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.968259 | 1746032.38 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.462472 | 1807809.00 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.391154 | 923894.25 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.032737 | 879092.12 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 6.819209 | 852401.12 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.551257 | 133613.39 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.091055 | 95172.73 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 8.153041 | 127391.27 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 18.960265 | 296254.14 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 20.178726 | 315292.59 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.394155 | 924269.38 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.491228 | 686403.50 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.177992 | 397249.00 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.303236 | 412904.50 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.348390 | 418548.75 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.645344 | 197583.50 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.748840 | 121075.62 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.601647 | 56275.73 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.608790 | 56387.34 |
| silu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.702485 | 57851.33 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.029885 | 1753735.62 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.634425 | 1829303.12 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.565449 | 945681.12 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.256914 | 907114.25 |
| silu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.123516 | 890439.50 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.901158 | 139080.59 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.302549 | 98477.33 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 8.143112 | 127236.12 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 13.252702 | 207073.47 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.334122 | 52095.66 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.470227 | 933778.38 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.696079 | 712009.88 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.311241 | 413905.12 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.460750 | 432593.75 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.459788 | 432473.50 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.322152 | 239408.62 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.914873 | 139294.89 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.332508 | 67695.44 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.350091 | 67970.17 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.294217 | 67097.14 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.296353 | 2162044.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.835561 | 1229445.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.397676 | 924709.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.462307 | 932788.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.270860 | 908857.50 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.171198 | 205799.97 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.888062 | 60750.97 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.897184 | 76518.50 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.530023 | 86406.61 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.779257 | 90300.89 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.326336 | 1290792.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.989020 | 498627.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.736324 | 467040.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.674730 | 459341.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.693333 | 461666.62 |
| softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.589757 | 227964.95 |
| softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 13.989310 | 218582.97 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.425712 | 69151.75 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.159756 | 64996.19 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.519947 | 70624.17 |
| softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.903023 | 2237877.88 |
| softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 27.956208 | 3494526.00 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.239026 | 1154878.25 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.874376 | 1109297.00 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 8.631233 | 1078904.12 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.190925 | 190483.20 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 8.556427 | 133694.17 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.413991 | 53343.61 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.444872 | 69451.12 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.726506 | 73851.66 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.179522 | 1272440.25 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.286274 | 1535784.25 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.714960 | 589370.00 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.695625 | 586953.12 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.656371 | 582046.38 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 21.629555 | 337961.80 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 17.682672 | 276291.75 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.364506 | 193195.41 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.270430 | 191725.47 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 12.380285 | 193441.95 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 32.071147 | 4008893.38 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 34.228835 | 4278604.38 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 24.693535 | 3086691.88 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 24.497500 | 3062187.50 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 24.383268 | 3047908.50 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.489321 | 210770.64 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 10.848476 | 169507.44 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.381757 | 84089.95 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.115324 | 95551.94 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.390577 | 99852.77 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.408269 | 2051033.62 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.152335 | 1519041.88 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.363487 | 1170435.88 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.491156 | 1186394.50 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 9.529336 | 1191167.00 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.640879 | 213138.73 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 16.989120 | 265455.00 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 46.129845 | 720778.83 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 48.860219 | 763440.92 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 48.763740 | 761933.44 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.282570 | 2285321.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 45.602991 | 5700373.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 97.695021 | 12211877.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 111.103134 | 13887891.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 100.195606 | 12524450.75 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.884740 | 154449.06 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.853418 | 185209.66 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 59.701022 | 932828.47 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 64.019027 | 1000297.30 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 66.001421 | 1031272.20 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.822567 | 1227820.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 18.907712 | 2363464.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 59.688459 | 7461057.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 67.371691 | 8421461.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 63.715716 | 7964464.50 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 20.657905 | 322779.77 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 27.365827 | 427591.05 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 48.319283 | 754988.80 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 51.095662 | 798369.72 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 50.808187 | 793877.92 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.464985 | 3183123.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 68.278657 | 8534832.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 153.114221 | 19139277.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 162.877839 | 20359729.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 154.187323 | 19273415.38 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.694446 | 213975.72 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 21.749161 | 339830.64 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 59.071349 | 922989.83 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 63.052516 | 985195.56 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 62.626725 | 978542.58 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.979007 | 1872375.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 23.960101 | 2995012.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 73.334851 | 9166856.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 76.227472 | 9528434.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 75.820424 | 9477553.00 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 14.417024 | 901064.00 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 8.643694 | 540230.88 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 199.640751 | 12477546.94 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 143.685226 | 8980326.62 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 9.739942 | 608746.38 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 9.009996 | 563124.75 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 108.347801 | 6771737.56 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 95.156061 | 5947253.81 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.024365 | 1522.81 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002545 | 159.06 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.024235 | 1514.69 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002585 | 161.56 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000151 | 9.44 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.022511 | 1406.94 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.007244 | 452.75 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000461 | 28.81 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.021910 | 1369.38 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.007274 | 454.62 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000270 | 16.88 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.023925 | 1495.31 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.006332 | 395.75 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000180 | 11.25 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.023353 | 1459.56 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.006151 | 384.44 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.021391 | 1336.94 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003867 | 241.69 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000131 | 8.19 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.020789 | 1299.31 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003437 | 214.81 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `tenferro-direct` is 11.8x faster than the slowest successful cell (`pytorch-cpu`, 24.151 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/norm_fro` (c64, threads=4, shape=`2048x1536`): `tenferro-direct` is 12.9x faster than the slowest successful cell (`pytorch-cpu`, 11.231 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 21.7x faster than the slowest successful cell (`julia-base`, 7.452 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 20.7x faster than the slowest successful cell (`julia-base`, 7.452 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 19.5x faster than the slowest successful cell (`julia-base`, 7.452 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `jax-cpu` is 10.2x faster than the slowest successful cell (`julia-base`, 7.309 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `pytorch-cpu` is 23.1x faster than the slowest successful cell (`julia-base`, 7.309 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-direct` is 19.0x faster than the slowest successful cell (`julia-base`, 7.309 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-trace` is 17.6x faster than the slowest successful cell (`julia-base`, 7.309 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 16.3x faster than the slowest successful cell (`julia-base`, 8.157 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 24.0x faster than the slowest successful cell (`julia-base`, 8.157 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 23.0x faster than the slowest successful cell (`julia-base`, 8.157 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 21.7x faster than the slowest successful cell (`julia-base`, 8.157 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 5953.4x faster than the slowest successful cell (`julia-base`, 8.710 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `jax-cpu` is 10.2x faster than the slowest successful cell (`julia-base`, 9.233 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 11.9x faster than the slowest successful cell (`julia-base`, 9.233 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 12.1x faster than the slowest successful cell (`julia-base`, 9.233 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 6268.0x faster than the slowest successful cell (`julia-base`, 9.233 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 16.2x faster than the slowest successful cell (`jax-cpu`, 0.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-trace` is 10.9x faster than the slowest successful cell (`jax-cpu`, 0.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x4x4`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`jax-cpu`, 0.014 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 21.2x faster than the slowest successful cell (`jax-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 12.4x faster than the slowest successful cell (`jax-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 15.9x faster than the slowest successful cell (`jax-cpu`, 0.054 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-trace` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.054 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=1, shape=`1x2x2`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`jax-cpu`, 0.026 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigvalsh` (f64, threads=1, shape=`1x2x2`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.018 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=1, shape=`1x2x2`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`jax-cpu`, 0.024 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`jax-cpu`, 0.025 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=1, shape=`1x2x2,rhs=1`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`jax-cpu`, 0.024 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=1, shape=`1x4x4,rhs=1`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.025 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`1x4x4,rhs=1`): `tenferro-direct` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 0.028 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svdvals` (f64, threads=1, shape=`1x2x2`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.023 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `pytorch-cpu` is 15.6x faster than the slowest successful cell (`jax-cpu`, 20.183 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 20.4x faster than the slowest successful cell (`jax-cpu`, 20.183 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 19.4x faster than the slowest successful cell (`jax-cpu`, 20.183 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 28.9x faster than the slowest successful cell (`jax-cpu`, 12.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 26.1x faster than the slowest successful cell (`jax-cpu`, 12.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=1, shape=`1024x64`): `tenferro-eager` is 10.6x faster than the slowest successful cell (`jax-cpu`, 0.164 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-direct` is 15.8x faster than the slowest successful cell (`pytorch-cpu`, 2.742 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-eager` is 12.5x faster than the slowest successful cell (`pytorch-cpu`, 2.742 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-trace` is 13.3x faster than the slowest successful cell (`pytorch-cpu`, 2.742 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 90374.9x faster than the slowest successful cell (`julia-base`, 133.122 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 88675.5x faster than the slowest successful cell (`julia-base`, 133.279 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 104565.5x faster than the slowest successful cell (`julia-base`, 151.934 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 101867.3x faster than the slowest successful cell (`julia-base`, 154.023 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 167315.9x faster than the slowest successful cell (`julia-base`, 214.499 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 161782.9x faster than the slowest successful cell (`julia-base`, 213.877 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 156.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 47.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 87.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 132.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 191.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 162.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 11462.1 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 114.6x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 11384.3 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 28.5x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 182237.2 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1822.4x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 178599.8 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 446.5x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 184745.7 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1847.5x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 177536.7 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 443.8x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 104694.0 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1046.9x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 101526.3 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 253.8x faster than the bound.
