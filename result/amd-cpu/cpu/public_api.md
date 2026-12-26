# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261226_184944/run.yaml`
- Timestamp: `2026-12-26T18:49:44.039585+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261226_184944`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

## CPU Information

- Model: `AMD EPYC 9V74 80-Core Processor`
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

- CSV: `data/results/amd-cpu/cpu/public_api/20261226_184944/cpu_public_api_t1_20261226_184944.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261226_184944/cpu_public_api_t4_20261226_184944.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 1 | `448x448` | 2.915 ± 0.008 | - | 2.901 ± 0.010 | - | 3.707 ± 0.031 | 3.794 ± 0.077 | 3.688 ± 1.919 | - |
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 1.915 ± 0.024 | - | 1.898 ± 0.013 | - | 1.897 ± 0.012 | 2.681 ± 0.120 | 2.662 ± 2.574 | - |
| cpu/complex | `conj` | - | c64 | 1 | `16777216` | 106.000 ± 3.787 | - | 106.570 ± 5.615 | - | 98.392 ± 1.508 | 104.571 ± 0.760 | 114.943 ± 5.483 | 120.596 ± 4.886 |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 35.884 ± 0.719 | - | 35.625 ± 1.879 | - | 35.720 ± 1.188 | 51.525 ± 2.534 | 116.656 ± 6.858 | 52.480 ± 1.380 |
| cpu/complex | `div` | - | c64 | 1 | `8388608` | 94.640 ± 6.708 | - | 105.651 ± 7.733 | - | 84.944 ± 0.997 | 81.019 ± 3.696 | 117.757 ± 2.214 | 125.626 ± 3.340 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 33.467 ± 0.652 | - | 34.383 ± 0.208 | - | 26.703 ± 0.934 | 39.417 ± 0.567 | 100.940 ± 1.374 | 49.194 ± 2.145 |
| cpu/complex | `dot_general` | - | c64 | 1 | `640x640` | 37.697 ± 0.108 | - | 37.523 ± 0.150 | - | 40.114 ± 0.106 | 59.176 ± 0.174 | 43.039 ± 0.163 | - |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 19.949 ± 0.054 | - | 20.012 ± 0.113 | - | 25.507 ± 0.845 | 26.125 ± 0.343 | 21.274 ± 3.043 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 1 | `640x640` | 37.498 ± 0.142 | - | unsupported | - | 40.153 ± 0.102 | 59.557 ± 0.054 | 43.381 ± 4.089 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 20.122 ± 0.120 | - | unsupported | - | 26.058 ± 0.510 | 26.775 ± 1.071 | 21.456 ± 3.485 | - |
| cpu/complex | `eig` | - | c64 | 1 | `112x112` | 5.949 ± 0.043 | - | 5.990 ± 0.029 | - | 9.478 ± 0.009 | 9.781 ± 0.046 | 9.560 ± 0.044 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 8.137 ± 0.059 | - | 8.170 ± 0.234 | - | 11.771 ± 0.032 | 14.845 ± 0.241 | 14.689 ± 0.042 | - |
| cpu/complex | `exp` | - | c64 | 1 | `4194304` | 58.819 ± 0.528 | - | 59.025 ± 0.560 | - | 94.936 ± 2.914 | 82.739 ± 0.578 | 66.318 ± 9.141 | 62.546 ± 2.710 |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 25.600 ± 0.535 | - | 26.163 ± 0.082 | - | 37.001 ± 0.226 | 42.820 ± 0.458 | 63.640 ± 6.218 | 31.089 ± 1.706 |
| cpu/complex | `log` | - | c64 | 1 | `4194304` | 87.732 ± 0.101 | - | 87.687 ± 0.519 | - | 125.843 ± 1.880 | 138.384 ± 1.078 | 113.373 ± 4.356 | 118.670 ± 11.710 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 40.137 ± 0.608 | - | 40.085 ± 2.009 | - | 52.164 ± 0.278 | 59.695 ± 0.974 | 112.972 ± 3.794 | 55.482 ± 10.091 |
| cpu/complex | `mul` | - | c64 | 1 | `8388608` | 60.697 ± 3.410 | - | 60.641 ± 3.432 | - | 61.052 ± 1.491 | 63.927 ± 2.191 | 65.530 ± 0.666 | 69.921 ± 4.128 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 20.792 ± 0.470 | - | 20.619 ± 0.151 | - | 21.893 ± 0.485 | 33.213 ± 2.433 | 64.023 ± 0.484 | 31.193 ± 1.029 |
| cpu/complex | `norm_fro` | - | c64 | 1 | `2048x1536` | 1.204 ± 0.044 | - | 15.320 ± 0.026 | - | 18.177 ± 0.012 | 16.538 ± 0.148 | 3.467 ± 0.008 | - |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.982 ± 0.088 | - | 8.510 ± 0.034 | - | 9.506 ± 0.026 | 3.074 ± 0.424 | 3.466 ± 0.011 | - |
| cpu/complex | `qr` | - | c64 | 1 | `256x256` | 5.920 ± 0.016 | - | 5.900 ± 0.059 | - | 7.924 ± 0.073 | 6.680 ± 0.092 | 8.192 ± 0.240 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 3.629 ± 0.017 | - | 3.663 ± 0.029 | - | 4.906 ± 0.044 | 6.323 ± 0.075 | 5.865 ± 0.483 | - |
| cpu/complex | `solve` | - | c64 | 1 | `384x384,rhs=8` | 3.609 ± 0.019 | - | 3.566 ± 0.018 | - | 4.734 ± 0.023 | 4.684 ± 0.019 | 4.222 ± 0.015 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 2.576 ± 0.011 | - | 2.463 ± 0.012 | - | 2.917 ± 0.017 | 3.367 ± 0.062 | 2.981 ± 0.049 | - |
| cpu/complex | `svd` | - | c64 | 1 | `160x160` | 4.790 ± 0.012 | - | 4.803 ± 0.014 | - | 6.265 ± 0.061 | 4.406 ± 0.040 | 4.404 ± 0.088 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 4.946 ± 0.054 | - | 4.946 ± 0.054 | - | 5.150 ± 0.073 | 5.496 ± 0.079 | 5.568 ± 0.525 | - |
| cpu/complex | `tensordot` | - | c64 | 1 | `640x640` | 37.436 ± 0.076 | - | 37.449 ± 0.026 | - | 39.980 ± 0.145 | 59.137 ± 0.289 | 40.895 ± 0.136 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 20.067 ± 0.123 | - | 19.973 ± 0.055 | - | 25.564 ± 0.924 | 26.040 ± 0.452 | 20.305 ± 0.153 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 1 | `1024x1024` | 39.426 ± 0.165 | - | unsupported | - | 43.993 ± 1.063 | 44.567 ± 0.283 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 19.276 ± 0.031 | - | unsupported | - | 23.713 ± 0.342 | 27.175 ± 0.196 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 1 | `33554432` | 102.390 ± 4.980 | - | 99.888 ± 6.258 | - | 100.038 ± 1.954 | 99.945 ± 0.880 | 113.471 ± 4.350 | 152.228 ± 2.055 |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 36.267 ± 1.453 | - | 34.917 ± 1.044 | - | 35.513 ± 1.884 | 58.197 ± 1.489 | 124.751 ± 30.546 | 64.391 ± 3.060 |
| cpu/elementwise_reduction | `add` | - | f64 | 1 | `33554432` | 116.850 ± 6.069 | - | 116.672 ± 7.745 | - | 114.781 ± 4.413 | 122.224 ± 2.282 | 131.633 ± 11.396 | 172.585 ± 6.942 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 40.662 ± 1.536 | - | 40.013 ± 0.670 | - | 42.495 ± 2.715 | 62.381 ± 2.279 | 133.608 ± 2.933 | 70.082 ± 4.485 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 1 | `4194304` | 13.632 ± 0.193 | - | 35.620 ± 0.140 | - | 53.669 ± 1.011 | 42.565 ± 0.267 | 62.436 ± 7.756 | 67.376 ± 8.964 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 7.963 ± 0.184 | - | 15.119 ± 0.556 | - | 24.936 ± 0.883 | 22.469 ± 0.233 | 63.390 ± 8.643 | 27.448 ± 8.368 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 1 | `8388608` | 7.628 ± 0.095 | - | 8.150 ± 0.133 | - | 31.649 ± 1.112 | 32.804 ± 0.254 | 32.911 ± 9.353 | 45.213 ± 7.313 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 7.084 ± 0.225 | - | 7.028 ± 0.084 | - | 11.308 ± 0.261 | 19.451 ± 0.112 | 31.670 ± 8.759 | 16.144 ± 14.839 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 1 | `33554432` | 16.608 ± 0.271 | - | 16.688 ± 0.306 | - | 40.952 ± 0.687 | 42.033 ± 1.840 | 20.795 ± 0.817 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 15.707 ± 0.382 | - | 15.877 ± 0.575 | - | 19.277 ± 1.813 | 23.184 ± 1.268 | 19.226 ± 0.271 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 1 | `8388608` | 13.430 ± 0.018 | - | 13.584 ± 0.067 | - | 49.619 ± 0.496 | 91.695 ± 0.898 | 52.249 ± 7.703 | 57.337 ± 5.437 |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 5.897 ± 0.013 | - | 6.011 ± 0.005 | - | 18.997 ± 0.756 | 46.705 ± 0.285 | 51.778 ± 13.026 | 24.792 ± 14.072 |
| cpu/elementwise_reduction | `div` | - | f64 | 1 | `33554432` | 117.828 ± 2.696 | - | 116.249 ± 7.152 | - | 110.120 ± 4.966 | 119.894 ± 2.180 | 128.420 ± 1.101 | 170.839 ± 1.069 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 39.794 ± 0.272 | - | 38.937 ± 0.165 | - | 39.957 ± 0.347 | 65.594 ± 6.290 | 132.093 ± 4.524 | 70.750 ± 0.585 |
| cpu/elementwise_reduction | `exp` | - | f64 | 1 | `8388608` | 7.959 ± 0.055 | - | 8.089 ± 0.021 | - | 37.999 ± 0.808 | 31.733 ± 2.101 | 49.990 ± 12.019 | 53.952 ± 8.624 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 3.858 ± 0.017 | - | 4.006 ± 0.058 | - | 14.223 ± 0.543 | 16.538 ± 0.427 | 54.369 ± 12.147 | 21.814 ± 14.161 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 1 | `4194304` | 10.939 ± 0.019 | - | 10.845 ± 0.049 | - | 21.572 ± 0.764 | 19.129 ± 0.348 | 29.345 ± 7.458 | 32.044 ± 8.657 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 4.626 ± 0.018 | - | 4.644 ± 0.017 | - | 7.754 ± 0.068 | 9.968 ± 0.055 | 29.885 ± 8.290 | 13.895 ± 8.416 |
| cpu/elementwise_reduction | `log` | - | f64 | 1 | `8388608` | 13.783 ± 0.056 | - | 13.965 ± 0.079 | - | 41.484 ± 0.462 | 53.864 ± 0.984 | 61.592 ± 12.306 | 66.885 ± 13.968 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 6.886 ± 0.025 | - | 6.913 ± 1.526 | - | 15.991 ± 0.308 | 27.940 ± 1.000 | 60.829 ± 13.165 | 40.692 ± 19.211 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 1 | `4194304` | 6.788 ± 0.013 | - | 6.892 ± 0.032 | - | 19.161 ± 1.410 | 36.548 ± 0.985 | 34.514 ± 8.200 | 36.850 ± 8.434 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 3.394 ± 0.021 | - | 3.397 ± 0.008 | - | 7.135 ± 2.204 | 15.929 ± 0.227 | 39.112 ± 16.938 | 15.506 ± 9.478 |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 1 | `1024x64` | 0.210 ± 0.001 | 0.220 ± 0.032 | unsupported | - | unsupported | 0.396 ± 0.007 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.113 ± 0.002 | 0.116 ± 0.001 | unsupported | - | unsupported | 0.298 ± 0.006 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 1 | `1024x64` | 0.194 ± 0.002 | 0.194 ± 0.001 | unsupported | - | unsupported | 0.383 ± 0.011 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.110 ± 0.001 | 0.112 ± 0.002 | unsupported | - | unsupported | 0.324 ± 0.038 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 1 | `33554432` | 118.526 ± 5.898 | - | 117.283 ± 6.905 | - | 116.191 ± 0.528 | 112.221 ± 2.738 | 130.390 ± 3.870 | 176.450 ± 2.067 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 39.233 ± 0.238 | - | 38.485 ± 0.385 | - | 39.454 ± 0.565 | 59.745 ± 2.352 | 133.877 ± 24.930 | 73.540 ± 2.583 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 1 | `33554432` | 112.295 ± 6.424 | - | 117.643 ± 7.088 | - | 116.367 ± 0.952 | 111.864 ± 3.086 | 130.614 ± 10.207 | 175.945 ± 1.664 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 39.312 ± 0.552 | - | 38.315 ± 0.233 | - | 38.889 ± 2.691 | 58.474 ± 1.612 | 134.348 ± 4.176 | 71.241 ± 3.519 |
| cpu/elementwise_reduction | `mul` | - | f64 | 1 | `33554432` | 113.473 ± 3.928 | - | 116.117 ± 6.725 | - | 111.142 ± 6.214 | 120.708 ± 1.981 | 129.078 ± 1.244 | 173.335 ± 2.323 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 40.048 ± 0.106 | - | 39.867 ± 0.708 | - | 40.154 ± 0.137 | 61.779 ± 2.697 | 130.549 ± 1.524 | 73.042 ± 1.809 |
| cpu/elementwise_reduction | `neg` | - | f64 | 1 | `33554432` | 103.621 ± 7.816 | - | 103.534 ± 7.870 | - | 99.762 ± 2.619 | 102.302 ± 0.920 | 114.282 ± 5.462 | 153.955 ± 5.239 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 37.858 ± 1.770 | - | 36.116 ± 0.879 | - | 39.698 ± 21.424 | 57.164 ± 2.909 | 117.795 ± 8.260 | 67.268 ± 2.074 |
| cpu/elementwise_reduction | `pow` | - | f64 | 1 | `4194304` | 43.203 ± 0.185 | - | 44.725 ± 0.077 | - | 34.136 ± 0.973 | 58.561 ± 0.346 | 106.731 ± 0.439 | 96.431 ± 16.901 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 20.120 ± 0.028 | - | 20.945 ± 0.986 | - | 12.534 ± 0.172 | 29.771 ± 0.102 | 107.188 ± 8.344 | 37.247 ± 12.798 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 1 | `8192x4096` | 11.317 ± 0.067 | - | 11.236 ± 0.034 | - | 7.975 ± 0.521 | 37.854 ± 0.052 | 8.599 ± 0.111 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 7.449 ± 0.312 | - | 7.294 ± 0.475 | - | 7.870 ± 0.304 | 19.119 ± 0.029 | 7.804 ± 0.201 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.465 ± 0.016 | - | 1.473 ± 0.007 | - | 0.786 ± 0.080 | 3.438 ± 0.008 | 0.975 ± 0.041 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.716 ± 0.021 | - | 0.707 ± 0.027 | - | 0.518 ± 0.235 | 2.544 ± 0.754 | 0.901 ± 0.042 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.565 ± 0.055 | - | 1.536 ± 0.131 | - | 2.516 ± 0.029 | 2.098 ± 0.058 | 1.089 ± 0.143 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.015 ± 0.069 | - | 1.034 ± 0.052 | - | 1.713 ± 0.078 | 1.195 ± 0.044 | 1.062 ± 0.346 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 1 | `8192x4096` | 11.077 ± 0.055 | - | 11.104 ± 0.206 | - | 7.993 ± 0.288 | 37.857 ± 0.034 | 8.290 ± 0.157 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 7.305 ± 0.120 | - | 7.540 ± 0.166 | - | 8.173 ± 3.227 | 19.165 ± 0.058 | 7.576 ± 0.054 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.431 ± 0.010 | - | 1.434 ± 0.008 | - | 0.752 ± 0.045 | 3.426 ± 0.011 | 1.039 ± 0.052 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.692 ± 0.048 | - | 0.701 ± 0.016 | - | 0.365 ± 0.034 | 1.799 ± 0.050 | 1.140 ± 0.747 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.536 ± 0.058 | - | 1.564 ± 0.121 | - | 2.560 ± 0.074 | 2.097 ± 0.011 | 1.063 ± 0.033 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.001 ± 0.121 | - | 1.091 ± 0.047 | - | 1.674 ± 0.131 | 1.185 ± 0.010 | 0.919 ± 0.107 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 1 | `8192x4096` | 7.521 ± 0.068 | - | 7.516 ± 0.058 | - | 7.692 ± 0.119 | 27.639 ± 0.229 | 8.754 ± 1.968 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 7.561 ± 0.331 | - | 7.658 ± 0.220 | - | 8.106 ± 3.952 | 14.040 ± 0.134 | 7.575 ± 0.304 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.609 ± 0.032 | - | 0.617 ± 0.025 | - | 0.617 ± 0.022 | 1.057 ± 0.026 | 0.696 ± 0.043 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.340 ± 0.064 | - | 0.421 ± 0.035 | - | 0.607 ± 0.156 | 0.719 ± 0.083 | 0.652 ± 0.057 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.443 ± 0.090 | - | 1.438 ± 0.125 | - | 2.292 ± 0.105 | 1.551 ± 0.020 | 1.131 ± 0.525 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.733 ± 0.102 | - | 0.832 ± 0.098 | - | 1.071 ± 0.167 | 1.025 ± 0.115 | 0.878 ± 0.229 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 1 | `8192x4096` | 7.572 ± 0.152 | - | 7.558 ± 0.062 | - | 7.544 ± 0.084 | 27.608 ± 0.038 | 8.354 ± 0.419 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 7.654 ± 0.148 | - | 7.741 ± 0.158 | - | 8.041 ± 0.365 | 14.116 ± 0.038 | 7.347 ± 0.106 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.600 ± 0.053 | - | 0.638 ± 0.061 | - | 0.616 ± 0.031 | 1.063 ± 0.008 | 0.765 ± 0.172 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.413 ± 0.134 | - | 0.471 ± 0.136 | - | 0.363 ± 0.057 | 0.674 ± 0.102 | 0.586 ± 0.062 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.618 ± 0.011 | 0.601 ± 0.005 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.314 ± 0.030 | 0.290 ± 0.020 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.485 ± 0.033 | 1.462 ± 0.058 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.758 ± 0.018 | 0.738 ± 0.027 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.454 ± 0.062 | - | 1.468 ± 0.149 | - | 2.109 ± 0.047 | 1.586 ± 0.024 | 1.037 ± 0.242 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.780 ± 0.058 | - | 0.871 ± 0.146 | - | 1.282 ± 0.187 | 1.044 ± 0.164 | 0.811 ± 0.261 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 1 | `8388608` | 32.984 ± 0.152 | - | 31.094 ± 0.186 | - | 50.218 ± 1.015 | 57.074 ± 0.624 | 71.020 ± 18.474 | 64.386 ± 7.397 |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 14.478 ± 0.071 | - | 13.938 ± 0.100 | - | 17.843 ± 0.307 | 31.636 ± 0.520 | 54.899 ± 11.816 | 28.706 ± 9.073 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 1 | `33554432` | 110.315 ± 2.079 | - | 113.416 ± 7.474 | - | 117.975 ± 1.322 | 164.459 ± 9.620 | 224.469 ± 3.455 | 227.343 ± 5.734 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 36.772 ± 1.176 | - | 36.060 ± 0.169 | - | 38.432 ± 2.649 | 98.144 ± 3.366 | 222.099 ± 4.578 | 94.238 ± 2.164 |
| cpu/elementwise_reduction | `select` | - | f64 | 1 | `33554432` | 111.581 ± 5.952 | - | 116.641 ± 7.201 | - | 132.994 ± 4.588 | 136.224 ± 1.420 | 154.157 ± 24.622 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 43.161 ± 2.642 | - | 42.251 ± 2.264 | - | 44.541 ± 0.911 | 71.373 ± 3.081 | 133.859 ± 8.065 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 1 | `33554432` | 107.957 ± 4.368 | - | 103.303 ± 3.530 | - | 105.719 ± 1.134 | 106.658 ± 0.913 | 115.119 ± 2.205 | 154.986 ± 2.878 |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 36.688 ± 1.847 | - | 36.507 ± 0.380 | - | 37.414 ± 3.017 | 56.524 ± 3.381 | 122.002 ± 28.444 | 65.771 ± 1.651 |
| cpu/elementwise_reduction | `sin` | - | f64 | 1 | `8388608` | 10.800 ± 0.030 | - | 10.972 ± 0.033 | - | 51.183 ± 0.643 | 92.185 ± 0.784 | 52.631 ± 11.662 | 55.815 ± 5.110 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 5.000 ± 0.018 | - | 5.074 ± 0.016 | - | 19.251 ± 0.698 | 46.826 ± 0.089 | 58.348 ± 8.649 | 33.070 ± 11.104 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 1 | `33554432` | 106.454 ± 7.733 | - | 106.373 ± 8.690 | - | 151.073 ± 6.940 | 111.457 ± 4.119 | 175.055 ± 9.428 | 181.286 ± 12.645 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 35.873 ± 1.179 | - | 34.795 ± 2.542 | - | 55.072 ± 0.275 | 58.717 ± 4.549 | 182.401 ± 5.109 | 76.113 ± 3.337 |
| cpu/elementwise_reduction | `sub` | - | f64 | 1 | `33554432` | 110.976 ± 7.034 | - | 116.345 ± 6.505 | - | 114.746 ± 5.013 | 121.299 ± 5.237 | 131.411 ± 7.617 | 173.057 ± 0.413 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 40.117 ± 0.267 | - | 40.004 ± 0.179 | - | 41.093 ± 2.563 | 60.038 ± 4.502 | 134.264 ± 3.601 | 69.751 ± 3.140 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 1 | `8388608` | 27.114 ± 0.070 | - | 27.356 ± 0.046 | - | 68.213 ± 2.290 | 30.371 ± 1.383 | 60.327 ± 10.551 | 67.317 ± 11.723 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 11.858 ± 0.012 | - | 11.951 ± 0.045 | - | 24.325 ± 0.292 | 16.211 ± 0.730 | 61.577 ± 12.019 | 26.656 ± 15.426 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 1 | `33554432` | 115.621 ± 4.701 | 115.077 ± 9.804 | unsupported | - | 133.725 ± 2.190 | 140.616 ± 1.297 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 41.861 ± 2.017 | 43.384 ± 1.517 | unsupported | - | 44.478 ± 0.301 | 72.144 ± 1.850 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 1 | `1048576+1048576` | 0.754 ± 0.039 | - | 0.778 ± 0.092 | - | 0.658 ± 0.017 | 0.604 ± 0.034 | 6.686 ± 4.016 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.315 ± 0.047 | - | 0.405 ± 0.089 | - | 0.391 ± 0.046 | 0.753 ± 0.197 | 7.573 ± 4.680 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 1 | `4194304 -> 2097152` | 0.731 ± 0.130 | - | 0.733 ± 0.094 | - | 0.604 ± 0.024 | 0.713 ± 0.105 | 6.713 ± 3.760 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.490 ± 0.268 | - | 0.362 ± 0.115 | - | 0.353 ± 0.056 | 0.661 ± 0.181 | 3.970 ± 4.774 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 1 | `2097152` | 1.105 ± 0.099 | - | unsupported | - | 1.104 ± 0.161 | 0.896 ± 0.094 | 6.720 ± 3.774 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.678 ± 0.134 | - | unsupported | - | 0.778 ± 0.087 | 0.949 ± 0.129 | 5.953 ± 4.695 | - |
| cpu/indexing_layout | `gather` | - | f64 | 1 | `262144` | 0.270 ± 0.010 | - | 0.270 ± 0.012 | - | 0.673 ± 0.017 | 0.244 ± 0.012 | 1.041 ± 0.047 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.293 ± 0.012 | - | 0.293 ± 0.017 | - | 0.325 ± 0.018 | 0.247 ± 0.006 | 1.133 ± 0.412 | - |
| cpu/indexing_layout | `pad` | - | f64 | 1 | `2097152` | 0.732 ± 0.079 | - | 0.699 ± 0.088 | - | 0.976 ± 0.041 | 0.850 ± 0.018 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.428 ± 0.136 | - | 0.442 ± 0.212 | - | 0.508 ± 0.070 | 0.577 ± 0.073 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 1 | `2097152` | 0.769 ± 0.041 | - | 0.762 ± 0.080 | - | 0.773 ± 0.086 | 0.659 ± 0.042 | 1.183 ± 10.134 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.288 ± 0.102 | - | 0.339 ± 0.073 | - | 0.466 ± 0.101 | 0.605 ± 0.151 | 7.397 ± 7.686 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 1 | `262144` | 0.610 ± 0.016 | - | 0.622 ± 0.011 | - | 0.293 ± 0.015 | 0.288 ± 0.015 | 1.125 ± 0.109 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 0.842 ± 0.014 | - | 0.847 ± 0.016 | - | 0.458 ± 0.015 | 0.307 ± 0.015 | 1.152 ± 0.047 | - |
| cpu/indexing_layout | `slice` | - | f64 | 1 | `4194304 -> 2096128` | 1.362 ± 0.055 | - | 0.001 ± 0.000 | - | 1.321 ± 0.024 | 1.267 ± 0.069 | 8.478 ± 1.470 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.763 ± 0.075 | - | 0.002 ± 0.000 | - | 0.943 ± 0.198 | 1.029 ± 0.078 | 1.699 ± 0.087 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x2x2` | 0.066 ± 0.000 | - | 0.068 ± 0.000 | - | 0.058 ± 0.000 | 0.064 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x4x4` | 0.112 ± 0.000 | - | 0.117 ± 0.003 | - | 0.081 ± 0.001 | 0.114 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x8x8` | 0.216 ± 0.001 | - | 0.249 ± 0.008 | - | 0.231 ± 0.001 | 0.240 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x128x128` | 0.036 ± 0.000 | - | 0.037 ± 0.000 | - | 0.112 ± 0.001 | 0.102 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.001 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x128x128` | 0.282 ± 0.009 | - | 0.309 ± 0.012 | - | 0.940 ± 0.006 | 0.580 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x32x32` | 0.018 ± 0.000 | - | 0.015 ± 0.000 | - | 0.031 ± 0.000 | 0.043 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.067 ± 0.000 | - | 0.096 ± 0.002 | - | 0.070 ± 0.000 | 0.069 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.114 ± 0.000 | - | 0.153 ± 0.001 | - | 0.101 ± 0.013 | 0.116 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.088 ± 0.000 | - | 0.095 ± 0.002 | - | 0.247 ± 0.010 | 0.278 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.064 ± 0.001 | - | 0.068 ± 0.001 | - | 0.146 ± 0.002 | 0.094 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.001 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | - | 0.008 ± 0.000 | 0.009 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.162 ± 0.002 | - | 0.154 ± 0.002 | - | 1.126 ± 0.025 | 0.997 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | - | 0.046 ± 0.000 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.007 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x2x2` | 0.401 ± 0.021 | - | 0.396 ± 0.008 | - | 0.526 ± 0.013 | 0.634 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x4x4` | 1.625 ± 0.008 | - | 1.627 ± 0.003 | - | 1.705 ± 0.034 | 2.062 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x8x8` | 5.044 ± 0.063 | - | 5.057 ± 0.016 | - | 5.159 ± 0.013 | 7.127 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x128x128` | 1.695 ± 0.014 | - | 1.703 ± 0.019 | - | 2.680 ± 0.362 | 2.121 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x32x32` | 0.072 ± 0.006 | - | 0.074 ± 0.001 | - | 0.094 ± 0.002 | 0.116 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x8x8` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | - | 0.022 ± 0.001 | 0.045 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x8x8` | 0.021 ± 0.000 | - | 0.023 ± 0.000 | - | 0.026 ± 0.000 | 0.054 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x128x128` | 13.594 ± 0.053 | - | 13.565 ± 0.049 | - | 21.327 ± 1.188 | 18.543 ± 0.075 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x32x32` | 0.566 ± 0.018 | - | 0.572 ± 0.015 | - | 0.698 ± 0.016 | 0.768 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x4x4` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.019 ± 0.000 | 0.027 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x8x8` | 0.041 ± 0.000 | - | 0.043 ± 0.000 | - | 0.047 ± 0.001 | 0.079 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.189 ± 0.017 | - | 0.189 ± 0.010 | - | 0.800 ± 0.272 | 0.687 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.645 ± 0.008 | - | 0.656 ± 0.825 | - | 1.752 ± 0.004 | 2.090 ± 0.194 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 1.890 ± 0.003 | - | 1.902 ± 0.013 | - | 7.477 ± 0.010 | 5.036 ± 0.382 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 1.699 ± 0.008 | - | 1.709 ± 0.047 | - | 1.950 ± 0.029 | 2.866 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.074 ± 0.004 | - | 0.098 ± 0.001 | - | 0.138 ± 0.004 | 0.137 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | - | 0.011 ± 0.001 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | 0.024 ± 0.000 | - | 0.021 ± 0.001 | 0.050 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.013 ± 0.000 | - | 0.012 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.022 ± 0.000 | - | 0.031 ± 0.002 | - | 0.026 ± 0.000 | 0.059 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 5.805 ± 0.018 | - | 5.782 ± 0.048 | - | 15.493 ± 0.081 | 23.379 ± 5.129 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.003 | - | 0.014 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.229 ± 0.009 | - | 0.234 ± 0.011 | - | 1.055 ± 0.006 | 1.995 ± 1.167 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.015 ± 0.003 | - | 0.022 ± 0.001 | - | 0.019 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.042 ± 0.001 | - | 0.058 ± 0.002 | - | 0.047 ± 0.000 | 0.087 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x2x2` | 0.364 ± 0.027 | - | 0.365 ± 0.010 | - | 0.330 ± 0.008 | 0.291 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x4x4` | 1.445 ± 0.008 | - | 1.447 ± 0.008 | - | 1.486 ± 0.005 | 1.469 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x8x8` | 4.510 ± 0.014 | - | 4.511 ± 0.009 | - | 4.365 ± 0.003 | 5.061 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x128x128` | 1.209 ± 0.007 | - | 1.243 ± 0.016 | - | 1.086 ± 0.122 | 1.176 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x32x32` | 0.068 ± 0.001 | - | 0.069 ± 0.001 | - | 0.066 ± 0.002 | 0.112 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.019 ± 0.001 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x8x8` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.023 ± 0.000 | 0.031 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x128x128` | 9.466 ± 0.105 | - | 9.561 ± 0.132 | - | 8.478 ± 0.024 | 8.874 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x32x32` | 0.531 ± 0.010 | - | 0.523 ± 0.009 | - | 0.484 ± 0.011 | 0.603 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.017 ± 0.000 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x8x8` | 0.037 ± 0.000 | - | 0.039 ± 0.000 | - | 0.040 ± 0.001 | 0.076 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.360 ± 0.010 | - | 0.574 ± 0.011 | - | 0.548 ± 0.011 | 0.298 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 0.584 ± 0.012 | - | 0.593 ± 0.011 | - | 1.475 ± 0.010 | 1.339 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 1.675 ± 0.009 | - | 1.684 ± 0.011 | - | 6.273 ± 0.017 | 2.742 ± 0.543 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 1.207 ± 0.009 | - | 1.256 ± 0.331 | - | 1.010 ± 0.011 | 1.333 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.001 | - | 0.008 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.071 ± 0.017 | - | 0.089 ± 0.002 | - | 0.097 ± 0.001 | 0.101 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.001 | - | 0.011 ± 0.000 | - | 0.010 ± 0.001 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.010 ± 0.004 | - | 0.011 ± 0.000 | - | 0.014 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.016 ± 0.004 | - | 0.022 ± 0.000 | - | 0.018 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.012 ± 0.005 | - | 0.012 ± 0.000 | - | 0.016 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.020 ± 0.000 | - | 0.027 ± 0.002 | - | 0.022 ± 0.000 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 3.879 ± 0.035 | - | 3.820 ± 0.009 | - | 7.988 ± 0.100 | 10.621 ± 2.446 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.203 ± 0.004 | - | 0.204 ± 0.008 | - | 0.722 ± 0.022 | 0.337 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.013 ± 0.000 | - | 0.020 ± 0.000 | - | 0.024 ± 0.002 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.038 ± 0.000 | - | 0.051 ± 0.002 | - | 0.040 ± 0.000 | 0.068 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x2x2` | 0.308 ± 0.009 | - | 0.310 ± 0.007 | - | 0.168 ± 0.004 | 0.290 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x4x4` | 1.038 ± 0.005 | - | 1.038 ± 0.002 | - | 0.723 ± 0.011 | 1.446 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x8x8` | 2.942 ± 0.004 | - | 2.960 ± 0.006 | - | 2.274 ± 0.006 | 4.971 ± 0.317 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x128x128` | 0.484 ± 0.007 | - | 0.483 ± 0.008 | - | 0.451 ± 0.007 | 1.117 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.001 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x32x32` | 0.036 ± 0.001 | - | 0.037 ± 0.001 | - | 0.031 ± 0.000 | 0.092 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.014 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x8x8` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.016 ± 0.000 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x128x128` | 3.859 ± 0.003 | - | 3.874 ± 0.073 | - | 3.591 ± 0.669 | 9.958 ± 2.744 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x32x32` | 0.269 ± 0.008 | - | 0.270 ± 0.009 | - | 0.195 ± 0.009 | 0.577 ± 0.058 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.012 ± 0.001 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x8x8` | 0.024 ± 0.000 | - | 0.025 ± 0.000 | - | 0.024 ± 0.000 | 0.062 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.394 ± 0.096 | - | 0.470 ± 0.007 | - | 0.283 ± 0.008 | 0.294 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 0.389 ± 0.012 | - | 0.399 ± 1.179 | - | 0.722 ± 0.009 | 1.340 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 1.017 ± 0.004 | - | 1.022 ± 0.005 | - | 2.779 ± 0.010 | 4.035 ± 1.150 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.492 ± 0.016 | - | 0.601 ± 0.007 | - | 0.592 ± 0.012 | 1.317 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.038 ± 0.001 | - | 0.045 ± 0.002 | - | 0.040 ± 0.001 | 0.095 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.014 ± 0.004 | - | 0.014 ± 0.000 | - | 0.014 ± 0.001 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.003 | - | 0.012 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.013 ± 0.004 | - | 0.018 ± 0.002 | - | 0.016 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.359 ± 0.008 | - | 1.357 ± 0.010 | - | 4.580 ± 0.015 | 11.521 ± 1.998 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.100 ± 0.001 | - | 0.103 ± 0.002 | - | 0.249 ± 0.010 | 0.333 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.010 ± 0.005 | - | 0.014 ± 0.000 | - | 0.016 ± 0.002 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.025 ± 0.000 | - | 0.033 ± 0.002 | - | 0.024 ± 0.000 | 0.065 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x2x2` | 0.108 ± 0.001 | - | 0.107 ± 0.000 | - | 0.147 ± 0.024 | 0.090 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x4x4` | 0.196 ± 0.004 | - | 0.198 ± 0.009 | - | 0.202 ± 0.001 | 0.175 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x8x8` | 0.609 ± 0.011 | - | 0.612 ± 0.009 | - | 0.422 ± 0.022 | 0.470 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x128x128` | 0.101 ± 0.001 | - | 0.105 ± 0.002 | - | 0.136 ± 0.046 | 0.176 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.006 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x32x32` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.015 ± 0.000 | 0.044 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x64x24` | 0.009 ± 0.000 | - | 0.011 ± 0.006 | - | 0.017 ± 0.003 | 0.048 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.003 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.037 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.002 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.038 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x128x128` | 0.774 ± 0.004 | - | 0.781 ± 0.002 | - | 1.412 ± 0.118 | 1.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x32x32` | 0.050 ± 0.000 | - | 0.051 ± 0.003 | - | 0.061 ± 0.001 | 0.096 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.034 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.041 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.106 ± 0.000 | - | 0.184 ± 0.004 | - | 0.123 ± 0.001 | 0.096 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.202 ± 0.001 | - | 0.330 ± 0.010 | - | 0.165 ± 0.002 | 0.173 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.260 ± 0.013 | - | 0.263 ± 0.007 | - | 0.282 ± 0.012 | 0.484 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.158 ± 0.012 | - | 0.160 ± 0.006 | - | 0.169 ± 0.003 | 0.144 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.015 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.010 ± 0.000 | - | 0.015 ± 0.000 | - | 0.024 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.015 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.011 ± 0.002 | - | 0.016 ± 0.001 | - | 0.027 ± 0.001 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.015 ± 0.003 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.001 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.019 ± 0.002 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.017 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.003 | - | 0.018 ± 0.000 | 0.015 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.390 ± 0.017 | - | 0.399 ± 0.027 | - | 0.492 ± 0.018 | 0.939 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.018 ± 0.001 | 0.016 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.035 ± 0.001 | - | 0.036 ± 0.001 | - | 0.053 ± 0.001 | 0.103 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.001 | - | 0.019 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | - | 0.021 ± 0.000 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x2x2` | 0.212 ± 0.009 | - | 0.215 ± 0.014 | - | 0.169 ± 0.001 | 0.228 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x4x4` | 0.500 ± 0.011 | - | 0.495 ± 0.012 | - | 0.414 ± 0.008 | 0.639 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x8x8` | 1.403 ± 0.012 | - | 1.406 ± 0.017 | - | 1.043 ± 0.003 | 1.708 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x128x128` | 0.284 ± 0.013 | - | 0.298 ± 0.015 | - | 0.462 ± 0.017 | 0.510 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x32x32` | 0.022 ± 0.001 | - | 0.022 ± 0.001 | - | 0.019 ± 0.000 | 0.052 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x64x24` | 0.017 ± 0.000 | - | 0.018 ± 0.001 | - | 0.022 ± 0.000 | 0.040 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.007 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x4x4` | 0.005 ± 0.003 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.008 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x128x128` | 2.249 ± 0.010 | - | 2.267 ± 0.036 | - | 3.475 ± 0.827 | 3.788 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x32x32` | 0.146 ± 0.009 | - | 0.145 ± 0.018 | - | 0.128 ± 0.006 | 0.169 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x8x8` | 0.013 ± 0.001 | - | 0.015 ± 0.001 | - | 0.012 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.212 ± 0.016 | - | 0.314 ± 0.009 | - | 0.247 ± 0.009 | 0.219 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.202 ± 0.014 | - | 0.204 ± 0.013 | - | 0.588 ± 0.012 | 0.634 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.528 ± 0.012 | - | 0.522 ± 0.012 | - | 1.560 ± 0.012 | 0.998 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.286 ± 0.015 | - | 0.378 ± 0.010 | - | 0.420 ± 0.014 | 0.982 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.023 ± 0.002 | - | 0.029 ± 0.001 | - | 0.032 ± 0.000 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.002 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.018 ± 0.000 | - | 0.025 ± 0.002 | - | 0.035 ± 0.000 | 0.043 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.001 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.001 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 1.070 ± 0.003 | - | 1.076 ± 0.017 | - | 3.457 ± 0.339 | 8.989 ± 1.982 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.067 ± 0.003 | - | 0.069 ± 0.002 | - | 0.214 ± 0.010 | 0.146 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.014 ± 0.000 | - | 0.019 ± 0.002 | - | 0.019 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.140 ± 0.004 | - | 0.110 ± 0.001 | - | 0.075 ± 0.001 | 0.183 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.218 ± 0.008 | - | 0.191 ± 0.006 | - | 0.117 ± 0.001 | 0.268 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.669 ± 0.012 | - | 0.641 ± 0.017 | - | 0.335 ± 0.011 | 0.590 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x128x128,rhs=1` | 0.077 ± 0.003 | - | 0.076 ± 0.003 | - | 0.112 ± 0.002 | 0.133 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.001 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x32x32,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.018 ± 0.001 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.012 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x128x128,rhs=1` | 0.576 ± 0.012 | - | 0.575 ± 0.010 | - | 0.822 ± 0.005 | 0.833 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x32x32,rhs=1` | 0.043 ± 0.005 | - | 0.044 ± 0.000 | - | 0.056 ± 0.001 | 0.079 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x8x8,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.015 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.139 ± 0.001 | - | 0.191 ± 0.011 | - | 0.099 ± 0.001 | 0.182 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.105 ± 0.000 | - | 0.113 ± 0.038 | - | 0.134 ± 0.014 | 0.268 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.251 ± 0.013 | - | 0.275 ± 0.015 | - | 0.299 ± 0.011 | 0.642 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.109 ± 0.004 | - | 0.100 ± 0.002 | - | 0.148 ± 0.005 | 0.124 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.001 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | - | 0.026 ± 0.001 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.002 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | - | 0.019 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.002 | - | 0.006 ± 0.000 | - | 0.017 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.019 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.277 ± 0.009 | - | 0.285 ± 0.014 | - | 0.444 ± 0.017 | 0.592 ± 0.054 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.019 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.029 ± 0.001 | - | 0.032 ± 0.001 | - | 0.048 ± 0.003 | 0.119 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.001 | - | 0.019 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | - | 0.022 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x2x2` | 0.922 ± 0.006 | - | 0.925 ± 0.005 | - | 1.196 ± 0.010 | 1.599 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x4x4` | 2.975 ± 0.009 | - | 2.968 ± 0.001 | - | 4.020 ± 0.085 | 4.161 ± 0.053 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x8x8` | 9.202 ± 0.012 | - | 9.192 ± 0.028 | - | 11.956 ± 1.194 | 11.861 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x128x128` | 3.114 ± 0.015 | - | 3.122 ± 0.027 | - | 4.663 ± 0.139 | 3.446 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x32x32` | 0.137 ± 0.002 | - | 0.135 ± 0.002 | - | 0.183 ± 0.012 | 0.198 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x64x24` | 0.105 ± 0.001 | - | 0.106 ± 0.002 | - | 0.161 ± 0.010 | 0.189 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.021 ± 0.002 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.019 ± 0.014 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x8x8` | 0.029 ± 0.000 | - | 0.030 ± 0.000 | - | 0.044 ± 0.001 | 0.049 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x4x4` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.022 ± 0.001 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x8x8` | 0.038 ± 0.001 | - | 0.039 ± 0.000 | - | 0.056 ± 0.001 | 0.061 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x128x128` | 25.164 ± 0.138 | - | 25.166 ± 0.148 | - | 37.538 ± 1.094 | 27.375 ± 0.181 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x2x2` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.016 ± 0.000 | 0.025 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x32x32` | 1.055 ± 0.003 | - | 1.031 ± 0.008 | - | 1.334 ± 0.007 | 1.244 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x4x4` | 0.025 ± 0.000 | - | 0.027 ± 0.001 | - | 0.040 ± 0.001 | 0.044 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x8x8` | 0.073 ± 0.001 | - | 0.074 ± 0.001 | - | 0.111 ± 0.002 | 0.137 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 0.425 ± 0.016 | - | 0.423 ± 0.012 | - | 1.149 ± 0.060 | 1.586 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 1.097 ± 0.004 | - | 1.102 ± 0.008 | - | 3.940 ± 0.017 | 1.991 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 3.137 ± 0.007 | - | 3.139 ± 0.055 | - | 14.572 ± 0.114 | 6.071 ± 0.080 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 3.150 ± 0.010 | - | 3.156 ± 0.014 | - | 4.073 ± 0.006 | 4.556 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.136 ± 0.007 | - | 0.190 ± 0.003 | - | 0.271 ± 0.008 | 0.166 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.107 ± 0.003 | - | 0.145 ± 0.002 | - | 0.238 ± 0.013 | 0.182 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.012 ± 0.000 | - | 0.016 ± 0.000 | - | 0.020 ± 0.001 | 0.025 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.014 ± 0.001 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.011 ± 0.000 | - | 0.017 ± 0.001 | - | 0.018 ± 0.000 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.029 ± 0.000 | - | 0.038 ± 0.002 | - | 0.044 ± 0.001 | 0.047 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.006 ± 0.001 | - | 0.010 ± 0.000 | - | 0.015 ± 0.000 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.014 ± 0.000 | - | 0.020 ± 0.000 | - | 0.022 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.039 ± 0.000 | - | 0.051 ± 0.002 | - | 0.056 ± 0.000 | 0.060 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 11.887 ± 0.102 | - | 11.929 ± 0.652 | - | 31.897 ± 0.327 | 50.428 ± 29.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.010 ± 0.000 | - | 0.016 ± 0.000 | - | 0.022 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.437 ± 0.013 | - | 0.440 ± 0.021 | - | 2.012 ± 0.011 | 0.664 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.026 ± 0.000 | - | 0.036 ± 0.002 | - | 0.039 ± 0.003 | 0.044 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.073 ± 0.001 | - | 0.094 ± 0.002 | - | 0.102 ± 0.001 | 0.110 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x2x2` | 0.727 ± 0.007 | - | 0.731 ± 0.004 | - | 0.851 ± 0.007 | 0.989 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x4x4` | 2.403 ± 0.006 | - | 2.403 ± 0.017 | - | 3.371 ± 0.010 | 3.185 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x8x8` | 7.556 ± 0.020 | - | 7.604 ± 0.022 | - | 10.511 ± 0.104 | 9.949 ± 0.098 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x128x128` | 1.759 ± 0.013 | - | 1.798 ± 0.013 | - | 1.988 ± 0.006 | 1.843 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x32x32` | 0.111 ± 0.002 | - | 0.112 ± 0.002 | - | 0.124 ± 0.006 | 0.136 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.001 | 0.018 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x64x24` | 0.076 ± 0.002 | - | 0.077 ± 0.002 | - | 0.098 ± 0.003 | 0.121 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x8x8` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.019 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.018 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x8x8` | 0.024 ± 0.000 | - | 0.025 ± 0.000 | - | 0.036 ± 0.001 | 0.040 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.020 ± 0.001 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x8x8` | 0.031 ± 0.010 | - | 0.037 ± 0.004 | - | 0.046 ± 0.000 | 0.051 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x128x128` | 14.047 ± 0.041 | - | 14.339 ± 0.082 | - | 15.709 ± 0.943 | 14.521 ± 0.059 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x2x2` | 0.008 ± 0.000 | - | 0.009 ± 0.001 | - | 0.013 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x32x32` | 0.847 ± 0.008 | - | 0.842 ± 0.010 | - | 0.921 ± 0.008 | 0.906 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x4x4` | 0.021 ± 0.000 | - | 0.023 ± 0.000 | - | 0.033 ± 0.001 | 0.037 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x8x8` | 0.061 ± 0.000 | - | 0.063 ± 0.000 | - | 0.089 ± 0.000 | 0.102 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.756 ± 0.009 | - | 1.128 ± 0.348 | - | 0.807 ± 0.374 | 0.958 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 0.889 ± 0.004 | - | 0.892 ± 0.002 | - | 3.340 ± 0.063 | 1.556 ± 0.265 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 2.560 ± 0.087 | - | 2.561 ± 0.022 | - | 13.026 ± 0.061 | 4.915 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 1.794 ± 0.053 | - | 1.807 ± 0.048 | - | 2.426 ± 0.026 | 2.545 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.111 ± 0.005 | - | 0.148 ± 0.002 | - | 0.190 ± 0.014 | 0.148 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.078 ± 0.003 | - | 0.102 ± 0.002 | - | 0.148 ± 0.006 | 0.129 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.010 ± 0.000 | - | 0.014 ± 0.000 | - | 0.018 ± 0.002 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.008 ± 0.000 | - | 0.008 ± 0.000 | - | 0.013 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.010 ± 0.000 | - | 0.015 ± 0.000 | - | 0.016 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.025 ± 0.001 | - | 0.032 ± 0.002 | - | 0.036 ± 0.001 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.013 ± 0.000 | - | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.032 ± 0.000 | - | 0.041 ± 0.002 | - | 0.046 ± 0.001 | 0.049 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 6.275 ± 0.015 | - | 6.652 ± 1.904 | - | 18.588 ± 0.322 | 20.891 ± 3.473 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.009 ± 0.006 | - | 0.014 ± 0.000 | - | 0.018 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.327 ± 0.013 | - | 0.332 ± 0.010 | - | 1.417 ± 0.007 | 0.447 ± 0.102 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.022 ± 0.000 | - | 0.031 ± 0.002 | - | 0.033 ± 0.002 | 0.065 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.062 ± 0.001 | - | 0.079 ± 0.002 | - | 0.086 ± 0.002 | 0.105 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x2x2` | 0.409 ± 0.027 | - | unsupported | - | 0.261 ± 0.009 | 0.560 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x4x4` | 1.580 ± 0.006 | - | unsupported | - | 1.439 ± 0.488 | 2.048 ± 0.073 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x8x8` | 4.386 ± 0.045 | - | unsupported | - | 3.898 ± 0.010 | 5.309 ± 0.071 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x128x128` | 0.934 ± 0.006 | - | unsupported | - | 0.923 ± 0.006 | 0.914 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x32x32` | 0.046 ± 0.002 | - | unsupported | - | 0.048 ± 0.002 | 0.055 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x64x24` | 0.034 ± 0.001 | - | unsupported | - | 0.054 ± 0.048 | 0.049 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | unsupported | - | 0.010 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.007 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x8x8` | 0.014 ± 0.000 | - | unsupported | - | 0.018 ± 0.001 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.009 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x8x8` | 0.018 ± 0.000 | - | unsupported | - | 0.022 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x128x128` | 7.434 ± 0.023 | - | unsupported | - | 7.316 ± 0.132 | 7.258 ± 0.098 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x32x32` | 0.345 ± 0.008 | - | unsupported | - | 0.329 ± 0.012 | 0.377 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x4x4` | 0.013 ± 0.000 | - | unsupported | - | 0.017 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x8x8` | 0.035 ± 0.000 | - | unsupported | - | 0.037 ± 0.002 | 0.048 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.425 ± 0.008 | - | unsupported | - | 0.404 ± 0.004 | 0.544 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 0.568 ± 0.010 | - | unsupported | - | 1.410 ± 0.016 | 1.021 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.532 ± 0.006 | - | unsupported | - | 5.650 ± 0.067 | 2.686 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 1.173 ± 0.198 | - | unsupported | - | 1.194 ± 0.013 | 1.397 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.008 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.061 ± 0.003 | - | unsupported | - | 0.067 ± 0.004 | 0.054 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.044 ± 0.004 | - | unsupported | - | 0.056 ± 0.002 | 0.059 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | - | 0.014 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | unsupported | - | 0.018 ± 0.001 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | unsupported | - | 0.016 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.025 ± 0.000 | - | unsupported | - | 0.022 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 2.875 ± 0.015 | - | unsupported | - | 9.380 ± 0.126 | 11.195 ± 0.103 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.134 ± 0.002 | - | unsupported | - | 0.332 ± 0.021 | 0.236 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.014 ± 0.000 | - | unsupported | - | 0.025 ± 0.001 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.048 ± 0.002 | - | unsupported | - | 0.037 ± 0.000 | 0.048 ± 0.001 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x16x16,rhs=1` | 1.185 ± 0.012 | - | unsupported | - | 0.792 ± 0.012 | 2.749 ± 0.088 | 2.071 ± 0.125 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.084 ± 0.001 | - | unsupported | - | 0.046 ± 0.001 | 0.090 ± 0.005 | 0.108 ± 0.007 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.149 ± 0.001 | - | unsupported | - | 0.070 ± 0.001 | 0.148 ± 0.007 | 0.174 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.466 ± 0.024 | - | unsupported | - | 0.201 ± 0.010 | 0.385 ± 0.023 | 0.404 ± 0.274 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.490 ± 0.009 | - | unsupported | - | 0.388 ± 0.015 | 0.817 ± 0.010 | 2.068 ± 0.905 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.142 ± 0.001 | - | unsupported | - | 0.048 ± 0.003 | 0.082 ± 0.003 | 0.079 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.241 ± 0.001 | - | unsupported | - | 0.058 ± 0.001 | 0.127 ± 0.004 | 0.139 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.203 ± 0.100 | - | unsupported | - | 0.124 ± 0.001 | 0.411 ± 0.015 | 0.579 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.553 ± 0.011 | - | unsupported | - | 0.313 ± 0.138 | 0.636 ± 0.009 | 0.291 ± 0.011 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.042 ± 0.000 | - | unsupported | - | 0.033 ± 0.001 | 0.132 ± 0.005 | 0.054 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.051 ± 0.001 | - | unsupported | - | 0.050 ± 0.000 | 0.161 ± 0.004 | 0.083 ± 0.034 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.172 ± 0.003 | - | unsupported | - | 0.195 ± 0.020 | 0.285 ± 0.032 | 0.144 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.278 ± 0.011 | - | unsupported | - | 0.429 ± 0.009 | 0.757 ± 0.081 | 0.287 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.073 ± 0.001 | - | unsupported | - | 0.055 ± 0.002 | 0.137 ± 0.005 | 0.053 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.090 ± 0.001 | - | unsupported | - | 0.076 ± 0.002 | 0.158 ± 0.004 | 0.082 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.113 ± 0.001 | - | unsupported | - | 0.181 ± 0.010 | 0.274 ± 0.017 | 0.143 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.297 ± 0.009 | - | 0.295 ± 0.007 | - | 0.162 ± 0.008 | 0.293 ± 0.004 | 0.163 ± 0.004 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.030 ± 0.000 | - | 0.033 ± 0.000 | - | 0.056 ± 0.002 | 0.056 ± 0.001 | 0.042 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.036 ± 0.000 | - | 0.038 ± 0.000 | - | 0.068 ± 0.002 | 0.070 ± 0.013 | 0.061 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.109 ± 0.001 | - | 0.107 ± 0.001 | - | 0.096 ± 0.002 | 0.124 ± 0.004 | 0.094 ± 0.005 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.122 ± 0.001 | - | 0.118 ± 0.001 | - | 0.209 ± 0.011 | 0.379 ± 0.070 | 0.164 ± 0.008 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.055 ± 0.002 | - | 0.056 ± 0.002 | - | 0.096 ± 0.002 | 0.059 ± 0.004 | 0.042 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.038 ± 0.000 | - | 0.067 ± 0.002 | - | 0.111 ± 0.003 | 0.072 ± 0.002 | 0.061 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.054 ± 0.001 | - | 0.057 ± 0.000 | - | 0.142 ± 0.002 | 0.151 ± 0.018 | 0.097 ± 0.001 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 1 | `1536x1536` | 28.131 ± 0.131 | - | 29.112 ± 0.177 | - | 54.006 ± 1.535 | 61.027 ± 0.498 | 48.920 ± 6.018 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 15.616 ± 0.123 | - | 15.702 ± 0.197 | - | 19.992 ± 0.257 | 37.936 ± 3.856 | 38.895 ± 8.643 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 1 | `1024x1024` | 18.164 ± 0.234 | - | 16.443 ± 0.154 | - | 22.530 ± 0.132 | 20.303 ± 0.303 | 19.142 ± 3.033 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 13.295 ± 0.861 | - | 8.960 ± 0.461 | - | 9.835 ± 0.161 | 12.588 ± 1.143 | 10.674 ± 0.491 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 1 | `160x160` | 5.872 ± 0.025 | - | 5.903 ± 0.055 | - | 6.521 ± 0.036 | 6.128 ± 0.045 | 6.222 ± 0.121 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 8.227 ± 0.036 | - | 8.212 ± 0.040 | - | 9.440 ± 0.077 | 9.196 ± 0.052 | 8.568 ± 0.101 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 1 | `192x192` | 7.258 ± 0.071 | - | 7.180 ± 0.012 | - | 7.224 ± 0.056 | 7.311 ± 0.017 | 7.194 ± 0.056 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 10.775 ± 1.313 | - | 10.626 ± 0.055 | - | 9.892 ± 0.026 | 11.000 ± 0.018 | 10.389 ± 0.078 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 1 | `512x512` | 12.495 ± 0.068 | - | 12.637 ± 0.048 | - | 15.653 ± 1.212 | 32.114 ± 0.136 | 11.482 ± 0.641 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 9.921 ± 0.074 | - | 9.808 ± 0.028 | - | 12.815 ± 0.035 | 26.840 ± 3.314 | 9.165 ± 0.111 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `256x128` | 0.250 ± 0.007 | 0.248 ± 0.003 | unsupported | - | 0.492 ± 0.005 | 0.608 ± 0.013 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `768x384` | 4.579 ± 0.010 | 4.594 ± 0.097 | unsupported | - | 7.058 ± 0.019 | 7.828 ± 0.282 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.276 ± 0.003 | 0.277 ± 0.004 | unsupported | - | 0.414 ± 0.004 | 1.408 ± 0.029 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 3.279 ± 0.091 | 3.278 ± 0.712 | unsupported | - | 4.694 ± 0.102 | 9.105 ± 0.154 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 1 | `768x768` | 26.271 ± 0.220 | - | 26.387 ± 0.131 | - | 36.853 ± 1.459 | 35.841 ± 0.560 | 24.367 ± 0.389 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 14.878 ± 0.269 | - | 14.378 ± 0.142 | - | 19.037 ± 0.140 | 20.294 ± 0.208 | 14.221 ± 0.060 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 1 | `768x384,rhs=16` | - | 13.011 ± 0.047 | 12.921 ± 0.050 | - | 7.334 ± 0.206 | 45.340 ± 0.198 | 6.193 ± 0.087 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 8.404 ± 0.051 | 8.229 ± 0.027 | - | 5.329 ± 0.322 | 45.029 ± 1.220 | 4.645 ± 0.031 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 1 | `1024x1024` | 18.251 ± 0.213 | - | 18.037 ± 0.275 | - | 27.370 ± 0.727 | 27.788 ± 0.456 | 30.318 ± 7.832 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 13.182 ± 0.037 | - | 13.091 ± 0.305 | - | 14.317 ± 0.431 | 20.256 ± 1.322 | 16.862 ± 3.921 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 1 | `2048x2048` | 0.741 ± 0.059 | - | 0.673 ± 0.036 | - | 0.948 ± 0.016 | 18.016 ± 0.715 | 2.313 ± 0.018 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.440 ± 0.124 | - | 0.385 ± 0.173 | - | 0.959 ± 0.043 | 12.359 ± 0.247 | 2.301 ± 0.009 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 1 | `512x256` | 12.715 ± 0.265 | - | 12.717 ± 0.174 | - | 17.452 ± 0.150 | 16.225 ± 0.047 | 16.627 ± 1.485 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 14.051 ± 0.164 | - | 13.737 ± 0.070 | - | 14.262 ± 0.091 | 18.201 ± 0.175 | 17.018 ± 1.119 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 1 | `512x256` | 12.734 ± 0.116 | - | 12.682 ± 0.270 | - | 17.639 ± 0.483 | 16.289 ± 0.138 | 15.996 ± 0.415 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 14.083 ± 0.181 | - | 13.879 ± 0.144 | - | 14.248 ± 0.185 | 18.073 ± 0.238 | 16.795 ± 0.314 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `256x128` | 0.798 ± 0.018 | 0.791 ± 0.006 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `768x384` | 16.644 ± 0.184 | 17.197 ± 0.282 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.839 ± 0.037 | 0.832 ± 0.004 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 11.653 ± 0.373 | 11.371 ± 0.659 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `256x128` | 0.788 ± 0.019 | 0.789 ± 0.011 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `768x384` | 17.618 ± 0.177 | 18.271 ± 0.184 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.830 ± 0.011 | 0.821 ± 0.010 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 11.195 ± 0.119 | 10.800 ± 0.930 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 1 | `1024x1024` | 18.422 ± 0.317 | - | 15.891 ± 0.202 | - | 22.544 ± 0.402 | 20.978 ± 0.268 | 19.029 ± 0.367 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 13.232 ± 0.047 | - | 8.931 ± 0.100 | - | 9.885 ± 0.053 | 12.534 ± 0.343 | 10.710 ± 0.464 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 1 | `768x384` | - | 42.348 ± 0.264 | 42.346 ± 0.174 | - | 51.830 ± 1.058 | 50.144 ± 0.282 | 49.125 ± 7.726 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 25.963 ± 0.181 | 25.942 ± 0.703 | - | 32.963 ± 0.200 | 44.454 ± 1.026 | 42.674 ± 9.276 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 1 | `4096x4096,rhs=64` | 26.557 ± 0.862 | - | 27.433 ± 0.248 | - | 25.666 ± 0.587 | 128.182 ± 6.224 | 26.784 ± 0.825 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 14.636 ± 0.135 | - | 14.495 ± 0.135 | - | 21.189 ± 1.039 | 122.273 ± 10.636 | 18.108 ± 0.119 | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `1024x64` | 0.078 ± 0.000 | 0.078 ± 0.000 | 0.079 ± 0.000 | 1 | 0.086 ± 0.000 | 0.029 ± 0.010 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `4096x256` | 1.240 ± 0.003 | 1.275 ± 0.001 | 1.250 ± 0.004 | 1 | 1.364 ± 0.011 | 1.356 ± 0.361 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.048 ± 0.001 | 0.048 ± 0.000 | 0.049 ± 0.000 | 1 | 0.065 ± 0.001 | 0.020 ± 0.005 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.573 ± 0.004 | 0.579 ± 0.003 | 0.582 ± 0.001 | 1 | 0.853 ± 0.005 | 0.696 ± 0.283 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `1024x64` | 0.037 ± 0.000 | 0.038 ± 0.000 | 0.038 ± 0.000 | 1 | 0.092 ± 0.000 | 0.185 ± 0.009 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `4096x256` | 0.590 ± 0.004 | 0.625 ± 0.003 | 0.637 ± 0.005 | 1 | 1.292 ± 0.010 | 2.029 ± 0.055 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.028 ± 0.000 | 0.028 ± 0.000 | 0.030 ± 0.000 | 1 | 0.074 ± 0.011 | 0.082 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.290 ± 0.001 | 0.299 ± 0.004 | 0.305 ± 0.002 | 1 | 0.508 ± 0.101 | 0.870 ± 0.013 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `1024x64` | 0.105 ± 0.001 | 0.106 ± 0.001 | 0.106 ± 0.001 | 1 | 0.158 ± 0.003 | 0.146 ± 0.006 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `4096x256` | 1.672 ± 0.004 | 1.706 ± 0.010 | 1.691 ± 0.004 | 1 | 2.508 ± 0.033 | 1.537 ± 0.086 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.058 ± 0.001 | 0.058 ± 0.000 | 0.060 ± 0.000 | 1 | 0.053 ± 0.002 | 0.050 ± 0.000 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 0.771 ± 0.003 | 0.779 ± 0.108 | 0.782 ± 0.007 | 1 | 0.986 ± 0.014 | 0.795 ± 0.030 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.033 ± 0.001 | 0.034 ± 0.001 | 0.134 ± 0.002 | 11 | 0.131 ± 0.001 | 0.154 ± 0.001 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.380 ± 0.002 | 0.387 ± 0.005 | 0.582 ± 0.004 | 11 | 0.686 ± 0.008 | 1.618 ± 0.117 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.026 ± 0.002 | 0.025 ± 0.001 | 0.119 ± 0.013 | 11 | 0.032 ± 0.000 | 0.143 ± 0.005 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.154 ± 0.007 | 0.151 ± 0.003 | 0.623 ± 0.019 | 11 | 0.527 ± 0.004 | 1.098 ± 0.207 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.030 ± 0.005 | 0.029 ± 0.004 | 0.059 ± 0.001 | 11 | 0.169 ± 0.001 | 0.149 ± 0.004 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.590 ± 0.021 | 0.624 ± 0.021 | 0.626 ± 0.020 | 11 | 1.265 ± 0.029 | 1.659 ± 0.022 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.035 ± 0.001 | 0.033 ± 0.001 | 0.122 ± 0.003 | 11 | 0.191 ± 0.019 | 0.159 ± 0.007 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.290 ± 0.006 | 0.281 ± 0.002 | 0.446 ± 0.022 | 11 | 1.806 ± 0.158 | 0.956 ± 0.023 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.083 ± 0.001 | 0.085 ± 0.001 | 0.179 ± 0.027 | 10 | 0.094 ± 0.001 | 0.204 ± 0.003 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.957 ± 0.002 | 0.979 ± 0.002 | 1.177 ± 0.066 | 10 | 0.726 ± 0.011 | 2.442 ± 0.051 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.051 ± 0.001 | 0.051 ± 0.000 | 0.143 ± 0.001 | 10 | 0.025 ± 0.000 | 0.188 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.444 ± 0.006 | 0.441 ± 0.001 | 0.824 ± 0.039 | 10 | 0.574 ± 0.013 | 1.391 ± 0.129 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.061 ± 0.002 | 0.060 ± 0.001 | 0.071 ± 0.001 | 10 | 0.100 ± 0.001 | 0.174 ± 0.003 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.021 ± 0.010 | 1.066 ± 0.017 | 0.928 ± 0.038 | 10 | 0.908 ± 0.007 | 1.977 ± 0.020 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.052 ± 0.001 | 0.052 ± 0.001 | 0.142 ± 0.020 | 10 | 0.036 ± 0.001 | 0.092 ± 0.006 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.503 ± 0.011 | 0.494 ± 0.004 | 0.590 ± 0.241 | 10 | 0.693 ± 0.025 | 1.075 ± 0.036 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.148 ± 0.001 | 0.147 ± 0.001 | 0.212 ± 0.009 | 13 | unsupported | 0.229 ± 0.003 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 2.191 ± 0.008 | 2.194 ± 0.021 | 1.592 ± 0.023 | 13 | unsupported | 3.287 ± 0.076 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.083 ± 0.001 | 0.084 ± 0.001 | 0.192 ± 0.062 | 13 | unsupported | 0.223 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 1.032 ± 0.005 | 1.041 ± 0.090 | 1.231 ± 0.047 | 13 | unsupported | 1.830 ± 0.157 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.129 ± 0.002 | 0.128 ± 0.001 | 0.105 ± 0.004 | 13 | unsupported | 0.176 ± 0.001 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 2.109 ± 0.014 | 2.116 ± 0.084 | 1.243 ± 0.014 | 13 | unsupported | 2.722 ± 0.027 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.082 ± 0.001 | 0.083 ± 0.000 | 0.207 ± 0.004 | 13 | unsupported | 0.179 ± 0.004 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 1.050 ± 0.007 | 1.042 ± 0.008 | 0.867 ± 0.040 | 13 | unsupported | 1.604 ± 0.248 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.011 ± 0.000 | 0.011 ± 0.000 | 0.012 ± 0.002 | 3 | 0.010 ± 0.000 | 0.036 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.064 ± 0.001 | 0.072 ± 0.001 | 0.065 ± 0.001 | 3 | 0.060 ± 0.001 | 0.269 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.019 ± 0.000 | 0.019 ± 0.001 | 0.021 ± 0.001 | 3 | 0.011 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.051 ± 0.002 | 0.052 ± 0.002 | 0.053 ± 0.002 | 3 | 0.038 ± 0.000 | 0.158 ± 0.008 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.002 | 3 | 0.020 ± 0.000 | 0.034 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.082 ± 0.002 | 0.075 ± 0.004 | 0.083 ± 0.002 | 3 | 0.182 ± 0.007 | 0.200 ± 0.003 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.018 ± 0.001 | 0.020 ± 0.006 | 0.020 ± 0.001 | 3 | 0.010 ± 0.000 | 0.026 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.066 ± 0.001 | 0.067 ± 0.001 | 0.068 ± 0.002 | 3 | 0.067 ± 0.010 | 0.207 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.020 ± 0.003 | 0.020 ± 0.003 | 0.069 ± 0.001 | 7 | 0.082 ± 0.003 | 0.138 ± 0.001 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.226 ± 0.001 | 0.227 ± 0.002 | 0.309 ± 0.004 | 7 | 0.450 ± 0.034 | 1.428 ± 0.026 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.021 ± 0.001 | 0.020 ± 0.001 | 0.064 ± 0.000 | 7 | 0.042 ± 0.001 | 0.128 ± 0.056 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.122 ± 0.015 | 0.106 ± 0.019 | 0.357 ± 0.010 | 7 | 0.489 ± 0.013 | 0.831 ± 0.045 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.018 ± 0.004 | 0.017 ± 0.004 | 0.032 ± 0.007 | 7 | 0.125 ± 0.001 | 0.131 ± 0.006 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.441 ± 0.025 | 0.474 ± 0.012 | 0.337 ± 0.020 | 7 | 1.305 ± 0.008 | 1.501 ± 0.053 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.028 ± 0.002 | 0.028 ± 0.001 | 0.064 ± 0.001 | 7 | 0.127 ± 0.029 | 0.134 ± 0.030 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.218 ± 0.005 | 0.204 ± 0.007 | 0.241 ± 0.014 | 7 | 2.384 ± 0.043 | 0.842 ± 0.092 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `1024x64` | 0.026 ± 0.001 | 0.026 ± 0.000 | 0.027 ± 0.000 | 1 | 0.075 ± 0.001 | 0.149 ± 0.002 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `4096x256` | 0.400 ± 0.002 | 0.450 ± 0.003 | 0.451 ± 0.003 | 1 | 1.205 ± 0.022 | 1.391 ± 0.039 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.022 ± 0.000 | 0.022 ± 0.000 | 0.024 ± 0.002 | 1 | 0.055 ± 0.001 | 0.102 ± 0.002 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.203 ± 0.002 | 0.217 ± 0.011 | 0.223 ± 0.003 | 1 | 0.457 ± 0.049 | 0.734 ± 0.049 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `1024x64` | 0.027 ± 0.001 | 0.027 ± 0.000 | 0.027 ± 0.000 | 1 | 0.077 ± 0.001 | 0.147 ± 0.002 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `4096x256` | 0.415 ± 0.001 | 0.480 ± 0.002 | 0.474 ± 0.006 | 1 | 1.211 ± 0.028 | 1.399 ± 0.045 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.022 ± 0.001 | 0.023 ± 0.005 | 0.024 ± 0.000 | 1 | 0.058 ± 0.045 | 0.095 ± 0.049 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.210 ± 0.001 | 0.225 ± 0.047 | 0.229 ± 0.001 | 1 | 0.471 ± 0.087 | 0.747 ± 0.018 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.038 ± 0.002 | 0.037 ± 0.001 | 0.188 ± 0.001 | 9 | 0.103 ± 0.001 | 0.198 ± 0.004 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.542 ± 0.011 | 0.571 ± 0.010 | 1.284 ± 0.017 | 9 | 0.785 ± 0.005 | 2.356 ± 0.022 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.030 ± 0.000 | 0.030 ± 0.000 | 0.143 ± 0.002 | 9 | 0.024 ± 0.000 | 0.181 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.262 ± 0.002 | 0.251 ± 0.004 | 0.916 ± 0.051 | 9 | 0.317 ± 0.002 | 1.375 ± 0.052 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.044 ± 0.005 | 0.038 ± 0.001 | 0.072 ± 0.001 | 9 | 0.139 ± 0.001 | 0.158 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.746 ± 0.011 | 0.783 ± 0.046 | 0.921 ± 0.024 | 9 | 1.385 ± 0.021 | 1.806 ± 0.068 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.047 ± 0.001 | 0.044 ± 0.001 | 0.139 ± 0.001 | 9 | 0.030 ± 0.001 | 0.143 ± 0.003 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.374 ± 0.004 | 0.339 ± 0.011 | 0.590 ± 0.020 | 9 | 0.659 ± 0.054 | 1.027 ± 0.021 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `1024x64` | 0.091 ± 0.000 | 0.092 ± 0.000 | 0.092 ± 0.000 | 1 | 0.146 ± 0.002 | 0.261 ± 0.008 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `4096x256` | 1.452 ± 0.003 | 1.493 ± 0.007 | 1.484 ± 0.004 | 1 | 2.354 ± 0.032 | 3.346 ± 0.030 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.048 ± 0.000 | 0.048 ± 0.000 | 0.050 ± 0.000 | 1 | 0.097 ± 0.004 | 0.155 ± 0.005 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 0.616 ± 0.016 | 0.622 ± 0.026 | 0.627 ± 0.004 | 1 | 0.909 ± 0.015 | 1.773 ± 0.014 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.566 ± 0.002 | 0.575 ± 0.004 | 0.561 ± 0.003 | 43 | 0.224 ± 0.002 | 0.142 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 9.695 ± 0.263 | 9.668 ± 0.123 | 9.684 ± 0.337 | 49 | 4.636 ± 0.083 | 1.456 ± 0.063 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.443 ± 0.006 | 0.455 ± 0.038 | 0.440 ± 0.004 | 43 | 0.115 ± 0.003 | 0.050 ± 0.001 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 6.954 ± 0.494 | 6.984 ± 0.328 | 6.780 ± 0.147 | 49 | 2.019 ± 0.112 | 0.925 ± 0.158 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.529 ± 0.001 | 0.542 ± 0.003 | 0.536 ± 0.003 | 43 | 0.308 ± 0.002 | 0.211 ± 0.007 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 10.880 ± 0.235 | 10.883 ± 0.071 | 10.803 ± 0.133 | 49 | 5.668 ± 0.158 | 2.994 ± 0.047 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.438 ± 0.004 | 0.454 ± 0.004 | 0.452 ± 0.019 | 43 | 0.156 ± 0.002 | 0.083 ± 0.004 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 7.763 ± 0.277 | 7.675 ± 0.157 | 7.697 ± 0.320 | 49 | 2.257 ± 0.052 | 1.469 ± 0.019 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 1 | `33554432` | 24.237 ± 0.473 | - | unsupported | - | 21.254 ± 0.396 | - | 25.583 ± 1.147 | 70.167 ± 0.477 |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 21.500 ± 0.393 | - | unsupported | - | 21.626 ± 0.314 | - | 23.576 ± 6.138 | 27.060 ± 0.216 |
| cpu/output_reuse | `conj_into` | - | c64 | 1 | `16777216` | 17.349 ± 0.325 | - | unsupported | - | 16.866 ± 0.476 | - | 19.902 ± 0.750 | 17.483 ± 1.240 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 14.474 ± 0.489 | - | unsupported | - | 15.284 ± 0.219 | - | 16.432 ± 0.251 | 13.610 ± 0.123 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 1 | `33554432` | 18.467 ± 0.202 | - | unsupported | - | 16.199 ± 0.264 | - | 19.227 ± 0.804 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 14.487 ± 0.328 | - | unsupported | - | 15.115 ± 0.172 | - | 18.341 ± 0.239 | - |
| cpu/output_reuse | `div_into` | - | f64 | 1 | `33554432` | 22.162 ± 0.694 | - | unsupported | - | 24.711 ± 8.488 | - | 23.599 ± 0.590 | 72.795 ± 1.670 |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 22.162 ± 0.446 | - | unsupported | - | 22.068 ± 0.345 | - | 24.562 ± 0.407 | 26.982 ± 0.218 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 1 | `1024x1024` | 39.342 ± 0.214 | - | unsupported | - | 44.485 ± 1.637 | - | 40.080 ± 0.273 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 19.236 ± 0.058 | - | unsupported | - | 23.401 ± 0.186 | - | 19.504 ± 0.048 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 1 | `1024x1024` | 39.859 ± 0.089 | - | unsupported | - | 44.386 ± 0.498 | - | 39.888 ± 0.107 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 19.200 ± 0.037 | - | unsupported | - | 23.487 ± 0.488 | - | 19.437 ± 0.065 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 1 | `33554432` | 24.225 ± 0.342 | - | unsupported | - | 21.945 ± 1.511 | - | 25.648 ± 0.790 | 70.197 ± 0.126 |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 21.783 ± 0.663 | - | unsupported | - | 22.072 ± 0.442 | - | 23.393 ± 0.515 | 27.109 ± 0.343 |
| cpu/output_reuse | `neg_into` | - | f64 | 1 | `33554432` | 17.596 ± 0.636 | - | unsupported | - | 14.933 ± 1.134 | - | 20.529 ± 0.956 | 56.510 ± 1.478 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 14.638 ± 0.392 | - | unsupported | - | 15.100 ± 0.281 | - | 15.370 ± 0.483 | 20.544 ± 0.572 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `256x256,rhs=16` | 0.433 ± 0.002 | unsupported | unsupported | - | 0.767 ± 0.003 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `768x768,rhs=16` | 7.449 ± 0.020 | unsupported | unsupported | - | 11.087 ± 0.222 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.455 ± 0.004 | unsupported | unsupported | - | 0.501 ± 0.002 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 4.781 ± 0.015 | unsupported | unsupported | - | 5.719 ± 0.050 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 1 | `33554432` | 24.014 ± 0.517 | - | unsupported | - | 20.698 ± 0.189 | - | 24.228 ± 0.436 | 69.628 ± 1.314 |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 21.375 ± 0.298 | - | unsupported | - | 22.292 ± 2.253 | - | 23.194 ± 0.582 | 27.171 ± 0.305 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 1 | `8192x1 -> 8192x4096` | 106.956 ± 3.675 | - | 0.001 ± 0.000 | - | 87.444 ± 1.898 | 84.460 ± 4.348 | 112.285 ± 4.285 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 38.607 ± 0.274 | - | 0.002 ± 0.000 | - | 29.766 ± 1.178 | 47.359 ± 4.499 | 112.471 ± 6.003 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 1 | `33554432` | 59.010 ± 0.478 | - | 58.153 ± 2.977 | - | 60.360 ± 1.323 | 62.061 ± 1.608 | 69.616 ± 3.887 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 21.088 ± 1.246 | - | 20.690 ± 1.029 | - | 21.523 ± 1.814 | 32.874 ± 0.859 | 71.808 ± 1.264 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 1 | `8192 -> 8192x8192` | 172.233 ± 1.514 | - | 167.381 ± 8.756 | - | 177.742 ± 4.795 | 173.463 ± 0.599 | 204.506 ± 9.187 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 59.071 ± 0.181 | - | 59.482 ± 0.341 | - | 57.262 ± 2.517 | 94.709 ± 8.626 | 205.564 ± 1.349 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 1 | `8388608x2x2 -> 8388608x2` | 52.595 ± 4.086 | - | 52.395 ± 3.843 | - | 60.872 ± 5.983 | 60.796 ± 2.518 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 18.363 ± 0.546 | - | 18.129 ± 0.769 | - | 22.469 ± 1.515 | 33.328 ± 2.632 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 1 | `33554432 -> 8192x4096` | 115.099 ± 6.685 | - | 0.001 ± 0.000 | - | 99.442 ± 0.693 | 101.307 ± 2.549 | 126.340 ± 11.366 | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 36.918 ± 2.040 | - | 0.002 ± 0.000 | - | 34.885 ± 0.753 | 42.287 ± 6.818 | 132.823 ± 3.758 | - |
| cpu/structural_shape | `transpose` | - | f64 | 1 | `4096x4096` | 73.576 ± 0.983 | - | 0.001 ± 0.000 | - | 72.184 ± 0.261 | 65.901 ± 2.124 | 177.901 ± 12.257 | 116.945 ± 7.275 |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 26.288 ± 0.535 | - | 0.001 ± 0.000 | - | 71.517 ± 0.490 | 34.160 ± 0.432 | 177.487 ± 2.364 | 45.050 ± 0.695 |
| cpu/structural_shape | `tril` | - | f64 | 1 | `4096x4096` | 46.994 ± 2.520 | - | 46.839 ± 2.671 | - | 60.046 ± 3.725 | 50.882 ± 3.155 | 68.563 ± 2.996 | - |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 20.054 ± 0.253 | - | 20.001 ± 0.112 | - | 19.508 ± 0.332 | 26.545 ± 2.532 | 67.527 ± 3.397 | - |
| cpu/structural_shape | `triu` | - | f64 | 1 | `4096x4096` | 47.966 ± 2.162 | - | 45.968 ± 2.129 | - | 53.831 ± 1.650 | 48.385 ± 1.083 | 68.230 ± 2.924 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 18.809 ± 0.141 | - | 18.825 ± 0.115 | - | 18.390 ± 0.103 | 27.234 ± 3.993 | 69.547 ± 2.894 | - |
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
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 6.334276 | 395892.25 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 3.367618 | 210476.12 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 3.526256 | 220391.00 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 4.775950 | 298496.88 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 1.814280 | 113392.50 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 1.856323 | 116020.19 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 6.130541 | 383158.81 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 3.096081 | 193505.06 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 3.108370 | 194273.12 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 5.190235 | 324389.69 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 1.753519 | 109594.94 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 1.796042 | 112252.62 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 9.885911 | 617869.44 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 9.614033 | 600877.06 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 5.022039 | 313877.44 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 4.634799 | 289674.94 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 23.754932 | 1484683.25 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 23.394412 | 1462150.75 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 12.124087 | 757755.44 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 11.810747 | 738171.69 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 9.723646 | 607727.88 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 7.865781 | 491611.31 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 3.999056 | 249941.00 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 3.965285 | 247830.31 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 125.246166 | 7827885.38 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 112.925775 | 7057860.94 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 73.268106 | 4579256.62 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 73.505271 | 4594079.44 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 22.523467 | 1407716.69 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 6.622528 | 413908.00 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 4.417523 | 276095.19 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 4.431875 | 276992.19 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 145.682476 | 9105154.75 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 75.101641 | 4693852.56 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 52.470265 | 3279391.56 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 52.440140 | 3277508.75 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 12.775734 | 798483.38 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 12.653370 | 790835.62 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 266.296039 | 16643502.44 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 275.150583 | 17196911.44 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 13.416374 | 838523.38 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 13.317176 | 832323.50 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 186.450122 | 11653132.62 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 181.937687 | 11371105.44 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 12.604677 | 787792.31 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 12.623255 | 788953.44 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 281.886693 | 17617918.31 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 292.342520 | 18271407.50 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 13.277977 | 829873.56 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 13.140431 | 821276.94 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 179.124547 | 11195284.19 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 172.799274 | 10799954.62 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.860129 | 29064.52 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.520767 | 86261.98 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.977748 | 77777.31 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.010457 | 78288.39 |
| erf | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.057388 | 79021.69 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.846752 | 1355844.00 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.908173 | 1363521.62 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.923577 | 1240447.12 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.203336 | 1275417.00 |
| erf | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 10.002296 | 1250287.00 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.255432 | 19616.12 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.134969 | 64608.89 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.075441 | 48053.77 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.073899 | 48029.67 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.144174 | 49127.72 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.564362 | 695545.25 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.826844 | 853355.50 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.587277 | 573409.62 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.629200 | 578650.00 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.655320 | 581915.00 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.837627 | 184962.92 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.890661 | 92041.58 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.394783 | 37418.48 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.444377 | 38193.39 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.458850 | 38419.53 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.234819 | 2029352.38 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.335685 | 1291960.62 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.723942 | 590492.75 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.003211 | 625401.38 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 5.097943 | 637242.88 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.243221 | 81925.33 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.727447 | 73866.36 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.765978 | 27593.41 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.774189 | 27721.70 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.895882 | 29623.16 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.963559 | 870444.88 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.063262 | 507907.75 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.319167 | 289895.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.392156 | 299019.50 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.439136 | 304892.00 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.357399 | 146209.36 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.129927 | 158280.11 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.721165 | 105018.20 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.753883 | 105529.42 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 6.794655 | 106166.48 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.296996 | 1537124.50 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 20.067445 | 2508430.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.378889 | 1672361.12 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.650276 | 1706284.50 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.528242 | 1691030.25 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.182852 | 49732.06 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.402461 | 53163.45 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.685095 | 57579.61 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.714358 | 58036.84 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.811765 | 59558.83 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.357360 | 794670.00 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.884611 | 985576.38 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.168829 | 771103.62 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.231232 | 778904.00 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.258813 | 782351.62 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.874574 | 154290.22 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.398981 | 131234.08 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.120499 | 33132.80 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.150614 | 33603.34 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 8.581505 | 134086.02 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.940630 | 1617578.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.484682 | 685585.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.038876 | 379859.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.092917 | 386614.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.653888 | 581736.00 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.169076 | 143266.81 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.065266 | 32269.78 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.633879 | 25529.36 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.622883 | 25357.55 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.606925 | 118858.20 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.784409 | 1098051.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.217843 | 527230.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.229784 | 153723.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.210304 | 151288.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.987577 | 623447.12 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.567724 | 149495.69 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.843957 | 169436.83 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.922152 | 30033.62 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.844315 | 28817.42 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.769011 | 58890.80 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.268362 | 1658545.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.119481 | 1264935.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.723272 | 590409.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.989059 | 623632.38 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 5.007768 | 625971.00 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.146592 | 158540.50 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 12.212028 | 190812.94 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.250143 | 35158.48 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.115711 | 33057.98 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.819313 | 122176.77 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.646353 | 955794.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 14.444896 | 1805612.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.321180 | 290147.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.248841 | 281105.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.569933 | 446241.62 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.056795 | 204012.42 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.988929 | 93577.02 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.325210 | 83206.41 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.416651 | 84635.17 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 11.462494 | 179101.47 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 19.532513 | 2441564.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.810060 | 726257.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.657170 | 957146.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.829949 | 978743.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.413463 | 1176682.88 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.029064 | 187954.12 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.590134 | 24845.84 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.286447 | 51350.73 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.289672 | 51401.12 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 9.172652 | 143322.69 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.130396 | 1391299.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.592475 | 574059.38 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.550954 | 443869.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.531014 | 441376.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.588267 | 823533.38 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.155324 | 174301.94 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.374206 | 99596.97 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.929742 | 61402.22 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.825455 | 59772.73 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.526797 | 70731.20 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.818495 | 1977311.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.260385 | 907548.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.166574 | 1020821.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.528756 | 1066094.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.424321 | 928040.12 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.878252 | 91847.69 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.295822 | 35872.22 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.337433 | 52147.39 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.327469 | 51991.70 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 9.076207 | 141815.73 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.596102 | 1074512.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.544863 | 693107.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.025745 | 503218.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.949000 | 493625.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.722340 | 590292.50 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.634290 | 228660.78 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 9.478340 | 148099.06 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.429256 | 147332.12 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 13.580900 | 212201.56 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 26.293369 | 3286671.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 17.530432 | 2191304.00 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 17.554899 | 2194362.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 12.733501 | 1591687.62 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.249673 | 222651.14 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.309250 | 82957.03 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.372365 | 83943.20 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 12.318928 | 192483.25 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.643764 | 1830470.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.257540 | 1032192.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.329979 | 1041247.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 9.847804 | 1230975.50 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.248374 | 175755.84 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.273143 | 129267.86 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 8.214375 | 128349.61 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 6.729319 | 105145.61 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 21.774445 | 2721805.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 16.869802 | 2108725.25 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 16.928751 | 2116093.88 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.941765 | 1242720.62 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.475384 | 179302.88 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.278113 | 82470.52 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.330261 | 83285.33 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 13.231998 | 206749.97 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 12.832057 | 1604007.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.400945 | 1050118.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.335096 | 1041887.00 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.936530 | 867066.25 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.314330 | 36161.41 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.636214 | 9940.84 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.705809 | 11028.27 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.718769 | 11230.77 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.756074 | 11813.66 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 2.149642 | 268705.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.482022 | 60252.75 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.513790 | 64223.75 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.579960 | 72495.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.520620 | 65077.50 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.866268 | 29160.44 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.685308 | 10707.94 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.200260 | 18754.06 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.245127 | 19455.11 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.314701 | 20542.20 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.265477 | 158184.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.305408 | 38176.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.407281 | 50910.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.415853 | 51981.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.423855 | 52981.88 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.170113 | 33908.02 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.263073 | 19735.52 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.522695 | 8167.11 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.610817 | 9544.02 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.595564 | 9305.69 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.598016 | 199752.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.455733 | 181966.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.657797 | 82224.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.602803 | 75350.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.663875 | 82984.38 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.677565 | 26211.95 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.666960 | 10421.25 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.174010 | 18343.91 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.265698 | 19776.53 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.277305 | 19957.89 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.654881 | 206860.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.533760 | 66720.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.526769 | 65846.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.535252 | 66906.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.546719 | 68339.88 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.851370 | 138302.66 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.221939 | 81592.80 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.286599 | 20103.11 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.276734 | 19948.97 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.445735 | 69464.61 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.420812 | 1427601.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 3.599626 | 449953.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.811135 | 226391.88 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.818486 | 227310.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.468921 | 308615.12 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.223674 | 128494.91 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.697304 | 42145.38 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.351897 | 21123.39 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.290344 | 20161.62 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.105375 | 64146.48 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.650320 | 831290.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.909161 | 488645.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.979118 | 122389.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.851997 | 106499.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.856012 | 357001.50 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.367084 | 130735.69 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.008286 | 125129.47 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.141110 | 17829.84 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.101732 | 17214.56 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.037685 | 31838.83 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.009144 | 1501143.00 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.439581 | 1304947.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.525366 | 440670.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.795341 | 474417.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.694620 | 336827.50 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.600143 | 134377.23 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 8.147024 | 127297.25 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.812768 | 28324.50 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.771877 | 27685.58 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.090102 | 63907.84 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.738582 | 842322.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 19.075137 | 2384392.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.742622 | 217827.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.634521 | 204315.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.929533 | 241191.62 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.504069 | 148501.08 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.825213 | 75393.95 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.636335 | 25567.73 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.662794 | 25981.16 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.707743 | 26683.48 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.130527 | 1391315.88 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.640193 | 1205024.12 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.201910 | 400238.75 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.596512 | 449564.00 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.611574 | 451446.75 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.498703 | 101542.23 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.524604 | 55071.94 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.394881 | 21795.02 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.433870 | 22404.22 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.527250 | 23863.28 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.872854 | 734106.75 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.659136 | 457392.00 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.626458 | 203307.25 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.739958 | 217494.75 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.781671 | 222708.88 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.431199 | 147362.48 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.950952 | 77358.62 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.731108 | 27048.56 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.705228 | 26644.19 |
| silu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.758939 | 27483.42 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.191679 | 1398959.88 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.691018 | 1211377.25 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.322961 | 415370.12 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.836061 | 479507.62 |
| silu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.792666 | 474083.25 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.082198 | 95034.34 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.691774 | 57683.97 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.435612 | 22431.44 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.445027 | 22578.55 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.546829 | 24169.20 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.975528 | 746941.00 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.766557 | 470819.62 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.680139 | 210017.38 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.797605 | 224700.62 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.832217 | 229027.12 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.675974 | 198062.09 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.561187 | 102518.55 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.435865 | 38060.39 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.382484 | 37226.31 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 12.033946 | 188030.41 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.850020 | 2356252.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.281117 | 785139.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.339876 | 542484.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.566256 | 570782.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 10.268615 | 1283576.88 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.587822 | 181059.72 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.516424 | 23694.12 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.944706 | 30386.03 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.949713 | 30464.27 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 9.144129 | 142877.02 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.999851 | 1374981.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.537744 | 317218.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.099568 | 262446.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.004825 | 250603.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 7.331251 | 916406.38 |
| softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.111469 | 157991.70 |
| softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.884429 | 138819.20 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.818188 | 44034.19 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.424688 | 37885.75 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.589206 | 71706.34 |
| softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.445046 | 1805630.75 |
| softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.080511 | 1385063.88 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.971322 | 746415.25 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.264803 | 783100.38 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.369208 | 921151.00 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.123588 | 142556.06 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.936854 | 30263.34 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.030914 | 47358.03 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.824685 | 44135.70 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 8.881996 | 138781.19 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.214956 | 1026869.50 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.272915 | 659114.38 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.989041 | 373630.12 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.708661 | 338582.62 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.719806 | 589975.75 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.710573 | 261102.70 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.318780 | 145605.94 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.840884 | 91263.81 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.875256 | 91800.88 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.917589 | 92462.33 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 26.768802 | 3346100.25 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 18.833304 | 2354163.00 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 11.617497 | 1452187.12 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 11.946119 | 1493264.88 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 11.873502 | 1484187.75 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.921063 | 155016.61 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.231062 | 97360.34 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.061620 | 47837.81 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.083542 | 48180.34 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.174779 | 49605.92 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.183825 | 1772978.12 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.273244 | 909155.50 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.924693 | 615586.62 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.974388 | 621798.50 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.014938 | 626867.25 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.108816 | 142325.25 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 14.348100 | 224189.06 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 36.228463 | 566069.73 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 36.775523 | 574617.55 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 35.898619 | 560915.92 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.647642 | 1455955.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 37.088623 | 4636077.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 77.562276 | 9695284.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 77.341546 | 9667693.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 77.468165 | 9683520.62 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.192617 | 49884.64 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.352162 | 114877.53 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 28.331385 | 442677.89 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 29.102141 | 454720.95 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 28.162632 | 440041.12 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.402998 | 925374.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 16.154329 | 2019291.12 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 55.632765 | 6954095.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 55.871543 | 6983942.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 54.241109 | 6780138.62 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.478497 | 210601.52 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 19.685993 | 307593.64 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 33.843067 | 528797.92 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 34.678821 | 541856.58 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 34.282606 | 535665.72 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 23.952240 | 2994030.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 45.340534 | 5667566.75 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 87.043030 | 10880378.75 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 87.067477 | 10883434.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 86.427758 | 10803469.75 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.286836 | 82606.81 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.975475 | 155866.80 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 28.054951 | 438358.61 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 29.087018 | 454484.66 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 28.917393 | 451834.27 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.749995 | 1468749.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 18.055799 | 2256974.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 62.107001 | 7763375.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 61.401273 | 7675159.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 61.576205 | 7697025.62 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 12.264998 | 766562.38 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 6.923350 | 432709.38 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 177.388279 | 11086767.44 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 119.187199 | 7449199.94 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 8.019213 | 501200.81 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 7.286895 | 455430.94 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 91.508518 | 5719282.38 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 76.495738 | 4780983.62 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.019459 | 1216.19 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002124 | 132.75 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.017706 | 1106.62 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002154 | 134.62 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000251 | 15.69 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.018387 | 1149.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.007271 | 454.44 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000170 | 10.62 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.016695 | 1043.44 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.007842 | 490.12 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000130 | 8.12 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.017746 | 1109.12 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.007441 | 465.06 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000461 | 28.81 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.017847 | 1115.44 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.007341 | 458.81 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000090 | 5.62 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.016285 | 1017.81 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003115 | 194.69 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000090 | 5.62 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.015683 | 980.19 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003224 | 201.50 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `tenferro-direct` is 15.1x faster than the slowest successful cell (`pytorch-cpu`, 18.177 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 14.1x faster than the slowest successful cell (`julia-base`, 54.369 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 13.6x faster than the slowest successful cell (`julia-base`, 54.369 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 11.5x faster than the slowest successful cell (`julia-base`, 39.112 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 11.5x faster than the slowest successful cell (`julia-base`, 39.112 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 11.7x faster than the slowest successful cell (`julia-base`, 58.348 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 11.5x faster than the slowest successful cell (`julia-base`, 58.348 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=1, shape=`1048576+1048576`): `jax-cpu` is 11.1x faster than the slowest successful cell (`julia-base`, 6.686 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=1, shape=`1048576+1048576`): `pytorch-cpu` is 10.2x faster than the slowest successful cell (`julia-base`, 6.686 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `jax-cpu` is 10.1x faster than the slowest successful cell (`julia-base`, 7.573 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 19.4x faster than the slowest successful cell (`julia-base`, 7.573 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 24.1x faster than the slowest successful cell (`julia-base`, 7.573 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 18.7x faster than the slowest successful cell (`julia-base`, 7.573 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `pytorch-cpu` is 11.1x faster than the slowest successful cell (`julia-base`, 6.713 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `pytorch-cpu` is 11.2x faster than the slowest successful cell (`julia-base`, 3.970 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`julia-base`, 3.970 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 12.2x faster than the slowest successful cell (`julia-base`, 7.397 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 15.9x faster than the slowest successful cell (`julia-base`, 7.397 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 25.7x faster than the slowest successful cell (`julia-base`, 7.397 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 21.8x faster than the slowest successful cell (`julia-base`, 7.397 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 6670.6x faster than the slowest successful cell (`julia-base`, 8.478 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 1028.0x faster than the slowest successful cell (`julia-base`, 1.699 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 11.7x faster than the slowest successful cell (`jax-cpu`, 0.022 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 11.6x faster than the slowest successful cell (`jax-cpu`, 0.032 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `pytorch-cpu` is 19.0x faster than the slowest successful cell (`jax-cpu`, 18.016 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 24.3x faster than the slowest successful cell (`jax-cpu`, 18.016 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 26.8x faster than the slowest successful cell (`jax-cpu`, 18.016 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `pytorch-cpu` is 12.9x faster than the slowest successful cell (`jax-cpu`, 12.359 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 28.1x faster than the slowest successful cell (`jax-cpu`, 12.359 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 32.1x faster than the slowest successful cell (`jax-cpu`, 12.359 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`pytorch-cpu`, 2.384 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-eager` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 2.384 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 96631.2x faster than the slowest successful cell (`julia-base`, 112.285 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 70647.6x faster than the slowest successful cell (`julia-base`, 112.471 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 105990.1x faster than the slowest successful cell (`julia-base`, 126.340 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 82396.6x faster than the slowest successful cell (`julia-base`, 132.823 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 158557.4x faster than the slowest successful cell (`julia-base`, 177.901 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 124815.0x faster than the slowest successful cell (`julia-base`, 177.487 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 71.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 94.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 138.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 38.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 169.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 163.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 13193.6 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 131.9x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 10144.6 GB/s at 0.002 ms. The conservative physical lower bound is 0.042 ms, so the cell is 25.4x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 231011.6 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2310.1x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 168615.2 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 421.5x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 225197.5 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2252.0x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 166523.2 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 416.3x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 119623.6 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1196.2x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 94386.6 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 236.0x faster than the bound.
