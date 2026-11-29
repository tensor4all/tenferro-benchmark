# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261129_185558/run.yaml`
- Timestamp: `2026-11-29T18:55:58.037934+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261129_185558`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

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

- CSV: `data/results/amd-cpu/cpu/public_api/20261129_185558/cpu_public_api_t1_20261129_185558.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261129_185558/cpu_public_api_t4_20261129_185558.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 1 | `448x448` | 3.710 ± 0.030 | - | 3.688 ± 0.025 | 4.685 ± 0.045 | 3.892 ± 0.152 | 3.786 ± 0.256 | - |
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 2.531 ± 0.019 | - | 2.459 ± 0.029 | 2.231 ± 0.017 | 3.395 ± 0.169 | 3.384 ± 0.512 | - |
| cpu/complex | `conj` | c64 | 1 | `16777216` | 132.876 ± 17.090 | - | 132.602 ± 8.899 | 123.511 ± 6.100 | 128.233 ± 3.210 | 145.972 ± 6.273 | 150.149 ± 8.296 |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 41.553 ± 1.087 | - | 40.742 ± 0.594 | 40.791 ± 0.111 | 64.966 ± 0.627 | 143.138 ± 4.793 | 61.260 ± 19.192 |
| cpu/complex | `div` | c64 | 1 | `8388608` | 108.134 ± 3.711 | - | 114.194 ± 3.742 | 94.682 ± 1.565 | 91.433 ± 0.357 | 130.556 ± 8.859 | 135.245 ± 2.628 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 44.010 ± 1.106 | - | 44.502 ± 2.636 | 30.900 ± 0.696 | 48.786 ± 1.722 | 131.230 ± 4.067 | 63.436 ± 2.065 |
| cpu/complex | `dot_general` | c64 | 1 | `640x640` | 48.242 ± 1.042 | - | 48.299 ± 0.340 | 43.849 ± 0.153 | 66.036 ± 0.186 | 47.129 ± 2.952 | - |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 23.686 ± 0.102 | - | 23.539 ± 0.665 | 29.251 ± 2.262 | 29.432 ± 0.504 | 23.497 ± 0.701 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 1 | `640x640` | 48.248 ± 1.003 | - | unsupported | 44.714 ± 0.722 | 67.181 ± 0.779 | 50.315 ± 5.578 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 23.715 ± 0.119 | - | unsupported | 29.859 ± 0.146 | 30.056 ± 1.233 | 27.433 ± 4.763 | - |
| cpu/complex | `eig` | c64 | 1 | `112x112` | 7.438 ± 0.032 | - | 7.447 ± 0.038 | 11.545 ± 0.026 | 11.914 ± 0.058 | 12.317 ± 0.076 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 10.223 ± 0.058 | - | 10.187 ± 0.100 | 14.314 ± 0.346 | 17.643 ± 0.357 | 17.632 ± 0.156 | - |
| cpu/complex | `exp` | c64 | 1 | `4194304` | 70.246 ± 0.233 | - | 70.440 ± 0.289 | 107.947 ± 2.117 | 105.314 ± 2.092 | 89.097 ± 19.242 | 85.340 ± 0.933 |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 56.854 ± 7.315 | - | 58.382 ± 8.372 | 43.211 ± 6.156 | 52.805 ± 0.573 | 89.020 ± 24.969 | 36.366 ± 5.163 |
| cpu/complex | `log` | c64 | 1 | `4194304` | 116.891 ± 0.486 | - | 117.091 ± 0.278 | 153.562 ± 1.927 | 177.177 ± 0.652 | 153.973 ± 4.481 | 158.154 ± 5.057 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 49.923 ± 0.813 | - | 49.658 ± 0.154 | 63.361 ± 0.445 | 72.758 ± 0.476 | 151.675 ± 0.907 | 64.039 ± 5.107 |
| cpu/complex | `mul` | c64 | 1 | `8388608` | 75.159 ± 5.017 | - | 74.707 ± 5.423 | 69.180 ± 1.232 | 71.503 ± 1.719 | 79.323 ± 3.131 | 80.412 ± 4.709 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 24.594 ± 1.114 | - | 24.020 ± 0.699 | 23.335 ± 0.207 | 38.167 ± 1.855 | 77.926 ± 0.222 | 34.849 ± 1.325 |
| cpu/complex | `norm_fro` | c64 | 1 | `2048x1536` | 2.304 ± 0.046 | - | 20.693 ± 0.058 | 24.295 ± 0.114 | 16.592 ± 0.386 | 4.084 ± 0.051 | - |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 1.058 ± 0.071 | - | 9.261 ± 0.217 | 11.366 ± 0.032 | 2.799 ± 0.278 | 4.078 ± 0.019 | - |
| cpu/complex | `qr` | c64 | 1 | `256x256` | 7.659 ± 0.177 | - | 7.539 ± 0.188 | 9.668 ± 0.105 | 7.648 ± 0.136 | 9.184 ± 0.631 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 4.448 ± 0.021 | - | 4.406 ± 0.058 | 5.812 ± 0.066 | 7.046 ± 1.064 | 7.410 ± 0.459 | - |
| cpu/complex | `solve` | c64 | 1 | `384x384,rhs=8` | 4.608 ± 0.145 | - | 4.590 ± 0.021 | 5.446 ± 0.049 | 5.334 ± 0.190 | 4.856 ± 0.091 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 3.453 ± 0.053 | - | 3.426 ± 0.065 | 3.670 ± 0.436 | 4.791 ± 0.684 | 4.329 ± 0.292 | - |
| cpu/complex | `svd` | c64 | 1 | `160x160` | 6.583 ± 0.106 | - | 6.576 ± 0.068 | 7.687 ± 0.051 | 5.562 ± 0.127 | 5.413 ± 0.098 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 6.681 ± 0.024 | - | 6.763 ± 0.197 | 6.032 ± 1.537 | 6.098 ± 1.131 | 5.929 ± 0.190 | - |
| cpu/complex | `tensordot` | c64 | 1 | `640x640` | 47.894 ± 0.458 | - | 47.813 ± 0.350 | 42.855 ± 0.773 | 66.408 ± 0.419 | 44.335 ± 2.359 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 23.682 ± 0.118 | - | 23.788 ± 0.107 | 29.624 ± 1.002 | 29.603 ± 0.626 | 22.415 ± 0.128 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 1 | `1024x1024` | 50.630 ± 1.204 | - | unsupported | 54.137 ± 0.668 | 63.262 ± 1.519 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 22.990 ± 0.135 | - | unsupported | 25.943 ± 0.481 | 35.371 ± 0.588 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 1 | `33554432` | 130.597 ± 8.408 | - | 129.259 ± 8.993 | 126.033 ± 7.670 | 126.785 ± 0.244 | 147.643 ± 7.544 | 158.686 ± 6.701 |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 41.235 ± 0.483 | - | 40.487 ± 0.280 | 41.025 ± 0.815 | 64.952 ± 0.680 | 141.526 ± 3.741 | 65.595 ± 0.766 |
| cpu/elementwise_reduction | `add` | f64 | 1 | `33554432` | 138.972 ± 8.369 | - | 139.234 ± 8.943 | 132.391 ± 2.466 | 140.274 ± 2.362 | 154.250 ± 9.581 | 173.483 ± 9.650 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 45.614 ± 1.102 | - | 44.374 ± 1.114 | 45.810 ± 3.299 | 72.266 ± 1.515 | 154.313 ± 9.365 | 70.358 ± 10.707 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 1 | `4194304` | 26.977 ± 0.578 | - | 57.985 ± 0.358 | 78.101 ± 1.403 | 51.783 ± 0.434 | 83.282 ± 7.839 | 85.549 ± 1.689 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 12.773 ± 0.412 | - | 25.777 ± 0.248 | 33.336 ± 1.963 | 27.134 ± 0.430 | 81.064 ± 9.572 | 32.086 ± 16.119 |
| cpu/elementwise_reduction | `clamp` | f64 | 1 | `8388608` | 9.609 ± 0.334 | - | 10.283 ± 0.328 | 35.453 ± 2.430 | 39.038 ± 0.822 | 37.618 ± 10.600 | 42.943 ± 15.126 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 7.132 ± 0.314 | - | 7.487 ± 0.134 | 12.679 ± 3.787 | 21.069 ± 0.261 | 37.564 ± 11.812 | 14.419 ± 18.174 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 1 | `33554432` | 22.449 ± 1.061 | - | 22.828 ± 0.284 | 44.379 ± 0.469 | 43.083 ± 1.447 | 23.903 ± 1.240 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 14.883 ± 0.336 | - | 14.855 ± 7.743 | 20.074 ± 0.655 | 29.222 ± 2.744 | 22.949 ± 0.628 | - |
| cpu/elementwise_reduction | `cos` | f64 | 1 | `8388608` | 28.285 ± 0.031 | - | 28.573 ± 0.054 | 55.811 ± 2.250 | 109.411 ± 0.277 | 75.643 ± 9.735 | 80.958 ± 12.217 |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 11.910 ± 0.097 | - | 11.969 ± 0.076 | 22.075 ± 0.493 | 54.821 ± 0.184 | 69.001 ± 13.318 | 30.630 ± 16.934 |
| cpu/elementwise_reduction | `div` | f64 | 1 | `33554432` | 138.305 ± 9.100 | - | 138.086 ± 4.831 | 133.371 ± 1.707 | 140.317 ± 1.139 | 154.069 ± 37.256 | 169.237 ± 5.967 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 44.702 ± 2.022 | - | 44.859 ± 1.388 | 44.720 ± 0.885 | 75.881 ± 1.873 | 155.059 ± 7.010 | 68.026 ± 2.482 |
| cpu/elementwise_reduction | `exp` | f64 | 1 | `8388608` | 20.463 ± 0.037 | - | 20.479 ± 0.050 | 45.358 ± 0.451 | 43.151 ± 0.402 | 64.833 ± 16.072 | 105.940 ± 13.867 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 8.438 ± 0.051 | - | 8.662 ± 0.017 | 16.745 ± 1.288 | 21.358 ± 0.378 | 65.210 ± 14.868 | 30.477 ± 17.944 |
| cpu/elementwise_reduction | `expm1` | f64 | 1 | `4194304` | 20.410 ± 0.088 | - | 20.442 ± 0.090 | 32.710 ± 1.366 | 28.944 ± 0.451 | 38.816 ± 8.071 | 41.350 ± 0.871 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 8.134 ± 0.034 | - | 8.140 ± 0.022 | 11.607 ± 0.395 | 14.234 ± 0.102 | 37.601 ± 9.169 | 16.449 ± 9.713 |
| cpu/elementwise_reduction | `log` | f64 | 1 | `8388608` | 25.283 ± 0.090 | - | 25.532 ± 0.045 | 51.557 ± 0.098 | 66.601 ± 1.240 | 96.621 ± 11.831 | 90.894 ± 15.892 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 10.863 ± 0.065 | - | 10.550 ± 0.021 | 18.891 ± 0.219 | 33.684 ± 0.329 | 84.573 ± 15.513 | 37.172 ± 57.605 |
| cpu/elementwise_reduction | `log1p` | f64 | 1 | `4194304` | 13.224 ± 0.064 | - | 13.347 ± 0.056 | 33.367 ± 0.800 | 37.863 ± 1.015 | 47.148 ± 10.184 | 50.708 ± 1.381 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 5.670 ± 0.045 | - | 5.651 ± 0.023 | 12.013 ± 0.269 | 19.358 ± 0.317 | 46.835 ± 10.208 | 20.539 ± 9.338 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 1 | `1024x64` | 0.469 ± 0.019 | 0.486 ± 0.015 | unsupported | unsupported | 0.518 ± 0.004 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.460 ± 0.011 | 0.510 ± 0.009 | unsupported | unsupported | 0.221 ± 0.004 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 1 | `33554432` | 143.343 ± 7.948 | - | 142.745 ± 8.074 | 136.470 ± 6.425 | 139.151 ± 1.651 | 159.901 ± 10.119 | 172.363 ± 3.437 |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 45.268 ± 1.045 | - | 44.043 ± 0.521 | 45.350 ± 2.726 | 71.869 ± 1.181 | 159.206 ± 3.881 | 69.052 ± 0.616 |
| cpu/elementwise_reduction | `minimum` | f64 | 1 | `33554432` | 137.071 ± 8.335 | - | 143.724 ± 8.755 | 136.186 ± 6.151 | 139.547 ± 1.195 | 158.645 ± 2.361 | 171.095 ± 2.488 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 45.387 ± 0.998 | - | 45.183 ± 1.327 | 44.462 ± 0.280 | 72.003 ± 0.695 | 159.870 ± 39.214 | 71.646 ± 17.192 |
| cpu/elementwise_reduction | `mul` | f64 | 1 | `33554432` | 131.935 ± 9.305 | - | 138.984 ± 8.982 | 132.233 ± 2.007 | 137.513 ± 1.057 | 155.970 ± 9.782 | 170.297 ± 6.348 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 45.653 ± 1.145 | - | 44.766 ± 1.342 | 45.752 ± 0.613 | 72.651 ± 1.889 | 152.292 ± 4.114 | 69.951 ± 11.181 |
| cpu/elementwise_reduction | `neg` | f64 | 1 | `33554432` | 125.068 ± 8.193 | - | 130.190 ± 9.654 | 126.112 ± 7.367 | 127.073 ± 1.050 | 144.947 ± 26.752 | 159.042 ± 9.194 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 41.927 ± 0.884 | - | 40.938 ± 0.525 | 40.773 ± 1.087 | 65.098 ± 0.934 | 139.109 ± 2.484 | 65.099 ± 1.820 |
| cpu/elementwise_reduction | `pow` | f64 | 1 | `4194304` | 57.719 ± 0.100 | - | 58.745 ± 0.286 | 63.007 ± 1.435 | 75.417 ± 0.523 | 126.207 ± 0.557 | 123.427 ± 7.541 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 23.626 ± 0.142 | - | 23.698 ± 0.189 | 22.296 ± 0.300 | 37.515 ± 0.327 | 126.788 ± 13.742 | 51.204 ± 19.210 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 1 | `8192x4096` | 17.406 ± 0.266 | - | 16.643 ± 0.192 | 12.363 ± 0.341 | 25.935 ± 0.567 | 13.222 ± 0.244 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 7.047 ± 0.483 | - | 7.316 ± 0.498 | 7.413 ± 0.277 | 13.736 ± 0.239 | 12.962 ± 0.429 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 1 | `2048x2048` | 2.102 ± 0.035 | - | 2.078 ± 0.052 | 24.331 ± 0.058 | 2.888 ± 0.501 | 1.522 ± 0.124 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 0.794 ± 0.012 | - | 0.794 ± 0.023 | 11.446 ± 8.262 | 1.349 ± 0.019 | 1.570 ± 0.060 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 1 | `2048x2048` | 2.554 ± 0.052 | - | 2.526 ± 0.092 | 4.067 ± 0.017 | 2.785 ± 0.223 | 1.677 ± 0.026 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 1.335 ± 0.094 | - | 1.301 ± 0.092 | 2.299 ± 0.044 | 1.495 ± 0.288 | 1.634 ± 0.139 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 1 | `8192x4096` | 17.120 ± 0.526 | - | 16.952 ± 0.146 | 12.696 ± 0.558 | 25.953 ± 0.372 | 13.048 ± 0.726 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 8.016 ± 0.170 | - | 7.668 ± 0.563 | 7.074 ± 0.563 | 14.152 ± 0.267 | 12.655 ± 0.525 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 1 | `2048x2048` | 2.047 ± 0.062 | - | 2.088 ± 0.058 | 23.527 ± 0.103 | 2.440 ± 0.032 | 1.504 ± 0.150 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 0.807 ± 0.025 | - | 0.805 ± 0.016 | 10.582 ± 0.332 | 1.600 ± 0.215 | 1.494 ± 0.074 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 1 | `4096x4096` | 10.462 ± 0.067 | - | 10.380 ± 0.158 | 16.307 ± 0.062 | 11.554 ± 0.299 | 6.643 ± 0.136 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 5.524 ± 0.062 | - | 5.510 ± 0.158 | 8.810 ± 0.076 | 6.679 ± 0.938 | 6.787 ± 0.230 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 1 | `8192x4096` | 11.210 ± 0.585 | - | 11.679 ± 0.147 | 10.876 ± 0.289 | 19.722 ± 0.461 | 11.360 ± 0.145 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 7.253 ± 0.177 | - | 7.001 ± 0.342 | 7.049 ± 0.338 | 10.822 ± 0.268 | 10.963 ± 0.127 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 1 | `2048x2048` | 1.404 ± 0.263 | - | 1.287 ± 0.075 | 2.099 ± 0.214 | 1.997 ± 0.051 | 1.038 ± 0.158 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.389 ± 0.019 | - | 0.475 ± 0.237 | 0.955 ± 0.024 | 1.180 ± 0.046 | 1.012 ± 0.129 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 1 | `2048x2048` | 1.450 ± 0.070 | - | 1.408 ± 0.077 | 0.941 ± 0.014 | 3.841 ± 0.035 | 0.980 ± 0.111 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 0.687 ± 0.079 | - | 0.723 ± 0.034 | 0.351 ± 0.032 | 1.661 ± 0.182 | 1.083 ± 0.076 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 1 | `8192x4096` | 11.196 ± 0.176 | - | 11.597 ± 0.198 | 11.178 ± 0.278 | 19.885 ± 0.426 | 11.069 ± 0.114 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 7.231 ± 0.506 | - | 7.055 ± 0.589 | 7.188 ± 0.308 | 11.055 ± 0.357 | 11.268 ± 0.350 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 1 | `2048x2048` | 1.290 ± 0.062 | - | 1.324 ± 0.030 | 2.151 ± 0.093 | 2.056 ± 0.027 | 1.206 ± 0.116 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 0.416 ± 0.067 | - | 0.413 ± 0.060 | 0.968 ± 0.038 | 1.810 ± 0.051 | 1.033 ± 0.193 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 1 | `2048x2048` | 1.493 ± 0.021 | - | 1.493 ± 0.031 | 1.001 ± 0.039 | 3.146 ± 0.253 | 1.172 ± 0.192 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 0.606 ± 0.037 | - | 0.649 ± 0.047 | 0.458 ± 0.099 | 1.736 ± 0.118 | 1.207 ± 0.221 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 1 | `2048x2048` | 1.369 ± 0.057 | 1.381 ± 0.031 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 0.438 ± 0.033 | 0.449 ± 0.110 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 1 | `8388608` | 37.662 ± 0.222 | - | 37.544 ± 0.783 | 56.802 ± 1.840 | 71.578 ± 2.961 | 70.016 ± 18.183 | 79.446 ± 7.381 |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 18.581 ± 0.352 | - | 18.535 ± 0.052 | 20.526 ± 0.419 | 37.725 ± 1.537 | 72.331 ± 10.520 | 33.294 ± 10.971 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 1 | `33554432` | 145.918 ± 2.171 | - | 148.204 ± 9.039 | 145.798 ± 5.530 | 249.132 ± 5.903 | 267.872 ± 7.297 | 267.865 ± 7.102 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 46.835 ± 0.775 | - | 46.092 ± 1.227 | 47.369 ± 1.075 | 128.054 ± 1.982 | 266.349 ± 2.852 | 108.935 ± 28.787 |
| cpu/elementwise_reduction | `select` | f64 | 1 | `33554432` | 136.342 ± 8.932 | - | 143.132 ± 8.753 | 139.394 ± 10.559 | 157.475 ± 2.018 | 159.988 ± 30.839 | - |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 47.920 ± 0.376 | - | 48.125 ± 2.149 | 52.577 ± 0.541 | 81.213 ± 16.118 | 159.149 ± 5.026 | - |
| cpu/elementwise_reduction | `sign` | f64 | 1 | `33554432` | 129.558 ± 9.228 | - | 134.596 ± 10.897 | 130.223 ± 7.165 | 136.126 ± 3.385 | 146.879 ± 1.968 | 156.074 ± 21.703 |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 41.644 ± 4.894 | - | 40.804 ± 0.701 | 41.608 ± 18.196 | 66.402 ± 1.184 | 144.455 ± 30.418 | 62.921 ± 7.818 |
| cpu/elementwise_reduction | `sin` | f64 | 1 | `8388608` | 24.461 ± 0.084 | - | 24.880 ± 0.024 | 56.972 ± 2.321 | 108.455 ± 0.291 | 74.787 ± 10.215 | 87.211 ± 10.773 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 10.253 ± 0.055 | - | 10.267 ± 0.562 | 22.363 ± 0.347 | 54.819 ± 0.603 | 77.359 ± 10.393 | 39.471 ± 10.551 |
| cpu/elementwise_reduction | `sqrt` | f64 | 1 | `33554432` | 135.299 ± 1.853 | - | 135.517 ± 7.315 | 188.545 ± 1.593 | 134.456 ± 6.721 | 217.489 ± 6.677 | 224.132 ± 26.860 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 44.964 ± 0.204 | - | 44.754 ± 0.769 | 69.001 ± 0.667 | 69.790 ± 2.282 | 217.229 ± 4.190 | 93.504 ± 1.985 |
| cpu/elementwise_reduction | `sub` | f64 | 1 | `33554432` | 136.061 ± 8.506 | - | 139.299 ± 8.056 | 133.591 ± 5.660 | 138.788 ± 2.924 | 154.452 ± 5.873 | 173.765 ± 20.377 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 45.556 ± 0.742 | - | 44.081 ± 0.580 | 45.523 ± 0.509 | 72.555 ± 2.015 | 152.864 ± 4.462 | 69.113 ± 0.550 |
| cpu/elementwise_reduction | `tanh` | f64 | 1 | `8388608` | 51.192 ± 0.110 | - | 51.743 ± 0.083 | 75.832 ± 1.702 | 40.652 ± 1.004 | 82.308 ± 13.858 | 101.276 ± 20.323 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 20.493 ± 0.074 | - | 20.529 ± 0.145 | 28.687 ± 0.096 | 20.853 ± 0.218 | 81.213 ± 12.682 | 35.689 ± 20.207 |
| cpu/elementwise_reduction | `where_select` | f64 | 1 | `33554432` | 137.136 ± 9.563 | 140.772 ± 8.342 | unsupported | 150.059 ± 10.365 | 155.179 ± 0.532 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 47.900 ± 1.475 | 47.615 ± 1.403 | unsupported | 52.690 ± 0.810 | 81.014 ± 1.460 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 1 | `1048576+1048576` | 0.952 ± 0.140 | - | 0.904 ± 0.190 | 0.806 ± 0.045 | 0.968 ± 0.261 | 7.680 ± 4.310 | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 0.392 ± 0.100 | - | 0.417 ± 0.188 | 0.408 ± 0.063 | 0.906 ± 0.081 | 8.242 ± 4.358 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 1 | `4194304 -> 2097152` | 1.091 ± 0.243 | - | 0.945 ± 0.358 | 0.997 ± 0.135 | 1.202 ± 0.242 | 8.025 ± 4.229 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 0.471 ± 0.212 | - | 0.578 ± 0.119 | 0.356 ± 0.060 | 0.661 ± 0.130 | 8.459 ± 4.401 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 1 | `2097152` | 1.350 ± 0.150 | - | unsupported | 1.291 ± 0.058 | 1.383 ± 0.172 | 8.165 ± 3.396 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 0.751 ± 0.191 | - | unsupported | 0.738 ± 0.066 | 0.931 ± 0.094 | 2.730 ± 5.113 | - |
| cpu/indexing_layout | `gather` | f64 | 1 | `262144` | 0.408 ± 0.099 | - | 0.480 ± 0.033 | 0.694 ± 0.019 | 0.451 ± 0.024 | 1.167 ± 0.106 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.376 ± 0.131 | - | 0.417 ± 0.029 | 0.344 ± 0.015 | 0.383 ± 0.067 | 1.264 ± 0.098 | - |
| cpu/indexing_layout | `pad` | f64 | 1 | `2097152` | 1.121 ± 0.176 | - | 1.137 ± 0.240 | 1.190 ± 0.263 | 1.039 ± 0.026 | - | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 0.465 ± 0.183 | - | 0.457 ± 0.113 | 0.593 ± 0.139 | 1.056 ± 0.014 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 1 | `2097152` | 0.947 ± 0.147 | - | 1.130 ± 0.044 | 0.804 ± 0.132 | 0.921 ± 0.253 | 1.555 ± 10.889 | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 0.361 ± 0.052 | - | 0.437 ± 0.067 | 0.340 ± 0.116 | 0.811 ± 0.165 | 8.842 ± 8.459 | - |
| cpu/indexing_layout | `scatter` | f64 | 1 | `262144` | 0.789 ± 0.007 | - | 0.929 ± 0.085 | 0.492 ± 0.013 | 0.480 ± 0.026 | 1.426 ± 0.127 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 1.197 ± 0.019 | - | 1.345 ± 0.040 | 0.630 ± 0.009 | 0.465 ± 0.040 | 1.498 ± 0.064 | - |
| cpu/indexing_layout | `slice` | f64 | 1 | `4194304 -> 2096128` | 1.705 ± 0.067 | - | 0.002 ± 0.000 | 1.898 ± 0.072 | 1.413 ± 0.055 | 9.306 ± 1.699 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 0.687 ± 0.087 | - | 0.003 ± 0.000 | 0.762 ± 0.107 | 1.152 ± 0.036 | 9.601 ± 2.438 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x2x2` | 0.076 ± 0.001 | - | 0.078 ± 0.000 | 0.075 ± 0.000 | 0.094 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x4x4` | 0.132 ± 0.002 | - | 0.136 ± 0.001 | 0.125 ± 0.004 | 0.170 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x8x8` | 0.261 ± 0.002 | - | 0.260 ± 0.011 | 0.277 ± 0.011 | 0.341 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x128x128` | 0.050 ± 0.000 | - | 0.053 ± 0.000 | 0.147 ± 0.001 | 0.120 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.033 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.014 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | 0.052 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x128x128` | 0.413 ± 0.014 | - | 0.406 ± 0.006 | 1.158 ± 0.012 | 0.678 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x32x32` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | 0.039 ± 0.000 | 0.060 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.060 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.077 ± 0.002 | - | 0.119 ± 0.002 | 0.086 ± 2.044 | 0.096 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.134 ± 0.002 | - | 0.214 ± 0.018 | 0.124 ± 0.001 | 0.150 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.261 ± 0.013 | - | 0.378 ± 0.012 | 0.339 ± 0.013 | 0.374 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.061 ± 0.000 | - | 0.098 ± 0.002 | 0.180 ± 0.002 | 0.136 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.000 | 0.020 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.002 ± 0.001 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.235 ± 0.023 | - | 0.274 ± 0.021 | 1.373 ± 0.030 | 1.120 ± 0.113 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.007 ± 0.001 | 0.010 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.019 ± 0.000 | - | 0.037 ± 0.002 | 0.059 ± 0.002 | 0.071 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.007 ± 0.001 | 0.010 ± 0.000 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.004 ± 0.000 | - | 0.008 ± 0.001 | 0.012 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x2x2` | 0.555 ± 0.018 | - | 0.565 ± 0.025 | 0.727 ± 0.034 | 0.940 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x4x4` | 2.141 ± 0.016 | - | 2.143 ± 0.014 | 2.155 ± 0.010 | 2.768 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x8x8` | 6.621 ± 0.029 | - | 6.655 ± 0.012 | 6.544 ± 0.021 | 8.979 ± 0.085 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x128x128` | 2.433 ± 0.025 | - | 2.419 ± 0.012 | 3.224 ± 0.016 | 2.648 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x32x32` | 0.103 ± 0.008 | - | 0.106 ± 0.002 | 0.125 ± 0.033 | 0.160 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.003 | 0.025 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x8x8` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.001 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x8x8` | 0.021 ± 0.000 | - | 0.023 ± 0.000 | 0.030 ± 0.001 | 0.109 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.001 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x4x4` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | 0.018 ± 0.001 | 0.034 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x8x8` | 0.027 ± 0.000 | - | 0.030 ± 0.000 | 0.036 ± 0.003 | 0.105 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x128x128` | 19.480 ± 0.186 | - | 19.352 ± 0.173 | 25.661 ± 0.180 | 20.529 ± 0.099 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x32x32` | 0.825 ± 0.004 | - | 0.830 ± 0.028 | 0.875 ± 0.002 | 0.965 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x4x4` | 0.018 ± 0.000 | - | 0.021 ± 0.000 | 0.026 ± 0.001 | 0.046 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x8x8` | 0.053 ± 0.004 | - | 0.056 ± 0.002 | 0.061 ± 0.001 | 0.116 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.561 ± 0.021 | - | 0.875 ± 0.003 | 0.740 ± 0.406 | 0.913 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 0.873 ± 0.036 | - | 0.879 ± 1.811 | 2.186 ± 0.037 | 2.544 ± 0.080 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 2.494 ± 0.011 | - | 2.500 ± 0.022 | 11.962 ± 2.653 | 5.929 ± 0.149 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 2.427 ± 0.009 | - | 2.430 ± 0.060 | 2.274 ± 0.078 | 3.381 ± 0.634 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.002 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.105 ± 0.005 | - | 0.158 ± 0.003 | 0.178 ± 0.008 | 0.171 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | 0.026 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.009 ± 0.008 | - | 0.017 ± 0.001 | 0.017 ± 0.002 | 0.033 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.001 | 0.016 ± 0.001 | 0.035 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.009 ± 0.000 | - | 0.016 ± 0.000 | 0.016 ± 0.001 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.022 ± 0.000 | - | 0.033 ± 0.003 | 0.030 ± 0.007 | 0.074 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.010 ± 0.001 | 0.017 ± 0.003 | 0.025 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.011 ± 0.000 | - | 0.019 ± 0.004 | 0.018 ± 0.001 | 0.037 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.028 ± 0.000 | - | 0.043 ± 0.003 | 0.072 ± 0.031 | 0.085 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 8.256 ± 0.132 | - | 8.246 ± 0.044 | 17.930 ± 0.207 | 32.592 ± 7.243 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | 0.013 ± 0.000 | 0.021 ± 0.004 | 0.034 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.348 ± 0.016 | - | 0.356 ± 0.014 | 1.257 ± 0.013 | 2.599 ± 1.195 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.019 ± 0.000 | - | 0.031 ± 0.003 | 0.027 ± 0.004 | 0.046 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.054 ± 0.001 | - | 0.081 ± 0.005 | 0.061 ± 0.003 | 0.114 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x2x2` | 0.497 ± 0.020 | - | 0.497 ± 0.011 | 0.512 ± 0.012 | 0.483 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x4x4` | 1.935 ± 0.007 | - | 1.947 ± 0.008 | 1.956 ± 0.005 | 1.997 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x8x8` | 6.294 ± 0.012 | - | 6.329 ± 0.012 | 5.777 ± 0.121 | 6.542 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x128x128` | 1.699 ± 0.008 | - | 1.662 ± 0.031 | 1.341 ± 0.013 | 1.471 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x32x32` | 0.083 ± 0.001 | - | 0.087 ± 0.009 | 0.089 ± 0.004 | 0.162 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.027 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.000 | 0.034 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x8x8` | 0.020 ± 0.000 | - | 0.022 ± 0.000 | 0.026 ± 0.001 | 0.041 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x8x8` | 0.026 ± 0.000 | - | 0.028 ± 0.000 | 0.032 ± 0.001 | 0.048 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x128x128` | 13.495 ± 0.120 | - | 13.641 ± 0.079 | 10.555 ± 0.046 | 11.547 ± 0.337 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.000 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x32x32` | 0.663 ± 0.012 | - | 0.676 ± 0.014 | 0.628 ± 0.016 | 0.740 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x4x4` | 0.016 ± 0.000 | - | 0.019 ± 0.000 | 0.024 ± 0.002 | 0.043 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x8x8` | 0.051 ± 0.000 | - | 0.053 ± 0.001 | 0.053 ± 0.000 | 0.117 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.494 ± 0.007 | - | 0.808 ± 0.004 | 0.795 ± 0.065 | 0.447 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 1.980 ± 0.007 | - | 1.967 ± 0.019 | 1.937 ± 0.003 | 1.287 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 2.313 ± 0.019 | - | 2.325 ± 0.010 | 8.601 ± 4.744 | 3.703 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 1.743 ± 0.013 | - | 1.681 ± 0.214 | 1.370 ± 0.082 | 1.801 ± 0.104 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.008 ± 0.001 | 0.012 ± 0.001 | 0.022 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.085 ± 0.000 | - | 0.126 ± 0.003 | 0.137 ± 0.007 | 0.154 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.016 ± 0.001 | 0.015 ± 0.001 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.001 | 0.014 ± 0.005 | 0.023 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.008 ± 0.006 | - | 0.015 ± 0.000 | 0.015 ± 0.001 | 0.027 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.021 ± 0.003 | - | 0.032 ± 0.003 | 0.026 ± 0.001 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.010 ± 0.001 | 0.015 ± 0.003 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.018 ± 0.000 | 0.017 ± 0.001 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.027 ± 0.001 | - | 0.040 ± 0.001 | 0.031 ± 0.001 | 0.048 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 5.287 ± 0.072 | - | 5.656 ± 0.041 | 21.659 ± 2.391 | 14.982 ± 1.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.018 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.272 ± 0.015 | - | 0.282 ± 0.015 | 0.934 ± 0.015 | 0.516 ± 0.147 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.017 ± 0.000 | - | 0.028 ± 0.001 | 0.024 ± 0.000 | 0.039 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.052 ± 0.002 | - | 0.076 ± 0.002 | 0.053 ± 0.001 | 0.090 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x2x2` | 0.341 ± 0.011 | - | 0.341 ± 0.008 | 0.236 ± 0.012 | 0.463 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x4x4` | 1.606 ± 0.319 | - | 1.593 ± 0.014 | 0.952 ± 0.002 | 1.951 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x8x8` | 4.926 ± 0.052 | - | 4.894 ± 0.007 | 2.966 ± 0.090 | 6.412 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x128x128` | 0.882 ± 0.006 | - | 0.898 ± 0.019 | 0.551 ± 0.014 | 1.454 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.010 ± 0.001 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x32x32` | 0.061 ± 0.001 | - | 0.063 ± 0.000 | 0.042 ± 0.002 | 0.164 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | 0.027 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.011 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.003 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | 0.020 ± 0.003 | 0.041 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.000 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x8x8` | 0.020 ± 0.000 | - | 0.022 ± 0.000 | 0.022 ± 0.000 | 0.040 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x128x128` | 7.038 ± 0.012 | - | 7.130 ± 0.046 | 4.277 ± 0.031 | 11.137 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.021 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x32x32` | 0.487 ± 0.022 | - | 0.482 ± 0.013 | 0.245 ± 0.003 | 0.732 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.002 | 0.017 ± 0.000 | 0.037 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x8x8` | 0.039 ± 0.000 | - | 0.041 ± 0.000 | 0.032 ± 0.001 | 0.086 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.362 ± 0.053 | - | 0.590 ± 0.021 | 0.407 ± 0.023 | 0.438 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 1.569 ± 0.015 | - | 1.580 ± 0.444 | 0.953 ± 0.004 | 1.285 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 1.727 ± 0.017 | - | 1.730 ± 0.012 | 3.664 ± 0.008 | 3.668 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 0.918 ± 0.004 | - | 1.161 ± 0.141 | 0.700 ± 0.016 | 1.951 ± 0.440 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.063 ± 0.001 | - | 0.084 ± 0.003 | 0.056 ± 0.003 | 0.114 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.008 ± 0.001 | 0.016 ± 0.001 | 0.017 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.013 ± 0.000 | 0.012 ± 0.001 | 0.026 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.008 ± 0.001 | 0.015 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.018 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.016 ± 0.000 | - | 0.025 ± 0.001 | 0.019 ± 0.003 | 0.034 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.016 ± 0.001 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.014 ± 0.000 | 0.020 ± 0.004 | 0.029 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.021 ± 0.000 | - | 0.031 ± 0.002 | 0.022 ± 0.001 | 0.050 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 2.458 ± 0.009 | - | 2.462 ± 0.016 | 5.299 ± 0.095 | 13.429 ± 1.389 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.017 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.176 ± 0.002 | - | 0.182 ± 0.017 | 0.320 ± 0.013 | 0.429 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.014 ± 0.001 | - | 0.023 ± 0.000 | 0.024 ± 0.003 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.040 ± 0.000 | - | 0.056 ± 0.002 | 0.033 ± 0.004 | 0.073 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x2x2` | 0.123 ± 0.001 | - | 0.129 ± 0.002 | 0.190 ± 0.014 | 0.123 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x4x4` | 0.262 ± 0.028 | - | 0.265 ± 0.010 | 0.266 ± 0.029 | 0.209 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x8x8` | 0.725 ± 0.012 | - | 0.700 ± 0.006 | 0.544 ± 0.021 | 0.584 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x128x128` | 0.133 ± 0.001 | - | 0.135 ± 0.005 | 0.175 ± 0.005 | 0.234 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x32x32` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.025 ± 0.001 | 0.059 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x64x24` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.028 ± 0.003 | 0.096 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.000 | 0.028 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.016 ± 0.001 | 0.021 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.017 ± 0.000 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.000 | 0.063 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.016 ± 0.000 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.016 ± 0.005 | 0.024 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.033 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x128x128` | 1.015 ± 0.003 | - | 1.001 ± 0.003 | 1.300 ± 0.041 | 1.292 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.016 ± 0.004 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x32x32` | 0.061 ± 0.004 | - | 0.063 ± 0.001 | 0.087 ± 0.004 | 0.122 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.001 | 0.029 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.020 ± 0.002 | 0.044 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.125 ± 0.001 | - | 0.239 ± 0.014 | 0.171 ± 0.006 | 0.146 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.275 ± 0.012 | - | 0.477 ± 0.009 | 0.233 ± 0.014 | 0.226 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.339 ± 0.018 | - | 0.352 ± 0.013 | 0.403 ± 0.019 | 0.640 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.211 ± 0.008 | - | 0.219 ± 0.014 | 0.225 ± 0.019 | 0.210 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.024 ± 0.003 | 0.019 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.011 ± 0.000 | - | 0.021 ± 0.001 | 0.039 ± 0.001 | 0.041 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.024 ± 0.004 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.013 ± 0.007 | - | 0.024 ± 0.001 | 0.042 ± 0.001 | 0.055 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.024 ± 0.002 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.026 ± 0.001 | 0.026 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.026 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.029 ± 0.007 | 0.027 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.008 ± 0.001 | 0.026 ± 0.001 | 0.023 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.026 ± 0.007 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.029 ± 0.001 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.504 ± 0.013 | - | 0.528 ± 1.336 | 0.715 ± 0.030 | 0.996 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.028 ± 0.000 | 0.022 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.063 ± 0.002 | - | 0.112 ± 0.001 | 0.080 ± 0.001 | 0.168 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.029 ± 0.000 | 0.027 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.009 ± 0.007 | - | 0.017 ± 0.000 | 0.032 ± 0.003 | 0.049 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x2x2` | 0.236 ± 0.011 | - | 0.240 ± 0.021 | 0.223 ± 0.011 | 0.321 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x4x4` | 0.661 ± 0.021 | - | 0.670 ± 0.013 | 0.534 ± 0.013 | 0.862 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x8x8` | 2.081 ± 0.007 | - | 2.088 ± 0.005 | 1.365 ± 0.045 | 2.306 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x128x128` | 0.481 ± 0.013 | - | 0.489 ± 0.032 | 0.574 ± 0.008 | 0.665 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x32x32` | 0.029 ± 0.000 | - | 0.032 ± 0.000 | 0.027 ± 0.000 | 0.088 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x64x24` | 0.026 ± 0.000 | - | 0.029 ± 0.000 | 0.029 ± 0.001 | 0.086 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x8x8` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.000 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x128x128` | 3.808 ± 0.014 | - | 3.803 ± 0.081 | 4.453 ± 0.011 | 4.737 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x32x32` | 0.220 ± 0.007 | - | 0.227 ± 0.004 | 0.175 ± 0.006 | 0.236 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x8x8` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.016 ± 0.000 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.233 ± 0.019 | - | 0.377 ± 0.011 | 0.323 ± 0.009 | 0.322 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.686 ± 0.012 | - | 1.019 ± 0.002 | 0.763 ± 0.010 | 0.861 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.871 ± 0.018 | - | 0.876 ± 0.005 | 2.029 ± 0.013 | 1.386 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.481 ± 0.013 | - | 0.769 ± 0.013 | 0.516 ± 0.021 | 0.996 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.031 ± 0.001 | - | 0.052 ± 0.002 | 0.045 ± 0.005 | 0.054 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.008 ± 0.001 | 0.011 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.027 ± 0.004 | - | 0.048 ± 0.003 | 0.047 ± 0.002 | 0.054 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.000 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.000 | 0.021 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.000 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.013 ± 0.005 | - | 0.016 ± 0.000 | 0.016 ± 0.000 | 0.030 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.008 ± 0.001 | 0.011 ± 0.000 | 0.021 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.013 ± 0.000 | 0.028 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.011 ± 0.007 | - | 0.019 ± 0.001 | 0.018 ± 0.000 | 0.037 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 1.825 ± 0.024 | - | 1.862 ± 0.051 | 3.851 ± 0.067 | 8.382 ± 1.452 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.118 ± 0.006 | - | 0.123 ± 0.005 | 0.292 ± 0.013 | 0.215 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.013 ± 0.004 | - | 0.014 ± 0.000 | 0.016 ± 0.000 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.019 ± 0.000 | - | 0.031 ± 0.001 | 0.026 ± 0.000 | 0.048 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.186 ± 0.002 | - | 0.139 ± 0.005 | 0.098 ± 0.004 | 0.280 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.282 ± 0.012 | - | 0.258 ± 0.003 | 0.142 ± 0.003 | 0.365 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.731 ± 0.013 | - | 0.724 ± 0.051 | 0.406 ± 0.012 | 0.786 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x128x128,rhs=1` | 0.097 ± 0.002 | - | 0.112 ± 0.040 | 0.146 ± 0.002 | 0.178 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x32x32,rhs=1` | 0.008 ± 0.000 | - | 0.013 ± 0.003 | 0.030 ± 0.001 | 0.052 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.005 | 0.017 ± 0.001 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.022 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.020 ± 0.003 | 0.026 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.020 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.018 ± 0.001 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.020 ± 0.000 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x128x128,rhs=1` | 0.743 ± 0.024 | - | 0.789 ± 0.019 | 1.019 ± 0.005 | 1.047 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.018 ± 0.000 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x32x32,rhs=1` | 0.048 ± 0.004 | - | 0.055 ± 0.000 | 0.081 ± 0.009 | 0.127 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.018 ± 0.000 | 0.021 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x8x8,rhs=1` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.021 ± 0.001 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.187 ± 0.002 | - | 0.253 ± 0.016 | 0.132 ± 0.001 | 0.274 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.293 ± 0.012 | - | 0.433 ± 0.011 | 0.174 ± 0.001 | 0.391 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.380 ± 0.022 | - | 0.393 ± 0.024 | 0.388 ± 0.014 | 0.851 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.150 ± 0.002 | - | 0.179 ± 0.073 | 0.205 ± 0.004 | 0.174 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.027 ± 0.005 | 0.016 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.009 ± 0.000 | - | 0.023 ± 0.005 | 0.044 ± 0.005 | 0.056 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.013 ± 0.000 | 0.027 ± 0.002 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.014 ± 0.001 | 0.027 ± 0.004 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.013 ± 0.000 | 0.026 ± 0.003 | 0.018 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.004 ± 0.004 | - | 0.014 ± 0.000 | 0.027 ± 0.003 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.008 ± 0.000 | - | 0.016 ± 0.000 | 0.029 ± 0.002 | 0.026 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.013 ± 0.000 | 0.028 ± 0.004 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.007 ± 0.000 | - | 0.014 ± 0.000 | 0.027 ± 0.003 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.010 ± 0.001 | - | 0.017 ± 0.001 | 0.030 ± 0.004 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.360 ± 0.028 | - | 0.464 ± 0.009 | 0.582 ± 0.025 | 0.759 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.014 ± 0.000 | 0.029 ± 0.004 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.049 ± 0.002 | - | 0.089 ± 0.004 | 0.074 ± 0.002 | 0.150 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.009 ± 0.000 | - | 0.016 ± 0.000 | 0.030 ± 0.004 | 0.022 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.009 ± 0.007 | - | 0.022 ± 0.002 | 0.034 ± 0.003 | 0.033 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x2x2` | 1.185 ± 0.008 | - | 1.186 ± 0.005 | 1.548 ± 0.007 | 2.049 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x4x4` | 3.562 ± 0.012 | - | 3.585 ± 0.020 | 5.161 ± 0.056 | 5.112 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x8x8` | 11.044 ± 0.049 | - | 11.129 ± 0.130 | 15.997 ± 0.110 | 14.808 ± 0.809 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x128x128` | 4.241 ± 0.048 | - | 4.293 ± 0.051 | 5.663 ± 0.435 | 4.227 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.015 ± 0.000 | 0.037 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x32x32` | 0.176 ± 0.011 | - | 0.184 ± 0.003 | 0.245 ± 0.026 | 0.277 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.020 ± 0.001 | 0.038 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x64x24` | 0.154 ± 0.012 | - | 0.156 ± 0.005 | 0.209 ± 0.015 | 0.230 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x8x8` | 0.013 ± 0.000 | - | 0.016 ± 0.001 | 0.032 ± 0.006 | 0.054 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.002 | 0.019 ± 0.001 | 0.046 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x4x4` | 0.013 ± 0.001 | - | 0.015 ± 0.000 | 0.030 ± 0.001 | 0.051 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x8x8` | 0.034 ± 0.000 | - | 0.036 ± 0.002 | 0.064 ± 0.004 | 0.071 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.020 ± 0.001 | 0.051 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x4x4` | 0.016 ± 0.000 | - | 0.019 ± 0.002 | 0.034 ± 0.001 | 0.048 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x8x8` | 0.044 ± 0.000 | - | 0.047 ± 0.001 | 0.080 ± 0.004 | 0.086 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x128x128` | 34.033 ± 0.613 | - | 34.327 ± 0.286 | 44.261 ± 0.166 | 33.281 ± 0.210 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x2x2` | 0.012 ± 0.000 | - | 0.014 ± 0.003 | 0.025 ± 0.001 | 0.042 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x32x32` | 1.400 ± 0.012 | - | 1.404 ± 0.014 | 1.641 ± 0.012 | 1.593 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x4x4` | 0.030 ± 0.000 | - | 0.033 ± 0.001 | 0.056 ± 0.010 | 0.067 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x8x8` | 0.086 ± 0.001 | - | 0.089 ± 0.002 | 0.141 ± 0.003 | 0.161 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 1.197 ± 0.008 | - | 1.231 ± 0.770 | 1.509 ± 0.035 | 2.071 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 1.422 ± 0.015 | - | 1.446 ± 0.022 | 5.101 ± 0.026 | 2.797 ± 0.083 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 4.259 ± 1.082 | - | 4.287 ± 0.020 | 18.686 ± 0.106 | 7.783 ± 0.107 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 4.176 ± 0.034 | - | 4.285 ± 0.043 | 4.754 ± 0.050 | 5.081 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.019 ± 0.001 | 0.032 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.180 ± 0.004 | - | 0.272 ± 0.012 | 0.336 ± 0.021 | 0.267 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.007 ± 0.005 | - | 0.013 ± 0.001 | 0.021 ± 0.001 | 0.034 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.175 ± 0.046 | - | 0.230 ± 0.004 | 0.288 ± 0.014 | 0.245 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.014 ± 0.000 | - | 0.024 ± 0.001 | 0.034 ± 0.003 | 0.047 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.007 ± 0.000 | - | 0.014 ± 0.002 | 0.025 ± 0.004 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.014 ± 0.001 | - | 0.023 ± 0.001 | 0.030 ± 0.001 | 0.044 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.035 ± 0.000 | - | 0.054 ± 0.003 | 0.064 ± 0.005 | 0.075 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.008 ± 0.000 | - | 0.015 ± 0.000 | 0.027 ± 0.002 | 0.034 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.017 ± 0.001 | - | 0.029 ± 0.003 | 0.036 ± 0.005 | 0.051 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.045 ± 0.000 | - | 0.071 ± 0.002 | 0.080 ± 0.004 | 0.090 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 15.745 ± 0.415 | - | 15.836 ± 0.222 | 37.023 ± 1.327 | 110.972 ± 69.990 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.012 ± 0.000 | - | 0.023 ± 0.001 | 0.036 ± 0.004 | 0.042 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 0.600 ± 0.015 | - | 0.605 ± 0.012 | 2.359 ± 0.010 | 1.185 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.031 ± 0.000 | - | 0.049 ± 0.003 | 0.056 ± 0.001 | 0.086 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.087 ± 0.002 | - | 0.133 ± 0.003 | 0.143 ± 0.007 | 0.181 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x2x2` | 0.979 ± 0.002 | - | 1.001 ± 0.023 | 1.100 ± 0.002 | 1.318 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x4x4` | 3.181 ± 0.006 | - | 3.185 ± 0.014 | 4.361 ± 0.007 | 4.044 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x8x8` | 10.440 ± 0.056 | - | 10.488 ± 0.048 | 13.892 ± 0.054 | 12.697 ± 0.076 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x128x128` | 2.294 ± 0.020 | - | 2.281 ± 0.095 | 2.486 ± 0.034 | 2.456 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.001 | 0.025 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x32x32` | 0.132 ± 0.002 | - | 0.133 ± 0.004 | 0.166 ± 0.006 | 0.243 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.017 ± 0.001 | 0.032 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x64x24` | 0.095 ± 0.004 | - | 0.097 ± 0.012 | 0.133 ± 0.008 | 0.193 ± 0.081 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x8x8` | 0.012 ± 0.000 | - | 0.015 ± 0.000 | 0.028 ± 0.001 | 0.037 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.016 ± 0.001 | 0.032 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.028 ± 0.001 | 0.037 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x8x8` | 0.032 ± 0.000 | - | 0.034 ± 0.003 | 0.052 ± 0.000 | 0.074 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.017 ± 0.004 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x4x4` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | 0.032 ± 0.003 | 0.042 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x8x8` | 0.042 ± 0.000 | - | 0.044 ± 0.002 | 0.065 ± 0.002 | 0.074 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x128x128` | 18.414 ± 0.200 | - | 18.055 ± 0.069 | 19.495 ± 0.220 | 19.310 ± 0.434 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x2x2` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.021 ± 0.000 | 0.043 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x32x32` | 1.041 ± 0.003 | - | 1.034 ± 0.002 | 1.158 ± 0.006 | 1.190 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x4x4` | 0.027 ± 0.000 | - | 0.030 ± 0.006 | 0.047 ± 0.000 | 0.058 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x8x8` | 0.082 ± 0.000 | - | 0.085 ± 0.010 | 0.118 ± 0.003 | 0.169 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.989 ± 0.006 | - | 1.021 ± 0.609 | 1.046 ± 0.012 | 1.309 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 3.249 ± 0.062 | - | 3.257 ± 0.025 | 4.298 ± 0.055 | 2.125 ± 0.382 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 3.896 ± 0.010 | - | 3.907 ± 0.010 | 16.755 ± 0.065 | 6.393 ± 0.171 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 2.258 ± 0.015 | - | 2.246 ± 0.035 | 2.759 ± 0.025 | 3.152 ± 0.066 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.019 ± 0.004 | 0.032 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.133 ± 0.005 | - | 0.198 ± 0.013 | 0.250 ± 0.016 | 0.186 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.100 ± 0.021 | - | 0.150 ± 0.015 | 0.197 ± 0.018 | 0.165 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.013 ± 0.000 | - | 0.022 ± 0.003 | 0.029 ± 0.002 | 0.039 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.013 ± 0.001 | 0.022 ± 0.002 | 0.030 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.013 ± 0.000 | - | 0.022 ± 0.000 | 0.027 ± 0.001 | 0.038 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.033 ± 0.000 | - | 0.051 ± 0.003 | 0.053 ± 0.001 | 0.061 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.007 ± 0.000 | - | 0.014 ± 0.000 | 0.024 ± 0.002 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.016 ± 0.001 | - | 0.027 ± 0.000 | 0.031 ± 0.001 | 0.043 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.043 ± 0.000 | - | 0.066 ± 0.002 | 0.066 ± 0.001 | 0.074 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 8.113 ± 4.624 | - | 8.186 ± 0.094 | 21.608 ± 0.573 | 26.180 ± 4.983 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.011 ± 0.000 | - | 0.020 ± 0.000 | 0.030 ± 0.001 | 0.042 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 0.417 ± 0.014 | - | 0.426 ± 0.014 | 1.750 ± 0.010 | 0.666 ± 0.096 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.028 ± 0.000 | - | 0.045 ± 0.003 | 0.047 ± 0.002 | 0.061 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.084 ± 0.008 | - | 0.123 ± 0.002 | 0.118 ± 0.003 | 0.140 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x2x2` | 0.582 ± 0.007 | - | unsupported | 0.355 ± 0.014 | 0.749 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x4x4` | 1.954 ± 0.004 | - | unsupported | 1.932 ± 0.007 | 2.701 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x8x8` | 5.404 ± 0.032 | - | unsupported | 5.316 ± 0.028 | 6.796 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x128x128` | 1.206 ± 0.005 | - | unsupported | 1.139 ± 0.007 | 1.105 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x32x32` | 0.058 ± 0.001 | - | unsupported | 0.064 ± 0.002 | 0.073 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | 0.011 ± 0.001 | 0.018 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x64x24` | 0.047 ± 0.001 | - | unsupported | 0.054 ± 0.001 | 0.066 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | 0.015 ± 0.001 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | 0.011 ± 0.001 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | 0.016 ± 0.001 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x8x8` | 0.017 ± 0.000 | - | unsupported | 0.048 ± 0.025 | 0.035 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | 0.011 ± 0.002 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | 0.017 ± 0.001 | 0.026 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x8x8` | 0.022 ± 0.000 | - | unsupported | 0.031 ± 0.000 | 0.042 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x128x128` | 9.685 ± 0.094 | - | unsupported | 8.929 ± 0.032 | 8.861 ± 0.203 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | unsupported | 0.012 ± 0.000 | 0.025 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x32x32` | 0.452 ± 0.008 | - | unsupported | 0.424 ± 0.012 | 0.471 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x4x4` | 0.016 ± 0.000 | - | unsupported | 0.025 ± 0.001 | 0.036 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x8x8` | 0.043 ± 0.000 | - | unsupported | 0.052 ± 0.008 | 0.068 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.588 ± 0.012 | - | unsupported | 0.583 ± 0.011 | 0.771 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 1.973 ± 0.034 | - | unsupported | 1.933 ± 0.017 | 1.408 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 1.953 ± 0.002 | - | unsupported | 7.727 ± 0.041 | 3.507 ± 0.190 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 1.462 ± 0.263 | - | unsupported | 1.455 ± 0.011 | 1.458 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.005 ± 0.001 | - | unsupported | 0.014 ± 0.002 | 0.015 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.078 ± 0.003 | - | unsupported | 0.066 ± 0.030 | 0.073 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | 0.017 ± 0.004 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.069 ± 0.003 | - | unsupported | 0.079 ± 0.004 | 0.081 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | 0.015 ± 0.002 | 0.028 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | unsupported | 0.016 ± 0.002 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | unsupported | 0.024 ± 0.004 | 0.024 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.018 ± 0.000 | - | unsupported | 0.027 ± 0.001 | 0.051 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | 0.016 ± 0.001 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | unsupported | 0.025 ± 0.003 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.023 ± 0.000 | - | unsupported | 0.032 ± 0.007 | 0.053 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 3.227 ± 0.060 | - | unsupported | 11.184 ± 0.099 | 11.942 ± 0.360 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | unsupported | 0.018 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.170 ± 0.001 | - | unsupported | 0.426 ± 0.022 | 0.258 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.017 ± 0.003 | - | unsupported | 0.025 ± 0.001 | 0.038 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.044 ± 0.000 | - | unsupported | 0.051 ± 0.001 | 0.072 ± 0.005 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x16x16,rhs=1` | 1.465 ± 0.011 | - | unsupported | 0.965 ± 0.019 | 3.597 ± 0.114 | 2.667 ± 0.065 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x2x2,rhs=1` | 0.108 ± 0.001 | - | unsupported | 0.060 ± 0.003 | 0.108 ± 0.010 | 0.127 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x4x4,rhs=1` | 0.195 ± 0.017 | - | unsupported | 0.084 ± 0.003 | 0.205 ± 0.018 | 0.224 ± 0.019 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x8x8,rhs=1` | 0.501 ± 0.020 | - | unsupported | 0.242 ± 0.012 | 0.511 ± 0.023 | 0.750 ± 0.059 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.689 ± 0.015 | - | unsupported | 0.486 ± 0.013 | 1.105 ± 0.057 | 1.836 ± 0.956 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.194 ± 0.003 | - | unsupported | 0.063 ± 0.003 | 0.108 ± 0.007 | 0.093 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.332 ± 0.019 | - | unsupported | 0.082 ± 0.002 | 0.182 ± 0.007 | 0.177 ± 0.021 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.239 ± 0.014 | - | unsupported | 0.158 ± 0.009 | 0.529 ± 0.032 | 0.687 ± 0.038 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.574 ± 0.026 | - | unsupported | 0.375 ± 0.012 | 0.849 ± 0.008 | 0.461 ± 0.010 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.054 ± 0.000 | - | unsupported | 0.045 ± 0.001 | 0.211 ± 0.026 | 0.073 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.068 ± 0.000 | - | unsupported | 0.062 ± 0.004 | 0.247 ± 0.026 | 0.122 ± 0.017 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.212 ± 0.006 | - | unsupported | 0.167 ± 0.002 | 0.395 ± 0.023 | 0.233 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.327 ± 0.015 | - | unsupported | 0.562 ± 0.010 | 0.846 ± 0.026 | 0.407 ± 0.007 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.097 ± 0.001 | - | unsupported | 0.077 ± 0.003 | 0.204 ± 0.008 | 0.068 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.120 ± 0.001 | - | unsupported | 0.102 ± 0.001 | 0.246 ± 0.023 | 0.106 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.356 ± 0.012 | - | unsupported | 0.230 ± 0.017 | 0.384 ± 0.023 | 0.200 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.300 ± 0.026 | - | 0.296 ± 0.010 | 0.196 ± 0.012 | 0.385 ± 0.018 | 0.304 ± 0.019 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.039 ± 0.000 | - | 0.071 ± 0.028 | 0.073 ± 0.004 | 0.078 ± 0.010 | 0.058 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.079 ± 0.003 | - | 0.089 ± 0.005 | 0.087 ± 0.001 | 0.102 ± 0.007 | 0.090 ± 0.004 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.126 ± 0.001 | - | 0.125 ± 0.001 | 0.123 ± 0.005 | 0.173 ± 0.027 | 0.158 ± 0.004 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.139 ± 0.002 | - | 0.145 ± 0.001 | 0.259 ± 0.012 | 0.428 ± 0.046 | 0.251 ± 0.006 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.066 ± 0.002 | - | 0.072 ± 0.002 | 0.125 ± 0.002 | 0.080 ± 0.010 | 0.052 ± 0.004 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.047 ± 0.000 | - | 0.084 ± 0.003 | 0.144 ± 0.013 | 0.105 ± 0.001 | 0.077 ± 0.004 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.125 ± 0.002 | - | 0.208 ± 0.016 | 0.178 ± 0.002 | 0.193 ± 0.005 | 0.131 ± 0.001 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 1 | `1536x1536` | 40.750 ± 1.380 | - | 46.320 ± 1.350 | 62.131 ± 0.656 | 61.230 ± 0.225 | 53.973 ± 7.535 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 24.785 ± 0.275 | - | 22.731 ± 0.653 | 25.287 ± 0.669 | 59.985 ± 3.993 | 38.141 ± 7.268 | - |
| cpu/linalg_uncovered | `det` | f64 | 1 | `1024x1024` | 22.012 ± 0.232 | - | 21.218 ± 0.629 | 27.110 ± 0.612 | 21.983 ± 0.299 | 22.278 ± 6.211 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 17.497 ± 0.110 | - | 12.700 ± 0.432 | 11.320 ± 0.196 | 14.300 ± 0.407 | 12.657 ± 2.661 | - |
| cpu/linalg_uncovered | `eig` | f64 | 1 | `160x160` | 7.187 ± 0.079 | - | 7.179 ± 0.017 | 8.016 ± 0.074 | 8.031 ± 0.134 | 8.013 ± 0.132 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 9.900 ± 0.025 | - | 9.935 ± 0.086 | 10.614 ± 0.081 | 11.731 ± 0.277 | 11.845 ± 0.035 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 1 | `192x192` | 8.769 ± 0.033 | - | 8.802 ± 0.016 | 8.799 ± 0.019 | 9.592 ± 0.064 | 9.150 ± 0.151 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 12.768 ± 0.239 | - | 12.789 ± 0.041 | 11.924 ± 0.554 | 14.275 ± 0.082 | 13.866 ± 0.089 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 1 | `512x512` | 19.708 ± 0.277 | - | 20.002 ± 0.403 | 19.689 ± 0.183 | 40.289 ± 0.345 | 14.630 ± 0.576 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 19.951 ± 0.341 | - | 19.815 ± 0.099 | 15.595 ± 0.666 | 32.702 ± 0.573 | 12.516 ± 0.732 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `256x128` | 0.341 ± 0.005 | 0.353 ± 0.008 | unsupported | 0.623 ± 0.005 | 0.762 ± 0.026 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `768x384` | 6.406 ± 0.136 | 6.527 ± 0.104 | unsupported | 8.857 ± 0.091 | 9.844 ± 0.041 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.358 ± 0.002 | 0.383 ± 0.067 | unsupported | 0.521 ± 0.005 | 1.251 ± 0.109 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 4.125 ± 0.159 | 4.175 ± 1.045 | unsupported | 5.696 ± 0.078 | 9.663 ± 0.294 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 1 | `768x768` | 32.795 ± 0.198 | - | 33.333 ± 0.410 | 45.399 ± 16.957 | 32.879 ± 0.641 | 28.240 ± 2.932 | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 19.386 ± 0.498 | - | 18.473 ± 0.449 | 22.160 ± 0.250 | 20.466 ± 0.379 | 16.649 ± 0.233 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 1 | `768x384,rhs=16` | - | 15.966 ± 0.269 | 15.531 ± 0.197 | 9.258 ± 0.120 | 57.727 ± 0.291 | 9.825 ± 0.296 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 10.645 ± 0.197 | 10.415 ± 0.081 | 6.592 ± 0.095 | 55.445 ± 3.036 | 8.863 ± 0.048 | - |
| cpu/linalg_uncovered | `lu` | f64 | 1 | `1024x1024` | 23.180 ± 0.474 | - | 23.397 ± 0.243 | 34.396 ± 1.165 | 32.104 ± 0.978 | 24.609 ± 16.595 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 17.553 ± 0.266 | - | 17.471 ± 0.452 | 16.356 ± 0.199 | 26.452 ± 0.287 | 31.350 ± 17.420 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 1 | `2048x2048` | 1.262 ± 0.145 | - | 1.321 ± 0.108 | 1.455 ± 0.071 | 21.348 ± 0.977 | 2.734 ± 0.016 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 0.458 ± 0.028 | - | 0.631 ± 0.173 | 1.481 ± 0.071 | 2.874 ± 0.464 | 2.717 ± 0.022 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 1 | `512x256` | 17.192 ± 0.351 | - | 17.806 ± 0.116 | 20.893 ± 0.514 | 20.289 ± 0.328 | 21.704 ± 1.473 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 19.247 ± 0.281 | - | 19.140 ± 0.180 | 16.983 ± 0.065 | 20.360 ± 1.133 | 19.910 ± 0.200 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 1 | `512x256` | 17.190 ± 0.166 | - | 17.496 ± 0.401 | 20.872 ± 0.448 | 20.362 ± 0.733 | 19.723 ± 0.249 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 19.469 ± 0.633 | - | 19.162 ± 0.369 | 17.004 ± 0.283 | 20.576 ± 0.546 | 19.936 ± 2.104 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `256x128` | 1.098 ± 0.040 | 1.003 ± 0.011 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `768x384` | 23.194 ± 1.475 | 23.263 ± 0.119 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 1.112 ± 0.028 | 1.021 ± 0.014 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 13.587 ± 0.602 | 14.439 ± 0.783 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `256x128` | 1.134 ± 0.041 | 1.122 ± 0.006 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `768x384` | 21.891 ± 0.435 | 21.305 ± 0.440 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 1.088 ± 0.024 | 0.988 ± 0.007 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 13.734 ± 0.503 | 14.211 ± 0.771 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 1 | `1024x1024` | 22.870 ± 0.399 | - | 22.058 ± 0.728 | 27.278 ± 0.545 | 22.079 ± 0.451 | 21.027 ± 0.431 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 17.332 ± 0.222 | - | 12.815 ± 0.449 | 11.631 ± 0.312 | 14.359 ± 0.793 | 12.626 ± 3.850 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 1 | `768x384` | - | 55.113 ± 0.700 | 55.387 ± 0.881 | 63.065 ± 1.146 | 63.897 ± 0.267 | 67.489 ± 0.860 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 55.964 ± 0.915 | 55.054 ± 0.755 | 38.441 ± 0.661 | 52.277 ± 0.609 | 57.264 ± 3.756 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 1 | `4096x4096,rhs=64` | 36.733 ± 0.605 | - | 36.180 ± 0.802 | 30.776 ± 0.112 | 132.051 ± 10.403 | 30.315 ± 0.346 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 18.212 ± 0.218 | - | 17.935 ± 0.233 | 25.730 ± 2.651 | 119.355 ± 21.566 | 19.817 ± 0.402 | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | 0.140 ± 0.001 | 0.142 ± 0.001 | unsupported | 0.160 ± 0.029 | 0.147 ± 0.011 | - | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | 2.246 ± 0.007 | 2.223 ± 0.001 | unsupported | 2.496 ± 0.135 | 1.244 ± 0.078 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.081 ± 0.000 | 0.082 ± 0.000 | unsupported | 0.076 ± 0.004 | 0.048 ± 0.017 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 0.919 ± 0.040 | 0.914 ± 0.010 | unsupported | 1.016 ± 0.011 | 0.864 ± 0.423 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | 0.079 ± 0.000 | 0.079 ± 0.001 | unsupported | 0.144 ± 0.002 | 0.232 ± 0.004 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | 1.263 ± 0.011 | 1.257 ± 0.008 | unsupported | 1.793 ± 0.041 | 2.638 ± 0.027 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.047 ± 0.000 | 0.048 ± 0.001 | unsupported | 0.099 ± 0.003 | 0.160 ± 0.004 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 0.569 ± 0.002 | 0.571 ± 0.006 | unsupported | 0.750 ± 0.015 | 1.097 ± 0.024 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | 0.197 ± 0.000 | 0.198 ± 0.001 | unsupported | 0.287 ± 0.003 | 0.208 ± 0.009 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | 3.159 ± 0.009 | 3.129 ± 0.027 | unsupported | 4.446 ± 0.023 | 1.824 ± 0.061 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.086 ± 0.001 | 0.088 ± 0.009 | unsupported | 0.084 ± 0.001 | 0.147 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 1.189 ± 0.002 | 1.196 ± 0.018 | unsupported | 1.732 ± 0.022 | 0.985 ± 0.012 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `1024x64` | 0.065 ± 0.003 | 0.083 ± 0.008 | unsupported | 0.163 ± 0.003 | 0.182 ± 0.012 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `4096x256` | 0.698 ± 0.042 | 0.709 ± 0.096 | unsupported | 1.774 ± 0.033 | 1.914 ± 0.070 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.141 ± 0.003 | 0.176 ± 0.002 | unsupported | 0.041 ± 0.000 | 0.179 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 0.462 ± 0.007 | 0.532 ± 0.044 | unsupported | 0.361 ± 0.003 | 1.170 ± 0.164 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `1024x64` | 0.138 ± 0.009 | 0.149 ± 0.002 | unsupported | 0.140 ± 0.002 | 0.236 ± 0.023 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `4096x256` | 1.709 ± 0.036 | 1.778 ± 0.059 | unsupported | 2.093 ± 0.016 | 2.322 ± 0.090 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.209 ± 0.001 | 0.237 ± 0.002 | unsupported | 0.038 ± 0.001 | 0.210 ± 0.007 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 0.969 ± 0.029 | 1.022 ± 0.021 | unsupported | 0.486 ± 0.015 | 1.780 ± 0.183 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `1024x64` | 0.305 ± 0.004 | 0.328 ± 0.004 | unsupported | unsupported | 0.260 ± 0.003 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `4096x256` | 4.383 ± 0.036 | 4.514 ± 0.089 | unsupported | unsupported | 3.450 ± 0.201 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.366 ± 0.012 | 0.403 ± 0.006 | unsupported | unsupported | 0.248 ± 0.005 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 2.027 ± 0.035 | 2.123 ± 0.039 | unsupported | unsupported | 1.920 ± 0.061 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `1024x64` | 0.013 ± 0.000 | 0.017 ± 0.001 | unsupported | 0.013 ± 0.001 | 0.065 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `4096x256` | 0.110 ± 0.009 | 0.112 ± 0.002 | unsupported | 0.079 ± 0.015 | 0.220 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.029 ± 0.001 | 0.038 ± 0.003 | unsupported | 0.015 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.119 ± 0.004 | 0.112 ± 0.019 | unsupported | 0.079 ± 0.006 | 0.167 ± 0.020 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `1024x64` | 0.032 ± 0.006 | 0.045 ± 0.004 | unsupported | 0.110 ± 0.003 | 0.174 ± 0.019 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `4096x256` | 0.353 ± 0.015 | 0.393 ± 0.033 | unsupported | 1.389 ± 0.038 | 1.701 ± 0.064 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.077 ± 0.001 | 0.097 ± 0.003 | unsupported | 0.056 ± 0.003 | 0.159 ± 0.020 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 0.241 ± 0.009 | 0.283 ± 0.042 | unsupported | 0.281 ± 0.029 | 1.115 ± 0.043 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | 0.054 ± 0.000 | 0.055 ± 0.000 | unsupported | 0.121 ± 0.002 | 0.175 ± 0.003 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | 0.868 ± 0.007 | 0.882 ± 0.010 | unsupported | 1.816 ± 0.016 | 1.707 ± 0.007 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.036 ± 0.002 | 0.037 ± 0.000 | unsupported | 0.096 ± 0.001 | 0.133 ± 0.010 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.398 ± 0.003 | 0.399 ± 0.057 | unsupported | 0.717 ± 0.077 | 0.960 ± 0.035 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | 0.056 ± 0.001 | 0.057 ± 0.001 | unsupported | 0.123 ± 0.003 | 0.177 ± 0.002 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | 0.896 ± 0.004 | 0.905 ± 0.004 | unsupported | 1.870 ± 0.038 | 1.779 ± 0.065 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.037 ± 0.001 | 0.038 ± 0.003 | unsupported | 0.100 ± 0.002 | 0.137 ± 0.010 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 0.412 ± 0.003 | 0.415 ± 0.010 | unsupported | 0.729 ± 0.020 | 0.953 ± 0.018 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `1024x64` | 0.135 ± 0.003 | 0.152 ± 0.003 | unsupported | 0.144 ± 0.002 | 0.223 ± 0.016 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `4096x256` | 1.709 ± 0.011 | 1.799 ± 0.111 | unsupported | 1.240 ± 0.004 | 2.314 ± 0.081 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.207 ± 0.003 | 0.238 ± 0.005 | unsupported | 0.036 ± 0.000 | 0.201 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 0.999 ± 0.071 | 1.035 ± 0.029 | unsupported | 0.468 ± 0.002 | 1.303 ± 0.058 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | 0.183 ± 0.001 | 0.184 ± 0.001 | unsupported | 0.279 ± 0.003 | 0.318 ± 0.005 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | 2.926 ± 0.009 | 2.911 ± 0.009 | unsupported | 4.337 ± 0.021 | 4.039 ± 0.072 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.082 ± 0.001 | 0.083 ± 0.003 | unsupported | 0.202 ± 0.001 | 0.212 ± 0.003 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 1.134 ± 0.007 | 1.140 ± 0.042 | unsupported | 1.562 ± 0.009 | 2.055 ± 0.019 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `1024x64` | 0.769 ± 0.011 | 1.315 ± 0.014 | unsupported | 0.271 ± 0.002 | 0.217 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `4096x256` | 19.471 ± 0.173 | 28.803 ± 0.207 | unsupported | 5.939 ± 0.227 | 2.321 ± 0.029 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 1.019 ± 0.027 | 1.753 ± 0.030 | unsupported | 0.255 ± 0.005 | 0.153 ± 0.004 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 10.027 ± 0.487 | 22.632 ± 0.752 | unsupported | 2.289 ± 0.089 | 1.265 ± 0.029 | - | - |
| cpu/output_reuse | `add_into` | f64 | 1 | `33554432` | 29.706 ± 0.616 | - | unsupported | 27.050 ± 1.543 | - | 30.971 ± 0.350 | 38.575 ± 0.433 |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 22.468 ± 0.599 | - | unsupported | 22.760 ± 1.341 | - | 31.522 ± 1.847 | 21.603 ± 0.303 |
| cpu/output_reuse | `conj_into` | c64 | 1 | `16777216` | 21.462 ± 0.868 | - | unsupported | 23.506 ± 0.381 | - | 22.063 ± 0.743 | 23.371 ± 0.811 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 15.166 ± 0.486 | - | unsupported | 16.156 ± 0.710 | - | 20.880 ± 0.385 | 15.709 ± 0.330 |
| cpu/output_reuse | `copy_read_into` | f64 | 1 | `33554432` | 14.570 ± 0.399 | - | unsupported | 23.620 ± 0.736 | - | 13.008 ± 0.274 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 16.619 ± 0.490 | - | unsupported | 16.250 ± 0.838 | - | 13.291 ± 0.727 | - |
| cpu/output_reuse | `div_into` | f64 | 1 | `33554432` | 28.135 ± 1.138 | - | unsupported | 26.686 ± 2.585 | - | 30.095 ± 1.203 | 38.538 ± 0.650 |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 22.595 ± 5.994 | - | unsupported | 23.059 ± 2.960 | - | 30.763 ± 0.713 | 21.878 ± 1.661 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 1 | `1024x1024` | 51.906 ± 0.832 | - | unsupported | 53.580 ± 0.341 | - | 48.027 ± 0.324 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 23.013 ± 0.130 | - | unsupported | 25.897 ± 0.470 | - | 23.484 ± 0.366 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 1 | `1024x1024` | 51.605 ± 1.224 | - | unsupported | 53.278 ± 0.571 | - | 47.710 ± 0.164 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 22.978 ± 0.151 | - | unsupported | 25.803 ± 0.533 | - | 23.199 ± 0.091 | - |
| cpu/output_reuse | `mul_into` | f64 | 1 | `33554432` | 30.123 ± 0.895 | - | unsupported | 27.497 ± 0.308 | - | 31.099 ± 1.501 | 38.416 ± 0.621 |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 22.478 ± 0.685 | - | unsupported | 22.469 ± 0.906 | - | 29.287 ± 0.626 | 22.387 ± 1.486 |
| cpu/output_reuse | `neg_into` | f64 | 1 | `33554432` | 21.475 ± 0.355 | - | unsupported | 21.451 ± 0.519 | - | 23.834 ± 0.517 | 27.899 ± 0.193 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 14.993 ± 0.798 | - | unsupported | 16.122 ± 1.541 | - | 24.285 ± 0.602 | 15.438 ± 1.069 |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `256x256,rhs=16` | 0.553 ± 0.004 | unsupported | unsupported | 0.903 ± 0.005 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `768x768,rhs=16` | 9.358 ± 0.176 | unsupported | unsupported | 12.978 ± 0.191 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 0.619 ± 0.002 | unsupported | unsupported | 0.612 ± 0.014 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 6.583 ± 0.085 | unsupported | unsupported | 6.875 ± 0.579 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 1 | `33554432` | 28.805 ± 1.120 | - | unsupported | 26.809 ± 1.742 | - | 30.508 ± 0.487 | 38.867 ± 1.004 |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 22.169 ± 0.884 | - | unsupported | 22.529 ± 0.636 | - | 30.263 ± 0.402 | 22.905 ± 3.067 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 1 | `8192x1 -> 8192x4096` | 110.883 ± 9.081 | - | 0.002 ± 0.000 | 113.170 ± 4.087 | 113.433 ± 6.293 | 139.551 ± 6.326 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 43.751 ± 0.593 | - | 0.003 ± 0.000 | 35.598 ± 0.297 | 56.643 ± 0.512 | 137.487 ± 7.611 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 1 | `33554432` | 66.228 ± 5.082 | - | 70.084 ± 4.880 | 69.291 ± 2.272 | 69.060 ± 3.941 | 77.959 ± 4.013 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 22.718 ± 0.307 | - | 22.626 ± 0.211 | 23.386 ± 0.353 | 36.376 ± 0.898 | 80.008 ± 5.477 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 1 | `8192 -> 8192x8192` | 218.062 ± 4.622 | - | 214.155 ± 0.900 | 219.720 ± 8.520 | 225.418 ± 6.584 | 253.477 ± 10.339 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 70.902 ± 1.260 | - | 71.290 ± 1.003 | 71.113 ± 0.414 | 112.427 ± 1.189 | 258.899 ± 9.747 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 1 | `8388608x2x2 -> 8388608x2` | 70.917 ± 3.507 | - | 69.159 ± 4.480 | 72.982 ± 5.886 | 68.443 ± 3.260 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 42.154 ± 1.496 | - | 42.431 ± 0.348 | 24.993 ± 1.397 | 36.652 ± 0.725 | - | - |
| cpu/structural_shape | `reshape` | f64 | 1 | `33554432 -> 8192x4096` | 141.859 ± 8.805 | - | 0.002 ± 0.000 | 127.666 ± 1.542 | 121.378 ± 5.408 | 158.066 ± 10.310 | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 41.028 ± 1.180 | - | 0.003 ± 0.000 | 41.135 ± 0.814 | 52.386 ± 9.597 | 163.181 ± 6.152 | - |
| cpu/structural_shape | `transpose` | f64 | 1 | `4096x4096` | 91.318 ± 4.451 | - | 0.002 ± 0.000 | 80.298 ± 1.238 | 84.424 ± 2.672 | 212.673 ± 1.164 | 133.441 ± 6.208 |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 29.763 ± 1.016 | - | 0.003 ± 0.000 | 80.317 ± 1.597 | 44.181 ± 1.540 | 213.837 ± 2.682 | 51.234 ± 0.995 |
| cpu/structural_shape | `tril` | f64 | 1 | `4096x4096` | 58.894 ± 2.482 | - | 61.057 ± 2.698 | 65.866 ± 2.832 | 64.555 ± 6.727 | 81.044 ± 2.831 | - |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 21.613 ± 0.315 | - | 21.532 ± 0.317 | 24.124 ± 0.207 | 32.895 ± 0.849 | 81.810 ± 2.560 | - |
| cpu/structural_shape | `triu` | f64 | 1 | `4096x4096` | 60.764 ± 1.688 | - | 62.731 ± 3.553 | 64.953 ± 2.293 | 64.202 ± 0.896 | 82.827 ± 4.082 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 20.679 ± 0.249 | - | 20.541 ± 0.648 | 23.280 ± 0.664 | 32.936 ± 1.061 | 83.485 ± 4.700 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | f64 | 1 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | f64 | 4 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.001 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.284513 | 517782.06 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 7.507164 | 469197.75 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 7.770724 | 485670.25 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 3.538405 | 221150.31 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 7.354757 | 459672.31 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 8.154986 | 509686.62 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 21.907306 | 1369206.62 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 22.088153 | 1380509.56 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 7.005927 | 437870.44 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 7.190521 | 449407.56 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 12.188946 | 761809.12 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 9.969603 | 623100.19 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 5.459751 | 341234.44 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 5.649715 | 353107.19 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 157.501511 | 9843844.44 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 141.715889 | 8857243.06 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 102.489028 | 6405564.25 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 104.429089 | 6526818.06 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 20.012423 | 1250776.44 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 8.330405 | 520650.31 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 5.725907 | 357869.19 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 6.125170 | 382823.12 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 154.612924 | 9663307.75 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 91.139742 | 5696233.88 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 66.007339 | 4125458.69 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 66.803531 | 4175220.69 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 17.560781 | 1097548.81 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 16.049368 | 1003085.50 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 371.102235 | 23193889.69 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 372.213965 | 23263372.81 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 17.786356 | 1111647.25 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 16.336467 | 1021029.19 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 217.397491 | 13587343.19 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 231.023843 | 14438990.19 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 18.148926 | 1134307.88 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 17.956678 | 1122292.38 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 350.249348 | 21890584.25 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 340.878588 | 21304911.75 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 17.414433 | 1088402.06 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 15.807302 | 987956.38 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 219.740423 | 13733776.44 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 227.383779 | 14211486.19 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.393182 | 146768.47 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.262930 | 160358.28 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.981250 | 140332.03 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.061659 | 141588.42 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.953284 | 1244160.50 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 19.967358 | 2495919.75 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 17.968751 | 2246093.88 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 17.787212 | 2223401.50 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.044578 | 47571.53 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.865466 | 76022.91 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.206651 | 81353.92 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.262264 | 82222.88 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.908452 | 863556.50 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.128018 | 1016002.25 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.351954 | 918994.25 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.309335 | 913666.88 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.844718 | 231948.72 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.188108 | 143564.19 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.030004 | 78593.81 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.063616 | 79119.00 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 21.103977 | 2637997.12 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.342184 | 1792773.00 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.101645 | 1262705.62 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.053335 | 1256666.88 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.260861 | 160325.95 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.319402 | 98740.66 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.981269 | 46582.33 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.095241 | 48363.14 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.777552 | 1097194.00 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.999416 | 749927.00 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.552874 | 569109.25 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.565779 | 570722.38 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.325180 | 208205.94 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 18.399168 | 287487.00 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.588765 | 196699.45 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.647415 | 197615.86 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.588862 | 1823607.75 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 35.569830 | 4446228.75 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 25.275282 | 3159410.25 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 25.030978 | 3128872.25 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.382058 | 146594.66 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.374413 | 83975.20 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.505347 | 86021.05 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.622815 | 87856.48 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.879950 | 984993.75 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 13.853014 | 1731626.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.515521 | 1189440.12 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.565614 | 1195701.75 |
| layer_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.671456 | 182366.50 |
| layer_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.455407 | 163365.73 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.151057 | 64860.27 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.327578 | 83243.41 |
| layer_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.313218 | 1914152.25 |
| layer_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.192927 | 1774115.88 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.586069 | 698258.62 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.674905 | 709363.12 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.481726 | 179401.97 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.642147 | 41283.55 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 9.021541 | 140961.58 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 11.286307 | 176348.55 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.356660 | 1169582.50 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.889888 | 361236.00 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.699046 | 462380.75 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.255441 | 531930.12 |
| log_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.134988 | 236484.19 |
| log_softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.988966 | 140452.59 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.839887 | 138123.23 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.524651 | 148822.67 |
| log_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.573802 | 2321725.25 |
| log_softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 16.740090 | 2092511.25 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.671882 | 1708985.25 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 14.225994 | 1778249.25 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.431065 | 209860.39 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.434361 | 38036.89 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 13.375335 | 208989.61 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 15.194571 | 237415.17 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.236184 | 1779523.00 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.887315 | 485914.38 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.755585 | 969448.12 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.179134 | 1022391.75 |
| masked_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.639528 | 259992.62 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 19.540567 | 305321.36 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 20.992320 | 328005.00 |
| masked_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 27.603224 | 3450403.00 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 35.065598 | 4383199.75 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 36.111416 | 4513927.00 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.879777 | 248121.52 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 23.450928 | 366420.75 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 25.815008 | 403359.50 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.362031 | 1920253.88 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 16.213357 | 2026669.62 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 16.982088 | 2122761.00 |
| reduce_mean | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 4.172005 | 65187.58 |
| reduce_mean | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.824495 | 12882.73 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.823382 | 12865.34 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.095870 | 17122.97 |
| reduce_mean | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.759134 | 219891.75 |
| reduce_mean | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.632488 | 79061.00 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.880148 | 110018.50 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.897941 | 112242.62 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.432168 | 38002.62 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.943676 | 14744.94 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.878656 | 29354.00 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.457384 | 38396.62 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.337961 | 167245.12 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.632758 | 79094.75 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.954848 | 119356.00 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.893533 | 111691.62 |
| rms_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.109706 | 173589.16 |
| rms_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.030962 | 109858.78 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.049234 | 32019.28 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.881033 | 45016.14 |
| rms_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.610982 | 1701372.75 |
| rms_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.111700 | 1388962.50 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.827143 | 353392.88 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.141818 | 392727.25 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.178410 | 159037.66 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.606423 | 56350.36 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.939735 | 77183.36 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.214768 | 97105.75 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.920147 | 1115018.38 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.251691 | 281461.38 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.926445 | 240805.62 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.261409 | 282676.12 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.209362 | 175146.28 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.741668 | 120963.56 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.483836 | 54434.94 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.535371 | 55240.17 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.652629 | 1706578.62 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.524955 | 1815619.38 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.943847 | 867980.88 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.056697 | 882087.12 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.498208 | 132784.50 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.164383 | 96318.48 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.312024 | 36125.38 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.365773 | 36965.20 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.678355 | 959794.38 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.738420 | 717302.50 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.184327 | 398040.88 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.191620 | 398952.50 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.344714 | 177261.16 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.861751 | 122839.86 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.591216 | 56112.75 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.645907 | 56967.30 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.233470 | 1779183.75 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.962029 | 1870253.62 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.169056 | 896132.00 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.243635 | 905454.38 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.764340 | 136942.81 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.423526 | 100367.59 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.356937 | 36827.14 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.414934 | 37733.34 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.620197 | 952524.62 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.832827 | 729103.38 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.295443 | 411930.38 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.318547 | 414818.38 |
| softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.257215 | 222768.98 |
| softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.224335 | 144130.23 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.621129 | 134705.14 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.721898 | 151904.66 |
| softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.515590 | 2314448.75 |
| softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.918257 | 1239782.12 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.669327 | 1708665.88 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 14.394948 | 1799368.50 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.833923 | 200530.05 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.298879 | 35919.98 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 13.216950 | 206514.84 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 15.237992 | 238093.62 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.420431 | 1302553.88 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.745541 | 468192.62 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.993198 | 999149.75 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.279380 | 1034922.50 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 20.363429 | 318178.58 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 17.834281 | 278660.64 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 11.722202 | 183159.41 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 11.757658 | 183713.41 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 32.309132 | 4038641.50 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 34.697475 | 4337184.38 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 23.404781 | 2925597.62 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 23.289275 | 2911159.38 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.577578 | 212149.66 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 12.956405 | 202443.83 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.239582 | 81868.47 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.313861 | 83029.08 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.442792 | 2055349.00 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.498293 | 1562286.62 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.075442 | 1134430.25 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.119905 | 1139988.12 |
| take_along_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.908265 | 217316.64 |
| take_along_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 17.314919 | 270545.61 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 49.231049 | 769235.14 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 84.170112 | 1315158.00 |
| take_along_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.568712 | 2321089.00 |
| take_along_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 47.511875 | 5938984.38 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 155.766317 | 19470789.62 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 230.425014 | 28803126.75 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.817908 | 153404.81 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 16.306611 | 254790.80 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 65.246192 | 1019471.75 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 112.174188 | 1752721.69 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.120081 | 1265010.12 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 18.314216 | 2289277.00 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 80.215564 | 10026945.50 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 181.059985 | 22632498.12 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 14.442098 | 902631.12 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 8.849260 | 553078.75 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 207.641881 | 12977617.56 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 149.721648 | 9357603.00 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 9.793178 | 612073.62 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 9.908382 | 619273.88 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 110.007660 | 6875478.75 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 105.332604 | 6583287.75 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.023404 | 1462.75 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002494 | 155.88 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.023754 | 1484.62 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002765 | 172.81 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000130 | 8.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.022682 | 1417.62 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.006602 | 412.62 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000130 | 8.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.022482 | 1405.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.006212 | 388.25 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000111 | 6.94 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.022863 | 1428.94 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.005290 | 330.62 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000111 | 6.94 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.022692 | 1418.25 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.005520 | 345.00 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.022041 | 1377.56 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003076 | 192.25 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000120 | 7.50 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.021339 | 1333.69 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003196 | 199.75 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 24.295 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/norm_fro` (c64, threads=4, shape=`2048x1536`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 11.366 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 16.0x faster than the slowest successful cell (`pytorch-cpu`, 24.331 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 24.331 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 24.331 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 14.4x faster than the slowest successful cell (`pytorch-cpu`, 11.446 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 14.4x faster than the slowest successful cell (`pytorch-cpu`, 11.446 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 15.6x faster than the slowest successful cell (`pytorch-cpu`, 23.527 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 11.5x faster than the slowest successful cell (`pytorch-cpu`, 23.527 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 11.3x faster than the slowest successful cell (`pytorch-cpu`, 23.527 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 13.1x faster than the slowest successful cell (`pytorch-cpu`, 10.582 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 13.1x faster than the slowest successful cell (`pytorch-cpu`, 10.582 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 20.2x faster than the slowest successful cell (`julia-base`, 8.242 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 21.0x faster than the slowest successful cell (`julia-base`, 8.242 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 19.8x faster than the slowest successful cell (`julia-base`, 8.242 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `jax-cpu` is 12.8x faster than the slowest successful cell (`julia-base`, 8.459 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `pytorch-cpu` is 23.8x faster than the slowest successful cell (`julia-base`, 8.459 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-direct` is 18.0x faster than the slowest successful cell (`julia-base`, 8.459 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-trace` is 14.6x faster than the slowest successful cell (`julia-base`, 8.459 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 10.9x faster than the slowest successful cell (`julia-base`, 8.842 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 26.0x faster than the slowest successful cell (`julia-base`, 8.842 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 24.5x faster than the slowest successful cell (`julia-base`, 8.842 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 20.2x faster than the slowest successful cell (`julia-base`, 8.842 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 4864.7x faster than the slowest successful cell (`julia-base`, 9.306 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 12.6x faster than the slowest successful cell (`julia-base`, 9.601 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 14.0x faster than the slowest successful cell (`julia-base`, 9.601 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 3409.3x faster than the slowest successful cell (`julia-base`, 9.601 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x4x4`): `tenferro-direct` is 11.3x faster than the slowest successful cell (`jax-cpu`, 0.014 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`3x2x2`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.014 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 24.6x faster than the slowest successful cell (`jax-cpu`, 0.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 13.1x faster than the slowest successful cell (`jax-cpu`, 0.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 18.9x faster than the slowest successful cell (`jax-cpu`, 0.060 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-trace` is 11.8x faster than the slowest successful cell (`jax-cpu`, 0.060 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigvalsh` (f64, threads=1, shape=`1x4x4`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.027 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x8x8`): `tenferro-direct` is 13.0x faster than the slowest successful cell (`jax-cpu`, 0.063 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=1, shape=`1x2x2`): `tenferro-direct` is 12.9x faster than the slowest successful cell (`jax-cpu`, 0.027 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=1, shape=`1x2x2`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`jax-cpu`, 0.037 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `pytorch-cpu` is 14.7x faster than the slowest successful cell (`jax-cpu`, 21.348 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 16.9x faster than the slowest successful cell (`jax-cpu`, 21.348 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 16.2x faster than the slowest successful cell (`jax-cpu`, 21.348 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=1, shape=`4096x256`): `jax-cpu` is 12.4x faster than the slowest successful cell (`tenferro-eager`, 28.803 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`1024x64`): `jax-cpu` is 11.4x faster than the slowest successful cell (`tenferro-eager`, 1.753 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 17.9x faster than the slowest successful cell (`tenferro-eager`, 22.632 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 77356.2x faster than the slowest successful cell (`julia-base`, 139.551 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 49366.9x faster than the slowest successful cell (`julia-base`, 137.487 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 86233.6x faster than the slowest successful cell (`julia-base`, 158.066 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 58174.9x faster than the slowest successful cell (`julia-base`, 163.181 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 130234.5x faster than the slowest successful cell (`julia-base`, 212.673 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 81152.5x faster than the slowest successful cell (`julia-base`, 213.837 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 177.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 175.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 204.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 202.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 196.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 166.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 8765.8 GB/s at 0.002 ms. The conservative physical lower bound is 0.168 ms, so the cell is 87.7x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 5954.9 GB/s at 0.003 ms. The conservative physical lower bound is 0.042 ms, so the cell is 14.9x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 148800.1 GB/s at 0.002 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1488.0x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 96386.2 GB/s at 0.003 ms. The conservative physical lower bound is 0.671 ms, so the cell is 241.0x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 146446.0 GB/s at 0.002 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1464.5x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 95698.9 GB/s at 0.003 ms. The conservative physical lower bound is 0.671 ms, so the cell is 239.2x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 82190.9 GB/s at 0.002 ms. The conservative physical lower bound is 1.342 ms, so the cell is 821.9x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 50936.5 GB/s at 0.003 ms. The conservative physical lower bound is 0.336 ms, so the cell is 127.3x faster than the bound.
