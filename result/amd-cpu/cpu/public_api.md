# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261222_184520/run.yaml`
- Timestamp: `2026-12-22T18:45:20.379225+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261222_184520`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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

- CSV: `data/results/amd-cpu/cpu/public_api/20261222_184520/cpu_public_api_t1_20261222_184520.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261222_184520/cpu_public_api_t4_20261222_184520.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 1 | `448x448` | 2.650 ± 0.074 | - | 2.650 ± 0.147 | - | 3.002 ± 0.083 | 3.453 ± 0.056 | 3.147 ± 0.322 | - |
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 1.809 ± 0.189 | - | 1.816 ± 0.204 | - | 1.613 ± 0.167 | 2.870 ± 0.148 | 2.651 ± 2.336 | - |
| cpu/complex | `conj` | - | c64 | 1 | `16777216` | 106.510 ± 0.588 | - | 106.302 ± 1.355 | - | 107.998 ± 0.563 | 102.694 ± 1.497 | 101.810 ± 0.409 | 117.224 ± 1.100 |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 37.353 ± 1.651 | - | 37.197 ± 1.193 | - | 38.248 ± 1.158 | 54.800 ± 0.572 | 109.235 ± 0.630 | 50.988 ± 15.128 |
| cpu/complex | `div` | - | c64 | 1 | `8388608` | 87.480 ± 1.504 | - | 87.203 ± 1.685 | - | 79.139 ± 0.907 | 81.063 ± 1.991 | 90.273 ± 2.216 | 92.949 ± 0.891 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 36.480 ± 0.868 | - | 37.131 ± 3.853 | - | 27.713 ± 0.159 | 42.295 ± 1.315 | 97.404 ± 2.366 | 47.902 ± 0.766 |
| cpu/complex | `dot_general` | - | c64 | 1 | `640x640` | 27.178 ± 1.201 | - | 27.239 ± 0.583 | - | 22.925 ± 0.937 | 66.629 ± 0.598 | 22.395 ± 1.007 | - |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 12.492 ± 0.515 | - | 12.457 ± 0.630 | - | 12.082 ± 0.529 | 36.100 ± 0.521 | 13.651 ± 14.981 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 1 | `640x640` | 27.382 ± 1.222 | - | unsupported | - | 24.079 ± 1.222 | 73.601 ± 1.490 | 24.539 ± 3.389 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 12.251 ± 0.121 | - | unsupported | - | 12.324 ± 0.421 | 37.462 ± 1.056 | 16.351 ± 3.578 | - |
| cpu/complex | `eig` | - | c64 | 1 | `112x112` | 6.493 ± 0.543 | - | 6.480 ± 0.145 | - | 9.567 ± 0.598 | 10.627 ± 0.778 | 9.603 ± 0.265 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 9.048 ± 0.361 | - | 9.130 ± 0.423 | - | 10.125 ± 0.514 | 17.905 ± 0.516 | 17.865 ± 0.885 | - |
| cpu/complex | `exp` | - | c64 | 1 | `4194304` | 50.172 ± 2.018 | - | 51.508 ± 2.371 | - | 95.710 ± 1.988 | 89.492 ± 2.116 | 60.611 ± 8.901 | 59.798 ± 0.561 |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 21.984 ± 0.454 | - | 22.235 ± 0.470 | - | 41.279 ± 1.029 | 45.301 ± 0.806 | 70.450 ± 6.280 | 31.689 ± 0.812 |
| cpu/complex | `log` | - | c64 | 1 | `4194304` | 88.684 ± 0.896 | - | 88.225 ± 0.415 | - | 125.771 ± 0.753 | 180.579 ± 6.972 | 97.321 ± 0.725 | 99.771 ± 10.111 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 36.886 ± 0.697 | - | 36.255 ± 1.088 | - | 52.903 ± 1.627 | 73.595 ± 0.503 | 108.811 ± 0.885 | 51.441 ± 6.682 |
| cpu/complex | `mul` | - | c64 | 1 | `8388608` | 61.495 ± 1.006 | - | 60.280 ± 0.889 | - | 63.136 ± 0.665 | 61.732 ± 1.026 | 61.837 ± 0.956 | 63.289 ± 0.961 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 22.450 ± 0.508 | - | 22.001 ± 0.929 | - | 22.766 ± 0.340 | 33.618 ± 0.949 | 64.009 ± 0.432 | 29.697 ± 1.997 |
| cpu/complex | `norm_fro` | - | c64 | 1 | `2048x1536` | 1.697 ± 0.042 | - | 16.898 ± 0.829 | - | 15.746 ± 0.157 | 11.991 ± 0.456 | 2.274 ± 0.025 | - |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.779 ± 0.047 | - | 6.247 ± 0.498 | - | 7.431 ± 0.268 | 3.476 ± 0.811 | 2.481 ± 0.070 | - |
| cpu/complex | `qr` | - | c64 | 1 | `256x256` | 4.977 ± 0.306 | - | 4.946 ± 0.428 | - | 4.512 ± 0.180 | 5.302 ± 0.499 | 5.002 ± 0.138 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 2.801 ± 0.072 | - | 2.852 ± 0.186 | - | 3.041 ± 0.236 | 6.684 ± 0.040 | 5.836 ± 1.109 | - |
| cpu/complex | `solve` | - | c64 | 1 | `384x384,rhs=8` | 3.287 ± 0.053 | - | 3.179 ± 0.067 | - | 2.991 ± 0.213 | 4.069 ± 0.368 | 3.364 ± 0.130 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 2.335 ± 0.134 | - | 2.434 ± 0.235 | - | 1.999 ± 0.056 | 3.211 ± 0.279 | 3.139 ± 3.180 | - |
| cpu/complex | `svd` | - | c64 | 1 | `160x160` | 4.738 ± 0.263 | - | 4.784 ± 0.046 | - | 3.567 ± 0.103 | 4.616 ± 0.452 | 3.972 ± 0.205 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 4.421 ± 0.499 | - | 4.301 ± 0.498 | - | 3.523 ± 0.252 | 6.736 ± 0.077 | 6.640 ± 0.133 | - |
| cpu/complex | `tensordot` | - | c64 | 1 | `640x640` | 27.594 ± 0.611 | - | 27.386 ± 0.634 | - | 23.197 ± 0.830 | 68.106 ± 2.919 | 20.471 ± 0.283 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 12.484 ± 0.231 | - | 12.213 ± 0.751 | - | 12.066 ± 0.239 | 36.108 ± 0.694 | 12.351 ± 0.691 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 1 | `1024x1024` | 25.785 ± 0.205 | - | unsupported | - | 23.903 ± 0.996 | 64.520 ± 3.524 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 14.917 ± 0.530 | - | unsupported | - | 11.658 ± 0.768 | 31.928 ± 1.423 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 1 | `33554432` | 102.274 ± 0.586 | - | 103.437 ± 1.021 | - | 106.880 ± 1.336 | 107.603 ± 1.012 | 111.403 ± 1.663 | 127.851 ± 0.763 |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 35.668 ± 0.311 | - | 35.556 ± 1.063 | - | 36.885 ± 0.972 | 59.188 ± 1.430 | 114.637 ± 5.574 | 53.661 ± 4.093 |
| cpu/elementwise_reduction | `add` | - | f64 | 1 | `33554432` | 115.453 ± 0.852 | - | 114.472 ± 0.686 | - | 120.510 ± 1.548 | 134.516 ± 1.037 | 131.826 ± 5.517 | 138.518 ± 1.329 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 42.757 ± 0.925 | - | 42.280 ± 1.142 | - | 43.693 ± 1.321 | 72.129 ± 1.594 | 121.134 ± 4.684 | 58.693 ± 0.729 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 1 | `4194304` | 17.975 ± 0.561 | - | 45.579 ± 0.544 | - | 47.839 ± 0.180 | 52.548 ± 1.297 | 55.564 ± 4.095 | 57.240 ± 5.614 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 6.579 ± 0.142 | - | 15.429 ± 0.484 | - | 21.024 ± 0.365 | 26.415 ± 0.462 | 59.564 ± 1.190 | 27.856 ± 7.551 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 1 | `8388608` | 16.971 ± 0.163 | - | 16.868 ± 0.185 | - | 35.720 ± 0.286 | 39.460 ± 1.203 | 33.158 ± 3.753 | 40.298 ± 3.753 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 5.422 ± 0.228 | - | 5.431 ± 0.550 | - | 12.131 ± 0.730 | 20.228 ± 0.065 | 36.822 ± 4.151 | 12.878 ± 7.736 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 1 | `33554432` | 33.449 ± 0.325 | - | 33.492 ± 0.259 | - | 60.356 ± 0.535 | 43.035 ± 0.618 | 32.417 ± 0.542 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 16.168 ± 0.348 | - | 16.283 ± 0.544 | - | 21.678 ± 0.477 | 22.729 ± 0.323 | 32.770 ± 0.325 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 1 | `8388608` | 15.150 ± 0.214 | - | 15.121 ± 0.185 | - | 33.050 ± 1.676 | 70.938 ± 0.731 | 50.886 ± 4.113 | 54.974 ± 5.199 |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 5.608 ± 0.232 | - | 5.634 ± 0.237 | - | 11.442 ± 0.275 | 37.188 ± 0.522 | 57.847 ± 4.237 | 25.600 ± 6.402 |
| cpu/elementwise_reduction | `div` | - | f64 | 1 | `33554432` | 119.204 ± 2.247 | - | 116.568 ± 1.034 | - | 118.466 ± 1.657 | 160.481 ± 2.339 | 125.641 ± 2.394 | 140.253 ± 1.294 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 42.597 ± 0.785 | - | 41.764 ± 1.768 | - | 43.266 ± 0.349 | 85.258 ± 2.475 | 122.805 ± 1.486 | 56.222 ± 1.443 |
| cpu/elementwise_reduction | `exp` | - | f64 | 1 | `8388608` | 11.885 ± 1.270 | - | 11.378 ± 0.672 | - | 29.660 ± 0.323 | 32.376 ± 0.803 | 48.081 ± 6.973 | 50.162 ± 6.068 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 3.668 ± 0.208 | - | 3.582 ± 0.050 | - | 9.507 ± 0.451 | 17.437 ± 0.458 | 54.384 ± 6.022 | 24.836 ± 8.001 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 1 | `4194304` | 11.743 ± 0.241 | - | 11.678 ± 0.128 | - | 21.411 ± 0.510 | 19.611 ± 0.314 | 27.481 ± 3.599 | 28.907 ± 6.145 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 4.564 ± 0.103 | - | 4.527 ± 0.123 | - | 8.543 ± 0.321 | 10.701 ± 0.199 | 29.389 ± 0.127 | 13.269 ± 7.074 |
| cpu/elementwise_reduction | `log` | - | f64 | 1 | `8388608` | 15.496 ± 0.107 | - | 15.982 ± 0.264 | - | 31.861 ± 0.442 | 65.883 ± 1.028 | 62.293 ± 4.989 | 66.138 ± 4.726 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 6.004 ± 0.313 | - | 6.165 ± 0.178 | - | 10.719 ± 0.989 | 33.808 ± 0.588 | 66.670 ± 6.712 | 29.641 ± 8.647 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 1 | `4194304` | 6.978 ± 0.064 | - | 7.014 ± 0.236 | - | 18.696 ± 0.212 | 41.886 ± 0.630 | 33.298 ± 3.688 | 36.097 ± 5.159 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 3.009 ± 0.139 | - | 2.923 ± 0.191 | - | 7.545 ± 0.107 | 21.689 ± 0.359 | 36.228 ± 5.878 | 15.913 ± 7.950 |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 1 | `1024x64` | 0.253 ± 0.013 | 0.249 ± 0.016 | unsupported | - | unsupported | 0.457 ± 0.010 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.118 ± 0.012 | 0.116 ± 0.010 | unsupported | - | unsupported | 0.359 ± 0.022 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 1 | `1024x64` | 0.217 ± 0.018 | 0.218 ± 0.001 | unsupported | - | unsupported | 0.414 ± 0.024 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.108 ± 0.007 | 0.106 ± 0.008 | unsupported | - | unsupported | 0.311 ± 0.010 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 1 | `33554432` | 116.583 ± 0.538 | - | 117.058 ± 1.096 | - | 124.353 ± 1.227 | 137.873 ± 2.155 | 125.439 ± 2.118 | 140.305 ± 4.599 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 42.117 ± 0.657 | - | 42.140 ± 0.543 | - | 43.712 ± 1.056 | 74.976 ± 22.172 | 128.623 ± 11.437 | 57.601 ± 1.427 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 1 | `33554432` | 117.806 ± 1.927 | - | 116.731 ± 1.767 | - | 123.562 ± 1.282 | 136.381 ± 0.950 | 128.001 ± 1.070 | 139.002 ± 3.631 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 41.783 ± 0.725 | - | 42.093 ± 0.435 | - | 44.647 ± 1.644 | 75.082 ± 1.759 | 128.004 ± 1.546 | 56.916 ± 1.521 |
| cpu/elementwise_reduction | `mul` | - | f64 | 1 | `33554432` | 115.808 ± 1.354 | - | 115.823 ± 1.360 | - | 120.443 ± 0.966 | 137.341 ± 1.811 | 121.311 ± 1.025 | 139.264 ± 0.847 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 43.107 ± 1.560 | - | 42.127 ± 0.938 | - | 43.210 ± 0.430 | 72.767 ± 0.241 | 118.945 ± 0.799 | 56.542 ± 1.083 |
| cpu/elementwise_reduction | `neg` | - | f64 | 1 | `33554432` | 102.950 ± 1.711 | - | 103.287 ± 1.225 | - | 106.667 ± 1.529 | 109.853 ± 1.029 | 112.615 ± 2.441 | 127.515 ± 2.066 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 35.793 ± 0.364 | - | 35.835 ± 0.392 | - | 37.150 ± 0.535 | 58.148 ± 1.674 | 113.345 ± 2.403 | 52.385 ± 1.914 |
| cpu/elementwise_reduction | `pow` | - | f64 | 1 | `4194304` | 65.041 ± 0.556 | - | 64.719 ± 0.634 | - | 34.161 ± 0.739 | 73.189 ± 1.061 | 105.098 ± 1.482 | 79.382 ± 13.144 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 24.743 ± 0.657 | - | 24.733 ± 0.452 | - | 12.538 ± 0.501 | 37.683 ± 0.587 | 113.316 ± 1.883 | 36.601 ± 10.949 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 1 | `8192x4096` | 33.078 ± 0.607 | - | 32.768 ± 0.141 | - | 21.794 ± 0.512 | 84.148 ± 0.484 | 24.693 ± 0.969 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 9.484 ± 0.582 | - | 12.939 ± 1.032 | - | 7.091 ± 0.875 | 43.152 ± 0.055 | 27.866 ± 0.529 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 2.008 ± 0.120 | - | 2.004 ± 0.099 | - | 1.090 ± 0.033 | 4.857 ± 0.051 | 1.436 ± 0.032 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.782 ± 0.097 | - | 0.824 ± 0.071 | - | 0.594 ± 0.017 | 2.613 ± 0.051 | 1.387 ± 0.041 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.195 ± 0.062 | - | 1.213 ± 0.122 | - | 1.816 ± 0.018 | 1.731 ± 0.014 | 1.142 ± 0.045 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.576 ± 0.017 | - | 0.608 ± 0.021 | - | 0.934 ± 0.007 | 0.988 ± 0.032 | 1.155 ± 0.011 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 1 | `8192x4096` | 32.911 ± 0.215 | - | 32.847 ± 0.194 | - | 22.044 ± 0.300 | 83.720 ± 2.023 | 24.375 ± 0.829 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 13.066 ± 0.950 | - | 12.371 ± 0.389 | - | 6.828 ± 0.807 | 43.131 ± 0.442 | 28.442 ± 0.574 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.986 ± 0.043 | - | 1.995 ± 0.040 | - | 1.090 ± 0.028 | 4.818 ± 0.382 | 1.446 ± 0.013 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.781 ± 0.007 | - | 0.785 ± 0.016 | - | 0.593 ± 0.017 | 2.589 ± 0.048 | 1.434 ± 0.024 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.215 ± 0.037 | - | 1.199 ± 0.052 | - | 1.851 ± 0.213 | 1.730 ± 0.009 | 1.187 ± 0.074 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.566 ± 0.011 | - | 0.596 ± 0.008 | - | 0.928 ± 0.061 | 0.978 ± 0.042 | 1.157 ± 0.044 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 1 | `8192x4096` | 16.482 ± 0.321 | - | 16.552 ± 0.098 | - | 17.959 ± 0.150 | 40.438 ± 1.240 | 14.159 ± 3.095 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 5.822 ± 0.484 | - | 6.302 ± 1.445 | - | 5.987 ± 1.103 | 20.707 ± 0.190 | 16.224 ± 1.622 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.137 ± 0.003 | - | 1.118 ± 0.052 | - | 1.159 ± 0.009 | 1.419 ± 0.036 | 1.098 ± 0.024 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.557 ± 0.011 | - | 0.561 ± 0.015 | - | 0.594 ± 0.012 | 0.893 ± 0.383 | 1.110 ± 0.003 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.192 ± 0.014 | - | 1.201 ± 0.099 | - | 1.251 ± 0.019 | 1.229 ± 0.008 | 1.143 ± 0.051 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.550 ± 0.020 | - | 0.562 ± 0.015 | - | 0.835 ± 0.018 | 1.249 ± 0.603 | 1.114 ± 0.070 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 1 | `8192x4096` | 16.531 ± 0.293 | - | 16.538 ± 0.127 | - | 17.634 ± 0.079 | 26.293 ± 0.211 | 14.123 ± 1.124 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 6.246 ± 1.391 | - | 6.091 ± 1.080 | - | 7.099 ± 1.291 | 13.051 ± 0.507 | 16.691 ± 1.178 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.148 ± 0.045 | - | 1.140 ± 0.005 | - | 1.156 ± 0.023 | 1.291 ± 0.012 | 1.109 ± 0.025 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.523 ± 0.012 | - | 0.560 ± 0.011 | - | 0.594 ± 0.015 | 0.742 ± 0.425 | 1.075 ± 0.055 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.198 ± 0.011 | 1.204 ± 0.019 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.564 ± 0.012 | 0.566 ± 0.012 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.119 ± 0.056 | 1.120 ± 0.035 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.522 ± 0.008 | 0.511 ± 0.009 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.122 ± 0.088 | - | 1.104 ± 0.005 | - | 1.248 ± 0.021 | 1.238 ± 0.040 | 1.164 ± 0.032 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.521 ± 0.010 | - | 0.563 ± 0.015 | - | 0.832 ± 0.008 | 0.670 ± 0.023 | 1.106 ± 0.009 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 1 | `8388608` | 37.111 ± 0.664 | - | 37.376 ± 0.265 | - | 53.465 ± 0.911 | 64.494 ± 0.852 | 56.441 ± 10.604 | 62.995 ± 3.675 |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 12.557 ± 0.390 | - | 12.488 ± 0.184 | - | 20.085 ± 0.500 | 33.131 ± 3.004 | 67.084 ± 9.446 | 32.703 ± 6.008 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 1 | `33554432` | 140.889 ± 1.031 | - | 139.982 ± 0.461 | - | 141.210 ± 0.613 | 199.757 ± 3.507 | 196.324 ± 6.560 | 196.749 ± 8.157 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 42.311 ± 0.697 | - | 42.206 ± 0.636 | - | 44.017 ± 0.646 | 104.702 ± 1.749 | 203.461 ± 3.148 | 82.497 ± 2.304 |
| cpu/elementwise_reduction | `select` | - | f64 | 1 | `33554432` | 122.453 ± 1.855 | - | 122.017 ± 1.421 | - | 134.806 ± 1.949 | 125.163 ± 2.580 | 120.704 ± 1.849 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 45.400 ± 0.690 | - | 45.442 ± 1.648 | - | 47.785 ± 0.592 | 68.723 ± 1.448 | 129.898 ± 12.905 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 1 | `33554432` | 106.007 ± 0.988 | - | 106.234 ± 0.891 | - | 113.130 ± 1.743 | 112.631 ± 1.145 | 113.508 ± 3.004 | 125.377 ± 1.281 |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 37.021 ± 0.788 | - | 36.414 ± 0.599 | - | 38.152 ± 1.135 | 61.773 ± 1.751 | 116.556 ± 4.014 | 51.905 ± 1.559 |
| cpu/elementwise_reduction | `sin` | - | f64 | 1 | `8388608` | 13.347 ± 0.195 | - | 13.129 ± 0.291 | - | 33.268 ± 0.922 | 71.892 ± 0.878 | 48.690 ± 10.298 | 51.583 ± 3.326 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 4.714 ± 0.195 | - | 4.730 ± 0.163 | - | 11.193 ± 0.229 | 37.792 ± 0.763 | 54.666 ± 3.962 | 26.842 ± 5.841 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 1 | `33554432` | 120.022 ± 0.907 | - | 118.705 ± 0.879 | - | 113.199 ± 1.266 | 121.534 ± 1.077 | 149.878 ± 3.246 | 149.933 ± 1.503 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 39.424 ± 0.369 | - | 39.413 ± 0.443 | - | 39.907 ± 0.639 | 66.570 ± 1.179 | 164.826 ± 3.676 | 65.834 ± 1.681 |
| cpu/elementwise_reduction | `sub` | - | f64 | 1 | `33554432` | 119.565 ± 2.598 | - | 115.046 ± 0.692 | - | 121.586 ± 0.800 | 134.678 ± 2.021 | 124.820 ± 3.004 | 136.591 ± 2.044 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 42.936 ± 0.745 | - | 42.009 ± 0.756 | - | 43.575 ± 0.620 | 71.103 ± 1.313 | 136.671 ± 33.862 | 55.287 ± 1.080 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 1 | `8388608` | 31.134 ± 0.840 | - | 31.079 ± 0.717 | - | 36.356 ± 1.000 | 31.868 ± 2.107 | 56.025 ± 6.491 | 61.804 ± 5.834 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 12.243 ± 0.221 | - | 12.566 ± 0.629 | - | 13.249 ± 0.597 | 17.208 ± 0.273 | 61.062 ± 6.419 | 28.953 ± 9.760 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 1 | `33554432` | 120.792 ± 1.502 | 120.292 ± 0.393 | unsupported | - | 136.164 ± 1.371 | 124.428 ± 0.695 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 45.189 ± 1.413 | 45.652 ± 1.615 | unsupported | - | 47.680 ± 0.681 | 67.880 ± 1.118 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 1 | `1048576+1048576` | 1.158 ± 0.021 | - | 1.164 ± 0.060 | - | 1.187 ± 0.040 | 1.217 ± 0.025 | 6.582 ± 4.650 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.578 ± 0.014 | - | 0.586 ± 0.013 | - | 0.623 ± 0.034 | 1.176 ± 0.010 | 1.572 ± 0.480 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 1 | `4194304 -> 2097152` | 1.169 ± 0.061 | - | 1.183 ± 0.017 | - | 1.169 ± 0.076 | 1.193 ± 0.035 | 6.887 ± 4.568 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.564 ± 0.006 | - | 0.579 ± 0.012 | - | 0.582 ± 0.015 | 1.219 ± 0.018 | 7.510 ± 4.904 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 1 | `2097152` | 1.746 ± 0.018 | - | unsupported | - | 1.819 ± 0.046 | 1.686 ± 0.048 | 6.685 ± 5.721 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.859 ± 0.009 | - | unsupported | - | 0.939 ± 0.018 | 1.333 ± 0.155 | 6.447 ± 5.879 | - |
| cpu/indexing_layout | `gather` | - | f64 | 1 | `262144` | 0.533 ± 0.031 | - | 0.530 ± 0.027 | - | 0.815 ± 0.006 | 0.415 ± 0.036 | 1.060 ± 0.075 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.360 ± 0.044 | - | 0.347 ± 0.017 | - | 0.417 ± 0.014 | 0.260 ± 0.018 | 1.167 ± 0.154 | - |
| cpu/indexing_layout | `pad` | - | f64 | 1 | `2097152` | 1.176 ± 0.023 | - | 1.184 ± 0.012 | - | 1.788 ± 0.083 | 1.197 ± 0.020 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.578 ± 0.010 | - | 0.591 ± 0.013 | - | 0.943 ± 0.043 | 0.663 ± 0.008 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 1 | `2097152` | 1.160 ± 0.066 | - | 1.164 ± 0.011 | - | 1.182 ± 0.012 | 1.201 ± 0.017 | 2.041 ± 10.928 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.577 ± 0.012 | - | 0.576 ± 0.015 | - | 0.626 ± 0.013 | 0.657 ± 0.045 | 6.806 ± 7.877 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 1 | `262144` | 0.789 ± 0.047 | - | 0.881 ± 0.005 | - | 1.393 ± 0.015 | 0.767 ± 0.017 | 1.821 ± 0.070 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 0.923 ± 0.010 | - | 0.959 ± 0.005 | - | 1.069 ± 0.008 | 0.799 ± 0.048 | 1.914 ± 0.210 | - |
| cpu/indexing_layout | `slice` | - | f64 | 1 | `4194304 -> 2096128` | 1.722 ± 0.028 | - | 0.001 ± 0.000 | - | 1.751 ± 0.036 | 1.773 ± 0.017 | 6.637 ± 1.230 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.836 ± 0.004 | - | 0.001 ± 0.000 | - | 0.898 ± 0.002 | 0.906 ± 0.011 | 7.642 ± 1.282 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x2x2` | 0.073 ± 0.001 | - | 0.078 ± 0.001 | - | 0.081 ± 0.002 | 0.094 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x4x4` | 0.124 ± 0.002 | - | 0.122 ± 0.014 | - | 0.094 ± 0.013 | 0.128 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x8x8` | 0.217 ± 0.017 | - | 0.233 ± 0.034 | - | 0.327 ± 0.013 | 0.281 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x128x128` | 0.031 ± 0.003 | - | 0.035 ± 0.000 | - | 0.124 ± 0.003 | 0.120 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.043 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.021 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x128x128` | 0.286 ± 0.022 | - | 0.282 ± 0.036 | - | 1.091 ± 0.092 | 0.696 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x32x32` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | - | 0.029 ± 0.000 | 0.060 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.032 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.073 ± 0.002 | - | 0.100 ± 0.002 | - | 0.058 ± 0.001 | 0.084 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.115 ± 0.001 | - | 0.142 ± 0.003 | - | 0.103 ± 0.002 | 0.119 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.087 ± 0.000 | - | 0.081 ± 0.001 | - | 0.300 ± 0.013 | 0.317 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.060 ± 0.008 | - | 0.063 ± 0.008 | - | 0.110 ± 0.005 | 0.113 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.014 ± 0.000 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.001 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.131 ± 0.004 | - | 0.160 ± 0.006 | - | 0.732 ± 0.082 | 1.022 ± 0.089 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.015 ± 0.001 | - | 0.017 ± 0.003 | - | 0.045 ± 0.001 | 0.047 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.020 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x2x2` | 0.464 ± 0.019 | - | 0.444 ± 0.007 | - | 0.658 ± 0.014 | 0.737 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x4x4` | 1.844 ± 0.007 | - | 1.831 ± 0.031 | - | 2.140 ± 0.189 | 2.363 ± 0.214 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x8x8` | 6.082 ± 0.117 | - | 5.991 ± 0.096 | - | 6.777 ± 0.279 | 8.391 ± 0.093 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x128x128` | 1.795 ± 0.274 | - | 1.833 ± 0.061 | - | 1.597 ± 0.041 | 2.406 ± 0.106 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.006 | 0.012 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x32x32` | 0.076 ± 0.002 | - | 0.091 ± 0.011 | - | 0.102 ± 0.004 | 0.149 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.015 ± 0.002 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x8x8` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.028 ± 0.001 | 0.065 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x2x2` | 0.005 ± 0.003 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.015 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x8x8` | 0.025 ± 0.001 | - | 0.026 ± 0.000 | - | 0.033 ± 0.001 | 0.070 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x128x128` | 14.853 ± 0.768 | - | 14.953 ± 0.238 | - | 12.538 ± 0.294 | 20.828 ± 0.462 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x32x32` | 0.691 ± 0.023 | - | 0.675 ± 0.009 | - | 0.724 ± 0.052 | 0.883 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x4x4` | 0.016 ± 0.000 | - | 0.017 ± 0.001 | - | 0.023 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x8x8` | 0.049 ± 0.000 | - | 0.049 ± 0.000 | - | 0.060 ± 0.001 | 0.108 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.240 ± 0.011 | - | 0.234 ± 0.019 | - | 0.627 ± 0.132 | 0.784 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.758 ± 0.037 | - | 0.757 ± 0.011 | - | 2.137 ± 0.136 | 2.564 ± 0.304 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 2.102 ± 0.204 | - | 2.226 ± 0.192 | - | 7.609 ± 0.409 | 6.299 ± 0.549 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 1.829 ± 0.106 | - | 1.830 ± 0.045 | - | 1.260 ± 0.082 | 3.653 ± 0.236 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.089 ± 0.009 | - | 0.103 ± 0.001 | - | 0.126 ± 0.015 | 0.166 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.010 ± 0.003 | - | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | 0.025 ± 0.000 | - | 0.026 ± 0.001 | 0.068 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.013 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | - | 0.015 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.025 ± 0.000 | - | 0.032 ± 0.000 | - | 0.033 ± 0.001 | 0.058 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 6.208 ± 0.657 | - | 6.196 ± 0.489 | - | 9.887 ± 0.650 | 31.985 ± 6.093 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.017 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.276 ± 0.008 | - | 0.247 ± 0.013 | - | 0.872 ± 0.014 | 1.564 ± 0.531 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | 0.020 ± 0.000 | - | 0.023 ± 0.000 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.049 ± 0.002 | - | 0.055 ± 0.001 | - | 0.059 ± 0.000 | 0.110 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x2x2` | 0.390 ± 0.025 | - | 0.395 ± 0.023 | - | 0.454 ± 0.013 | 0.404 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x4x4` | 1.621 ± 0.120 | - | 1.679 ± 0.034 | - | 1.697 ± 0.101 | 1.801 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x8x8` | 5.417 ± 0.278 | - | 5.398 ± 0.285 | - | 4.843 ± 0.334 | 5.742 ± 0.396 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x128x128` | 1.414 ± 0.020 | - | 1.292 ± 0.043 | - | 0.903 ± 0.028 | 1.179 ± 0.113 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x32x32` | 0.072 ± 0.006 | - | 0.075 ± 0.006 | - | 0.072 ± 0.015 | 0.113 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | - | 0.022 ± 0.001 | 0.029 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x8x8` | 0.020 ± 0.004 | - | 0.021 ± 0.000 | - | 0.026 ± 0.001 | 0.031 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x128x128` | 11.080 ± 0.323 | - | 10.960 ± 0.188 | - | 6.743 ± 0.209 | 9.144 ± 0.772 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x2x2` | 0.005 ± 0.001 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x32x32` | 0.572 ± 0.029 | - | 0.572 ± 0.068 | - | 0.396 ± 0.015 | 0.646 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x4x4` | 0.019 ± 0.006 | - | 0.015 ± 0.000 | - | 0.019 ± 0.000 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x8x8` | 0.042 ± 0.001 | - | 0.044 ± 0.008 | - | 0.045 ± 0.000 | 0.083 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.385 ± 0.016 | - | 0.602 ± 0.053 | - | 0.561 ± 0.166 | 0.382 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 0.631 ± 0.050 | - | 0.674 ± 0.010 | - | 1.689 ± 0.011 | 1.194 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 2.017 ± 0.071 | - | 1.923 ± 0.176 | - | 5.922 ± 0.453 | 3.691 ± 0.371 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 1.281 ± 0.168 | - | 1.391 ± 0.155 | - | 0.830 ± 0.027 | 1.498 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.069 ± 0.004 | - | 0.085 ± 0.003 | - | 0.075 ± 0.003 | 0.108 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.001 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | - | 0.012 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | 0.021 ± 0.001 | - | 0.019 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.012 ± 0.000 | 0.016 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.020 ± 0.000 | - | 0.025 ± 0.002 | - | 0.023 ± 0.000 | 0.033 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 4.065 ± 0.315 | - | 4.086 ± 0.440 | - | 6.845 ± 0.407 | 12.963 ± 2.450 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.239 ± 0.008 | - | 0.226 ± 0.014 | - | 0.501 ± 0.044 | 0.370 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.013 ± 0.000 | - | 0.020 ± 0.000 | - | 0.019 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.040 ± 0.001 | - | 0.050 ± 0.002 | - | 0.040 ± 0.000 | 0.074 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x2x2` | 0.329 ± 0.013 | - | 0.325 ± 0.007 | - | 0.206 ± 0.009 | 0.395 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x4x4` | 1.131 ± 0.004 | - | 1.138 ± 0.017 | - | 0.908 ± 0.002 | 1.768 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x8x8` | 3.337 ± 0.044 | - | 3.315 ± 0.163 | - | 2.795 ± 0.027 | 5.870 ± 0.108 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x128x128` | 0.528 ± 0.008 | - | 0.522 ± 0.054 | - | 0.456 ± 0.008 | 1.254 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.001 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x32x32` | 0.038 ± 0.001 | - | 0.039 ± 0.004 | - | 0.033 ± 0.001 | 0.113 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.002 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.017 ± 0.001 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.001 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x8x8` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.019 ± 0.002 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x128x128` | 4.247 ± 0.065 | - | 4.186 ± 0.185 | - | 3.549 ± 0.213 | 9.472 ± 0.363 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x32x32` | 0.282 ± 0.008 | - | 0.284 ± 0.008 | - | 0.225 ± 0.012 | 0.661 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.001 | - | 0.012 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x8x8` | 0.027 ± 0.000 | - | 0.028 ± 0.000 | - | 0.029 ± 0.000 | 0.100 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.304 ± 0.025 | - | 0.434 ± 0.013 | - | 0.263 ± 0.013 | 0.386 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 0.486 ± 0.009 | - | 0.448 ± 0.016 | - | 0.914 ± 0.002 | 1.627 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 1.181 ± 0.025 | - | 1.164 ± 0.050 | - | 3.079 ± 0.018 | 3.583 ± 0.847 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.489 ± 0.022 | - | 0.622 ± 0.005 | - | 0.565 ± 0.058 | 1.638 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.035 ± 0.000 | - | 0.043 ± 0.000 | - | 0.041 ± 0.002 | 0.100 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.010 ± 0.000 | - | 0.014 ± 0.000 | - | 0.015 ± 0.001 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.001 | - | 0.015 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.013 ± 0.000 | - | 0.017 ± 0.003 | - | 0.018 ± 0.000 | 0.031 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.570 ± 0.064 | - | 1.489 ± 0.176 | - | 4.944 ± 0.780 | 12.095 ± 0.469 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.107 ± 0.007 | - | 0.110 ± 0.005 | - | 0.242 ± 0.024 | 0.445 ± 0.090 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.010 ± 0.000 | - | 0.015 ± 0.000 | - | 0.018 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.027 ± 0.000 | - | 0.032 ± 0.000 | - | 0.028 ± 0.002 | 0.065 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x2x2` | 0.121 ± 0.005 | - | 0.122 ± 0.045 | - | 0.174 ± 0.011 | 0.112 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x4x4` | 0.233 ± 0.007 | - | 0.227 ± 0.007 | - | 0.218 ± 0.010 | 0.184 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x8x8` | 0.585 ± 0.008 | - | 0.592 ± 0.014 | - | 0.691 ± 0.030 | 0.528 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x128x128` | 0.127 ± 0.005 | - | 0.122 ± 0.008 | - | 0.129 ± 0.010 | 0.185 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x32x32` | 0.010 ± 0.000 | - | 0.012 ± 0.002 | - | 0.017 ± 0.001 | 0.047 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x64x24` | 0.011 ± 0.001 | - | 0.013 ± 0.002 | - | 0.021 ± 0.000 | 0.045 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.013 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.002 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x8x8` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.014 ± 0.001 | 0.042 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.002 | 0.042 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x128x128` | 0.976 ± 0.042 | - | 1.001 ± 0.018 | - | 1.102 ± 0.048 | 1.197 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x32x32` | 0.053 ± 0.013 | - | 0.057 ± 0.011 | - | 0.066 ± 0.000 | 0.096 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.041 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.016 ± 0.000 | 0.042 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.216 ± 0.019 | - | 0.155 ± 0.027 | - | 0.138 ± 0.002 | 0.111 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.374 ± 0.063 | - | 0.306 ± 0.017 | - | 0.197 ± 0.011 | 0.185 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.293 ± 0.148 | - | 0.290 ± 1.178 | - | 0.426 ± 0.020 | 0.631 ± 0.113 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.188 ± 0.020 | - | 0.174 ± 0.006 | - | 0.133 ± 0.016 | 0.156 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.012 ± 0.011 | - | 0.014 ± 0.000 | - | 0.024 ± 0.001 | 0.046 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.011 ± 0.002 | - | 0.019 ± 0.001 | - | 0.027 ± 0.001 | 0.038 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.009 ± 0.001 | - | 0.006 ± 0.000 | - | 0.016 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.007 ± 0.001 | - | 0.006 ± 0.000 | - | 0.018 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.008 ± 0.001 | - | 0.006 ± 0.000 | - | 0.017 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.009 ± 0.001 | - | 0.009 ± 0.000 | - | 0.020 ± 0.001 | 0.039 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.008 ± 0.001 | - | 0.005 ± 0.000 | - | 0.018 ± 0.002 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.008 ± 0.001 | - | 0.006 ± 0.000 | - | 0.018 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.013 ± 0.001 | - | 0.007 ± 0.000 | - | 0.020 ± 0.000 | 0.024 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.568 ± 0.211 | - | 0.386 ± 0.173 | - | 0.554 ± 0.022 | 0.931 ± 0.153 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.008 ± 0.001 | - | 0.010 ± 0.001 | - | 0.019 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.036 ± 0.001 | - | 0.035 ± 0.001 | - | 0.056 ± 0.001 | 0.117 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.010 ± 0.001 | - | 0.007 ± 0.000 | - | 0.019 ± 0.000 | 0.036 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.014 ± 0.001 | - | 0.011 ± 0.000 | - | 0.022 ± 0.000 | 0.033 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x2x2` | 0.248 ± 0.004 | - | 0.242 ± 0.007 | - | 0.183 ± 0.001 | 0.268 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x4x4` | 0.547 ± 0.008 | - | 0.548 ± 0.008 | - | 0.592 ± 0.013 | 0.657 ± 0.054 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x8x8` | 1.313 ± 0.041 | - | 1.426 ± 0.027 | - | 1.495 ± 0.114 | 1.776 ± 0.137 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x128x128` | 0.297 ± 0.004 | - | 0.323 ± 0.028 | - | 0.367 ± 0.019 | 0.605 ± 0.073 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x32x32` | 0.019 ± 0.003 | - | 0.020 ± 0.000 | - | 0.015 ± 0.002 | 0.051 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.001 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x64x24` | 0.018 ± 0.000 | - | 0.019 ± 0.000 | - | 0.017 ± 0.001 | 0.052 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.006 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.003 | - | 0.005 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.002 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x128x128` | 2.425 ± 0.106 | - | 2.375 ± 0.146 | - | 2.848 ± 0.277 | 4.567 ± 0.136 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x32x32` | 0.132 ± 0.004 | - | 0.124 ± 0.016 | - | 0.094 ± 0.004 | 0.177 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.017 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.234 ± 0.025 | - | 0.298 ± 0.008 | - | 0.236 ± 0.003 | 0.254 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.249 ± 0.012 | - | 0.257 ± 0.009 | - | 0.752 ± 0.069 | 0.676 ± 0.099 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.559 ± 0.008 | - | 0.618 ± 0.014 | - | 1.783 ± 0.142 | 1.293 ± 0.109 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.311 ± 0.011 | - | 0.379 ± 0.046 | - | 0.299 ± 0.015 | 1.221 ± 0.089 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.021 ± 0.001 | - | 0.024 ± 0.001 | - | 0.024 ± 0.002 | 0.041 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.019 ± 0.000 | - | 0.024 ± 0.000 | - | 0.024 ± 0.002 | 0.042 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.005 ± 0.001 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.002 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.008 ± 0.000 | - | 0.012 ± 0.001 | - | 0.017 ± 0.001 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 1.023 ± 0.095 | - | 1.138 ± 0.031 | - | 2.267 ± 0.233 | 10.112 ± 2.818 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.071 ± 0.001 | - | 0.093 ± 0.002 | - | 0.114 ± 0.002 | 0.223 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.007 ± 0.001 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.013 ± 0.000 | - | 0.019 ± 0.000 | - | 0.025 ± 0.001 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.145 ± 0.002 | - | 0.115 ± 0.003 | - | 0.075 ± 0.002 | 0.245 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.206 ± 0.027 | - | 0.179 ± 0.024 | - | 0.099 ± 0.008 | 0.331 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.588 ± 0.017 | - | 0.553 ± 0.043 | - | 0.657 ± 0.016 | 0.679 ± 0.062 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x128x128,rhs=1` | 0.068 ± 0.009 | - | 0.070 ± 0.008 | - | 0.101 ± 0.003 | 0.156 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x32x32,rhs=1` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.021 ± 0.001 | 0.040 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.001 | 0.013 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.015 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.002 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.003 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x128x128,rhs=1` | 0.528 ± 0.025 | - | 0.557 ± 0.013 | - | 0.744 ± 0.009 | 0.983 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x32x32,rhs=1` | 0.039 ± 0.001 | - | 0.041 ± 0.000 | - | 0.063 ± 0.009 | 0.100 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.002 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.017 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.146 ± 0.005 | - | 0.165 ± 0.004 | - | 0.117 ± 0.002 | 0.216 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.131 ± 0.006 | - | 0.149 ± 0.007 | - | 0.168 ± 0.023 | 0.303 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.258 ± 0.006 | - | 0.298 ± 0.039 | - | 0.429 ± 0.015 | 0.827 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.130 ± 0.003 | - | 0.127 ± 0.005 | - | 0.100 ± 0.009 | 0.149 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.019 ± 0.000 | 0.009 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | - | 0.024 ± 0.001 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.019 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.019 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.019 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.019 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.022 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.020 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.020 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.002 | - | 0.022 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.271 ± 0.010 | - | 0.342 ± 0.020 | - | 0.404 ± 0.016 | 1.072 ± 0.253 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.022 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.032 ± 0.000 | - | 0.037 ± 0.002 | - | 0.049 ± 0.001 | 0.140 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.021 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.026 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x2x2` | 0.974 ± 0.024 | - | 0.966 ± 0.019 | - | 1.214 ± 0.103 | 1.739 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x4x4` | 3.258 ± 0.256 | - | 3.303 ± 0.030 | - | 4.748 ± 0.067 | 5.093 ± 0.353 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x8x8` | 10.407 ± 0.075 | - | 10.293 ± 0.414 | - | 15.114 ± 0.457 | 13.379 ± 0.665 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x128x128` | 3.287 ± 0.252 | - | 3.257 ± 0.224 | - | 2.730 ± 0.325 | 3.659 ± 0.103 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.002 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x32x32` | 0.162 ± 0.002 | - | 0.160 ± 0.016 | - | 0.163 ± 0.009 | 0.193 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x64x24` | 0.117 ± 0.004 | - | 0.118 ± 0.003 | - | 0.150 ± 0.015 | 0.187 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x8x8` | 0.014 ± 0.000 | - | 0.013 ± 0.000 | - | 0.025 ± 0.001 | 0.029 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.001 | - | 0.012 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x4x4` | 0.012 ± 0.001 | - | 0.014 ± 0.000 | - | 0.021 ± 0.001 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x8x8` | 0.032 ± 0.000 | - | 0.033 ± 0.000 | - | 0.050 ± 0.001 | 0.053 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.013 ± 0.001 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x4x4` | 0.016 ± 0.000 | - | 0.016 ± 0.000 | - | 0.026 ± 0.003 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x8x8` | 0.041 ± 0.002 | - | 0.043 ± 0.000 | - | 0.068 ± 0.001 | 0.061 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x128x128` | 25.392 ± 0.916 | - | 25.818 ± 0.677 | - | 21.666 ± 0.360 | 27.270 ± 1.050 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x2x2` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.018 ± 0.002 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x32x32` | 1.238 ± 0.028 | - | 1.203 ± 0.131 | - | 1.325 ± 0.174 | 1.254 ± 0.141 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x4x4` | 0.028 ± 0.000 | - | 0.029 ± 0.000 | - | 0.045 ± 0.001 | 0.049 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x8x8` | 0.080 ± 0.000 | - | 0.082 ± 0.000 | - | 0.128 ± 0.006 | 0.142 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 0.401 ± 0.037 | - | 0.397 ± 0.046 | - | 1.263 ± 0.019 | 1.743 ± 0.054 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 1.174 ± 0.006 | - | 1.272 ± 0.020 | - | 4.583 ± 0.236 | 2.528 ± 0.197 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 3.715 ± 0.344 | - | 3.699 ± 0.268 | - | 16.277 ± 0.275 | 6.912 ± 0.594 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 3.271 ± 0.070 | - | 3.200 ± 0.263 | - | 3.129 ± 0.032 | 5.670 ± 0.259 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.172 ± 0.021 | - | 0.185 ± 0.004 | - | 0.174 ± 0.011 | 0.176 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.125 ± 0.020 | - | 0.124 ± 0.007 | - | 0.182 ± 0.011 | 0.204 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.013 ± 0.000 | - | 0.016 ± 0.000 | - | 0.022 ± 0.001 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.001 | - | 0.016 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.011 ± 0.000 | - | 0.015 ± 0.000 | - | 0.021 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.029 ± 0.000 | - | 0.037 ± 0.002 | - | 0.052 ± 0.002 | 0.055 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.010 ± 0.001 | - | 0.016 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.015 ± 0.000 | - | 0.021 ± 0.000 | - | 0.027 ± 0.004 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.038 ± 0.000 | - | 0.047 ± 0.002 | - | 0.061 ± 0.000 | 0.061 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 11.074 ± 0.319 | - | 13.419 ± 3.571 | - | 23.994 ± 0.738 | 65.963 ± 30.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.010 ± 0.000 | - | 0.014 ± 0.001 | - | 0.024 ± 0.000 | 0.028 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.417 ± 0.003 | - | 0.479 ± 0.009 | - | 1.212 ± 0.141 | 0.659 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.029 ± 0.001 | - | 0.036 ± 0.000 | - | 0.044 ± 0.001 | 0.045 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.074 ± 0.001 | - | 0.099 ± 0.012 | - | 0.114 ± 0.001 | 0.139 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x2x2` | 0.774 ± 0.065 | - | 0.764 ± 0.006 | - | 1.018 ± 0.013 | 1.100 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x4x4` | 2.687 ± 0.080 | - | 2.692 ± 0.061 | - | 4.050 ± 0.149 | 3.516 ± 0.196 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x8x8` | 8.545 ± 0.108 | - | 8.536 ± 0.151 | - | 11.445 ± 0.223 | 10.798 ± 0.131 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x128x128` | 1.803 ± 0.035 | - | 1.869 ± 0.048 | - | 1.706 ± 0.045 | 2.066 ± 0.160 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x32x32` | 0.113 ± 0.003 | - | 0.113 ± 0.001 | - | 0.104 ± 0.021 | 0.148 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x64x24` | 0.075 ± 0.002 | - | 0.075 ± 0.003 | - | 0.083 ± 0.002 | 0.142 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.001 | - | 0.017 ± 0.001 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x4x4` | 0.012 ± 0.000 | - | 0.012 ± 0.000 | - | 0.021 ± 0.001 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x8x8` | 0.026 ± 0.000 | - | 0.027 ± 0.000 | - | 0.035 ± 0.001 | 0.043 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x4x4` | 0.014 ± 0.001 | - | 0.014 ± 0.000 | - | 0.025 ± 0.006 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x8x8` | 0.034 ± 0.000 | - | 0.035 ± 0.000 | - | 0.045 ± 0.004 | 0.054 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x128x128` | 15.036 ± 0.574 | - | 14.697 ± 0.232 | - | 13.263 ± 0.613 | 16.371 ± 0.649 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x2x2` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.016 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x32x32` | 0.879 ± 0.006 | - | 0.879 ± 0.024 | - | 0.791 ± 0.076 | 0.973 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x4x4` | 0.023 ± 0.000 | - | 0.025 ± 0.000 | - | 0.035 ± 0.000 | 0.041 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x8x8` | 0.067 ± 0.002 | - | 0.068 ± 0.001 | - | 0.086 ± 0.003 | 0.110 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.699 ± 0.032 | - | 0.960 ± 0.241 | - | 0.934 ± 0.073 | 1.081 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 0.950 ± 0.009 | - | 0.950 ± 0.062 | - | 3.673 ± 0.334 | 1.984 ± 0.332 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 2.912 ± 0.114 | - | 2.782 ± 0.105 | - | 12.370 ± 0.452 | 5.597 ± 0.125 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 1.807 ± 0.161 | - | 1.670 ± 0.154 | - | 1.751 ± 0.185 | 3.380 ± 0.868 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.113 ± 0.005 | - | 0.128 ± 0.003 | - | 0.120 ± 0.012 | 0.144 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.008 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.082 ± 0.002 | - | 0.096 ± 0.003 | - | 0.092 ± 0.002 | 0.122 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.012 ± 0.001 | - | 0.014 ± 0.000 | - | 0.018 ± 0.001 | 0.023 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.006 ± 0.004 | - | 0.009 ± 0.000 | - | 0.015 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.011 ± 0.000 | - | 0.015 ± 0.000 | - | 0.019 ± 0.003 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.024 ± 0.000 | - | 0.030 ± 0.000 | - | 0.038 ± 0.001 | 0.053 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.019 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.014 ± 0.000 | - | 0.019 ± 0.000 | - | 0.022 ± 0.001 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.032 ± 0.000 | - | 0.040 ± 0.000 | - | 0.048 ± 0.001 | 0.054 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 5.648 ± 0.265 | - | 6.141 ± 0.355 | - | 14.241 ± 0.842 | 25.705 ± 2.764 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.009 ± 0.001 | - | 0.014 ± 0.006 | - | 0.025 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.329 ± 0.014 | - | 0.290 ± 0.011 | - | 0.879 ± 0.080 | 0.493 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.024 ± 0.000 | - | 0.032 ± 0.001 | - | 0.037 ± 0.000 | 0.042 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.062 ± 0.001 | - | 0.083 ± 0.002 | - | 0.091 ± 0.003 | 0.110 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x2x2` | 0.447 ± 0.019 | - | unsupported | - | 0.271 ± 0.010 | 0.597 ± 0.053 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x4x4` | 1.808 ± 0.012 | - | unsupported | - | 1.674 ± 0.013 | 2.192 ± 0.110 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x8x8` | 5.147 ± 0.092 | - | unsupported | - | 4.284 ± 0.196 | 5.368 ± 0.309 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x128x128` | 1.094 ± 0.014 | - | unsupported | - | 0.817 ± 0.010 | 1.105 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.007 ± 0.001 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x32x32` | 0.050 ± 0.000 | - | unsupported | - | 0.046 ± 0.001 | 0.059 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x64x24` | 0.036 ± 0.003 | - | unsupported | - | 0.038 ± 0.001 | 0.047 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x4x4` | 0.007 ± 0.003 | - | unsupported | - | 0.011 ± 0.002 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | unsupported | - | 0.022 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x4x4` | 0.008 ± 0.000 | - | unsupported | - | 0.012 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x8x8` | 0.019 ± 0.000 | - | unsupported | - | 0.021 ± 0.000 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x128x128` | 8.702 ± 0.294 | - | unsupported | - | 7.198 ± 0.155 | 8.181 ± 0.376 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x32x32` | 0.382 ± 0.006 | - | unsupported | - | 0.306 ± 0.027 | 0.387 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x4x4` | 0.015 ± 0.000 | - | unsupported | - | 0.017 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x8x8` | 0.038 ± 0.002 | - | unsupported | - | 0.036 ± 0.001 | 0.047 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.429 ± 0.060 | - | unsupported | - | 0.426 ± 0.021 | 0.625 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 0.837 ± 0.039 | - | unsupported | - | 1.623 ± 0.006 | 1.297 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 2.206 ± 0.193 | - | unsupported | - | 5.647 ± 1.100 | 2.492 ± 0.370 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 1.203 ± 0.359 | - | unsupported | - | 1.005 ± 0.008 | 1.747 ± 0.100 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.058 ± 0.001 | - | unsupported | - | 0.043 ± 0.001 | 0.059 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | - | 0.011 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.043 ± 0.003 | - | unsupported | - | 0.044 ± 0.002 | 0.070 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.015 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.011 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | unsupported | - | 0.018 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.013 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.024 ± 0.000 | - | unsupported | - | 0.023 ± 0.000 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 3.476 ± 0.222 | - | unsupported | - | 7.836 ± 0.392 | 15.019 ± 2.247 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.001 | - | unsupported | - | 0.013 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.151 ± 0.023 | - | unsupported | - | 0.305 ± 0.009 | 0.269 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.016 ± 0.000 | - | unsupported | - | 0.018 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.045 ± 0.001 | - | unsupported | - | 0.038 ± 0.000 | 0.051 ± 0.001 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x16x16,rhs=1` | 1.205 ± 0.013 | - | unsupported | - | 1.411 ± 0.011 | 3.121 ± 0.064 | 2.215 ± 0.167 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.091 ± 0.001 | - | unsupported | - | 0.046 ± 0.002 | 0.103 ± 0.003 | 0.074 ± 0.006 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.143 ± 0.006 | - | unsupported | - | 0.061 ± 0.004 | 0.151 ± 0.003 | 0.132 ± 0.034 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.359 ± 0.044 | - | unsupported | - | 0.420 ± 0.022 | 0.436 ± 0.029 | 0.555 ± 0.010 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.630 ± 0.035 | - | unsupported | - | 0.505 ± 0.024 | 1.297 ± 0.081 | 2.337 ± 0.167 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.128 ± 0.003 | - | unsupported | - | 0.050 ± 0.001 | 0.096 ± 0.004 | 0.091 ± 0.007 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.204 ± 0.014 | - | unsupported | - | 0.069 ± 0.001 | 0.152 ± 0.011 | 0.150 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.207 ± 0.019 | - | unsupported | - | 0.152 ± 0.004 | 0.648 ± 0.067 | 0.579 ± 0.045 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.514 ± 0.011 | - | unsupported | - | 0.520 ± 0.038 | 0.827 ± 0.063 | 0.273 ± 0.012 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.042 ± 0.000 | - | unsupported | - | 0.031 ± 0.001 | 0.167 ± 0.003 | 0.047 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.056 ± 0.002 | - | unsupported | - | 0.041 ± 0.001 | 0.195 ± 0.013 | 0.071 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.184 ± 0.006 | - | unsupported | - | 0.253 ± 0.006 | 0.336 ± 0.030 | 0.124 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.261 ± 0.030 | - | unsupported | - | 0.605 ± 0.059 | 1.216 ± 0.045 | 0.291 ± 0.010 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.059 ± 0.000 | - | unsupported | - | 0.046 ± 0.003 | 0.161 ± 0.008 | 0.052 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.075 ± 0.002 | - | unsupported | - | 0.063 ± 0.001 | 0.204 ± 0.028 | 0.078 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.117 ± 0.002 | - | unsupported | - | 0.273 ± 0.012 | 0.339 ± 0.014 | 0.133 ± 0.004 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.284 ± 0.016 | - | 0.312 ± 0.042 | - | 0.242 ± 0.015 | 0.400 ± 0.016 | 0.163 ± 0.004 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.031 ± 0.000 | - | 0.033 ± 0.000 | - | 0.069 ± 0.004 | 0.074 ± 0.001 | 0.040 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.040 ± 0.000 | - | 0.040 ± 0.000 | - | 0.076 ± 0.002 | 0.089 ± 0.007 | 0.057 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.109 ± 0.014 | - | 0.104 ± 0.001 | - | 0.134 ± 0.006 | 0.149 ± 0.022 | 0.091 ± 0.005 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.105 ± 0.011 | - | 0.113 ± 0.012 | - | 0.307 ± 0.019 | 0.578 ± 0.027 | 0.173 ± 0.015 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.041 ± 0.001 | - | 0.046 ± 0.005 | - | 0.081 ± 0.007 | 0.069 ± 0.007 | 0.044 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.039 ± 0.000 | - | 0.058 ± 0.000 | - | 0.098 ± 0.001 | 0.090 ± 0.004 | 0.062 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.055 ± 0.001 | - | 0.052 ± 0.001 | - | 0.167 ± 0.009 | 0.169 ± 0.009 | 0.099 ± 0.003 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 1 | `1536x1536` | 22.336 ± 0.352 | - | 22.694 ± 0.608 | - | 37.694 ± 0.865 | 51.599 ± 0.484 | 40.149 ± 7.988 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 12.930 ± 0.749 | - | 13.024 ± 0.709 | - | 16.367 ± 0.193 | 38.979 ± 3.662 | 31.495 ± 11.097 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 1 | `1024x1024` | 17.450 ± 0.199 | - | 12.889 ± 0.324 | - | 13.609 ± 0.400 | 18.181 ± 0.500 | 15.297 ± 4.483 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 12.235 ± 0.948 | - | 8.131 ± 0.515 | - | 6.470 ± 0.203 | 11.729 ± 0.621 | 10.305 ± 4.112 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 1 | `160x160` | 6.128 ± 0.585 | - | 6.279 ± 0.146 | - | 5.987 ± 0.138 | 6.908 ± 0.021 | 6.647 ± 0.536 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 9.237 ± 0.221 | - | 9.281 ± 0.233 | - | 7.363 ± 0.360 | 10.775 ± 0.433 | 10.880 ± 0.558 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 1 | `192x192` | 7.911 ± 0.076 | - | 7.903 ± 0.331 | - | 7.043 ± 0.497 | 8.508 ± 0.406 | 7.412 ± 0.306 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 11.082 ± 0.240 | - | 11.131 ± 0.619 | - | 9.221 ± 0.788 | 13.705 ± 0.311 | 13.406 ± 0.088 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 1 | `512x512` | 10.456 ± 0.112 | - | 10.515 ± 0.178 | - | 12.090 ± 0.399 | 26.606 ± 0.765 | 10.871 ± 0.912 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 10.975 ± 0.353 | - | 10.920 ± 0.351 | - | 11.002 ± 0.601 | 24.649 ± 0.564 | 10.664 ± 0.447 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `256x128` | 0.215 ± 0.014 | 0.217 ± 0.009 | unsupported | - | 0.286 ± 0.027 | 0.701 ± 0.014 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `768x384` | 3.881 ± 0.114 | 3.848 ± 0.084 | unsupported | - | 5.328 ± 0.104 | 7.834 ± 0.104 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.251 ± 0.026 | 0.255 ± 0.015 | unsupported | - | 0.209 ± 0.023 | 1.751 ± 0.410 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 3.162 ± 0.176 | 3.172 ± 0.236 | unsupported | - | 2.937 ± 0.094 | 10.391 ± 0.360 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 1 | `768x768` | 20.681 ± 0.238 | - | 19.911 ± 0.474 | - | 18.432 ± 0.594 | 37.606 ± 0.212 | 21.520 ± 0.715 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 15.473 ± 1.665 | - | 13.801 ± 0.500 | - | 9.849 ± 0.866 | 21.988 ± 1.304 | 14.843 ± 0.036 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 1 | `768x384,rhs=16` | - | 10.890 ± 0.261 | 10.584 ± 0.609 | - | 4.986 ± 0.294 | 42.276 ± 0.877 | 4.630 ± 0.562 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 7.001 ± 0.469 | 6.573 ± 0.717 | - | 3.345 ± 0.084 | 48.327 ± 1.605 | 5.392 ± 0.088 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 1 | `1024x1024` | 17.307 ± 0.542 | - | 17.427 ± 0.038 | - | 21.655 ± 0.562 | 28.429 ± 0.153 | 22.957 ± 18.073 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 11.830 ± 0.329 | - | 11.615 ± 0.572 | - | 10.245 ± 0.920 | 20.959 ± 2.063 | 24.569 ± 2.114 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 1 | `2048x2048` | 1.085 ± 0.035 | - | 1.196 ± 0.008 | - | 1.107 ± 0.032 | 15.492 ± 1.359 | 1.522 ± 0.046 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.510 ± 0.012 | - | 0.588 ± 0.013 | - | 1.125 ± 0.022 | 4.074 ± 1.494 | 1.773 ± 0.017 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 1 | `512x256` | 11.309 ± 0.222 | - | 11.250 ± 0.387 | - | 19.403 ± 0.660 | 14.052 ± 1.014 | 15.189 ± 1.403 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 11.544 ± 0.484 | - | 11.204 ± 0.554 | - | 48.822 ± 1.351 | 19.046 ± 2.117 | 19.504 ± 5.676 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 1 | `512x256` | 11.351 ± 0.324 | - | 11.227 ± 0.189 | - | 19.735 ± 0.365 | 13.663 ± 0.732 | 14.095 ± 0.774 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 11.501 ± 0.768 | - | 11.919 ± 0.412 | - | 49.703 ± 2.499 | 19.916 ± 0.836 | 19.602 ± 1.128 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `256x128` | 0.813 ± 0.079 | 0.832 ± 0.051 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `768x384` | 18.601 ± 1.689 | 18.328 ± 0.329 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.945 ± 0.024 | 0.925 ± 0.018 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 11.344 ± 0.509 | 10.842 ± 0.684 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `256x128` | 0.788 ± 0.085 | 0.842 ± 0.013 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `768x384` | 19.153 ± 0.201 | 18.516 ± 0.450 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.907 ± 0.046 | 0.949 ± 0.030 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 10.983 ± 0.225 | 11.118 ± 0.249 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 1 | `1024x1024` | 16.996 ± 0.459 | - | 12.372 ± 0.160 | - | 13.718 ± 0.159 | 17.958 ± 0.309 | 15.065 ± 0.606 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 11.945 ± 0.927 | - | 8.006 ± 0.384 | - | 6.361 ± 0.224 | 12.986 ± 1.783 | 10.295 ± 2.674 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 1 | `768x384` | - | 37.725 ± 1.666 | 37.079 ± 0.765 | - | 82.952 ± 1.097 | 46.455 ± 1.020 | 43.796 ± 0.941 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 24.187 ± 0.370 | 24.569 ± 0.881 | - | 184.829 ± 5.777 | 51.983 ± 2.460 | 53.496 ± 6.759 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 1 | `4096x4096,rhs=64` | 21.678 ± 0.100 | - | 21.916 ± 0.270 | - | 17.983 ± 0.787 | 143.417 ± 9.777 | 19.606 ± 1.080 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 12.676 ± 0.604 | - | 12.636 ± 0.919 | - | 8.841 ± 0.174 | 135.502 ± 9.396 | 14.510 ± 0.263 | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `1024x64` | 0.077 ± 0.001 | 0.077 ± 0.002 | 0.078 ± 0.001 | 1 | 0.082 ± 0.016 | 0.029 ± 0.008 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `4096x256` | 1.220 ± 0.087 | 1.283 ± 0.013 | 1.230 ± 0.033 | 1 | 0.641 ± 0.013 | 1.315 ± 0.427 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.044 ± 0.002 | 0.044 ± 0.003 | 0.045 ± 0.006 | 1 | 0.047 ± 0.005 | 0.034 ± 0.008 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.574 ± 0.022 | 0.579 ± 0.114 | 0.584 ± 0.086 | 1 | 0.329 ± 0.007 | 0.639 ± 0.074 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `1024x64` | 0.037 ± 0.001 | 0.037 ± 0.000 | 0.039 ± 0.004 | 1 | 0.084 ± 0.009 | 0.201 ± 0.007 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `4096x256` | 0.581 ± 0.021 | 0.642 ± 0.013 | 0.618 ± 0.008 | 1 | 1.258 ± 0.089 | 2.244 ± 0.047 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.024 ± 0.001 | 0.024 ± 0.021 | 0.026 ± 0.001 | 1 | 0.058 ± 0.016 | 0.139 ± 0.004 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.302 ± 0.025 | 0.304 ± 0.016 | 0.311 ± 0.030 | 1 | 0.496 ± 0.045 | 0.976 ± 0.048 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `1024x64` | 0.126 ± 0.003 | 0.126 ± 0.003 | 0.129 ± 0.002 | 1 | 0.164 ± 0.010 | 0.159 ± 0.008 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `4096x256` | 1.911 ± 0.019 | 2.196 ± 0.030 | 1.976 ± 0.019 | 1 | 3.020 ± 0.026 | 1.582 ± 0.025 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.057 ± 0.005 | 0.055 ± 0.005 | 0.057 ± 0.011 | 1 | 0.077 ± 0.004 | 0.118 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 0.824 ± 0.040 | 0.823 ± 0.069 | 0.875 ± 0.054 | 1 | 1.105 ± 0.077 | 0.863 ± 0.038 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.035 ± 0.001 | 0.035 ± 0.001 | 0.123 ± 0.001 | 11 | 0.123 ± 0.005 | 0.164 ± 0.005 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.477 ± 0.045 | 0.475 ± 0.059 | 1.045 ± 0.148 | 11 | 0.815 ± 0.029 | 2.035 ± 0.091 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.021 ± 0.001 | 0.021 ± 0.002 | 0.094 ± 0.005 | 11 | 0.057 ± 0.002 | 0.151 ± 0.006 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.185 ± 0.063 | 0.187 ± 0.021 | 0.724 ± 0.063 | 11 | 0.770 ± 0.016 | 1.332 ± 0.081 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.036 ± 0.011 | 0.036 ± 0.005 | 0.057 ± 0.003 | 11 | 0.171 ± 0.005 | 0.148 ± 0.004 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.772 ± 0.109 | 0.786 ± 0.115 | 1.158 ± 0.097 | 11 | 2.487 ± 0.018 | 1.851 ± 0.047 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.036 ± 0.001 | 0.036 ± 0.002 | 0.094 ± 0.002 | 11 | 0.179 ± 0.015 | 0.137 ± 0.009 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.344 ± 0.052 | 0.347 ± 0.039 | 0.649 ± 0.049 | 11 | 1.875 ± 0.009 | 1.178 ± 0.171 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.107 ± 0.004 | 0.108 ± 0.006 | 0.198 ± 0.002 | 10 | 0.082 ± 0.005 | 0.245 ± 0.003 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 1.192 ± 0.073 | 1.193 ± 0.089 | 1.675 ± 0.354 | 10 | 0.823 ± 0.008 | 3.378 ± 0.060 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.060 ± 0.002 | 0.059 ± 0.006 | 0.130 ± 0.004 | 10 | 0.050 ± 0.002 | 0.238 ± 0.011 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.516 ± 0.027 | 0.509 ± 0.028 | 0.996 ± 0.129 | 10 | 0.356 ± 0.038 | 2.094 ± 0.089 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.070 ± 0.011 | 0.068 ± 0.006 | 0.074 ± 0.007 | 10 | 0.082 ± 0.005 | 0.175 ± 0.001 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.311 ± 0.057 | 1.287 ± 0.014 | 1.402 ± 0.276 | 10 | 2.013 ± 0.018 | 2.261 ± 0.048 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.053 ± 0.001 | 0.051 ± 0.008 | 0.120 ± 0.022 | 10 | 0.099 ± 0.005 | 0.163 ± 0.008 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.620 ± 0.033 | 0.589 ± 0.047 | 0.808 ± 0.137 | 10 | 0.549 ± 0.021 | 1.384 ± 0.093 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.197 ± 0.004 | 0.200 ± 0.010 | 0.246 ± 0.005 | 13 | unsupported | 0.260 ± 0.007 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 2.848 ± 0.092 | 2.827 ± 0.117 | 2.723 ± 0.120 | 13 | unsupported | 4.332 ± 0.088 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.097 ± 0.007 | 0.095 ± 0.011 | 0.157 ± 0.017 | 13 | unsupported | 0.287 ± 0.014 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 1.256 ± 0.033 | 1.287 ± 0.106 | 1.516 ± 0.050 | 13 | unsupported | 2.642 ± 0.195 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.168 ± 0.003 | 0.163 ± 0.008 | 0.116 ± 0.010 | 13 | unsupported | 0.194 ± 0.007 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 2.594 ± 0.071 | 2.538 ± 0.089 | 2.240 ± 0.159 | 13 | unsupported | 3.192 ± 0.091 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.112 ± 0.006 | 0.101 ± 0.007 | 0.156 ± 0.025 | 13 | unsupported | 0.192 ± 0.004 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 1.211 ± 0.102 | 1.214 ± 0.070 | 1.261 ± 0.045 | 13 | unsupported | 1.995 ± 0.086 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.013 ± 0.001 | 0.014 ± 0.000 | 0.014 ± 0.001 | 3 | 0.012 ± 0.001 | 0.044 ± 0.004 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.149 ± 0.015 | 0.150 ± 0.006 | 0.151 ± 0.001 | 3 | 0.149 ± 0.005 | 0.261 ± 0.011 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.014 ± 0.002 | 0.016 ± 0.002 | 0.016 ± 0.002 | 3 | 0.013 ± 0.001 | 0.038 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.062 ± 0.003 | 0.067 ± 0.009 | 0.064 ± 0.002 | 3 | 0.059 ± 0.004 | 0.174 ± 0.006 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.011 ± 0.001 | 0.011 ± 0.001 | 0.011 ± 0.002 | 3 | 0.007 ± 0.001 | 0.031 ± 0.005 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.159 ± 0.001 | 0.157 ± 0.005 | 0.162 ± 0.002 | 3 | 0.238 ± 0.005 | 0.183 ± 0.008 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.014 ± 0.000 | 0.016 ± 0.000 | 0.015 ± 0.002 | 3 | 0.012 ± 0.001 | 0.016 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.087 ± 0.004 | 0.087 ± 0.004 | 0.088 ± 0.013 | 3 | 0.078 ± 0.012 | 0.192 ± 0.009 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.020 ± 0.009 | 0.018 ± 0.004 | 0.064 ± 0.002 | 7 | 0.070 ± 0.004 | 0.153 ± 0.013 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.342 ± 0.164 | 0.349 ± 0.171 | 0.626 ± 0.134 | 7 | 0.780 ± 0.024 | 1.901 ± 0.158 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.016 ± 0.002 | 0.017 ± 0.001 | 0.050 ± 0.002 | 7 | 0.076 ± 0.003 | 0.143 ± 0.013 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.161 ± 0.043 | 0.160 ± 0.022 | 0.375 ± 0.065 | 7 | 0.413 ± 0.017 | 1.252 ± 0.036 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.023 ± 0.016 | 0.021 ± 0.008 | 0.033 ± 0.004 | 7 | 0.111 ± 0.001 | 0.138 ± 0.008 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.614 ± 0.157 | 0.616 ± 0.157 | 0.676 ± 0.133 | 7 | 2.621 ± 0.073 | 1.735 ± 0.040 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.026 ± 0.001 | 0.028 ± 0.002 | 0.048 ± 0.003 | 7 | 0.158 ± 0.006 | 0.133 ± 0.006 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.264 ± 0.051 | 0.268 ± 0.029 | 0.311 ± 0.026 | 7 | 1.572 ± 0.093 | 1.340 ± 0.037 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `1024x64` | 0.029 ± 0.003 | 0.029 ± 0.001 | 0.030 ± 0.001 | 1 | 0.067 ± 0.005 | 0.160 ± 0.003 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `4096x256` | 0.441 ± 0.069 | 0.534 ± 0.037 | 0.477 ± 0.030 | 1 | 1.377 ± 0.075 | 1.526 ± 0.049 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.020 ± 0.001 | 0.020 ± 0.001 | 0.020 ± 0.002 | 1 | 0.058 ± 0.003 | 0.129 ± 0.003 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.233 ± 0.010 | 0.216 ± 0.012 | 0.233 ± 0.036 | 1 | 0.536 ± 0.019 | 0.882 ± 0.020 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `1024x64` | 0.030 ± 0.001 | 0.030 ± 0.003 | 0.031 ± 0.003 | 1 | 0.070 ± 0.006 | 0.161 ± 0.002 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `4096x256` | 0.480 ± 0.061 | 0.519 ± 0.040 | 0.496 ± 0.023 | 1 | 1.386 ± 0.071 | 1.554 ± 0.056 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.020 ± 0.001 | 0.020 ± 0.000 | 0.021 ± 0.002 | 1 | 0.057 ± 0.002 | 0.116 ± 0.006 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.224 ± 0.009 | 0.235 ± 0.022 | 0.255 ± 0.171 | 1 | 0.548 ± 0.038 | 0.897 ± 0.049 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.054 ± 0.005 | 0.051 ± 0.004 | 0.214 ± 0.010 | 9 | 0.088 ± 0.010 | 0.246 ± 0.003 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.811 ± 0.055 | 0.795 ± 0.065 | 1.871 ± 0.069 | 9 | 0.954 ± 0.009 | 3.216 ± 0.105 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.039 ± 0.002 | 0.038 ± 0.003 | 0.127 ± 0.007 | 9 | 0.049 ± 0.002 | 0.235 ± 0.006 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.333 ± 0.032 | 0.363 ± 0.018 | 1.151 ± 0.064 | 9 | 0.370 ± 0.029 | 2.124 ± 0.102 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.054 ± 0.013 | 0.051 ± 0.003 | 0.085 ± 0.001 | 9 | 0.101 ± 0.007 | 0.172 ± 0.004 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.972 ± 0.039 | 0.930 ± 0.055 | 1.387 ± 0.050 | 9 | 2.181 ± 0.144 | 2.137 ± 0.078 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.039 ± 0.001 | 0.037 ± 0.002 | 0.112 ± 0.001 | 9 | 0.105 ± 0.004 | 0.160 ± 0.006 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.474 ± 0.056 | 0.432 ± 0.035 | 0.829 ± 0.047 | 9 | 0.521 ± 0.028 | 1.444 ± 0.174 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `1024x64` | 0.091 ± 0.005 | 0.092 ± 0.016 | 0.092 ± 0.002 | 1 | 0.144 ± 0.002 | 0.270 ± 0.013 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `4096x256` | 1.407 ± 0.006 | 1.532 ± 0.015 | 1.442 ± 0.003 | 1 | 2.637 ± 0.027 | 3.402 ± 0.056 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.045 ± 0.001 | 0.045 ± 0.002 | 0.046 ± 0.004 | 1 | 0.103 ± 0.004 | 0.194 ± 0.012 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 0.645 ± 0.069 | 0.612 ± 0.053 | 0.677 ± 0.050 | 1 | 0.935 ± 0.047 | 1.827 ± 0.066 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.725 ± 0.004 | 0.747 ± 0.018 | 0.724 ± 0.005 | 43 | 0.312 ± 0.002 | 0.161 ± 0.005 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 11.409 ± 0.232 | 11.877 ± 0.295 | 11.959 ± 0.260 | 49 | 6.561 ± 0.066 | 1.565 ± 0.054 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.489 ± 0.013 | 0.500 ± 0.023 | 0.500 ± 0.028 | 43 | 0.230 ± 0.011 | 0.125 ± 0.003 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 6.185 ± 0.165 | 6.206 ± 0.134 | 6.369 ± 0.172 | 49 | 2.688 ± 0.144 | 0.934 ± 0.019 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.716 ± 0.006 | 0.742 ± 0.006 | 0.730 ± 0.006 | 43 | 0.363 ± 0.008 | 0.171 ± 0.004 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 12.334 ± 0.271 | 12.482 ± 0.928 | 12.872 ± 0.867 | 49 | 5.787 ± 0.046 | 1.908 ± 0.090 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.519 ± 0.017 | 0.536 ± 0.018 | 0.523 ± 0.027 | 43 | 0.254 ± 0.014 | 0.123 ± 0.022 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 6.561 ± 0.216 | 6.642 ± 0.240 | 6.661 ± 0.163 | 49 | 2.822 ± 0.080 | 1.104 ± 0.015 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 1 | `33554432` | 57.631 ± 0.961 | - | unsupported | - | 54.405 ± 1.463 | - | 53.327 ± 0.946 | 57.028 ± 0.536 |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 24.173 ± 0.409 | - | unsupported | - | 24.116 ± 0.220 | - | 54.191 ± 0.994 | 25.875 ± 0.189 |
| cpu/output_reuse | `conj_into` | - | c64 | 1 | `16777216` | 43.505 ± 0.502 | - | unsupported | - | 40.642 ± 0.220 | - | 38.197 ± 0.911 | 44.195 ± 0.457 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 17.703 ± 0.425 | - | unsupported | - | 17.196 ± 0.333 | - | 38.255 ± 0.550 | 18.798 ± 0.519 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 1 | `33554432` | 22.564 ± 0.959 | - | unsupported | - | 40.767 ± 0.133 | - | 19.955 ± 1.154 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 17.644 ± 0.324 | - | unsupported | - | 17.449 ± 0.443 | - | 22.137 ± 0.633 | - |
| cpu/output_reuse | `div_into` | - | f64 | 1 | `33554432` | 56.958 ± 1.410 | - | unsupported | - | 54.158 ± 0.455 | - | 53.731 ± 0.766 | 57.797 ± 0.564 |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 24.356 ± 0.251 | - | unsupported | - | 23.909 ± 0.885 | - | 53.180 ± 0.911 | 26.031 ± 0.695 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 1 | `1024x1024` | 25.642 ± 0.178 | - | unsupported | - | 23.788 ± 0.957 | - | 23.166 ± 0.712 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 14.201 ± 0.950 | - | unsupported | - | 11.553 ± 0.929 | - | 13.257 ± 0.095 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 1 | `1024x1024` | 25.100 ± 0.430 | - | unsupported | - | 24.044 ± 0.954 | - | 23.011 ± 0.472 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 14.626 ± 0.268 | - | unsupported | - | 11.674 ± 0.636 | - | 13.023 ± 0.142 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 1 | `33554432` | 56.884 ± 1.032 | - | unsupported | - | 53.922 ± 0.922 | - | 53.631 ± 0.960 | 57.857 ± 0.530 |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 23.606 ± 0.178 | - | unsupported | - | 22.724 ± 0.362 | - | 53.721 ± 0.837 | 26.141 ± 1.833 |
| cpu/output_reuse | `neg_into` | - | f64 | 1 | `33554432` | 40.965 ± 1.149 | - | unsupported | - | 40.361 ± 0.513 | - | 39.683 ± 0.928 | 41.337 ± 0.364 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 17.115 ± 0.255 | - | unsupported | - | 15.977 ± 0.319 | - | 38.897 ± 0.577 | 18.028 ± 0.184 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `256x256,rhs=16` | 0.362 ± 0.013 | unsupported | unsupported | - | 0.421 ± 0.044 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `768x768,rhs=16` | 5.973 ± 0.175 | unsupported | unsupported | - | 7.022 ± 0.148 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.449 ± 0.022 | unsupported | unsupported | - | 0.363 ± 0.022 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 4.410 ± 0.092 | unsupported | unsupported | - | 3.617 ± 0.163 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 1 | `33554432` | 56.893 ± 1.426 | - | unsupported | - | 54.135 ± 0.492 | - | 53.045 ± 1.632 | 58.835 ± 2.422 |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 23.842 ± 0.491 | - | unsupported | - | 23.345 ± 0.225 | - | 53.537 ± 0.498 | 26.677 ± 3.546 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 1 | `8192x1 -> 8192x4096` | 95.966 ± 2.858 | - | 0.001 ± 0.000 | - | 98.622 ± 0.934 | 94.672 ± 0.969 | 104.588 ± 1.062 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 38.560 ± 0.316 | - | 0.001 ± 0.000 | - | 31.377 ± 0.605 | 52.012 ± 1.470 | 108.226 ± 1.286 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 1 | `33554432` | 60.550 ± 0.652 | - | 60.757 ± 0.287 | - | 65.922 ± 1.349 | 62.677 ± 1.103 | 64.246 ± 0.754 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 21.630 ± 1.042 | - | 22.141 ± 0.889 | - | 23.028 ± 0.448 | 33.293 ± 0.525 | 69.592 ± 0.350 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 1 | `8192 -> 8192x8192` | 189.116 ± 1.829 | - | 190.777 ± 1.909 | - | 188.761 ± 1.442 | 192.083 ± 2.800 | 197.623 ± 2.784 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 62.443 ± 0.829 | - | 62.457 ± 0.411 | - | 64.292 ± 1.695 | 102.488 ± 1.420 | 209.507 ± 2.132 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 1 | `8388608x2x2 -> 8388608x2` | 50.998 ± 0.886 | - | 52.469 ± 1.681 | - | 68.903 ± 0.423 | 57.325 ± 0.328 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 17.357 ± 0.356 | - | 17.623 ± 0.367 | - | 24.756 ± 0.655 | 30.874 ± 1.140 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 1 | `33554432 -> 8192x4096` | 138.261 ± 1.483 | - | 0.001 ± 0.000 | - | 109.930 ± 1.020 | 115.950 ± 2.839 | 142.576 ± 0.361 | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 36.951 ± 0.456 | - | 0.001 ± 0.000 | - | 36.678 ± 0.528 | 48.408 ± 5.758 | 156.108 ± 8.520 | - |
| cpu/structural_shape | `transpose` | - | f64 | 1 | `4096x4096` | 97.214 ± 1.537 | - | 0.001 ± 0.000 | - | 72.423 ± 1.383 | 81.129 ± 9.457 | 215.938 ± 11.471 | 79.794 ± 2.848 |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 31.045 ± 1.562 | - | 0.001 ± 0.000 | - | 68.246 ± 1.153 | 41.301 ± 0.602 | 219.997 ± 2.406 | 35.202 ± 1.636 |
| cpu/structural_shape | `tril` | - | f64 | 1 | `4096x4096` | 51.636 ± 0.305 | - | 51.408 ± 0.872 | - | 61.043 ± 0.742 | 52.876 ± 2.295 | 69.006 ± 2.574 | - |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 19.137 ± 0.345 | - | 18.420 ± 0.231 | - | 21.346 ± 0.466 | 28.212 ± 0.089 | 73.814 ± 1.653 | - |
| cpu/structural_shape | `triu` | - | f64 | 1 | `4096x4096` | 52.524 ± 0.847 | - | 51.411 ± 0.557 | - | 56.996 ± 0.443 | 53.776 ± 0.878 | 69.425 ± 2.341 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 18.807 ± 0.430 | - | 18.958 ± 0.373 | - | 20.221 ± 1.382 | 28.517 ± 0.773 | 75.842 ± 1.538 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 1 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 4 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.001 | - | 0.000 ± 0.000 | - |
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
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 7.312281 | 457017.56 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 4.053034 | 253314.63 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 3.989716 | 249357.25 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 5.744872 | 359054.50 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 1.893899 | 118368.69 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 1.858287 | 116142.94 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 6.619835 | 413739.69 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 3.467244 | 216702.75 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 3.493052 | 218315.75 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 4.981731 | 311358.19 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 1.732781 | 108298.81 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 1.691138 | 105696.12 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 19.167637 | 1197977.31 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 19.265328 | 1204083.00 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 9.018299 | 563643.69 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 9.058137 | 566133.56 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 17.899794 | 1118737.12 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 17.924637 | 1120289.81 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 8.348705 | 521794.06 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 8.179377 | 511211.06 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 11.223104 | 701444.00 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 4.574777 | 285923.56 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 3.437558 | 214847.38 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 3.474148 | 217134.25 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 125.337680 | 7833605.00 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 85.243206 | 5327700.38 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 62.103168 | 3881448.00 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 61.565122 | 3847820.12 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 28.011907 | 1750744.19 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 3.338589 | 208661.81 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 4.016159 | 251009.94 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 4.080869 | 255054.31 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 166.250919 | 10390682.44 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 46.987417 | 2936713.56 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 50.587307 | 3161706.69 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 50.756536 | 3172283.50 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 13.009024 | 813064.00 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 13.308882 | 831805.12 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 297.609631 | 18600601.94 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 293.242658 | 18327666.12 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 15.120000 | 945000.00 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 14.796678 | 924792.38 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 181.507708 | 11344231.75 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 173.468039 | 10841752.44 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 12.603527 | 787720.44 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 13.476051 | 842253.19 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 306.440058 | 19152503.62 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 296.250539 | 18515658.69 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 14.510843 | 906927.69 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 15.190395 | 949399.69 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 175.731625 | 10983226.56 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 177.884371 | 11117773.19 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.845651 | 28838.30 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.218211 | 81534.55 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.900560 | 76571.25 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.936439 | 77131.86 |
| erf | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.967017 | 77609.64 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.522478 | 1315309.75 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.130934 | 641366.75 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.760019 | 1220002.38 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.264663 | 1283082.88 |
| erf | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.838184 | 1229773.00 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.181679 | 34088.73 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.036816 | 47450.25 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.787794 | 43559.28 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.802596 | 43790.56 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.865801 | 44778.14 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.111288 | 638911.00 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.634143 | 329267.88 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.592753 | 574094.12 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.633261 | 579157.62 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.669992 | 583749.00 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.887178 | 201362.16 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.345084 | 83516.94 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.398936 | 37483.38 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.343796 | 36621.81 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.481843 | 38778.80 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.948243 | 2243530.38 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.066753 | 1258344.12 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.644059 | 580507.38 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.135058 | 641882.25 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.940816 | 617602.00 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.869112 | 138579.88 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.722314 | 58161.16 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.517324 | 23708.19 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.542960 | 24108.75 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.640639 | 25634.98 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.811750 | 976468.75 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.969827 | 496228.38 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.418809 | 302351.12 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.429225 | 303653.12 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.490082 | 311260.25 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.150173 | 158596.45 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.522801 | 164418.77 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.081035 | 126266.17 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 8.079605 | 126243.83 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 8.227153 | 128549.27 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.654879 | 1581859.88 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 24.163280 | 3020410.00 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 15.289676 | 1911209.50 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 17.568237 | 2196029.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 15.806384 | 1975798.00 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.544528 | 117883.25 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.952185 | 77377.89 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.616008 | 56500.12 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.550548 | 55477.31 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.626754 | 56668.03 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.905937 | 863242.12 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.836673 | 1104584.12 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.589792 | 823724.00 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.585885 | 823235.62 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 7.000565 | 875070.62 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.514034 | 164281.78 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.899340 | 123427.19 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.217863 | 34654.11 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.230402 | 34850.03 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 7.874295 | 123035.86 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.282692 | 2035336.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.519912 | 814989.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.818185 | 477273.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.801667 | 475208.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 8.356651 | 1044581.37 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.666363 | 151036.92 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.676834 | 57450.53 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.350750 | 21105.47 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.368146 | 21377.28 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.012772 | 93949.56 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.659094 | 1332386.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.157649 | 769706.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.481236 | 185154.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.497679 | 187209.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.792064 | 724008.00 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.461541 | 147836.58 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.922670 | 170666.72 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.312872 | 36138.62 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.278687 | 35604.48 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.650326 | 57036.34 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.811901 | 1851487.62 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 19.899318 | 2487414.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.174241 | 771780.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.285650 | 785706.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.260275 | 1157534.38 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.769328 | 137020.75 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.472030 | 179250.47 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.301621 | 35962.83 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.314926 | 36170.72 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.024039 | 94125.61 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.425271 | 1178158.88 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 14.996346 | 1874543.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.748627 | 343578.38 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.772708 | 346588.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.188234 | 648529.25 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.687658 | 245119.66 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.275542 | 82430.34 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.820746 | 106574.16 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.895013 | 107734.58 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 12.687429 | 198241.08 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 27.022905 | 3377863.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.584437 | 823054.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.538566 | 1192320.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.547575 | 1193446.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.401316 | 1675164.50 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.240756 | 238136.81 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.179186 | 49674.78 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.817280 | 59645.00 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.757176 | 58705.88 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 8.351198 | 130487.47 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.750197 | 2093774.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.845009 | 355626.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.127879 | 515984.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.074284 | 509285.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 7.964579 | 995572.38 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.206884 | 175107.56 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.226583 | 81665.36 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.479729 | 69995.77 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.365213 | 68206.45 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.763936 | 74436.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.086214 | 2260776.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 16.105852 | 2013231.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.487501 | 1310937.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.294776 | 1286847.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 11.218627 | 1402328.38 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.447752 | 163246.12 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.340182 | 99065.34 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.372278 | 52691.84 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.232453 | 50507.08 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.708835 | 120450.55 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.075306 | 1384413.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.392909 | 549113.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.963570 | 620446.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.709139 | 588642.38 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.467052 | 808381.50 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.671874 | 260498.03 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.587631 | 196681.73 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.785502 | 199773.47 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 15.726369 | 245724.52 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 34.659953 | 4332494.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 22.781595 | 2847699.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 22.616095 | 2827011.88 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 21.786734 | 2723341.75 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 18.399449 | 287491.39 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.194588 | 96790.44 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.073911 | 94904.86 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 10.024631 | 156634.86 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 21.132573 | 2641571.62 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 10.049210 | 1256151.25 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 10.294138 | 1286767.25 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 12.126654 | 1515831.75 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.411590 | 193931.09 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 10.724721 | 167573.77 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 10.410262 | 162660.34 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 7.396450 | 115569.53 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.538072 | 3192259.00 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 20.752773 | 2594096.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 20.306918 | 2538364.75 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 17.917340 | 2239667.50 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.292577 | 192071.52 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.157277 | 111832.45 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.486790 | 101356.09 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 9.978630 | 155916.09 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.961382 | 1995172.75 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.688991 | 1211123.88 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.715648 | 1214456.00 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 10.089932 | 1261241.50 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.823726 | 44120.72 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.736516 | 11508.06 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.857600 | 13400.00 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.873012 | 13640.81 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.905133 | 14142.70 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 2.085252 | 260656.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.189332 | 148666.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.194524 | 149315.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.197993 | 149749.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 1.206966 | 150870.75 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.420238 | 37816.22 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.802531 | 12539.55 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.902544 | 14102.25 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.993677 | 15526.20 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.018803 | 15918.80 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.393079 | 174134.88 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.471138 | 58892.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.498273 | 62284.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.532863 | 66607.88 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.514608 | 64326.00 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.968558 | 30758.72 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.444250 | 6941.41 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.678825 | 10606.64 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.711858 | 11122.78 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.713181 | 11143.45 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.465294 | 183161.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.904696 | 238087.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.274608 | 159326.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.259433 | 157429.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 1.292402 | 161550.25 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.047931 | 16373.92 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.751118 | 11736.22 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.909757 | 14214.95 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.999111 | 15611.11 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.933224 | 14581.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.538058 | 192257.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.625614 | 78201.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.695941 | 86992.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.696383 | 87047.88 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.707625 | 88453.12 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.802121 | 153158.14 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.461179 | 69705.92 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.264820 | 19762.81 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.149153 | 17955.52 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.092531 | 63945.80 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.206814 | 1900851.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.241995 | 780249.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.736639 | 342079.88 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.793527 | 349190.88 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 5.006778 | 625847.25 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.144078 | 142876.22 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.876458 | 76194.66 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.006851 | 15732.05 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.068366 | 16693.22 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.175607 | 49618.86 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.013301 | 1251662.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.300607 | 412575.88 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.287066 | 160883.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.281416 | 160177.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.998772 | 374846.50 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.820320 | 137817.50 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.093292 | 110832.69 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.442968 | 22546.38 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.320326 | 20630.09 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.081163 | 32518.17 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.877729 | 1734716.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 20.967139 | 2620892.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.913378 | 614172.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.926437 | 615804.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 5.407295 | 675911.88 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.480459 | 132507.17 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 10.110065 | 157969.77 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.685319 | 26333.11 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.822442 | 28475.66 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.064961 | 47890.02 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.718755 | 1339844.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.577234 | 1572154.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.110835 | 263854.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.144687 | 268085.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.490974 | 311371.75 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.266598 | 160415.59 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.300450 | 67194.53 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.846037 | 28844.33 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.858391 | 29037.36 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.902026 | 29719.16 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.210100 | 1526262.50 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.018621 | 1377327.62 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.525200 | 440650.00 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.273461 | 534182.62 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.817894 | 477236.75 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.232588 | 128634.19 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.697395 | 57771.80 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.266787 | 19793.55 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.294764 | 20230.69 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.251378 | 19552.78 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.059883 | 882485.38 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.288549 | 536068.62 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.860973 | 232621.62 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.726054 | 215756.75 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.863886 | 232985.75 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.285078 | 160704.34 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.469151 | 69830.48 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.948274 | 30441.78 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.889145 | 29517.89 |
| silu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.979312 | 30926.75 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.429990 | 1553748.75 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.086081 | 1385760.12 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.843894 | 480486.75 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.155004 | 519375.50 |
| silu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.969754 | 496219.25 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.411129 | 115798.89 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.630157 | 56721.20 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.287547 | 20117.92 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.306473 | 20413.64 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.366855 | 21357.11 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.174135 | 896766.88 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.386829 | 548353.62 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.791118 | 223889.75 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.879213 | 234901.62 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.042080 | 255260.00 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.744674 | 246010.53 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.613044 | 87703.81 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.471928 | 54248.88 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.277264 | 51207.25 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 13.703881 | 214123.14 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.725350 | 3215668.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.635741 | 954467.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.485934 | 810741.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.356700 | 794587.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 14.967449 | 1870931.12 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.047277 | 235113.70 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.149685 | 49213.83 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.496142 | 39002.22 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.412115 | 37689.30 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 8.112496 | 126757.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.989348 | 2123668.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.956457 | 369557.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.662670 | 332833.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.900382 | 362547.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 9.207620 | 1150952.50 |
| softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.028689 | 172323.27 |
| softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.449008 | 100765.75 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.467209 | 54175.14 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.254467 | 50851.05 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.432077 | 84876.20 |
| softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.097340 | 2137167.50 |
| softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 17.445218 | 2180652.25 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.773902 | 971737.75 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.442708 | 930338.50 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 11.092271 | 1386533.88 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.222548 | 159727.31 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.719382 | 104990.34 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.521761 | 39402.52 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.383886 | 37248.22 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.144629 | 111634.83 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.550259 | 1443782.38 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.167189 | 520898.62 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.789838 | 473729.75 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.454336 | 431792.00 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.628919 | 828614.88 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 17.302056 | 270344.62 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.238912 | 144358.00 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.802097 | 90657.77 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.862869 | 91607.33 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.914307 | 92411.05 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 27.213475 | 3401684.38 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 21.092759 | 2636594.88 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 11.252856 | 1406607.00 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 12.257754 | 1532219.25 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 11.534263 | 1441782.88 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.429370 | 194208.91 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.584772 | 102887.06 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.911926 | 45498.84 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.902489 | 45351.39 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.938954 | 45921.16 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.618626 | 1827328.25 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.482745 | 935343.12 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.161581 | 645197.62 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.892775 | 611596.88 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.415629 | 676953.62 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.287381 | 160740.33 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 19.936708 | 311511.06 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 46.423420 | 725365.94 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 47.807197 | 746987.45 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 46.347088 | 724173.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.519371 | 1564921.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 52.489918 | 6561239.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 91.274151 | 11409268.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 95.014102 | 11876762.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 95.669727 | 11958715.88 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.027181 | 125424.70 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 14.707085 | 229798.20 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 31.325743 | 489464.73 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 32.031674 | 500494.91 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 32.014906 | 500232.91 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.468069 | 933508.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 21.504511 | 2688063.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 49.480363 | 6185045.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 49.646391 | 6205798.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 50.951775 | 6368971.88 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.969771 | 171402.67 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 23.231144 | 362986.62 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 45.852071 | 716438.61 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 47.492166 | 742065.09 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 46.745117 | 730392.45 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.265828 | 1908228.50 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 46.297264 | 5787158.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 98.673753 | 12334219.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 99.859424 | 12482428.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 102.973613 | 12871701.62 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.847395 | 122615.55 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 16.237980 | 253718.44 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 33.204797 | 518824.95 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 34.291691 | 535807.67 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 33.492914 | 523326.78 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.835125 | 1104390.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 22.577596 | 2822199.50 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 52.489040 | 6561130.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 53.137473 | 6642184.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 53.288752 | 6661094.00 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 6.733656 | 420853.50 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 5.784826 | 361551.62 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 112.351336 | 7021958.50 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 95.568905 | 5973056.56 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 5.801259 | 362578.69 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 7.181056 | 448816.00 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 57.864779 | 3616548.69 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 70.552417 | 4409526.06 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.016740 | 1046.25 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002056 | 128.50 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.017387 | 1086.69 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002062 | 128.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000263 | 16.44 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.015549 | 971.81 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.007595 | 474.69 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000931 | 58.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.016096 | 1006.00 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.006768 | 423.00 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000262 | 16.38 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.016309 | 1019.31 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.005647 | 352.94 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000458 | 28.62 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.017038 | 1064.88 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.005296 | 331.00 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000215 | 13.44 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.015739 | 983.69 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.004076 | 254.75 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000149 | 9.31 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.015932 | 995.75 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.004065 | 254.06 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`julia-base`, 57.847 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`julia-base`, 57.847 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 14.8x faster than the slowest successful cell (`julia-base`, 54.384 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 15.2x faster than the slowest successful cell (`julia-base`, 54.384 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 11.1x faster than the slowest successful cell (`julia-base`, 66.670 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 10.8x faster than the slowest successful cell (`julia-base`, 66.670 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 12.0x faster than the slowest successful cell (`julia-base`, 36.228 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 12.4x faster than the slowest successful cell (`julia-base`, 36.228 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 11.6x faster than the slowest successful cell (`julia-base`, 54.666 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`julia-base`, 54.666 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `pytorch-cpu` is 12.9x faster than the slowest successful cell (`julia-base`, 7.510 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-direct` is 13.3x faster than the slowest successful cell (`julia-base`, 7.510 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-trace` is 13.0x faster than the slowest successful cell (`julia-base`, 7.510 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 10.4x faster than the slowest successful cell (`julia-base`, 6.806 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 10.9x faster than the slowest successful cell (`julia-base`, 6.806 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 11.8x faster than the slowest successful cell (`julia-base`, 6.806 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 11.8x faster than the slowest successful cell (`julia-base`, 6.806 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 5238.6x faster than the slowest successful cell (`julia-base`, 6.637 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 5574.1x faster than the slowest successful cell (`julia-base`, 7.642 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 16.2x faster than the slowest successful cell (`jax-cpu`, 0.043 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-trace` is 11.2x faster than the slowest successful cell (`jax-cpu`, 0.043 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 12.1x faster than the slowest successful cell (`jax-cpu`, 0.021 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 12.6x faster than the slowest successful cell (`jax-cpu`, 0.032 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x8x8`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.042 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `pytorch-cpu` is 14.4x faster than the slowest successful cell (`jax-cpu`, 48.327 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `julia-base` is 10.2x faster than the slowest successful cell (`jax-cpu`, 15.492 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `pytorch-cpu` is 14.0x faster than the slowest successful cell (`jax-cpu`, 15.492 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 14.3x faster than the slowest successful cell (`jax-cpu`, 15.492 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 12.9x faster than the slowest successful cell (`jax-cpu`, 15.492 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `pytorch-cpu` is 15.3x faster than the slowest successful cell (`jax-cpu`, 135.502 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`jax-cpu`, 135.502 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`jax-cpu`, 135.502 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 87011.9x faster than the slowest successful cell (`julia-base`, 104.588 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 82051.5x faster than the slowest successful cell (`julia-base`, 108.226 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 113606.6x faster than the slowest successful cell (`julia-base`, 142.576 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 118985.0x faster than the slowest successful cell (`julia-base`, 156.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 191095.9x faster than the slowest successful cell (`julia-base`, 215.938 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 183636.5x faster than the slowest successful cell (`julia-base`, 219.997 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 60.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 17.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 63.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 36.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 75.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 110.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 13235.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 132.4x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 12231.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 30.6x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 223324.0 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2233.2x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 203514.4 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 508.8x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 213892.8 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2138.9x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 204600.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 511.5x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 118776.8 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1187.8x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 112034.8 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 280.1x faster than the bound.
