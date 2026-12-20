# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/mac-cpu/cpu/public_api/20261220_181744/run.yaml`
- Timestamp: `2026-12-20T18:17:44.357657+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/mac-cpu/cpu/public_api/20261220_181744`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

## CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 192 KiB, L1d 128 KiB, L2 12 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.3-arm64-arm-64bit-Mach-O`
- Container: `none`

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

- CSV: `data/results/mac-cpu/cpu/public_api/20261220_181744/cpu_public_api_t1_20261220_181744.csv`
- CSV: `data/results/mac-cpu/cpu/public_api/20261220_181744/cpu_public_api_t4_20261220_181744.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 1 | `448x448` | 5.107 ± 0.137 | - | 4.330 ± 0.254 | - | 4.153 ± 0.331 | 2.840 ± 2.632 | 9.499 ± 2.813 | - |
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 3.344 ± 0.213 | - | 3.257 ± 0.274 | - | 4.684 ± 0.540 | 1.456 ± 0.075 | 80.497 ± 118.385 | - |
| cpu/complex | `conj` | - | c64 | 1 | `16777216` | 9.543 ± 3.110 | - | 11.329 ± 1.785 | - | 11.895 ± 4.157 | 10.379 ± 0.638 | 17.709 ± 5.078 | 14.331 ± 12.325 |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 9.891 ± 1.135 | - | 12.318 ± 5.182 | - | 14.716 ± 1.727 | 10.121 ± 0.653 | 12.439 ± 1.201 | 17.385 ± 7.112 |
| cpu/complex | `div` | - | c64 | 1 | `8388608` | 44.247 ± 3.249 | - | 50.742 ± 6.002 | - | 23.089 ± 1.432 | 36.854 ± 3.485 | 62.937 ± 13.468 | 86.124 ± 24.478 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 17.299 ± 1.416 | - | 14.595 ± 2.244 | - | 12.991 ± 2.178 | 18.264 ± 2.792 | 72.597 ± 13.311 | 29.798 ± 2.703 |
| cpu/complex | `dot_general` | - | c64 | 1 | `640x640` | 70.748 ± 7.315 | - | 66.144 ± 7.002 | - | 11.442 ± 1.394 | 45.911 ± 2.674 | 85.534 ± 20.173 | - |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 23.426 ± 0.914 | - | 23.614 ± 0.342 | - | 12.839 ± 3.799 | 27.473 ± 7.029 | 51.911 ± 11.985 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 1 | `640x640` | 74.825 ± 3.876 | - | unsupported | - | 11.913 ± 1.045 | 46.775 ± 6.160 | 87.626 ± 12.079 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 23.554 ± 0.789 | - | unsupported | - | 12.596 ± 2.089 | 26.516 ± 1.597 | 48.900 ± 8.922 | - |
| cpu/complex | `eig` | - | c64 | 1 | `112x112` | 7.598 ± 0.539 | - | 8.228 ± 0.316 | - | 11.811 ± 0.935 | 21.460 ± 6.376 | 11.296 ± 4.336 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 8.437 ± 0.521 | - | 8.101 ± 1.148 | - | 13.201 ± 1.059 | 20.792 ± 1.290 | 458.220 ± 25.489 | - |
| cpu/complex | `exp` | - | c64 | 1 | `4194304` | 37.770 ± 9.114 | - | 32.938 ± 2.415 | - | 36.095 ± 7.584 | 42.266 ± 8.544 | 59.114 ± 7.117 | 62.006 ± 31.357 |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 15.017 ± 5.452 | - | 19.530 ± 1.724 | - | 23.506 ± 2.267 | 27.914 ± 8.630 | 61.980 ± 7.810 | 27.012 ± 6.149 |
| cpu/complex | `log` | - | c64 | 1 | `4194304` | 44.584 ± 6.102 | - | 55.436 ± 8.516 | - | 55.749 ± 21.916 | 82.033 ± 2.670 | 98.592 ± 19.933 | 95.827 ± 5.850 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 22.164 ± 4.540 | - | 15.894 ± 7.032 | - | 30.922 ± 9.644 | 43.495 ± 12.222 | 87.476 ± 29.714 | 47.714 ± 10.160 |
| cpu/complex | `mul` | - | c64 | 1 | `8388608` | 11.989 ± 1.322 | - | 7.908 ± 0.384 | - | 10.350 ± 0.987 | 11.105 ± 2.663 | 13.685 ± 4.790 | 13.419 ± 2.775 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 10.629 ± 2.218 | - | 7.777 ± 0.480 | - | 12.338 ± 1.652 | 9.024 ± 0.386 | 12.798 ± 4.742 | 11.664 ± 0.993 |
| cpu/complex | `norm_fro` | - | c64 | 1 | `2048x1536` | 1.402 ± 0.084 | - | 8.338 ± 2.400 | - | 6.586 ± 0.648 | 6.571 ± 3.531 | 10.213 ± 0.929 | - |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 1.216 ± 0.174 | - | 3.929 ± 0.366 | - | 4.144 ± 0.843 | 3.074 ± 0.345 | 8.866 ± 0.434 | - |
| cpu/complex | `qr` | - | c64 | 1 | `256x256` | 9.379 ± 1.798 | - | 9.726 ± 0.138 | - | 7.391 ± 0.323 | 6.972 ± 0.140 | 18.506 ± 4.738 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 5.828 ± 0.497 | - | 5.689 ± 1.717 | - | 7.889 ± 0.326 | 6.194 ± 0.215 | 165.597 ± 15.353 | - |
| cpu/complex | `solve` | - | c64 | 1 | `384x384,rhs=8` | 6.811 ± 0.218 | - | 5.969 ± 0.586 | - | 5.238 ± 0.340 | 4.119 ± 1.090 | 10.702 ± 5.355 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 4.849 ± 1.232 | - | 4.651 ± 0.583 | - | 6.644 ± 0.514 | 2.598 ± 0.187 | 162.687 ± 173.542 | - |
| cpu/complex | `svd` | - | c64 | 1 | `160x160` | 8.444 ± 0.193 | - | 8.001 ± 0.883 | - | 7.670 ± 0.692 | 6.256 ± 0.604 | 9.217 ± 2.210 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 7.660 ± 0.238 | - | 7.849 ± 0.648 | - | 9.446 ± 3.279 | 5.917 ± 0.132 | 646.205 ± 677.573 | - |
| cpu/complex | `tensordot` | - | c64 | 1 | `640x640` | 80.336 ± 16.258 | - | 70.458 ± 5.010 | - | 11.366 ± 0.616 | 47.599 ± 3.377 | 84.785 ± 9.845 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 23.421 ± 0.853 | - | 24.743 ± 3.277 | - | 11.575 ± 2.516 | 24.774 ± 2.832 | 56.444 ± 12.949 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 1 | `1024x1024` | 50.513 ± 2.290 | - | unsupported | - | 12.625 ± 1.243 | 58.782 ± 3.789 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 20.249 ± 4.658 | - | unsupported | - | 14.116 ± 0.856 | 25.454 ± 3.227 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 1 | `33554432` | 14.607 ± 1.699 | - | 16.828 ± 6.112 | - | 12.124 ± 0.528 | 17.001 ± 0.400 | 11.454 ± 23.760 | 13.175 ± 0.438 |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 13.202 ± 0.825 | - | 13.047 ± 0.457 | - | 14.061 ± 1.371 | 14.303 ± 1.468 | 12.754 ± 11.312 | 14.161 ± 0.500 |
| cpu/elementwise_reduction | `add` | - | f64 | 1 | `33554432` | 19.874 ± 3.578 | - | 24.236 ± 6.480 | - | 17.213 ± 6.837 | 29.665 ± 4.047 | 22.739 ± 4.579 | 17.598 ± 2.285 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 20.336 ± 0.818 | - | 23.234 ± 5.775 | - | 20.000 ± 1.560 | 26.457 ± 4.261 | 21.257 ± 6.009 | 25.451 ± 5.243 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 1 | `4194304` | 28.494 ± 1.942 | - | 34.195 ± 2.057 | - | 43.486 ± 2.200 | 30.596 ± 1.440 | 69.042 ± 25.402 | 62.839 ± 6.838 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 15.162 ± 4.729 | - | 14.213 ± 0.680 | - | 23.920 ± 4.976 | 16.916 ± 4.618 | 55.468 ± 5.966 | 20.726 ± 1.676 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 1 | `8388608` | 5.551 ± 0.600 | - | 5.897 ± 0.297 | - | 6.198 ± 0.986 | 9.744 ± 1.489 | 5.851 ± 1.988 | 7.158 ± 3.190 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 7.510 ± 0.726 | - | 6.855 ± 1.715 | - | 7.140 ± 0.888 | 11.131 ± 1.870 | 8.372 ± 3.015 | 9.047 ± 2.884 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 1 | `33554432` | 15.555 ± 3.097 | - | 13.132 ± 1.914 | - | 15.016 ± 0.800 | 13.671 ± 0.998 | 11.503 ± 1.723 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 17.291 ± 4.627 | - | 15.875 ± 2.859 | - | 15.319 ± 1.937 | 17.233 ± 3.947 | 16.287 ± 1.346 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 1 | `8388608` | 32.195 ± 0.802 | - | 31.534 ± 0.800 | - | 35.260 ± 1.005 | 28.572 ± 2.230 | 34.269 ± 1.260 | 43.941 ± 3.450 |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 21.432 ± 3.987 | - | 16.704 ± 4.514 | - | 22.792 ± 8.190 | 23.624 ± 8.920 | 36.726 ± 6.780 | 17.774 ± 4.981 |
| cpu/elementwise_reduction | `div` | - | f64 | 1 | `33554432` | 32.025 ± 8.046 | - | 26.250 ± 6.497 | - | 17.390 ± 1.404 | 28.960 ± 2.123 | 15.872 ± 2.480 | 15.157 ± 0.740 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 21.780 ± 1.294 | - | 20.641 ± 1.071 | - | 21.606 ± 2.429 | 26.526 ± 2.998 | 16.590 ± 2.271 | 17.495 ± 2.814 |
| cpu/elementwise_reduction | `exp` | - | f64 | 1 | `8388608` | 17.875 ± 2.190 | - | 17.962 ± 1.347 | - | 25.427 ± 0.752 | 17.199 ± 0.772 | 32.452 ± 2.588 | 33.260 ± 1.547 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 10.372 ± 1.982 | - | 8.694 ± 1.265 | - | 15.104 ± 2.010 | 14.211 ± 3.009 | 34.119 ± 8.484 | 19.324 ± 10.765 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 1 | `4194304` | 28.729 ± 0.648 | - | 27.764 ± 0.811 | - | 26.672 ± 0.731 | 16.741 ± 2.133 | 23.913 ± 7.918 | 29.844 ± 2.858 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 12.852 ± 0.621 | - | 12.688 ± 0.408 | - | 16.661 ± 1.967 | 14.739 ± 3.487 | 26.759 ± 0.525 | 10.494 ± 1.108 |
| cpu/elementwise_reduction | `log` | - | f64 | 1 | `8388608` | 33.103 ± 4.546 | - | 29.812 ± 8.738 | - | 40.252 ± 3.426 | 25.802 ± 2.378 | 41.728 ± 5.250 | 46.698 ± 10.781 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 15.452 ± 1.975 | - | 16.633 ± 4.446 | - | 26.557 ± 3.714 | 24.125 ± 3.611 | 40.524 ± 7.560 | 20.746 ± 7.754 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 1 | `4194304` | 17.716 ± 1.630 | - | 17.340 ± 4.722 | - | 26.573 ± 5.933 | 17.437 ± 0.494 | 31.243 ± 5.301 | 33.498 ± 10.026 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 7.363 ± 0.327 | - | 7.350 ± 1.583 | - | 13.563 ± 2.960 | 13.278 ± 3.659 | 26.432 ± 1.224 | 15.550 ± 2.914 |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 1 | `1024x64` | 0.267 ± 0.010 | 0.265 ± 0.067 | unsupported | - | unsupported | 0.226 ± 0.034 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.159 ± 0.037 | 0.179 ± 0.037 | unsupported | - | unsupported | 0.440 ± 0.042 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 1 | `1024x64` | 0.255 ± 0.020 | 0.274 ± 0.014 | unsupported | - | unsupported | 0.305 ± 0.022 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.171 ± 0.007 | 0.165 ± 0.020 | unsupported | - | unsupported | 0.458 ± 0.101 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 1 | `33554432` | 34.476 ± 8.628 | - | 21.169 ± 6.420 | - | 19.864 ± 2.616 | 29.378 ± 4.335 | 19.614 ± 4.215 | 17.498 ± 0.972 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 20.963 ± 0.766 | - | 21.220 ± 1.637 | - | 23.004 ± 1.646 | 27.794 ± 1.974 | 19.750 ± 5.517 | 24.387 ± 3.602 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 1 | `33554432` | 17.938 ± 8.426 | - | 17.643 ± 1.782 | - | 15.688 ± 0.940 | 28.567 ± 4.075 | 20.266 ± 3.001 | 17.648 ± 2.748 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 20.666 ± 1.566 | - | 20.227 ± 2.004 | - | 21.029 ± 1.293 | 27.123 ± 5.539 | 19.839 ± 1.289 | 21.828 ± 2.448 |
| cpu/elementwise_reduction | `mul` | - | f64 | 1 | `33554432` | 23.616 ± 8.473 | - | 26.033 ± 0.860 | - | 17.323 ± 1.171 | 29.366 ± 1.762 | 17.185 ± 2.882 | 15.868 ± 1.017 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 22.430 ± 6.297 | - | 21.323 ± 0.756 | - | 19.909 ± 1.801 | 25.833 ± 1.561 | 25.229 ± 7.468 | 19.915 ± 0.915 |
| cpu/elementwise_reduction | `neg` | - | f64 | 1 | `33554432` | 13.025 ± 2.666 | - | 20.101 ± 6.075 | - | 11.506 ± 0.628 | 16.923 ± 1.447 | 9.974 ± 1.252 | 11.469 ± 0.313 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 12.865 ± 1.859 | - | 13.129 ± 0.485 | - | 13.652 ± 0.815 | 16.307 ± 3.728 | 11.489 ± 2.535 | 11.672 ± 1.974 |
| cpu/elementwise_reduction | `pow` | - | f64 | 1 | `4194304` | 38.870 ± 2.996 | - | 38.216 ± 0.584 | - | 65.638 ± 2.331 | 45.951 ± 2.271 | 87.302 ± 10.878 | 89.161 ± 4.522 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 12.980 ± 1.185 | - | 14.016 ± 1.617 | - | 46.163 ± 9.657 | 27.949 ± 3.618 | 74.119 ± 1.862 | 31.334 ± 2.588 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 1 | `8192x4096` | 7.635 ± 1.409 | - | 6.884 ± 0.266 | - | 6.050 ± 1.700 | 23.817 ± 1.930 | 6.916 ± 0.735 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 5.135 ± 0.439 | - | 4.912 ± 0.098 | - | 7.665 ± 1.205 | 17.657 ± 6.317 | 7.950 ± 3.842 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.860 ± 0.103 | - | 0.913 ± 0.083 | - | 0.824 ± 0.061 | 0.983 ± 0.064 | 0.900 ± 0.072 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.758 ± 0.037 | - | 0.656 ± 0.024 | - | 1.380 ± 0.319 | 1.197 ± 0.165 | 1.726 ± 1.030 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 0.841 ± 0.035 | - | 0.830 ± 0.121 | - | 4.853 ± 0.597 | 2.197 ± 0.202 | 0.702 ± 0.029 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.706 ± 0.148 | - | 1.776 ± 0.227 | - | 3.464 ± 0.121 | 3.631 ± 1.410 | 1.012 ± 0.232 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 1 | `8192x4096` | 7.024 ± 0.158 | - | 6.891 ± 0.359 | - | 7.439 ± 1.170 | 30.723 ± 11.869 | 7.370 ± 1.257 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 5.682 ± 0.236 | - | 5.414 ± 0.162 | - | 7.338 ± 1.513 | 16.653 ± 1.770 | 6.316 ± 0.426 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.886 ± 0.029 | - | 0.935 ± 0.106 | - | 0.743 ± 0.119 | 0.876 ± 0.126 | 0.576 ± 0.057 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.811 ± 0.110 | - | 0.806 ± 0.093 | - | 1.124 ± 0.143 | 1.253 ± 0.116 | 1.086 ± 0.340 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 0.823 ± 0.071 | - | 0.812 ± 0.054 | - | 4.864 ± 0.200 | 1.925 ± 0.238 | 0.836 ± 0.094 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 2.078 ± 0.202 | - | 1.566 ± 0.180 | - | 3.414 ± 1.412 | 2.242 ± 1.294 | 1.005 ± 0.088 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 1 | `8192x4096` | 5.842 ± 0.403 | - | 5.928 ± 0.173 | - | 6.901 ± 0.232 | 41.335 ± 1.684 | 6.574 ± 1.195 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 5.604 ± 0.485 | - | 5.228 ± 0.277 | - | 7.033 ± 1.455 | 26.700 ± 2.627 | 7.896 ± 0.403 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.697 ± 0.075 | - | 0.703 ± 0.083 | - | 0.836 ± 0.078 | 1.077 ± 0.028 | 0.878 ± 0.058 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.666 ± 0.019 | - | 0.758 ± 0.053 | - | 1.048 ± 0.141 | 1.364 ± 0.110 | 0.854 ± 0.080 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 0.718 ± 0.050 | - | 0.761 ± 0.032 | - | 3.842 ± 0.132 | 2.006 ± 0.098 | 1.058 ± 0.387 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.421 ± 0.340 | - | 1.381 ± 0.039 | - | 3.319 ± 0.738 | 2.111 ± 0.340 | 1.260 ± 0.688 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 1 | `8192x4096` | 7.723 ± 1.182 | - | 6.351 ± 1.558 | - | 6.998 ± 0.197 | 31.981 ± 3.723 | 7.623 ± 0.490 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 4.850 ± 0.589 | - | 5.016 ± 0.051 | - | 7.159 ± 1.533 | 21.675 ± 2.769 | 6.513 ± 0.385 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.645 ± 0.048 | - | 0.730 ± 0.104 | - | 0.890 ± 0.065 | 0.884 ± 0.010 | 0.976 ± 0.123 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.650 ± 0.081 | - | 0.644 ± 0.056 | - | 1.002 ± 0.172 | 1.488 ± 0.723 | 0.979 ± 0.154 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.735 ± 0.032 | 0.696 ± 0.028 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.944 ± 0.179 | 1.140 ± 0.106 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 0.924 ± 0.088 | 0.916 ± 0.246 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.722 ± 0.372 | 1.594 ± 0.123 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 0.750 ± 0.053 | - | 0.752 ± 0.059 | - | 5.229 ± 0.748 | 1.852 ± 0.047 | 1.081 ± 0.229 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.358 ± 0.386 | - | 1.341 ± 0.026 | - | 3.365 ± 0.607 | 2.256 ± 0.403 | 0.987 ± 0.100 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 1 | `8388608` | 35.318 ± 7.972 | - | 36.606 ± 6.853 | - | 31.587 ± 1.408 | 44.271 ± 7.555 | 27.272 ± 7.419 | 30.593 ± 1.828 |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 13.257 ± 2.067 | - | 13.064 ± 1.883 | - | 24.532 ± 6.960 | 33.917 ± 5.371 | 34.884 ± 11.820 | 18.413 ± 10.089 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 1 | `33554432` | 22.757 ± 5.831 | - | 26.867 ± 7.491 | - | 17.737 ± 0.405 | 40.687 ± 1.488 | 40.628 ± 1.135 | 46.516 ± 4.861 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 14.374 ± 2.134 | - | 18.300 ± 2.021 | - | 15.135 ± 2.522 | 26.955 ± 4.289 | 40.587 ± 6.885 | 14.816 ± 7.873 |
| cpu/elementwise_reduction | `select` | - | f64 | 1 | `33554432` | 26.930 ± 1.796 | - | 27.559 ± 1.749 | - | 17.307 ± 0.792 | 29.973 ± 3.938 | 22.760 ± 5.363 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 30.032 ± 6.351 | - | 29.889 ± 2.906 | - | 21.677 ± 0.799 | 27.697 ± 3.647 | 28.878 ± 5.808 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 1 | `33554432` | 12.373 ± 5.591 | - | 12.247 ± 2.119 | - | 11.429 ± 1.093 | 18.325 ± 1.378 | 11.413 ± 4.448 | 24.622 ± 1.030 |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 13.688 ± 0.829 | - | 13.949 ± 0.404 | - | 14.654 ± 0.939 | 14.924 ± 2.907 | 13.340 ± 1.526 | 14.963 ± 0.875 |
| cpu/elementwise_reduction | `sin` | - | f64 | 1 | `8388608` | 24.199 ± 1.800 | - | 26.047 ± 4.990 | - | 32.774 ± 0.403 | 26.026 ± 0.694 | 31.347 ± 6.344 | 29.716 ± 1.953 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 16.196 ± 6.865 | - | 14.507 ± 4.872 | - | 21.634 ± 5.565 | 24.762 ± 11.372 | 35.133 ± 6.276 | 12.755 ± 2.180 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 1 | `33554432` | 16.478 ± 7.251 | - | 14.782 ± 4.060 | - | 12.106 ± 0.524 | 23.805 ± 2.678 | 28.086 ± 1.704 | 27.744 ± 2.944 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 13.965 ± 4.048 | - | 14.469 ± 1.123 | - | 15.128 ± 2.886 | 18.106 ± 3.539 | 26.525 ± 10.689 | 22.175 ± 11.701 |
| cpu/elementwise_reduction | `sub` | - | f64 | 1 | `33554432` | 20.131 ± 1.976 | - | 28.601 ± 13.474 | - | 18.603 ± 1.882 | 29.438 ± 3.130 | 16.916 ± 13.976 | 16.692 ± 0.656 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 20.315 ± 0.788 | - | 20.913 ± 2.040 | - | 22.210 ± 4.423 | 25.866 ± 0.899 | 32.355 ± 26.519 | 28.026 ± 4.615 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 1 | `8388608` | 70.483 ± 0.938 | - | 76.006 ± 7.272 | - | 74.921 ± 7.911 | 12.990 ± 0.666 | 49.687 ± 3.641 | 54.499 ± 6.295 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 25.820 ± 8.058 | - | 38.022 ± 8.092 | - | 47.262 ± 10.949 | 12.376 ± 4.286 | 42.894 ± 5.416 | 19.333 ± 6.701 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 1 | `33554432` | 37.623 ± 6.809 | 32.002 ± 5.492 | unsupported | - | 17.281 ± 1.003 | 23.954 ± 1.138 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 29.677 ± 2.180 | 27.942 ± 1.395 | unsupported | - | 22.768 ± 1.326 | 30.831 ± 3.768 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 1 | `1048576+1048576` | 0.658 ± 0.029 | - | 0.822 ± 0.247 | - | 0.613 ± 0.033 | 0.808 ± 0.117 | 0.729 ± 0.029 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.562 ± 0.055 | - | 0.637 ± 0.017 | - | 1.314 ± 0.178 | 1.484 ± 0.111 | 0.733 ± 0.050 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 1 | `4194304 -> 2097152` | 0.836 ± 0.206 | - | 0.584 ± 0.010 | - | 0.604 ± 0.042 | 0.916 ± 0.129 | 0.673 ± 0.023 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.578 ± 0.142 | - | 0.623 ± 0.037 | - | 1.011 ± 0.070 | 1.518 ± 0.493 | 0.728 ± 0.037 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 1 | `2097152` | 1.019 ± 0.115 | - | unsupported | - | 1.295 ± 0.102 | 1.429 ± 0.038 | 1.252 ± 2.923 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.990 ± 0.110 | - | unsupported | - | 2.212 ± 0.898 | 1.958 ± 0.526 | 1.041 ± 2.604 | - |
| cpu/indexing_layout | `gather` | - | f64 | 1 | `262144` | 0.403 ± 0.074 | - | 0.447 ± 0.306 | - | 0.289 ± 0.031 | 0.560 ± 0.526 | 0.903 ± 0.469 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.276 ± 0.008 | - | 0.308 ± 0.021 | - | 0.341 ± 0.031 | 1.042 ± 0.540 | 1.003 ± 0.869 | - |
| cpu/indexing_layout | `pad` | - | f64 | 1 | `2097152` | 0.901 ± 0.133 | - | 0.721 ± 0.102 | - | 1.063 ± 0.091 | 1.059 ± 0.093 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.621 ± 0.053 | - | 0.544 ± 0.019 | - | 1.932 ± 0.853 | 1.561 ± 0.171 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 1 | `2097152` | 0.752 ± 0.097 | - | 0.704 ± 0.089 | - | 0.668 ± 0.139 | 0.766 ± 0.084 | 1.213 ± 3.613 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.637 ± 0.173 | - | 0.594 ± 0.041 | - | 1.201 ± 0.413 | 1.059 ± 0.219 | 1.344 ± 2.685 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 1 | `262144` | 0.942 ± 1.116 | - | 1.059 ± 0.453 | - | 0.388 ± 0.033 | 0.400 ± 0.076 | 0.313 ± 0.002 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 0.562 ± 0.168 | - | 0.600 ± 0.040 | - | 0.827 ± 0.665 | 0.474 ± 0.220 | 0.373 ± 2.160 | - |
| cpu/indexing_layout | `slice` | - | f64 | 1 | `4194304 -> 2096128` | 1.322 ± 0.147 | - | 0.001 ± 0.000 | - | 1.011 ± 0.021 | 1.622 ± 0.149 | 1.706 ± 0.339 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 1.166 ± 0.256 | - | 0.001 ± 0.000 | - | 1.596 ± 0.733 | 1.373 ± 0.061 | 1.407 ± 0.058 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x2x2` | 0.066 ± 0.018 | - | 0.063 ± 0.027 | - | 0.112 ± 0.000 | 0.109 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x4x4` | 0.100 ± 0.001 | - | 0.120 ± 0.018 | - | 0.140 ± 0.001 | 0.155 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x8x8` | 0.329 ± 0.075 | - | 0.296 ± 0.055 | - | 0.216 ± 0.000 | 0.271 ± 0.071 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x128x128` | 0.053 ± 0.003 | - | 0.051 ± 0.022 | - | 0.038 ± 0.000 | 0.323 ± 0.139 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.001 | - | 0.005 ± 0.000 | 0.071 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.070 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x128x128` | 0.484 ± 0.096 | - | 0.581 ± 0.457 | - | 0.239 ± 0.024 | 0.308 ± 0.057 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x32x32` | 0.018 ± 0.001 | - | 0.019 ± 0.006 | - | 0.015 ± 0.001 | 0.052 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x8x8` | 0.003 ± 0.001 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.059 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.057 ± 0.005 | - | 0.055 ± 0.009 | - | 0.225 ± 0.053 | 0.097 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.104 ± 0.001 | - | 0.116 ± 0.010 | - | 0.242 ± 0.106 | 0.127 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.239 ± 0.029 | - | 0.237 ± 0.009 | - | 0.342 ± 0.042 | 0.217 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.052 ± 0.003 | - | 0.047 ± 0.008 | - | 0.164 ± 0.055 | 0.112 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.131 ± 0.066 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.004 ± 0.001 | - | 0.004 ± 0.000 | - | 0.023 ± 0.058 | 0.056 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.080 ± 0.045 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.023 ± 0.053 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.002 | - | 0.002 ± 0.000 | - | 0.097 ± 0.076 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.001 ± 0.000 | - | 0.005 ± 0.000 | - | 0.088 ± 0.040 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.002 ± 0.000 | - | 0.046 ± 0.090 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.106 ± 0.071 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.004 | - | 0.101 ± 0.083 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.007 ± 0.003 | - | 0.074 ± 0.083 | 0.044 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.334 ± 0.010 | - | 0.340 ± 0.087 | - | 0.661 ± 0.338 | 0.188 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.001 | - | 0.003 ± 0.001 | - | 0.119 ± 0.011 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.018 ± 0.005 | - | 0.020 ± 0.003 | - | 0.105 ± 0.117 | 0.061 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.079 ± 0.068 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.006 ± 0.004 | - | 0.009 ± 0.006 | - | 0.031 ± 0.064 | 0.053 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x2x2` | 0.367 ± 0.054 | - | 0.358 ± 0.085 | - | 0.420 ± 0.006 | 1.023 ± 0.116 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x4x4` | 1.502 ± 0.161 | - | 1.454 ± 0.122 | - | 1.691 ± 0.124 | 4.927 ± 1.660 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x8x8` | 4.919 ± 0.271 | - | 5.304 ± 0.406 | - | 7.669 ± 0.391 | 8.416 ± 2.613 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x128x128` | 2.942 ± 0.188 | - | 3.144 ± 0.139 | - | 3.449 ± 0.142 | 4.231 ± 0.120 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x32x32` | 0.089 ± 0.011 | - | 0.089 ± 0.017 | - | 0.104 ± 0.031 | 0.150 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | - | 0.006 ± 0.000 | 0.017 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.053 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.002 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x4x4` | 0.006 ± 0.001 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x8x8` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.023 ± 0.001 | 0.063 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.001 | - | 0.011 ± 0.000 | 0.030 ± 0.100 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x8x8` | 0.018 ± 0.000 | - | 0.019 ± 0.000 | - | 0.029 ± 0.001 | 0.084 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x128x128` | 23.902 ± 1.143 | - | 23.460 ± 1.420 | - | 24.890 ± 0.898 | 36.060 ± 3.344 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.002 | 0.019 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x32x32` | 0.754 ± 0.107 | - | 0.645 ± 0.024 | - | 0.829 ± 0.082 | 0.987 ± 0.106 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x4x4` | 0.012 ± 0.003 | - | 0.013 ± 0.003 | - | 0.018 ± 0.000 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x8x8` | 0.036 ± 0.000 | - | 0.037 ± 0.001 | - | 0.054 ± 0.000 | 0.119 ± 0.126 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.321 ± 0.025 | - | 0.348 ± 0.049 | - | 0.535 ± 0.188 | 0.890 ± 0.119 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.843 ± 0.042 | - | 0.843 ± 0.074 | - | 2.428 ± 1.165 | 1.205 ± 0.082 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 2.688 ± 0.264 | - | 2.766 ± 0.362 | - | 8.762 ± 3.584 | 3.781 ± 0.235 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 3.438 ± 0.466 | - | 3.521 ± 0.285 | - | 3.409 ± 0.227 | 3.713 ± 0.088 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.216 ± 0.005 | - | 0.095 ± 0.104 | - | 0.094 ± 0.002 | 0.157 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.027 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.006 ± 0.001 | - | 0.009 ± 0.002 | - | 0.011 ± 0.002 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | - | 0.006 ± 0.000 | 0.017 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.015 ± 0.003 | - | 0.016 ± 0.000 | - | 0.023 ± 0.001 | 0.085 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.003 ± 0.001 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.018 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.001 | - | 0.013 ± 0.001 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.019 ± 0.003 | - | 0.023 ± 0.004 | - | 0.030 ± 0.003 | 0.092 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 13.074 ± 1.629 | - | 12.642 ± 3.350 | - | 32.582 ± 3.891 | 16.099 ± 0.538 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.021 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.478 ± 0.026 | - | 0.485 ± 0.054 | - | 0.948 ± 0.256 | 0.501 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.019 ± 0.001 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.037 ± 0.002 | - | 0.039 ± 0.001 | - | 0.086 ± 0.102 | 0.125 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x2x2` | 0.409 ± 0.158 | - | 0.397 ± 0.077 | - | 0.292 ± 0.003 | 0.808 ± 0.602 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x4x4` | 1.328 ± 0.187 | - | 1.455 ± 0.307 | - | 1.389 ± 0.181 | 1.744 ± 0.174 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x8x8` | 4.474 ± 0.395 | - | 4.508 ± 1.077 | - | 5.981 ± 0.144 | 6.365 ± 1.335 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x128x128` | 1.941 ± 0.426 | - | 1.822 ± 0.102 | - | 1.137 ± 0.083 | 2.251 ± 1.347 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x32x32` | 0.063 ± 0.006 | - | 0.063 ± 0.009 | - | 0.072 ± 0.004 | 0.250 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x4x4` | 0.006 ± 0.001 | - | 0.009 ± 0.000 | - | 0.007 ± 0.001 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x8x8` | 0.006 ± 0.001 | - | 0.008 ± 0.008 | - | 0.010 ± 0.002 | 0.017 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.001 | - | 0.008 ± 0.000 | 0.015 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x8x8` | 0.016 ± 0.013 | - | 0.017 ± 0.000 | - | 0.020 ± 0.004 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | - | 0.005 ± 0.000 | 0.023 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.050 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x8x8` | 0.020 ± 0.003 | - | 0.021 ± 0.003 | - | 0.027 ± 0.006 | 0.037 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x128x128` | 15.912 ± 1.809 | - | 15.351 ± 0.524 | - | 7.973 ± 0.628 | 9.498 ± 0.484 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.006 | - | 0.008 ± 0.002 | 0.014 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x32x32` | 0.577 ± 0.096 | - | 0.621 ± 0.071 | - | 0.609 ± 0.067 | 1.585 ± 0.862 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.015 ± 0.003 | 0.022 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x8x8` | 0.038 ± 0.023 | - | 0.032 ± 0.005 | - | 0.045 ± 0.011 | 0.093 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.350 ± 0.060 | - | 0.356 ± 0.081 | - | 0.694 ± 0.005 | 0.562 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 1.409 ± 0.158 | - | 1.451 ± 0.232 | - | 1.454 ± 0.654 | 1.000 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 2.285 ± 0.161 | - | 2.286 ± 0.371 | - | 8.384 ± 4.796 | 2.714 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 1.956 ± 0.154 | - | 1.827 ± 0.058 | - | 1.236 ± 0.842 | 1.060 ± 0.059 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.013 ± 0.001 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.065 ± 0.007 | - | 0.065 ± 0.001 | - | 0.175 ± 0.004 | 0.126 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | - | 0.006 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | - | 0.015 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.005 ± 0.001 | - | 0.006 ± 0.026 | - | 0.008 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.012 ± 0.000 | - | 0.014 ± 0.004 | - | 0.019 ± 0.001 | 0.027 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.001 | - | 0.015 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.001 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.016 ± 0.003 | - | 0.017 ± 0.003 | - | 0.024 ± 0.000 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 8.236 ± 1.171 | - | 8.823 ± 0.746 | - | 13.207 ± 7.298 | 4.274 ± 0.393 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.005 ± 0.000 | - | 0.018 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.373 ± 0.039 | - | 0.368 ± 0.060 | - | 0.578 ± 0.082 | 0.345 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.011 ± 0.023 | - | 0.012 ± 0.000 | - | 0.015 ± 0.003 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.038 ± 0.039 | - | 0.037 ± 0.007 | - | 0.043 ± 0.001 | 0.117 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x2x2` | 0.265 ± 0.021 | - | 0.248 ± 0.010 | - | 0.126 ± 0.011 | 0.864 ± 0.312 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x4x4` | 1.044 ± 0.172 | - | 0.997 ± 0.151 | - | 0.711 ± 0.018 | 1.980 ± 0.497 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x8x8` | 2.843 ± 0.055 | - | 2.627 ± 0.036 | - | 2.356 ± 0.066 | 6.897 ± 1.088 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x128x128` | 0.475 ± 0.009 | - | 0.461 ± 0.127 | - | 0.459 ± 0.027 | 1.574 ± 1.566 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x32x32` | 0.029 ± 0.000 | - | 0.029 ± 0.001 | - | 0.030 ± 0.001 | 0.123 ± 0.116 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.027 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x8x8` | 0.009 ± 0.001 | - | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.030 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.028 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x8x8` | 0.011 ± 0.000 | - | 0.014 ± 0.003 | - | 0.014 ± 0.000 | 0.032 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x128x128` | 3.823 ± 0.069 | - | 3.964 ± 0.275 | - | 3.610 ± 0.161 | 12.379 ± 7.056 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x32x32` | 0.216 ± 0.003 | - | 0.216 ± 0.021 | - | 0.195 ± 0.012 | 0.710 ± 0.102 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.002 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x8x8` | 0.023 ± 0.005 | - | 0.022 ± 0.003 | - | 0.025 ± 0.004 | 0.137 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.262 ± 0.030 | - | 0.290 ± 0.135 | - | 0.177 ± 0.043 | 0.530 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 0.992 ± 0.168 | - | 0.985 ± 0.036 | - | 0.919 ± 0.118 | 1.020 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 1.534 ± 0.452 | - | 1.497 ± 0.176 | - | 2.671 ± 0.130 | 2.683 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.519 ± 0.057 | - | 0.525 ± 0.107 | - | 0.573 ± 0.133 | 0.999 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.030 ± 0.001 | - | 0.030 ± 0.001 | - | 0.031 ± 0.007 | 0.128 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | - | 0.008 ± 0.002 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.005 ± 0.002 | - | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.001 | - | 0.008 ± 0.041 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.011 ± 0.002 | - | 0.010 ± 0.003 | - | 0.012 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | - | 0.006 ± 0.002 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.001 | - | 0.009 ± 0.033 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.011 ± 0.003 | - | 0.012 ± 0.000 | - | 0.017 ± 0.004 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 2.335 ± 0.106 | - | 2.290 ± 0.166 | - | 4.763 ± 0.710 | 4.108 ± 0.074 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.194 ± 0.170 | - | 0.198 ± 0.050 | - | 0.221 ± 0.028 | 0.374 ± 0.069 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.010 ± 0.002 | - | 0.020 ± 0.000 | - | 0.012 ± 0.003 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.021 ± 0.000 | - | 0.024 ± 0.005 | - | 0.027 ± 0.003 | 0.100 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x2x2` | 0.072 ± 0.002 | - | 0.072 ± 0.001 | - | 0.202 ± 0.016 | 0.182 ± 0.092 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x4x4` | 0.168 ± 0.007 | - | 0.178 ± 0.016 | - | 0.338 ± 0.069 | 0.337 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x8x8` | 0.456 ± 0.037 | - | 0.466 ± 0.035 | - | 0.582 ± 0.131 | 0.576 ± 0.091 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x128x128` | 0.131 ± 0.004 | - | 0.133 ± 0.010 | - | 0.075 ± 0.009 | 0.159 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x32x32` | 0.010 ± 0.002 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.051 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x64x24` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.014 ± 0.003 | 0.061 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.037 | 0.061 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.031 | 0.057 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x128x128` | 1.187 ± 0.031 | - | 1.211 ± 0.137 | - | 0.644 ± 0.103 | 0.611 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x32x32` | 0.054 ± 0.001 | - | 0.056 ± 0.007 | - | 0.042 ± 0.007 | 0.108 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x4x4` | 0.004 ± 0.000 | - | 0.004 ± 0.001 | - | 0.010 ± 0.000 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.051 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.077 ± 0.002 | - | 0.085 ± 0.005 | - | 0.480 ± 0.140 | 0.216 ± 0.158 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.178 ± 0.010 | - | 0.183 ± 0.007 | - | 0.463 ± 0.067 | 0.249 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.506 ± 0.035 | - | 0.494 ± 0.066 | - | 0.799 ± 0.133 | 0.305 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.229 ± 0.116 | - | 0.205 ± 0.009 | - | 0.151 ± 0.083 | 0.155 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.005 ± 0.000 | - | 0.003 ± 0.000 | - | 0.114 ± 0.067 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.046 ± 0.027 | 0.074 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.003 ± 0.001 | - | 0.068 ± 0.107 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.015 ± 0.003 | - | 0.011 ± 0.000 | - | 0.105 ± 0.038 | 0.142 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.003 ± 0.000 | - | 0.100 ± 0.082 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.094 ± 0.057 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | - | 0.051 ± 0.053 | 0.014 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.003 ± 0.000 | - | 0.011 ± 0.006 | - | 0.088 ± 0.065 | 0.108 ± 0.067 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.003 ± 0.000 | - | 0.100 ± 0.020 | 0.013 ± 0.100 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.004 ± 0.000 | - | 0.130 ± 0.034 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.004 ± 0.000 | - | 0.004 ± 0.000 | - | 0.118 ± 0.066 | 0.087 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.765 ± 0.113 | - | 0.598 ± 0.061 | - | 0.920 ± 0.128 | 0.984 ± 0.192 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.003 ± 0.001 | - | 0.119 ± 0.026 | 0.036 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.055 ± 0.004 | - | 0.058 ± 0.001 | - | 0.175 ± 0.206 | 0.148 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.008 ± 0.000 | - | 0.004 ± 0.007 | - | 0.176 ± 0.042 | 0.075 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.131 ± 0.074 | 0.063 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x2x2` | 0.182 ± 0.120 | - | 0.168 ± 0.068 | - | 0.284 ± 0.000 | 0.963 ± 0.326 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x4x4` | 0.415 ± 0.087 | - | 0.449 ± 0.242 | - | 0.588 ± 0.013 | 0.988 ± 0.242 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x8x8` | 0.951 ± 0.052 | - | 1.182 ± 0.992 | - | 1.420 ± 0.018 | 2.480 ± 0.656 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x128x128` | 0.416 ± 0.017 | - | 0.537 ± 0.179 | - | 0.355 ± 0.021 | 0.460 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.015 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x32x32` | 0.011 ± 0.003 | - | 0.015 ± 0.003 | - | 0.020 ± 0.004 | 0.062 ± 0.080 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.014 ± 0.065 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x64x24` | 0.031 ± 0.022 | - | 0.022 ± 0.004 | - | 0.022 ± 0.005 | 0.162 ± 0.120 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.004 ± 0.000 | 0.037 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x8x8` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.001 | - | 0.004 ± 0.035 | - | 0.004 ± 0.000 | 0.040 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x8x8` | 0.012 ± 0.000 | - | 0.015 ± 0.000 | - | 0.008 ± 0.000 | 0.017 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x128x128` | 3.596 ± 1.953 | - | 3.288 ± 0.684 | - | 2.987 ± 0.065 | 5.854 ± 3.927 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.016 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x32x32` | 0.104 ± 0.039 | - | 0.090 ± 0.013 | - | 0.093 ± 0.001 | 0.348 ± 0.141 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x8x8` | 0.021 ± 0.000 | - | 0.024 ± 0.000 | - | 0.014 ± 0.000 | 0.065 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.166 ± 0.015 | - | 0.154 ± 0.013 | - | 0.411 ± 0.115 | 0.361 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.411 ± 0.011 | - | 0.385 ± 0.053 | - | 0.835 ± 0.143 | 0.850 ± 0.059 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.613 ± 0.179 | - | 0.627 ± 0.023 | - | 1.798 ± 0.257 | 0.770 ± 0.100 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.374 ± 0.022 | - | 0.436 ± 0.039 | - | 0.783 ± 0.306 | 0.373 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.003 ± 0.000 | - | 0.035 ± 0.054 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.015 ± 0.001 | - | 0.014 ± 0.003 | - | 0.052 ± 0.106 | 0.066 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.038 ± 0.061 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.020 ± 0.005 | - | 0.019 ± 0.001 | - | 0.109 ± 0.088 | 0.095 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.004 ± 0.001 | - | 0.046 ± 0.014 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.003 ± 0.001 | - | 0.033 ± 0.048 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | - | 0.036 ± 0.023 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.011 ± 0.001 | - | 0.006 ± 0.001 | - | 0.073 ± 0.043 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.071 ± 0.027 | 0.013 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.041 ± 0.048 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.006 ± 0.006 | - | 0.006 ± 0.002 | - | 0.079 ± 0.010 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 2.659 ± 1.707 | - | 2.278 ± 0.139 | - | 3.863 ± 1.855 | 1.788 ± 0.372 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | 0.004 ± 0.000 | - | 0.032 ± 0.057 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.083 ± 0.006 | - | 0.090 ± 0.001 | - | 0.130 ± 0.048 | 0.171 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.062 ± 0.027 | 0.014 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.001 | - | 0.059 ± 0.027 | 0.021 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.182 ± 0.070 | - | 0.185 ± 0.142 | - | 0.117 ± 0.002 | 0.221 ± 0.084 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.176 ± 0.044 | - | 0.201 ± 0.051 | - | 0.180 ± 0.022 | 0.435 ± 0.266 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.432 ± 0.072 | - | 0.516 ± 0.192 | - | 0.327 ± 0.036 | 0.661 ± 0.229 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x128x128,rhs=1` | 0.112 ± 0.022 | - | 0.121 ± 0.053 | - | 0.060 ± 0.001 | 0.123 ± 0.077 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x2x2,rhs=1` | 0.001 ± 0.000 | - | 0.020 ± 0.024 | - | 0.010 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x32x32,rhs=1` | 0.006 ± 0.000 | - | 0.009 ± 0.001 | - | 0.013 ± 0.000 | 0.049 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.033 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | - | 0.012 ± 0.002 | 0.032 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | - | 0.010 ± 0.000 | 0.012 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.019 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x8x8,rhs=1` | 0.003 ± 0.001 | - | 0.005 ± 0.000 | - | 0.011 ± 0.002 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.002 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.001 | - | 0.012 ± 0.002 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.003 | 0.017 ± 0.066 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x128x128,rhs=1` | 1.083 ± 0.336 | - | 0.999 ± 0.302 | - | 0.347 ± 0.002 | 0.621 ± 0.125 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x32x32,rhs=1` | 0.043 ± 0.029 | - | 0.048 ± 0.018 | - | 0.035 ± 0.000 | 0.106 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x4x4,rhs=1` | 0.003 ± 0.002 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x8x8,rhs=1` | 0.005 ± 0.024 | - | 0.007 ± 0.001 | - | 0.012 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.129 ± 0.075 | - | 0.093 ± 0.010 | - | 0.164 ± 0.022 | 0.282 ± 0.083 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.175 ± 0.020 | - | 0.153 ± 0.022 | - | 0.212 ± 0.023 | 0.257 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.341 ± 0.099 | - | 0.327 ± 0.040 | - | 0.410 ± 0.016 | 0.660 ± 0.077 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.216 ± 0.059 | - | 0.164 ± 0.064 | - | 0.069 ± 0.030 | 0.143 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.010 | - | 0.010 ± 0.001 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.005 | - | 0.014 ± 0.001 | 0.052 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.004 ± 0.004 | - | 0.008 ± 0.000 | - | 0.010 ± 0.001 | 0.010 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.011 ± 0.002 | - | 0.009 ± 0.001 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.005 ± 0.000 | - | 0.003 ± 0.000 | - | 0.031 ± 0.041 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | - | 0.010 ± 0.001 | 0.010 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.001 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.003 ± 0.001 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.558 ± 0.090 | - | 0.657 ± 0.114 | - | 0.496 ± 0.138 | 0.420 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | - | 0.088 ± 0.070 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.036 ± 0.009 | - | 0.040 ± 0.005 | - | 0.142 ± 0.072 | 0.164 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.001 | - | 0.078 ± 0.036 | 0.013 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.001 | - | 0.095 ± 0.039 | 0.022 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x2x2` | 0.886 ± 0.091 | - | 0.830 ± 0.140 | - | 1.288 ± 0.116 | 3.158 ± 0.990 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x4x4` | 2.686 ± 0.158 | - | 2.652 ± 0.159 | - | 5.200 ± 0.580 | 6.508 ± 0.786 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x8x8` | 10.065 ± 0.294 | - | 10.068 ± 1.169 | - | 16.269 ± 0.201 | 17.491 ± 1.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x128x128` | 5.671 ± 0.392 | - | 5.474 ± 0.267 | - | 5.324 ± 0.217 | 5.619 ± 0.246 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | - | 0.010 ± 0.001 | 0.016 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x32x32` | 0.136 ± 0.002 | - | 0.138 ± 0.001 | - | 0.201 ± 0.064 | 0.237 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x4x4` | 0.005 ± 0.001 | - | 0.005 ± 0.000 | - | 0.011 ± 0.003 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x64x24` | 0.119 ± 0.009 | - | 0.129 ± 0.006 | - | 0.192 ± 0.006 | 0.273 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x8x8` | 0.010 ± 0.002 | - | 0.011 ± 0.000 | - | 0.024 ± 0.006 | 0.064 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x2x2` | 0.004 ± 0.001 | - | 0.005 ± 0.001 | - | 0.010 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.002 | - | 0.022 ± 0.003 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x8x8` | 0.029 ± 0.010 | - | 0.032 ± 0.004 | - | 0.058 ± 0.009 | 0.078 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x2x2` | 0.005 ± 0.005 | - | 0.005 ± 0.000 | - | 0.013 ± 0.003 | 0.027 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x4x4` | 0.014 ± 0.002 | - | 0.013 ± 0.000 | - | 0.027 ± 0.004 | 0.039 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x8x8` | 0.033 ± 0.008 | - | 0.039 ± 0.006 | - | 0.073 ± 0.009 | 0.238 ± 0.246 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x128x128` | 46.969 ± 10.635 | - | 44.235 ± 4.889 | - | 37.871 ± 3.397 | 40.898 ± 2.823 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x2x2` | 0.008 ± 0.002 | - | 0.010 ± 0.036 | - | 0.019 ± 0.004 | 0.035 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x32x32` | 1.145 ± 0.164 | - | 1.178 ± 0.098 | - | 1.691 ± 0.061 | 2.005 ± 0.231 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x4x4` | 0.026 ± 0.005 | - | 0.026 ± 0.019 | - | 0.040 ± 0.001 | 0.061 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x8x8` | 0.069 ± 0.012 | - | 0.068 ± 0.009 | - | 0.152 ± 0.085 | 0.204 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 0.648 ± 0.036 | - | 0.683 ± 0.139 | - | 1.816 ± 0.824 | 3.260 ± 0.143 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 1.274 ± 0.128 | - | 1.309 ± 0.012 | - | 6.944 ± 1.461 | 4.401 ± 0.543 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 4.209 ± 0.198 | - | 5.288 ± 0.738 | - | 19.035 ± 4.076 | 10.345 ± 3.296 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 5.111 ± 0.317 | - | 5.036 ± 0.167 | - | 5.112 ± 0.391 | 5.567 ± 0.153 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.014 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.165 ± 0.075 | - | 0.159 ± 0.031 | - | 0.183 ± 0.006 | 0.375 ± 0.104 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.001 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.023 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.138 ± 0.018 | - | 0.147 ± 0.041 | - | 0.232 ± 0.124 | 0.355 ± 0.316 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.012 ± 0.002 | - | 0.013 ± 0.003 | - | 0.027 ± 0.003 | 0.030 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.010 ± 0.000 | - | 0.006 ± 0.001 | - | 0.011 ± 0.002 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.011 ± 0.002 | - | 0.010 ± 0.002 | - | 0.060 ± 0.051 | 0.032 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.025 ± 0.001 | - | 0.027 ± 0.000 | - | 0.068 ± 0.037 | 0.065 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.001 | - | 0.013 ± 0.000 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.014 ± 0.003 | - | 0.013 ± 0.002 | - | 0.074 ± 0.055 | 0.039 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.033 ± 0.000 | - | 0.035 ± 0.000 | - | 0.082 ± 0.012 | 0.080 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 22.251 ± 4.393 | - | 20.767 ± 3.408 | - | 40.045 ± 3.739 | 20.790 ± 4.896 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.009 ± 0.001 | - | 0.008 ± 0.000 | - | 0.018 ± 0.003 | 0.044 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.805 ± 0.135 | - | 0.808 ± 0.149 | - | 1.942 ± 0.356 | 1.185 ± 0.119 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.021 ± 0.000 | - | 0.022 ± 0.000 | - | 0.039 ± 0.001 | 0.066 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.065 ± 0.000 | - | 0.068 ± 0.001 | - | 0.149 ± 0.117 | 0.245 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x2x2` | 0.554 ± 0.024 | - | 0.523 ± 0.027 | - | 0.568 ± 0.017 | 2.422 ± 2.113 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x4x4` | 2.299 ± 0.272 | - | 2.277 ± 0.114 | - | 2.613 ± 0.154 | 6.745 ± 2.978 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x8x8` | 7.318 ± 0.452 | - | 7.673 ± 0.463 | - | 10.163 ± 0.275 | 18.674 ± 2.635 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x128x128` | 2.284 ± 0.067 | - | 2.280 ± 0.158 | - | 1.553 ± 0.090 | 1.739 ± 0.615 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | - | 0.007 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x32x32` | 0.107 ± 0.041 | - | 0.105 ± 0.028 | - | 0.119 ± 0.001 | 0.261 ± 0.324 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.001 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x64x24` | 0.073 ± 0.011 | - | 0.070 ± 0.009 | - | 0.103 ± 0.013 | 0.139 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.023 | - | 0.016 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.021 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.002 | - | 0.014 ± 0.001 | 0.030 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x8x8` | 0.022 ± 0.004 | - | 0.021 ± 0.000 | - | 0.032 ± 0.003 | 0.051 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.025 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.006 | - | 0.017 ± 0.002 | 0.040 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x8x8` | 0.029 ± 0.006 | - | 0.029 ± 0.007 | - | 0.043 ± 0.003 | 0.072 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x128x128` | 19.610 ± 4.162 | - | 18.520 ± 1.593 | - | 12.245 ± 0.964 | 13.440 ± 3.492 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.039 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x32x32` | 0.973 ± 0.106 | - | 0.972 ± 0.216 | - | 0.898 ± 0.061 | 1.226 ± 0.110 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x4x4` | 0.017 ± 0.003 | - | 0.021 ± 0.002 | - | 0.027 ± 0.001 | 0.046 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x8x8` | 0.052 ± 0.032 | - | 0.055 ± 0.009 | - | 0.080 ± 0.000 | 0.178 ± 0.085 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.528 ± 0.102 | - | 0.532 ± 0.058 | - | 1.418 ± 0.591 | 1.909 ± 0.063 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 2.145 ± 0.099 | - | 2.140 ± 0.095 | - | 4.114 ± 2.660 | 1.653 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 4.248 ± 0.647 | - | 4.111 ± 0.257 | - | 16.351 ± 4.181 | 6.168 ± 0.281 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 2.122 ± 0.150 | - | 2.101 ± 0.090 | - | 1.966 ± 0.288 | 1.515 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.107 ± 0.018 | - | 0.101 ± 0.008 | - | 0.130 ± 0.013 | 0.210 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.085 ± 0.009 | - | 0.086 ± 0.012 | - | 0.117 ± 0.027 | 0.175 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.008 ± 0.002 | - | 0.009 ± 0.000 | - | 0.018 ± 0.005 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.013 ± 0.000 | - | 0.008 ± 0.002 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.010 ± 0.001 | - | 0.011 ± 0.002 | - | 0.016 ± 0.001 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.021 ± 0.002 | - | 0.026 ± 0.001 | - | 0.043 ± 0.088 | 0.043 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.011 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.012 ± 0.001 | - | 0.013 ± 0.002 | - | 0.017 ± 0.001 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.026 ± 0.002 | - | 0.027 ± 0.000 | - | 0.054 ± 0.001 | 0.057 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 8.774 ± 0.790 | - | 9.149 ± 0.829 | - | 16.083 ± 3.629 | 6.677 ± 0.118 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.012 ± 0.009 | - | 0.018 ± 0.000 | - | 0.011 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.517 ± 0.093 | - | 0.523 ± 0.042 | - | 1.164 ± 0.164 | 0.633 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.021 ± 0.003 | - | 0.022 ± 0.004 | - | 0.028 ± 0.001 | 0.044 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.052 ± 0.001 | - | 0.055 ± 0.002 | - | 0.104 ± 0.053 | 0.121 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x2x2` | 0.404 ± 0.089 | - | unsupported | - | 0.258 ± 0.046 | 1.388 ± 0.096 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x4x4` | 1.706 ± 0.133 | - | unsupported | - | 1.661 ± 0.113 | 2.634 ± 0.115 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x8x8` | 4.621 ± 0.269 | - | unsupported | - | 3.736 ± 0.145 | 6.125 ± 0.408 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x128x128` | 1.161 ± 0.089 | - | unsupported | - | 0.758 ± 0.099 | 0.829 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x32x32` | 0.041 ± 0.009 | - | unsupported | - | 0.040 ± 0.001 | 0.054 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | unsupported | - | 0.007 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x64x24` | 0.030 ± 0.004 | - | unsupported | - | 0.036 ± 0.006 | 0.048 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | unsupported | - | 0.010 ± 0.004 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.014 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x8x8` | 0.014 ± 0.003 | - | unsupported | - | 0.018 ± 0.003 | 0.025 ± 0.068 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.007 ± 0.001 | 0.015 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.031 | - | unsupported | - | 0.011 ± 0.002 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x8x8` | 0.017 ± 0.000 | - | unsupported | - | 0.022 ± 0.005 | 0.031 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x128x128` | 8.629 ± 0.392 | - | unsupported | - | 6.530 ± 0.824 | 6.341 ± 0.136 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x32x32` | 0.350 ± 0.045 | - | unsupported | - | 0.283 ± 0.008 | 0.371 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | unsupported | - | 0.016 ± 0.000 | 0.030 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x8x8` | 0.033 ± 0.002 | - | unsupported | - | 0.037 ± 0.004 | 0.048 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.347 ± 0.063 | - | unsupported | - | 0.348 ± 0.057 | 1.715 ± 0.216 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 1.808 ± 0.109 | - | unsupported | - | 2.091 ± 1.505 | 1.701 ± 0.353 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 2.413 ± 0.324 | - | unsupported | - | 5.048 ± 0.365 | 3.288 ± 0.283 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 1.158 ± 0.124 | - | unsupported | - | 0.938 ± 0.213 | 0.811 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | unsupported | - | 0.005 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.042 ± 0.027 | - | unsupported | - | 0.045 ± 0.010 | 0.060 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.008 ± 0.002 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.030 ± 0.003 | - | unsupported | - | 0.035 ± 0.001 | 0.041 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.001 | - | unsupported | - | 0.027 ± 0.003 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.001 | - | unsupported | - | 0.027 ± 0.017 | 0.017 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.016 ± 0.002 | - | unsupported | - | 0.045 ± 0.007 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.002 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.013 ± 0.004 | 0.020 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.017 ± 0.004 | - | unsupported | - | 0.057 ± 0.011 | 0.031 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 4.637 ± 0.762 | - | unsupported | - | 7.292 ± 0.954 | 3.444 ± 0.155 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.008 ± 0.001 | 0.051 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.215 ± 0.093 | - | unsupported | - | 0.434 ± 0.124 | 0.289 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.012 ± 0.003 | - | unsupported | - | 0.019 ± 0.004 | 0.034 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.041 ± 0.003 | - | unsupported | - | 0.114 ± 0.011 | 0.047 ± 0.002 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.949 ± 0.268 | - | unsupported | - | 0.927 ± 0.112 | 1.322 ± 0.358 | 2.667 ± 1.324 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.076 ± 0.062 | - | unsupported | - | 0.078 ± 0.024 | 0.212 ± 0.062 | 0.068 ± 0.006 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.122 ± 0.018 | - | unsupported | - | 0.139 ± 0.011 | 0.187 ± 0.006 | 0.142 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.244 ± 0.008 | - | unsupported | - | 0.324 ± 0.034 | 0.395 ± 0.064 | 0.695 ± 0.047 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.682 ± 0.120 | - | unsupported | - | 0.901 ± 0.279 | 0.957 ± 0.306 | 3.693 ± 3.499 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.069 ± 0.003 | - | unsupported | - | 0.219 ± 0.164 | 0.161 ± 0.033 | 0.086 ± 0.015 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.123 ± 0.004 | - | unsupported | - | 0.169 ± 0.022 | 0.222 ± 0.029 | 0.255 ± 0.084 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.228 ± 0.050 | - | unsupported | - | 0.323 ± 0.052 | 0.384 ± 0.114 | 0.851 ± 0.132 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.570 ± 0.129 | - | unsupported | - | 0.218 ± 0.036 | 1.092 ± 0.174 | 0.511 ± 0.046 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.063 ± 0.055 | - | unsupported | - | 0.052 ± 0.009 | 0.086 ± 0.045 | 0.055 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.053 ± 0.006 | - | unsupported | - | 0.060 ± 0.023 | 0.105 ± 0.001 | 0.079 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.168 ± 0.102 | - | unsupported | - | 0.091 ± 0.018 | 0.178 ± 0.018 | 0.233 ± 0.018 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.385 ± 0.051 | - | unsupported | - | 0.208 ± 0.057 | 0.453 ± 0.124 | 0.423 ± 0.020 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.037 ± 0.007 | - | unsupported | - | 0.044 ± 0.009 | 0.102 ± 0.009 | 0.056 ± 0.007 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.048 ± 0.007 | - | unsupported | - | 0.052 ± 0.016 | 0.081 ± 0.011 | 0.067 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.157 ± 0.009 | - | unsupported | - | 0.084 ± 0.008 | 0.210 ± 0.064 | 0.211 ± 0.036 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.240 ± 0.036 | - | 0.244 ± 0.004 | - | 0.097 ± 0.017 | 0.180 ± 0.041 | 0.255 ± 0.033 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.021 ± 0.000 | - | 0.026 ± 0.008 | - | 0.025 ± 0.004 | 0.025 ± 0.002 | 0.039 ± 0.010 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.048 ± 0.004 | - | 0.046 ± 0.005 | - | 0.031 ± 0.004 | 0.032 ± 0.002 | 0.052 ± 0.009 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.128 ± 0.004 | - | 0.132 ± 0.004 | - | 0.043 ± 0.007 | 0.058 ± 0.002 | 0.103 ± 0.009 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.232 ± 0.023 | - | 0.255 ± 0.033 | - | 0.088 ± 0.009 | 0.203 ± 0.021 | 0.239 ± 0.010 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.021 ± 0.000 | - | 0.029 ± 0.008 | - | 0.040 ± 0.042 | 0.025 ± 0.001 | 0.035 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.026 ± 0.001 | - | 0.028 ± 0.000 | - | 0.032 ± 0.009 | 0.032 ± 0.001 | 0.044 ± 0.009 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.071 ± 0.006 | - | 0.076 ± 0.012 | - | 0.070 ± 0.013 | 0.100 ± 0.035 | 0.101 ± 0.001 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 1 | `1536x1536` | 49.333 ± 2.525 | - | 48.085 ± 6.724 | - | 22.830 ± 4.730 | 15.185 ± 5.190 | 45.552 ± 9.839 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 21.404 ± 2.067 | - | 22.563 ± 1.175 | - | 24.083 ± 5.043 | 13.546 ± 3.562 | 356.856 ± 58.218 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 1 | `1024x1024` | 28.416 ± 2.702 | - | 23.579 ± 3.944 | - | 7.852 ± 2.650 | 6.556 ± 0.191 | 22.857 ± 8.379 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 17.003 ± 0.660 | - | 12.422 ± 0.861 | - | 8.580 ± 2.263 | 9.775 ± 1.407 | 222.601 ± 21.880 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 1 | `160x160` | 7.531 ± 0.926 | - | 6.906 ± 0.447 | - | 7.442 ± 0.130 | 8.095 ± 0.265 | 6.967 ± 0.364 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 6.823 ± 0.333 | - | 7.003 ± 0.421 | - | 11.660 ± 3.309 | 9.371 ± 1.115 | 379.693 ± 392.700 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 1 | `192x192` | 9.175 ± 0.260 | - | 7.830 ± 1.259 | - | 8.917 ± 0.585 | 6.812 ± 0.124 | 7.410 ± 0.169 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 8.771 ± 0.447 | - | 8.987 ± 0.951 | - | 10.670 ± 3.125 | 10.014 ± 4.669 | 259.648 ± 17.935 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 1 | `512x512` | 18.297 ± 1.465 | - | 18.378 ± 0.888 | - | 22.460 ± 2.578 | 24.310 ± 2.001 | 13.396 ± 1.150 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 14.580 ± 0.100 | - | 15.453 ± 0.234 | - | 26.332 ± 1.395 | 25.129 ± 5.314 | 624.858 ± 42.791 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `256x128` | 0.416 ± 0.078 | 0.530 ± 0.259 | unsupported | - | 0.411 ± 0.047 | 0.381 ± 0.006 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `768x384` | 8.472 ± 1.541 | 8.612 ± 2.229 | unsupported | - | 4.870 ± 1.381 | 5.294 ± 1.844 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.732 ± 0.025 | 0.823 ± 0.065 | unsupported | - | 0.312 ± 0.006 | 0.388 ± 0.051 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 8.038 ± 3.270 | 6.979 ± 1.483 | unsupported | - | 3.688 ± 0.168 | 4.078 ± 0.619 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 1 | `768x768` | 46.914 ± 8.715 | - | 40.876 ± 10.661 | - | 11.505 ± 0.883 | 9.356 ± 0.393 | 28.809 ± 1.938 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 20.518 ± 1.558 | - | 20.494 ± 2.166 | - | 13.327 ± 8.517 | 15.280 ± 5.239 | 396.573 ± 20.354 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 1 | `768x384,rhs=16` | - | 27.375 ± 6.774 | 18.672 ± 6.057 | - | 5.533 ± 0.541 | 30.998 ± 0.887 | 8.292 ± 1.349 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 16.648 ± 2.206 | 15.939 ± 1.322 | - | 6.675 ± 2.237 | 32.013 ± 3.032 | 164.107 ± 161.218 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 1 | `1024x1024` | 39.786 ± 12.609 | - | 33.693 ± 7.046 | - | 16.899 ± 1.366 | 13.816 ± 0.419 | 28.668 ± 8.345 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 22.956 ± 2.808 | - | 22.364 ± 3.610 | - | 20.299 ± 11.990 | 12.443 ± 1.780 | 246.653 ± 23.214 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 1 | `2048x2048` | 1.023 ± 0.625 | - | 1.219 ± 0.386 | - | 2.272 ± 0.142 | 6.912 ± 0.424 | 5.666 ± 0.123 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.818 ± 0.028 | - | 0.964 ± 0.166 | - | 2.419 ± 0.157 | 4.166 ± 0.329 | 8.645 ± 3.319 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 1 | `512x256` | 20.254 ± 2.851 | - | 20.147 ± 5.721 | - | 12.615 ± 5.526 | 14.831 ± 0.786 | 22.532 ± 2.105 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 16.363 ± 2.311 | - | 16.169 ± 0.778 | - | 17.522 ± 1.792 | 11.068 ± 0.384 | 943.738 ± 54.083 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 1 | `512x256` | 26.236 ± 6.954 | - | 24.292 ± 9.842 | - | 13.077 ± 2.114 | 15.088 ± 0.923 | 21.791 ± 2.799 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 19.033 ± 0.729 | - | 19.384 ± 0.261 | - | 16.339 ± 5.668 | 11.780 ± 0.802 | 969.061 ± 55.925 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `256x128` | 1.546 ± 0.442 | 1.440 ± 0.463 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `768x384` | 35.940 ± 6.388 | 32.793 ± 2.740 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 1.478 ± 0.572 | 1.665 ± 0.418 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 21.537 ± 2.398 | 23.493 ± 0.934 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `256x128` | 1.376 ± 0.163 | 1.357 ± 0.129 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `768x384` | 31.492 ± 2.643 | 36.805 ± 6.180 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 1.275 ± 0.304 | 1.247 ± 0.359 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 28.907 ± 7.848 | 23.765 ± 2.449 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 1 | `1024x1024` | 31.926 ± 3.217 | - | 25.488 ± 6.709 | - | 5.915 ± 0.781 | 7.222 ± 0.312 | 21.614 ± 1.738 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 17.057 ± 1.239 | - | 13.324 ± 0.816 | - | 8.908 ± 0.738 | 11.702 ± 5.905 | 236.423 ± 20.789 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 1 | `768x384` | - | 68.902 ± 11.526 | 70.055 ± 10.302 | - | 39.534 ± 12.797 | 33.054 ± 2.024 | 71.685 ± 5.572 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 60.976 ± 3.454 | 54.091 ± 3.623 | - | 57.647 ± 10.506 | 37.993 ± 4.715 | 1748.963 ± 165.094 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 1 | `4096x4096,rhs=64` | 42.846 ± 5.852 | - | 41.345 ± 5.091 | - | 18.595 ± 5.376 | 64.715 ± 2.294 | 29.725 ± 3.116 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 21.956 ± 7.963 | - | 20.200 ± 1.731 | - | 16.013 ± 1.577 | 43.084 ± 8.786 | 63.221 ± 58.917 | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `1024x64` | 0.210 ± 0.046 | 0.188 ± 0.026 | 0.218 ± 0.025 | 1 | 0.060 ± 0.004 | 0.034 ± 0.003 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `4096x256` | 3.202 ± 0.313 | 3.429 ± 0.328 | 3.258 ± 0.389 | 1 | 0.936 ± 0.769 | 0.530 ± 0.079 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.211 ± 0.044 | 0.194 ± 0.007 | 0.209 ± 0.022 | 1 | 0.056 ± 0.002 | 0.087 ± 0.004 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 2.012 ± 0.042 | 2.075 ± 0.120 | 1.467 ± 0.398 | 1 | 0.624 ± 0.120 | 0.320 ± 0.103 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `1024x64` | 0.101 ± 0.015 | 0.089 ± 0.002 | 0.087 ± 0.006 | 1 | 0.087 ± 0.002 | 0.203 ± 0.012 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `4096x256` | 1.222 ± 0.089 | 1.203 ± 0.090 | 1.420 ± 0.368 | 1 | 1.597 ± 0.874 | 2.788 ± 0.668 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.121 ± 0.009 | 0.051 ± 0.009 | 0.056 ± 0.004 | 1 | 0.106 ± 0.032 | 0.130 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.873 ± 0.161 | 1.750 ± 0.631 | 1.459 ± 0.709 | 1 | 0.962 ± 0.179 | 1.282 ± 0.158 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `1024x64` | 0.285 ± 0.028 | 0.274 ± 0.023 | 0.283 ± 0.044 | 1 | 0.286 ± 0.019 | 0.079 ± 0.008 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `4096x256` | 4.936 ± 0.500 | 4.629 ± 0.675 | 4.225 ± 0.830 | 1 | 4.794 ± 0.437 | 1.181 ± 0.625 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.153 ± 0.110 | 0.271 ± 0.003 | 0.274 ± 0.016 | 1 | 0.263 ± 0.055 | 0.075 ± 0.020 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 2.818 ± 0.589 | 2.900 ± 1.095 | 3.647 ± 0.562 | 1 | 3.159 ± 0.207 | 0.534 ± 0.081 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.025 ± 0.001 | 0.026 ± 0.003 | 0.073 ± 0.017 | 11 | 0.047 ± 0.001 | 0.084 ± 0.015 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.416 ± 0.018 | 0.441 ± 0.046 | 0.617 ± 0.065 | 11 | 0.610 ± 0.042 | 0.787 ± 0.056 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.029 ± 0.002 | 0.029 ± 0.002 | 0.078 ± 0.007 | 11 | 0.100 ± 0.007 | 0.182 ± 0.018 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.256 ± 0.221 | 0.302 ± 0.053 | 1.117 ± 0.028 | 11 | 0.454 ± 0.041 | 0.650 ± 0.452 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.023 ± 0.001 | 0.027 ± 0.001 | 0.055 ± 0.002 | 11 | 0.087 ± 0.012 | 0.066 ± 0.007 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.499 ± 0.021 | 0.550 ± 0.014 | 0.600 ± 0.030 | 11 | 2.090 ± 0.330 | 0.843 ± 0.271 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.024 ± 0.001 | 0.024 ± 0.001 | 0.047 ± 0.002 | 11 | 0.174 ± 0.011 | 0.082 ± 0.066 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.637 ± 0.108 | 0.626 ± 0.031 | 1.193 ± 0.290 | 11 | 1.835 ± 0.112 | 0.877 ± 0.565 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.092 ± 0.016 | 0.084 ± 0.002 | 0.157 ± 0.025 | 10 | 0.090 ± 0.022 | 0.130 ± 0.014 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 1.121 ± 0.024 | 1.179 ± 0.028 | 1.295 ± 0.264 | 10 | 1.736 ± 0.183 | 1.601 ± 0.181 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.052 ± 0.001 | 0.054 ± 0.001 | 0.127 ± 0.005 | 10 | 0.102 ± 0.007 | 0.225 ± 0.026 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.921 ± 0.112 | 0.914 ± 0.090 | 1.624 ± 0.192 | 10 | 1.022 ± 0.035 | 1.472 ± 0.066 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.089 ± 0.002 | 0.083 ± 0.005 | 0.094 ± 0.011 | 10 | 0.107 ± 0.005 | 0.098 ± 0.013 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.417 ± 0.109 | 1.155 ± 0.043 | 1.221 ± 0.427 | 10 | 2.701 ± 0.240 | 1.860 ± 0.111 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.064 ± 0.002 | 0.065 ± 0.006 | 0.089 ± 0.002 | 10 | 0.155 ± 0.014 | 0.215 ± 0.026 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.981 ± 0.273 | 0.746 ± 0.371 | 1.731 ± 0.809 | 10 | 1.591 ± 0.299 | 1.488 ± 0.153 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.161 ± 0.022 | 0.170 ± 0.034 | 0.179 ± 0.013 | 13 | unsupported | 0.138 ± 0.023 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 2.204 ± 0.069 | 2.009 ± 0.174 | 1.631 ± 0.064 | 13 | unsupported | 2.313 ± 0.120 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.098 ± 0.002 | 0.137 ± 0.070 | 0.147 ± 0.007 | 13 | unsupported | 0.257 ± 0.024 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 1.584 ± 0.102 | 1.588 ± 0.239 | 2.354 ± 0.192 | 13 | unsupported | 2.081 ± 0.247 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.181 ± 0.009 | 0.161 ± 0.021 | 0.115 ± 0.008 | 13 | unsupported | 0.131 ± 0.005 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 2.431 ± 0.099 | 2.629 ± 0.542 | 1.659 ± 0.216 | 13 | unsupported | 2.170 ± 0.140 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.098 ± 0.009 | 0.099 ± 0.026 | 0.143 ± 0.011 | 13 | unsupported | 0.251 ± 0.012 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 1.786 ± 0.174 | 1.770 ± 0.170 | 2.473 ± 0.475 | 13 | unsupported | 2.224 ± 0.166 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.012 ± 0.001 | 0.012 ± 0.001 | 0.017 ± 0.003 | 3 | 0.008 ± 0.001 | 0.060 ± 0.012 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.083 ± 0.002 | 0.083 ± 0.002 | 0.093 ± 0.004 | 3 | 0.065 ± 0.005 | 0.310 ± 0.108 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.015 ± 0.004 | 0.015 ± 0.002 | 0.018 ± 0.003 | 3 | 0.059 ± 0.012 | 0.039 ± 0.026 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.109 ± 0.043 | 0.184 ± 0.102 | 0.174 ± 0.123 | 3 | 0.147 ± 0.012 | 0.160 ± 0.019 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.014 ± 0.001 | 0.014 ± 0.001 | 0.014 ± 0.001 | 3 | 0.008 ± 0.000 | 0.045 ± 0.005 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.095 ± 0.001 | 0.095 ± 0.002 | 0.096 ± 0.002 | 3 | 0.144 ± 0.019 | 0.269 ± 0.147 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.015 ± 0.002 | 0.015 ± 0.004 | 0.015 ± 0.003 | 3 | 0.064 ± 0.012 | 0.053 ± 0.021 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.318 ± 0.107 | 0.180 ± 0.110 | 0.122 ± 0.075 | 3 | 0.256 ± 0.035 | 0.142 ± 0.065 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.015 ± 0.001 | 0.016 ± 0.002 | 0.043 ± 0.002 | 7 | 0.029 ± 0.002 | 0.084 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.276 ± 0.021 | 0.295 ± 0.073 | 0.317 ± 0.009 | 7 | 0.360 ± 0.025 | 0.586 ± 0.057 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.014 ± 0.001 | 0.014 ± 0.001 | 0.038 ± 0.002 | 7 | 0.135 ± 0.037 | 0.081 ± 0.010 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.219 ± 0.070 | 0.203 ± 0.023 | 0.625 ± 0.068 | 7 | 0.513 ± 0.147 | 0.416 ± 0.205 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.015 ± 0.001 | 0.015 ± 0.000 | 0.034 ± 0.008 | 7 | 0.062 ± 0.001 | 0.069 ± 0.017 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.361 ± 0.053 | 0.384 ± 0.013 | 0.346 ± 0.016 | 7 | 1.876 ± 0.517 | 0.536 ± 0.053 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.014 ± 0.001 | 0.016 ± 0.001 | 0.034 ± 0.004 | 7 | 0.216 ± 0.032 | 0.140 ± 0.013 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.460 ± 0.051 | 0.451 ± 0.021 | 0.667 ± 0.102 | 7 | 1.794 ± 0.104 | 0.354 ± 0.029 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `1024x64` | 0.052 ± 0.004 | 0.051 ± 0.004 | 0.052 ± 0.001 | 1 | 0.085 ± 0.003 | 0.097 ± 0.009 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `4096x256` | 1.264 ± 0.303 | 1.028 ± 0.712 | 0.962 ± 0.293 | 1 | 1.190 ± 0.072 | 0.900 ± 0.079 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.074 ± 0.006 | 0.070 ± 0.008 | 0.086 ± 0.067 | 1 | 0.076 ± 0.002 | 0.177 ± 0.021 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.499 ± 0.032 | 0.478 ± 0.017 | 0.659 ± 0.233 | 1 | 0.947 ± 0.040 | 0.915 ± 0.045 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `1024x64` | 0.063 ± 0.010 | 0.061 ± 0.005 | 0.059 ± 0.004 | 1 | 0.101 ± 0.025 | 0.095 ± 0.006 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `4096x256` | 1.061 ± 0.513 | 1.242 ± 0.753 | 1.082 ± 0.171 | 1 | 1.484 ± 0.155 | 1.004 ± 0.149 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.029 ± 0.012 | 0.031 ± 0.008 | 0.034 ± 0.003 | 1 | 0.074 ± 0.001 | 0.198 ± 0.077 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.707 ± 0.277 | 0.496 ± 0.184 | 0.657 ± 0.242 | 1 | 0.912 ± 0.092 | 0.549 ± 0.291 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.072 ± 0.004 | 0.081 ± 0.013 | 0.166 ± 0.065 | 9 | 0.102 ± 0.022 | 0.131 ± 0.021 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 1.190 ± 0.125 | 1.195 ± 0.058 | 1.271 ± 0.041 | 9 | 1.891 ± 0.185 | 1.588 ± 0.636 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.068 ± 0.043 | 0.051 ± 0.007 | 0.131 ± 0.010 | 9 | 0.152 ± 0.010 | 0.148 ± 0.074 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 1.314 ± 0.599 | 1.169 ± 0.478 | 2.529 ± 0.626 | 9 | 1.089 ± 0.070 | 0.887 ± 0.708 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.083 ± 0.025 | 0.094 ± 0.003 | 0.124 ± 0.015 | 9 | 0.185 ± 0.032 | 0.111 ± 0.008 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.195 ± 0.078 | 1.089 ± 0.026 | 1.119 ± 0.025 | 9 | 11.077 ± 0.990 | 1.673 ± 0.162 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.072 ± 0.045 | 0.067 ± 0.049 | 0.088 ± 0.003 | 9 | 0.190 ± 0.040 | 0.208 ± 0.036 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 1.408 ± 0.401 | 1.157 ± 0.105 | 1.745 ± 0.246 | 9 | 5.047 ± 0.422 | 1.602 ± 0.128 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `1024x64` | 0.236 ± 0.032 | 0.251 ± 0.025 | 0.242 ± 0.023 | 1 | 0.310 ± 0.139 | 0.309 ± 0.058 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `4096x256` | 4.002 ± 0.447 | 4.069 ± 0.676 | 4.062 ± 0.926 | 1 | 4.786 ± 0.269 | 4.644 ± 0.252 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.246 ± 0.126 | 0.260 ± 0.023 | 0.262 ± 0.021 | 1 | 0.187 ± 0.021 | 0.182 ± 0.025 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 1.842 ± 0.186 | 2.315 ± 0.283 | 2.957 ± 0.904 | 1 | 2.921 ± 0.323 | 3.351 ± 0.540 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.621 ± 0.093 | 0.637 ± 0.083 | 0.621 ± 0.046 | 43 | 0.120 ± 0.025 | 0.107 ± 0.007 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 8.905 ± 2.155 | 8.976 ± 0.801 | 8.783 ± 1.437 | 49 | 2.434 ± 0.322 | 1.294 ± 0.149 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.616 ± 0.162 | 0.723 ± 0.258 | 0.755 ± 0.069 | 43 | 0.229 ± 0.029 | 0.205 ± 0.013 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 8.704 ± 0.547 | 8.460 ± 0.436 | 8.301 ± 0.409 | 49 | 1.598 ± 0.090 | 0.555 ± 0.022 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.604 ± 0.086 | 0.616 ± 0.087 | 0.525 ± 0.053 | 43 | 0.172 ± 0.024 | 0.114 ± 0.020 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 9.222 ± 0.635 | 9.268 ± 1.086 | 8.638 ± 0.645 | 49 | 3.350 ± 0.275 | 1.325 ± 0.076 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.662 ± 0.040 | 0.683 ± 0.053 | 0.676 ± 0.052 | 43 | 0.299 ± 0.057 | 0.175 ± 0.057 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 7.155 ± 1.503 | 6.601 ± 1.434 | 8.047 ± 2.188 | 49 | 2.317 ± 0.351 | 0.718 ± 0.009 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 1 | `33554432` | 15.194 ± 2.312 | - | unsupported | - | 17.729 ± 1.337 | - | 19.980 ± 1.492 | 19.724 ± 0.551 |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 17.561 ± 1.250 | - | unsupported | - | 23.104 ± 2.179 | - | 16.708 ± 2.691 | 19.442 ± 1.748 |
| cpu/output_reuse | `conj_into` | - | c64 | 1 | `16777216` | 10.398 ± 0.684 | - | unsupported | - | 13.551 ± 1.477 | - | 11.011 ± 1.060 | 10.487 ± 0.293 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 10.137 ± 0.607 | - | unsupported | - | 13.628 ± 1.506 | - | 10.719 ± 1.046 | 9.516 ± 0.342 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 1 | `33554432` | 10.406 ± 1.054 | - | unsupported | - | 15.716 ± 4.169 | - | 10.169 ± 0.413 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 9.573 ± 0.418 | - | unsupported | - | 13.578 ± 0.328 | - | 9.705 ± 0.819 | - |
| cpu/output_reuse | `div_into` | - | f64 | 1 | `33554432` | 17.327 ± 2.284 | - | unsupported | - | 18.882 ± 2.603 | - | 17.174 ± 1.302 | 18.233 ± 0.424 |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 16.835 ± 4.340 | - | unsupported | - | 23.225 ± 2.305 | - | 16.668 ± 1.418 | 17.886 ± 3.067 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 1 | `1024x1024` | 49.594 ± 3.227 | - | unsupported | - | 11.965 ± 1.731 | - | 48.802 ± 1.846 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 28.900 ± 4.702 | - | unsupported | - | 14.665 ± 3.690 | - | 25.765 ± 4.637 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 1 | `1024x1024` | 54.032 ± 1.070 | - | unsupported | - | 12.360 ± 0.671 | - | 51.585 ± 5.558 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 22.191 ± 6.861 | - | unsupported | - | 15.315 ± 1.301 | - | 30.131 ± 6.590 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 1 | `33554432` | 16.953 ± 0.732 | - | unsupported | - | 19.126 ± 1.691 | - | 14.325 ± 2.576 | 16.803 ± 2.298 |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 16.357 ± 1.954 | - | unsupported | - | 22.163 ± 1.551 | - | 19.045 ± 3.292 | 17.506 ± 0.861 |
| cpu/output_reuse | `neg_into` | - | f64 | 1 | `33554432` | 9.867 ± 2.440 | - | unsupported | - | 12.887 ± 5.459 | - | 11.197 ± 0.488 | 13.376 ± 0.184 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 10.370 ± 0.351 | - | unsupported | - | 14.255 ± 1.199 | - | 10.230 ± 0.985 | 10.800 ± 0.567 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `256x256,rhs=16` | 0.574 ± 0.022 | unsupported | unsupported | - | 0.386 ± 0.306 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `768x768,rhs=16` | 10.358 ± 0.549 | unsupported | unsupported | - | 3.446 ± 0.579 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.886 ± 0.366 | unsupported | unsupported | - | 0.282 ± 0.007 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 9.167 ± 1.707 | unsupported | unsupported | - | 2.819 ± 0.121 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 1 | `33554432` | 15.172 ± 1.248 | - | unsupported | - | 18.196 ± 2.296 | - | 18.694 ± 0.821 | 18.655 ± 1.871 |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 17.796 ± 2.831 | - | unsupported | - | 23.300 ± 5.298 | - | 18.015 ± 1.116 | 16.849 ± 2.951 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 1 | `8192x1 -> 8192x4096` | 7.813 ± 0.530 | - | 0.001 ± 0.000 | - | 4.549 ± 0.694 | 6.677 ± 0.476 | 15.509 ± 2.971 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 9.783 ± 1.579 | - | 0.001 ± 0.000 | - | 6.388 ± 0.800 | 4.806 ± 0.169 | 18.328 ± 7.966 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 1 | `33554432` | 9.345 ± 1.158 | - | 12.956 ± 2.905 | - | 7.698 ± 1.593 | 10.937 ± 1.317 | 9.480 ± 3.175 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 10.168 ± 0.569 | - | 10.182 ± 0.726 | - | 11.458 ± 0.457 | 11.474 ± 1.100 | 12.320 ± 4.008 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 1 | `8192 -> 8192x8192` | 13.684 ± 2.373 | - | 12.493 ± 0.797 | - | 10.164 ± 1.119 | 18.027 ± 0.761 | 12.097 ± 8.312 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 12.463 ± 0.987 | - | 9.699 ± 0.398 | - | 13.682 ± 0.268 | 11.046 ± 1.781 | 16.641 ± 3.535 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 1 | `8388608x2x2 -> 8388608x2` | 9.189 ± 2.375 | - | 6.317 ± 0.416 | - | 8.720 ± 0.200 | 10.970 ± 2.232 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 6.408 ± 0.225 | - | 6.889 ± 0.607 | - | 11.960 ± 2.194 | 9.776 ± 1.436 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 1 | `33554432 -> 8192x4096` | 13.048 ± 2.171 | - | 0.001 ± 0.000 | - | 10.178 ± 1.243 | 15.118 ± 2.833 | 12.005 ± 1.964 | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 12.896 ± 1.125 | - | 0.001 ± 0.000 | - | 13.785 ± 0.655 | 10.812 ± 0.597 | 15.540 ± 2.324 | - |
| cpu/structural_shape | `transpose` | - | f64 | 1 | `4096x4096` | 31.434 ± 2.407 | - | 0.001 ± 0.007 | - | 42.476 ± 6.380 | 61.238 ± 11.401 | 231.054 ± 10.703 | 30.021 ± 3.653 |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 18.626 ± 4.272 | - | 0.001 ± 0.000 | - | 65.225 ± 11.905 | 34.100 ± 1.278 | 227.923 ± 38.174 | 20.596 ± 3.231 |
| cpu/structural_shape | `tril` | - | f64 | 1 | `4096x4096` | 8.805 ± 0.602 | - | 8.999 ± 0.369 | - | 7.457 ± 0.105 | 7.164 ± 0.287 | 12.778 ± 4.679 | - |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 5.660 ± 0.553 | - | 5.651 ± 0.373 | - | 7.970 ± 1.035 | 6.854 ± 0.552 | 11.101 ± 1.099 | - |
| cpu/structural_shape | `triu` | - | f64 | 1 | `4096x4096` | 8.686 ± 0.524 | - | 9.253 ± 1.794 | - | 7.347 ± 0.284 | 6.642 ± 0.427 | 12.899 ± 2.988 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 6.365 ± 0.888 | - | 6.223 ± 0.503 | - | 7.300 ± 1.814 | 6.004 ± 0.605 | 15.541 ± 4.587 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 1 | `33554432 -> 8192x4096` | 0.001 ± 0.001 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 4 | `33554432 -> 8192x4096` | 0.001 ± 0.002 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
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
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 3.617500 | 226093.75 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 4.276416 | 267276.00 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 4.235000 | 264687.50 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 7.042542 | 440158.88 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.548791 | 159299.44 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.869375 | 179335.94 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 4.881416 | 305088.50 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 4.078917 | 254932.31 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 4.387709 | 274231.81 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 7.330542 | 458158.88 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.741708 | 171356.75 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.639250 | 164953.12 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 11.760250 | 735015.62 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 11.136458 | 696028.62 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 15.110209 | 944388.06 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 18.236459 | 1139778.69 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 14.782208 | 923888.00 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 14.656500 | 916031.25 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 27.547917 | 1721744.81 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 25.500709 | 1593794.31 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 6.096083 | 381005.19 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 6.575083 | 410942.69 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 6.661791 | 416361.94 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 8.487625 | 530476.56 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 84.700667 | 5293791.69 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 77.919125 | 4869945.31 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 135.553083 | 8472067.69 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 137.785791 | 8611611.94 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 6.201041 | 387565.06 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 4.989833 | 311864.56 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 11.708541 | 731783.81 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 13.166542 | 822908.88 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 65.242042 | 4077627.62 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 59.010875 | 3688179.69 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 128.602334 | 8037645.88 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 111.659375 | 6978710.94 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 24.736542 | 1546033.88 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 23.034417 | 1439651.06 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 575.036458 | 35939778.62 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 524.691458 | 32793216.12 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 23.644709 | 1477794.31 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 26.633042 | 1664565.12 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 344.593875 | 21537117.19 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 375.881750 | 23492609.38 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 22.015583 | 1375973.94 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 21.714459 | 1357153.69 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 503.874000 | 31492125.00 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 588.886167 | 36805385.44 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 20.396416 | 1274776.00 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 19.959125 | 1247445.31 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 462.516334 | 28907270.88 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 380.233375 | 23764585.94 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.201084 | 34391.94 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.859333 | 60302.08 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 13.434042 | 209906.91 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.038708 | 188104.81 |
| erf | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 13.957917 | 218092.45 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 4.240917 | 530114.62 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.484667 | 935583.38 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 25.616916 | 3202114.50 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 27.432500 | 3429062.50 |
| erf | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 26.064625 | 3258078.12 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.551625 | 86744.14 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.607125 | 56361.33 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 13.474875 | 210544.92 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 12.417667 | 194026.05 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 13.377083 | 209016.92 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.562500 | 320312.50 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.994209 | 624276.12 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 16.097042 | 2012130.25 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 16.598416 | 2074802.00 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 11.735416 | 1466927.00 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.993292 | 203020.19 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.558250 | 86847.66 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.444416 | 100694.00 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.726709 | 89479.83 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.539167 | 86549.48 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 22.307334 | 2788416.75 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.777583 | 1597197.88 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.775500 | 1221937.50 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.626000 | 1203250.00 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 11.362333 | 1420291.62 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.309083 | 129829.42 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.798917 | 106233.08 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.754916 | 121170.56 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.290250 | 51410.16 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.597500 | 56210.94 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.252542 | 1281567.75 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.696458 | 962057.25 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.981458 | 872682.25 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 14.001791 | 1750223.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 11.670459 | 1458807.38 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 5.051584 | 78931.00 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 18.282459 | 285663.42 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 18.253042 | 285203.78 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 17.534042 | 273969.41 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 18.094541 | 282727.20 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.446042 | 1180755.25 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 38.354833 | 4794354.12 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 39.489417 | 4936177.12 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 37.029625 | 4628703.12 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 33.802500 | 4225312.50 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.787459 | 74804.05 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 16.848667 | 263260.42 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 9.797708 | 153089.19 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 17.339792 | 270934.25 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 17.519250 | 273738.28 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.274792 | 534349.00 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 25.275875 | 3159484.38 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 22.544750 | 2818093.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 23.196709 | 2899588.62 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 29.176334 | 3647041.75 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 5.362167 | 83783.86 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.001875 | 46904.30 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.572333 | 24567.70 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.679958 | 26249.34 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.675583 | 73055.98 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 6.294792 | 786849.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.880958 | 610119.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.330125 | 416265.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.525209 | 440651.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.936667 | 617083.38 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.645542 | 181961.59 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.410583 | 100165.36 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.860291 | 29067.05 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.833375 | 28646.48 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.009458 | 78272.78 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.203500 | 650437.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.628209 | 453526.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.049334 | 256166.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.417250 | 302156.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 8.936250 | 1117031.25 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 4.240291 | 66254.55 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.591333 | 87364.58 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.492709 | 23323.58 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.713292 | 26770.19 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.502375 | 54724.61 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 6.740417 | 842552.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 16.720834 | 2090104.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.988542 | 498567.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.400250 | 550031.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.802000 | 600250.00 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.278625 | 82478.52 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.161833 | 174403.64 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.527292 | 23863.94 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.562875 | 24419.92 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.985250 | 46644.53 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.015750 | 876968.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 14.682958 | 1835369.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.099792 | 637474.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.008208 | 626026.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 9.546166 | 1193270.75 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.339792 | 130309.25 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.731459 | 89554.05 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.877875 | 91841.80 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.396125 | 84314.45 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 10.067125 | 157298.83 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.810083 | 1601260.38 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 13.892000 | 1736500.00 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.967625 | 1120953.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.435708 | 1179463.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 10.361834 | 1295229.25 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.399916 | 224998.69 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.541875 | 102216.80 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.316375 | 51818.36 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.435833 | 53684.89 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 8.115458 | 126804.03 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.775750 | 1471968.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.172791 | 1021598.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.369916 | 921239.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.315791 | 914473.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 12.990125 | 1623765.62 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.285833 | 98216.14 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.852000 | 107062.50 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.683833 | 88809.89 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.308333 | 82942.70 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 6.024500 | 94132.81 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.879667 | 1859958.38 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 21.607584 | 2700948.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 11.339542 | 1417442.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.241166 | 1155145.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.764167 | 1220520.88 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.785750 | 215402.34 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.941084 | 155329.44 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.104667 | 64135.42 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.128500 | 64507.81 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.689625 | 88900.39 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.906167 | 1488270.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.727792 | 1590974.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.851750 | 981468.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.969583 | 746197.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 13.847625 | 1730953.12 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.806958 | 137608.72 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 10.325375 | 161333.98 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 10.889542 | 170149.09 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 11.477000 | 179328.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.502583 | 2312822.88 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 17.631292 | 2203911.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 16.071333 | 2008916.62 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.045083 | 1630635.38 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 16.472042 | 257375.66 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.253583 | 97712.23 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 8.789292 | 137332.69 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 9.433709 | 147401.70 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.646875 | 2080859.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 12.673250 | 1584156.25 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 12.703333 | 1587916.62 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 18.828333 | 2353541.62 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.374666 | 130854.16 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 11.584333 | 181005.20 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 10.310000 | 161093.75 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 7.358917 | 114983.08 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.356625 | 2169578.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 19.446833 | 2430854.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 21.034917 | 2629364.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.268750 | 1658593.75 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 16.079291 | 251238.92 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.298292 | 98410.81 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.319125 | 98736.33 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 9.174541 | 143352.20 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 17.792417 | 2224052.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 14.285791 | 1785723.88 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 14.158167 | 1769770.88 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 19.783750 | 2472968.75 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 3.842334 | 60036.47 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.524750 | 8199.22 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.760958 | 11889.97 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.751750 | 11746.09 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.056584 | 16509.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 2.476208 | 309526.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.521333 | 65166.63 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.664875 | 83109.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.663333 | 82916.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.740208 | 92526.00 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.497167 | 39018.23 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.762708 | 58792.31 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.983583 | 15368.48 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.979792 | 15309.25 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.134417 | 17725.27 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.283333 | 160416.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.173000 | 146625.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.871292 | 108911.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.475334 | 184416.75 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.388625 | 173578.12 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.852167 | 44565.11 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.495000 | 7734.38 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.872667 | 13635.42 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.916125 | 14314.45 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.896417 | 14006.52 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 2.150083 | 268760.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.150416 | 143802.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.762625 | 95328.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.763500 | 95437.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.771041 | 96380.12 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.372833 | 52700.52 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.107708 | 64182.94 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.990084 | 15470.06 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.988042 | 15438.16 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.930584 | 14540.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.139542 | 142442.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.049416 | 256177.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.543541 | 317942.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.436459 | 179557.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.978000 | 122250.00 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 5.403542 | 84430.34 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.869875 | 29216.80 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.990750 | 15480.47 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.019375 | 15927.73 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.782708 | 43479.81 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 4.690292 | 586286.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 2.879834 | 359979.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.210667 | 276333.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.363542 | 295442.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.535500 | 316937.50 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.161875 | 80654.30 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 8.667375 | 135427.73 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.872708 | 13636.06 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.901709 | 14089.20 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.448250 | 38253.91 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.329542 | 416192.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.102917 | 512864.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.753292 | 219161.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.626500 | 203312.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.001333 | 625166.62 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 4.426042 | 69156.91 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.979625 | 62181.64 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.961667 | 15026.05 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.988625 | 15447.27 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.173834 | 33966.16 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 4.291542 | 536442.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 15.009250 | 1876156.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.888667 | 361083.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.075083 | 384385.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.769209 | 346151.12 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.977667 | 140276.05 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 13.835583 | 216180.98 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.899666 | 14057.28 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.016875 | 15888.67 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.147167 | 33549.48 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.829875 | 353734.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 14.355708 | 1794463.50 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.680250 | 460031.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.611208 | 451401.00 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.334000 | 666750.00 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.202291 | 96910.80 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.425875 | 84779.30 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.359083 | 52485.67 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.248125 | 50751.95 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.314333 | 51786.45 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 7.203916 | 900489.50 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.519875 | 1189984.38 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.114542 | 1264317.75 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.221875 | 1027734.38 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.697125 | 962140.62 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.304167 | 176627.61 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.866417 | 76037.77 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.748458 | 74194.66 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.507375 | 70427.73 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.498666 | 85916.66 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.321250 | 915156.25 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.575458 | 946932.25 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.995333 | 499416.62 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.822417 | 477802.12 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.274750 | 659343.75 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.050000 | 94531.25 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.438750 | 100605.47 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.001916 | 62529.94 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.894417 | 60850.27 |
| silu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.796833 | 59325.52 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 8.028709 | 1003588.62 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.870000 | 1483750.00 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.484709 | 1060588.62 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.932041 | 1241505.12 |
| silu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 8.657875 | 1082234.38 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.676375 | 198068.36 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.752166 | 74252.59 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.886250 | 29472.66 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.008958 | 31389.97 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.176833 | 34013.02 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.392625 | 549078.12 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.297667 | 912208.38 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.655917 | 706989.62 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.966833 | 495854.12 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.256167 | 657020.88 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.369708 | 130776.69 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.530125 | 102033.20 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.628667 | 72322.92 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.154500 | 80539.06 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 10.619000 | 165921.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.707500 | 1588437.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 15.126041 | 1890755.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.522334 | 1190291.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.561917 | 1195239.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 10.166542 | 1270817.75 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.457875 | 147779.30 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.717542 | 151836.59 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.331084 | 67673.19 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.263375 | 50990.23 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 8.405500 | 131335.94 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.094167 | 886770.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.712375 | 1089046.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 10.511542 | 1313942.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.354167 | 1169270.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 20.230292 | 2528786.50 |
| softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.087458 | 110741.53 |
| softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 11.809500 | 184523.44 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.280000 | 82500.00 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.026083 | 94157.55 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 7.952500 | 124257.81 |
| softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.388000 | 1673500.00 |
| softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 88.618208 | 11077276.00 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.563125 | 1195390.62 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.708042 | 1088505.25 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 8.950083 | 1118760.38 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.299917 | 207811.20 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 12.185625 | 190400.39 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.592834 | 71763.03 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.302583 | 67227.86 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.604500 | 87570.31 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 12.817958 | 1602244.75 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 40.376667 | 5047083.38 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 11.261500 | 1407687.50 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.256375 | 1157046.88 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 13.962375 | 1745296.88 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 19.761625 | 308775.39 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 19.834250 | 309910.16 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 15.088417 | 235756.52 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 16.094084 | 251470.06 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 15.485834 | 241966.16 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 37.152208 | 4644026.00 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 38.284667 | 4785583.38 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 32.017917 | 4002239.62 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 32.555250 | 4069406.25 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 32.496084 | 4062010.50 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.667875 | 182310.55 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.976375 | 187130.86 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 15.773125 | 246455.08 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 16.667667 | 260432.30 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 16.784292 | 262254.56 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 26.811542 | 3351442.75 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 23.366375 | 2920796.88 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 14.732750 | 1841593.75 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 18.517042 | 2314630.25 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 23.656625 | 2957078.12 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.831625 | 106744.14 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.662584 | 119727.88 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 39.746041 | 621031.89 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 40.773750 | 637089.84 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 39.720625 | 620634.77 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.353708 | 1294213.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 19.468708 | 2433588.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 71.238000 | 8904750.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 71.806417 | 8975802.12 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 70.263833 | 8782979.12 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.124541 | 205070.95 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 14.649208 | 228893.88 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 39.402458 | 615663.41 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 46.268042 | 722938.16 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 48.322375 | 755037.11 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.442875 | 555359.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.783041 | 1597880.12 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 69.633500 | 8704187.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 67.679583 | 8459947.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 66.408792 | 8301099.00 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.288792 | 113887.38 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.982250 | 171597.66 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 38.639292 | 603738.94 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 39.427833 | 616059.89 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 33.629167 | 525455.73 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.603125 | 1325390.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 26.799333 | 3349916.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 73.776625 | 9222078.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 74.145667 | 9268208.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 69.101375 | 8637671.88 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.177209 | 174643.89 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 19.129000 | 298890.62 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 42.385500 | 662273.44 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 43.739083 | 683423.17 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 43.249375 | 675771.48 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.747584 | 718448.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 18.538333 | 2317291.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 57.242334 | 7155291.75 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 52.806583 | 6600822.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 64.373334 | 8046666.75 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 6.173208 | 385825.50 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 9.176042 | 573502.62 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 55.129333 | 3445583.31 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 165.725750 | 10357859.38 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 4.507666 | 281729.12 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 14.175250 | 885953.12 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 45.109833 | 2819364.56 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 146.669542 | 9166846.38 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.013000 | 812.50 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001250 | 78.12 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.013041 | 815.06 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001333 | 83.31 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000084 | 5.25 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.012584 | 786.50 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.016333 | 1020.81 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000125 | 7.81 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.011917 | 744.81 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.011042 | 690.12 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000125 | 7.81 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.010875 | 679.69 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.002667 | 166.69 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000125 | 7.81 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.010167 | 635.44 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.004333 | 270.81 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000083 | 5.19 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.011958 | 747.38 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001959 | 122.44 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000083 | 5.19 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.010542 | 658.88 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002708 | 169.25 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `jax-cpu` is 55.3x faster than the slowest successful cell (`julia-base`, 80.497 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `pytorch-cpu` is 17.2x faster than the slowest successful cell (`julia-base`, 80.497 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `tenferro-direct` is 24.1x faster than the slowest successful cell (`julia-base`, 80.497 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `tenferro-trace` is 24.7x faster than the slowest successful cell (`julia-base`, 80.497 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `jax-cpu` is 22.0x faster than the slowest successful cell (`julia-base`, 458.220 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `pytorch-cpu` is 34.7x faster than the slowest successful cell (`julia-base`, 458.220 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `tenferro-direct` is 54.3x faster than the slowest successful cell (`julia-base`, 458.220 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `tenferro-trace` is 56.6x faster than the slowest successful cell (`julia-base`, 458.220 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `jax-cpu` is 26.7x faster than the slowest successful cell (`julia-base`, 165.597 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `pytorch-cpu` is 21.0x faster than the slowest successful cell (`julia-base`, 165.597 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `tenferro-direct` is 28.4x faster than the slowest successful cell (`julia-base`, 165.597 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `tenferro-trace` is 29.1x faster than the slowest successful cell (`julia-base`, 165.597 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `jax-cpu` is 62.6x faster than the slowest successful cell (`julia-base`, 162.687 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `pytorch-cpu` is 24.5x faster than the slowest successful cell (`julia-base`, 162.687 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `tenferro-direct` is 33.6x faster than the slowest successful cell (`julia-base`, 162.687 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `tenferro-trace` is 35.0x faster than the slowest successful cell (`julia-base`, 162.687 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `jax-cpu` is 109.2x faster than the slowest successful cell (`julia-base`, 646.205 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `pytorch-cpu` is 68.4x faster than the slowest successful cell (`julia-base`, 646.205 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `tenferro-direct` is 84.4x faster than the slowest successful cell (`julia-base`, 646.205 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `tenferro-trace` is 82.3x faster than the slowest successful cell (`julia-base`, 646.205 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 1280.1x faster than the slowest successful cell (`julia-base`, 1.706 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 1531.7x faster than the slowest successful cell (`pytorch-cpu`, 1.596 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `pytorch-cpu` is 14.2x faster than the slowest successful cell (`jax-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 25.1x faster than the slowest successful cell (`jax-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-trace` is 16.2x faster than the slowest successful cell (`jax-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `pytorch-cpu` is 15.3x faster than the slowest successful cell (`jax-cpu`, 0.070 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 35.8x faster than the slowest successful cell (`jax-cpu`, 0.070 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 22.4x faster than the slowest successful cell (`jax-cpu`, 0.070 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `pytorch-cpu` is 10.6x faster than the slowest successful cell (`jax-cpu`, 0.059 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 23.1x faster than the slowest successful cell (`jax-cpu`, 0.059 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-trace` is 17.4x faster than the slowest successful cell (`jax-cpu`, 0.059 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x2x2`): `jax-cpu` is 19.6x faster than the slowest successful cell (`pytorch-cpu`, 0.131 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 108.8x faster than the slowest successful cell (`pytorch-cpu`, 0.131 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x2x2`): `tenferro-trace` is 64.4x faster than the slowest successful cell (`pytorch-cpu`, 0.131 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x32x32`): `tenferro-direct` is 14.5x faster than the slowest successful cell (`jax-cpu`, 0.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x32x32`): `tenferro-trace` is 13.9x faster than the slowest successful cell (`jax-cpu`, 0.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x4x4`): `jax-cpu` is 11.9x faster than the slowest successful cell (`pytorch-cpu`, 0.080 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x4x4`): `tenferro-direct` is 68.7x faster than the slowest successful cell (`pytorch-cpu`, 0.080 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x4x4`): `tenferro-trace` is 41.8x faster than the slowest successful cell (`pytorch-cpu`, 0.080 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x8x8`): `tenferro-direct` is 20.5x faster than the slowest successful cell (`pytorch-cpu`, 0.023 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x8x8`): `tenferro-trace` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 0.023 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x2x2`): `jax-cpu` is 14.3x faster than the slowest successful cell (`pytorch-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 36.3x faster than the slowest successful cell (`pytorch-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x2x2`): `tenferro-trace` is 48.4x faster than the slowest successful cell (`pytorch-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x4x4`): `jax-cpu` is 12.7x faster than the slowest successful cell (`pytorch-cpu`, 0.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x4x4`): `tenferro-direct` is 72.9x faster than the slowest successful cell (`pytorch-cpu`, 0.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x4x4`): `tenferro-trace` is 16.0x faster than the slowest successful cell (`pytorch-cpu`, 0.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x8x8`): `tenferro-direct` is 23.7x faster than the slowest successful cell (`pytorch-cpu`, 0.046 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x8x8`): `tenferro-trace` is 18.9x faster than the slowest successful cell (`pytorch-cpu`, 0.046 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x2x2`): `jax-cpu` is 15.4x faster than the slowest successful cell (`pytorch-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x2x2`): `tenferro-direct` is 101.4x faster than the slowest successful cell (`pytorch-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x2x2`): `tenferro-trace` is 50.7x faster than the slowest successful cell (`pytorch-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x4x4`): `jax-cpu` is 14.0x faster than the slowest successful cell (`pytorch-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x4x4`): `tenferro-direct` is 31.5x faster than the slowest successful cell (`pytorch-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x4x4`): `tenferro-trace` is 17.2x faster than the slowest successful cell (`pytorch-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x8x8`): `tenferro-direct` is 42.1x faster than the slowest successful cell (`pytorch-cpu`, 0.074 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x8x8`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.074 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x2x2`): `jax-cpu` is 15.9x faster than the slowest successful cell (`pytorch-cpu`, 0.119 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x2x2`): `tenferro-direct` is 34.0x faster than the slowest successful cell (`pytorch-cpu`, 0.119 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x2x2`): `tenferro-trace` is 42.6x faster than the slowest successful cell (`pytorch-cpu`, 0.119 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x4x4`): `tenferro-direct` is 46.0x faster than the slowest successful cell (`pytorch-cpu`, 0.079 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x4x4`): `tenferro-trace` is 29.5x faster than the slowest successful cell (`pytorch-cpu`, 0.079 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=1, shape=`1x2x2`): `tenferro-direct` is 26.5x faster than the slowest successful cell (`jax-cpu`, 0.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=1, shape=`1x2x2`): `tenferro-trace` is 14.5x faster than the slowest successful cell (`jax-cpu`, 0.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (f64, threads=1, shape=`4x2x2`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`jax-cpu`, 0.023 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigvalsh` (f64, threads=1, shape=`1x8x8`): `tenferro-direct` is 12.5x faster than the slowest successful cell (`jax-cpu`, 0.041 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x8x8`): `tenferro-direct` is 20.9x faster than the slowest successful cell (`jax-cpu`, 0.061 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x8x8`): `tenferro-trace` is 16.1x faster than the slowest successful cell (`jax-cpu`, 0.061 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 17.0x faster than the slowest successful cell (`jax-cpu`, 0.057 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 13.5x faster than the slowest successful cell (`jax-cpu`, 0.057 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x4x4`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x2x2`): `jax-cpu` is 12.2x faster than the slowest successful cell (`pytorch-cpu`, 0.114 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 22.7x faster than the slowest successful cell (`pytorch-cpu`, 0.114 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x2x2`): `tenferro-trace` is 38.9x faster than the slowest successful cell (`pytorch-cpu`, 0.114 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x4x4`): `tenferro-direct` is 13.2x faster than the slowest successful cell (`pytorch-cpu`, 0.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x4x4`): `tenferro-trace` is 22.6x faster than the slowest successful cell (`pytorch-cpu`, 0.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x64x24`): `tenferro-trace` is 12.6x faster than the slowest successful cell (`jax-cpu`, 0.142 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x8x8`): `tenferro-direct` is 17.1x faster than the slowest successful cell (`pytorch-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x8x8`): `tenferro-trace` is 32.5x faster than the slowest successful cell (`pytorch-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 44.4x faster than the slowest successful cell (`pytorch-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x2x2`): `tenferro-trace` is 31.4x faster than the slowest successful cell (`pytorch-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x4x4`): `tenferro-direct` is 18.1x faster than the slowest successful cell (`pytorch-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x4x4`): `tenferro-trace` is 16.0x faster than the slowest successful cell (`pytorch-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x8x8`): `tenferro-direct` is 34.5x faster than the slowest successful cell (`jax-cpu`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x2x2`): `tenferro-direct` is 18.0x faster than the slowest successful cell (`pytorch-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x2x2`): `tenferro-trace` is 31.9x faster than the slowest successful cell (`pytorch-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x4x4`): `jax-cpu` is 12.3x faster than the slowest successful cell (`pytorch-cpu`, 0.130 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x4x4`): `tenferro-direct` is 19.7x faster than the slowest successful cell (`pytorch-cpu`, 0.130 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x4x4`): `tenferro-trace` is 37.2x faster than the slowest successful cell (`pytorch-cpu`, 0.130 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x8x8`): `tenferro-direct` is 26.6x faster than the slowest successful cell (`pytorch-cpu`, 0.118 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x8x8`): `tenferro-trace` is 27.2x faster than the slowest successful cell (`pytorch-cpu`, 0.118 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x2x2`): `tenferro-direct` is 18.4x faster than the slowest successful cell (`pytorch-cpu`, 0.119 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x2x2`): `tenferro-trace` is 35.8x faster than the slowest successful cell (`pytorch-cpu`, 0.119 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x4x4`): `tenferro-direct` is 21.1x faster than the slowest successful cell (`pytorch-cpu`, 0.176 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x4x4`): `tenferro-trace` is 44.1x faster than the slowest successful cell (`pytorch-cpu`, 0.176 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x8x8`): `tenferro-direct` is 25.5x faster than the slowest successful cell (`pytorch-cpu`, 0.131 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x8x8`): `tenferro-trace` is 21.2x faster than the slowest successful cell (`pytorch-cpu`, 0.131 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=1, shape=`3x4x4`): `tenferro-direct` is 14.4x faster than the slowest successful cell (`jax-cpu`, 0.039 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=1, shape=`3x4x4`): `tenferro-trace` is 10.0x faster than the slowest successful cell (`jax-cpu`, 0.039 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=1, shape=`4x2x2`): `tenferro-direct` is 18.5x faster than the slowest successful cell (`jax-cpu`, 0.040 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=1, shape=`4x2x2`): `tenferro-trace` is 11.3x faster than the slowest successful cell (`jax-cpu`, 0.040 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x2x2`): `tenferro-trace` is 14.0x faster than the slowest successful cell (`pytorch-cpu`, 0.035 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x4x4`): `tenferro-direct` is 22.6x faster than the slowest successful cell (`pytorch-cpu`, 0.038 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x4x4`): `tenferro-trace` is 13.7x faster than the slowest successful cell (`pytorch-cpu`, 0.038 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x8x8`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`pytorch-cpu`, 0.046 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x4x4`): `tenferro-direct` is 14.0x faster than the slowest successful cell (`pytorch-cpu`, 0.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x4x4`): `tenferro-trace` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x8x8`): `tenferro-trace` is 12.5x faster than the slowest successful cell (`pytorch-cpu`, 0.073 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`4x2x2`): `tenferro-direct` is 35.5x faster than the slowest successful cell (`pytorch-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`4x2x2`): `tenferro-trace` is 24.0x faster than the slowest successful cell (`pytorch-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`4x4x4`): `tenferro-direct` is 15.4x faster than the slowest successful cell (`pytorch-cpu`, 0.041 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`4x4x4`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 0.041 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`4x8x8`): `tenferro-direct` is 13.8x faster than the slowest successful cell (`pytorch-cpu`, 0.079 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`4x8x8`): `tenferro-trace` is 13.8x faster than the slowest successful cell (`pytorch-cpu`, 0.079 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x4x4`): `tenferro-direct` is 15.6x faster than the slowest successful cell (`pytorch-cpu`, 0.062 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x4x4`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`pytorch-cpu`, 0.062 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=1, shape=`1x2x2,rhs=1`): `tenferro-direct` is 14.8x faster than the slowest successful cell (`tenferro-trace`, 0.020 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=1, shape=`1x4x4,rhs=1`): `tenferro-direct` is 20.6x faster than the slowest successful cell (`jax-cpu`, 0.033 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=1, shape=`1x8x8,rhs=1`): `tenferro-direct` is 14.8x faster than the slowest successful cell (`jax-cpu`, 0.032 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`8x2x2,rhs=1`): `tenferro-direct` is 28.4x faster than the slowest successful cell (`pytorch-cpu`, 0.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`8x2x2,rhs=1`): `tenferro-trace` is 19.7x faster than the slowest successful cell (`pytorch-cpu`, 0.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`8x4x4,rhs=1`): `tenferro-direct` is 29.0x faster than the slowest successful cell (`pytorch-cpu`, 0.078 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`8x4x4,rhs=1`): `tenferro-trace` is 18.6x faster than the slowest successful cell (`pytorch-cpu`, 0.078 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`8x8x8,rhs=1`): `tenferro-direct` is 22.2x faster than the slowest successful cell (`pytorch-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`8x8x8,rhs=1`): `tenferro-trace` is 13.7x faster than the slowest successful cell (`pytorch-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svdvals` (f64, threads=4, shape=`1x4x4`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`jax-cpu`, 0.033 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svdvals` (f64, threads=4, shape=`8x2x2`): `tenferro-direct` is 15.1x faster than the slowest successful cell (`jax-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `jax-cpu` is 26.3x faster than the slowest successful cell (`julia-base`, 356.856 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `pytorch-cpu` is 14.8x faster than the slowest successful cell (`julia-base`, 356.856 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `tenferro-direct` is 16.7x faster than the slowest successful cell (`julia-base`, 356.856 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `tenferro-trace` is 15.8x faster than the slowest successful cell (`julia-base`, 356.856 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `jax-cpu` is 22.8x faster than the slowest successful cell (`julia-base`, 222.601 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `pytorch-cpu` is 25.9x faster than the slowest successful cell (`julia-base`, 222.601 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `tenferro-direct` is 13.1x faster than the slowest successful cell (`julia-base`, 222.601 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `tenferro-trace` is 17.9x faster than the slowest successful cell (`julia-base`, 222.601 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `jax-cpu` is 40.5x faster than the slowest successful cell (`julia-base`, 379.693 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `pytorch-cpu` is 32.6x faster than the slowest successful cell (`julia-base`, 379.693 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `tenferro-direct` is 55.6x faster than the slowest successful cell (`julia-base`, 379.693 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `tenferro-trace` is 54.2x faster than the slowest successful cell (`julia-base`, 379.693 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `jax-cpu` is 25.9x faster than the slowest successful cell (`julia-base`, 259.648 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `pytorch-cpu` is 24.3x faster than the slowest successful cell (`julia-base`, 259.648 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `tenferro-direct` is 29.6x faster than the slowest successful cell (`julia-base`, 259.648 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `tenferro-trace` is 28.9x faster than the slowest successful cell (`julia-base`, 259.648 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `jax-cpu` is 24.9x faster than the slowest successful cell (`julia-base`, 624.858 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `pytorch-cpu` is 23.7x faster than the slowest successful cell (`julia-base`, 624.858 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `tenferro-direct` is 42.9x faster than the slowest successful cell (`julia-base`, 624.858 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `tenferro-trace` is 40.4x faster than the slowest successful cell (`julia-base`, 624.858 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `jax-cpu` is 26.0x faster than the slowest successful cell (`julia-base`, 396.573 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `pytorch-cpu` is 29.8x faster than the slowest successful cell (`julia-base`, 396.573 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `tenferro-direct` is 19.3x faster than the slowest successful cell (`julia-base`, 396.573 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `tenferro-trace` is 19.4x faster than the slowest successful cell (`julia-base`, 396.573 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `pytorch-cpu` is 24.6x faster than the slowest successful cell (`julia-base`, 164.107 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`julia-base`, 164.107 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lu` (f64, threads=4, shape=`1024x1024`): `jax-cpu` is 19.8x faster than the slowest successful cell (`julia-base`, 246.653 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lu` (f64, threads=4, shape=`1024x1024`): `pytorch-cpu` is 12.2x faster than the slowest successful cell (`julia-base`, 246.653 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lu` (f64, threads=4, shape=`1024x1024`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`julia-base`, 246.653 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lu` (f64, threads=4, shape=`1024x1024`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`julia-base`, 246.653 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`julia-base`, 8.645 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `jax-cpu` is 85.3x faster than the slowest successful cell (`julia-base`, 943.738 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `pytorch-cpu` is 53.9x faster than the slowest successful cell (`julia-base`, 943.738 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `tenferro-direct` is 57.7x faster than the slowest successful cell (`julia-base`, 943.738 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `tenferro-trace` is 58.4x faster than the slowest successful cell (`julia-base`, 943.738 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `jax-cpu` is 82.3x faster than the slowest successful cell (`julia-base`, 969.061 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `pytorch-cpu` is 59.3x faster than the slowest successful cell (`julia-base`, 969.061 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `tenferro-direct` is 50.9x faster than the slowest successful cell (`julia-base`, 969.061 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `tenferro-trace` is 50.0x faster than the slowest successful cell (`julia-base`, 969.061 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `jax-cpu` is 20.2x faster than the slowest successful cell (`julia-base`, 236.423 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `pytorch-cpu` is 26.5x faster than the slowest successful cell (`julia-base`, 236.423 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `tenferro-direct` is 13.9x faster than the slowest successful cell (`julia-base`, 236.423 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `tenferro-trace` is 17.7x faster than the slowest successful cell (`julia-base`, 236.423 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `jax-cpu` is 46.0x faster than the slowest successful cell (`julia-base`, 1748.963 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `pytorch-cpu` is 30.3x faster than the slowest successful cell (`julia-base`, 1748.963 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `tenferro-eager` is 28.7x faster than the slowest successful cell (`julia-base`, 1748.963 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `tenferro-trace` is 32.3x faster than the slowest successful cell (`julia-base`, 1748.963 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`1024x64`): `tenferro-direct` is 15.4x faster than the slowest successful cell (`pytorch-cpu`, 0.216 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`1024x64`): `tenferro-eager` is 13.6x faster than the slowest successful cell (`pytorch-cpu`, 0.216 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_strided_axis` (f32, threads=1, shape=`4096x256`): `tenferro-eager` is 10.2x faster than the slowest successful cell (`pytorch-cpu`, 11.077 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis_contiguous_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 15.7x faster than the slowest successful cell (`tenferro-direct`, 8.704 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis_strided_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 11.2x faster than the slowest successful cell (`tenferro-trace`, 8.047 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 16188.6x faster than the slowest successful cell (`julia-base`, 15.509 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 17606.0x faster than the slowest successful cell (`julia-base`, 18.328 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 15118.5x faster than the slowest successful cell (`jax-cpu`, 15.118 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 15540.2x faster than the slowest successful cell (`julia-base`, 15.540 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 191112.0x faster than the slowest successful cell (`julia-base`, 231.054 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `strided-jl` is 11.1x faster than the slowest successful cell (`julia-base`, 227.923 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-direct` is 12.2x faster than the slowest successful cell (`julia-base`, 227.923 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 182338.7x faster than the slowest successful cell (`julia-base`, 227.923 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 204.2x faster than the slowest successful cell (`tenferro-direct`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 93.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 85.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 79.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 149.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 131.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 12579.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 125.8x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 16093.1 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 40.2x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 280204.0 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2802.0x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 257863.1 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 644.7x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 268435.5 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2684.4x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 268435.5 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 671.1x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 111015.5 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1110.2x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 107374.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 268.4x faster than the bound.
