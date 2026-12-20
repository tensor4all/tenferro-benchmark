# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261220_184832/run.yaml`
- Timestamp: `2026-12-20T18:48:32.300324+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261220_184832`.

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

- CSV: `data/results/amd-cpu/cpu/public_api/20261220_184832/cpu_public_api_t1_20261220_184832.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261220_184832/cpu_public_api_t4_20261220_184832.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 1 | `448x448` | 2.917 ± 0.009 | - | 2.898 ± 0.022 | - | 3.704 ± 0.032 | 3.532 ± 0.147 | 3.646 ± 0.813 | - |
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 1.848 ± 0.012 | - | 1.864 ± 0.014 | - | 1.973 ± 0.192 | 2.568 ± 0.469 | 2.677 ± 0.137 | - |
| cpu/complex | `conj` | - | c64 | 1 | `16777216` | 106.366 ± 4.900 | - | 106.718 ± 4.710 | - | 99.157 ± 5.746 | 103.265 ± 2.662 | 115.346 ± 12.167 | 121.921 ± 8.429 |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 37.749 ± 1.587 | - | 35.472 ± 1.697 | - | 36.598 ± 2.595 | 50.382 ± 0.601 | 116.194 ± 2.926 | 53.414 ± 10.952 |
| cpu/complex | `div` | - | c64 | 1 | `8388608` | 92.897 ± 3.080 | - | 104.153 ± 4.617 | - | 84.044 ± 1.459 | 79.641 ± 4.821 | 118.382 ± 1.648 | 125.283 ± 3.443 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 33.687 ± 0.877 | - | 33.215 ± 0.370 | - | 26.372 ± 0.209 | 40.145 ± 0.528 | 103.372 ± 2.081 | 46.944 ± 0.901 |
| cpu/complex | `dot_general` | - | c64 | 1 | `640x640` | 37.343 ± 0.099 | - | 37.297 ± 0.186 | - | 39.861 ± 0.255 | 57.253 ± 0.105 | 42.840 ± 0.117 | - |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 19.704 ± 0.101 | - | 19.662 ± 0.070 | - | 25.162 ± 1.022 | 25.687 ± 0.376 | 21.082 ± 0.152 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 1 | `640x640` | 37.488 ± 0.193 | - | unsupported | - | 40.588 ± 0.152 | 57.659 ± 0.225 | 43.465 ± 4.224 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 19.915 ± 0.339 | - | unsupported | - | 25.477 ± 0.095 | 26.148 ± 2.796 | 24.088 ± 3.496 | - |
| cpu/complex | `eig` | - | c64 | 1 | `112x112` | 6.035 ± 0.057 | - | 5.964 ± 0.027 | - | 9.482 ± 0.021 | 9.645 ± 0.021 | 9.761 ± 0.227 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 8.093 ± 0.022 | - | 8.108 ± 0.051 | - | 11.629 ± 0.104 | 14.719 ± 0.180 | 14.770 ± 0.020 | - |
| cpu/complex | `exp` | - | c64 | 1 | `4194304` | 60.297 ± 6.681 | - | 60.120 ± 0.175 | - | 93.478 ± 1.970 | 84.528 ± 1.021 | 66.198 ± 12.117 | 62.763 ± 1.498 |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 25.784 ± 0.121 | - | 25.422 ± 2.302 | - | 37.144 ± 0.197 | 41.851 ± 0.617 | 63.410 ± 4.065 | 29.400 ± 1.393 |
| cpu/complex | `log` | - | c64 | 1 | `4194304` | 87.652 ± 0.143 | - | 87.682 ± 0.394 | - | 122.936 ± 2.096 | 139.027 ± 1.481 | 113.565 ± 0.898 | 120.370 ± 10.556 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 38.937 ± 0.307 | - | 40.015 ± 0.106 | - | 52.090 ± 0.421 | 59.238 ± 1.026 | 112.901 ± 0.555 | 49.465 ± 9.487 |
| cpu/complex | `mul` | - | c64 | 1 | `8388608` | 61.330 ± 1.741 | - | 61.001 ± 3.450 | - | 60.439 ± 1.552 | 66.413 ± 0.848 | 66.269 ± 0.760 | 71.846 ± 3.247 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 20.598 ± 0.677 | - | 20.392 ± 0.355 | - | 21.953 ± 0.860 | 32.787 ± 4.125 | 65.691 ± 0.257 | 28.880 ± 0.797 |
| cpu/complex | `norm_fro` | - | c64 | 1 | `2048x1536` | 1.237 ± 0.035 | - | 15.408 ± 0.059 | - | 18.182 ± 0.055 | 15.868 ± 0.350 | 3.461 ± 0.009 | - |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.610 ± 0.043 | - | 8.190 ± 0.133 | - | 9.455 ± 0.012 | 2.828 ± 0.351 | 3.461 ± 0.029 | - |
| cpu/complex | `qr` | - | c64 | 1 | `256x256` | 5.909 ± 0.007 | - | 5.903 ± 0.030 | - | 7.666 ± 0.033 | 6.621 ± 0.020 | 9.287 ± 0.819 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 3.583 ± 0.020 | - | 3.615 ± 0.038 | - | 4.966 ± 0.035 | 6.353 ± 0.075 | 6.297 ± 0.147 | - |
| cpu/complex | `solve` | - | c64 | 1 | `384x384,rhs=8` | 3.617 ± 0.020 | - | 3.569 ± 0.018 | - | 4.778 ± 0.031 | 4.540 ± 0.024 | 4.222 ± 0.045 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 2.451 ± 0.007 | - | 2.478 ± 0.027 | - | 2.908 ± 0.041 | 3.320 ± 0.034 | 2.995 ± 0.020 | - |
| cpu/complex | `svd` | - | c64 | 1 | `160x160` | 4.797 ± 0.027 | - | 4.779 ± 0.022 | - | 6.233 ± 0.022 | 4.425 ± 0.036 | 4.469 ± 0.103 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 4.796 ± 0.026 | - | 4.802 ± 0.031 | - | 5.059 ± 0.025 | 5.314 ± 0.019 | 5.599 ± 0.117 | - |
| cpu/complex | `tensordot` | - | c64 | 1 | `640x640` | 37.492 ± 0.360 | - | 37.381 ± 0.260 | - | 39.935 ± 0.219 | 57.298 ± 0.265 | 40.963 ± 0.071 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 19.631 ± 0.170 | - | 19.681 ± 0.172 | - | 25.314 ± 1.124 | 25.563 ± 0.321 | 20.384 ± 0.033 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 1 | `1024x1024` | 38.846 ± 0.103 | - | unsupported | - | 43.663 ± 0.323 | 45.122 ± 0.513 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 19.332 ± 0.734 | - | unsupported | - | 21.901 ± 0.245 | 26.490 ± 0.586 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 1 | `33554432` | 105.691 ± 15.519 | - | 104.672 ± 4.748 | - | 100.955 ± 5.957 | 99.654 ± 0.633 | 118.625 ± 25.436 | 155.199 ± 7.712 |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 37.018 ± 4.671 | - | 36.867 ± 1.275 | - | 35.056 ± 0.780 | 55.960 ± 2.170 | 117.803 ± 4.694 | 67.503 ± 7.568 |
| cpu/elementwise_reduction | `add` | - | f64 | 1 | `33554432` | 117.091 ± 5.426 | - | 117.018 ± 5.715 | - | 114.727 ± 3.493 | 112.185 ± 6.149 | 131.030 ± 10.734 | 175.456 ± 7.035 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 40.279 ± 0.361 | - | 39.616 ± 0.164 | - | 42.072 ± 2.064 | 61.768 ± 3.291 | 139.086 ± 24.444 | 72.544 ± 2.748 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 1 | `4194304` | 13.664 ± 0.335 | - | 35.738 ± 0.222 | - | 55.479 ± 0.974 | 42.403 ± 0.254 | 61.617 ± 6.888 | 67.245 ± 8.116 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 7.721 ± 0.164 | - | 15.091 ± 0.067 | - | 24.827 ± 0.595 | 22.167 ± 1.815 | 68.114 ± 7.997 | 27.478 ± 7.325 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 1 | `8388608` | 7.367 ± 0.263 | - | 8.191 ± 0.185 | - | 30.412 ± 1.375 | 32.567 ± 0.368 | 32.051 ± 7.440 | 44.147 ± 6.143 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 6.446 ± 0.395 | - | 6.270 ± 0.164 | - | 10.747 ± 0.260 | 18.719 ± 0.817 | 33.857 ± 7.717 | 16.217 ± 16.242 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 1 | `33554432` | 16.690 ± 0.306 | - | 16.645 ± 0.098 | - | 41.812 ± 0.958 | 39.942 ± 0.853 | 18.501 ± 0.542 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 14.996 ± 0.399 | - | 15.269 ± 0.645 | - | 16.781 ± 0.434 | 21.662 ± 0.311 | 18.569 ± 0.463 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 1 | `8388608` | 13.408 ± 0.020 | - | 13.614 ± 0.021 | - | 50.317 ± 1.045 | 91.321 ± 0.419 | 57.471 ± 9.315 | 56.575 ± 7.164 |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 5.899 ± 0.008 | - | 6.040 ± 0.026 | - | 18.762 ± 0.765 | 46.592 ± 0.291 | 52.019 ± 14.215 | 25.310 ± 12.978 |
| cpu/elementwise_reduction | `div` | - | f64 | 1 | `33554432` | 117.536 ± 1.157 | - | 116.985 ± 6.509 | - | 109.381 ± 1.678 | 116.607 ± 4.305 | 128.171 ± 0.785 | 171.054 ± 1.272 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 41.605 ± 1.263 | - | 43.798 ± 5.252 | - | 39.332 ± 1.183 | 61.647 ± 3.466 | 132.255 ± 24.773 | 72.645 ± 4.378 |
| cpu/elementwise_reduction | `exp` | - | f64 | 1 | `8388608` | 7.959 ± 0.025 | - | 8.060 ± 0.052 | - | 37.719 ± 0.530 | 32.026 ± 0.434 | 56.913 ± 12.019 | 53.112 ± 9.934 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 3.842 ± 0.014 | - | 3.936 ± 0.096 | - | 14.438 ± 0.629 | 16.136 ± 0.431 | 49.157 ± 12.955 | 32.000 ± 17.569 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 1 | `4194304` | 10.944 ± 0.024 | - | 10.839 ± 0.012 | - | 21.350 ± 0.710 | 19.485 ± 0.847 | 29.834 ± 7.009 | 31.571 ± 9.536 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 4.635 ± 0.063 | - | 4.635 ± 0.015 | - | 7.848 ± 0.184 | 10.434 ± 0.730 | 29.910 ± 7.925 | 12.542 ± 8.195 |
| cpu/elementwise_reduction | `log` | - | f64 | 1 | `8388608` | 13.774 ± 0.033 | - | 13.984 ± 0.036 | - | 41.720 ± 0.447 | 53.432 ± 0.735 | 60.884 ± 10.397 | 67.375 ± 10.207 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 6.917 ± 0.111 | - | 6.902 ± 0.028 | - | 29.782 ± 2.632 | 27.856 ± 0.267 | 61.039 ± 14.599 | 27.445 ± 19.431 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 1 | `4194304` | 7.015 ± 0.029 | - | 6.956 ± 0.026 | - | 18.766 ± 0.619 | 31.200 ± 0.084 | 35.627 ± 7.776 | 36.638 ± 9.616 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 3.400 ± 0.032 | - | 3.396 ± 0.030 | - | 7.130 ± 0.424 | 15.319 ± 0.135 | 35.442 ± 9.123 | 15.736 ± 7.986 |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 1 | `1024x64` | 0.218 ± 0.030 | 0.231 ± 0.027 | unsupported | - | unsupported | 0.392 ± 0.007 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.114 ± 0.001 | 0.117 ± 0.004 | unsupported | - | unsupported | 0.264 ± 0.013 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 1 | `1024x64` | 0.192 ± 0.002 | 0.194 ± 0.002 | unsupported | - | unsupported | 0.431 ± 0.009 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.109 ± 0.001 | 0.110 ± 0.002 | unsupported | - | unsupported | 0.272 ± 0.010 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 1 | `33554432` | 119.709 ± 6.203 | - | 119.826 ± 6.551 | - | 115.570 ± 1.045 | 116.056 ± 0.292 | 134.084 ± 15.482 | 177.463 ± 3.583 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 41.176 ± 0.881 | - | 40.071 ± 0.143 | - | 38.953 ± 2.607 | 64.106 ± 8.509 | 134.288 ± 8.477 | 72.619 ± 1.162 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 1 | `33554432` | 117.138 ± 4.865 | - | 120.944 ± 8.447 | - | 115.166 ± 0.984 | 115.118 ± 0.775 | 131.281 ± 0.951 | 177.619 ± 6.980 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 41.498 ± 0.657 | - | 40.418 ± 0.844 | - | 39.090 ± 2.380 | 63.750 ± 1.688 | 134.707 ± 31.984 | 72.426 ± 0.309 |
| cpu/elementwise_reduction | `mul` | - | f64 | 1 | `33554432` | 112.655 ± 4.446 | - | 116.446 ± 6.585 | - | 109.718 ± 0.534 | 113.600 ± 1.879 | 132.304 ± 14.261 | 175.717 ± 12.024 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 42.085 ± 0.203 | - | 41.123 ± 0.193 | - | 40.820 ± 2.265 | 61.526 ± 4.012 | 131.553 ± 2.845 | 73.208 ± 1.317 |
| cpu/elementwise_reduction | `neg` | - | f64 | 1 | `33554432` | 99.043 ± 7.139 | - | 105.275 ± 5.543 | - | 100.893 ± 3.678 | 99.645 ± 1.296 | 117.738 ± 5.066 | 151.769 ± 0.532 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 35.782 ± 0.198 | - | 35.807 ± 0.402 | - | 34.816 ± 0.142 | 57.747 ± 4.838 | 116.144 ± 10.419 | 67.693 ± 5.822 |
| cpu/elementwise_reduction | `pow` | - | f64 | 1 | `4194304` | 44.134 ± 0.157 | - | 43.724 ± 0.229 | - | 34.126 ± 0.711 | 58.261 ± 0.336 | 108.166 ± 0.203 | 95.902 ± 14.370 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 20.233 ± 0.050 | - | 20.162 ± 0.989 | - | 12.395 ± 0.171 | 29.060 ± 0.210 | 107.685 ± 8.279 | 36.765 ± 12.630 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 1 | `8192x4096` | 11.222 ± 0.022 | - | 11.329 ± 0.285 | - | 7.380 ± 0.162 | 37.589 ± 0.082 | 7.785 ± 0.244 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 6.835 ± 0.321 | - | 6.999 ± 0.203 | - | 7.600 ± 0.244 | 18.916 ± 0.036 | 7.617 ± 0.060 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.459 ± 0.010 | - | 1.483 ± 0.010 | - | 0.690 ± 0.024 | 3.381 ± 0.012 | 0.929 ± 0.021 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.698 ± 0.013 | - | 0.712 ± 0.052 | - | 0.530 ± 0.283 | 2.549 ± 0.022 | 0.893 ± 0.012 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.623 ± 0.043 | - | 1.620 ± 0.152 | - | 2.503 ± 0.015 | 2.038 ± 0.028 | 1.224 ± 0.243 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.906 ± 0.037 | - | 1.039 ± 0.085 | - | 1.106 ± 0.012 | 1.385 ± 0.024 | 0.949 ± 0.209 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 1 | `8192x4096` | 11.093 ± 0.065 | - | 11.115 ± 0.064 | - | 7.390 ± 0.053 | 37.625 ± 0.116 | 7.713 ± 0.098 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 6.763 ± 0.133 | - | 6.805 ± 0.310 | - | 7.371 ± 1.245 | 18.904 ± 0.037 | 7.647 ± 0.041 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.441 ± 0.021 | - | 1.439 ± 0.011 | - | 0.679 ± 0.037 | 3.374 ± 0.012 | 0.935 ± 0.017 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.695 ± 0.020 | - | 0.698 ± 0.015 | - | 0.368 ± 0.032 | 2.552 ± 0.018 | 0.908 ± 0.047 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.332 ± 0.139 | - | 1.453 ± 0.283 | - | 2.459 ± 0.013 | 2.023 ± 0.015 | 0.995 ± 0.115 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.850 ± 0.067 | - | 0.913 ± 0.179 | - | 1.079 ± 0.034 | 1.497 ± 0.065 | 0.927 ± 0.112 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 1 | `8192x4096` | 7.255 ± 0.179 | - | 7.221 ± 0.208 | - | 7.205 ± 0.188 | 27.398 ± 0.051 | 7.284 ± 0.129 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 7.236 ± 0.166 | - | 6.985 ± 0.079 | - | 7.461 ± 0.623 | 14.069 ± 0.026 | 7.205 ± 0.166 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.604 ± 0.029 | - | 0.609 ± 0.063 | - | 0.561 ± 0.026 | 1.033 ± 0.040 | 0.636 ± 0.066 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.277 ± 0.015 | - | 0.325 ± 0.070 | - | 0.286 ± 0.061 | 0.947 ± 0.024 | 0.601 ± 0.049 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.548 ± 0.105 | - | 1.293 ± 0.153 | - | 1.856 ± 0.029 | 1.554 ± 0.030 | 0.960 ± 0.209 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.694 ± 0.064 | - | 0.719 ± 0.113 | - | 0.914 ± 0.056 | 1.518 ± 0.023 | 0.826 ± 0.299 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 1 | `8192x4096` | 7.173 ± 0.062 | - | 7.203 ± 0.052 | - | 7.323 ± 0.260 | 27.420 ± 0.032 | 7.419 ± 0.325 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 7.092 ± 0.070 | - | 7.547 ± 0.290 | - | 7.047 ± 0.149 | 13.826 ± 0.049 | 7.436 ± 0.104 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.565 ± 0.058 | - | 0.587 ± 0.061 | - | 0.559 ± 0.016 | 1.042 ± 0.024 | 0.670 ± 0.071 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.350 ± 0.152 | - | 0.325 ± 0.104 | - | 0.236 ± 0.035 | 0.946 ± 0.017 | 0.627 ± 0.060 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.604 ± 0.021 | 0.598 ± 0.031 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.259 ± 0.016 | 0.267 ± 0.015 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.307 ± 0.128 | 1.264 ± 0.060 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.656 ± 0.014 | 0.663 ± 0.015 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.210 ± 0.074 | - | 1.246 ± 0.279 | - | 1.883 ± 0.057 | 1.538 ± 0.023 | 0.847 ± 0.317 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.758 ± 0.031 | - | 0.692 ± 0.153 | - | 0.928 ± 0.093 | 1.512 ± 0.015 | 0.732 ± 0.039 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 1 | `8388608` | 33.962 ± 0.229 | - | 31.180 ± 0.284 | - | 50.207 ± 0.390 | 56.737 ± 0.611 | 64.297 ± 16.281 | 62.850 ± 6.123 |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 14.682 ± 0.265 | - | 13.321 ± 0.079 | - | 18.023 ± 0.145 | 30.702 ± 4.905 | 55.552 ± 11.957 | 27.148 ± 10.156 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 1 | `33554432` | 111.838 ± 4.098 | - | 113.956 ± 7.141 | - | 118.825 ± 4.033 | 167.315 ± 5.889 | 226.540 ± 3.538 | 228.567 ± 0.798 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 36.736 ± 0.368 | - | 36.143 ± 0.473 | - | 36.942 ± 2.298 | 99.037 ± 2.952 | 228.559 ± 6.680 | 96.398 ± 32.360 |
| cpu/elementwise_reduction | `select` | - | f64 | 1 | `33554432` | 111.999 ± 6.719 | - | 116.915 ± 4.238 | - | 130.948 ± 5.486 | 140.629 ± 2.485 | 134.849 ± 10.834 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 43.248 ± 0.918 | - | 41.183 ± 0.774 | - | 44.147 ± 0.419 | 73.582 ± 5.031 | 135.962 ± 5.226 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 1 | `33554432` | 101.687 ± 7.881 | - | 108.289 ± 2.132 | - | 105.531 ± 4.065 | 108.026 ± 2.017 | 122.116 ± 30.440 | 156.590 ± 4.068 |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 37.643 ± 3.186 | - | 37.066 ± 2.273 | - | 36.793 ± 2.004 | 58.320 ± 4.058 | 116.966 ± 3.733 | 83.405 ± 24.160 |
| cpu/elementwise_reduction | `sin` | - | f64 | 1 | `8388608` | 10.799 ± 0.010 | - | 11.003 ± 0.025 | - | 50.663 ± 1.349 | 91.875 ± 0.547 | 50.455 ± 11.832 | 54.702 ± 6.177 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 4.997 ± 0.009 | - | 5.103 ± 0.007 | - | 19.743 ± 0.359 | 46.653 ± 0.586 | 59.332 ± 9.073 | 33.076 ± 11.449 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 1 | `33554432` | 104.239 ± 3.493 | - | 105.620 ± 8.332 | - | 150.756 ± 5.387 | 113.912 ± 4.023 | 179.640 ± 10.247 | 181.298 ± 11.311 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 36.045 ± 2.751 | - | 35.566 ± 0.876 | - | 55.018 ± 0.736 | 56.263 ± 1.872 | 180.546 ± 5.887 | 78.323 ± 1.855 |
| cpu/elementwise_reduction | `sub` | - | f64 | 1 | `33554432` | 114.569 ± 5.266 | - | 116.865 ± 6.305 | - | 114.868 ± 4.430 | 112.581 ± 1.214 | 130.470 ± 7.690 | 177.643 ± 7.102 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 40.497 ± 0.071 | - | 39.869 ± 0.434 | - | 41.595 ± 1.763 | 61.047 ± 4.826 | 133.043 ± 4.167 | 72.685 ± 1.786 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 1 | `8388608` | 27.063 ± 0.027 | - | 27.280 ± 0.048 | - | 67.897 ± 1.485 | 30.553 ± 1.893 | 59.371 ± 12.203 | 65.652 ± 9.022 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 11.870 ± 0.150 | - | 11.937 ± 0.116 | - | 24.673 ± 0.321 | 15.648 ± 0.759 | 61.047 ± 12.399 | 26.784 ± 16.044 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 1 | `33554432` | 111.786 ± 7.019 | 111.236 ± 7.331 | unsupported | - | 135.765 ± 4.543 | 141.312 ± 1.729 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 41.127 ± 1.259 | 40.682 ± 0.509 | unsupported | - | 44.168 ± 0.282 | 75.326 ± 5.578 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 1 | `1048576+1048576` | 0.667 ± 0.040 | - | 0.689 ± 0.055 | - | 0.627 ± 0.036 | 0.626 ± 0.030 | 7.143 ± 4.608 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.279 ± 0.039 | - | 0.281 ± 0.025 | - | 0.305 ± 0.120 | 0.654 ± 0.061 | 6.521 ± 3.252 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 1 | `4194304 -> 2097152` | 0.633 ± 0.058 | - | 0.625 ± 0.105 | - | 0.591 ± 0.011 | 0.661 ± 0.179 | 7.960 ± 4.996 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.344 ± 0.243 | - | 0.313 ± 0.046 | - | 0.250 ± 0.033 | 0.385 ± 0.162 | 6.551 ± 3.776 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 1 | `2097152` | 1.002 ± 0.036 | - | unsupported | - | 0.903 ± 0.072 | 0.972 ± 0.138 | 7.244 ± 4.580 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.539 ± 0.038 | - | unsupported | - | 0.536 ± 0.190 | 0.749 ± 0.097 | 5.829 ± 3.371 | - |
| cpu/indexing_layout | `gather` | - | f64 | 1 | `262144` | 0.270 ± 0.008 | - | 0.275 ± 0.012 | - | 0.638 ± 0.009 | 0.261 ± 0.022 | 1.043 ± 0.112 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.290 ± 0.013 | - | 0.291 ± 0.013 | - | 0.325 ± 0.017 | 0.155 ± 0.006 | 1.214 ± 0.327 | - |
| cpu/indexing_layout | `pad` | - | f64 | 1 | `2097152` | 0.626 ± 0.051 | - | 0.621 ± 0.054 | - | 0.843 ± 0.050 | 0.859 ± 0.015 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.295 ± 0.034 | - | 0.298 ± 0.103 | - | 0.396 ± 0.051 | 0.489 ± 0.070 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 1 | `2097152` | 0.653 ± 0.065 | - | 0.637 ± 0.032 | - | 0.770 ± 0.064 | 0.702 ± 0.061 | 1.098 ± 11.547 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.283 ± 0.127 | - | 0.256 ± 0.070 | - | 0.287 ± 0.034 | 0.391 ± 0.025 | 7.199 ± 7.909 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 1 | `262144` | 0.616 ± 0.031 | - | 0.646 ± 0.043 | - | 0.313 ± 0.012 | 0.289 ± 0.008 | 1.196 ± 0.086 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 0.852 ± 0.017 | - | 0.858 ± 0.007 | - | 0.381 ± 0.015 | 0.313 ± 0.247 | 1.144 ± 0.006 | - |
| cpu/indexing_layout | `slice` | - | f64 | 1 | `4194304 -> 2096128` | 1.228 ± 0.015 | - | 0.001 ± 0.000 | - | 1.308 ± 0.045 | 1.183 ± 0.193 | 8.957 ± 2.701 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.588 ± 0.048 | - | 0.002 ± 0.000 | - | 0.742 ± 0.212 | 0.828 ± 0.206 | 8.584 ± 4.817 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x2x2` | 0.067 ± 0.000 | - | 0.068 ± 0.001 | - | 0.058 ± 0.001 | 0.065 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x4x4` | 0.113 ± 0.000 | - | 0.116 ± 0.001 | - | 0.080 ± 0.000 | 0.110 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x8x8` | 0.216 ± 0.001 | - | 0.249 ± 0.009 | - | 0.231 ± 0.012 | 0.248 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x128x128` | 0.036 ± 0.000 | - | 0.037 ± 0.000 | - | 0.115 ± 0.004 | 0.091 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.026 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.004 ± 0.002 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x128x128` | 0.284 ± 0.012 | - | 0.304 ± 0.010 | - | 0.868 ± 0.004 | 0.578 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x32x32` | 0.017 ± 0.000 | - | 0.015 ± 0.000 | - | 0.031 ± 0.000 | 0.057 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.027 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.067 ± 0.000 | - | 0.095 ± 0.001 | - | 0.070 ± 0.001 | 0.058 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.115 ± 0.001 | - | 0.151 ± 0.003 | - | 0.100 ± 0.001 | 0.105 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.097 ± 0.000 | - | 0.091 ± 0.005 | - | 0.246 ± 0.011 | 0.292 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.063 ± 0.001 | - | 0.063 ± 0.000 | - | 0.142 ± 0.003 | 0.098 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.155 ± 0.006 | - | 0.161 ± 0.014 | - | 1.114 ± 0.017 | 0.929 ± 0.117 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.017 ± 0.000 | - | 0.019 ± 0.001 | - | 0.046 ± 0.002 | 0.035 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.007 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x2x2` | 0.388 ± 0.013 | - | 0.391 ± 0.010 | - | 0.538 ± 0.011 | 0.644 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x4x4` | 1.616 ± 0.006 | - | 1.637 ± 0.011 | - | 1.702 ± 0.013 | 2.116 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x8x8` | 5.042 ± 0.040 | - | 5.139 ± 0.024 | - | 5.200 ± 0.011 | 7.085 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x128x128` | 1.684 ± 0.002 | - | 1.680 ± 0.010 | - | 2.666 ± 0.014 | 2.122 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x32x32` | 0.073 ± 0.003 | - | 0.079 ± 0.001 | - | 0.094 ± 0.003 | 0.119 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.001 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x8x8` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | - | 0.022 ± 0.002 | 0.047 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.012 ± 0.001 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x8x8` | 0.021 ± 0.000 | - | 0.023 ± 0.000 | - | 0.027 ± 0.001 | 0.055 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x128x128` | 13.512 ± 0.167 | - | 13.596 ± 0.046 | - | 21.244 ± 0.332 | 18.308 ± 0.149 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.006 | - | 0.010 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x32x32` | 0.573 ± 0.022 | - | 0.589 ± 0.013 | - | 0.696 ± 0.006 | 0.756 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x4x4` | 0.014 ± 0.000 | - | 0.016 ± 0.003 | - | 0.019 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x8x8` | 0.041 ± 0.000 | - | 0.043 ± 0.000 | - | 0.047 ± 0.000 | 0.082 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.181 ± 0.000 | - | 0.183 ± 0.002 | - | 0.789 ± 0.262 | 0.695 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.650 ± 0.012 | - | 0.655 ± 0.014 | - | 2.562 ± 0.881 | 2.053 ± 0.155 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 1.888 ± 0.010 | - | 1.901 ± 0.032 | - | 7.394 ± 0.015 | 4.901 ± 0.183 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 1.689 ± 0.011 | - | 1.698 ± 0.058 | - | 1.969 ± 0.044 | 2.994 ± 0.139 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.075 ± 0.004 | - | 0.097 ± 0.001 | - | 0.140 ± 0.002 | 0.198 ± 0.105 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.011 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | - | 0.010 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | 0.024 ± 0.000 | - | 0.021 ± 0.000 | 0.039 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.013 ± 0.000 | - | 0.012 ± 0.002 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.022 ± 0.001 | - | 0.031 ± 0.001 | - | 0.026 ± 0.000 | 0.046 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 5.761 ± 0.032 | - | 5.762 ± 0.033 | - | 15.546 ± 0.413 | 23.969 ± 2.562 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.233 ± 0.008 | - | 0.233 ± 0.013 | - | 1.043 ± 0.004 | 1.995 ± 1.039 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | 0.022 ± 0.000 | - | 0.018 ± 0.000 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.042 ± 0.000 | - | 0.059 ± 0.004 | - | 0.048 ± 0.000 | 0.075 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x2x2` | 0.361 ± 0.007 | - | 0.363 ± 0.009 | - | 0.328 ± 0.011 | 0.291 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x4x4` | 1.435 ± 0.004 | - | 1.435 ± 0.013 | - | 1.524 ± 0.031 | 1.453 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x8x8` | 4.540 ± 0.009 | - | 4.546 ± 0.042 | - | 4.364 ± 0.042 | 5.015 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x128x128` | 1.199 ± 0.011 | - | 1.252 ± 0.021 | - | 1.114 ± 0.027 | 1.191 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x32x32` | 0.068 ± 0.001 | - | 0.068 ± 0.001 | - | 0.065 ± 0.002 | 0.115 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.019 ± 0.001 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x8x8` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.023 ± 0.000 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x128x128` | 9.532 ± 0.069 | - | 9.567 ± 0.038 | - | 8.633 ± 0.026 | 8.858 ± 0.058 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x32x32` | 0.536 ± 0.018 | - | 0.515 ± 0.012 | - | 0.477 ± 0.008 | 0.614 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.017 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x8x8` | 0.037 ± 0.000 | - | 0.038 ± 0.000 | - | 0.040 ± 0.000 | 0.065 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.361 ± 0.016 | - | 0.572 ± 0.010 | - | 0.548 ± 0.012 | 0.301 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 0.575 ± 0.011 | - | 0.577 ± 0.005 | - | 1.455 ± 0.007 | 1.358 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 1.662 ± 0.016 | - | 1.672 ± 0.010 | - | 6.218 ± 0.011 | 2.919 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 1.214 ± 0.013 | - | 1.215 ± 0.305 | - | 1.021 ± 0.017 | 1.326 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.068 ± 0.002 | - | 0.087 ± 0.001 | - | 0.100 ± 0.002 | 0.085 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | - | 0.010 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.006 ± 0.003 | - | 0.011 ± 0.001 | - | 0.014 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.015 ± 0.000 | - | 0.022 ± 0.002 | - | 0.018 ± 0.000 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.012 ± 0.004 | - | 0.012 ± 0.001 | - | 0.016 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.020 ± 0.000 | - | 0.028 ± 0.002 | - | 0.022 ± 0.000 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 3.803 ± 0.039 | - | 3.922 ± 0.034 | - | 8.005 ± 0.488 | 10.652 ± 1.605 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.201 ± 0.001 | - | 0.205 ± 1.314 | - | 0.722 ± 0.011 | 0.355 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.013 ± 0.003 | - | 0.020 ± 0.001 | - | 0.023 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.038 ± 0.000 | - | 0.052 ± 0.004 | - | 0.040 ± 0.001 | 0.056 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x2x2` | 0.312 ± 0.010 | - | 0.311 ± 0.021 | - | 0.169 ± 0.001 | 0.289 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x4x4` | 1.047 ± 0.010 | - | 1.046 ± 0.006 | - | 0.722 ± 0.011 | 1.445 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x8x8` | 2.956 ± 0.007 | - | 2.964 ± 0.011 | - | 2.274 ± 0.009 | 4.979 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x128x128` | 0.502 ± 0.017 | - | 0.489 ± 0.014 | - | 0.442 ± 0.010 | 1.109 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.001 | 0.009 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x32x32` | 0.036 ± 0.001 | - | 0.038 ± 0.001 | - | 0.032 ± 0.001 | 0.092 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.015 ± 0.001 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.016 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x128x128` | 3.976 ± 0.229 | - | 3.882 ± 0.007 | - | 3.480 ± 0.011 | 8.656 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x32x32` | 0.272 ± 0.011 | - | 0.279 ± 0.017 | - | 0.196 ± 0.001 | 0.576 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x8x8` | 0.024 ± 0.000 | - | 0.025 ± 0.000 | - | 0.024 ± 0.000 | 0.062 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.310 ± 0.009 | - | 0.463 ± 0.011 | - | 0.284 ± 0.010 | 0.288 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 0.381 ± 0.009 | - | 0.381 ± 0.020 | - | 0.745 ± 0.041 | 1.338 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 1.013 ± 0.004 | - | 1.015 ± 0.005 | - | 2.760 ± 0.005 | 2.900 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.498 ± 0.011 | - | 0.603 ± 0.011 | - | 0.615 ± 0.106 | 1.310 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.037 ± 0.001 | - | 0.045 ± 0.002 | - | 0.040 ± 0.002 | 0.098 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.011 ± 0.004 | - | 0.014 ± 0.000 | - | 0.013 ± 0.001 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.013 ± 0.004 | - | 0.018 ± 0.000 | - | 0.015 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.362 ± 0.006 | - | 1.366 ± 0.026 | - | 4.528 ± 0.015 | 10.315 ± 0.074 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.100 ± 0.001 | - | 0.103 ± 0.001 | - | 0.245 ± 0.010 | 0.330 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.014 ± 0.005 | - | 0.014 ± 0.000 | - | 0.015 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.025 ± 0.001 | - | 0.033 ± 0.002 | - | 0.024 ± 0.000 | 0.065 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x2x2` | 0.110 ± 0.001 | - | 0.112 ± 0.002 | - | 0.147 ± 0.004 | 0.104 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x4x4` | 0.212 ± 0.005 | - | 0.216 ± 0.005 | - | 0.201 ± 0.003 | 0.160 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x8x8` | 0.609 ± 0.015 | - | 0.612 ± 0.011 | - | 0.416 ± 0.009 | 0.465 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x128x128` | 0.103 ± 0.003 | - | 0.104 ± 0.002 | - | 0.134 ± 0.002 | 0.159 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x32x32` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.015 ± 0.000 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x64x24` | 0.009 ± 0.000 | - | 0.011 ± 0.001 | - | 0.016 ± 0.001 | 0.035 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.002 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x128x128` | 0.777 ± 0.004 | - | 0.802 ± 0.014 | - | 1.018 ± 0.005 | 0.977 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.012 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x32x32` | 0.048 ± 0.002 | - | 0.050 ± 0.000 | - | 0.061 ± 0.002 | 0.079 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x4x4` | 0.004 ± 0.002 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.029 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.031 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.109 ± 0.001 | - | 0.190 ± 0.002 | - | 0.125 ± 0.005 | 0.085 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.211 ± 0.003 | - | 0.342 ± 0.009 | - | 0.165 ± 0.005 | 0.174 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.245 ± 0.011 | - | 0.259 ± 0.011 | - | 0.279 ± 0.013 | 0.506 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.154 ± 0.003 | - | 0.158 ± 0.001 | - | 0.168 ± 0.002 | 0.150 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.015 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.009 ± 0.000 | - | 0.015 ± 0.001 | - | 0.024 ± 0.001 | 0.024 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.015 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.010 ± 0.000 | - | 0.016 ± 0.001 | - | 0.026 ± 0.001 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.015 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.002 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.018 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.001 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.001 | - | 0.016 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.018 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.383 ± 0.011 | - | 0.386 ± 0.019 | - | 0.491 ± 0.007 | 0.729 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.018 ± 0.004 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.034 ± 0.001 | - | 0.036 ± 0.000 | - | 0.052 ± 0.001 | 0.104 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.018 ± 0.000 | 0.012 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | - | 0.020 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x2x2` | 0.213 ± 0.008 | - | 0.216 ± 0.018 | - | 0.170 ± 0.001 | 0.241 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x4x4` | 0.502 ± 0.007 | - | 0.498 ± 0.015 | - | 0.407 ± 0.009 | 0.645 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x8x8` | 1.399 ± 0.013 | - | 1.411 ± 0.019 | - | 1.038 ± 0.003 | 1.697 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x128x128` | 0.290 ± 0.007 | - | 0.287 ± 0.009 | - | 0.452 ± 0.010 | 0.519 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x32x32` | 0.021 ± 0.001 | - | 0.022 ± 0.001 | - | 0.019 ± 0.000 | 0.041 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x64x24` | 0.017 ± 0.000 | - | 0.019 ± 0.001 | - | 0.022 ± 0.001 | 0.040 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.007 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.008 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x128x128` | 2.306 ± 0.027 | - | 2.266 ± 0.030 | - | 3.564 ± 0.061 | 3.783 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x32x32` | 0.142 ± 0.005 | - | 0.143 ± 0.001 | - | 0.128 ± 0.001 | 0.154 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.012 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.217 ± 0.001 | - | 0.310 ± 0.009 | - | 0.247 ± 0.008 | 0.231 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.193 ± 0.002 | - | 0.195 ± 0.011 | - | 0.589 ± 0.008 | 0.638 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.516 ± 0.012 | - | 0.520 ± 0.010 | - | 1.556 ± 0.010 | 0.989 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.287 ± 0.010 | - | 0.378 ± 0.010 | - | 0.423 ± 0.006 | 1.021 ± 0.971 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.022 ± 0.001 | - | 0.030 ± 0.001 | - | 0.032 ± 0.002 | 0.034 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.018 ± 0.000 | - | 0.025 ± 0.002 | - | 0.035 ± 0.000 | 0.044 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 1.070 ± 0.002 | - | 1.078 ± 0.031 | - | 3.207 ± 0.011 | 7.852 ± 0.295 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.068 ± 0.002 | - | 0.070 ± 0.002 | - | 0.213 ± 0.003 | 0.147 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.014 ± 0.000 | - | 0.019 ± 0.001 | - | 0.019 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.146 ± 0.002 | - | 0.119 ± 0.001 | - | 0.075 ± 0.002 | 0.198 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.227 ± 0.012 | - | 0.197 ± 0.005 | - | 0.116 ± 0.002 | 0.268 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.630 ± 0.019 | - | 0.608 ± 0.014 | - | 0.336 ± 0.009 | 0.595 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x128x128,rhs=1` | 0.077 ± 0.014 | - | 0.076 ± 0.003 | - | 0.113 ± 0.001 | 0.135 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x32x32,rhs=1` | 0.007 ± 0.001 | - | 0.009 ± 0.000 | - | 0.019 ± 0.001 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x4x4,rhs=1` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x128x128,rhs=1` | 0.570 ± 0.024 | - | 0.574 ± 0.009 | - | 0.830 ± 0.022 | 0.849 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x32x32,rhs=1` | 0.041 ± 0.000 | - | 0.043 ± 0.000 | - | 0.056 ± 0.001 | 0.078 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x8x8,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.015 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.144 ± 0.002 | - | 0.192 ± 0.007 | - | 0.098 ± 0.000 | 0.199 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.106 ± 0.000 | - | 0.109 ± 0.001 | - | 0.135 ± 0.004 | 0.290 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.250 ± 0.011 | - | 0.250 ± 0.011 | - | 0.317 ± 0.013 | 0.659 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.106 ± 0.002 | - | 0.102 ± 0.002 | - | 0.148 ± 0.007 | 0.147 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.000 | 0.009 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.008 ± 0.001 | - | 0.012 ± 0.000 | - | 0.026 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.001 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.002 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | - | 0.018 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.018 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.275 ± 0.011 | - | 0.297 ± 0.017 | - | 0.443 ± 0.017 | 0.598 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.019 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.029 ± 0.001 | - | 0.032 ± 0.000 | - | 0.048 ± 0.001 | 0.122 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | - | 0.019 ± 0.002 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.007 ± 0.000 | - | 0.012 ± 0.003 | - | 0.021 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x2x2` | 0.901 ± 0.005 | - | 0.911 ± 0.006 | - | 1.186 ± 0.005 | 1.572 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x4x4` | 2.921 ± 0.022 | - | 3.082 ± 0.006 | - | 3.966 ± 0.009 | 4.004 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x8x8` | 9.291 ± 0.029 | - | 9.074 ± 0.019 | - | 12.001 ± 0.030 | 11.689 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x128x128` | 3.127 ± 0.021 | - | 3.135 ± 0.026 | - | 4.627 ± 0.026 | 3.450 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x32x32` | 0.134 ± 0.002 | - | 0.135 ± 0.004 | - | 0.179 ± 0.013 | 0.177 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x64x24` | 0.103 ± 0.001 | - | 0.105 ± 0.002 | - | 0.158 ± 0.005 | 0.166 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x8x8` | 0.011 ± 0.000 | - | 0.013 ± 0.001 | - | 0.020 ± 0.001 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x8x8` | 0.028 ± 0.000 | - | 0.030 ± 0.001 | - | 0.044 ± 0.000 | 0.048 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.022 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x8x8` | 0.037 ± 0.001 | - | 0.038 ± 0.003 | - | 0.056 ± 0.002 | 0.061 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x128x128` | 24.846 ± 0.084 | - | 24.971 ± 0.051 | - | 37.254 ± 0.485 | 27.403 ± 0.128 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x2x2` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.016 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x32x32` | 1.029 ± 0.008 | - | 1.035 ± 0.017 | - | 1.339 ± 0.008 | 1.191 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x4x4` | 0.025 ± 0.000 | - | 0.027 ± 0.000 | - | 0.039 ± 0.001 | 0.062 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x8x8` | 0.071 ± 0.000 | - | 0.073 ± 0.000 | - | 0.103 ± 0.001 | 0.122 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 0.401 ± 0.010 | - | 0.399 ± 0.011 | - | 1.149 ± 0.024 | 1.581 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 1.086 ± 0.003 | - | 1.094 ± 0.009 | - | 3.950 ± 0.021 | 2.006 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 3.096 ± 0.006 | - | 3.104 ± 0.009 | - | 14.458 ± 0.041 | 5.975 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 3.118 ± 0.036 | - | 3.153 ± 0.040 | - | 4.068 ± 0.013 | 4.681 ± 1.335 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.135 ± 0.008 | - | 0.188 ± 0.011 | - | 0.269 ± 0.011 | 0.164 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.009 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.109 ± 0.005 | - | 0.143 ± 0.002 | - | 0.236 ± 0.019 | 0.180 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.012 ± 0.000 | - | 0.016 ± 0.001 | - | 0.020 ± 0.002 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.015 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.011 ± 0.005 | - | 0.016 ± 0.000 | - | 0.019 ± 0.001 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.030 ± 0.017 | - | 0.038 ± 0.002 | - | 0.044 ± 0.002 | 0.053 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.015 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.015 ± 0.001 | - | 0.020 ± 0.000 | - | 0.022 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.038 ± 0.001 | - | 0.049 ± 0.002 | - | 0.056 ± 0.000 | 0.061 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 11.562 ± 0.059 | - | 11.557 ± 0.100 | - | 32.008 ± 1.045 | 70.125 ± 33.758 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.010 ± 0.000 | - | 0.015 ± 0.001 | - | 0.022 ± 0.001 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.429 ± 0.013 | - | 0.444 ± 0.014 | - | 3.967 ± 5.600 | 0.594 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.026 ± 0.000 | - | 0.036 ± 0.002 | - | 0.039 ± 0.002 | 0.045 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.073 ± 0.000 | - | 0.093 ± 0.002 | - | 0.103 ± 0.002 | 0.169 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x2x2` | 0.739 ± 0.017 | - | 0.754 ± 0.025 | - | 0.827 ± 0.020 | 0.963 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x4x4` | 2.358 ± 0.009 | - | 2.405 ± 0.006 | - | 3.332 ± 0.008 | 3.053 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x8x8` | 7.495 ± 0.031 | - | 7.613 ± 0.043 | - | 10.425 ± 0.077 | 9.556 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x128x128` | 1.766 ± 0.010 | - | 1.808 ± 0.020 | - | 2.021 ± 0.008 | 1.883 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x32x32` | 0.110 ± 0.001 | - | 0.112 ± 0.002 | - | 0.123 ± 0.004 | 0.161 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x64x24` | 0.075 ± 0.003 | - | 0.084 ± 0.022 | - | 0.098 ± 0.004 | 0.140 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x8x8` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.018 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.017 ± 0.001 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x8x8` | 0.024 ± 0.000 | - | 0.025 ± 0.000 | - | 0.036 ± 0.000 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.020 ± 0.000 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x8x8` | 0.031 ± 0.000 | - | 0.033 ± 0.000 | - | 0.046 ± 0.001 | 0.050 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x128x128` | 14.018 ± 0.034 | - | 14.331 ± 0.106 | - | 15.814 ± 0.086 | 14.568 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x2x2` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x32x32` | 0.850 ± 0.009 | - | 0.851 ± 0.012 | - | 0.915 ± 0.005 | 0.946 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x4x4` | 0.021 ± 0.000 | - | 0.022 ± 0.000 | - | 0.033 ± 0.000 | 0.038 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x8x8` | 0.060 ± 0.001 | - | 0.064 ± 0.001 | - | 0.086 ± 0.001 | 0.116 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.751 ± 0.007 | - | 1.116 ± 0.359 | - | 0.821 ± 0.383 | 0.954 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 0.891 ± 0.004 | - | 0.911 ± 0.008 | - | 3.289 ± 0.007 | 1.536 ± 0.266 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 2.548 ± 0.022 | - | 2.558 ± 0.008 | - | 12.950 ± 0.019 | 4.894 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 1.811 ± 0.021 | - | 1.803 ± 0.197 | - | 2.378 ± 0.016 | 2.485 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.112 ± 0.003 | - | 0.148 ± 0.003 | - | 0.189 ± 0.012 | 0.151 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.002 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.078 ± 0.004 | - | 0.102 ± 0.001 | - | 0.149 ± 0.005 | 0.128 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.010 ± 0.000 | - | 0.014 ± 0.000 | - | 0.017 ± 0.001 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.011 ± 0.000 | - | 0.015 ± 0.000 | - | 0.017 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.025 ± 0.004 | - | 0.032 ± 0.002 | - | 0.037 ± 0.001 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.000 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.013 ± 0.000 | - | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.032 ± 0.004 | - | 0.043 ± 0.002 | - | 0.047 ± 0.000 | 0.048 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 6.203 ± 0.037 | - | 6.196 ± 0.020 | - | 18.748 ± 0.179 | 19.698 ± 8.412 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.009 ± 0.000 | - | 0.014 ± 0.000 | - | 0.018 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.331 ± 0.010 | - | 0.345 ± 0.150 | - | 1.424 ± 0.017 | 0.453 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.023 ± 0.000 | - | 0.031 ± 0.002 | - | 0.033 ± 0.000 | 0.037 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.062 ± 0.004 | - | 0.083 ± 0.007 | - | 0.087 ± 0.001 | 0.106 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x2x2` | 0.409 ± 0.017 | - | unsupported | - | 0.262 ± 0.008 | 0.538 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x4x4` | 1.585 ± 0.009 | - | unsupported | - | 1.416 ± 0.009 | 2.008 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x8x8` | 4.359 ± 0.022 | - | unsupported | - | 3.917 ± 0.013 | 5.236 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x128x128` | 0.944 ± 0.019 | - | unsupported | - | 0.944 ± 0.010 | 0.923 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x32x32` | 0.047 ± 0.001 | - | unsupported | - | 0.048 ± 0.003 | 0.057 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x64x24` | 0.034 ± 0.001 | - | unsupported | - | 0.041 ± 0.003 | 0.048 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.001 | - | unsupported | - | 0.007 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x8x8` | 0.014 ± 0.000 | - | unsupported | - | 0.018 ± 0.001 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x8x8` | 0.018 ± 0.000 | - | unsupported | - | 0.022 ± 0.000 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x128x128` | 7.523 ± 0.027 | - | unsupported | - | 7.282 ± 0.111 | 7.162 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x32x32` | 0.352 ± 0.010 | - | unsupported | - | 0.328 ± 0.010 | 0.375 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x4x4` | 0.013 ± 0.000 | - | unsupported | - | 0.017 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x8x8` | 0.035 ± 0.000 | - | unsupported | - | 0.037 ± 0.000 | 0.048 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.410 ± 0.020 | - | unsupported | - | 0.407 ± 0.009 | 0.546 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 0.571 ± 0.011 | - | unsupported | - | 1.405 ± 0.016 | 1.031 ± 0.182 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.517 ± 0.035 | - | unsupported | - | 5.613 ± 0.020 | 2.709 ± 0.053 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 1.173 ± 0.225 | - | unsupported | - | 1.195 ± 0.023 | 1.388 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.062 ± 0.001 | - | unsupported | - | 0.066 ± 0.005 | 0.054 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.010 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.044 ± 0.004 | - | unsupported | - | 0.056 ± 0.005 | 0.060 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.009 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | - | 0.014 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.020 ± 0.000 | - | unsupported | - | 0.018 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | unsupported | - | 0.016 ± 0.003 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.025 ± 0.002 | - | unsupported | - | 0.022 ± 0.001 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 2.876 ± 0.015 | - | unsupported | - | 9.257 ± 0.039 | 12.107 ± 2.456 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.012 ± 0.002 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.136 ± 0.002 | - | unsupported | - | 0.329 ± 0.017 | 0.245 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.014 ± 0.000 | - | unsupported | - | 0.024 ± 0.003 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.047 ± 0.002 | - | unsupported | - | 0.037 ± 0.000 | 0.049 ± 0.001 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x16x16,rhs=1` | 1.169 ± 0.011 | - | unsupported | - | 0.787 ± 0.020 | 2.689 ± 0.019 | 2.018 ± 0.903 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.086 ± 0.001 | - | unsupported | - | 0.047 ± 0.002 | 0.078 ± 0.002 | 0.110 ± 0.134 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.155 ± 0.001 | - | unsupported | - | 0.070 ± 0.001 | 0.135 ± 0.005 | 0.137 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.455 ± 0.014 | - | unsupported | - | 0.202 ± 0.003 | 0.373 ± 0.013 | 0.572 ± 0.117 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.497 ± 0.031 | - | unsupported | - | 0.400 ± 0.014 | 0.843 ± 0.039 | 2.030 ± 1.060 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.145 ± 0.002 | - | unsupported | - | 0.047 ± 0.002 | 0.073 ± 0.005 | 0.082 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.246 ± 0.020 | - | unsupported | - | 0.059 ± 0.001 | 0.130 ± 0.005 | 0.142 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.184 ± 0.013 | - | unsupported | - | 0.118 ± 0.002 | 0.424 ± 0.032 | 0.595 ± 0.016 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.544 ± 0.009 | - | unsupported | - | 0.300 ± 0.010 | 0.643 ± 0.014 | 0.288 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.042 ± 0.000 | - | unsupported | - | 0.033 ± 0.001 | 0.129 ± 0.003 | 0.054 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.051 ± 0.000 | - | unsupported | - | 0.050 ± 0.001 | 0.161 ± 0.014 | 0.084 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.170 ± 0.001 | - | unsupported | - | 0.138 ± 0.001 | 0.272 ± 0.012 | 0.144 ± 0.007 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.274 ± 0.011 | - | unsupported | - | 0.433 ± 0.019 | 0.729 ± 0.096 | 0.288 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.072 ± 0.001 | - | unsupported | - | 0.057 ± 0.002 | 0.126 ± 0.004 | 0.053 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.090 ± 0.010 | - | unsupported | - | 0.076 ± 0.001 | 0.172 ± 0.005 | 0.084 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.111 ± 0.006 | - | unsupported | - | 0.181 ± 0.002 | 0.276 ± 0.018 | 0.143 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.295 ± 0.009 | - | 0.291 ± 0.010 | - | 0.161 ± 0.011 | 0.288 ± 0.003 | 0.164 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.031 ± 0.000 | - | 0.032 ± 0.000 | - | 0.055 ± 0.001 | 0.057 ± 0.005 | 0.042 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.037 ± 0.001 | - | 0.038 ± 0.000 | - | 0.067 ± 0.001 | 0.070 ± 0.002 | 0.058 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.106 ± 0.001 | - | 0.105 ± 0.001 | - | 0.096 ± 0.002 | 0.123 ± 0.003 | 0.095 ± 0.006 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.120 ± 0.000 | - | 0.118 ± 0.001 | - | 0.208 ± 0.011 | 0.291 ± 0.016 | 0.162 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.053 ± 0.002 | - | 0.056 ± 0.002 | - | 0.094 ± 0.003 | 0.059 ± 0.002 | 0.042 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.037 ± 0.000 | - | 0.067 ± 0.002 | - | 0.110 ± 0.004 | 0.100 ± 0.046 | 0.062 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.054 ± 0.000 | - | 0.057 ± 0.000 | - | 0.142 ± 0.003 | 0.153 ± 0.013 | 0.094 ± 0.004 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 1 | `1536x1536` | 28.023 ± 0.159 | - | 28.883 ± 0.402 | - | 53.750 ± 0.818 | 59.235 ± 0.696 | 47.970 ± 5.398 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 15.586 ± 0.338 | - | 15.318 ± 0.148 | - | 20.463 ± 0.077 | 50.313 ± 5.868 | 37.203 ± 6.627 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 1 | `1024x1024` | 17.986 ± 0.277 | - | 16.051 ± 0.142 | - | 21.366 ± 0.542 | 20.060 ± 0.321 | 18.431 ± 2.203 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 12.684 ± 0.161 | - | 8.784 ± 0.053 | - | 9.506 ± 0.126 | 12.408 ± 0.993 | 10.866 ± 0.455 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 1 | `160x160` | 5.850 ± 0.070 | - | 5.883 ± 0.091 | - | 6.478 ± 0.079 | 5.999 ± 0.054 | 6.214 ± 0.035 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 8.141 ± 0.068 | - | 8.131 ± 0.037 | - | 9.233 ± 0.029 | 9.043 ± 0.422 | 8.554 ± 0.055 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 1 | `192x192` | 7.154 ± 0.019 | - | 7.172 ± 0.014 | - | 7.159 ± 0.052 | 7.204 ± 0.040 | 7.093 ± 0.053 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 10.597 ± 0.048 | - | 10.563 ± 0.026 | - | 9.798 ± 0.049 | 10.892 ± 0.027 | 10.441 ± 0.043 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 1 | `512x512` | 12.590 ± 0.040 | - | 12.593 ± 0.024 | - | 15.649 ± 0.049 | 31.622 ± 0.224 | 11.554 ± 0.134 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 9.771 ± 0.127 | - | 9.646 ± 0.026 | - | 12.930 ± 0.203 | 26.788 ± 0.217 | 9.398 ± 17.212 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `256x128` | 0.249 ± 0.007 | 0.247 ± 0.003 | unsupported | - | 0.421 ± 0.004 | 0.589 ± 0.042 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `768x384` | 4.583 ± 0.009 | 4.584 ± 0.130 | unsupported | - | 7.196 ± 0.019 | 7.650 ± 0.127 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.273 ± 0.001 | 0.275 ± 0.009 | unsupported | - | 0.414 ± 0.001 | 1.397 ± 0.065 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 3.230 ± 0.155 | 3.240 ± 0.038 | unsupported | - | 4.637 ± 0.014 | 8.748 ± 3.254 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 1 | `768x768` | 25.990 ± 0.561 | - | 26.080 ± 0.663 | - | 36.896 ± 0.529 | 34.738 ± 0.487 | 24.519 ± 0.310 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 14.895 ± 0.363 | - | 14.453 ± 1.645 | - | 19.139 ± 5.650 | 19.739 ± 0.078 | 14.198 ± 1.709 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 1 | `768x384,rhs=16` | - | 13.074 ± 0.076 | 12.851 ± 0.109 | - | 7.427 ± 0.035 | 44.535 ± 0.168 | 6.188 ± 0.170 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 8.251 ± 0.824 | 8.201 ± 0.057 | - | 5.180 ± 0.149 | 45.269 ± 0.450 | 5.207 ± 0.140 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 1 | `1024x1024` | 17.862 ± 0.219 | - | 17.759 ± 0.310 | - | 27.522 ± 0.252 | 26.986 ± 0.163 | 23.130 ± 5.880 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 13.160 ± 0.596 | - | 12.825 ± 0.061 | - | 14.469 ± 0.585 | 19.335 ± 0.072 | 22.382 ± 10.909 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 1 | `2048x2048` | 0.707 ± 0.018 | - | 0.618 ± 0.041 | - | 0.930 ± 0.017 | 4.848 ± 0.040 | 2.307 ± 0.012 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.342 ± 0.056 | - | 0.372 ± 0.089 | - | 0.929 ± 0.015 | 10.819 ± 2.341 | 2.307 ± 0.011 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 1 | `512x256` | 12.723 ± 1.562 | - | 12.591 ± 2.493 | - | 17.147 ± 0.204 | 16.023 ± 0.070 | 17.661 ± 1.962 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 13.887 ± 0.598 | - | 13.827 ± 0.320 | - | 14.245 ± 0.177 | 17.990 ± 1.678 | 16.917 ± 5.432 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 1 | `512x256` | 12.575 ± 0.272 | - | 12.396 ± 0.076 | - | 17.190 ± 0.088 | 15.987 ± 0.024 | 15.844 ± 0.327 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 13.865 ± 0.102 | - | 13.772 ± 0.329 | - | 14.123 ± 0.244 | 18.118 ± 0.545 | 16.052 ± 1.731 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `256x128` | 0.862 ± 0.012 | 0.902 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `768x384` | 16.798 ± 0.612 | 18.276 ± 0.233 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.838 ± 0.010 | 0.823 ± 0.026 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 11.721 ± 0.497 | 11.246 ± 0.660 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `256x128` | 0.873 ± 0.011 | 0.903 ± 0.007 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `768x384` | 17.192 ± 0.204 | 18.305 ± 0.035 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.831 ± 0.005 | 0.813 ± 0.007 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 10.917 ± 0.145 | 10.591 ± 0.957 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 1 | `1024x1024` | 17.853 ± 0.063 | - | 15.420 ± 0.049 | - | 21.443 ± 0.087 | 19.949 ± 0.394 | 18.914 ± 0.480 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 12.763 ± 0.222 | - | 8.855 ± 0.044 | - | 9.479 ± 0.125 | 12.391 ± 0.860 | 10.758 ± 0.393 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 1 | `768x384` | - | 41.866 ± 0.166 | 42.242 ± 0.755 | - | 50.394 ± 0.401 | 48.729 ± 0.186 | 49.217 ± 6.321 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 25.515 ± 0.203 | 25.669 ± 0.401 | - | 33.100 ± 0.183 | 43.269 ± 3.530 | 44.224 ± 6.756 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 1 | `4096x4096,rhs=64` | 26.646 ± 0.360 | - | 27.207 ± 0.492 | - | 25.593 ± 0.241 | 126.309 ± 1.972 | 26.630 ± 0.950 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 14.608 ± 0.242 | - | 14.897 ± 0.174 | - | 20.457 ± 1.227 | 115.169 ± 12.310 | 17.351 ± 0.192 | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `1024x64` | 0.078 ± 0.003 | 0.078 ± 0.001 | 0.079 ± 0.000 | 1 | 0.130 ± 0.023 | 0.030 ± 0.005 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `4096x256` | 1.238 ± 0.003 | 1.390 ± 0.004 | 1.241 ± 0.004 | 1 | 2.017 ± 0.017 | 1.711 ± 0.996 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.047 ± 0.001 | 0.048 ± 0.000 | 0.049 ± 0.001 | 1 | 0.064 ± 0.005 | 0.093 ± 0.024 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.572 ± 0.002 | 0.576 ± 0.002 | 0.582 ± 0.018 | 1 | 0.648 ± 0.004 | 0.562 ± 0.080 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `1024x64` | 0.037 ± 0.001 | 0.038 ± 0.001 | 0.040 ± 0.009 | 1 | 0.096 ± 0.001 | 0.174 ± 0.017 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `4096x256` | 0.589 ± 0.022 | 0.631 ± 0.001 | 0.592 ± 0.004 | 1 | 1.206 ± 0.017 | 1.958 ± 0.022 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.028 ± 0.000 | 0.028 ± 0.000 | 0.030 ± 0.000 | 1 | 0.055 ± 0.031 | 0.119 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.289 ± 0.002 | 0.299 ± 0.002 | 0.305 ± 0.003 | 1 | 0.492 ± 0.014 | 0.904 ± 0.063 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `1024x64` | 0.105 ± 0.000 | 0.106 ± 0.029 | 0.107 ± 0.014 | 1 | 0.158 ± 0.003 | 0.144 ± 0.017 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `4096x256` | 1.675 ± 0.040 | 1.716 ± 0.036 | 1.675 ± 0.005 | 1 | 2.498 ± 0.012 | 1.507 ± 0.086 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.058 ± 0.001 | 0.058 ± 0.000 | 0.060 ± 0.030 | 1 | 0.070 ± 0.002 | 0.107 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 0.771 ± 0.004 | 0.777 ± 0.003 | 0.782 ± 0.023 | 1 | 0.996 ± 0.008 | 0.776 ± 0.036 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.034 ± 0.002 | 0.032 ± 0.001 | 0.112 ± 0.001 | 11 | 0.128 ± 0.001 | 0.150 ± 0.003 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.383 ± 0.001 | 0.379 ± 0.001 | 0.568 ± 0.020 | 11 | 1.353 ± 0.009 | 1.599 ± 0.011 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.025 ± 0.001 | 0.025 ± 0.000 | 0.118 ± 0.018 | 11 | 0.054 ± 0.001 | 0.145 ± 0.001 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.147 ± 0.002 | 0.148 ± 0.039 | 0.574 ± 0.017 | 11 | 0.293 ± 0.003 | 1.039 ± 0.168 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.026 ± 0.008 | 0.026 ± 0.005 | 0.059 ± 0.004 | 11 | 0.167 ± 0.002 | 0.148 ± 0.006 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.548 ± 0.051 | 0.576 ± 0.035 | 0.632 ± 0.014 | 11 | 1.976 ± 0.062 | 1.625 ± 0.030 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.032 ± 0.003 | 0.032 ± 0.001 | 0.115 ± 0.002 | 11 | 0.132 ± 0.002 | 0.140 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.277 ± 0.006 | 0.266 ± 0.026 | 0.427 ± 0.008 | 11 | 1.239 ± 0.018 | 0.999 ± 0.163 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.082 ± 0.001 | 0.083 ± 0.001 | 0.159 ± 0.001 | 10 | 0.092 ± 0.002 | 0.200 ± 0.004 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.944 ± 0.010 | 0.944 ± 0.009 | 1.117 ± 0.042 | 10 | 1.496 ± 0.014 | 2.412 ± 0.065 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.051 ± 0.002 | 0.051 ± 0.000 | 0.141 ± 0.007 | 10 | 0.046 ± 0.003 | 0.188 ± 0.004 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.439 ± 0.005 | 0.436 ± 0.029 | 0.764 ± 0.022 | 10 | 0.320 ± 0.007 | 1.379 ± 0.046 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.060 ± 0.004 | 0.060 ± 0.002 | 0.069 ± 0.001 | 10 | 0.097 ± 0.001 | 0.158 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.981 ± 0.015 | 1.004 ± 0.004 | 0.936 ± 0.047 | 10 | 1.699 ± 0.030 | 1.921 ± 0.013 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.051 ± 0.001 | 0.051 ± 0.001 | 0.142 ± 0.005 | 10 | 0.104 ± 0.003 | 0.150 ± 0.001 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.490 ± 0.010 | 0.494 ± 0.012 | 0.563 ± 0.035 | 10 | 0.444 ± 0.010 | 1.065 ± 0.180 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.147 ± 0.001 | 0.146 ± 0.002 | 0.206 ± 0.006 | 13 | unsupported | 0.221 ± 0.022 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 2.159 ± 0.013 | 2.157 ± 0.024 | 1.546 ± 0.019 | 13 | unsupported | 3.100 ± 0.037 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.081 ± 0.001 | 0.082 ± 0.006 | 0.185 ± 0.002 | 13 | unsupported | 0.226 ± 0.004 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 1.018 ± 0.012 | 1.021 ± 0.061 | 1.138 ± 0.147 | 13 | unsupported | 1.816 ± 0.057 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.127 ± 0.004 | 0.126 ± 0.002 | 0.101 ± 0.006 | 13 | unsupported | 0.189 ± 0.013 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 2.051 ± 0.017 | 2.097 ± 0.045 | 1.163 ± 0.014 | 13 | unsupported | 2.530 ± 0.036 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.081 ± 0.001 | 0.080 ± 0.000 | 0.195 ± 0.005 | 13 | unsupported | 0.176 ± 0.004 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 1.041 ± 0.012 | 1.041 ± 0.006 | 0.805 ± 0.035 | 13 | unsupported | 1.512 ± 0.072 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.011 ± 0.001 | 0.011 ± 0.000 | 0.012 ± 0.002 | 3 | 0.010 ± 0.001 | 0.037 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.072 ± 0.001 | 0.073 ± 0.002 | 0.073 ± 0.002 | 3 | 0.060 ± 0.002 | 0.269 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.019 ± 0.001 | 0.019 ± 0.001 | 0.020 ± 0.000 | 3 | 0.011 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.051 ± 0.002 | 0.054 ± 0.003 | 0.053 ± 0.002 | 3 | 0.038 ± 0.002 | 0.163 ± 0.006 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.009 ± 0.000 | 0.010 ± 0.001 | 0.010 ± 0.002 | 3 | 0.012 ± 0.000 | 0.035 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.096 ± 0.003 | 0.087 ± 0.002 | 0.097 ± 0.003 | 3 | 0.181 ± 0.009 | 0.203 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.018 ± 0.000 | 0.019 ± 0.000 | 0.019 ± 0.000 | 3 | 0.010 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.067 ± 0.002 | 0.069 ± 0.004 | 0.069 ± 0.004 | 3 | 0.114 ± 0.003 | 0.200 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.021 ± 0.004 | 0.020 ± 0.003 | 0.061 ± 0.000 | 7 | 0.086 ± 0.004 | 0.141 ± 0.009 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.225 ± 0.006 | 0.222 ± 0.002 | 0.292 ± 0.003 | 7 | 1.278 ± 0.022 | 1.385 ± 0.106 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.020 ± 0.001 | 0.019 ± 0.001 | 0.058 ± 0.001 | 7 | 0.087 ± 0.004 | 0.122 ± 0.006 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.106 ± 0.010 | 0.099 ± 0.011 | 0.318 ± 0.034 | 7 | 0.212 ± 0.011 | 0.852 ± 0.104 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.020 ± 0.004 | 0.018 ± 0.006 | 0.034 ± 0.004 | 7 | 0.128 ± 0.004 | 0.127 ± 0.001 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.423 ± 0.054 | 0.422 ± 0.030 | 0.342 ± 0.030 | 7 | 2.105 ± 0.017 | 1.356 ± 0.064 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.026 ± 0.007 | 0.023 ± 0.003 | 0.057 ± 0.005 | 7 | 0.176 ± 0.002 | 0.117 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.186 ± 0.027 | 0.193 ± 0.012 | 0.220 ± 0.014 | 7 | 1.502 ± 0.011 | 1.224 ± 0.079 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `1024x64` | 0.026 ± 0.001 | 0.026 ± 0.000 | 0.027 ± 0.001 | 1 | 0.071 ± 0.003 | 0.142 ± 0.020 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `4096x256` | 0.400 ± 0.003 | 0.457 ± 0.005 | 0.404 ± 0.032 | 1 | 1.227 ± 0.024 | 1.348 ± 0.031 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.022 ± 0.000 | 0.025 ± 0.014 | 0.023 ± 0.016 | 1 | 0.061 ± 0.001 | 0.102 ± 0.010 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.202 ± 0.002 | 0.216 ± 0.041 | 0.222 ± 0.001 | 1 | 0.448 ± 0.011 | 0.724 ± 0.101 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `1024x64` | 0.027 ± 0.001 | 0.027 ± 0.000 | 0.028 ± 0.000 | 1 | 0.073 ± 0.002 | 0.136 ± 0.006 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `4096x256` | 0.415 ± 0.001 | 0.474 ± 0.005 | 0.417 ± 0.002 | 1 | 1.222 ± 0.014 | 1.372 ± 0.041 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.022 ± 0.000 | 0.024 ± 0.009 | 0.024 ± 0.010 | 1 | 0.062 ± 0.001 | 0.104 ± 0.001 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.209 ± 0.054 | 0.222 ± 0.127 | 0.229 ± 0.001 | 1 | 0.453 ± 0.012 | 0.810 ± 0.223 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.038 ± 0.003 | 0.036 ± 0.001 | 0.182 ± 0.013 | 9 | 0.099 ± 0.007 | 0.207 ± 0.005 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.544 ± 0.009 | 0.526 ± 0.008 | 1.251 ± 0.008 | 9 | 0.881 ± 0.007 | 2.458 ± 0.169 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.030 ± 0.000 | 0.030 ± 0.000 | 0.143 ± 0.007 | 9 | 0.045 ± 0.001 | 0.184 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.255 ± 0.002 | 0.246 ± 0.003 | 0.877 ± 0.139 | 9 | 0.314 ± 0.001 | 1.394 ± 0.130 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.040 ± 0.004 | 0.039 ± 0.002 | 0.075 ± 0.006 | 9 | 0.123 ± 0.002 | 0.156 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.748 ± 0.035 | 0.722 ± 0.017 | 0.886 ± 0.014 | 9 | 1.426 ± 0.013 | 1.855 ± 0.053 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.045 ± 0.001 | 0.042 ± 0.001 | 0.139 ± 0.014 | 9 | 0.092 ± 0.001 | 0.142 ± 0.007 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.352 ± 0.005 | 0.347 ± 0.015 | 0.576 ± 0.171 | 9 | 0.754 ± 0.002 | 1.195 ± 0.343 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `1024x64` | 0.092 ± 0.000 | 0.092 ± 0.001 | 0.093 ± 0.000 | 1 | 0.145 ± 0.002 | 0.260 ± 0.016 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `4096x256` | 1.460 ± 0.004 | 1.495 ± 0.002 | 1.459 ± 0.008 | 1 | 2.313 ± 0.003 | 3.315 ± 0.030 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.048 ± 0.000 | 0.048 ± 0.000 | 0.050 ± 0.003 | 1 | 0.116 ± 0.001 | 0.175 ± 0.029 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 0.617 ± 0.001 | 0.621 ± 0.004 | 0.627 ± 0.064 | 1 | 0.896 ± 0.012 | 1.739 ± 0.008 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.567 ± 0.002 | 0.588 ± 0.010 | 0.564 ± 0.003 | 43 | 0.226 ± 0.001 | 0.136 ± 0.001 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 8.986 ± 0.175 | 9.491 ± 0.283 | 10.378 ± 1.860 | 49 | 4.791 ± 0.090 | 1.356 ± 0.024 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.455 ± 0.003 | 0.471 ± 0.005 | 0.458 ± 0.039 | 43 | 0.242 ± 0.007 | 0.109 ± 0.008 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 6.376 ± 0.172 | 6.340 ± 0.306 | 7.706 ± 1.503 | 49 | 1.809 ± 0.034 | 0.744 ± 0.075 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.531 ± 0.004 | 0.542 ± 0.003 | 0.544 ± 0.003 | 43 | 0.308 ± 0.005 | 0.210 ± 0.016 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 10.428 ± 0.174 | 10.529 ± 0.396 | 10.744 ± 0.764 | 49 | 4.925 ± 0.076 | 2.712 ± 0.087 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.449 ± 0.007 | 0.468 ± 0.018 | 0.463 ± 0.004 | 43 | 0.314 ± 0.012 | 0.139 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 6.886 ± 0.128 | 7.240 ± 1.145 | 7.024 ± 0.245 | 49 | 2.278 ± 0.037 | 1.376 ± 0.006 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 1 | `33554432` | 23.147 ± 0.221 | - | unsupported | - | 20.714 ± 0.311 | - | 23.040 ± 0.426 | 70.987 ± 0.283 |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 20.060 ± 0.254 | - | unsupported | - | 19.698 ± 0.217 | - | 23.891 ± 0.456 | 27.394 ± 0.561 |
| cpu/output_reuse | `conj_into` | - | c64 | 1 | `16777216` | 16.900 ± 0.112 | - | unsupported | - | 14.553 ± 0.316 | - | 18.394 ± 0.990 | 16.161 ± 0.297 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 13.805 ± 0.391 | - | unsupported | - | 13.807 ± 0.110 | - | 17.291 ± 0.707 | 14.015 ± 0.347 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 1 | `33554432` | 18.705 ± 0.358 | - | unsupported | - | 14.872 ± 0.268 | - | 18.972 ± 0.139 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 14.021 ± 0.356 | - | unsupported | - | 14.057 ± 0.253 | - | 18.880 ± 0.265 | - |
| cpu/output_reuse | `div_into` | - | f64 | 1 | `33554432` | 21.155 ± 0.279 | - | unsupported | - | 22.054 ± 0.408 | - | 24.136 ± 0.821 | 73.192 ± 1.216 |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 21.736 ± 2.202 | - | unsupported | - | 20.060 ± 0.463 | - | 24.699 ± 0.788 | 27.286 ± 0.872 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 1 | `1024x1024` | 38.778 ± 0.188 | - | unsupported | - | 43.769 ± 0.483 | - | 39.723 ± 0.173 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 19.257 ± 0.116 | - | unsupported | - | 22.878 ± 0.898 | - | 19.454 ± 0.214 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 1 | `1024x1024` | 39.187 ± 0.329 | - | unsupported | - | 43.452 ± 0.136 | - | 39.667 ± 0.085 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 19.283 ± 0.171 | - | unsupported | - | 22.033 ± 0.207 | - | 19.322 ± 0.106 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 1 | `33554432` | 23.537 ± 1.233 | - | unsupported | - | 21.109 ± 0.867 | - | 23.446 ± 0.839 | 70.587 ± 0.605 |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 20.171 ± 0.364 | - | unsupported | - | 19.975 ± 0.265 | - | 23.518 ± 1.282 | 27.467 ± 0.528 |
| cpu/output_reuse | `neg_into` | - | f64 | 1 | `33554432` | 16.901 ± 0.409 | - | unsupported | - | 14.918 ± 0.388 | - | 16.804 ± 5.021 | 56.609 ± 1.031 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 15.287 ± 2.163 | - | unsupported | - | 13.791 ± 0.146 | - | 17.198 ± 0.618 | 20.449 ± 1.099 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `256x256,rhs=16` | 0.435 ± 0.002 | unsupported | unsupported | - | 0.778 ± 0.009 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `768x768,rhs=16` | 7.402 ± 0.029 | unsupported | unsupported | - | 10.971 ± 0.065 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.443 ± 0.004 | unsupported | unsupported | - | 0.529 ± 0.110 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 4.652 ± 0.114 | unsupported | unsupported | - | 5.452 ± 0.237 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 1 | `33554432` | 23.064 ± 0.185 | - | unsupported | - | 20.797 ± 0.256 | - | 24.013 ± 0.923 | 70.626 ± 0.366 |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 20.016 ± 0.410 | - | unsupported | - | 19.848 ± 0.309 | - | 23.548 ± 0.411 | 27.177 ± 0.236 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 1 | `8192x1 -> 8192x4096` | 105.364 ± 5.423 | - | 0.001 ± 0.000 | - | 87.579 ± 1.281 | 87.313 ± 2.408 | 113.824 ± 4.658 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 38.876 ± 0.066 | - | 0.002 ± 0.000 | - | 30.950 ± 3.228 | 47.925 ± 9.542 | 110.309 ± 6.847 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 1 | `33554432` | 56.685 ± 2.423 | - | 59.312 ± 3.150 | - | 65.018 ± 14.061 | 61.984 ± 3.046 | 69.439 ± 2.503 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 21.445 ± 0.931 | - | 21.016 ± 0.839 | - | 20.453 ± 0.107 | 32.573 ± 0.577 | 71.205 ± 3.349 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 1 | `8192 -> 8192x8192` | 174.268 ± 1.197 | - | 175.035 ± 2.641 | - | 171.674 ± 10.450 | 174.756 ± 2.142 | 206.689 ± 16.777 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 58.412 ± 0.813 | - | 58.478 ± 0.673 | - | 57.178 ± 1.098 | 100.530 ± 12.031 | 205.600 ± 2.257 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 1 | `8388608x2x2 -> 8388608x2` | 52.448 ± 3.233 | - | 52.425 ± 3.449 | - | 63.435 ± 5.755 | 63.146 ± 1.307 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 17.759 ± 1.797 | - | 17.576 ± 0.205 | - | 21.538 ± 0.435 | 35.306 ± 2.394 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 1 | `33554432 -> 8192x4096` | 114.778 ± 5.846 | - | 0.001 ± 0.000 | - | 101.440 ± 12.197 | 100.651 ± 0.978 | 128.207 ± 6.866 | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 35.681 ± 0.215 | - | 0.002 ± 0.000 | - | 34.962 ± 2.526 | 41.742 ± 5.709 | 129.690 ± 9.897 | - |
| cpu/structural_shape | `transpose` | - | f64 | 1 | `4096x4096` | 72.797 ± 1.751 | - | 0.001 ± 0.000 | - | 70.738 ± 0.249 | 67.311 ± 1.058 | 177.101 ± 12.154 | 117.160 ± 3.758 |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 25.698 ± 0.493 | - | 0.001 ± 0.000 | - | 70.466 ± 1.965 | 33.573 ± 0.195 | 177.950 ± 11.800 | 44.344 ± 2.259 |
| cpu/structural_shape | `tril` | - | f64 | 1 | `4096x4096` | 49.135 ± 1.743 | - | 48.576 ± 1.982 | - | 57.538 ± 1.680 | 48.052 ± 3.301 | 68.409 ± 2.177 | - |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 20.085 ± 0.070 | - | 20.134 ± 0.353 | - | 19.353 ± 0.314 | 29.620 ± 1.533 | 68.583 ± 2.757 | - |
| cpu/structural_shape | `triu` | - | f64 | 1 | `4096x4096` | 48.641 ± 1.446 | - | 47.398 ± 1.657 | - | 52.682 ± 1.501 | 48.471 ± 3.100 | 68.697 ± 2.975 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 18.944 ± 0.309 | - | 19.027 ± 0.829 | - | 19.533 ± 13.137 | 27.148 ± 2.124 | 69.432 ± 12.988 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 1 | `33554432 -> 8192x4096` | 0.001 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 4 | `33554432 -> 8192x4096` | 0.001 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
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
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 6.266253 | 391640.81 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 3.481182 | 217573.88 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 3.701588 | 231349.25 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 4.220721 | 263795.06 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 1.826987 | 114186.69 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 1.870742 | 116921.38 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 6.901601 | 431350.06 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 3.076364 | 192272.75 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 3.103925 | 193995.31 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 4.345645 | 271602.81 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 1.743154 | 108947.12 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 1.760799 | 110049.94 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 9.660950 | 603809.38 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 9.568633 | 598039.56 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 4.147513 | 259219.56 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 4.269492 | 266843.25 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 20.916585 | 1307286.56 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 20.220086 | 1263755.38 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 10.498468 | 656154.25 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 10.613107 | 663319.19 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 9.431045 | 589440.31 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 6.743389 | 421461.81 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 3.982041 | 248877.56 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 3.957825 | 247364.06 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 122.404302 | 7650268.88 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 115.128030 | 7195501.88 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 73.322614 | 4582663.38 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 73.342032 | 4583877.00 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 22.344449 | 1396528.06 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 6.620046 | 413752.88 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 4.372015 | 273250.94 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 4.395068 | 274691.75 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 139.969318 | 8748082.38 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 74.191652 | 4636978.25 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 51.673349 | 3229584.31 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 51.839134 | 3239945.88 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 13.794704 | 862169.00 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 14.436181 | 902261.31 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 268.770659 | 16798166.19 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 292.416519 | 18276032.44 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 13.404159 | 837759.94 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 13.173730 | 823358.12 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 187.538389 | 11721149.31 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 179.938588 | 11246161.75 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 13.975081 | 873442.56 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 14.450893 | 903180.81 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 275.073498 | 17192093.62 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 292.875727 | 18304732.94 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 13.302459 | 831403.69 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 13.011390 | 813211.88 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 174.668768 | 10916798.00 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 169.450855 | 10590678.44 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.890352 | 29536.75 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.305406 | 129771.97 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.020845 | 78450.70 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.010149 | 78283.58 |
| erf | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.056507 | 79007.92 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.691615 | 1711451.88 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 16.135921 | 2016990.12 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.902033 | 1237754.12 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 11.117258 | 1389657.25 |
| erf | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.929544 | 1241193.00 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.978616 | 93415.88 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.126494 | 64476.47 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.030803 | 47356.30 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.065284 | 47895.06 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.154056 | 49282.12 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.499071 | 562383.88 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.184556 | 648069.50 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.579972 | 572496.50 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.611528 | 576441.00 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.659499 | 582437.38 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.148120 | 174189.38 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.135441 | 95866.27 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.397691 | 37463.92 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.436578 | 38071.53 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.581712 | 40339.25 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.662354 | 1957794.25 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.650991 | 1206373.88 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.715754 | 589469.25 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.048646 | 631080.75 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.737526 | 592190.75 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.620773 | 119074.58 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.516043 | 54938.17 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.762133 | 27533.33 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.785257 | 27894.64 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.896582 | 29634.09 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.229768 | 903721.00 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.933489 | 491686.12 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.315118 | 289389.75 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.389658 | 298707.25 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.436608 | 304576.00 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.224890 | 144138.91 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.108088 | 157938.88 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.723419 | 105053.42 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.759402 | 105615.66 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 6.862294 | 107223.34 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.059095 | 1507386.88 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 19.981546 | 2497693.25 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.399428 | 1674928.50 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.728925 | 1716115.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.398367 | 1674795.88 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.861711 | 107214.23 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.502169 | 70346.39 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.690982 | 57671.59 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.710771 | 57980.80 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.811137 | 59549.02 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.204372 | 775546.50 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.971582 | 996447.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.169038 | 771129.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.213653 | 776706.62 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.253753 | 781719.12 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.585973 | 149780.83 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.212759 | 128324.36 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.170646 | 33916.34 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.078679 | 32479.36 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 7.148077 | 111688.70 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.792737 | 1599092.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.825185 | 1353148.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.061872 | 382734.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.032599 | 379074.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.541517 | 567689.62 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.289052 | 145141.44 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.462413 | 54100.20 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.614974 | 25233.97 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.589467 | 24835.42 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.560352 | 118130.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.314431 | 1039303.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.344282 | 293035.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.179531 | 147441.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.182265 | 147783.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.594113 | 574264.12 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.484393 | 148193.64 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.708495 | 167320.23 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.652410 | 25818.91 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.685589 | 26337.33 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.793933 | 59280.20 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.003830 | 1625478.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 15.810807 | 1976350.88 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.382242 | 547780.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.604420 | 575552.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 5.058801 | 632350.12 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.931524 | 139555.06 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 8.447415 | 131990.86 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.049145 | 32017.89 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.049005 | 32015.70 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.355059 | 114922.80 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.988479 | 998559.88 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 9.914811 | 1239351.38 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.213619 | 276702.38 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.130186 | 266273.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.413351 | 426668.88 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.774100 | 199595.31 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.864862 | 91638.47 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.254810 | 82106.41 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.296572 | 82758.94 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 10.172012 | 158937.69 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 19.292504 | 2411563.00 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.965229 | 1495653.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.554306 | 944288.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.552303 | 944037.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 8.934525 | 1116815.62 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.040895 | 188138.98 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.953251 | 46144.55 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.250129 | 50783.27 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.270979 | 51109.05 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 9.050351 | 141411.73 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.031728 | 1378966.00 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.556145 | 319518.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.509532 | 438691.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.490112 | 436264.00 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.113506 | 764188.25 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.138158 | 158408.72 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.178585 | 96540.39 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.831519 | 59867.48 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.809115 | 59517.42 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.439216 | 69362.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.365907 | 1920738.38 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 13.588075 | 1698509.38 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.846407 | 980800.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.030369 | 1003796.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.486366 | 935795.75 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.569327 | 149520.73 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.664581 | 104134.08 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.268075 | 51063.67 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.235097 | 50548.39 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 9.076681 | 141823.14 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.520926 | 1065115.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.552436 | 444054.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.922882 | 490360.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.954889 | 494361.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.504430 | 563053.75 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.116417 | 220569.02 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 9.376036 | 146500.56 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.313665 | 145526.02 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 13.184591 | 206009.23 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 24.802219 | 3100277.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 17.269183 | 2158647.88 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 17.256975 | 2157121.88 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 12.364930 | 1545616.25 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.468819 | 226075.30 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.211223 | 81425.36 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.255168 | 82112.00 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 11.871797 | 185496.83 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.529409 | 1816176.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.143142 | 1017892.75 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.169441 | 1021180.13 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 9.107666 | 1138458.25 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.067497 | 188554.64 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.150266 | 127347.91 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 8.092702 | 126448.47 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 6.486750 | 101355.47 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 20.240394 | 2530049.25 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 16.409133 | 2051141.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 16.773261 | 2096657.63 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.303159 | 1162894.88 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.252525 | 175820.70 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.185616 | 81025.25 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.136292 | 80254.56 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 12.500986 | 195327.91 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 12.095080 | 1511885.00 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.328296 | 1041037.00 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.331130 | 1041391.25 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.437023 | 804627.88 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.378081 | 37157.52 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.618072 | 9657.38 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.723678 | 11307.47 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.722366 | 11286.97 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.754304 | 11786.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 2.150595 | 268824.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.476905 | 59613.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.573788 | 71723.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.580777 | 72597.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.583322 | 72915.25 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.846919 | 28858.11 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.685642 | 10713.16 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.185360 | 18521.25 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.235314 | 19301.78 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.278257 | 19972.77 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.306001 | 163250.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.306322 | 38290.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.404197 | 50524.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.428052 | 53506.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.424717 | 53089.62 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.216452 | 34632.06 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.785730 | 12277.03 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.553147 | 8642.92 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.632664 | 9885.38 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.619325 | 9676.95 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.621684 | 202710.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.445264 | 180658.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.769266 | 96158.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.698742 | 87342.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.774234 | 96779.25 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.723337 | 26927.14 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.656300 | 10254.69 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.157830 | 18091.09 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.197397 | 18709.33 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.243036 | 19422.44 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.597292 | 199661.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.912638 | 114079.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.538205 | 67275.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.549351 | 68668.88 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.552786 | 69098.25 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.028280 | 141066.88 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.486703 | 85729.73 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.340390 | 20943.59 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.254593 | 19603.02 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.928201 | 61378.14 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.077415 | 1384676.88 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.220773 | 1277596.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.798606 | 224825.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.779228 | 222403.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.338824 | 292353.00 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.809455 | 122022.73 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.547302 | 86676.59 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.260501 | 19695.33 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.247251 | 19488.30 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.735695 | 58370.23 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.816062 | 852007.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.695424 | 211928.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.848724 | 106090.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.791429 | 98928.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.542465 | 317808.12 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.134570 | 127102.66 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.192129 | 128002.02 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.280321 | 20005.02 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.136899 | 17764.05 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.148803 | 33575.05 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.851111 | 1356388.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 16.839917 | 2104989.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.381724 | 422715.50 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.376727 | 422090.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.738234 | 342279.25 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.474700 | 116792.19 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.279357 | 176239.95 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.683455 | 26303.98 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.464072 | 22876.12 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.621276 | 56582.44 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.793984 | 1224248.00 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.018838 | 1502354.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.484272 | 185534.00 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.546725 | 193340.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.756004 | 219500.50 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.096170 | 142127.66 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.573945 | 71467.89 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.651078 | 25798.09 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.655605 | 25868.83 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.704948 | 26639.81 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.781398 | 1347674.75 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.817980 | 1227247.50 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.196772 | 399596.50 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.653115 | 456639.38 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.229249 | 403656.12 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.499175 | 101549.61 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.887271 | 60738.61 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.387177 | 21674.64 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.581244 | 24706.94 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.493464 | 23335.38 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.791131 | 723891.38 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.583632 | 447954.00 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.612220 | 201527.50 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.730174 | 216271.75 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.772767 | 221595.88 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.705273 | 136019.89 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.675866 | 73060.41 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.724657 | 26947.77 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.708623 | 26697.23 |
| silu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.763634 | 27556.78 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.977067 | 1372133.38 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.774886 | 1221860.75 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.323078 | 415384.75 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.789306 | 473663.25 |
| silu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.338801 | 417350.12 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.626964 | 103546.31 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.972727 | 62073.86 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.423400 | 22240.62 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.518942 | 23733.47 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.558050 | 24344.53 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.476324 | 809540.50 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.625204 | 453150.50 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.670527 | 208815.88 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.775191 | 221898.88 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.828540 | 228567.50 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.279947 | 207499.17 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.334425 | 98975.39 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.420625 | 37822.27 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.317011 | 36203.30 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 11.618028 | 181531.69 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 19.663813 | 2457976.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.044242 | 880530.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.354341 | 544292.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.209527 | 526190.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 10.006978 | 1250872.25 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.801561 | 184399.39 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.863208 | 44737.62 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.927396 | 30115.56 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.946383 | 30412.23 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 9.177159 | 143393.11 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.148741 | 1393592.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.511218 | 313902.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.041124 | 255140.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.965812 | 245726.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 7.013454 | 876681.75 |
| softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.975548 | 155867.94 |
| softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.862031 | 122844.23 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.544558 | 39758.72 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.521143 | 39392.86 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.788451 | 74819.55 |
| softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.837647 | 1854705.88 |
| softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.410359 | 1426294.88 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.984468 | 748058.50 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.773166 | 721645.75 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.086205 | 885775.62 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.116213 | 142440.83 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.916267 | 92441.67 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.887342 | 45114.72 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.665826 | 41653.53 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 8.896975 | 139015.23 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.556232 | 1194529.00 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.032509 | 754063.62 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.816268 | 352033.50 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.773555 | 346694.38 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.605499 | 575687.38 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.659207 | 260300.11 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.276681 | 144948.14 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.880765 | 91886.95 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.882818 | 91919.03 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.923758 | 92558.72 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 26.517411 | 3314676.38 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 18.504636 | 2313079.50 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 11.680100 | 1460012.50 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 11.957449 | 1494681.12 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 11.671366 | 1458920.75 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.186442 | 174788.16 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.396002 | 115562.53 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.071023 | 47984.73 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.093937 | 48342.77 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.183370 | 49740.16 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 13.914981 | 1739372.62 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.171110 | 896388.75 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.932052 | 616506.50 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.965251 | 620656.38 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.012330 | 626541.25 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.696119 | 135876.86 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 14.467567 | 226055.73 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 36.294400 | 567100.00 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 37.654708 | 588354.81 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 36.091760 | 563933.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.848086 | 1356010.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 38.327016 | 4790877.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 71.889424 | 8986178.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 75.924834 | 9490604.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 83.024077 | 10378009.62 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.944767 | 108511.98 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 15.509654 | 242338.34 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 29.093182 | 454580.97 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 30.174958 | 471483.72 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 29.297743 | 457777.23 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.950607 | 743825.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 14.475336 | 1809417.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 51.007157 | 6375894.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 50.716036 | 6339504.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 61.649665 | 7706208.12 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.420114 | 209689.28 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 19.738431 | 308412.98 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 34.006100 | 531345.31 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 34.703380 | 542240.31 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 34.798140 | 543720.94 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 21.697445 | 2712180.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 39.399309 | 4924913.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 83.420453 | 10427556.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 84.228867 | 10528608.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 85.949858 | 10743732.25 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.878325 | 138723.83 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 20.119422 | 314365.97 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 28.765027 | 449453.55 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 29.979780 | 468434.06 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 29.602414 | 462537.72 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.006301 | 1375787.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 18.226194 | 2278274.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 55.084608 | 6885576.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 57.920276 | 7240034.50 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 56.192214 | 7024026.75 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 12.443147 | 777696.69 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 6.965637 | 435352.31 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 175.529796 | 10970612.25 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 118.424728 | 7401545.50 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 8.464219 | 529013.69 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 7.086822 | 442926.38 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 87.235284 | 5452205.25 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 74.435495 | 4652218.44 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.017766 | 1110.38 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002163 | 135.19 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.018127 | 1132.94 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002414 | 150.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000100 | 6.25 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.016565 | 1035.31 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.008353 | 522.06 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000150 | 9.38 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.016835 | 1052.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.008923 | 557.69 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000130 | 8.12 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.017586 | 1099.12 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.006149 | 384.31 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000311 | 19.44 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.017957 | 1122.31 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.007491 | 468.19 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000090 | 5.62 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.015793 | 987.06 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003466 | 216.62 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000100 | 6.25 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.016034 | 1002.12 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003555 | 222.19 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `tenferro-direct` is 14.7x faster than the slowest successful cell (`pytorch-cpu`, 18.182 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/norm_fro` (c64, threads=4, shape=`2048x1536`): `tenferro-direct` is 15.5x faster than the slowest successful cell (`pytorch-cpu`, 9.455 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 12.8x faster than the slowest successful cell (`julia-base`, 49.157 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 12.5x faster than the slowest successful cell (`julia-base`, 49.157 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`julia-base`, 35.442 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 10.4x faster than the slowest successful cell (`julia-base`, 35.442 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 11.9x faster than the slowest successful cell (`julia-base`, 59.332 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`julia-base`, 59.332 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=1, shape=`1048576+1048576`): `jax-cpu` is 11.4x faster than the slowest successful cell (`julia-base`, 7.143 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=1, shape=`1048576+1048576`): `pytorch-cpu` is 11.4x faster than the slowest successful cell (`julia-base`, 7.143 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=1, shape=`1048576+1048576`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`julia-base`, 7.143 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=1, shape=`1048576+1048576`): `tenferro-trace` is 10.4x faster than the slowest successful cell (`julia-base`, 7.143 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 21.4x faster than the slowest successful cell (`julia-base`, 6.521 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 23.4x faster than the slowest successful cell (`julia-base`, 6.521 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 23.2x faster than the slowest successful cell (`julia-base`, 6.521 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `jax-cpu` is 12.0x faster than the slowest successful cell (`julia-base`, 7.960 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `pytorch-cpu` is 13.5x faster than the slowest successful cell (`julia-base`, 7.960 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `tenferro-direct` is 12.6x faster than the slowest successful cell (`julia-base`, 7.960 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `tenferro-trace` is 12.7x faster than the slowest successful cell (`julia-base`, 7.960 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `jax-cpu` is 17.0x faster than the slowest successful cell (`julia-base`, 6.551 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `pytorch-cpu` is 26.2x faster than the slowest successful cell (`julia-base`, 6.551 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-direct` is 19.0x faster than the slowest successful cell (`julia-base`, 6.551 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-trace` is 20.9x faster than the slowest successful cell (`julia-base`, 6.551 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 10.9x faster than the slowest successful cell (`julia-base`, 5.829 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 10.8x faster than the slowest successful cell (`julia-base`, 5.829 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 18.4x faster than the slowest successful cell (`julia-base`, 7.199 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 25.1x faster than the slowest successful cell (`julia-base`, 7.199 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 25.5x faster than the slowest successful cell (`julia-base`, 7.199 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 28.1x faster than the slowest successful cell (`julia-base`, 7.199 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 7276.2x faster than the slowest successful cell (`julia-base`, 8.957 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `jax-cpu` is 10.4x faster than the slowest successful cell (`julia-base`, 8.584 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 11.6x faster than the slowest successful cell (`julia-base`, 8.584 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 14.6x faster than the slowest successful cell (`julia-base`, 8.584 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 5292.1x faster than the slowest successful cell (`julia-base`, 8.584 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 12.9x faster than the slowest successful cell (`jax-cpu`, 0.024 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.027 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `pytorch-cpu` is 11.7x faster than the slowest successful cell (`jax-cpu`, 10.819 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 31.6x faster than the slowest successful cell (`jax-cpu`, 10.819 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 29.1x faster than the slowest successful cell (`jax-cpu`, 10.819 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis_contiguous_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 10.4x faster than the slowest successful cell (`tenferro-trace`, 7.706 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 96297.8x faster than the slowest successful cell (`julia-base`, 113.824 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 68429.6x faster than the slowest successful cell (`julia-base`, 110.309 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 105781.7x faster than the slowest successful cell (`julia-base`, 128.207 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 78505.0x faster than the slowest successful cell (`julia-base`, 129.690 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 163830.4x faster than the slowest successful cell (`julia-base`, 177.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 126925.6x faster than the slowest successful cell (`julia-base`, 177.950 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 172.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 116.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 137.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 59.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 164.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 167.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 13622.3 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 136.2x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 10338.5 GB/s at 0.002 ms. The conservative physical lower bound is 0.042 ms, so the cell is 25.8x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 227102.8 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2271.0x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 166523.2 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 416.3x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 221481.4 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2214.8x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 162491.2 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 406.2x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 124160.7 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1241.6x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 95733.0 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 239.3x faster than the bound.
