# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261229_190008/run.yaml`
- Timestamp: `2026-12-29T19:00:08.413866+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261229_190008`.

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

- CSV: `data/results/amd-cpu/cpu/public_api/20261229_190008/cpu_public_api_t1_20261229_190008.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261229_190008/cpu_public_api_t4_20261229_190008.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 1 | `448x448` | 3.802 ± 0.052 | - | 3.821 ± 0.016 | - | 4.629 ± 0.039 | 3.867 ± 0.005 | 3.742 ± 2.229 | - |
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 2.269 ± 0.033 | - | 2.317 ± 0.014 | - | 2.324 ± 0.025 | 3.154 ± 0.065 | 3.780 ± 3.217 | - |
| cpu/complex | `conj` | - | c64 | 1 | `16777216` | 128.244 ± 3.719 | - | 128.192 ± 4.651 | - | 123.797 ± 1.128 | 131.757 ± 1.568 | 146.261 ± 5.540 | 146.285 ± 3.076 |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 42.280 ± 0.475 | - | 41.963 ± 0.799 | - | 42.055 ± 0.954 | 67.112 ± 1.091 | 146.166 ± 2.551 | 62.302 ± 0.672 |
| cpu/complex | `div` | - | c64 | 1 | `8388608` | 108.518 ± 1.805 | - | 115.140 ± 2.616 | - | 94.724 ± 0.456 | 92.314 ± 1.744 | 128.135 ± 0.938 | 133.285 ± 1.639 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 43.915 ± 36.745 | - | 66.091 ± 7.117 | - | 31.543 ± 0.383 | 48.013 ± 1.100 | 126.807 ± 2.012 | 60.214 ± 1.445 |
| cpu/complex | `dot_general` | - | c64 | 1 | `640x640` | 47.639 ± 0.258 | - | 47.764 ± 0.915 | - | 42.630 ± 0.379 | 66.985 ± 0.204 | 46.722 ± 0.273 | - |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 23.325 ± 0.393 | - | 23.253 ± 0.118 | - | 29.125 ± 0.748 | 29.338 ± 0.545 | 23.562 ± 1.879 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 1 | `640x640` | 47.431 ± 0.118 | - | unsupported | - | 43.587 ± 1.043 | 67.595 ± 0.382 | 47.308 ± 5.077 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 23.244 ± 0.204 | - | unsupported | - | 29.361 ± 0.733 | 30.685 ± 0.814 | 27.236 ± 5.245 | - |
| cpu/complex | `eig` | - | c64 | 1 | `112x112` | 7.522 ± 0.041 | - | 7.471 ± 0.027 | - | 11.554 ± 0.031 | 11.879 ± 0.083 | 11.961 ± 0.106 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 10.254 ± 0.320 | - | 8.863 ± 0.029 | - | 13.976 ± 0.015 | 17.451 ± 0.096 | 17.700 ± 0.045 | - |
| cpu/complex | `exp` | - | c64 | 1 | `4194304` | 71.558 ± 0.439 | - | 71.376 ± 0.212 | - | 107.874 ± 1.459 | 104.716 ± 2.102 | 87.323 ± 13.503 | 83.356 ± 1.562 |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 56.648 ± 28.013 | - | 31.104 ± 0.854 | - | 43.168 ± 0.725 | 52.991 ± 0.829 | 84.555 ± 8.894 | 36.365 ± 7.292 |
| cpu/complex | `log` | - | c64 | 1 | `4194304` | 115.598 ± 0.208 | - | 115.691 ± 1.052 | - | 152.986 ± 1.187 | 176.104 ± 1.408 | 162.115 ± 0.749 | 162.826 ± 8.472 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 49.906 ± 3.039 | - | 49.678 ± 0.781 | - | 63.946 ± 1.501 | 73.227 ± 1.727 | 148.361 ± 0.346 | 66.175 ± 7.558 |
| cpu/complex | `mul` | - | c64 | 1 | `8388608` | 74.512 ± 1.866 | - | 74.183 ± 1.311 | - | 69.151 ± 1.514 | 75.200 ± 2.029 | 78.316 ± 0.608 | 78.838 ± 1.744 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 25.332 ± 0.514 | - | 24.957 ± 0.505 | - | 23.922 ± 0.538 | 38.516 ± 1.192 | 77.822 ± 0.747 | 34.717 ± 0.464 |
| cpu/complex | `norm_fro` | - | c64 | 1 | `2048x1536` | 2.425 ± 0.111 | - | 20.743 ± 0.106 | - | 24.175 ± 0.153 | 15.766 ± 0.291 | 4.100 ± 0.009 | - |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.842 ± 0.014 | - | 9.151 ± 0.009 | - | 11.265 ± 0.124 | 2.529 ± 0.316 | 4.251 ± 0.076 | - |
| cpu/complex | `qr` | - | c64 | 1 | `256x256` | 6.119 ± 0.044 | - | 6.074 ± 0.117 | - | 9.994 ± 0.226 | 7.548 ± 0.029 | 8.993 ± 0.333 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 3.714 ± 0.024 | - | 3.858 ± 0.034 | - | 5.627 ± 0.034 | 6.882 ± 0.081 | 7.403 ± 0.243 | - |
| cpu/complex | `solve` | - | c64 | 1 | `384x384,rhs=8` | 4.496 ± 0.049 | - | 4.357 ± 0.012 | - | 5.511 ± 0.043 | 5.056 ± 0.004 | 4.959 ± 0.109 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 3.049 ± 0.092 | - | 3.221 ± 0.029 | - | 3.606 ± 0.030 | 4.626 ± 0.048 | 4.388 ± 0.168 | - |
| cpu/complex | `svd` | - | c64 | 1 | `160x160` | 6.261 ± 0.061 | - | 6.249 ± 0.015 | - | 7.756 ± 0.036 | 5.396 ± 0.021 | 5.427 ± 0.075 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 6.217 ± 0.030 | - | 6.211 ± 0.009 | - | 5.874 ± 0.046 | 6.036 ± 0.114 | 5.825 ± 0.125 | - |
| cpu/complex | `tensordot` | - | c64 | 1 | `640x640` | 47.523 ± 0.276 | - | 47.229 ± 0.217 | - | 42.931 ± 0.125 | 67.170 ± 0.673 | 44.259 ± 0.110 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 23.259 ± 0.061 | - | 23.498 ± 1.474 | - | 28.741 ± 0.040 | 29.476 ± 0.533 | 22.358 ± 0.518 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 1 | `1024x1024` | 49.056 ± 0.272 | - | unsupported | - | 50.726 ± 0.242 | 61.887 ± 2.664 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 22.993 ± 0.077 | - | unsupported | - | 25.200 ± 0.166 | 34.630 ± 0.183 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 1 | `33554432` | 120.066 ± 3.327 | - | 127.357 ± 8.979 | - | 124.835 ± 2.146 | 128.135 ± 0.723 | 142.618 ± 4.944 | 152.645 ± 4.333 |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 41.428 ± 1.308 | - | 41.864 ± 0.454 | - | 41.705 ± 1.790 | 64.907 ± 1.364 | 142.817 ± 6.691 | 69.535 ± 1.130 |
| cpu/elementwise_reduction | `add` | - | f64 | 1 | `33554432` | 134.945 ± 4.049 | - | 132.087 ± 3.705 | - | 138.869 ± 3.286 | 142.954 ± 1.152 | 155.084 ± 4.653 | 171.429 ± 5.314 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 46.599 ± 0.336 | - | 45.352 ± 1.310 | - | 46.627 ± 0.870 | 72.890 ± 1.504 | 154.468 ± 3.216 | 74.061 ± 0.649 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 1 | `4194304` | 28.236 ± 0.299 | - | 28.514 ± 0.075 | - | 77.190 ± 1.217 | 51.937 ± 0.378 | 81.461 ± 9.775 | 85.115 ± 10.074 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 13.241 ± 0.958 | - | 11.313 ± 0.041 | - | 33.110 ± 0.755 | 26.718 ± 0.213 | 81.004 ± 11.378 | 32.341 ± 9.345 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 1 | `8388608` | 10.765 ± 0.503 | - | 10.973 ± 0.307 | - | 37.275 ± 0.671 | 39.994 ± 1.007 | 36.982 ± 9.219 | 42.536 ± 7.826 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 6.999 ± 0.220 | - | 7.227 ± 0.286 | - | 12.868 ± 0.369 | 20.676 ± 0.475 | 45.173 ± 10.568 | 14.217 ± 16.353 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 1 | `33554432` | 24.148 ± 0.420 | - | 24.767 ± 0.451 | - | 56.020 ± 1.122 | 43.232 ± 0.947 | 24.344 ± 0.654 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 13.915 ± 0.566 | - | 14.030 ± 0.252 | - | 19.318 ± 0.220 | 28.602 ± 0.191 | 24.296 ± 0.731 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 1 | `8388608` | 27.712 ± 0.076 | - | 28.140 ± 0.060 | - | 57.291 ± 0.822 | 108.830 ± 0.313 | 67.090 ± 9.310 | 72.334 ± 7.561 |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 11.718 ± 0.021 | - | 11.865 ± 0.052 | - | 22.330 ± 0.417 | 55.298 ± 0.641 | 66.876 ± 9.698 | 29.813 ± 17.045 |
| cpu/elementwise_reduction | `div` | - | f64 | 1 | `33554432` | 160.278 ± 12.773 | - | 134.363 ± 3.614 | - | 134.353 ± 3.551 | 143.877 ± 1.466 | 154.598 ± 3.865 | 164.832 ± 2.755 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 45.668 ± 0.922 | - | 45.299 ± 1.454 | - | 44.980 ± 0.769 | 72.622 ± 1.026 | 156.715 ± 3.887 | 70.925 ± 7.154 |
| cpu/elementwise_reduction | `exp` | - | f64 | 1 | `8388608` | 20.502 ± 0.047 | - | 20.657 ± 0.080 | - | 45.384 ± 0.532 | 41.919 ± 0.540 | 63.220 ± 14.106 | 68.178 ± 14.394 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 8.455 ± 0.128 | - | 8.491 ± 0.022 | - | 16.937 ± 0.356 | 21.790 ± 0.760 | 62.938 ± 13.373 | 27.318 ± 16.562 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 1 | `4194304` | 20.708 ± 0.121 | - | 20.422 ± 0.067 | - | 32.721 ± 0.512 | 28.188 ± 0.182 | 37.845 ± 8.895 | 40.350 ± 10.164 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 8.108 ± 0.007 | - | 8.127 ± 0.010 | - | 12.156 ± 1.179 | 14.127 ± 1.485 | 37.936 ± 9.510 | 16.084 ± 9.606 |
| cpu/elementwise_reduction | `log` | - | f64 | 1 | `8388608` | 25.581 ± 0.069 | - | 25.808 ± 0.147 | - | 51.638 ± 0.208 | 66.001 ± 0.698 | 87.513 ± 13.502 | 90.172 ± 13.874 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 10.507 ± 0.020 | - | 10.729 ± 0.856 | - | 19.608 ± 0.461 | 33.470 ± 0.464 | 83.821 ± 13.797 | 36.688 ± 15.772 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 1 | `4194304` | 13.937 ± 0.045 | - | 13.940 ± 0.115 | - | 32.390 ± 1.885 | 37.370 ± 0.148 | 46.702 ± 8.996 | 50.131 ± 8.878 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 5.905 ± 0.059 | - | 5.933 ± 0.028 | - | 11.956 ± 0.169 | 18.906 ± 0.249 | 46.579 ± 9.391 | 20.587 ± 10.725 |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 1 | `1024x64` | 0.245 ± 0.002 | 0.259 ± 0.000 | unsupported | - | unsupported | 0.490 ± 0.004 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.138 ± 0.002 | 0.149 ± 0.001 | unsupported | - | unsupported | 0.370 ± 0.059 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 1 | `1024x64` | 0.260 ± 0.006 | 0.259 ± 0.009 | unsupported | - | unsupported | 0.537 ± 0.007 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.143 ± 0.002 | 0.157 ± 0.000 | unsupported | - | unsupported | 0.407 ± 0.019 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 1 | `33554432` | 143.397 ± 4.882 | - | 141.124 ± 4.751 | - | 136.154 ± 1.383 | 141.328 ± 2.915 | 159.162 ± 45.776 | 171.381 ± 4.142 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 45.425 ± 0.971 | - | 44.855 ± 1.026 | - | 46.320 ± 0.717 | 72.813 ± 0.301 | 163.950 ± 26.241 | 73.098 ± 3.405 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 1 | `33554432` | 142.223 ± 2.130 | - | 141.736 ± 1.842 | - | 135.781 ± 3.753 | 140.002 ± 0.567 | 158.738 ± 34.968 | 171.647 ± 3.951 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 45.630 ± 0.643 | - | 44.999 ± 0.125 | - | 46.153 ± 0.640 | 86.224 ± 4.463 | 159.437 ± 36.284 | 75.044 ± 1.445 |
| cpu/elementwise_reduction | `mul` | - | f64 | 1 | `33554432` | 132.628 ± 3.472 | - | 136.435 ± 5.568 | - | 136.315 ± 4.277 | 142.026 ± 0.983 | 154.338 ± 24.176 | 171.874 ± 1.494 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 45.712 ± 1.411 | - | 44.745 ± 0.760 | - | 46.080 ± 1.232 | 73.557 ± 0.785 | 151.790 ± 1.485 | 74.665 ± 1.577 |
| cpu/elementwise_reduction | `neg` | - | f64 | 1 | `33554432` | 124.937 ± 5.039 | - | 123.683 ± 3.967 | - | 124.345 ± 1.540 | 127.679 ± 0.804 | 140.256 ± 4.136 | 155.936 ± 3.395 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 41.046 ± 0.439 | - | 41.200 ± 0.860 | - | 41.365 ± 0.615 | 64.962 ± 1.202 | 147.697 ± 3.364 | 66.437 ± 1.266 |
| cpu/elementwise_reduction | `pow` | - | f64 | 1 | `4194304` | 58.501 ± 3.707 | - | 58.504 ± 0.212 | - | 63.201 ± 0.754 | 74.386 ± 0.326 | 126.027 ± 20.196 | 122.516 ± 15.725 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 23.604 ± 0.038 | - | 23.746 ± 0.090 | - | 22.382 ± 0.222 | 37.738 ± 0.421 | 126.897 ± 13.656 | 75.761 ± 20.189 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 1 | `8192x4096` | 12.991 ± 0.372 | - | 13.023 ± 0.306 | - | 12.864 ± 0.454 | 26.617 ± 0.397 | 14.649 ± 0.629 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 6.242 ± 0.088 | - | 6.361 ± 0.215 | - | 6.237 ± 0.176 | 14.354 ± 0.139 | 13.550 ± 0.125 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.479 ± 0.129 | - | 1.473 ± 0.111 | - | 1.208 ± 0.105 | 2.372 ± 0.257 | 1.532 ± 0.137 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.656 ± 0.019 | - | 0.567 ± 0.032 | - | 0.681 ± 0.031 | 1.485 ± 0.112 | 1.563 ± 0.109 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 2.627 ± 0.092 | - | 2.644 ± 0.072 | - | 2.534 ± 0.020 | 2.459 ± 0.030 | 1.534 ± 0.129 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.276 ± 0.051 | - | 1.352 ± 0.079 | - | 1.041 ± 0.029 | 1.363 ± 0.034 | 1.659 ± 0.064 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 1 | `8192x4096` | 13.044 ± 0.180 | - | 12.740 ± 0.161 | - | 12.591 ± 0.304 | 26.538 ± 0.576 | 15.600 ± 1.287 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 6.123 ± 0.245 | - | 6.389 ± 0.222 | - | 6.135 ± 0.255 | 15.129 ± 0.573 | 13.631 ± 0.221 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.564 ± 0.096 | - | 1.626 ± 0.202 | - | 1.318 ± 0.102 | 2.489 ± 0.330 | 1.512 ± 0.065 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.536 ± 0.019 | - | 0.524 ± 0.025 | - | 0.595 ± 0.092 | 1.563 ± 0.108 | 1.527 ± 0.078 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 2.558 ± 0.055 | - | 2.586 ± 0.088 | - | 3.106 ± 0.173 | 2.440 ± 0.050 | 1.619 ± 0.203 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.278 ± 0.037 | - | 1.313 ± 0.034 | - | 1.028 ± 0.019 | 1.360 ± 0.028 | 1.639 ± 0.173 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 1 | `8192x4096` | 11.456 ± 0.270 | - | 11.332 ± 0.088 | - | 11.310 ± 0.324 | 20.316 ± 0.101 | 11.797 ± 0.942 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 6.281 ± 0.147 | - | 6.347 ± 0.172 | - | 6.062 ± 0.118 | 11.280 ± 0.331 | 11.369 ± 0.382 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.186 ± 0.017 | - | 1.198 ± 0.146 | - | 1.067 ± 0.080 | 3.272 ± 0.312 | 1.009 ± 0.106 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.434 ± 0.038 | - | 0.444 ± 0.023 | - | 0.428 ± 0.014 | 1.761 ± 0.299 | 1.135 ± 0.267 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.223 ± 0.081 | - | 1.321 ± 0.074 | - | 2.267 ± 0.087 | 2.017 ± 0.016 | 1.164 ± 0.069 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.594 ± 0.028 | - | 0.670 ± 0.075 | - | 0.971 ± 0.030 | 1.145 ± 0.055 | 1.242 ± 0.094 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 1 | `8192x4096` | 11.264 ± 0.105 | - | 11.305 ± 0.190 | - | 11.795 ± 0.177 | 20.447 ± 0.420 | 12.060 ± 0.259 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 6.243 ± 0.218 | - | 6.503 ± 0.073 | - | 6.245 ± 0.147 | 11.445 ± 0.331 | 11.425 ± 0.360 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.145 ± 0.156 | - | 1.159 ± 0.106 | - | 0.961 ± 0.040 | 3.123 ± 0.249 | 1.156 ± 0.134 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.455 ± 0.065 | - | 0.475 ± 0.026 | - | 0.545 ± 0.076 | 1.755 ± 0.196 | 1.172 ± 0.185 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.293 ± 0.035 | 1.278 ± 0.046 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.390 ± 0.048 | 0.419 ± 0.045 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.390 ± 0.047 | 1.395 ± 0.037 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.593 ± 0.006 | 0.643 ± 0.020 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.386 ± 0.081 | - | 1.313 ± 0.085 | - | 2.158 ± 0.174 | 2.019 ± 0.013 | 1.138 ± 0.058 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.628 ± 0.018 | - | 0.636 ± 0.011 | - | 0.906 ± 0.071 | 1.176 ± 0.063 | 1.264 ± 0.029 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 1 | `8388608` | 37.094 ± 0.213 | - | 39.592 ± 0.234 | - | 56.323 ± 1.071 | 73.489 ± 0.825 | 70.931 ± 15.701 | 79.395 ± 6.543 |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 18.159 ± 0.168 | - | 18.193 ± 0.192 | - | 20.922 ± 0.866 | 37.825 ± 0.973 | 77.185 ± 11.538 | 42.651 ± 11.001 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 1 | `33554432` | 147.289 ± 1.136 | - | 144.767 ± 3.265 | - | 149.838 ± 1.338 | 249.984 ± 2.593 | 264.953 ± 3.504 | 267.770 ± 33.091 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 47.680 ± 0.612 | - | 47.267 ± 0.332 | - | 48.510 ± 0.474 | 127.047 ± 1.338 | 264.991 ± 2.411 | 114.139 ± 35.358 |
| cpu/elementwise_reduction | `select` | - | f64 | 1 | `33554432` | 142.224 ± 2.791 | - | 139.972 ± 3.375 | - | 153.420 ± 2.432 | 154.179 ± 2.496 | 157.677 ± 27.434 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 48.305 ± 1.150 | - | 47.344 ± 0.258 | - | 53.838 ± 1.726 | 81.881 ± 1.320 | 160.499 ± 21.791 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 1 | `33554432` | 128.950 ± 3.147 | - | 127.729 ± 2.433 | - | 129.012 ± 1.150 | 128.805 ± 0.339 | 145.616 ± 3.296 | 152.167 ± 1.220 |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 41.415 ± 0.369 | - | 40.787 ± 0.320 | - | 42.671 ± 1.207 | 67.619 ± 1.999 | 146.577 ± 1.418 | 67.221 ± 0.770 |
| cpu/elementwise_reduction | `sin` | - | f64 | 1 | `8388608` | 24.396 ± 0.076 | - | 24.888 ± 0.084 | - | 58.601 ± 2.486 | 108.254 ± 0.545 | 64.509 ± 14.056 | 69.440 ± 8.609 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 10.193 ± 0.082 | - | 10.399 ± 0.070 | - | 23.196 ± 0.289 | 54.414 ± 0.584 | 64.321 ± 10.038 | 38.986 ± 11.784 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 1 | `33554432` | 136.829 ± 0.972 | - | 135.583 ± 3.665 | - | 190.579 ± 1.660 | 136.807 ± 3.146 | 216.160 ± 2.825 | 222.593 ± 0.754 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 45.075 ± 1.294 | - | 44.969 ± 0.184 | - | 69.521 ± 0.964 | 69.397 ± 1.316 | 221.311 ± 1.309 | 96.502 ± 29.964 |
| cpu/elementwise_reduction | `sub` | - | f64 | 1 | `33554432` | 131.689 ± 3.747 | - | 133.431 ± 3.623 | - | 138.724 ± 2.176 | 142.654 ± 1.890 | 152.799 ± 4.356 | 171.239 ± 5.952 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 46.316 ± 0.865 | - | 44.982 ± 0.642 | - | 46.799 ± 0.982 | 74.252 ± 0.550 | 153.858 ± 2.774 | 71.819 ± 12.744 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 1 | `8388608` | 51.318 ± 0.120 | - | 51.866 ± 0.132 | - | 77.119 ± 0.795 | 40.121 ± 0.353 | 79.913 ± 17.155 | 88.395 ± 15.479 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 20.445 ± 0.036 | - | 20.603 ± 0.809 | - | 28.909 ± 0.300 | 21.239 ± 0.188 | 92.341 ± 16.500 | 34.423 ± 13.727 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 1 | `33554432` | 136.278 ± 3.754 | 139.813 ± 3.124 | unsupported | - | 154.772 ± 8.388 | 151.438 ± 1.729 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 47.857 ± 0.437 | 47.613 ± 9.001 | unsupported | - | 53.172 ± 1.279 | 81.872 ± 1.342 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 1 | `1048576+1048576` | 0.948 ± 0.058 | - | 1.059 ± 0.192 | - | 0.854 ± 0.016 | 0.860 ± 0.055 | 7.677 ± 4.116 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.366 ± 0.029 | - | 0.407 ± 0.037 | - | 0.374 ± 0.060 | 1.044 ± 0.110 | 7.870 ± 3.953 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 1 | `4194304 -> 2097152` | 1.143 ± 0.211 | - | 1.007 ± 0.162 | - | 0.968 ± 0.039 | 0.939 ± 0.304 | 7.749 ± 4.074 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.465 ± 0.068 | - | 0.458 ± 0.038 | - | 0.370 ± 0.044 | 0.619 ± 0.180 | 8.297 ± 3.804 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 1 | `2097152` | 1.346 ± 0.079 | - | unsupported | - | 1.449 ± 0.226 | 1.397 ± 0.135 | 8.308 ± 4.062 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.603 ± 0.082 | - | unsupported | - | 0.798 ± 0.069 | 1.229 ± 0.135 | 8.733 ± 8.689 | - |
| cpu/indexing_layout | `gather` | - | f64 | 1 | `262144` | 0.465 ± 0.023 | - | 0.438 ± 0.016 | - | 0.685 ± 0.016 | 0.440 ± 0.024 | 1.240 ± 0.123 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.396 ± 0.080 | - | 0.386 ± 0.030 | - | 0.358 ± 0.016 | 0.487 ± 0.026 | 1.272 ± 0.023 | - |
| cpu/indexing_layout | `pad` | - | f64 | 1 | `2097152` | 1.027 ± 0.171 | - | 0.984 ± 0.239 | - | 1.328 ± 0.279 | 1.049 ± 0.039 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.403 ± 0.092 | - | 0.395 ± 0.099 | - | 0.626 ± 0.057 | 0.725 ± 0.106 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 1 | `2097152` | 1.084 ± 0.162 | - | 0.906 ± 0.143 | - | 0.882 ± 0.073 | 0.832 ± 0.111 | 1.676 ± 11.658 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.342 ± 0.061 | - | 0.390 ± 0.089 | - | 0.352 ± 0.068 | 0.518 ± 0.067 | 8.461 ± 8.857 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 1 | `262144` | 0.831 ± 0.018 | - | 0.838 ± 0.035 | - | 0.519 ± 0.015 | 0.509 ± 0.036 | 1.423 ± 0.149 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 1.122 ± 0.012 | - | 0.884 ± 0.018 | - | 0.643 ± 0.018 | 0.517 ± 0.030 | 1.509 ± 0.103 | - |
| cpu/indexing_layout | `slice` | - | f64 | 1 | `4194304 -> 2096128` | 1.801 ± 0.049 | - | 0.001 ± 0.000 | - | 1.948 ± 0.080 | 1.855 ± 0.273 | 9.323 ± 4.283 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.807 ± 0.133 | - | 0.001 ± 0.000 | - | 0.895 ± 0.178 | 1.224 ± 0.156 | 9.871 ± 4.829 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x2x2` | 0.096 ± 0.001 | - | 0.097 ± 0.001 | - | 0.075 ± 0.002 | 0.109 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x4x4` | 0.155 ± 0.001 | - | 0.157 ± 0.001 | - | 0.127 ± 0.009 | 0.149 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x8x8` | 0.273 ± 0.009 | - | 0.280 ± 0.013 | - | 0.279 ± 0.009 | 0.318 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x128x128` | 0.046 ± 0.002 | - | 0.049 ± 0.001 | - | 0.147 ± 0.002 | 0.144 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.003 | 0.013 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.029 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x128x128` | 0.361 ± 0.011 | - | 0.370 ± 0.012 | - | 1.153 ± 0.007 | 0.682 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x32x32` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | - | 0.038 ± 0.001 | 0.069 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.097 ± 0.002 | - | 0.099 ± 0.001 | - | 0.085 ± 0.000 | 0.087 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.157 ± 0.001 | - | 0.159 ± 0.020 | - | 0.124 ± 0.002 | 0.154 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.279 ± 0.010 | - | 0.279 ± 0.016 | - | 0.339 ± 0.013 | 0.355 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.056 ± 0.001 | - | 0.058 ± 0.000 | - | 0.177 ± 0.004 | 0.128 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.000 | 0.024 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.002 | - | 0.003 ± 0.000 | - | 0.010 ± 0.001 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.001 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.015 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.223 ± 0.022 | - | 0.235 ± 0.019 | - | 1.391 ± 0.036 | 1.168 ± 1.105 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | - | 0.059 ± 0.004 | 0.086 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.016 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x2x2` | 0.609 ± 0.019 | - | 0.610 ± 0.009 | - | 0.720 ± 0.006 | 0.885 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x4x4` | 2.070 ± 0.020 | - | 2.071 ± 0.019 | - | 2.150 ± 0.003 | 2.696 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x8x8` | 6.423 ± 0.018 | - | 6.439 ± 0.038 | - | 6.521 ± 0.010 | 8.934 ± 3.461 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x128x128` | 1.626 ± 0.014 | - | 1.623 ± 0.011 | - | 3.221 ± 0.012 | 2.723 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x32x32` | 0.078 ± 0.002 | - | 0.081 ± 0.009 | - | 0.121 ± 0.006 | 0.195 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.001 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.016 ± 0.001 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.001 | 0.030 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.015 ± 0.000 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x8x8` | 0.020 ± 0.000 | - | 0.024 ± 0.004 | - | 0.029 ± 0.002 | 0.068 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.001 | 0.026 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x4x4` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | - | 0.017 ± 0.001 | 0.041 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x8x8` | 0.027 ± 0.000 | - | 0.029 ± 0.000 | - | 0.036 ± 0.002 | 0.076 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x128x128` | 12.886 ± 0.088 | - | 12.910 ± 0.117 | - | 25.623 ± 0.142 | 20.517 ± 0.238 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.014 ± 0.000 | 0.037 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x32x32` | 0.608 ± 0.011 | - | 0.616 ± 0.011 | - | 0.873 ± 0.006 | 1.000 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x4x4` | 0.018 ± 0.000 | - | 0.021 ± 0.000 | - | 0.026 ± 0.001 | 0.045 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x8x8` | 0.051 ± 0.000 | - | 0.054 ± 0.002 | - | 0.060 ± 0.001 | 0.131 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.613 ± 0.019 | - | 0.611 ± 0.011 | - | 0.729 ± 0.426 | 0.953 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.869 ± 0.005 | - | 0.902 ± 0.007 | - | 2.134 ± 0.020 | 2.245 ± 0.187 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 2.476 ± 0.011 | - | 2.500 ± 0.013 | - | 9.288 ± 0.022 | 6.025 ± 0.204 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 1.607 ± 0.008 | - | 1.631 ± 0.011 | - | 2.256 ± 0.045 | 6.443 ± 6.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.001 | 0.023 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.077 ± 0.001 | - | 0.081 ± 0.001 | - | 0.178 ± 0.006 | 0.172 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.004 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.016 ± 0.001 | 0.034 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.016 ± 0.001 | 0.039 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.021 ± 0.001 | - | 0.023 ± 0.000 | - | 0.029 ± 0.003 | 0.085 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.018 ± 0.003 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.010 ± 0.001 | - | 0.013 ± 0.000 | - | 0.018 ± 0.001 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.027 ± 0.001 | - | 0.029 ± 0.000 | - | 0.035 ± 0.000 | 0.093 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 5.862 ± 0.155 | - | 5.945 ± 0.036 | - | 17.517 ± 0.159 | 28.923 ± 6.463 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.022 ± 0.001 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.261 ± 0.011 | - | 0.300 ± 0.016 | - | 1.270 ± 0.014 | 1.391 ± 1.975 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.018 ± 0.000 | - | 0.021 ± 0.003 | - | 0.026 ± 0.001 | 0.044 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.052 ± 0.002 | - | 0.054 ± 0.000 | - | 0.060 ± 0.001 | 0.128 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x2x2` | 0.555 ± 0.016 | - | 0.556 ± 0.009 | - | 0.520 ± 0.009 | 0.473 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x4x4` | 1.866 ± 0.005 | - | 1.871 ± 0.020 | - | 1.958 ± 0.041 | 1.941 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x8x8` | 5.947 ± 0.030 | - | 5.949 ± 0.016 | - | 5.704 ± 0.085 | 6.436 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x128x128` | 0.898 ± 0.015 | - | 0.908 ± 0.010 | - | 1.334 ± 0.013 | 1.470 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x32x32` | 0.074 ± 0.004 | - | 0.077 ± 0.001 | - | 0.088 ± 0.002 | 0.129 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.015 ± 0.001 | 0.034 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.022 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x4x4` | 0.007 ± 0.001 | - | 0.010 ± 0.000 | - | 0.014 ± 0.001 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x8x8` | 0.019 ± 0.000 | - | 0.022 ± 0.002 | - | 0.027 ± 0.003 | 0.052 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | - | 0.016 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x8x8` | 0.025 ± 0.000 | - | 0.028 ± 0.000 | - | 0.031 ± 0.001 | 0.057 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x128x128` | 7.007 ± 0.104 | - | 7.031 ± 0.090 | - | 10.533 ± 0.183 | 11.229 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x32x32` | 0.580 ± 0.014 | - | 0.585 ± 0.013 | - | 0.628 ± 0.007 | 0.736 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x4x4` | 0.016 ± 0.000 | - | 0.019 ± 0.000 | - | 0.023 ± 0.000 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x8x8` | 0.048 ± 0.000 | - | 0.051 ± 0.001 | - | 0.053 ± 0.002 | 0.091 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.556 ± 0.019 | - | 0.565 ± 0.009 | - | 0.799 ± 0.079 | 0.430 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 1.891 ± 0.008 | - | 1.870 ± 0.008 | - | 1.956 ± 0.048 | 1.293 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 2.208 ± 0.007 | - | 2.235 ± 0.015 | - | 8.508 ± 0.031 | 3.729 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 0.883 ± 0.010 | - | 0.878 ± 0.005 | - | 1.175 ± 0.040 | 1.820 ± 0.200 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.001 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.074 ± 0.003 | - | 0.077 ± 0.004 | - | 0.136 ± 0.008 | 0.136 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.014 ± 0.003 | 0.037 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.004 ± 0.005 | - | 0.006 ± 0.000 | - | 0.015 ± 0.001 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.013 ± 0.007 | - | 0.010 ± 0.000 | - | 0.014 ± 0.001 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | 0.022 ± 0.000 | - | 0.026 ± 0.001 | 0.042 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.015 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | - | 0.017 ± 0.001 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.025 ± 0.000 | - | 0.027 ± 0.000 | - | 0.031 ± 0.001 | 0.047 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 3.043 ± 0.008 | - | 3.086 ± 0.020 | - | 9.237 ± 0.542 | 14.049 ± 0.996 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.018 ± 0.001 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.225 ± 0.004 | - | 0.265 ± 0.013 | - | 0.923 ± 0.002 | 0.457 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.016 ± 0.006 | - | 0.019 ± 0.000 | - | 0.023 ± 0.000 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.048 ± 0.000 | - | 0.054 ± 0.023 | - | 0.053 ± 0.001 | 0.090 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x2x2` | 0.420 ± 0.016 | - | 0.421 ± 0.011 | - | 0.235 ± 0.005 | 0.439 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x4x4` | 1.357 ± 0.007 | - | 1.362 ± 0.010 | - | 0.948 ± 0.003 | 1.940 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x8x8` | 3.804 ± 0.034 | - | 3.805 ± 0.007 | - | 2.895 ± 0.010 | 6.420 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x128x128` | 0.621 ± 0.012 | - | 0.625 ± 0.008 | - | 0.553 ± 0.014 | 1.458 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x32x32` | 0.045 ± 0.001 | - | 0.046 ± 0.000 | - | 0.040 ± 0.001 | 0.127 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.001 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x8x8` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.020 ± 0.000 | 0.035 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.020 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x8x8` | 0.016 ± 0.000 | - | 0.018 ± 0.001 | - | 0.021 ± 0.001 | 0.052 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x128x128` | 4.901 ± 0.017 | - | 4.911 ± 0.034 | - | 4.303 ± 0.030 | 11.061 ± 0.199 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.021 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x32x32` | 0.339 ± 0.011 | - | 0.341 ± 0.011 | - | 0.246 ± 0.013 | 0.734 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.017 ± 0.000 | 0.038 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x8x8` | 0.031 ± 0.000 | - | 0.033 ± 0.000 | - | 0.032 ± 0.004 | 0.093 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.422 ± 0.010 | - | 0.431 ± 0.012 | - | 0.397 ± 0.013 | 0.468 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 1.368 ± 0.008 | - | 1.372 ± 0.007 | - | 0.952 ± 0.044 | 1.870 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 1.389 ± 0.013 | - | 1.420 ± 0.010 | - | 3.686 ± 0.008 | 3.702 ± 0.069 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.615 ± 0.008 | - | 0.619 ± 0.010 | - | 0.697 ± 0.007 | 1.832 ± 0.242 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | - | 0.014 ± 0.003 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.045 ± 0.007 | - | 0.047 ± 0.000 | - | 0.055 ± 0.003 | 0.166 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.001 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.015 ± 0.002 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.019 ± 0.004 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.019 ± 0.001 | 0.034 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.020 ± 0.003 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.017 ± 0.009 | - | 0.018 ± 0.000 | - | 0.022 ± 0.001 | 0.042 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.799 ± 0.008 | - | 1.820 ± 0.013 | - | 5.237 ± 0.033 | 13.733 ± 2.336 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.017 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.133 ± 0.006 | - | 0.167 ± 0.002 | - | 0.318 ± 0.016 | 0.447 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.024 ± 0.001 | 0.030 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.031 ± 0.000 | - | 0.033 ± 0.000 | - | 0.032 ± 0.000 | 0.100 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x2x2` | 0.147 ± 0.001 | - | 0.149 ± 0.014 | - | 0.188 ± 0.004 | 0.146 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x4x4` | 0.300 ± 0.013 | - | 0.310 ± 0.013 | - | 0.254 ± 0.016 | 0.226 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x8x8` | 0.744 ± 0.009 | - | 0.751 ± 0.015 | - | 0.543 ± 0.012 | 0.611 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x128x128` | 0.128 ± 0.006 | - | 0.130 ± 0.002 | - | 0.174 ± 0.005 | 0.228 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.014 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x32x32` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.025 ± 0.001 | 0.078 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.014 ± 0.001 | 0.023 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x64x24` | 0.012 ± 0.001 | - | 0.014 ± 0.000 | - | 0.029 ± 0.001 | 0.059 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.014 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.004 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.001 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.018 ± 0.000 | 0.066 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.000 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.009 | - | 0.018 ± 0.000 | 0.067 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x128x128` | 0.963 ± 0.022 | - | 0.974 ± 0.003 | - | 1.295 ± 0.013 | 1.245 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x32x32` | 0.062 ± 0.000 | - | 0.066 ± 0.000 | - | 0.088 ± 0.001 | 0.123 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.017 ± 0.001 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x8x8` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.020 ± 0.000 | 0.072 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.150 ± 0.134 | - | 0.198 ± 0.121 | - | 0.176 ± 0.028 | 0.137 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.295 ± 0.017 | - | 0.299 ± 0.023 | - | 0.238 ± 0.013 | 0.198 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.341 ± 0.014 | - | 0.364 ± 0.013 | - | 0.378 ± 0.020 | 0.639 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.204 ± 0.003 | - | 0.180 ± 0.006 | - | 0.226 ± 0.004 | 0.223 ± 0.061 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.023 ± 0.004 | 0.022 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.038 ± 0.009 | 0.038 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.005 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.012 ± 0.000 | - | 0.015 ± 0.000 | - | 0.043 ± 0.001 | 0.043 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.025 ± 0.004 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.027 ± 0.004 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.001 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.029 ± 0.004 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.004 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.001 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.028 ± 0.001 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.489 ± 0.010 | - | 0.527 ± 0.014 | - | 0.702 ± 0.023 | 1.017 ± 0.077 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.002 | - | 0.027 ± 0.000 | 0.022 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.062 ± 0.000 | - | 0.066 ± 0.002 | - | 0.078 ± 0.002 | 0.188 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.028 ± 0.000 | 0.018 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.031 ± 0.003 | 0.023 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x2x2` | 0.278 ± 0.011 | - | 0.280 ± 0.011 | - | 0.232 ± 0.032 | 0.325 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x4x4` | 0.658 ± 0.013 | - | 0.667 ± 0.011 | - | 0.531 ± 0.009 | 0.862 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x8x8` | 1.599 ± 0.009 | - | 1.607 ± 0.015 | - | 1.361 ± 0.009 | 2.341 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x128x128` | 0.285 ± 0.011 | - | 0.294 ± 0.011 | - | 0.589 ± 0.012 | 0.628 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x32x32` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | - | 0.026 ± 0.000 | 0.095 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x64x24` | 0.014 ± 0.000 | - | 0.017 ± 0.000 | - | 0.029 ± 0.001 | 0.067 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.009 ± 0.000 | 0.030 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.007 ± 0.000 | 0.028 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.011 ± 0.000 | 0.030 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x128x128` | 2.286 ± 0.013 | - | 2.309 ± 0.033 | - | 4.378 ± 0.010 | 4.680 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.048 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x32x32` | 0.119 ± 0.002 | - | 0.122 ± 0.002 | - | 0.175 ± 0.003 | 0.246 ± 0.067 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.010 ± 0.003 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x8x8` | 0.014 ± 0.000 | - | 0.017 ± 0.000 | - | 0.016 ± 0.000 | 0.038 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.280 ± 0.010 | - | 0.284 ± 0.009 | - | 0.321 ± 0.014 | 0.322 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.666 ± 0.018 | - | 0.666 ± 0.025 | - | 0.766 ± 0.002 | 0.887 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.645 ± 0.012 | - | 0.676 ± 0.015 | - | 2.033 ± 0.005 | 1.345 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.290 ± 0.012 | - | 0.292 ± 0.011 | - | 0.513 ± 0.020 | 0.995 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.001 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.018 ± 0.000 | - | 0.020 ± 0.001 | - | 0.044 ± 0.001 | 0.056 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.014 ± 0.002 | - | 0.017 ± 0.000 | - | 0.047 ± 0.001 | 0.049 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.001 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.007 ± 0.002 | - | 0.009 ± 0.000 | - | 0.016 ± 0.001 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.004 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.013 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.018 ± 0.000 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 1.134 ± 0.015 | - | 1.151 ± 0.020 | - | 3.769 ± 0.020 | 7.248 ± 0.995 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.064 ± 0.000 | - | 0.098 ± 0.002 | - | 0.290 ± 0.010 | 0.207 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.016 ± 0.002 | 0.026 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.014 ± 0.000 | - | 0.017 ± 0.000 | - | 0.026 ± 0.000 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.211 ± 0.002 | - | 0.173 ± 0.001 | - | 0.099 ± 0.006 | 0.292 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.327 ± 0.009 | - | 0.282 ± 0.014 | - | 0.140 ± 0.002 | 0.359 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.883 ± 0.007 | - | 0.802 ± 0.003 | - | 0.406 ± 0.013 | 0.784 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x128x128,rhs=1` | 0.100 ± 0.002 | - | 0.142 ± 0.012 | - | 0.147 ± 0.002 | 0.181 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.018 ± 0.001 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x32x32,rhs=1` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | - | 0.030 ± 0.001 | 0.076 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.018 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.000 | 0.024 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.001 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.020 ± 0.001 | 0.022 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.005 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.001 | 0.021 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.020 ± 0.001 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x128x128,rhs=1` | 0.713 ± 0.011 | - | 0.728 ± 0.009 | - | 1.020 ± 0.004 | 1.009 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x32x32,rhs=1` | 0.051 ± 0.000 | - | 0.074 ± 0.001 | - | 0.083 ± 0.002 | 0.123 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x4x4,rhs=1` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.019 ± 0.003 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x8x8,rhs=1` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.022 ± 0.001 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.211 ± 0.002 | - | 0.183 ± 0.008 | - | 0.132 ± 0.002 | 0.265 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.323 ± 0.010 | - | 0.284 ± 0.010 | - | 0.173 ± 0.001 | 0.371 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.398 ± 0.019 | - | 0.385 ± 0.013 | - | 0.380 ± 0.017 | 0.848 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.148 ± 0.002 | - | 0.188 ± 0.032 | - | 0.200 ± 0.005 | 0.172 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.026 ± 0.004 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | - | 0.046 ± 0.003 | 0.038 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.027 ± 0.004 | 0.016 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.027 ± 0.004 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.003 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.003 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.030 ± 0.004 | 0.028 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.001 | 0.018 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.027 ± 0.004 | 0.032 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.030 ± 0.003 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.360 ± 0.013 | - | 0.406 ± 0.014 | - | 0.580 ± 0.022 | 0.753 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.029 ± 0.004 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.051 ± 0.000 | - | 0.074 ± 0.001 | - | 0.074 ± 0.008 | 0.162 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.031 ± 0.003 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.033 ± 0.004 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x2x2` | 1.284 ± 0.107 | - | 1.266 ± 0.006 | - | 1.488 ± 0.009 | 2.044 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x4x4` | 3.614 ± 0.017 | - | 3.628 ± 0.023 | - | 5.133 ± 0.034 | 5.095 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x8x8` | 10.286 ± 0.018 | - | 10.206 ± 0.083 | - | 15.915 ± 0.024 | 14.660 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x128x128` | 3.888 ± 0.028 | - | 3.918 ± 0.022 | - | 5.578 ± 0.016 | 4.141 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.010 | - | 0.014 ± 0.003 | 0.031 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x32x32` | 0.157 ± 0.011 | - | 0.158 ± 0.013 | - | 0.234 ± 0.015 | 0.253 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.019 ± 0.006 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x64x24` | 0.125 ± 0.001 | - | 0.127 ± 0.009 | - | 0.210 ± 0.016 | 0.251 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x8x8` | 0.012 ± 0.000 | - | 0.016 ± 0.000 | - | 0.032 ± 0.001 | 0.045 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.018 ± 0.001 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x4x4` | 0.013 ± 0.001 | - | 0.016 ± 0.000 | - | 0.029 ± 0.001 | 0.043 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x8x8` | 0.032 ± 0.002 | - | 0.035 ± 0.000 | - | 0.065 ± 0.005 | 0.139 ± 0.058 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x2x2` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.019 ± 0.001 | 0.036 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x4x4` | 0.017 ± 0.000 | - | 0.020 ± 0.005 | - | 0.035 ± 0.006 | 0.050 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x8x8` | 0.042 ± 0.003 | - | 0.045 ± 0.000 | - | 0.079 ± 0.004 | 0.091 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x128x128` | 31.062 ± 0.056 | - | 31.354 ± 0.174 | - | 44.439 ± 0.141 | 32.893 ± 0.349 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x2x2` | 0.012 ± 0.000 | - | 0.015 ± 0.000 | - | 0.025 ± 0.001 | 0.042 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x32x32` | 1.219 ± 0.032 | - | 1.193 ± 0.004 | - | 1.641 ± 0.010 | 1.532 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x4x4` | 0.031 ± 0.000 | - | 0.034 ± 0.000 | - | 0.056 ± 0.004 | 0.075 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x8x8` | 0.081 ± 0.000 | - | 0.084 ± 0.000 | - | 0.140 ± 0.007 | 0.161 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 1.247 ± 0.007 | - | 1.251 ± 0.009 | - | 1.507 ± 0.010 | 2.049 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 1.499 ± 0.013 | - | 1.544 ± 0.040 | - | 5.111 ± 0.035 | 2.754 ± 0.492 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 4.165 ± 0.004 | - | 4.214 ± 0.019 | - | 18.618 ± 0.035 | 7.564 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 3.896 ± 0.015 | - | 3.899 ± 0.019 | - | 4.639 ± 0.050 | 5.073 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.018 ± 0.001 | 0.028 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.153 ± 0.006 | - | 0.157 ± 0.003 | - | 0.331 ± 0.021 | 0.276 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.019 ± 0.001 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.123 ± 0.015 | - | 0.127 ± 0.004 | - | 0.286 ± 0.014 | 0.221 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.013 ± 0.000 | - | 0.016 ± 0.001 | - | 0.031 ± 0.002 | 0.048 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.025 ± 0.004 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.013 ± 0.000 | - | 0.017 ± 0.001 | - | 0.030 ± 0.001 | 0.053 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.032 ± 0.000 | - | 0.035 ± 0.003 | - | 0.062 ± 0.005 | 0.074 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.026 ± 0.002 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.017 ± 0.000 | - | 0.020 ± 0.000 | - | 0.034 ± 0.001 | 0.047 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.042 ± 0.000 | - | 0.046 ± 0.001 | - | 0.079 ± 0.004 | 0.087 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 14.831 ± 0.092 | - | 14.768 ± 0.157 | - | 36.431 ± 0.086 | 63.993 ± 34.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.012 ± 0.000 | - | 0.015 ± 0.000 | - | 0.038 ± 0.003 | 0.041 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.542 ± 0.013 | - | 0.576 ± 0.013 | - | 2.347 ± 0.016 | 0.773 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.031 ± 0.000 | - | 0.034 ± 0.000 | - | 0.055 ± 0.002 | 0.068 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.081 ± 0.003 | - | 0.084 ± 0.004 | - | 0.139 ± 0.005 | 0.182 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x2x2` | 1.035 ± 0.003 | - | 1.044 ± 0.008 | - | 1.101 ± 0.004 | 1.300 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x4x4` | 2.833 ± 0.012 | - | 2.851 ± 0.006 | - | 4.362 ± 0.037 | 4.018 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x8x8` | 8.572 ± 0.020 | - | 8.600 ± 0.011 | - | 13.853 ± 0.082 | 12.230 ± 0.975 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x128x128` | 1.952 ± 0.022 | - | 1.937 ± 0.001 | - | 2.475 ± 0.009 | 2.391 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.001 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x32x32` | 0.121 ± 0.001 | - | 0.123 ± 0.007 | - | 0.168 ± 0.008 | 0.193 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.018 ± 0.001 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x64x24` | 0.082 ± 0.005 | - | 0.086 ± 0.005 | - | 0.138 ± 0.010 | 0.165 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x8x8` | 0.011 ± 0.001 | - | 0.014 ± 0.000 | - | 0.029 ± 0.002 | 0.039 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.003 | - | 0.016 ± 0.001 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x4x4` | 0.011 ± 0.000 | - | 0.014 ± 0.000 | - | 0.027 ± 0.001 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x8x8` | 0.027 ± 0.000 | - | 0.030 ± 0.003 | - | 0.054 ± 0.003 | 0.062 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.017 ± 0.000 | 0.035 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x4x4` | 0.014 ± 0.000 | - | 0.017 ± 0.000 | - | 0.031 ± 0.000 | 0.043 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x8x8` | 0.035 ± 0.000 | - | 0.038 ± 0.001 | - | 0.065 ± 0.001 | 0.073 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x128x128` | 15.598 ± 0.100 | - | 15.341 ± 0.145 | - | 19.362 ± 0.431 | 18.603 ± 0.101 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x2x2` | 0.011 ± 0.001 | - | 0.013 ± 0.000 | - | 0.020 ± 0.007 | 0.042 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x32x32` | 0.949 ± 0.004 | - | 0.931 ± 0.005 | - | 1.157 ± 0.014 | 1.129 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x4x4` | 0.025 ± 0.001 | - | 0.028 ± 0.000 | - | 0.047 ± 0.001 | 0.058 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x8x8` | 0.069 ± 0.001 | - | 0.072 ± 0.000 | - | 0.117 ± 0.003 | 0.135 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 1.037 ± 0.005 | - | 1.042 ± 0.003 | - | 1.052 ± 0.018 | 1.334 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 2.848 ± 0.023 | - | 2.852 ± 0.009 | - | 4.298 ± 0.012 | 2.117 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 3.390 ± 0.013 | - | 3.526 ± 0.013 | - | 16.716 ± 0.115 | 6.285 ± 0.169 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 1.941 ± 0.011 | - | 1.926 ± 0.010 | - | 2.784 ± 0.013 | 3.103 ± 0.914 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.003 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.119 ± 0.003 | - | 0.124 ± 0.001 | - | 0.258 ± 0.022 | 0.175 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.017 ± 0.001 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.082 ± 0.009 | - | 0.087 ± 0.001 | - | 0.199 ± 0.017 | 0.182 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.011 ± 0.000 | - | 0.014 ± 0.000 | - | 0.027 ± 0.001 | 0.046 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.021 ± 0.002 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.011 ± 0.000 | - | 0.014 ± 0.000 | - | 0.026 ± 0.001 | 0.041 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.027 ± 0.000 | - | 0.030 ± 0.000 | - | 0.052 ± 0.003 | 0.069 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.007 ± 0.000 | - | 0.011 ± 0.005 | - | 0.025 ± 0.007 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.014 ± 0.000 | - | 0.017 ± 0.000 | - | 0.030 ± 0.003 | 0.043 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.035 ± 0.000 | - | 0.039 ± 0.000 | - | 0.064 ± 0.001 | 0.083 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 6.997 ± 0.064 | - | 7.035 ± 0.024 | - | 21.786 ± 0.198 | 24.011 ± 2.421 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.011 ± 0.007 | - | 0.013 ± 0.000 | - | 0.031 ± 0.003 | 0.037 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.379 ± 0.015 | - | 0.416 ± 0.011 | - | 1.786 ± 0.015 | 0.579 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.025 ± 0.000 | - | 0.028 ± 0.000 | - | 0.046 ± 0.001 | 0.059 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.069 ± 0.003 | - | 0.072 ± 0.003 | - | 0.117 ± 0.003 | 0.154 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x2x2` | 0.614 ± 0.010 | - | unsupported | - | 0.355 ± 0.015 | 0.782 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x4x4` | 2.055 ± 0.413 | - | unsupported | - | 1.926 ± 0.003 | 2.726 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x8x8` | 5.426 ± 0.017 | - | unsupported | - | 5.304 ± 0.010 | 6.804 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x128x128` | 1.153 ± 0.014 | - | unsupported | - | 1.150 ± 0.010 | 1.103 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.009 ± 0.001 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x32x32` | 0.052 ± 0.001 | - | unsupported | - | 0.063 ± 0.003 | 0.077 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.012 ± 0.000 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x64x24` | 0.038 ± 0.000 | - | unsupported | - | 0.056 ± 0.005 | 0.074 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.015 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.016 ± 0.000 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x8x8` | 0.017 ± 0.000 | - | unsupported | - | 0.027 ± 0.001 | 0.046 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.011 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.017 ± 0.001 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x8x8` | 0.022 ± 0.000 | - | unsupported | - | 0.032 ± 0.004 | 0.045 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x128x128` | 9.115 ± 0.025 | - | unsupported | - | 8.928 ± 0.144 | 8.660 ± 0.130 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | unsupported | - | 0.012 ± 0.000 | 0.022 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x32x32` | 0.407 ± 0.009 | - | unsupported | - | 0.424 ± 0.013 | 0.495 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x4x4` | 0.017 ± 0.000 | - | unsupported | - | 0.025 ± 0.000 | 0.039 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x8x8` | 0.043 ± 0.001 | - | unsupported | - | 0.052 ± 0.001 | 0.072 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.619 ± 0.009 | - | unsupported | - | 0.581 ± 0.014 | 0.769 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 1.983 ± 0.015 | - | unsupported | - | 1.917 ± 0.005 | 1.422 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.947 ± 0.005 | - | unsupported | - | 7.670 ± 0.011 | 3.548 ± 0.176 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 1.367 ± 0.332 | - | unsupported | - | 1.459 ± 0.016 | 1.425 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.014 ± 0.002 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.071 ± 0.002 | - | unsupported | - | 0.087 ± 0.023 | 0.078 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | - | 0.018 ± 0.006 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.052 ± 0.003 | - | unsupported | - | 0.079 ± 0.004 | 0.090 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.015 ± 0.002 | 0.031 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.016 ± 0.005 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.023 ± 0.002 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.018 ± 0.000 | - | unsupported | - | 0.026 ± 0.001 | 0.044 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.015 ± 0.002 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.027 ± 0.003 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.023 ± 0.000 | - | unsupported | - | 0.031 ± 0.001 | 0.048 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 3.205 ± 0.010 | - | unsupported | - | 11.293 ± 0.082 | 11.922 ± 0.492 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | unsupported | - | 0.018 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.153 ± 0.002 | - | unsupported | - | 0.423 ± 0.014 | 0.321 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.017 ± 0.000 | - | unsupported | - | 0.025 ± 0.001 | 0.045 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.044 ± 0.000 | - | unsupported | - | 0.052 ± 0.008 | 0.073 ± 0.003 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x16x16,rhs=1` | 1.501 ± 0.010 | - | unsupported | - | 0.955 ± 0.008 | 3.407 ± 0.017 | 2.653 ± 0.041 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.128 ± 0.025 | - | unsupported | - | 0.059 ± 0.005 | 0.132 ± 0.005 | 0.129 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.224 ± 0.028 | - | unsupported | - | 0.083 ± 0.002 | 0.181 ± 0.007 | 0.218 ± 0.014 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.529 ± 0.021 | - | unsupported | - | 0.242 ± 0.003 | 0.487 ± 0.012 | 0.732 ± 0.011 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.704 ± 0.016 | - | unsupported | - | 0.495 ± 0.015 | 1.039 ± 0.133 | 2.518 ± 0.137 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.215 ± 0.013 | - | unsupported | - | 0.061 ± 0.002 | 0.111 ± 0.017 | 0.096 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.355 ± 0.032 | - | unsupported | - | 0.079 ± 0.001 | 0.187 ± 0.008 | 0.176 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.244 ± 0.021 | - | unsupported | - | 0.156 ± 0.016 | 0.540 ± 0.026 | 0.673 ± 0.057 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.612 ± 0.015 | - | unsupported | - | 0.375 ± 0.010 | 0.811 ± 0.039 | 0.467 ± 0.010 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.064 ± 0.003 | - | unsupported | - | 0.046 ± 0.004 | 0.191 ± 0.005 | 0.070 ± 0.006 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.078 ± 0.002 | - | unsupported | - | 0.061 ± 0.001 | 0.245 ± 0.024 | 0.118 ± 0.007 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.268 ± 0.010 | - | unsupported | - | 0.167 ± 0.012 | 0.391 ± 0.026 | 0.225 ± 0.007 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.329 ± 0.012 | - | unsupported | - | 0.559 ± 0.009 | 0.874 ± 0.011 | 0.413 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.112 ± 0.000 | - | unsupported | - | 0.074 ± 0.004 | 0.194 ± 0.006 | 0.065 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.143 ± 0.002 | - | unsupported | - | 0.099 ± 0.002 | 0.237 ± 0.015 | 0.107 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.407 ± 0.012 | - | unsupported | - | 0.227 ± 0.012 | 0.380 ± 0.024 | 0.202 ± 0.010 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.334 ± 0.011 | - | 0.327 ± 0.010 | - | 0.196 ± 0.002 | 0.400 ± 0.025 | 0.303 ± 0.008 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.049 ± 0.000 | - | 0.051 ± 0.000 | - | 0.074 ± 0.005 | 0.078 ± 0.009 | 0.056 ± 0.005 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.058 ± 0.000 | - | 0.060 ± 0.001 | - | 0.088 ± 0.004 | 0.102 ± 0.006 | 0.090 ± 0.007 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.152 ± 0.004 | - | 0.154 ± 0.001 | - | 0.123 ± 0.004 | 0.195 ± 0.026 | 0.159 ± 0.004 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.167 ± 0.005 | - | 0.176 ± 0.002 | - | 0.255 ± 0.016 | 0.430 ± 0.034 | 0.251 ± 0.009 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.084 ± 0.002 | - | 0.051 ± 0.000 | - | 0.126 ± 0.004 | 0.081 ± 0.009 | 0.052 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.059 ± 0.001 | - | 0.061 ± 0.001 | - | 0.144 ± 0.004 | 0.105 ± 0.003 | 0.077 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.149 ± 0.002 | - | 0.157 ± 0.001 | - | 0.178 ± 0.009 | 0.220 ± 0.024 | 0.132 ± 0.001 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 1 | `1536x1536` | 44.165 ± 0.957 | - | 44.029 ± 0.322 | - | 62.900 ± 0.235 | 61.109 ± 0.294 | 51.658 ± 5.640 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 25.067 ± 0.278 | - | 25.559 ± 0.229 | - | 25.073 ± 0.113 | 60.750 ± 4.561 | 43.059 ± 11.359 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 1 | `1024x1024` | 22.080 ± 0.277 | - | 19.328 ± 0.361 | - | 25.508 ± 0.208 | 21.703 ± 0.092 | 20.852 ± 2.291 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 16.371 ± 0.200 | - | 12.005 ± 0.172 | - | 11.394 ± 0.334 | 14.112 ± 0.105 | 16.230 ± 9.584 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 1 | `160x160` | 6.847 ± 0.012 | - | 6.883 ± 0.037 | - | 7.886 ± 0.010 | 7.935 ± 0.008 | 8.210 ± 0.060 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 9.585 ± 0.051 | - | 7.654 ± 0.053 | - | 10.636 ± 0.123 | 11.668 ± 0.084 | 12.243 ± 0.058 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 1 | `192x192` | 8.259 ± 0.131 | - | 8.220 ± 0.032 | - | 8.749 ± 0.095 | 9.516 ± 0.077 | 9.270 ± 0.043 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 11.554 ± 0.016 | - | 9.220 ± 0.048 | - | 12.040 ± 0.105 | 14.305 ± 2.182 | 13.849 ± 0.117 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 1 | `512x512` | 15.547 ± 0.261 | - | 15.326 ± 0.087 | - | 19.488 ± 0.236 | 38.781 ± 0.085 | 14.652 ± 0.545 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 15.441 ± 0.127 | - | 15.630 ± 0.089 | - | 15.066 ± 0.154 | 32.567 ± 0.937 | 13.565 ± 0.457 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `256x128` | 0.324 ± 0.006 | 0.326 ± 0.005 | unsupported | - | 0.610 ± 0.008 | 0.761 ± 0.007 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `768x384` | 6.270 ± 0.199 | 6.237 ± 0.060 | unsupported | - | 8.885 ± 0.025 | 9.548 ± 0.090 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.378 ± 0.003 | 0.480 ± 0.024 | unsupported | - | 0.517 ± 0.008 | 1.267 ± 0.118 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 4.163 ± 0.176 | 4.589 ± 0.631 | unsupported | - | 5.587 ± 0.150 | 9.734 ± 0.289 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 1 | `768x768` | 32.665 ± 0.171 | - | 32.273 ± 0.202 | - | 43.915 ± 0.537 | 31.394 ± 1.594 | 27.811 ± 0.059 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 18.614 ± 0.196 | - | 18.209 ± 0.296 | - | 22.066 ± 0.412 | 19.853 ± 0.365 | 16.945 ± 0.368 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 1 | `768x384,rhs=16` | - | 12.026 ± 0.201 | 11.912 ± 0.206 | - | 9.215 ± 0.049 | 56.484 ± 0.409 | 9.629 ± 0.097 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 8.014 ± 0.039 | 8.141 ± 0.079 | - | 6.433 ± 1.075 | 54.513 ± 0.594 | 9.481 ± 0.030 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 1 | `1024x1024` | 22.153 ± 0.087 | - | 22.020 ± 0.161 | - | 34.192 ± 0.352 | 33.498 ± 0.106 | 24.702 ± 12.688 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 16.411 ± 0.082 | - | 15.012 ± 0.099 | - | 16.160 ± 0.295 | 25.986 ± 4.916 | 28.510 ± 11.752 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 1 | `2048x2048` | 1.165 ± 0.085 | - | 1.286 ± 0.047 | - | 1.521 ± 0.032 | 20.184 ± 0.148 | 2.739 ± 0.055 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.447 ± 0.032 | - | 0.517 ± 0.119 | - | 1.305 ± 0.084 | 12.654 ± 0.367 | 2.707 ± 0.010 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 1 | `512x256` | 17.105 ± 0.661 | - | 17.105 ± 0.270 | - | 20.766 ± 0.237 | 19.818 ± 0.055 | 19.907 ± 1.556 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 19.137 ± 0.402 | - | 15.756 ± 0.121 | - | 16.435 ± 0.180 | 20.070 ± 0.691 | 20.461 ± 1.748 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 1 | `512x256` | 16.700 ± 0.559 | - | 17.109 ± 0.099 | - | 20.798 ± 0.866 | 19.739 ± 0.036 | 19.378 ± 1.644 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 19.177 ± 0.154 | - | 15.950 ± 0.077 | - | 16.422 ± 0.179 | 20.211 ± 1.092 | 19.847 ± 0.397 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `256x128` | 0.905 ± 0.081 | 0.938 ± 0.003 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `768x384` | 19.398 ± 1.049 | 19.306 ± 0.709 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.913 ± 0.034 | 0.937 ± 0.015 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 12.431 ± 0.888 | 11.431 ± 0.671 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `256x128` | 0.904 ± 0.013 | 0.941 ± 0.003 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `768x384` | 18.643 ± 0.281 | 18.850 ± 0.271 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.899 ± 0.024 | 0.936 ± 0.012 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 12.329 ± 0.199 | 11.243 ± 0.042 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 1 | `1024x1024` | 22.007 ± 0.285 | - | 19.354 ± 0.325 | - | 25.641 ± 0.224 | 21.715 ± 0.801 | 20.947 ± 0.276 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 16.296 ± 0.083 | - | 12.022 ± 0.149 | - | 11.293 ± 0.090 | 14.047 ± 1.341 | 12.462 ± 1.663 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 1 | `768x384` | - | 52.810 ± 1.040 | 53.885 ± 0.430 | - | 63.531 ± 0.316 | 65.477 ± 0.223 | 62.284 ± 1.054 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 53.396 ± 1.130 | 52.719 ± 0.372 | - | 38.377 ± 0.321 | 52.407 ± 9.999 | 53.385 ± 6.185 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 1 | `4096x4096,rhs=64` | 36.150 ± 0.415 | - | 35.409 ± 1.547 | - | 31.154 ± 0.418 | 130.580 ± 3.367 | 30.048 ± 1.533 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 18.678 ± 0.487 | - | 19.303 ± 0.226 | - | 24.839 ± 4.474 | 120.091 ± 21.039 | 21.325 ± 0.845 | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `1024x64` | 0.139 ± 0.001 | 0.139 ± 0.001 | 0.140 ± 0.000 | 1 | 0.102 ± 0.001 | 0.140 ± 0.016 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `4096x256` | 2.321 ± 0.012 | 2.231 ± 0.052 | 2.215 ± 0.006 | 1 | 2.455 ± 0.033 | 1.233 ± 0.330 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.081 ± 0.001 | 0.082 ± 0.006 | 0.085 ± 0.000 | 1 | 0.077 ± 0.005 | 0.134 ± 0.015 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.904 ± 0.006 | 0.922 ± 0.004 | 0.925 ± 0.006 | 1 | 1.010 ± 0.017 | 0.794 ± 0.295 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `1024x64` | 0.079 ± 0.000 | 0.079 ± 0.001 | 0.081 ± 0.000 | 1 | 0.134 ± 0.009 | 0.227 ± 0.006 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `4096x256` | 1.340 ± 0.004 | 1.276 ± 0.006 | 1.239 ± 0.015 | 1 | 1.795 ± 0.022 | 2.703 ± 0.050 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.046 ± 0.000 | 0.058 ± 0.052 | 0.062 ± 0.002 | 1 | 0.104 ± 0.004 | 0.159 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.575 ± 0.011 | 0.587 ± 0.006 | 0.593 ± 0.003 | 1 | 0.739 ± 0.026 | 1.114 ± 0.033 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `1024x64` | 0.199 ± 0.001 | 0.198 ± 0.000 | 0.199 ± 0.001 | 1 | 0.286 ± 0.001 | 0.210 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `4096x256` | 3.302 ± 0.009 | 3.161 ± 0.008 | 3.127 ± 0.030 | 1 | 4.467 ± 0.018 | 1.836 ± 0.044 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.085 ± 0.000 | 0.097 ± 0.001 | 0.101 ± 0.000 | 1 | 0.108 ± 0.000 | 0.143 ± 0.008 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 1.195 ± 0.006 | 1.207 ± 0.088 | 1.214 ± 0.006 | 1 | 1.507 ± 0.025 | 1.004 ± 0.162 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.069 ± 0.001 | 0.069 ± 0.001 | 0.069 ± 0.000 | 1 | 0.161 ± 0.000 | 0.185 ± 0.003 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.533 ± 0.008 | 0.531 ± 0.011 | 0.541 ± 0.008 | 1 | 0.902 ± 0.006 | 1.863 ± 0.133 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.062 ± 0.000 | 0.062 ± 0.000 | 0.075 ± 0.002 | 1 | 0.068 ± 0.001 | 0.184 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.198 ± 0.014 | 0.222 ± 0.009 | 0.220 ± 0.091 | 1 | 0.680 ± 0.011 | 1.137 ± 0.047 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.031 ± 0.008 | 0.027 ± 0.004 | 0.028 ± 0.001 | 1 | 0.220 ± 0.004 | 0.194 ± 0.013 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.584 ± 0.032 | 0.536 ± 0.048 | 0.488 ± 0.059 | 1 | 1.611 ± 0.013 | 1.996 ± 0.050 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.043 ± 0.005 | 0.042 ± 0.004 | 0.057 ± 0.001 | 1 | 0.160 ± 0.001 | 0.181 ± 0.010 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.300 ± 0.013 | 0.302 ± 0.087 | 0.309 ± 0.068 | 1 | 1.941 ± 0.112 | 1.230 ± 0.085 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.077 ± 0.000 | 0.079 ± 0.001 | 0.078 ± 0.000 | 1 | 0.139 ± 0.002 | 0.239 ± 0.004 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 1.018 ± 0.007 | 1.003 ± 0.011 | 0.996 ± 0.011 | 1 | 1.248 ± 0.013 | 2.291 ± 0.028 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.081 ± 0.001 | 0.092 ± 0.001 | 0.094 ± 0.000 | 1 | 0.064 ± 0.002 | 0.209 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.481 ± 0.001 | 0.474 ± 0.563 | 0.476 ± 0.099 | 1 | 0.774 ± 0.022 | 1.339 ± 0.026 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.110 ± 0.005 | 0.111 ± 0.003 | 0.113 ± 0.002 | 1 | 0.137 ± 0.004 | 0.211 ± 0.003 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.806 ± 0.028 | 1.798 ± 0.041 | 1.755 ± 0.032 | 1 | 1.546 ± 0.043 | 2.329 ± 0.043 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.078 ± 0.002 | 0.095 ± 0.001 | 0.097 ± 0.001 | 1 | 0.144 ± 0.001 | 0.199 ± 0.004 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.886 ± 0.003 | 0.899 ± 0.010 | 0.903 ± 0.016 | 1 | 1.064 ± 0.025 | 1.388 ± 0.016 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.096 ± 0.000 | 0.099 ± 0.001 | 0.099 ± 0.000 | 1 | unsupported | 0.246 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 1.146 ± 0.007 | 1.163 ± 0.005 | 1.134 ± 0.015 | 1 | unsupported | 3.174 ± 0.029 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.090 ± 0.001 | 0.100 ± 0.000 | 0.103 ± 0.000 | 1 | unsupported | 0.241 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.551 ± 0.010 | 0.528 ± 0.004 | 0.533 ± 0.005 | 1 | unsupported | 1.888 ± 0.025 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.103 ± 0.001 | 0.103 ± 0.000 | 0.106 ± 0.001 | 1 | unsupported | 0.232 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.746 ± 0.005 | 1.678 ± 0.013 | 1.661 ± 0.020 | 1 | unsupported | 3.219 ± 0.032 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.076 ± 0.001 | 0.092 ± 0.003 | 0.096 ± 0.001 | 1 | unsupported | 0.225 ± 0.004 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.866 ± 0.006 | 0.867 ± 0.014 | 0.871 ± 0.006 | 1 | unsupported | 1.908 ± 0.056 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.016 ± 0.000 | 0.017 ± 0.001 | 0.018 ± 0.000 | 3 | 0.014 ± 0.001 | 0.065 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.100 ± 0.003 | 0.101 ± 0.007 | 0.102 ± 0.010 | 3 | 0.096 ± 0.002 | 0.225 ± 0.005 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.031 ± 0.001 | 0.050 ± 0.001 | 0.052 ± 0.000 | 3 | 0.015 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.105 ± 0.002 | 0.124 ± 0.004 | 0.128 ± 0.002 | 3 | 0.096 ± 0.003 | 0.182 ± 0.005 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.011 ± 0.001 | 0.013 ± 0.000 | 0.014 ± 0.000 | 3 | 0.014 ± 0.000 | 0.062 ± 0.014 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.100 ± 0.008 | 0.091 ± 0.000 | 0.098 ± 0.001 | 3 | 0.181 ± 0.003 | 0.269 ± 0.003 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.027 ± 0.001 | 0.046 ± 0.000 | 0.048 ± 0.001 | 3 | 0.016 ± 0.000 | 0.037 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.105 ± 0.018 | 0.118 ± 0.015 | 0.124 ± 0.006 | 3 | 0.125 ± 0.005 | 0.191 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.034 ± 0.001 | 0.034 ± 0.000 | 0.036 ± 0.001 | 1 | 0.104 ± 0.003 | 0.185 ± 0.001 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.341 ± 0.010 | 0.340 ± 0.012 | 0.345 ± 0.019 | 1 | 0.611 ± 0.033 | 1.671 ± 0.053 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.042 ± 0.000 | 0.042 ± 0.001 | 0.053 ± 0.002 | 1 | 0.099 ± 0.003 | 0.142 ± 0.010 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.129 ± 0.014 | 0.153 ± 0.028 | 0.157 ± 0.026 | 1 | 0.695 ± 0.039 | 1.127 ± 0.068 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.019 ± 0.010 | 0.017 ± 0.004 | 0.018 ± 0.001 | 1 | 0.163 ± 0.026 | 0.184 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.368 ± 0.012 | 0.367 ± 0.077 | 0.369 ± 0.069 | 1 | 1.372 ± 0.039 | 1.677 ± 0.020 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.029 ± 0.003 | 0.030 ± 0.003 | 0.042 ± 0.004 | 1 | 0.236 ± 0.042 | 0.150 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.186 ± 0.068 | 0.227 ± 0.059 | 0.216 ± 0.067 | 1 | 2.901 ± 0.069 | 1.043 ± 0.187 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `1024x64` | 0.054 ± 0.000 | 0.054 ± 0.000 | 0.056 ± 0.001 | 1 | 0.120 ± 0.002 | 0.202 ± 0.006 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `4096x256` | 0.924 ± 0.005 | 0.892 ± 0.007 | 0.852 ± 0.009 | 1 | 1.817 ± 0.023 | 1.756 ± 0.094 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.036 ± 0.000 | 0.049 ± 0.003 | 0.053 ± 0.001 | 1 | 0.096 ± 0.002 | 0.136 ± 0.009 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.399 ± 0.004 | 0.414 ± 0.004 | 0.419 ± 0.007 | 1 | 0.696 ± 0.008 | 0.931 ± 0.213 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `1024x64` | 0.056 ± 0.000 | 0.057 ± 0.001 | 0.058 ± 0.001 | 1 | 0.124 ± 0.001 | 0.198 ± 0.003 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `4096x256` | 0.945 ± 0.004 | 0.919 ± 0.003 | 0.886 ± 0.006 | 1 | 1.880 ± 0.014 | 1.790 ± 0.075 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.037 ± 0.000 | 0.050 ± 0.004 | 0.052 ± 0.000 | 1 | 0.100 ± 0.001 | 0.134 ± 0.010 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.415 ± 0.004 | 0.433 ± 0.005 | 0.435 ± 0.005 | 1 | 0.735 ± 0.020 | 0.959 ± 0.025 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.068 ± 0.000 | 0.068 ± 0.000 | 0.067 ± 0.000 | 1 | 0.139 ± 0.002 | 0.234 ± 0.007 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.921 ± 0.005 | 0.938 ± 0.008 | 0.923 ± 0.012 | 1 | 1.227 ± 0.012 | 2.214 ± 0.040 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.077 ± 0.001 | 0.087 ± 0.001 | 0.091 ± 0.001 | 1 | 0.061 ± 0.001 | 0.203 ± 0.005 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.471 ± 0.005 | 0.462 ± 0.005 | 0.460 ± 0.003 | 1 | 0.496 ± 0.004 | 1.323 ± 0.020 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.068 ± 0.001 | 0.069 ± 0.001 | 0.071 ± 0.000 | 1 | 0.220 ± 0.001 | 0.224 ± 0.013 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.163 ± 0.022 | 1.119 ± 0.026 | 1.090 ± 0.013 | 1 | 3.497 ± 0.019 | 2.262 ± 0.051 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.053 ± 0.000 | 0.072 ± 0.009 | 0.075 ± 0.000 | 1 | 0.138 ± 0.002 | 0.193 ± 0.001 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.606 ± 0.014 | 0.596 ± 0.032 | 0.600 ± 0.033 | 1 | 1.399 ± 0.136 | 1.694 ± 0.360 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `1024x64` | 0.192 ± 0.001 | 0.192 ± 0.000 | 0.194 ± 0.001 | 1 | 0.276 ± 0.001 | 0.339 ± 0.003 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `4096x256` | 3.091 ± 0.012 | 3.070 ± 0.007 | 3.050 ± 0.033 | 1 | 4.336 ± 0.014 | 3.997 ± 0.085 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.084 ± 0.001 | 0.095 ± 0.007 | 0.100 ± 0.000 | 1 | 0.208 ± 0.005 | 0.210 ± 0.013 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 1.173 ± 0.004 | 1.192 ± 0.111 | 1.202 ± 0.021 | 1 | 1.568 ± 0.029 | 2.049 ± 0.023 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.737 ± 0.032 | 0.772 ± 0.005 | 0.760 ± 0.007 | 43 | 0.277 ± 0.004 | 0.216 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 12.609 ± 0.197 | 14.761 ± 5.896 | 13.019 ± 0.949 | 49 | 5.779 ± 0.152 | 2.287 ± 0.040 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.939 ± 0.045 | 1.025 ± 0.020 | 1.016 ± 0.098 | 43 | 0.300 ± 0.005 | 0.158 ± 0.009 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 7.433 ± 0.254 | 8.565 ± 1.469 | 8.087 ± 1.279 | 49 | 2.408 ± 0.032 | 1.209 ± 0.239 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.755 ± 0.004 | 0.800 ± 0.004 | 0.800 ± 0.016 | 43 | 0.431 ± 0.001 | 0.324 ± 0.005 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 18.471 ± 0.234 | 19.264 ± 2.922 | 19.039 ± 0.987 | 49 | 7.982 ± 0.058 | 3.385 ± 0.034 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.917 ± 0.008 | 1.004 ± 0.082 | 1.004 ± 0.008 | 43 | 0.424 ± 0.001 | 0.214 ± 0.006 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 8.720 ± 0.477 | 9.625 ± 1.526 | 9.734 ± 1.125 | 49 | 2.867 ± 0.020 | 1.937 ± 0.095 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 1 | `33554432` | 29.520 ± 0.770 | - | unsupported | - | 28.823 ± 0.809 | - | 31.958 ± 0.429 | 38.188 ± 0.252 |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 22.271 ± 0.267 | - | unsupported | - | 22.152 ± 3.160 | - | 31.268 ± 0.545 | 21.881 ± 0.643 |
| cpu/output_reuse | `conj_into` | - | c64 | 1 | `16777216` | 23.506 ± 0.515 | - | unsupported | - | 29.006 ± 0.921 | - | 20.201 ± 0.134 | 21.394 ± 0.566 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 16.044 ± 0.485 | - | unsupported | - | 16.244 ± 1.168 | - | 23.989 ± 0.262 | 15.789 ± 0.215 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 1 | `33554432` | 14.521 ± 0.487 | - | unsupported | - | 23.356 ± 0.781 | - | 14.661 ± 0.431 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 16.243 ± 0.631 | - | unsupported | - | 16.166 ± 0.578 | - | 14.698 ± 0.587 | - |
| cpu/output_reuse | `div_into` | - | f64 | 1 | `33554432` | 29.717 ± 2.015 | - | unsupported | - | 29.273 ± 0.810 | - | 30.216 ± 1.230 | 38.170 ± 0.751 |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 22.411 ± 7.169 | - | unsupported | - | 22.075 ± 0.356 | - | 31.488 ± 0.868 | 22.363 ± 0.484 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 1 | `1024x1024` | 49.261 ± 0.066 | - | unsupported | - | 50.547 ± 0.156 | - | 48.065 ± 0.152 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 22.962 ± 0.109 | - | unsupported | - | 25.133 ± 0.332 | - | 23.658 ± 3.744 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 1 | `1024x1024` | 49.329 ± 0.380 | - | unsupported | - | 50.428 ± 0.391 | - | 47.660 ± 0.090 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 22.846 ± 5.941 | - | unsupported | - | 25.107 ± 0.163 | - | 23.408 ± 0.087 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 1 | `33554432` | 30.332 ± 2.141 | - | unsupported | - | 28.917 ± 0.382 | - | 32.117 ± 0.447 | 39.044 ± 0.757 |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 22.832 ± 0.872 | - | unsupported | - | 22.033 ± 0.202 | - | 33.233 ± 1.740 | 22.309 ± 0.451 |
| cpu/output_reuse | `neg_into` | - | f64 | 1 | `33554432` | 22.427 ± 0.368 | - | unsupported | - | 23.264 ± 0.281 | - | 26.863 ± 0.337 | 28.967 ± 0.504 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 15.932 ± 0.515 | - | unsupported | - | 15.373 ± 0.344 | - | 24.908 ± 0.331 | 15.859 ± 0.277 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `256x256,rhs=16` | 0.542 ± 0.004 | unsupported | unsupported | - | 0.898 ± 0.007 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `768x768,rhs=16` | 9.152 ± 0.071 | unsupported | unsupported | - | 13.152 ± 0.103 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.568 ± 0.009 | unsupported | unsupported | - | 0.615 ± 0.004 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 5.986 ± 0.022 | unsupported | unsupported | - | 6.781 ± 0.155 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 1 | `33554432` | 29.605 ± 0.459 | - | unsupported | - | 29.935 ± 0.654 | - | 32.156 ± 0.196 | 38.752 ± 0.449 |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 22.592 ± 0.648 | - | unsupported | - | 21.886 ± 0.676 | - | 31.572 ± 0.300 | 22.873 ± 0.851 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 1 | `8192x1 -> 8192x4096` | 113.752 ± 6.924 | - | 0.002 ± 0.000 | - | 111.159 ± 1.999 | 108.937 ± 1.786 | 135.814 ± 6.396 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 43.083 ± 0.344 | - | 0.001 ± 0.000 | - | 35.766 ± 0.330 | 55.873 ± 1.335 | 133.477 ± 4.002 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 1 | `33554432` | 68.678 ± 2.531 | - | 70.215 ± 1.590 | - | 71.068 ± 0.437 | 71.864 ± 2.720 | 79.867 ± 1.899 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 23.442 ± 0.329 | - | 23.018 ± 0.320 | - | 23.458 ± 0.236 | 38.321 ± 2.060 | 78.586 ± 1.444 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 1 | `8192 -> 8192x8192` | 218.099 ± 2.828 | - | 218.288 ± 37.845 | - | 221.820 ± 4.469 | 221.288 ± 2.082 | 255.053 ± 7.351 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 71.913 ± 1.452 | - | 71.670 ± 1.031 | - | 72.466 ± 2.754 | 112.714 ± 1.029 | 252.098 ± 2.789 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 1 | `8388608x2x2 -> 8388608x2` | 63.332 ± 1.754 | - | 62.783 ± 1.943 | - | 74.481 ± 2.202 | 69.723 ± 0.798 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 20.567 ± 0.138 | - | 20.570 ± 0.089 | - | 25.007 ± 0.555 | 36.481 ± 1.847 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 1 | `33554432 -> 8192x4096` | 137.920 ± 3.844 | - | 0.001 ± 0.000 | - | 127.355 ± 1.591 | 121.738 ± 4.065 | 156.004 ± 0.967 | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 41.186 ± 0.832 | - | 0.001 ± 0.000 | - | 40.324 ± 1.462 | 45.706 ± 5.897 | 156.108 ± 17.023 | - |
| cpu/structural_shape | `transpose` | - | f64 | 1 | `4096x4096` | 87.220 ± 1.960 | - | 0.001 ± 0.000 | - | 84.218 ± 1.188 | 83.944 ± 1.269 | 214.620 ± 11.423 | 131.069 ± 3.210 |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 30.439 ± 0.721 | - | 0.001 ± 0.000 | - | 81.303 ± 1.291 | 44.804 ± 1.009 | 214.742 ± 2.038 | 51.595 ± 15.259 |
| cpu/structural_shape | `tril` | - | f64 | 1 | `4096x4096` | 61.859 ± 1.362 | - | 61.712 ± 1.279 | - | 66.324 ± 1.304 | 65.052 ± 1.859 | 82.703 ± 0.885 | - |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 20.968 ± 0.080 | - | 21.051 ± 0.172 | - | 23.494 ± 0.689 | 34.278 ± 0.470 | 80.654 ± 1.866 | - |
| cpu/structural_shape | `triu` | - | f64 | 1 | `4096x4096` | 60.402 ± 0.872 | - | 61.190 ± 1.749 | - | 66.053 ± 0.695 | 67.505 ± 3.259 | 83.036 ± 1.714 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 20.702 ± 0.171 | - | 20.662 ± 0.116 | - | 22.708 ± 0.580 | 34.406 ± 0.395 | 80.958 ± 3.282 | - |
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
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 7.841411 | 490088.19 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 3.920322 | 245020.12 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 4.139932 | 258745.75 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 5.926784 | 370424.00 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.201371 | 137585.69 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.383002 | 148937.62 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.594530 | 537158.12 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 4.157365 | 259835.31 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 4.147416 | 259213.50 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 6.507422 | 406713.88 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.289146 | 143071.62 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.514647 | 157165.44 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 20.686628 | 1292914.25 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 20.441931 | 1277620.69 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 6.232109 | 389506.81 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 6.701939 | 418871.19 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 22.244272 | 1390267.00 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 22.324723 | 1395295.19 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 9.495289 | 593455.56 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 10.286809 | 642925.56 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 12.175158 | 760947.38 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 9.759582 | 609973.88 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 5.188822 | 324301.38 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 5.212847 | 325802.94 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 152.774159 | 9548384.94 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 142.164454 | 8885278.38 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 100.317848 | 6269865.50 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 99.792132 | 6237008.25 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 20.271954 | 1266997.12 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 8.271634 | 516977.13 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 6.043973 | 377748.31 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 7.681356 | 480084.75 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 155.737720 | 9733607.50 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 89.396103 | 5587256.44 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 66.614849 | 4163428.06 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 73.431819 | 4589488.69 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 14.482752 | 905172.00 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 15.012090 | 938255.62 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 310.372352 | 19398272.00 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 308.902700 | 19306418.75 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 14.610694 | 913168.38 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 14.993219 | 937076.19 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 198.890004 | 12430625.25 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 182.902562 | 11431410.12 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 14.456012 | 903500.75 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 15.051384 | 940711.50 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 298.291457 | 18643216.06 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 301.595188 | 18849699.25 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 14.388949 | 899309.31 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 14.968934 | 935558.38 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 197.271706 | 12329481.62 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 179.883196 | 11242699.75 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.962156 | 140033.69 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.538187 | 102159.17 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.903138 | 139111.53 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 8.880365 | 138755.70 |
| erf | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 8.971456 | 140179.00 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.861898 | 1232737.25 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 19.642934 | 2455366.75 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 18.565633 | 2320704.12 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 17.848301 | 2231037.62 |
| erf | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 17.720402 | 2215050.25 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.605014 | 134453.34 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.924502 | 76945.34 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.187405 | 81053.20 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.249040 | 82016.25 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.420560 | 84696.25 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.352652 | 794081.50 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.082760 | 1010345.00 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.233272 | 904159.00 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.379867 | 922483.38 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 7.402379 | 925297.38 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.519936 | 226874.00 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.607296 | 134489.00 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.042715 | 78792.42 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.074505 | 79289.14 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.175564 | 80868.19 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 21.626856 | 2703357.00 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.361778 | 1795222.25 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.723306 | 1340413.25 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.210276 | 1276284.50 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.913301 | 1239162.62 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.145226 | 158519.16 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.660119 | 104064.36 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.959577 | 46243.39 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.743654 | 58494.59 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.937316 | 61520.56 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.908579 | 1113572.38 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.909863 | 738732.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.599495 | 574936.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.697679 | 587209.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.747903 | 593487.88 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.442081 | 210032.52 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 18.319270 | 286238.59 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.730700 | 198917.19 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.640300 | 197504.69 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 12.745096 | 199142.12 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.689360 | 1836170.00 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 35.736361 | 4467045.12 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 26.413360 | 3301670.00 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 25.285060 | 3160632.50 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 25.014524 | 3126815.50 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.152219 | 143003.42 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.893466 | 107710.41 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.437362 | 84958.78 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.188247 | 96691.36 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.441130 | 100642.66 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.031815 | 1003976.88 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.056709 | 1507088.62 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.557521 | 1194690.12 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.658500 | 1207312.50 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 9.713613 | 1214201.62 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.852868 | 185201.06 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.322114 | 161283.03 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.389283 | 68582.55 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.408208 | 68878.25 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.443684 | 69432.56 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.906115 | 1863264.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.212788 | 901598.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.261831 | 532728.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.246823 | 530852.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.325670 | 540708.75 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.807023 | 184484.73 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.346351 | 67911.73 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.981439 | 62209.98 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.993130 | 62392.66 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.776455 | 74632.11 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.099890 | 1137486.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.443711 | 680463.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.584124 | 198015.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.778316 | 222289.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.761645 | 220205.62 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.442260 | 194410.31 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 14.077427 | 219959.80 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.002617 | 31290.89 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.756848 | 27450.75 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.775782 | 27746.59 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.968712 | 1996089.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.884907 | 1610613.38 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.673401 | 584175.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.284393 | 535549.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.901597 | 487699.62 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.609644 | 181400.69 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 10.237321 | 159958.14 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.744705 | 42886.02 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.713396 | 42396.81 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.640010 | 56875.16 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.843810 | 1230476.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 15.526289 | 1940786.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.401814 | 300226.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.414688 | 301836.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.473708 | 309213.50 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.318449 | 239350.77 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.880518 | 138758.09 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.958988 | 77484.19 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.052774 | 78949.59 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.020724 | 78448.81 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.331759 | 2291469.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.983090 | 1247886.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.144041 | 1018005.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.026853 | 1003356.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.967802 | 995975.25 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.382280 | 209098.12 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.122341 | 64411.58 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.211009 | 81422.02 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.862928 | 91608.25 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.037395 | 94334.30 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.710811 | 1338851.38 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.191980 | 773997.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.851215 | 481401.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.788758 | 473594.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.807243 | 475905.38 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.481725 | 210651.95 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.794667 | 137416.67 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 7.016999 | 109640.61 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 7.094604 | 110853.19 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 7.211764 | 112683.81 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.628825 | 2328603.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.371376 | 1546422.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 14.444044 | 1805505.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 14.380435 | 1797554.38 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 14.037504 | 1754688.00 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.729898 | 198904.66 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.199529 | 143742.64 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.966952 | 77608.62 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.060037 | 94688.08 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.217381 | 97146.58 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.105861 | 1388232.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.509806 | 1063725.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.084745 | 885593.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.192015 | 899001.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 7.227191 | 903398.88 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.747000 | 246046.88 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.157581 | 96212.20 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.309736 | 98589.62 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 6.315316 | 98676.81 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.394793 | 3174349.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.170932 | 1146366.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.303140 | 1162892.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.069242 | 1133655.25 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.399047 | 240610.11 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.728517 | 89508.08 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.399612 | 99993.94 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.582014 | 102843.97 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.102295 | 1887786.88 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.411183 | 551397.88 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.226617 | 528327.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.263517 | 532939.62 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.869279 | 232332.48 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.622191 | 103471.73 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.617341 | 103395.95 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 6.799172 | 106237.06 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.754595 | 3219324.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.966651 | 1745831.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.423215 | 1677901.88 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.290387 | 1661298.38 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.382417 | 224725.27 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.883456 | 76304.00 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.902082 | 92220.03 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.163270 | 96301.09 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.266001 | 1908250.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.926910 | 865863.75 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.933122 | 866640.25 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.964319 | 870539.88 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 4.182209 | 65347.02 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.878202 | 13721.91 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.045827 | 16341.05 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.101230 | 17206.72 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.177814 | 18403.34 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.801587 | 225198.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.767014 | 95876.75 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.796480 | 99560.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.810306 | 101288.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.815586 | 101948.25 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.462002 | 38468.78 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.954907 | 14920.42 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.999701 | 31245.33 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.187172 | 49799.56 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.305143 | 51642.86 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.457946 | 182243.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.766964 | 95870.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.842245 | 105280.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.993649 | 124206.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.022433 | 127804.12 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 3.989509 | 62336.08 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.923957 | 14436.83 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.730717 | 11417.45 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.835383 | 13052.86 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.915823 | 14309.73 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 2.155720 | 269465.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.444271 | 180533.88 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.799535 | 99941.88 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.728121 | 91015.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.786882 | 98360.25 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.392954 | 37389.91 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.043743 | 16308.48 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.758429 | 27475.45 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.915685 | 45557.58 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.084421 | 48194.08 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.530611 | 191326.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.000130 | 125016.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.839370 | 104921.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.942093 | 117761.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.990884 | 123860.50 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.864482 | 185382.53 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.677717 | 104339.33 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.200918 | 34389.34 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.203523 | 34430.05 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.281359 | 35646.23 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.367520 | 1670940.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.887360 | 610920.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.727381 | 340922.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.722642 | 340330.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.761695 | 345211.88 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.079403 | 141865.67 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.320453 | 98757.08 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.690353 | 42036.77 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.663954 | 41624.28 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.411733 | 53308.33 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.017284 | 1127160.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.559288 | 694911.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.028845 | 128605.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.222939 | 152867.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.252673 | 156584.12 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.777309 | 184020.45 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.419365 | 162802.58 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.201107 | 18767.30 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.102733 | 17230.20 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.132329 | 17692.64 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.413194 | 1676649.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.979581 | 1372447.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.945128 | 368141.00 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.939648 | 367456.00 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.950528 | 368816.00 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.584488 | 149757.62 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 15.124784 | 236324.75 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.859218 | 29050.28 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.937535 | 30273.98 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.708216 | 42315.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.343450 | 1042931.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 23.204590 | 2900573.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.486551 | 185818.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.819835 | 227479.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.731169 | 216396.12 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.904175 | 201627.73 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.663732 | 119745.81 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.441570 | 53774.53 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.476124 | 54314.44 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.562335 | 55661.48 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.046458 | 1755807.25 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.532167 | 1816520.88 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.391203 | 923900.38 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.135365 | 891920.62 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 6.818743 | 852342.88 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.693057 | 135829.02 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.156798 | 96199.97 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.276899 | 35576.55 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.145364 | 49146.31 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.369613 | 52650.20 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.444837 | 930604.62 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.570661 | 696332.62 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.195478 | 399434.75 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.315563 | 414445.38 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.351731 | 418966.38 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.690005 | 198281.33 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.956430 | 124319.22 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.594175 | 56158.98 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.632226 | 56753.53 |
| silu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.714490 | 58038.91 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.319989 | 1789998.62 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 15.040779 | 1880097.38 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.562554 | 945319.25 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.353363 | 919170.38 |
| silu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.085592 | 885699.00 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.553086 | 133641.97 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.405863 | 100091.61 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.345167 | 36643.23 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.178095 | 49657.73 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.319500 | 51867.19 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.674227 | 959278.38 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.877385 | 734673.12 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.323238 | 415404.75 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.461866 | 432733.25 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.476575 | 434571.88 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.944280 | 233504.38 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.911505 | 139242.27 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.323510 | 67554.84 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.333498 | 67710.91 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.269468 | 66710.44 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.713814 | 2214226.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.816388 | 1227048.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.370024 | 921253.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.505577 | 938197.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.381435 | 922679.38 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.007427 | 203241.05 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.882333 | 60661.45 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.937247 | 77144.48 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.562937 | 86920.89 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.817894 | 90904.59 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.583954 | 1322994.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.968412 | 496051.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.766396 | 470799.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.697477 | 462184.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.678472 | 459809.00 |
| softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.336303 | 224004.73 |
| softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 14.047971 | 219499.55 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.376739 | 68386.55 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.405403 | 68834.42 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.534084 | 70845.06 |
| softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.097702 | 2262212.75 |
| softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 27.979646 | 3497455.75 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.306406 | 1163300.75 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.951662 | 1118957.75 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 8.721642 | 1090205.25 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.370416 | 193287.75 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 8.823586 | 137868.53 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.418094 | 53407.72 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.622518 | 72226.84 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.796023 | 74937.86 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 13.548508 | 1693563.50 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 11.191512 | 1398939.00 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.845466 | 605683.25 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.770385 | 596298.12 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.803397 | 600424.62 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 21.706943 | 339170.98 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 17.672830 | 276137.97 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.272593 | 191759.27 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.289925 | 192030.08 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 12.393058 | 193641.53 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 31.976086 | 3997010.75 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 34.688712 | 4336089.00 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 24.726095 | 3090761.88 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 24.561516 | 3070189.50 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 24.402209 | 3050276.12 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.449815 | 210153.36 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 13.302866 | 207857.28 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.365668 | 83838.56 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.093500 | 95210.94 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.373844 | 99591.31 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.390190 | 2048773.75 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.547981 | 1568497.62 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.381953 | 1172744.12 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.538936 | 1192367.00 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 9.617363 | 1202170.38 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.821320 | 215958.12 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 17.733072 | 277079.25 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 47.179365 | 737177.58 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 49.409497 | 772023.39 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 48.634778 | 759918.41 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.295572 | 2286946.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 46.228642 | 5778580.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 100.871227 | 12608903.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 118.086669 | 14760833.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 104.150623 | 13018827.88 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.082409 | 157537.64 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 19.230625 | 300478.52 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 60.116736 | 939324.00 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 65.625938 | 1025405.28 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 65.020827 | 1015950.42 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.675375 | 1209421.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 19.264931 | 2408116.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 59.464140 | 7433017.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 68.520213 | 8565026.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 64.694065 | 8086758.12 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 20.713766 | 323652.59 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 27.590428 | 431100.44 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 48.300703 | 754698.48 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 51.198394 | 799974.91 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 51.227018 | 800422.16 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 27.080073 | 3385009.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 63.854761 | 7981845.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 147.770419 | 18471302.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 154.114587 | 19264323.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 152.312715 | 19039089.38 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.687228 | 213862.94 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 27.120504 | 423757.88 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 58.678200 | 916846.88 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 64.263620 | 1004119.06 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 64.252559 | 1003946.23 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.496212 | 1937026.50 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 22.933252 | 2866656.50 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 69.762539 | 8720317.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 77.002112 | 9625264.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 77.869745 | 9733718.12 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 14.365245 | 897827.81 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 8.673845 | 542115.31 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 210.435689 | 13152230.56 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 146.424257 | 9151516.06 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 9.840870 | 615054.38 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 9.080675 | 567542.19 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 108.495724 | 6780982.75 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 95.777395 | 5986087.19 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.023594 | 1474.62 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002855 | 178.44 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.023384 | 1461.50 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002685 | 167.81 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000120 | 7.50 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.022963 | 1435.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.007555 | 472.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000240 | 15.00 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.021881 | 1367.56 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.007654 | 478.38 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000120 | 7.50 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.023273 | 1454.56 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.006682 | 417.62 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000240 | 15.00 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.022662 | 1416.38 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.006723 | 420.19 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000101 | 6.31 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.020859 | 1303.69 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003507 | 219.19 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000101 | 6.31 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.020338 | 1271.12 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003526 | 220.38 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=4, shape=`2048x1536`): `tenferro-direct` is 13.4x faster than the slowest successful cell (`pytorch-cpu`, 11.265 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 21.1x faster than the slowest successful cell (`julia-base`, 7.870 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 21.5x faster than the slowest successful cell (`julia-base`, 7.870 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 19.3x faster than the slowest successful cell (`julia-base`, 7.870 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `jax-cpu` is 13.4x faster than the slowest successful cell (`julia-base`, 8.297 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `pytorch-cpu` is 22.4x faster than the slowest successful cell (`julia-base`, 8.297 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-direct` is 17.9x faster than the slowest successful cell (`julia-base`, 8.297 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-trace` is 18.1x faster than the slowest successful cell (`julia-base`, 8.297 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 10.9x faster than the slowest successful cell (`julia-base`, 8.733 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 14.5x faster than the slowest successful cell (`julia-base`, 8.733 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 16.3x faster than the slowest successful cell (`julia-base`, 8.461 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 24.0x faster than the slowest successful cell (`julia-base`, 8.461 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 24.7x faster than the slowest successful cell (`julia-base`, 8.461 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 21.7x faster than the slowest successful cell (`julia-base`, 8.461 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 6505.6x faster than the slowest successful cell (`julia-base`, 9.323 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 11.0x faster than the slowest successful cell (`julia-base`, 9.871 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 12.2x faster than the slowest successful cell (`julia-base`, 9.871 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 6656.1x faster than the slowest successful cell (`julia-base`, 9.871 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 12.2x faster than the slowest successful cell (`jax-cpu`, 0.029 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x8x8`): `tenferro-direct` is 13.3x faster than the slowest successful cell (`jax-cpu`, 0.066 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 11.9x faster than the slowest successful cell (`jax-cpu`, 0.067 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=1, shape=`8x2x2`): `tenferro-direct` is 11.7x faster than the slowest successful cell (`jax-cpu`, 0.048 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.025 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`1x4x4,rhs=1`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 0.027 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `pytorch-cpu` is 13.3x faster than the slowest successful cell (`jax-cpu`, 20.184 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 17.3x faster than the slowest successful cell (`jax-cpu`, 20.184 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 15.7x faster than the slowest successful cell (`jax-cpu`, 20.184 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 28.3x faster than the slowest successful cell (`jax-cpu`, 12.654 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 24.5x faster than the slowest successful cell (`jax-cpu`, 12.654 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=1, shape=`1024x64`): `tenferro-eager` is 10.7x faster than the slowest successful cell (`jax-cpu`, 0.184 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=1, shape=`1024x64`): `tenferro-trace` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.184 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-direct` is 15.6x faster than the slowest successful cell (`pytorch-cpu`, 2.901 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-eager` is 12.8x faster than the slowest successful cell (`pytorch-cpu`, 2.901 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-trace` is 13.4x faster than the slowest successful cell (`pytorch-cpu`, 2.901 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 89764.8x faster than the slowest successful cell (`julia-base`, 135.814 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 93209.9x faster than the slowest successful cell (`julia-base`, 133.477 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 107367.1x faster than the slowest successful cell (`julia-base`, 156.004 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 106703.8x faster than the slowest successful cell (`julia-base`, 156.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 166114.8x faster than the slowest successful cell (`julia-base`, 214.620 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 168822.3x faster than the slowest successful cell (`julia-base`, 214.742 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 179.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 91.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 181.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 94.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 217.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 211.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 11702.0 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 117.0x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 11307.5 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 28.3x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 177419.3 GB/s at 0.002 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1774.2x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 187454.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 468.6x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 184745.7 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1847.5x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 183482.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 458.7x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 103883.7 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1038.8x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 105517.1 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 263.8x faster than the bound.
