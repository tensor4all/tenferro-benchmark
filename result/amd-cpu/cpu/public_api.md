# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261228_185057/run.yaml`
- Timestamp: `2026-12-28T18:50:57.101481+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261228_185057`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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

- CSV: `data/results/amd-cpu/cpu/public_api/20261228_185057/cpu_public_api_t1_20261228_185057.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261228_185057/cpu_public_api_t4_20261228_185057.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 1 | `448x448` | 2.914 ± 0.025 | - | 2.921 ± 0.007 | - | 3.674 ± 0.027 | 3.508 ± 0.030 | 3.625 ± 0.027 | - |
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 1.886 ± 0.031 | - | 1.977 ± 0.007 | - | 1.886 ± 0.021 | 2.742 ± 0.062 | 2.483 ± 3.824 | - |
| cpu/complex | `conj` | - | c64 | 1 | `16777216` | 106.705 ± 6.491 | - | 106.806 ± 6.690 | - | 102.119 ± 4.682 | 103.461 ± 2.879 | 115.407 ± 5.172 | 122.000 ± 4.837 |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 36.972 ± 1.696 | - | 37.014 ± 1.449 | - | 37.642 ± 2.829 | 51.273 ± 2.706 | 115.168 ± 6.231 | 54.170 ± 2.531 |
| cpu/complex | `div` | - | c64 | 1 | `8388608` | 93.071 ± 5.582 | - | 106.777 ± 6.203 | - | 85.832 ± 2.699 | 82.025 ± 1.134 | 104.554 ± 5.094 | 106.048 ± 0.222 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 33.262 ± 0.183 | - | 34.410 ± 0.551 | - | 26.341 ± 0.180 | 40.275 ± 3.343 | 101.322 ± 0.858 | 50.590 ± 1.119 |
| cpu/complex | `dot_general` | - | c64 | 1 | `640x640` | 37.855 ± 0.516 | - | 37.378 ± 0.394 | - | 40.117 ± 0.510 | 57.321 ± 0.353 | 43.128 ± 0.159 | - |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 19.819 ± 0.049 | - | 19.830 ± 0.040 | - | 25.806 ± 0.251 | 25.948 ± 0.473 | 21.304 ± 0.479 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 1 | `640x640` | 37.360 ± 0.383 | - | unsupported | - | 40.337 ± 0.249 | 57.706 ± 0.136 | 45.566 ± 6.682 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 19.905 ± 0.359 | - | unsupported | - | 26.160 ± 0.599 | 26.527 ± 1.001 | 24.151 ± 3.424 | - |
| cpu/complex | `eig` | - | c64 | 1 | `112x112` | 6.040 ± 0.022 | - | 6.053 ± 0.051 | - | 9.477 ± 0.017 | 9.637 ± 0.016 | 9.553 ± 0.090 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 7.736 ± 0.044 | - | 8.474 ± 0.028 | - | 11.669 ± 0.074 | 14.717 ± 0.057 | 14.611 ± 0.025 | - |
| cpu/complex | `exp` | - | c64 | 1 | `4194304` | 59.036 ± 1.447 | - | 59.265 ± 0.478 | - | 95.522 ± 1.631 | 84.245 ± 0.743 | 64.964 ± 13.089 | 63.759 ± 2.105 |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 25.546 ± 0.148 | - | 25.434 ± 0.772 | - | 36.808 ± 0.258 | 41.604 ± 0.499 | 64.484 ± 21.346 | 31.024 ± 4.334 |
| cpu/complex | `log` | - | c64 | 1 | `4194304` | 88.084 ± 0.318 | - | 87.928 ± 0.169 | - | 126.213 ± 3.365 | 139.666 ± 1.939 | 113.564 ± 2.412 | 120.137 ± 11.555 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 39.879 ± 0.167 | - | 39.134 ± 0.120 | - | 52.084 ± 0.933 | 58.717 ± 1.317 | 115.290 ± 2.363 | 51.069 ± 13.670 |
| cpu/complex | `mul` | - | c64 | 1 | `8388608` | 62.060 ± 2.238 | - | 63.027 ± 8.753 | - | 60.199 ± 3.647 | 63.363 ± 3.921 | 66.104 ± 0.301 | 69.524 ± 3.557 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 20.327 ± 0.580 | - | 20.314 ± 0.235 | - | 21.655 ± 0.757 | 32.427 ± 13.194 | 65.627 ± 0.580 | 30.214 ± 3.012 |
| cpu/complex | `norm_fro` | - | c64 | 1 | `2048x1536` | 1.068 ± 0.023 | - | 15.446 ± 0.059 | - | 18.204 ± 0.064 | 16.203 ± 0.201 | 3.474 ± 0.013 | - |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.729 ± 0.329 | - | 8.359 ± 0.059 | - | 9.081 ± 0.466 | 2.964 ± 0.191 | 3.465 ± 0.045 | - |
| cpu/complex | `qr` | - | c64 | 1 | `256x256` | 4.986 ± 0.024 | - | 4.837 ± 0.048 | - | 7.906 ± 0.032 | 6.605 ± 0.035 | 8.090 ± 0.244 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 3.088 ± 0.016 | - | 3.292 ± 0.029 | - | 4.843 ± 0.007 | 6.334 ± 0.020 | 5.747 ± 0.533 | - |
| cpu/complex | `solve` | - | c64 | 1 | `384x384,rhs=8` | 3.611 ± 0.012 | - | 3.553 ± 0.015 | - | 4.724 ± 0.015 | 4.520 ± 0.031 | 4.236 ± 0.037 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 2.561 ± 0.020 | - | 2.648 ± 0.029 | - | 2.903 ± 0.091 | 3.293 ± 0.020 | 2.859 ± 0.024 | - |
| cpu/complex | `svd` | - | c64 | 1 | `160x160` | 4.723 ± 0.017 | - | 4.752 ± 0.028 | - | 6.236 ± 0.047 | 4.347 ± 0.011 | 4.349 ± 0.086 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 4.784 ± 0.020 | - | 4.820 ± 0.061 | - | 5.069 ± 0.020 | 5.338 ± 0.045 | 5.144 ± 0.517 | - |
| cpu/complex | `tensordot` | - | c64 | 1 | `640x640` | 37.536 ± 0.355 | - | 37.257 ± 0.192 | - | 39.928 ± 0.159 | 57.422 ± 0.119 | 41.057 ± 0.134 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 19.882 ± 0.086 | - | 19.857 ± 0.312 | - | 25.477 ± 0.204 | 25.715 ± 0.265 | 20.370 ± 0.095 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 1 | `1024x1024` | 38.902 ± 0.343 | - | unsupported | - | 44.217 ± 0.740 | 45.710 ± 0.329 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 19.097 ± 0.088 | - | unsupported | - | 21.988 ± 0.245 | 26.538 ± 0.370 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 1 | `33554432` | 105.673 ± 8.866 | - | 105.648 ± 6.402 | - | 101.069 ± 1.993 | 99.835 ± 3.168 | 115.648 ± 3.800 | 154.604 ± 10.323 |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 35.885 ± 2.211 | - | 34.687 ± 0.185 | - | 35.359 ± 0.164 | 58.071 ± 3.257 | 114.619 ± 5.447 | 65.188 ± 4.662 |
| cpu/elementwise_reduction | `add` | - | f64 | 1 | `33554432` | 117.775 ± 6.611 | - | 118.224 ± 7.733 | - | 117.398 ± 3.563 | 115.223 ± 2.636 | 132.769 ± 10.371 | 179.302 ± 8.115 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 40.249 ± 0.382 | - | 39.233 ± 0.259 | - | 40.241 ± 3.136 | 61.912 ± 0.912 | 130.587 ± 7.635 | 72.863 ± 13.119 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 1 | `4194304` | 14.030 ± 0.446 | - | 17.390 ± 0.318 | - | 54.217 ± 1.123 | 42.753 ± 0.194 | 62.388 ± 10.234 | 67.129 ± 8.194 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 7.822 ± 0.161 | - | 7.016 ± 0.095 | - | 24.559 ± 0.752 | 21.618 ± 0.087 | 62.393 ± 8.921 | 27.239 ± 8.541 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 1 | `8388608` | 8.658 ± 3.882 | - | 8.069 ± 0.124 | - | 30.938 ± 1.533 | 33.632 ± 0.214 | 31.024 ± 9.211 | 45.360 ± 7.138 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 6.289 ± 0.079 | - | 6.498 ± 0.044 | - | 11.261 ± 0.651 | 17.634 ± 0.216 | 40.297 ± 8.034 | 16.232 ± 15.768 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 1 | `33554432` | 16.804 ± 0.195 | - | 16.610 ± 0.103 | - | 42.725 ± 1.364 | 41.532 ± 0.750 | 21.488 ± 0.465 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 14.749 ± 0.063 | - | 15.087 ± 0.242 | - | 18.316 ± 9.740 | 21.906 ± 0.180 | 18.897 ± 0.089 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 1 | `8388608` | 13.408 ± 0.017 | - | 13.581 ± 0.030 | - | 49.798 ± 1.251 | 91.585 ± 0.437 | 57.215 ± 9.436 | 56.770 ± 9.161 |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 5.884 ± 0.033 | - | 6.006 ± 0.047 | - | 19.504 ± 0.235 | 46.841 ± 0.296 | 52.282 ± 14.506 | 23.532 ± 14.946 |
| cpu/elementwise_reduction | `div` | - | f64 | 1 | `33554432` | 118.303 ± 3.484 | - | 118.114 ± 8.617 | - | 110.258 ± 2.501 | 123.061 ± 0.577 | 130.041 ± 0.695 | 172.129 ± 3.387 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 39.954 ± 0.663 | - | 39.100 ± 0.272 | - | 39.813 ± 0.402 | 62.067 ± 1.796 | 130.651 ± 4.621 | 71.819 ± 1.298 |
| cpu/elementwise_reduction | `exp` | - | f64 | 1 | `8388608` | 7.968 ± 0.028 | - | 8.063 ± 0.016 | - | 38.520 ± 0.085 | 30.631 ± 0.555 | 54.164 ± 10.733 | 53.457 ± 10.142 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 3.845 ± 0.021 | - | 3.946 ± 0.039 | - | 14.211 ± 0.705 | 16.634 ± 0.528 | 49.018 ± 12.802 | 22.857 ± 15.524 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 1 | `4194304` | 10.944 ± 0.039 | - | 10.843 ± 0.027 | - | 21.481 ± 1.031 | 19.297 ± 0.470 | 30.249 ± 6.742 | 31.664 ± 9.052 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 4.635 ± 0.028 | - | 4.653 ± 0.013 | - | 7.495 ± 0.328 | 10.748 ± 0.810 | 29.435 ± 7.067 | 12.713 ± 8.191 |
| cpu/elementwise_reduction | `log` | - | f64 | 1 | `8388608` | 13.848 ± 0.047 | - | 13.971 ± 0.048 | - | 42.057 ± 1.010 | 54.721 ± 0.664 | 62.058 ± 8.597 | 66.606 ± 10.218 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 6.869 ± 0.054 | - | 6.902 ± 0.024 | - | 16.066 ± 0.468 | 28.439 ± 0.456 | 66.675 ± 14.179 | 27.317 ± 17.879 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 1 | `4194304` | 7.034 ± 0.047 | - | 6.937 ± 0.033 | - | 18.346 ± 0.885 | 30.745 ± 0.177 | 35.805 ± 8.919 | 36.986 ± 7.895 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 3.381 ± 0.010 | - | 3.408 ± 0.012 | - | 7.025 ± 0.070 | 15.611 ± 0.272 | 34.930 ± 9.519 | 15.514 ± 8.812 |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 1 | `1024x64` | 0.122 ± 0.004 | 0.136 ± 0.001 | unsupported | - | unsupported | 0.377 ± 0.004 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.151 ± 0.100 | 0.100 ± 0.138 | unsupported | - | unsupported | 0.314 ± 0.008 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 1 | `1024x64` | 0.119 ± 0.017 | 0.119 ± 0.009 | unsupported | - | unsupported | 0.380 ± 0.010 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.082 ± 0.010 | 0.094 ± 0.004 | unsupported | - | unsupported | 0.300 ± 0.006 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 1 | `33554432` | 120.740 ± 6.440 | - | 120.829 ± 8.210 | - | 117.561 ± 1.203 | 116.662 ± 1.625 | 133.052 ± 3.918 | 180.767 ± 13.106 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 39.593 ± 0.427 | - | 38.672 ± 0.368 | - | 40.031 ± 1.573 | 62.956 ± 4.498 | 133.534 ± 3.199 | 71.979 ± 1.425 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 1 | `33554432` | 116.596 ± 7.836 | - | 119.370 ± 6.985 | - | 117.222 ± 1.274 | 118.619 ± 2.310 | 133.576 ± 7.719 | 180.524 ± 8.361 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 39.213 ± 0.599 | - | 38.365 ± 0.256 | - | 41.568 ± 3.295 | 63.774 ± 5.708 | 132.400 ± 35.284 | 75.222 ± 16.222 |
| cpu/elementwise_reduction | `mul` | - | f64 | 1 | `33554432` | 114.163 ± 3.692 | - | 118.110 ± 8.069 | - | 113.989 ± 6.069 | 122.001 ± 5.446 | 133.439 ± 7.283 | 178.160 ± 1.397 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 39.888 ± 0.308 | - | 39.133 ± 0.579 | - | 42.385 ± 5.820 | 65.399 ± 2.872 | 132.911 ± 0.655 | 71.044 ± 1.350 |
| cpu/elementwise_reduction | `neg` | - | f64 | 1 | `33554432` | 97.125 ± 10.273 | - | 105.177 ± 2.858 | - | 101.075 ± 1.442 | 101.834 ± 1.122 | 116.712 ± 29.669 | 153.163 ± 2.889 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 37.835 ± 2.929 | - | 35.601 ± 1.706 | - | 35.142 ± 0.372 | 58.954 ± 14.073 | 118.118 ± 7.531 | 63.072 ± 3.262 |
| cpu/elementwise_reduction | `pow` | - | f64 | 1 | `4194304` | 45.280 ± 0.097 | - | 44.004 ± 0.147 | - | 33.578 ± 0.740 | 57.974 ± 0.124 | 107.140 ± 0.764 | 96.007 ± 11.844 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 20.673 ± 0.081 | - | 20.278 ± 0.093 | - | 12.662 ± 0.221 | 29.515 ± 0.722 | 108.229 ± 8.809 | 38.522 ± 13.528 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 1 | `8192x4096` | 7.533 ± 0.281 | - | 7.912 ± 0.230 | - | 7.621 ± 0.076 | 37.675 ± 0.142 | 7.817 ± 0.205 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 6.775 ± 0.154 | - | 6.694 ± 0.372 | - | 7.154 ± 0.205 | 18.945 ± 0.029 | 7.920 ± 0.286 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.862 ± 0.021 | - | 0.886 ± 0.038 | - | 0.706 ± 0.056 | 3.376 ± 0.011 | 0.923 ± 0.029 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.307 ± 0.039 | - | 0.313 ± 0.042 | - | 0.466 ± 0.297 | 1.759 ± 0.012 | 0.914 ± 0.043 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.743 ± 0.053 | - | 1.834 ± 0.060 | - | 2.502 ± 0.024 | 2.031 ± 0.016 | 1.179 ± 0.244 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.808 ± 0.029 | - | 0.810 ± 0.191 | - | 1.059 ± 0.019 | 1.139 ± 0.042 | 0.929 ± 0.102 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 1 | `8192x4096` | 8.041 ± 0.240 | - | 7.630 ± 0.225 | - | 7.573 ± 0.068 | 37.679 ± 0.086 | 9.302 ± 5.275 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 6.932 ± 0.098 | - | 6.751 ± 0.357 | - | 7.088 ± 0.286 | 18.939 ± 0.046 | 7.815 ± 0.112 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.834 ± 0.076 | - | 0.891 ± 0.052 | - | 0.669 ± 0.011 | 3.370 ± 0.005 | 0.896 ± 0.025 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.324 ± 0.053 | - | 0.368 ± 0.088 | - | 0.255 ± 0.026 | 1.764 ± 0.050 | 0.906 ± 0.019 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.777 ± 0.036 | - | 1.753 ± 0.043 | - | 2.475 ± 0.031 | 2.031 ± 0.013 | 1.033 ± 0.120 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.777 ± 0.042 | - | 0.899 ± 0.305 | - | 1.077 ± 0.010 | 1.108 ± 0.041 | 0.955 ± 0.131 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 1 | `8192x4096` | 8.168 ± 1.767 | - | 8.190 ± 0.358 | - | 7.397 ± 0.092 | 27.484 ± 0.093 | 7.464 ± 0.082 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 7.252 ± 0.313 | - | 7.147 ± 0.368 | - | 7.357 ± 0.161 | 14.020 ± 0.048 | 7.417 ± 0.170 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.623 ± 0.016 | - | 0.670 ± 0.029 | - | 0.578 ± 0.024 | 1.040 ± 0.013 | 0.577 ± 0.050 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.262 ± 0.023 | - | 0.348 ± 0.048 | - | 0.305 ± 0.142 | 0.593 ± 0.035 | 0.580 ± 0.042 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.347 ± 0.235 | - | 1.509 ± 0.151 | - | 2.011 ± 0.116 | 1.542 ± 0.030 | 0.703 ± 0.044 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.611 ± 0.065 | - | 0.665 ± 0.099 | - | 0.848 ± 0.095 | 0.908 ± 0.050 | 0.880 ± 0.054 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 1 | `8192x4096` | 8.229 ± 0.818 | - | 9.552 ± 0.569 | - | 7.366 ± 0.023 | 27.480 ± 0.042 | 7.702 ± 0.301 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 7.388 ± 0.209 | - | 7.447 ± 0.222 | - | 7.140 ± 0.527 | 13.876 ± 0.066 | 8.002 ± 0.176 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.654 ± 0.088 | - | 0.695 ± 0.035 | - | 0.577 ± 0.011 | 1.056 ± 0.012 | 0.591 ± 0.061 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.269 ± 0.052 | - | 0.291 ± 0.043 | - | 0.257 ± 0.021 | 0.602 ± 0.020 | 0.597 ± 0.055 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.685 ± 0.011 | 0.681 ± 0.022 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.269 ± 0.027 | 0.272 ± 0.007 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.427 ± 0.147 | 1.397 ± 0.141 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.706 ± 0.123 | 0.853 ± 0.029 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.329 ± 0.138 | - | 1.368 ± 0.082 | - | 1.896 ± 0.040 | 1.523 ± 0.022 | 0.800 ± 0.106 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.626 ± 0.077 | - | 0.604 ± 0.053 | - | 0.959 ± 0.043 | 0.879 ± 0.024 | 0.669 ± 0.041 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 1 | `8388608` | 32.040 ± 0.418 | - | 34.846 ± 0.199 | - | 50.637 ± 0.845 | 58.585 ± 0.266 | 64.228 ± 16.975 | 63.228 ± 7.137 |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 14.934 ± 0.073 | - | 13.921 ± 0.137 | - | 17.945 ± 1.140 | 31.160 ± 0.998 | 55.331 ± 12.234 | 25.835 ± 8.789 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 1 | `33554432` | 111.859 ± 2.985 | - | 114.742 ± 8.486 | - | 118.208 ± 3.195 | 186.660 ± 6.351 | 225.436 ± 9.173 | 228.774 ± 8.347 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 38.851 ± 2.188 | - | 36.784 ± 3.065 | - | 39.588 ± 2.223 | 97.393 ± 2.130 | 223.613 ± 4.365 | 93.810 ± 10.530 |
| cpu/elementwise_reduction | `select` | - | f64 | 1 | `33554432` | 114.466 ± 5.946 | - | 118.615 ± 6.366 | - | 134.116 ± 4.791 | 139.115 ± 3.241 | 135.698 ± 7.618 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 42.252 ± 1.589 | - | 41.821 ± 1.407 | - | 44.951 ± 0.475 | 70.481 ± 6.114 | 134.971 ± 1.703 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 1 | `33554432` | 101.865 ± 8.795 | - | 108.568 ± 7.709 | - | 107.686 ± 0.953 | 97.857 ± 0.474 | 118.706 ± 2.122 | 156.246 ± 2.723 |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 37.235 ± 20.446 | - | 36.501 ± 2.083 | - | 37.851 ± 1.991 | 54.603 ± 1.367 | 116.548 ± 4.162 | 65.162 ± 1.934 |
| cpu/elementwise_reduction | `sin` | - | f64 | 1 | `8388608` | 10.800 ± 0.006 | - | 10.993 ± 0.017 | - | 51.996 ± 12.414 | 92.205 ± 0.704 | 50.664 ± 11.773 | 54.735 ± 9.162 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 5.045 ± 3.263 | - | 5.165 ± 0.021 | - | 19.115 ± 0.294 | 47.129 ± 0.651 | 57.036 ± 9.948 | 31.458 ± 9.638 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 1 | `33554432` | 104.492 ± 2.230 | - | 105.675 ± 8.788 | - | 152.805 ± 2.894 | 114.167 ± 0.923 | 179.268 ± 3.610 | 183.083 ± 29.529 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 34.695 ± 0.196 | - | 34.469 ± 2.247 | - | 55.495 ± 1.105 | 59.848 ± 1.778 | 178.812 ± 5.075 | 72.684 ± 19.463 |
| cpu/elementwise_reduction | `sub` | - | f64 | 1 | `33554432` | 111.231 ± 7.423 | - | 118.126 ± 8.584 | - | 117.735 ± 3.206 | 116.763 ± 4.702 | 133.695 ± 8.325 | 179.906 ± 7.344 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 40.256 ± 0.294 | - | 39.340 ± 0.329 | - | 40.398 ± 1.404 | 65.990 ± 2.664 | 129.725 ± 34.428 | 71.334 ± 0.670 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 1 | `8388608` | 27.086 ± 0.059 | - | 27.669 ± 0.086 | - | 67.399 ± 1.205 | 30.063 ± 0.652 | 61.429 ± 12.901 | 71.611 ± 13.410 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 11.845 ± 0.026 | - | 12.062 ± 0.056 | - | 24.734 ± 0.228 | 15.542 ± 0.191 | 71.619 ± 14.379 | 26.653 ± 12.426 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 1 | `33554432` | 112.540 ± 7.092 | 112.592 ± 7.561 | unsupported | - | 138.421 ± 4.793 | 138.874 ± 5.917 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 40.743 ± 1.612 | 41.617 ± 1.656 | unsupported | - | 44.340 ± 0.438 | 74.267 ± 8.096 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 1 | `1048576+1048576` | 0.737 ± 0.064 | - | 0.717 ± 0.041 | - | 0.655 ± 0.044 | 0.663 ± 0.039 | 6.906 ± 4.048 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.306 ± 0.056 | - | 0.378 ± 0.080 | - | 0.270 ± 0.033 | 0.635 ± 0.039 | 6.556 ± 3.944 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 1 | `4194304 -> 2097152` | 0.689 ± 0.072 | - | 0.656 ± 0.096 | - | 0.585 ± 0.039 | 0.647 ± 0.061 | 6.548 ± 3.503 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.510 ± 0.229 | - | 0.473 ± 0.106 | - | 0.277 ± 0.066 | 0.708 ± 0.248 | 6.322 ± 4.212 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 1 | `2097152` | 1.054 ± 0.061 | - | unsupported | - | 0.953 ± 0.092 | 1.018 ± 0.088 | 7.369 ± 5.035 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.596 ± 0.166 | - | unsupported | - | 0.553 ± 0.044 | 0.762 ± 0.133 | 6.024 ± 3.679 | - |
| cpu/indexing_layout | `gather` | - | f64 | 1 | `262144` | 0.312 ± 0.028 | - | 0.304 ± 0.031 | - | 0.663 ± 0.021 | 0.246 ± 0.018 | 1.050 ± 0.026 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.299 ± 0.009 | - | 0.316 ± 0.010 | - | 0.322 ± 0.017 | 0.167 ± 0.003 | 1.077 ± 0.260 | - |
| cpu/indexing_layout | `pad` | - | f64 | 1 | `2097152` | 0.658 ± 0.068 | - | 0.646 ± 0.017 | - | 0.829 ± 0.044 | 0.854 ± 0.047 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.392 ± 0.106 | - | 0.410 ± 0.280 | - | 0.414 ± 0.066 | 0.854 ± 0.015 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 1 | `2097152` | 0.630 ± 0.065 | - | 0.739 ± 0.057 | - | 0.727 ± 0.110 | 0.756 ± 0.027 | 1.111 ± 10.725 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.340 ± 0.087 | - | 0.388 ± 0.110 | - | 0.327 ± 0.048 | 0.395 ± 0.028 | 7.153 ± 7.484 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 1 | `262144` | 0.606 ± 0.020 | - | 0.615 ± 0.008 | - | 0.309 ± 0.019 | 0.285 ± 0.011 | 1.143 ± 0.073 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 0.831 ± 0.007 | - | 0.650 ± 0.008 | - | 0.385 ± 0.014 | 0.323 ± 0.019 | 1.135 ± 0.012 | - |
| cpu/indexing_layout | `slice` | - | f64 | 1 | `4194304 -> 2096128` | 1.292 ± 0.070 | - | 0.001 ± 0.000 | - | 1.323 ± 0.067 | 1.183 ± 0.130 | 9.030 ± 2.987 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.843 ± 0.071 | - | 0.001 ± 0.000 | - | 0.793 ± 0.195 | 0.926 ± 0.238 | 8.482 ± 4.901 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x2x2` | 0.079 ± 0.000 | - | 0.082 ± 0.000 | - | 0.058 ± 0.000 | 0.075 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x4x4` | 0.125 ± 0.008 | - | 0.129 ± 0.001 | - | 0.080 ± 0.001 | 0.124 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x8x8` | 0.229 ± 0.002 | - | 0.267 ± 0.009 | - | 0.232 ± 0.003 | 0.261 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x128x128` | 0.036 ± 0.001 | - | 0.038 ± 0.000 | - | 0.112 ± 0.004 | 0.103 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.037 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.034 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x128x128` | 0.292 ± 0.010 | - | 0.317 ± 0.019 | - | 0.936 ± 0.008 | 0.595 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x32x32` | 0.018 ± 0.000 | - | 0.019 ± 0.000 | - | 0.031 ± 0.000 | 0.055 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.080 ± 0.001 | - | 0.081 ± 0.001 | - | 0.071 ± 0.005 | 0.058 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.126 ± 0.001 | - | 0.128 ± 0.001 | - | 0.101 ± 0.000 | 0.121 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.096 ± 0.001 | - | 0.106 ± 0.005 | - | 0.247 ± 0.010 | 0.271 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.064 ± 0.001 | - | 0.077 ± 0.005 | - | 0.145 ± 0.001 | 0.103 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.002 | - | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.156 ± 0.006 | - | 0.183 ± 0.002 | - | 1.127 ± 0.011 | 0.998 ± 0.957 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.018 ± 0.000 | - | 0.038 ± 0.002 | - | 0.046 ± 0.013 | 0.034 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x2x2` | 0.429 ± 0.009 | - | 0.432 ± 0.009 | - | 0.534 ± 0.011 | 0.668 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x4x4` | 1.651 ± 0.011 | - | 1.663 ± 0.009 | - | 1.695 ± 0.011 | 2.113 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x8x8` | 5.422 ± 0.009 | - | 5.087 ± 0.008 | - | 5.166 ± 0.017 | 7.092 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x128x128` | 1.205 ± 0.047 | - | 1.212 ± 0.024 | - | 2.695 ± 0.004 | 2.114 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x32x32` | 0.067 ± 0.002 | - | 0.068 ± 0.001 | - | 0.093 ± 0.004 | 0.135 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.001 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x8x8` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | - | 0.021 ± 0.001 | 0.061 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x8x8` | 0.021 ± 0.000 | - | 0.023 ± 0.000 | - | 0.026 ± 0.000 | 0.068 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x128x128` | 9.599 ± 0.064 | - | 9.613 ± 0.039 | - | 21.244 ± 0.196 | 16.833 ± 0.068 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x32x32` | 0.527 ± 0.010 | - | 0.514 ± 0.009 | - | 0.700 ± 0.009 | 0.786 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x4x4` | 0.014 ± 0.000 | - | 0.016 ± 0.000 | - | 0.018 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x8x8` | 0.041 ± 0.000 | - | 0.044 ± 0.000 | - | 0.047 ± 0.001 | 0.096 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.202 ± 0.009 | - | 0.228 ± 0.008 | - | 0.795 ± 0.278 | 0.668 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.666 ± 0.015 | - | 0.692 ± 0.009 | - | 1.673 ± 0.007 | 2.002 ± 0.167 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 1.915 ± 0.021 | - | 1.928 ± 0.013 | - | 7.382 ± 0.008 | 4.938 ± 0.106 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 1.199 ± 0.013 | - | 1.218 ± 0.010 | - | 1.962 ± 0.048 | 2.998 ± 0.997 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.066 ± 0.001 | - | 0.070 ± 0.001 | - | 0.139 ± 0.002 | 0.137 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.001 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.003 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.002 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | - | 0.021 ± 0.000 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.012 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.022 ± 0.000 | - | 0.024 ± 0.000 | - | 0.026 ± 0.000 | 0.044 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 4.287 ± 0.023 | - | 4.337 ± 0.019 | - | 15.178 ± 0.044 | 24.499 ± 6.099 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.014 ± 0.002 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.211 ± 0.012 | - | 0.240 ± 0.010 | - | 1.050 ± 0.010 | 0.702 ± 2.990 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.014 ± 0.000 | - | 0.016 ± 0.000 | - | 0.018 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.042 ± 0.000 | - | 0.046 ± 0.004 | - | 0.047 ± 0.000 | 0.077 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x2x2` | 0.391 ± 0.017 | - | 0.396 ± 0.007 | - | 0.330 ± 0.011 | 0.304 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x4x4` | 1.494 ± 0.009 | - | 1.497 ± 0.012 | - | 1.493 ± 0.018 | 1.483 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x8x8` | 4.538 ± 0.015 | - | 4.545 ± 0.006 | - | 4.375 ± 0.019 | 5.014 ± 0.064 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x128x128` | 0.705 ± 0.011 | - | 0.707 ± 0.007 | - | 1.087 ± 0.008 | 1.183 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x32x32` | 0.064 ± 0.001 | - | 0.065 ± 0.002 | - | 0.066 ± 0.001 | 0.111 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | - | 0.018 ± 0.001 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x8x8` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | - | 0.022 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x128x128` | 5.626 ± 0.031 | - | 5.603 ± 0.013 | - | 8.501 ± 0.028 | 8.955 ± 0.064 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x32x32` | 0.479 ± 0.010 | - | 0.477 ± 0.010 | - | 0.484 ± 0.048 | 0.607 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.016 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x8x8` | 0.037 ± 0.000 | - | 0.039 ± 0.000 | - | 0.040 ± 0.000 | 0.079 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.392 ± 0.017 | - | 0.393 ± 0.015 | - | 0.544 ± 0.009 | 0.284 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 0.599 ± 0.009 | - | 0.624 ± 0.037 | - | 1.495 ± 0.013 | 1.349 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 1.684 ± 0.008 | - | 1.714 ± 0.004 | - | 6.232 ± 0.042 | 2.930 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 0.704 ± 0.018 | - | 0.716 ± 0.007 | - | 1.007 ± 0.034 | 1.350 ± 0.153 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.063 ± 0.005 | - | 0.064 ± 0.002 | - | 0.098 ± 0.004 | 0.085 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.014 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | - | 0.018 ± 0.001 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.016 ± 0.003 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.019 ± 0.000 | - | 0.022 ± 0.000 | - | 0.023 ± 0.001 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 2.343 ± 0.011 | - | 2.388 ± 0.012 | - | 7.977 ± 0.149 | 10.982 ± 1.318 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.188 ± 0.007 | - | 0.212 ± 0.007 | - | 0.723 ± 0.004 | 0.336 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.024 ± 0.003 | 0.021 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.038 ± 0.000 | - | 0.040 ± 0.000 | - | 0.040 ± 0.005 | 0.069 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x2x2` | 0.340 ± 0.024 | - | 0.341 ± 0.008 | - | 0.167 ± 0.001 | 0.286 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x4x4` | 1.099 ± 0.005 | - | 1.100 ± 0.013 | - | 0.726 ± 0.025 | 1.441 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x8x8` | 3.042 ± 0.239 | - | 2.965 ± 0.015 | - | 2.286 ± 0.013 | 4.975 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x128x128` | 0.492 ± 0.008 | - | 0.520 ± 0.022 | - | 0.440 ± 0.007 | 1.120 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x32x32` | 0.037 ± 0.001 | - | 0.039 ± 0.001 | - | 0.031 ± 0.001 | 0.110 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x8x8` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.014 ± 0.001 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.015 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x128x128` | 3.904 ± 0.014 | - | 4.031 ± 0.011 | - | 3.477 ± 0.006 | 8.777 ± 0.098 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.003 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x32x32` | 0.274 ± 0.009 | - | 0.277 ± 0.008 | - | 0.197 ± 0.008 | 0.596 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x8x8` | 0.024 ± 0.000 | - | 0.026 ± 0.001 | - | 0.024 ± 0.000 | 0.063 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.339 ± 0.013 | - | 0.336 ± 0.006 | - | 0.282 ± 0.009 | 0.278 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 0.412 ± 0.008 | - | 0.421 ± 0.041 | - | 0.720 ± 0.011 | 0.951 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 1.031 ± 0.005 | - | 1.055 ± 0.004 | - | 2.763 ± 0.006 | 2.901 ± 0.067 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.503 ± 0.012 | - | 0.512 ± 0.010 | - | 0.594 ± 0.009 | 1.318 ± 0.688 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.037 ± 0.001 | - | 0.038 ± 0.001 | - | 0.040 ± 0.003 | 0.099 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.002 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.010 ± 0.003 | - | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.013 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.016 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.381 ± 0.007 | - | 1.405 ± 0.010 | - | 4.586 ± 0.027 | 10.937 ± 1.116 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.102 ± 0.001 | - | 0.125 ± 0.003 | - | 0.243 ± 0.010 | 0.328 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.016 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.024 ± 0.000 | - | 0.026 ± 0.000 | - | 0.024 ± 0.000 | 0.055 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x2x2` | 0.118 ± 0.001 | - | 0.120 ± 0.002 | - | 0.145 ± 0.010 | 0.102 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x4x4` | 0.212 ± 0.014 | - | 0.215 ± 0.001 | - | 0.202 ± 0.009 | 0.178 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x8x8` | 0.601 ± 0.010 | - | 0.608 ± 0.019 | - | 0.420 ± 0.009 | 0.474 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x128x128` | 0.099 ± 0.002 | - | 0.104 ± 0.008 | - | 0.134 ± 0.002 | 0.175 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x32x32` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.015 ± 0.001 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x64x24` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.016 ± 0.001 | 0.034 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.037 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.039 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x128x128` | 0.772 ± 0.013 | - | 0.770 ± 0.009 | - | 1.013 ± 0.006 | 0.992 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x32x32` | 0.048 ± 0.000 | - | 0.051 ± 0.000 | - | 0.060 ± 0.001 | 0.079 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.035 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.043 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.118 ± 0.001 | - | 0.128 ± 0.006 | - | 0.124 ± 0.001 | 0.097 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.212 ± 0.009 | - | 0.215 ± 0.005 | - | 0.166 ± 0.001 | 0.151 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.254 ± 0.007 | - | 0.275 ± 0.004 | - | 0.290 ± 0.011 | 0.505 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.149 ± 0.003 | - | 0.160 ± 0.006 | - | 0.167 ± 0.004 | 0.147 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.009 ± 0.001 | - | 0.011 ± 0.000 | - | 0.024 ± 0.002 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.015 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.009 ± 0.000 | - | 0.011 ± 0.001 | - | 0.026 ± 0.003 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.015 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.002 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.018 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.375 ± 0.009 | - | 0.398 ± 0.017 | - | 0.496 ± 0.013 | 0.731 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.001 | - | 0.018 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.033 ± 0.001 | - | 0.055 ± 0.001 | - | 0.053 ± 0.003 | 0.104 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.019 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.021 ± 0.000 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x2x2` | 0.226 ± 0.008 | - | 0.228 ± 0.017 | - | 0.170 ± 0.001 | 0.241 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x4x4` | 0.501 ± 0.005 | - | 0.509 ± 0.009 | - | 0.414 ± 0.009 | 0.643 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x8x8` | 1.297 ± 0.016 | - | 1.307 ± 0.015 | - | 1.044 ± 0.006 | 1.705 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x128x128` | 0.227 ± 0.017 | - | 0.233 ± 0.009 | - | 0.447 ± 0.013 | 0.519 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x32x32` | 0.017 ± 0.001 | - | 0.018 ± 0.001 | - | 0.019 ± 0.000 | 0.055 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x64x24` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.022 ± 0.000 | 0.053 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.007 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.008 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x128x128` | 1.797 ± 0.008 | - | 1.793 ± 0.010 | - | 3.473 ± 0.016 | 3.790 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x32x32` | 0.102 ± 0.001 | - | 0.101 ± 0.001 | - | 0.128 ± 0.001 | 0.168 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x8x8` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.012 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.226 ± 0.011 | - | 0.229 ± 0.002 | - | 0.248 ± 0.007 | 0.235 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.193 ± 0.001 | - | 0.217 ± 0.012 | - | 0.588 ± 0.008 | 0.596 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.470 ± 0.010 | - | 0.492 ± 0.014 | - | 1.545 ± 0.011 | 0.974 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.229 ± 0.017 | - | 0.230 ± 0.010 | - | 0.413 ± 0.021 | 1.018 ± 1.081 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.017 ± 0.002 | - | 0.018 ± 0.007 | - | 0.032 ± 0.000 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.013 ± 0.001 | - | 0.014 ± 0.000 | - | 0.036 ± 0.000 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.006 ± 0.000 | - | 0.010 ± 0.004 | - | 0.012 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 0.838 ± 0.007 | - | 0.865 ± 0.007 | - | 3.180 ± 0.102 | 8.345 ± 0.955 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.051 ± 0.002 | - | 0.070 ± 0.003 | - | 0.212 ± 0.008 | 0.146 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.019 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.156 ± 0.025 | - | 0.128 ± 0.001 | - | 0.074 ± 0.001 | 0.197 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.232 ± 0.009 | - | 0.203 ± 0.009 | - | 0.116 ± 0.001 | 0.266 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.649 ± 0.016 | - | 0.625 ± 0.009 | - | 0.335 ± 0.010 | 0.576 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x128x128,rhs=1` | 0.076 ± 0.001 | - | 0.078 ± 0.001 | - | 0.111 ± 0.005 | 0.135 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x32x32,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.018 ± 0.001 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.013 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x128x128,rhs=1` | 0.586 ± 0.015 | - | 0.577 ± 0.016 | - | 0.811 ± 0.013 | 0.834 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x32x32,rhs=1` | 0.041 ± 0.000 | - | 0.045 ± 0.000 | - | 0.057 ± 0.001 | 0.078 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x8x8,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.014 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.153 ± 0.001 | - | 0.127 ± 0.005 | - | 0.098 ± 0.002 | 0.182 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.113 ± 0.001 | - | 0.132 ± 0.006 | - | 0.134 ± 0.013 | 0.286 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.268 ± 0.009 | - | 0.282 ± 0.009 | - | 0.301 ± 0.012 | 0.650 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.108 ± 0.011 | - | 0.129 ± 0.007 | - | 0.148 ± 0.004 | 0.124 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.017 ± 0.002 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.007 ± 0.001 | - | 0.009 ± 0.000 | - | 0.027 ± 0.002 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.017 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.002 | - | 0.005 ± 0.000 | - | 0.017 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.002 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.020 ± 0.003 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.019 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.279 ± 0.013 | - | 0.325 ± 0.014 | - | 0.444 ± 0.017 | 0.592 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.019 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.029 ± 0.000 | - | 0.055 ± 0.003 | - | 0.047 ± 0.001 | 0.119 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.019 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.022 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x2x2` | 1.000 ± 0.019 | - | 0.994 ± 0.011 | - | 1.182 ± 0.010 | 1.566 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x4x4` | 3.387 ± 0.976 | - | 3.911 ± 0.955 | - | 4.002 ± 0.007 | 4.069 ± 2.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x8x8` | 8.636 ± 0.055 | - | 8.471 ± 0.029 | - | 12.033 ± 0.043 | 11.766 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x128x128` | 2.915 ± 0.030 | - | 2.941 ± 0.023 | - | 4.644 ± 0.046 | 3.475 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x32x32` | 0.127 ± 0.001 | - | 0.126 ± 0.008 | - | 0.178 ± 0.005 | 0.173 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x64x24` | 0.102 ± 0.015 | - | 0.103 ± 0.002 | - | 0.162 ± 0.006 | 0.166 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x8x8` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.020 ± 0.000 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x2x2` | 0.005 ± 0.004 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x4x4` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.018 ± 0.001 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x8x8` | 0.027 ± 0.000 | - | 0.029 ± 0.000 | - | 0.044 ± 0.001 | 0.047 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.022 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x8x8` | 0.036 ± 0.000 | - | 0.037 ± 0.000 | - | 0.057 ± 0.001 | 0.062 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x128x128` | 23.083 ± 0.070 | - | 23.275 ± 0.857 | - | 36.810 ± 0.121 | 27.186 ± 0.109 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x2x2` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.015 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x32x32` | 0.987 ± 0.007 | - | 0.956 ± 0.029 | - | 1.328 ± 0.019 | 1.202 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x4x4` | 0.025 ± 0.000 | - | 0.027 ± 0.000 | - | 0.039 ± 0.001 | 0.044 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x8x8` | 0.068 ± 0.000 | - | 0.069 ± 0.000 | - | 0.104 ± 0.002 | 0.121 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 0.428 ± 0.013 | - | 0.450 ± 0.011 | - | 1.140 ± 0.044 | 1.597 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 1.107 ± 0.004 | - | 1.135 ± 0.014 | - | 3.920 ± 0.009 | 1.998 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 3.071 ± 0.006 | - | 3.102 ± 0.011 | - | 14.417 ± 0.204 | 6.032 ± 0.262 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 2.928 ± 0.017 | - | 2.925 ± 0.045 | - | 4.020 ± 0.024 | 4.492 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.125 ± 0.002 | - | 0.128 ± 0.006 | - | 0.268 ± 0.014 | 0.165 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.099 ± 0.008 | - | 0.102 ± 0.002 | - | 0.235 ± 0.012 | 0.180 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.020 ± 0.001 | 0.027 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.014 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | - | 0.019 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.027 ± 0.000 | - | 0.029 ± 0.000 | - | 0.043 ± 0.000 | 0.049 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.015 ± 0.000 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.022 ± 0.000 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.035 ± 0.001 | - | 0.038 ± 0.002 | - | 0.056 ± 0.000 | 0.062 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 10.798 ± 0.027 | - | 10.876 ± 0.062 | - | 31.212 ± 0.116 | 57.389 ± 39.637 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.022 ± 0.002 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.428 ± 0.009 | - | 0.459 ± 0.009 | - | 2.006 ± 0.012 | 0.600 ± 0.103 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.025 ± 0.000 | - | 0.027 ± 0.001 | - | 0.038 ± 0.001 | 0.044 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.067 ± 0.000 | - | 0.070 ± 0.001 | - | 0.103 ± 0.000 | 0.132 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x2x2` | 0.784 ± 0.009 | - | 0.782 ± 0.011 | - | 0.834 ± 0.015 | 0.959 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x4x4` | 2.321 ± 0.016 | - | 2.332 ± 0.025 | - | 3.340 ± 0.013 | 3.056 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x8x8` | 6.961 ± 0.025 | - | 7.009 ± 0.174 | - | 10.399 ± 0.067 | 9.604 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x128x128` | 1.596 ± 0.095 | - | 1.582 ± 0.013 | - | 1.997 ± 0.026 | 1.814 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x32x32` | 0.104 ± 0.003 | - | 0.102 ± 0.002 | - | 0.123 ± 0.005 | 0.136 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x64x24` | 0.072 ± 0.002 | - | 0.071 ± 0.001 | - | 0.099 ± 0.003 | 0.120 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x8x8` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.018 ± 0.001 | 0.023 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.017 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x8x8` | 0.022 ± 0.000 | - | 0.024 ± 0.000 | - | 0.036 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.020 ± 0.000 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x8x8` | 0.029 ± 0.000 | - | 0.032 ± 0.000 | - | 0.047 ± 0.001 | 0.049 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x128x128` | 12.392 ± 0.068 | - | 12.421 ± 0.095 | - | 15.691 ± 0.027 | 14.228 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x2x2` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x32x32` | 0.785 ± 0.006 | - | 0.820 ± 0.127 | - | 0.936 ± 0.011 | 0.888 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x4x4` | 0.021 ± 0.001 | - | 0.023 ± 0.000 | - | 0.033 ± 0.001 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x8x8` | 0.056 ± 0.001 | - | 0.059 ± 0.007 | - | 0.087 ± 0.003 | 0.116 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.778 ± 0.010 | - | 0.782 ± 0.006 | - | 0.800 ± 0.383 | 0.982 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 0.908 ± 0.002 | - | 0.934 ± 0.002 | - | 3.284 ± 0.009 | 1.516 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 2.454 ± 0.010 | - | 2.497 ± 0.015 | - | 12.944 ± 0.033 | 4.918 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 1.549 ± 0.012 | - | 1.572 ± 0.002 | - | 2.372 ± 0.019 | 2.516 ± 0.509 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.019 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.102 ± 0.003 | - | 0.103 ± 0.001 | - | 0.189 ± 0.007 | 0.149 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.005 ± 0.003 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.073 ± 0.024 | - | 0.072 ± 0.001 | - | 0.146 ± 0.003 | 0.134 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.015 ± 0.006 | - | 0.017 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.013 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.017 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.022 ± 0.001 | - | 0.024 ± 0.000 | - | 0.036 ± 0.001 | 0.040 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.014 ± 0.002 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.020 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.029 ± 0.000 | - | 0.031 ± 0.000 | - | 0.046 ± 0.000 | 0.050 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 5.343 ± 0.012 | - | 5.402 ± 0.020 | - | 18.313 ± 0.346 | 19.985 ± 2.226 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.018 ± 0.001 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.318 ± 0.014 | - | 0.339 ± 0.011 | - | 1.399 ± 0.009 | 0.453 ± 0.067 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.020 ± 0.000 | - | 0.022 ± 0.000 | - | 0.033 ± 0.001 | 0.037 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.056 ± 0.004 | - | 0.058 ± 0.000 | - | 0.087 ± 0.004 | 0.106 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x2x2` | 0.464 ± 0.009 | - | unsupported | - | 0.261 ± 0.009 | 0.528 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x4x4` | 1.635 ± 0.018 | - | unsupported | - | 1.430 ± 0.008 | 2.024 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x8x8` | 4.477 ± 0.417 | - | unsupported | - | 3.929 ± 0.009 | 5.197 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x128x128` | 0.995 ± 0.005 | - | unsupported | - | 0.919 ± 0.011 | 0.927 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x32x32` | 0.048 ± 0.001 | - | unsupported | - | 0.048 ± 0.002 | 0.055 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x64x24` | 0.035 ± 0.001 | - | unsupported | - | 0.039 ± 0.001 | 0.048 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | unsupported | - | 0.018 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x8x8` | 0.019 ± 0.000 | - | unsupported | - | 0.022 ± 0.000 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x128x128` | 7.959 ± 0.388 | - | unsupported | - | 7.239 ± 0.473 | 7.174 ± 0.616 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x32x32` | 0.355 ± 0.007 | - | unsupported | - | 0.329 ± 0.008 | 0.376 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x4x4` | 0.014 ± 0.000 | - | unsupported | - | 0.017 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x8x8` | 0.036 ± 0.000 | - | unsupported | - | 0.037 ± 0.000 | 0.048 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.462 ± 0.009 | - | unsupported | - | 0.405 ± 0.009 | 0.567 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 0.591 ± 0.010 | - | unsupported | - | 1.403 ± 0.009 | 1.032 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.484 ± 0.011 | - | unsupported | - | 5.615 ± 0.020 | 2.669 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 1.068 ± 0.002 | - | unsupported | - | 1.183 ± 0.015 | 1.398 ± 0.066 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.056 ± 0.002 | - | unsupported | - | 0.066 ± 0.003 | 0.055 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.010 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.041 ± 0.002 | - | unsupported | - | 0.055 ± 0.002 | 0.060 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.010 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | - | 0.015 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.018 ± 0.000 | - | unsupported | - | 0.018 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.010 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | unsupported | - | 0.016 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.024 ± 0.000 | - | unsupported | - | 0.022 ± 0.000 | 0.030 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 2.632 ± 0.013 | - | unsupported | - | 9.181 ± 0.024 | 11.223 ± 0.066 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.011 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.126 ± 0.002 | - | unsupported | - | 0.329 ± 0.017 | 0.243 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.014 ± 0.000 | - | unsupported | - | 0.026 ± 0.002 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.045 ± 0.002 | - | unsupported | - | 0.037 ± 0.000 | 0.049 ± 0.010 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x16x16,rhs=1` | 1.223 ± 0.017 | - | unsupported | - | 0.790 ± 0.007 | 2.712 ± 0.020 | 2.069 ± 0.165 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.094 ± 0.000 | - | unsupported | - | 0.046 ± 0.002 | 0.077 ± 0.004 | 0.115 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.156 ± 0.018 | - | unsupported | - | 0.070 ± 0.002 | 0.135 ± 0.003 | 0.185 ± 0.137 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.455 ± 0.024 | - | unsupported | - | 0.201 ± 0.011 | 0.386 ± 0.017 | 0.582 ± 0.208 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.497 ± 0.015 | - | unsupported | - | 0.386 ± 0.008 | 0.848 ± 0.038 | 2.160 ± 1.031 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.154 ± 0.002 | - | unsupported | - | 0.049 ± 0.001 | 0.070 ± 0.003 | 0.103 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.252 ± 0.010 | - | unsupported | - | 0.059 ± 0.001 | 0.128 ± 0.007 | 0.181 ± 0.014 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.205 ± 0.005 | - | unsupported | - | 0.124 ± 0.001 | 0.410 ± 0.007 | 0.707 ± 0.032 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.549 ± 0.012 | - | unsupported | - | 0.301 ± 0.009 | 0.646 ± 0.017 | 0.292 ± 0.010 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.051 ± 0.000 | - | unsupported | - | 0.033 ± 0.000 | 0.140 ± 0.009 | 0.056 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.061 ± 0.001 | - | unsupported | - | 0.050 ± 0.001 | 0.173 ± 0.005 | 0.084 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.197 ± 0.003 | - | unsupported | - | 0.138 ± 0.003 | 0.270 ± 0.016 | 0.144 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.284 ± 0.009 | - | unsupported | - | 0.436 ± 0.009 | 0.727 ± 0.037 | 0.290 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.081 ± 0.001 | - | unsupported | - | 0.056 ± 0.001 | 0.127 ± 0.002 | 0.054 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.101 ± 0.001 | - | unsupported | - | 0.077 ± 0.002 | 0.271 ± 0.017 | 0.082 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.121 ± 0.001 | - | unsupported | - | 0.182 ± 0.001 | 0.280 ± 0.019 | 0.144 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.303 ± 0.009 | - | 0.277 ± 0.009 | - | 0.160 ± 0.001 | 0.302 ± 0.077 | 0.168 ± 0.005 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.041 ± 0.000 | - | 0.044 ± 0.000 | - | 0.055 ± 0.001 | 0.056 ± 0.001 | 0.042 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.048 ± 0.000 | - | 0.051 ± 0.000 | - | 0.068 ± 0.001 | 0.069 ± 0.001 | 0.058 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.123 ± 0.001 | - | 0.126 ± 0.001 | - | 0.097 ± 0.009 | 0.122 ± 0.001 | 0.096 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.127 ± 0.001 | - | 0.141 ± 0.001 | - | 0.208 ± 0.009 | 0.395 ± 0.051 | 0.165 ± 0.004 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.064 ± 0.003 | - | 0.043 ± 0.000 | - | 0.097 ± 0.001 | 0.058 ± 0.001 | 0.047 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.047 ± 0.000 | - | 0.050 ± 0.001 | - | 0.110 ± 0.002 | 0.126 ± 0.002 | 0.065 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.061 ± 0.000 | - | 0.078 ± 0.009 | - | 0.142 ± 0.009 | 0.152 ± 0.003 | 0.098 ± 0.003 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 1 | `1536x1536` | 27.772 ± 0.281 | - | 27.867 ± 0.788 | - | 53.296 ± 0.358 | 61.052 ± 1.421 | 47.792 ± 5.403 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 15.239 ± 0.097 | - | 15.418 ± 0.147 | - | 19.792 ± 0.318 | 37.982 ± 2.142 | 37.407 ± 3.149 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 1 | `1024x1024` | 18.040 ± 0.371 | - | 15.679 ± 0.129 | - | 22.442 ± 0.169 | 20.357 ± 0.229 | 18.267 ± 2.171 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 13.678 ± 0.194 | - | 14.024 ± 0.829 | - | 9.570 ± 0.155 | 12.988 ± 0.650 | 10.926 ± 0.861 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 1 | `160x160` | 5.805 ± 0.033 | - | 5.813 ± 0.016 | - | 6.463 ± 0.039 | 6.117 ± 0.031 | 6.182 ± 0.385 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 7.488 ± 0.026 | - | 8.249 ± 2.925 | - | 9.093 ± 0.306 | 8.796 ± 0.098 | 8.563 ± 0.093 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 1 | `192x192` | 6.961 ± 0.019 | - | 6.993 ± 0.035 | - | 7.140 ± 0.024 | 7.314 ± 0.028 | 7.094 ± 0.055 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 9.204 ± 0.016 | - | 8.719 ± 0.121 | - | 9.767 ± 0.179 | 10.837 ± 0.053 | 10.431 ± 0.030 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 1 | `512x512` | 12.912 ± 0.047 | - | 12.733 ± 0.138 | - | 15.658 ± 0.095 | 31.953 ± 0.617 | 11.503 ± 0.127 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 9.766 ± 0.052 | - | 9.741 ± 0.057 | - | 26.626 ± 3.753 | 26.988 ± 8.971 | 9.219 ± 0.315 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `256x128` | 0.251 ± 0.007 | 0.249 ± 0.009 | unsupported | - | 0.490 ± 0.008 | 0.587 ± 0.039 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `768x384` | 4.628 ± 0.023 | 4.622 ± 0.046 | unsupported | - | 7.033 ± 0.063 | 7.549 ± 0.039 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.280 ± 0.003 | 0.406 ± 0.002 | unsupported | - | 0.418 ± 0.074 | 1.540 ± 1.338 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 3.377 ± 0.138 | 3.684 ± 0.076 | unsupported | - | 4.658 ± 0.020 | 8.924 ± 0.113 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 1 | `768x768` | 27.346 ± 0.496 | - | 27.157 ± 0.521 | - | 36.306 ± 0.519 | 35.215 ± 0.413 | 24.818 ± 0.540 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 15.016 ± 0.342 | - | 14.440 ± 0.084 | - | 18.506 ± 0.341 | 19.894 ± 0.253 | 14.366 ± 0.510 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 1 | `768x384,rhs=16` | - | 9.965 ± 0.069 | 9.990 ± 0.106 | - | 7.305 ± 0.054 | 45.631 ± 0.290 | 6.297 ± 0.135 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 6.309 ± 0.029 | 6.601 ± 0.079 | - | 5.152 ± 0.058 | 44.324 ± 2.412 | 4.727 ± 0.056 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 1 | `1024x1024` | 17.672 ± 0.136 | - | 17.966 ± 0.275 | - | 27.741 ± 0.369 | 27.224 ± 0.185 | 20.939 ± 13.774 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 12.350 ± 0.087 | - | 11.494 ± 0.060 | - | 13.625 ± 0.178 | 20.039 ± 1.766 | 22.086 ± 12.893 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 1 | `2048x2048` | 0.642 ± 0.044 | - | 0.671 ± 0.033 | - | 0.950 ± 0.018 | 4.836 ± 0.067 | 2.313 ± 0.019 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.271 ± 0.140 | - | 0.280 ± 0.062 | - | 0.947 ± 0.036 | 11.322 ± 0.806 | 2.311 ± 0.010 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 1 | `512x256` | 12.844 ± 0.223 | - | 12.476 ± 0.320 | - | 17.179 ± 0.120 | 16.174 ± 0.039 | 17.674 ± 1.304 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 13.774 ± 0.180 | - | 11.871 ± 0.072 | - | 14.178 ± 0.098 | 17.438 ± 0.547 | 16.729 ± 0.265 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 1 | `512x256` | 12.849 ± 0.186 | - | 12.850 ± 0.392 | - | 17.080 ± 0.132 | 16.082 ± 0.041 | 15.769 ± 0.185 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 13.547 ± 0.052 | - | 11.942 ± 0.201 | - | 14.274 ± 0.071 | 18.107 ± 1.716 | 16.778 ± 0.974 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `256x128` | 0.699 ± 0.028 | 0.729 ± 0.004 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `768x384` | 15.420 ± 0.889 | 15.334 ± 0.189 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.732 ± 0.035 | 0.750 ± 0.003 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 9.395 ± 0.467 | 9.004 ± 0.193 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `256x128` | 0.711 ± 0.029 | 0.732 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `768x384` | 14.806 ± 0.319 | 15.040 ± 0.203 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.722 ± 0.007 | 0.746 ± 0.004 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 9.272 ± 0.487 | 9.043 ± 0.088 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 1 | `1024x1024` | 18.086 ± 0.528 | - | 15.679 ± 0.335 | - | 22.405 ± 0.130 | 20.273 ± 0.071 | 18.455 ± 0.473 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 13.953 ± 0.165 | - | 9.701 ± 4.526 | - | 9.659 ± 0.169 | 12.315 ± 1.717 | 10.775 ± 3.647 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 1 | `768x384` | - | 42.683 ± 0.397 | 42.069 ± 0.485 | - | 50.075 ± 0.235 | 49.373 ± 0.125 | 50.608 ± 2.621 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 26.065 ± 0.189 | 26.293 ± 0.951 | - | 32.808 ± 0.224 | 42.276 ± 1.258 | 42.241 ± 3.728 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 1 | `4096x4096,rhs=64` | 26.342 ± 0.411 | - | 26.973 ± 0.405 | - | 25.708 ± 0.051 | 127.898 ± 4.455 | 26.515 ± 1.157 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 14.343 ± 0.098 | - | 15.069 ± 0.173 | - | 21.255 ± 3.420 | 120.650 ± 6.218 | 17.733 ± 0.874 | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `1024x64` | 0.078 ± 0.003 | 0.078 ± 0.000 | 0.079 ± 0.000 | 1 | 0.128 ± 0.025 | 0.122 ± 0.006 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `4096x256` | 1.261 ± 0.004 | 1.300 ± 0.004 | 1.241 ± 0.010 | 1 | 1.357 ± 0.011 | 1.048 ± 0.369 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.047 ± 0.000 | 0.048 ± 0.001 | 0.057 ± 0.009 | 1 | 0.065 ± 0.002 | 0.087 ± 0.026 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.588 ± 0.009 | 0.589 ± 0.004 | 0.591 ± 0.007 | 1 | 0.648 ± 0.086 | 0.184 ± 0.317 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `1024x64` | 0.038 ± 0.002 | 0.038 ± 0.000 | 0.039 ± 0.000 | 1 | 0.037 ± 0.001 | 0.174 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `4096x256` | 0.612 ± 0.002 | 0.649 ± 0.008 | 0.592 ± 0.003 | 1 | 1.293 ± 0.021 | 2.040 ± 0.039 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.027 ± 0.000 | 0.028 ± 0.000 | 0.030 ± 0.005 | 1 | 0.083 ± 0.026 | 0.116 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.318 ± 0.002 | 0.317 ± 0.005 | 0.302 ± 0.009 | 1 | 0.496 ± 0.009 | 0.865 ± 0.058 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `1024x64` | 0.105 ± 0.000 | 0.105 ± 0.000 | 0.106 ± 0.000 | 1 | 0.111 ± 0.003 | 0.146 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `4096x256` | 1.712 ± 0.003 | 1.723 ± 0.008 | 1.676 ± 0.010 | 1 | 2.517 ± 0.064 | 1.456 ± 0.032 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.057 ± 0.000 | 0.059 ± 0.001 | 0.060 ± 0.005 | 1 | 0.073 ± 0.004 | 0.103 ± 0.008 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 0.791 ± 0.002 | 0.789 ± 0.008 | 0.786 ± 0.195 | 1 | 0.986 ± 0.003 | 0.801 ± 0.019 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.046 ± 0.002 | 0.046 ± 0.001 | 0.046 ± 0.001 | 1 | 0.082 ± 0.001 | 0.156 ± 0.004 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.443 ± 0.003 | 0.448 ± 0.006 | 0.451 ± 0.065 | 1 | 0.688 ± 0.007 | 1.586 ± 0.020 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.032 ± 0.000 | 0.036 ± 0.002 | 0.048 ± 0.010 | 1 | 0.055 ± 0.003 | 0.154 ± 0.001 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.166 ± 0.004 | 0.182 ± 0.006 | 0.183 ± 0.008 | 1 | 0.298 ± 0.018 | 0.979 ± 0.071 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.027 ± 0.005 | 0.024 ± 0.005 | 0.024 ± 0.002 | 1 | 0.172 ± 0.004 | 0.147 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.533 ± 0.009 | 0.532 ± 0.021 | 0.516 ± 0.013 | 1 | 1.272 ± 0.023 | 1.625 ± 0.036 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.029 ± 0.002 | 0.035 ± 0.003 | 0.039 ± 0.006 | 1 | 0.133 ± 0.003 | 0.137 ± 0.013 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.255 ± 0.009 | 0.282 ± 0.056 | 0.275 ± 0.093 | 1 | 1.305 ± 0.149 | 0.952 ± 0.031 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.053 ± 0.001 | 0.053 ± 0.000 | 0.054 ± 0.001 | 1 | 0.043 ± 0.001 | 0.201 ± 0.003 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.626 ± 0.006 | 0.619 ± 0.009 | 0.608 ± 0.015 | 1 | 0.729 ± 0.012 | 2.416 ± 0.034 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.056 ± 0.000 | 0.068 ± 0.000 | 0.069 ± 0.000 | 1 | 0.046 ± 0.003 | 0.191 ± 0.007 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.308 ± 0.020 | 0.312 ± 0.007 | 0.315 ± 0.002 | 1 | 0.339 ± 0.002 | 1.446 ± 0.049 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.058 ± 0.001 | 0.056 ± 0.003 | 0.059 ± 0.003 | 1 | 0.039 ± 0.001 | 0.161 ± 0.003 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.011 ± 0.042 | 1.032 ± 0.120 | 0.926 ± 0.011 | 1 | 0.887 ± 0.015 | 1.872 ± 0.027 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.051 ± 0.002 | 0.057 ± 0.003 | 0.060 ± 0.001 | 1 | 0.108 ± 0.001 | 0.152 ± 0.004 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.457 ± 0.008 | 0.495 ± 0.007 | 0.489 ± 0.006 | 1 | 0.500 ± 0.015 | 1.062 ± 0.277 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.062 ± 0.001 | 0.081 ± 0.001 | 0.083 ± 0.000 | 1 | unsupported | 0.219 ± 0.004 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.728 ± 0.005 | 0.906 ± 0.054 | 0.900 ± 0.011 | 1 | unsupported | 3.157 ± 0.021 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.062 ± 0.000 | 0.074 ± 0.000 | 0.075 ± 0.000 | 1 | unsupported | 0.224 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.391 ± 0.004 | 0.399 ± 0.003 | 0.402 ± 0.008 | 1 | unsupported | 1.855 ± 0.103 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.048 ± 0.001 | 0.049 ± 0.002 | 0.047 ± 0.000 | 1 | unsupported | 0.177 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.811 ± 0.024 | 0.850 ± 0.018 | 0.811 ± 0.086 | 1 | unsupported | 2.563 ± 0.054 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.050 ± 0.001 | 0.060 ± 0.004 | 0.063 ± 0.000 | 1 | unsupported | 0.183 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.424 ± 0.008 | 0.462 ± 0.005 | 0.457 ± 0.010 | 1 | unsupported | 1.601 ± 0.101 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.011 ± 0.000 | 0.011 ± 0.000 | 0.012 ± 0.000 | 3 | 0.010 ± 0.000 | 0.036 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.060 ± 0.003 | 0.062 ± 0.001 | 0.063 ± 0.002 | 3 | 0.061 ± 0.004 | 0.256 ± 0.005 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.018 ± 0.000 | 0.033 ± 0.002 | 0.037 ± 0.001 | 3 | 0.011 ± 0.000 | 0.028 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.049 ± 0.005 | 0.068 ± 0.002 | 0.069 ± 0.002 | 3 | 0.039 ± 0.002 | 0.223 ± 0.003 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.000 | 3 | 0.012 ± 0.000 | 0.034 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.080 ± 0.002 | 0.080 ± 0.003 | 0.082 ± 0.002 | 3 | 0.181 ± 0.004 | 0.206 ± 0.004 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.018 ± 0.000 | 0.035 ± 0.001 | 0.037 ± 0.001 | 3 | 0.011 ± 0.000 | 0.026 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.058 ± 0.002 | 0.076 ± 0.002 | 0.077 ± 0.002 | 3 | 0.114 ± 0.002 | 0.134 ± 0.070 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.027 ± 0.001 | 0.025 ± 0.002 | 0.027 ± 0.001 | 1 | 0.035 ± 0.007 | 0.150 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.244 ± 0.009 | 0.228 ± 0.002 | 0.227 ± 0.007 | 1 | 0.430 ± 0.037 | 1.333 ± 0.011 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.024 ± 0.000 | 0.036 ± 0.002 | 0.029 ± 0.002 | 1 | 0.091 ± 0.002 | 0.116 ± 0.007 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.134 ± 0.018 | 0.134 ± 0.012 | 0.151 ± 0.013 | 1 | 0.258 ± 0.015 | 0.882 ± 0.099 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.017 ± 0.003 | 0.015 ± 0.003 | 0.014 ± 0.001 | 1 | 0.128 ± 0.002 | 0.133 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.316 ± 0.031 | 0.336 ± 0.035 | 0.317 ± 0.028 | 1 | 1.211 ± 0.037 | 1.322 ± 0.033 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.021 ± 0.003 | 0.033 ± 0.003 | 0.032 ± 0.002 | 1 | 0.184 ± 0.004 | 0.120 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.178 ± 0.005 | 0.207 ± 0.011 | 0.191 ± 0.012 | 1 | 1.526 ± 0.022 | 0.844 ± 0.095 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `1024x64` | 0.026 ± 0.000 | 0.026 ± 0.002 | 0.027 ± 0.000 | 1 | 0.071 ± 0.002 | 0.141 ± 0.016 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `4096x256` | 0.419 ± 0.002 | 0.464 ± 0.008 | 0.403 ± 0.002 | 1 | 1.210 ± 0.027 | 1.385 ± 0.080 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.021 ± 0.000 | 0.023 ± 0.000 | 0.024 ± 0.001 | 1 | 0.061 ± 0.001 | 0.106 ± 0.011 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.234 ± 0.001 | 0.230 ± 0.003 | 0.215 ± 0.007 | 1 | 0.471 ± 0.008 | 0.714 ± 0.069 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `1024x64` | 0.027 ± 0.000 | 0.027 ± 0.000 | 0.028 ± 0.000 | 1 | 0.078 ± 0.001 | 0.132 ± 0.004 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `4096x256` | 0.437 ± 0.002 | 0.475 ± 0.003 | 0.416 ± 0.003 | 1 | 1.222 ± 0.020 | 1.418 ± 0.072 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.022 ± 0.001 | 0.023 ± 0.001 | 0.026 ± 0.008 | 1 | 0.063 ± 0.001 | 0.096 ± 0.003 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.243 ± 0.001 | 0.238 ± 0.004 | 0.222 ± 0.006 | 1 | 0.471 ± 0.008 | 0.763 ± 0.037 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.041 ± 0.001 | 0.041 ± 0.001 | 0.042 ± 0.000 | 1 | 0.049 ± 0.001 | 0.200 ± 0.000 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.536 ± 0.007 | 0.541 ± 0.014 | 0.530 ± 0.014 | 1 | 0.789 ± 0.004 | 2.321 ± 0.043 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.051 ± 0.002 | 0.062 ± 0.001 | 0.063 ± 0.001 | 1 | 0.045 ± 0.002 | 0.181 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.269 ± 0.003 | 0.274 ± 0.023 | 0.277 ± 0.007 | 1 | 0.293 ± 0.002 | 1.404 ± 0.228 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.045 ± 0.001 | 0.045 ± 0.002 | 0.046 ± 0.000 | 1 | 0.078 ± 0.001 | 0.161 ± 0.007 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.755 ± 0.005 | 0.752 ± 0.021 | 0.695 ± 0.010 | 1 | 1.380 ± 0.024 | 1.718 ± 0.031 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.047 ± 0.001 | 0.049 ± 0.002 | 0.052 ± 0.004 | 1 | 0.095 ± 0.001 | 0.143 ± 0.003 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.367 ± 0.005 | 0.387 ± 0.004 | 0.365 ± 0.007 | 1 | 0.779 ± 0.003 | 0.994 ± 0.017 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `1024x64` | 0.091 ± 0.000 | 0.092 ± 0.000 | 0.093 ± 0.001 | 1 | 0.151 ± 0.001 | 0.257 ± 0.004 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `4096x256` | 1.478 ± 0.002 | 1.500 ± 0.003 | 1.453 ± 0.005 | 1 | 2.369 ± 0.024 | 3.395 ± 0.046 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.047 ± 0.000 | 0.049 ± 0.001 | 0.050 ± 0.006 | 1 | 0.116 ± 0.002 | 0.158 ± 0.002 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 0.642 ± 0.002 | 0.635 ± 0.002 | 0.627 ± 0.003 | 1 | 0.915 ± 0.012 | 1.731 ± 0.015 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.579 ± 0.006 | 0.605 ± 0.008 | 0.607 ± 0.173 | 43 | 0.222 ± 0.003 | 0.139 ± 0.006 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 9.214 ± 0.392 | 11.113 ± 4.831 | 9.993 ± 0.908 | 49 | 4.595 ± 0.068 | 1.351 ± 0.029 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.443 ± 0.007 | 0.539 ± 0.025 | 0.532 ± 0.008 | 43 | 0.218 ± 0.004 | 0.103 ± 0.003 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 6.705 ± 0.402 | 7.241 ± 0.798 | 6.823 ± 1.067 | 49 | 1.812 ± 0.021 | 0.781 ± 0.275 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.534 ± 0.003 | 0.601 ± 0.004 | 0.572 ± 0.048 | 43 | 0.304 ± 0.004 | 0.207 ± 0.007 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 10.932 ± 0.424 | 11.193 ± 2.379 | 10.955 ± 0.776 | 49 | 4.990 ± 0.111 | 2.806 ± 0.236 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.433 ± 0.040 | 0.523 ± 0.010 | 0.507 ± 0.002 | 43 | 0.330 ± 0.017 | 0.138 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 7.598 ± 0.455 | 8.208 ± 1.057 | 7.794 ± 0.199 | 49 | 2.340 ± 0.020 | 1.784 ± 0.732 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 1 | `33554432` | 24.061 ± 0.467 | - | unsupported | - | 21.178 ± 0.163 | - | 25.592 ± 0.904 | 74.676 ± 1.503 |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 20.075 ± 0.422 | - | unsupported | - | 19.897 ± 0.224 | - | 24.428 ± 0.888 | 27.586 ± 0.807 |
| cpu/output_reuse | `conj_into` | - | c64 | 1 | `16777216` | 17.431 ± 0.739 | - | unsupported | - | 15.069 ± 0.555 | - | 18.171 ± 2.039 | 16.079 ± 0.738 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 13.836 ± 0.156 | - | unsupported | - | 13.791 ± 0.252 | - | 16.557 ± 0.205 | 13.963 ± 0.313 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 1 | `33554432` | 19.302 ± 0.755 | - | unsupported | - | 15.494 ± 1.095 | - | 19.271 ± 0.203 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 13.901 ± 0.178 | - | unsupported | - | 13.905 ± 0.307 | - | 19.080 ± 0.146 | - |
| cpu/output_reuse | `div_into` | - | f64 | 1 | `33554432` | 21.643 ± 0.404 | - | unsupported | - | 22.986 ± 0.645 | - | 24.928 ± 1.398 | 76.224 ± 0.490 |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 20.558 ± 1.044 | - | unsupported | - | 19.964 ± 0.221 | - | 24.985 ± 0.417 | 28.209 ± 2.801 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 1 | `1024x1024` | 38.834 ± 0.583 | - | unsupported | - | 43.891 ± 0.212 | - | 39.954 ± 0.692 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 19.175 ± 0.102 | - | unsupported | - | 22.077 ± 1.879 | - | 19.420 ± 0.078 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 1 | `1024x1024` | 39.217 ± 0.256 | - | unsupported | - | 43.573 ± 0.330 | - | 39.664 ± 0.199 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 19.127 ± 0.119 | - | unsupported | - | 22.005 ± 0.705 | - | 19.575 ± 0.787 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 1 | `33554432` | 23.745 ± 0.869 | - | unsupported | - | 21.400 ± 0.358 | - | 24.274 ± 0.786 | 73.912 ± 1.087 |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 20.017 ± 0.182 | - | unsupported | - | 19.892 ± 0.071 | - | 23.772 ± 1.641 | 27.975 ± 2.566 |
| cpu/output_reuse | `neg_into` | - | f64 | 1 | `33554432` | 17.209 ± 0.586 | - | unsupported | - | 15.180 ± 0.847 | - | 18.181 ± 2.538 | 58.641 ± 0.558 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 13.875 ± 0.224 | - | unsupported | - | 13.843 ± 2.585 | - | 17.500 ± 1.155 | 20.672 ± 0.482 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `256x256,rhs=16` | 0.440 ± 0.018 | unsupported | unsupported | - | 0.764 ± 0.007 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `768x768,rhs=16` | 7.444 ± 0.073 | unsupported | unsupported | - | 10.893 ± 0.219 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.445 ± 0.002 | unsupported | unsupported | - | 0.513 ± 0.001 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 4.688 ± 0.132 | unsupported | unsupported | - | 5.651 ± 0.135 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 1 | `33554432` | 24.014 ± 0.478 | - | unsupported | - | 21.116 ± 0.191 | - | 26.109 ± 0.706 | 73.123 ± 0.429 |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 20.230 ± 0.457 | - | unsupported | - | 19.887 ± 0.171 | - | 23.828 ± 0.859 | 27.395 ± 1.112 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 1 | `8192x1 -> 8192x4096` | 100.940 ± 6.697 | - | 0.001 ± 0.000 | - | 90.794 ± 3.303 | 82.801 ± 5.084 | 114.323 ± 5.007 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 38.378 ± 0.103 | - | 0.001 ± 0.000 | - | 28.644 ± 2.567 | 47.987 ± 3.229 | 110.553 ± 2.583 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 1 | `33554432` | 56.153 ± 3.164 | - | 59.046 ± 4.899 | - | 61.911 ± 1.010 | 63.937 ± 1.767 | 71.329 ± 3.112 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 21.539 ± 1.293 | - | 21.435 ± 0.503 | - | 20.747 ± 1.130 | 32.703 ± 2.377 | 71.361 ± 5.738 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 1 | `8192 -> 8192x8192` | 173.522 ± 0.598 | - | 173.263 ± 0.398 | - | 178.570 ± 5.916 | 171.112 ± 3.996 | 207.790 ± 10.413 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 58.178 ± 0.203 | - | 57.955 ± 0.527 | - | 57.078 ± 3.045 | 88.015 ± 6.638 | 205.056 ± 13.411 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 1 | `8388608x2x2 -> 8388608x2` | 53.013 ± 4.720 | - | 52.702 ± 4.866 | - | 66.302 ± 5.512 | 60.068 ± 4.217 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 17.554 ± 0.208 | - | 17.399 ± 1.102 | - | 21.863 ± 1.342 | 32.852 ± 0.417 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 1 | `33554432 -> 8192x4096` | 115.346 ± 6.889 | - | 0.001 ± 0.001 | - | 104.355 ± 1.189 | 98.460 ± 1.922 | 130.512 ± 8.977 | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 35.454 ± 0.433 | - | 0.002 ± 0.000 | - | 35.655 ± 1.490 | 38.458 ± 5.800 | 135.255 ± 11.865 | - |
| cpu/structural_shape | `transpose` | - | f64 | 1 | `4096x4096` | 75.880 ± 2.434 | - | 0.001 ± 0.000 | - | 73.549 ± 0.737 | 66.992 ± 1.260 | 178.336 ± 15.779 | 117.641 ± 4.342 |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 25.652 ± 0.443 | - | 0.001 ± 0.000 | - | 72.577 ± 0.935 | 34.843 ± 0.684 | 178.516 ± 2.199 | 44.723 ± 5.252 |
| cpu/structural_shape | `tril` | - | f64 | 1 | `4096x4096` | 47.957 ± 2.200 | - | 48.555 ± 2.305 | - | 59.459 ± 0.579 | 53.568 ± 0.522 | 68.758 ± 1.419 | - |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 20.296 ± 0.538 | - | 20.033 ± 0.146 | - | 19.673 ± 0.187 | 27.555 ± 1.269 | 65.722 ± 2.761 | - |
| cpu/structural_shape | `triu` | - | f64 | 1 | `4096x4096` | 49.628 ± 2.457 | - | 50.234 ± 3.902 | - | 54.142 ± 0.488 | 53.671 ± 0.534 | 70.373 ± 12.542 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 18.962 ± 0.376 | - | 18.756 ± 0.125 | - | 18.026 ± 0.231 | 26.909 ± 1.899 | 68.276 ± 4.843 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 1 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.001 | - | 0.000 ± 0.000 | - |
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
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 6.034574 | 377160.88 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 1.944255 | 121515.94 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 2.181757 | 136359.81 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 5.022703 | 313918.94 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.422355 | 151397.19 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 1.596399 | 99774.94 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 6.073012 | 379563.25 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 1.901522 | 118845.12 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 1.907410 | 119213.12 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 4.799241 | 299952.56 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 1.319899 | 82493.69 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 1.501007 | 93812.94 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 10.958702 | 684918.88 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 10.892454 | 680778.38 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 4.311879 | 269492.44 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 4.353650 | 272103.12 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 22.828788 | 1426799.25 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 22.353612 | 1397100.75 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 11.290964 | 705685.25 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 13.648953 | 853059.56 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 9.384616 | 586538.50 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 7.837126 | 489820.38 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 4.019254 | 251203.38 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 3.988038 | 249252.38 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 120.781756 | 7548859.75 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 112.533455 | 7033340.94 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 74.051210 | 4628200.62 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 73.959324 | 4622457.75 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 24.637538 | 1539846.12 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 6.683217 | 417701.06 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 4.472045 | 279502.81 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 6.496169 | 406010.56 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 142.780669 | 8923791.81 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 74.529682 | 4658105.12 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 54.030491 | 3376905.69 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 58.940246 | 3683765.38 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 11.183364 | 698960.25 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 11.660783 | 728798.94 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 246.715466 | 15419716.62 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 245.347305 | 15334206.56 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 11.706690 | 731668.12 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 12.001047 | 750065.44 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 150.325695 | 9395355.94 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 144.063377 | 9003961.06 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 11.379195 | 711199.69 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 11.709695 | 731855.94 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 236.900720 | 14806295.00 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 240.647760 | 15040485.00 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 11.555186 | 722199.12 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 11.935821 | 745988.81 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 148.355595 | 9272224.69 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 144.688334 | 9043020.88 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.819973 | 122187.08 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.208417 | 128256.52 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.993940 | 78030.31 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.996484 | 78070.06 |
| erf | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.071905 | 79248.52 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 8.383580 | 1047947.50 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.853571 | 1356696.38 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.084792 | 1260599.00 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.399159 | 1299894.88 |
| erf | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.924855 | 1240606.88 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.569915 | 87029.92 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.148917 | 64826.83 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.011809 | 47059.52 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.096124 | 48376.94 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.622275 | 56598.05 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.469521 | 183690.12 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.186336 | 648292.00 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.706053 | 588256.62 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.711501 | 588937.62 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.727344 | 590918.00 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.166058 | 174469.66 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 2.368593 | 37009.27 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.412239 | 37691.23 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.407322 | 37614.41 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.474772 | 38668.31 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.322791 | 2040348.87 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.344566 | 1293070.75 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.899475 | 612434.38 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.188664 | 648583.00 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.732677 | 591584.62 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.417077 | 115891.83 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.308758 | 82949.34 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.727213 | 26987.70 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.809836 | 28278.69 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.914771 | 29918.30 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.920705 | 865088.12 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.964343 | 495542.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.547901 | 318487.62 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.533729 | 316716.12 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.412841 | 301605.12 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.339098 | 145923.41 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.127193 | 111362.39 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.724166 | 105065.09 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.745047 | 105391.36 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 6.798497 | 106226.52 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.647083 | 1455885.38 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 20.135048 | 2516881.00 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.698431 | 1712303.88 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.781945 | 1722743.12 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.408891 | 1676111.38 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.610519 | 103289.36 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.654016 | 72719.00 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.660702 | 57198.47 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.745158 | 58518.09 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.823443 | 59741.30 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.411855 | 801481.88 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.887143 | 985892.88 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.328511 | 791063.88 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.311035 | 788879.38 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.285777 | 785722.12 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.991807 | 156121.98 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.269717 | 82339.33 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.972170 | 46440.16 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.971859 | 46435.30 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.973672 | 46463.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.689559 | 1586194.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.502894 | 687861.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.545260 | 443157.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.580874 | 447609.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.608124 | 451015.50 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.827132 | 153548.94 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.513083 | 54891.92 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.060918 | 32201.84 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.272542 | 35508.47 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.066750 | 47917.97 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.831582 | 978947.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.382586 | 297823.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.324135 | 165516.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.454548 | 181818.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.463652 | 182956.50 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.389553 | 146711.77 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.979758 | 171558.72 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.706712 | 26667.38 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.527166 | 23861.97 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.523551 | 23805.48 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.003144 | 1625393.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.176246 | 1272030.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.267052 | 533381.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.257978 | 532247.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.130399 | 516299.87 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.754581 | 136790.33 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 8.502587 | 132852.92 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.838077 | 28719.95 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.269848 | 35466.38 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.509674 | 39213.66 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.619056 | 952382.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 10.436757 | 1304594.62 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.040788 | 255098.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.256588 | 282073.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.200846 | 275105.75 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.890077 | 201407.45 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 2.760876 | 43138.69 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.408357 | 53255.58 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.391121 | 52986.27 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.459844 | 54060.06 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 19.329773 | 2416221.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.833334 | 729166.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.008786 | 626098.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.951682 | 618960.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.866796 | 608349.50 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.222518 | 190976.84 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.914424 | 45537.88 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.574214 | 55847.09 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.378587 | 68415.42 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.410354 | 68911.78 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.564191 | 1445523.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.714208 | 339276.00 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.464667 | 308083.38 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.494712 | 311839.00 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.519418 | 314927.25 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.335096 | 161485.88 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 2.478386 | 38724.78 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.700350 | 57817.97 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.593662 | 56150.97 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.777425 | 59022.27 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.979863 | 1872482.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.096357 | 887044.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.087772 | 1010971.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.254909 | 1031863.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.410615 | 926326.88 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.712663 | 151760.36 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.932447 | 108319.48 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.269762 | 51090.03 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.672760 | 57386.88 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.869041 | 60453.77 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.494265 | 1061783.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.001687 | 500210.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.652239 | 456529.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.958583 | 494822.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.913807 | 489225.88 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.013654 | 218963.34 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.954568 | 61790.12 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.204532 | 81320.81 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.305902 | 82904.72 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.257819 | 3157227.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.820406 | 727550.75 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.246993 | 905874.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.199653 | 899956.62 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.328423 | 223881.61 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.969290 | 62020.16 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.732673 | 73948.02 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.830128 | 75470.75 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.839300 | 1854912.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.129744 | 391218.00 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.189672 | 398709.00 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.214240 | 401780.00 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.341810 | 177215.78 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.042685 | 47541.95 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.156313 | 49317.39 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.031828 | 47372.31 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 20.507460 | 2563432.50 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.487036 | 810879.50 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.802043 | 850255.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 6.489109 | 811138.62 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.716376 | 183068.38 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.181711 | 49714.23 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.862632 | 60353.62 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.034166 | 63033.84 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 12.804611 | 1600576.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.389179 | 423647.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.693160 | 461645.00 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.653472 | 456684.00 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.308826 | 36075.41 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.614682 | 9604.41 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.710284 | 11098.19 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.735301 | 11489.08 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.796502 | 12445.34 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 2.050983 | 256372.88 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.484919 | 60614.88 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.478819 | 59852.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.492040 | 61505.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.500813 | 62601.62 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.807032 | 28234.88 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.689774 | 10777.72 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.168564 | 18258.81 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.119515 | 33117.42 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.372400 | 37068.75 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.787533 | 223441.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.315729 | 39466.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.392162 | 49020.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.544258 | 68032.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.548434 | 68554.25 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.172504 | 33945.38 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.797223 | 12456.61 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.595995 | 9312.42 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.640350 | 10005.47 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.687049 | 10735.14 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.648106 | 206013.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.447377 | 180922.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.636383 | 79547.88 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.636213 | 79526.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.657404 | 82175.50 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.659282 | 25926.28 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.718135 | 11220.86 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.144548 | 17883.56 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.211192 | 34549.88 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.361484 | 36898.19 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.074084 | 134260.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.915268 | 114408.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.466112 | 58264.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.609354 | 76169.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.616685 | 77085.62 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.622178 | 150346.53 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 2.256277 | 35254.33 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.726421 | 26975.33 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.631922 | 25498.78 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.737417 | 27147.14 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.660889 | 1332611.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 3.443317 | 430414.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.948070 | 243508.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.827202 | 228400.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 1.815544 | 226943.00 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.420061 | 115938.45 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.828979 | 91077.80 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.514266 | 23660.41 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.303749 | 35996.08 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.837517 | 28711.20 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.058113 | 882264.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.062721 | 257840.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.072972 | 134121.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.073573 | 134196.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.208242 | 151030.25 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.493142 | 132705.34 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.197441 | 128085.02 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.056187 | 16502.92 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.988576 | 15446.50 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.891692 | 13932.69 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.576113 | 1322014.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.687821 | 1210977.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.524296 | 315537.00 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.685815 | 335726.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.539358 | 317419.75 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.693467 | 120210.42 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.753981 | 183655.95 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.371845 | 21435.08 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.128087 | 33251.36 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.059246 | 32175.72 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.750177 | 843772.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.206743 | 1525842.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.423382 | 177922.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.653754 | 206719.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.531733 | 191466.62 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.997952 | 140593.00 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.534567 | 70852.61 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.641936 | 25655.25 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.662436 | 25975.56 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.707554 | 26680.53 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.083737 | 1385467.12 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.677676 | 1209709.50 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.355435 | 419429.38 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.715459 | 464432.38 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.226003 | 403250.38 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.753612 | 105525.19 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.900598 | 60946.84 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.367199 | 21362.48 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.456451 | 22757.05 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.534817 | 23981.52 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.715392 | 714424.00 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.764956 | 470619.50 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.872298 | 234037.25 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.837186 | 229648.25 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.716246 | 214530.75 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.463509 | 132242.33 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.970283 | 77660.67 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.702015 | 26593.98 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.712290 | 26754.53 |
| silu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.771228 | 27675.44 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.345806 | 1418225.75 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.773398 | 1221674.75 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.493830 | 436728.75 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.801667 | 475208.38 |
| silu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.331119 | 416389.88 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.164658 | 96322.78 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.004352 | 62568.00 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.390123 | 21720.67 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.498543 | 23414.73 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.685080 | 26329.38 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.106862 | 763357.75 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.766639 | 470829.88 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.941180 | 242647.50 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.902934 | 237866.75 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.778700 | 222337.50 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.774997 | 199609.33 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.157063 | 49329.11 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.648689 | 41385.77 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.615791 | 40871.73 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.685695 | 41963.98 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.568854 | 2321106.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.313155 | 789144.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.285935 | 535741.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.328027 | 541003.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.236451 | 529556.38 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.597926 | 181217.59 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.874716 | 44917.44 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.270123 | 51095.67 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.954818 | 61794.03 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.005814 | 62590.84 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.232989 | 1404123.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.342035 | 292754.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.152824 | 269103.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.193305 | 274163.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.216278 | 277034.75 |
| softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.278903 | 160607.86 |
| softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.963313 | 77551.77 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.884019 | 45062.80 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.859462 | 44679.09 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.916377 | 45568.39 |
| softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.743784 | 1717973.00 |
| softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.036392 | 1379549.00 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.037011 | 754626.38 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.018083 | 752260.38 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 5.560705 | 695088.12 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.124851 | 142575.80 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.048515 | 94508.05 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.019220 | 47175.31 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.165337 | 49458.39 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.357752 | 52464.88 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.954264 | 994283.00 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.233099 | 779137.38 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.939281 | 367410.12 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.097656 | 387207.00 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.919922 | 364990.25 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.457301 | 257145.33 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.682564 | 151290.06 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.850140 | 91408.44 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.869619 | 91712.80 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.939732 | 92808.31 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 27.162826 | 3395353.25 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 18.950932 | 2368866.50 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 11.826626 | 1478328.25 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 11.997459 | 1499682.38 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 11.623434 | 1452929.25 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.098665 | 157791.64 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.455533 | 116492.70 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.037027 | 47453.55 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.113140 | 48642.81 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.199017 | 49984.64 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 13.850323 | 1731290.38 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.323046 | 915380.75 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.135481 | 641935.12 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.082562 | 635320.25 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.014671 | 626833.88 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.907077 | 139173.08 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 14.192083 | 221751.30 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 37.054288 | 578973.25 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 38.721032 | 605016.12 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 38.877874 | 607466.78 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.808999 | 1351124.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 36.761984 | 4595248.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 73.714959 | 9214369.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 88.906390 | 11113298.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 79.946105 | 9993263.12 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.611301 | 103301.58 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 13.961857 | 218154.02 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 28.338049 | 442782.02 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 34.510348 | 539224.19 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 34.040210 | 531878.28 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.245348 | 780668.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 14.492365 | 1811545.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 53.638911 | 6704863.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 57.930800 | 7241350.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 54.580889 | 6822611.12 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.236131 | 206814.55 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 19.475540 | 304305.31 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 34.196683 | 534323.17 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 38.491391 | 601427.98 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 36.579457 | 571554.02 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 22.446146 | 2805768.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 39.917355 | 4989669.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 87.457109 | 10932138.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 89.546973 | 11193371.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 87.640710 | 10955088.75 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.818646 | 137791.34 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 21.123965 | 330061.95 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 27.687764 | 432621.31 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 33.468532 | 522945.81 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 32.426556 | 506664.94 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.274171 | 1784271.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 18.721090 | 2340136.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 60.786037 | 7598254.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 65.666809 | 8208351.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 62.348866 | 7793608.25 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 12.224544 | 764034.00 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 7.047335 | 440458.44 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 174.285931 | 10892870.69 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 119.101830 | 7443864.38 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 8.207128 | 512945.50 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 7.119594 | 444974.62 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 90.416013 | 5651000.81 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 75.013195 | 4688324.69 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.018417 | 1151.06 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002203 | 137.69 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.019298 | 1206.12 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002194 | 137.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.017546 | 1096.62 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.007121 | 445.06 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000210 | 13.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.018107 | 1131.69 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.007241 | 452.56 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000111 | 6.94 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.018067 | 1129.19 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.006930 | 433.12 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000410 | 25.62 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.017726 | 1107.88 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.007571 | 473.19 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000090 | 5.62 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.015974 | 998.37 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003505 | 219.06 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000090 | 5.62 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.017035 | 1064.69 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003345 | 209.06 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `tenferro-direct` is 17.0x faster than the slowest successful cell (`pytorch-cpu`, 18.204 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/norm_fro` (c64, threads=4, shape=`2048x1536`): `tenferro-direct` is 12.4x faster than the slowest successful cell (`pytorch-cpu`, 9.081 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 12.7x faster than the slowest successful cell (`julia-base`, 49.018 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 12.4x faster than the slowest successful cell (`julia-base`, 49.018 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`julia-base`, 34.930 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`julia-base`, 34.930 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 11.3x faster than the slowest successful cell (`julia-base`, 57.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`julia-base`, 57.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=1, shape=`1048576+1048576`): `jax-cpu` is 10.4x faster than the slowest successful cell (`julia-base`, 6.906 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=1, shape=`1048576+1048576`): `pytorch-cpu` is 10.5x faster than the slowest successful cell (`julia-base`, 6.906 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `jax-cpu` is 10.3x faster than the slowest successful cell (`julia-base`, 6.556 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 24.3x faster than the slowest successful cell (`julia-base`, 6.556 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 21.4x faster than the slowest successful cell (`julia-base`, 6.556 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 17.3x faster than the slowest successful cell (`julia-base`, 6.556 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `jax-cpu` is 10.1x faster than the slowest successful cell (`julia-base`, 6.548 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `pytorch-cpu` is 11.2x faster than the slowest successful cell (`julia-base`, 6.548 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `pytorch-cpu` is 22.8x faster than the slowest successful cell (`julia-base`, 6.322 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-direct` is 12.4x faster than the slowest successful cell (`julia-base`, 6.322 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-trace` is 13.4x faster than the slowest successful cell (`julia-base`, 6.322 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 10.9x faster than the slowest successful cell (`julia-base`, 6.024 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`julia-base`, 6.024 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 18.1x faster than the slowest successful cell (`julia-base`, 7.153 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 21.9x faster than the slowest successful cell (`julia-base`, 7.153 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 21.0x faster than the slowest successful cell (`julia-base`, 7.153 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 18.4x faster than the slowest successful cell (`julia-base`, 7.153 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 7270.7x faster than the slowest successful cell (`julia-base`, 9.030 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 10.7x faster than the slowest successful cell (`julia-base`, 8.482 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`julia-base`, 8.482 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 6465.3x faster than the slowest successful cell (`julia-base`, 8.482 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 12.3x faster than the slowest successful cell (`jax-cpu`, 0.037 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 17.1x faster than the slowest successful cell (`jax-cpu`, 0.034 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 10.0x faster than the slowest successful cell (`jax-cpu`, 0.034 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 11.1x faster than the slowest successful cell (`jax-cpu`, 0.033 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `pytorch-cpu` is 12.0x faster than the slowest successful cell (`jax-cpu`, 11.322 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 41.8x faster than the slowest successful cell (`jax-cpu`, 11.322 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 40.5x faster than the slowest successful cell (`jax-cpu`, 11.322 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 89876.8x faster than the slowest successful cell (`julia-base`, 114.323 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 94409.0x faster than the slowest successful cell (`julia-base`, 110.553 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 94436.7x faster than the slowest successful cell (`julia-base`, 130.512 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 68553.0x faster than the slowest successful cell (`julia-base`, 135.255 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 151004.1x faster than the slowest successful cell (`julia-base`, 178.336 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 160680.1x faster than the slowest successful cell (`julia-base`, 178.516 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 156.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 87.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 161.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 42.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 166.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 177.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 13501.6 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 135.0x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 12781.3 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 32.0x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 211034.2 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2110.3x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 229236.1 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 573.1x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 194236.9 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1942.4x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 136054.5 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 340.1x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 113647.5 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1136.5x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 120808.0 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 302.0x faster than the bound.
