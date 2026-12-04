# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261204_184312/run.yaml`
- Timestamp: `2026-12-04T18:43:12.734555+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261204_184312`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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

- CSV: `data/results/amd-cpu/cpu/public_api/20261204_184312/cpu_public_api_t1_20261204_184312.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261204_184312/cpu_public_api_t4_20261204_184312.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 1 | `448x448` | 1.692 ± 0.011 | - | 1.734 ± 0.019 | 4.243 ± 0.026 | 2.548 ± 0.096 | 2.348 ± 0.048 | - |
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 1.169 ± 0.028 | - | 1.198 ± 0.038 | 1.750 ± 0.052 | 1.763 ± 0.123 | 1.727 ± 2.278 | - |
| cpu/complex | `conj` | c64 | 1 | `16777216` | 101.482 ± 1.501 | - | 99.833 ± 2.480 | 94.133 ± 1.135 | 97.373 ± 1.844 | 114.794 ± 1.243 | 123.134 ± 3.042 |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 32.738 ± 1.546 | - | 32.431 ± 1.043 | 32.894 ± 0.286 | 52.513 ± 0.728 | 116.028 ± 0.443 | 56.313 ± 0.558 |
| cpu/complex | `div` | c64 | 1 | `8388608` | 76.869 ± 0.385 | - | 87.357 ± 1.841 | 72.392 ± 0.680 | 77.093 ± 2.767 | 102.741 ± 11.813 | 102.887 ± 1.185 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 30.465 ± 0.568 | - | 30.184 ± 0.788 | 26.973 ± 1.254 | 37.722 ± 0.862 | 92.149 ± 2.345 | 44.340 ± 0.867 |
| cpu/complex | `dot_general` | c64 | 1 | `640x640` | 19.130 ± 0.074 | - | 19.152 ± 0.103 | 42.104 ± 0.546 | 51.453 ± 0.389 | 26.157 ± 0.296 | - |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 10.261 ± 0.047 | - | 10.360 ± 0.125 | 24.381 ± 0.253 | 21.624 ± 0.421 | 12.866 ± 0.133 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 1 | `640x640` | 19.201 ± 0.211 | - | unsupported | 43.309 ± 0.327 | 56.775 ± 0.904 | 26.725 ± 3.593 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 10.630 ± 0.162 | - | unsupported | 24.889 ± 0.499 | 22.087 ± 0.528 | 15.613 ± 3.472 | - |
| cpu/complex | `eig` | c64 | 1 | `112x112` | 4.536 ± 0.028 | - | 4.547 ± 0.050 | 8.734 ± 0.131 | 8.866 ± 0.144 | 8.656 ± 0.097 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 5.545 ± 0.441 | - | 5.757 ± 0.061 | 8.853 ± 0.230 | 10.736 ± 0.546 | 11.024 ± 0.082 | - |
| cpu/complex | `exp` | c64 | 1 | `4194304` | 56.292 ± 0.443 | - | 56.366 ± 0.168 | 82.911 ± 1.044 | 72.414 ± 1.345 | 65.611 ± 14.270 | 62.304 ± 1.796 |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 21.205 ± 0.176 | - | 21.479 ± 0.280 | 31.767 ± 0.106 | 38.031 ± 0.956 | 62.692 ± 11.538 | 28.823 ± 0.516 |
| cpu/complex | `log` | c64 | 1 | `4194304` | 72.471 ± 0.579 | - | 72.692 ± 0.897 | 105.369 ± 1.147 | 124.819 ± 1.735 | 97.652 ± 0.661 | 105.894 ± 17.577 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 32.834 ± 0.479 | - | 32.711 ± 1.051 | 44.572 ± 2.595 | 50.245 ± 0.484 | 98.458 ± 2.905 | 49.139 ± 13.579 |
| cpu/complex | `mul` | c64 | 1 | `8388608` | 52.826 ± 0.301 | - | 53.241 ± 0.583 | 54.321 ± 0.632 | 56.771 ± 0.966 | 62.863 ± 0.836 | 69.842 ± 0.688 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 18.620 ± 0.268 | - | 18.935 ± 1.328 | 20.341 ± 0.417 | 29.636 ± 0.737 | 61.530 ± 0.129 | 30.207 ± 1.734 |
| cpu/complex | `norm_fro` | c64 | 1 | `2048x1536` | 1.472 ± 0.059 | - | 12.800 ± 0.122 | 13.763 ± 0.178 | 14.053 ± 0.289 | 3.445 ± 0.010 | - |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 1.219 ± 0.023 | - | 6.379 ± 0.086 | 6.930 ± 0.082 | 2.668 ± 0.616 | 3.526 ± 0.020 | - |
| cpu/complex | `qr` | c64 | 1 | `256x256` | 3.483 ± 0.022 | - | 3.508 ± 0.025 | 7.715 ± 0.191 | 4.868 ± 0.043 | 5.781 ± 0.051 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 2.300 ± 0.101 | - | 2.292 ± 0.016 | 4.367 ± 0.025 | 4.906 ± 1.846 | 5.521 ± 0.223 | - |
| cpu/complex | `solve` | c64 | 1 | `384x384,rhs=8` | 2.152 ± 0.025 | - | 2.214 ± 0.036 | 4.555 ± 0.058 | 3.055 ± 0.024 | 2.766 ± 0.029 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 1.615 ± 0.025 | - | 1.629 ± 0.048 | 2.512 ± 0.048 | 2.995 ± 0.050 | 2.066 ± 0.036 | - |
| cpu/complex | `svd` | c64 | 1 | `160x160` | 3.363 ± 0.022 | - | 3.288 ± 0.070 | 5.868 ± 0.084 | 3.528 ± 0.092 | 3.505 ± 0.172 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 3.430 ± 0.024 | - | 3.436 ± 0.137 | 4.200 ± 0.389 | 3.640 ± 0.047 | 3.855 ± 0.303 | - |
| cpu/complex | `tensordot` | c64 | 1 | `640x640` | 19.187 ± 0.085 | - | 19.218 ± 0.186 | 42.838 ± 0.341 | 52.146 ± 1.344 | 24.014 ± 0.371 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 10.433 ± 0.227 | - | 10.497 ± 0.134 | 24.726 ± 0.265 | 21.821 ± 0.236 | 11.732 ± 0.449 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 1 | `1024x1024` | 21.045 ± 0.358 | - | unsupported | 41.268 ± 0.260 | 41.380 ± 0.137 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 11.348 ± 0.150 | - | unsupported | 22.431 ± 1.261 | 21.982 ± 0.365 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 1 | `33554432` | 101.835 ± 2.121 | - | 102.927 ± 1.669 | 99.025 ± 2.088 | 104.508 ± 1.779 | 113.769 ± 24.704 | 163.503 ± 0.756 |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 32.136 ± 0.345 | - | 32.079 ± 0.475 | 32.668 ± 1.210 | 54.869 ± 1.863 | 112.369 ± 8.708 | 67.346 ± 2.578 |
| cpu/elementwise_reduction | `add` | f64 | 1 | `33554432` | 105.630 ± 1.281 | - | 103.341 ± 1.111 | 102.279 ± 1.102 | 119.052 ± 1.117 | 121.546 ± 19.081 | 182.092 ± 7.415 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 35.909 ± 0.727 | - | 34.746 ± 1.062 | 36.966 ± 1.770 | 61.297 ± 2.570 | 117.727 ± 7.460 | 78.528 ± 0.738 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 1 | `4194304` | 10.060 ± 0.128 | - | 32.726 ± 1.557 | 56.173 ± 0.595 | 37.671 ± 1.086 | 51.621 ± 9.575 | 55.465 ± 10.653 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 5.851 ± 0.180 | - | 16.334 ± 1.105 | 25.165 ± 1.288 | 20.297 ± 0.151 | 51.868 ± 9.931 | 22.931 ± 13.876 |
| cpu/elementwise_reduction | `clamp` | f64 | 1 | `8388608` | 7.488 ± 0.264 | - | 7.214 ± 0.079 | 30.756 ± 0.248 | 35.107 ± 1.024 | 35.767 ± 9.446 | 44.698 ± 16.785 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 5.839 ± 0.173 | - | 6.517 ± 0.360 | 10.712 ± 0.292 | 17.585 ± 1.127 | 38.167 ± 11.595 | 16.220 ± 17.972 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 1 | `33554432` | 15.311 ± 0.218 | - | 15.042 ± 0.051 | 37.045 ± 0.419 | 34.256 ± 0.615 | 15.802 ± 0.386 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 13.063 ± 0.867 | - | 13.475 ± 1.462 | 15.970 ± 0.877 | 18.836 ± 1.857 | 15.993 ± 3.055 | - |
| cpu/elementwise_reduction | `cos` | f64 | 1 | `8388608` | 9.657 ± 0.071 | - | 9.734 ± 0.140 | 53.775 ± 0.561 | 98.207 ± 0.939 | 64.891 ± 19.891 | 54.993 ± 15.230 |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 4.004 ± 0.050 | - | 4.010 ± 0.008 | 19.042 ± 0.427 | 48.148 ± 0.820 | 61.361 ± 10.339 | 22.161 ± 16.967 |
| cpu/elementwise_reduction | `div` | f64 | 1 | `33554432` | 106.821 ± 1.253 | - | 105.362 ± 1.064 | 103.278 ± 0.917 | 114.237 ± 1.386 | 123.327 ± 40.635 | 186.322 ± 2.697 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 34.393 ± 0.675 | - | 34.328 ± 0.537 | 35.180 ± 0.259 | 61.247 ± 0.536 | 122.208 ± 15.033 | 79.034 ± 2.951 |
| cpu/elementwise_reduction | `exp` | f64 | 1 | `8388608` | 5.089 ± 0.054 | - | 5.069 ± 0.080 | 41.441 ± 0.658 | 30.673 ± 0.383 | 55.106 ± 9.374 | 58.098 ± 10.858 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 3.079 ± 0.185 | - | 2.892 ± 0.104 | 15.674 ± 0.387 | 15.492 ± 0.383 | 46.835 ± 14.832 | 20.086 ± 14.086 |
| cpu/elementwise_reduction | `expm1` | f64 | 1 | `4194304` | 7.141 ± 0.062 | - | 7.221 ± 0.088 | 19.098 ± 0.213 | 16.953 ± 0.200 | 27.083 ± 9.542 | 29.055 ± 11.096 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 2.849 ± 0.191 | - | 2.882 ± 0.017 | 6.497 ± 0.212 | 8.905 ± 0.201 | 26.653 ± 0.328 | 11.292 ± 12.796 |
| cpu/elementwise_reduction | `log` | f64 | 1 | `8388608` | 9.574 ± 0.065 | - | 9.499 ± 0.103 | 43.491 ± 0.414 | 50.898 ± 0.382 | 62.877 ± 9.944 | 57.644 ± 13.724 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 4.286 ± 0.018 | - | 4.321 ± 0.039 | 14.894 ± 0.177 | 26.238 ± 0.481 | 54.236 ± 15.747 | 23.094 ± 18.685 |
| cpu/elementwise_reduction | `log1p` | f64 | 1 | `4194304` | 5.056 ± 0.038 | - | 5.098 ± 0.037 | 18.669 ± 0.116 | 25.864 ± 0.228 | 31.155 ± 9.620 | 32.986 ± 11.011 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 2.268 ± 0.100 | - | 2.330 ± 0.011 | 6.324 ± 0.118 | 13.164 ± 0.130 | 31.044 ± 1.911 | 13.545 ± 13.991 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 1 | `1024x64` | 0.115 ± 0.005 | 0.122 ± 0.004 | unsupported | unsupported | 0.345 ± 0.013 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.148 ± 0.002 | 0.162 ± 0.007 | unsupported | unsupported | 0.238 ± 0.007 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 1 | `33554432` | 110.189 ± 0.768 | - | 107.643 ± 1.977 | 109.872 ± 0.447 | 118.171 ± 3.037 | 128.952 ± 36.613 | 184.934 ± 3.193 |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 38.787 ± 0.424 | - | 38.688 ± 1.024 | 36.455 ± 1.466 | 61.708 ± 0.780 | 123.892 ± 1.187 | 77.683 ± 1.997 |
| cpu/elementwise_reduction | `minimum` | f64 | 1 | `33554432` | 108.660 ± 0.889 | - | 108.924 ± 0.732 | 109.491 ± 1.057 | 114.526 ± 1.395 | 126.403 ± 37.031 | 184.410 ± 5.836 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 38.513 ± 0.871 | - | 38.148 ± 1.750 | 36.049 ± 0.324 | 60.071 ± 1.656 | 124.788 ± 3.302 | 80.630 ± 17.882 |
| cpu/elementwise_reduction | `mul` | f64 | 1 | `33554432` | 104.473 ± 1.012 | - | 104.353 ± 2.062 | 102.414 ± 2.045 | 117.979 ± 2.344 | 122.861 ± 42.485 | 187.285 ± 4.488 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 35.237 ± 0.616 | - | 34.477 ± 0.312 | 35.856 ± 1.074 | 61.548 ± 1.041 | 121.779 ± 2.588 | 78.915 ± 0.333 |
| cpu/elementwise_reduction | `neg` | f64 | 1 | `33554432` | 100.627 ± 1.106 | - | 101.178 ± 0.926 | 98.502 ± 1.110 | 103.913 ± 1.426 | 114.382 ± 1.459 | 161.427 ± 3.308 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 32.202 ± 1.273 | - | 32.072 ± 0.705 | 32.935 ± 0.459 | 55.129 ± 1.365 | 110.688 ± 1.974 | 68.451 ± 3.052 |
| cpu/elementwise_reduction | `pow` | f64 | 1 | `4194304` | 39.977 ± 0.455 | - | 39.507 ± 0.881 | 30.416 ± 0.312 | 52.686 ± 0.510 | 110.536 ± 1.447 | 80.259 ± 21.704 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 17.100 ± 0.221 | - | 17.067 ± 0.235 | 11.144 ± 0.466 | 27.561 ± 0.295 | 105.431 ± 0.863 | 31.660 ± 17.345 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 1 | `8192x4096` | 12.667 ± 0.062 | - | 12.456 ± 0.115 | 10.915 ± 0.121 | 55.745 ± 0.583 | 11.662 ± 0.313 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 6.159 ± 0.366 | - | 6.460 ± 0.397 | 6.035 ± 0.207 | 28.330 ± 0.408 | 11.404 ± 0.197 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 1 | `2048x2048` | 1.598 ± 0.034 | - | 1.577 ± 0.011 | 26.908 ± 0.473 | 1.730 ± 0.047 | 1.131 ± 0.216 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 0.657 ± 0.008 | - | 0.661 ± 0.016 | 11.399 ± 0.151 | 0.853 ± 0.025 | 0.896 ± 0.156 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 1 | `2048x2048` | 1.333 ± 0.042 | - | 1.366 ± 0.060 | 2.412 ± 0.034 | 3.566 ± 0.050 | 0.777 ± 0.095 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 0.596 ± 0.147 | - | 0.568 ± 0.054 | 1.333 ± 0.067 | 2.723 ± 0.855 | 0.609 ± 0.088 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 1 | `8192x4096` | 11.674 ± 0.147 | - | 11.558 ± 0.234 | 10.855 ± 0.103 | 55.790 ± 0.428 | 12.434 ± 0.218 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 6.538 ± 0.259 | - | 6.173 ± 0.211 | 6.181 ± 0.064 | 27.908 ± 1.100 | 12.351 ± 0.121 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 1 | `2048x2048` | 1.502 ± 0.011 | - | 1.503 ± 0.023 | 25.601 ± 0.539 | 1.403 ± 0.031 | 1.118 ± 0.167 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 0.671 ± 0.004 | - | 0.662 ± 0.015 | 11.250 ± 0.178 | 1.327 ± 0.459 | 0.950 ± 0.041 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 1 | `4096x4096` | 8.400 ± 0.171 | - | 8.311 ± 0.083 | 9.712 ± 0.025 | 14.256 ± 0.148 | 6.209 ± 0.101 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 3.772 ± 0.185 | - | 3.427 ± 0.280 | 4.795 ± 0.092 | 8.588 ± 3.585 | 6.148 ± 0.264 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 1 | `8192x4096` | 7.087 ± 0.123 | - | 6.567 ± 0.280 | 7.315 ± 0.221 | 27.398 ± 0.467 | 7.044 ± 0.185 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 7.074 ± 0.232 | - | 6.312 ± 0.413 | 6.332 ± 0.388 | 13.465 ± 0.190 | 6.928 ± 0.079 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 1 | `2048x2048` | 0.777 ± 0.059 | - | 0.783 ± 0.057 | 2.508 ± 0.224 | 1.378 ± 0.035 | 0.724 ± 0.023 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.375 ± 0.110 | - | 0.401 ± 0.081 | 0.987 ± 0.021 | 1.470 ± 0.073 | 0.649 ± 0.018 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 1 | `2048x2048` | 1.337 ± 0.158 | - | 1.365 ± 0.034 | 0.691 ± 0.141 | 1.223 ± 0.073 | 0.906 ± 0.059 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 0.701 ± 0.043 | - | 0.795 ± 0.047 | 0.258 ± 0.029 | 0.898 ± 0.017 | 0.703 ± 0.069 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 1 | `8192x4096` | 6.917 ± 0.159 | - | 7.069 ± 0.161 | 7.610 ± 0.323 | 21.460 ± 0.160 | 6.755 ± 0.052 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 6.629 ± 0.185 | - | 6.804 ± 0.046 | 6.366 ± 0.146 | 10.949 ± 0.088 | 7.261 ± 0.504 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 1 | `2048x2048` | 0.807 ± 0.041 | - | 0.769 ± 0.050 | 2.387 ± 0.075 | 1.413 ± 0.042 | 0.591 ± 0.033 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 0.366 ± 0.044 | - | 0.389 ± 0.039 | 1.014 ± 0.029 | 0.853 ± 0.697 | 0.517 ± 0.049 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 1 | `2048x2048` | 1.318 ± 0.039 | - | 1.364 ± 0.041 | 0.670 ± 0.018 | 1.107 ± 0.026 | 0.826 ± 0.023 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 0.732 ± 0.042 | - | 0.771 ± 0.089 | 0.253 ± 0.033 | 0.614 ± 0.062 | 0.638 ± 0.077 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 1 | `2048x2048` | 0.815 ± 0.206 | 0.765 ± 0.010 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 0.309 ± 0.016 | 0.266 ± 0.016 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 1 | `8388608` | 30.139 ± 0.319 | - | 25.683 ± 0.761 | 47.112 ± 0.590 | 56.606 ± 1.912 | 51.680 ± 8.777 | 66.165 ± 9.295 |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 11.447 ± 0.058 | - | 10.085 ± 0.419 | 18.985 ± 0.619 | 28.707 ± 0.585 | 60.099 ± 15.956 | 32.051 ± 11.868 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 1 | `33554432` | 99.094 ± 3.310 | - | 96.434 ± 0.860 | 117.370 ± 2.074 | 159.015 ± 1.540 | 211.910 ± 0.820 | 208.477 ± 2.593 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 32.646 ± 0.398 | - | 31.380 ± 0.274 | 35.006 ± 1.586 | 81.528 ± 0.942 | 208.427 ± 24.016 | 87.175 ± 35.723 |
| cpu/elementwise_reduction | `select` | f64 | 1 | `33554432` | 107.311 ± 0.777 | - | 107.415 ± 1.088 | 126.397 ± 2.378 | 129.330 ± 5.612 | 129.676 ± 3.124 | - |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 38.127 ± 3.322 | - | 35.975 ± 0.337 | 42.146 ± 1.006 | 61.664 ± 1.835 | 125.888 ± 3.527 | - |
| cpu/elementwise_reduction | `sign` | f64 | 1 | `33554432` | 101.597 ± 0.960 | - | 99.399 ± 2.114 | 107.227 ± 1.287 | 109.110 ± 1.813 | 117.750 ± 2.923 | 165.315 ± 4.842 |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 33.119 ± 0.270 | - | 32.784 ± 0.332 | 36.224 ± 1.029 | 56.788 ± 1.451 | 115.073 ± 2.217 | 69.270 ± 3.124 |
| cpu/elementwise_reduction | `sin` | f64 | 1 | `8388608` | 7.163 ± 0.071 | - | 7.165 ± 0.096 | 55.096 ± 0.420 | 96.560 ± 1.438 | 51.469 ± 14.172 | 54.081 ± 13.413 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 3.330 ± 0.047 | - | 3.521 ± 0.392 | 20.074 ± 0.281 | 48.171 ± 0.375 | 59.725 ± 11.350 | 31.989 ± 12.737 |
| cpu/elementwise_reduction | `sqrt` | f64 | 1 | `33554432` | 95.964 ± 1.292 | - | 95.154 ± 1.008 | 153.900 ± 0.757 | 103.518 ± 0.878 | 174.463 ± 2.810 | 175.417 ± 53.234 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 32.021 ± 1.747 | - | 31.628 ± 1.451 | 51.040 ± 0.435 | 51.113 ± 1.199 | 169.462 ± 3.590 | 71.304 ± 44.735 |
| cpu/elementwise_reduction | `sub` | f64 | 1 | `33554432` | 106.303 ± 0.543 | - | 103.729 ± 0.427 | 102.839 ± 0.618 | 116.885 ± 1.875 | 121.843 ± 1.984 | 190.526 ± 4.030 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 35.385 ± 2.295 | - | 34.763 ± 0.705 | 37.029 ± 0.608 | 62.674 ± 0.725 | 117.764 ± 2.076 | 76.013 ± 2.182 |
| cpu/elementwise_reduction | `tanh` | f64 | 1 | `8388608` | 18.412 ± 2.087 | - | 17.586 ± 0.175 | 68.070 ± 1.334 | 29.690 ± 0.204 | 66.228 ± 10.050 | 71.009 ± 9.930 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 10.564 ± 0.956 | - | 9.413 ± 0.765 | 25.193 ± 0.229 | 15.015 ± 0.113 | 58.016 ± 14.810 | 24.652 ± 17.854 |
| cpu/elementwise_reduction | `where_select` | f64 | 1 | `33554432` | 107.249 ± 1.624 | 107.936 ± 1.362 | unsupported | 126.497 ± 1.740 | 132.139 ± 0.987 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 36.200 ± 8.578 | 36.651 ± 0.845 | unsupported | 43.107 ± 1.098 | 62.223 ± 0.155 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 1 | `1048576+1048576` | 0.771 ± 0.032 | - | 0.804 ± 0.049 | 0.737 ± 0.013 | 0.695 ± 0.037 | 6.318 ± 1.628 | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 0.233 ± 0.083 | - | 0.251 ± 0.028 | 0.286 ± 0.038 | 0.696 ± 0.055 | 6.008 ± 2.812 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 1 | `4194304 -> 2097152` | 0.779 ± 0.044 | - | 0.782 ± 0.054 | 0.785 ± 0.031 | 0.621 ± 0.097 | 6.108 ± 2.752 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 0.252 ± 0.099 | - | 0.260 ± 0.053 | 0.258 ± 0.031 | 0.344 ± 0.061 | 1.038 ± 1.310 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 1 | `2097152` | 1.171 ± 0.076 | - | unsupported | 0.929 ± 0.084 | 0.928 ± 0.222 | 6.609 ± 6.737 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 0.492 ± 0.042 | - | unsupported | 0.565 ± 0.066 | 0.685 ± 0.022 | 4.032 ± 7.758 | - |
| cpu/indexing_layout | `gather` | f64 | 1 | `262144` | 0.234 ± 0.012 | - | 0.289 ± 0.022 | 0.435 ± 0.021 | 0.238 ± 0.023 | 0.928 ± 0.060 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.194 ± 0.029 | - | 0.224 ± 0.020 | 0.210 ± 0.007 | 0.167 ± 0.030 | 0.984 ± 0.091 | - |
| cpu/indexing_layout | `pad` | f64 | 1 | `2097152` | 0.727 ± 0.058 | - | 0.704 ± 0.048 | 0.912 ± 0.087 | 0.702 ± 0.036 | - | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 0.245 ± 0.027 | - | 0.286 ± 0.092 | 0.456 ± 0.045 | 0.476 ± 0.065 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 1 | `2097152` | 0.644 ± 0.020 | - | 0.650 ± 0.082 | 0.649 ± 0.123 | 0.606 ± 0.029 | 0.991 ± 10.541 | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 0.245 ± 0.029 | - | 0.269 ± 0.068 | 0.335 ± 0.142 | 0.342 ± 0.042 | 6.680 ± 8.609 | - |
| cpu/indexing_layout | `scatter` | f64 | 1 | `262144` | 0.503 ± 0.029 | - | 0.551 ± 0.009 | 0.246 ± 0.011 | 0.233 ± 0.001 | 1.149 ± 0.151 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 0.722 ± 0.035 | - | 0.752 ± 0.009 | 0.283 ± 0.013 | 0.264 ± 0.031 | 1.090 ± 0.106 | - |
| cpu/indexing_layout | `slice` | f64 | 1 | `4194304 -> 2096128` | 1.428 ± 0.162 | - | 0.001 ± 0.000 | 1.658 ± 0.180 | 0.948 ± 0.041 | 7.522 ± 9.510 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 0.733 ± 0.010 | - | 0.001 ± 0.000 | 0.891 ± 0.086 | 0.743 ± 0.080 | 8.036 ± 1.558 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x2x2` | 0.055 ± 0.000 | - | 0.058 ± 0.000 | 0.050 ± 0.000 | 0.078 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x4x4` | 0.101 ± 0.023 | - | 0.102 ± 0.000 | 0.071 ± 0.000 | 0.111 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x8x8` | 0.211 ± 0.001 | - | 0.204 ± 0.013 | 0.183 ± 0.001 | 0.215 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x128x128` | 0.029 ± 0.000 | - | 0.030 ± 0.000 | 0.119 ± 0.002 | 0.080 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x32x32` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x128x128` | 0.227 ± 0.005 | - | 0.199 ± 0.011 | 0.969 ± 0.011 | 0.498 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x32x32` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.023 ± 0.000 | 0.037 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.057 ± 0.000 | - | 0.075 ± 0.002 | 0.055 ± 0.063 | 0.065 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.100 ± 0.001 | - | 0.122 ± 0.001 | 0.084 ± 0.000 | 0.106 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.081 ± 0.000 | - | 0.080 ± 0.001 | 0.206 ± 0.011 | 0.230 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.045 ± 0.000 | - | 0.047 ± 0.000 | 0.107 ± 0.002 | 0.089 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.142 ± 0.003 | - | 0.141 ± 0.003 | 0.889 ± 0.007 | 0.516 ± 0.074 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | 0.032 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x2x2` | 0.339 ± 0.126 | - | 0.454 ± 0.110 | 0.483 ± 0.012 | 0.579 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x4x4` | 2.328 ± 1.225 | - | 1.812 ± 0.375 | 1.637 ± 0.017 | 1.958 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x8x8` | 5.196 ± 0.057 | - | 5.228 ± 0.056 | 4.951 ± 0.030 | 6.725 ± 0.062 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x128x128` | 1.369 ± 0.013 | - | 1.365 ± 0.018 | 2.387 ± 0.025 | 1.791 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x32x32` | 0.071 ± 0.001 | - | 0.072 ± 0.000 | 0.081 ± 0.003 | 0.109 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x8x8` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | 0.020 ± 0.001 | 0.040 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x8x8` | 0.021 ± 0.000 | - | 0.022 ± 0.000 | 0.024 ± 0.000 | 0.047 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x128x128` | 10.842 ± 0.068 | - | 10.732 ± 0.124 | 18.969 ± 0.152 | 14.345 ± 0.218 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x32x32` | 0.574 ± 0.020 | - | 0.584 ± 0.011 | 0.615 ± 0.008 | 0.695 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x4x4` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | 0.017 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x8x8` | 0.041 ± 0.007 | - | 0.043 ± 0.000 | 0.043 ± 0.000 | 0.078 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.152 ± 0.001 | - | 0.154 ± 0.001 | 0.699 ± 0.012 | 0.600 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 0.632 ± 0.010 | - | 0.639 ± 1.631 | 1.638 ± 0.016 | 1.727 ± 0.139 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 1.798 ± 0.026 | - | 1.773 ± 0.025 | 6.337 ± 0.383 | 4.517 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 1.368 ± 0.013 | - | 1.376 ± 0.298 | 1.569 ± 0.035 | 2.209 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.073 ± 0.001 | - | 0.091 ± 0.002 | 0.105 ± 0.002 | 0.109 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.004 ± 0.002 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.002 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.002 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.017 ± 0.013 | - | 0.022 ± 0.000 | 0.019 ± 0.000 | 0.040 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.002 | 0.010 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.005 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.022 ± 0.000 | - | 0.028 ± 0.000 | 0.024 ± 0.000 | 0.048 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 4.398 ± 0.950 | - | 4.326 ± 0.054 | 12.393 ± 0.493 | 17.923 ± 5.276 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.218 ± 0.011 | - | 0.231 ± 1.009 | 0.802 ± 0.003 | 1.996 ± 1.680 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | 0.020 ± 0.002 | 0.017 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.042 ± 0.000 | - | 0.053 ± 0.002 | 0.043 ± 0.000 | 0.074 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x2x2` | 0.307 ± 0.007 | - | 0.305 ± 0.009 | 0.267 ± 0.006 | 0.246 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x4x4` | 1.513 ± 0.013 | - | 1.861 ± 0.344 | 1.409 ± 0.016 | 1.364 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x8x8` | 5.717 ± 0.348 | - | 4.812 ± 0.069 | 4.247 ± 0.025 | 4.833 ± 0.072 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x128x128` | 1.073 ± 0.024 | - | 1.072 ± 0.008 | 1.033 ± 0.019 | 0.991 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x32x32` | 0.060 ± 0.001 | - | 0.061 ± 0.001 | 0.058 ± 0.001 | 0.087 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.002 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | 0.018 ± 0.001 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x8x8` | 0.020 ± 0.000 | - | 0.021 ± 0.000 | 0.021 ± 0.001 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x128x128` | 8.551 ± 0.030 | - | 8.681 ± 0.470 | 8.095 ± 0.049 | 7.700 ± 0.126 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x32x32` | 0.473 ± 0.007 | - | 0.466 ± 0.014 | 0.436 ± 0.008 | 0.534 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x4x4` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.015 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x8x8` | 0.039 ± 0.000 | - | 0.040 ± 0.000 | 0.037 ± 0.000 | 0.059 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.306 ± 0.006 | - | 0.431 ± 0.010 | 0.399 ± 0.014 | 0.233 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 0.514 ± 0.009 | - | 0.518 ± 0.013 | 1.279 ± 0.016 | 0.906 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 1.542 ± 0.021 | - | 1.528 ± 0.259 | 5.783 ± 0.163 | 2.764 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 1.071 ± 0.004 | - | 1.312 ± 0.274 | 0.817 ± 0.034 | 1.997 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.060 ± 0.001 | - | 0.072 ± 0.002 | 0.080 ± 0.001 | 0.083 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.008 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.016 ± 0.004 | - | 0.020 ± 0.000 | 0.015 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.013 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.020 ± 0.000 | - | 0.026 ± 0.000 | 0.019 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 3.323 ± 0.036 | - | 3.224 ± 0.035 | 6.320 ± 0.152 | 9.988 ± 0.806 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.167 ± 0.002 | - | 0.179 ± 0.012 | 0.596 ± 0.018 | 0.277 ± 0.064 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.013 ± 0.004 | - | 0.017 ± 0.000 | 0.019 ± 0.002 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.038 ± 0.000 | - | 0.047 ± 0.002 | 0.034 ± 0.000 | 0.051 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x2x2` | 0.210 ± 0.001 | - | 0.206 ± 0.001 | 0.142 ± 0.001 | 0.237 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x4x4` | 1.164 ± 0.015 | - | 1.168 ± 0.010 | 0.707 ± 0.012 | 1.330 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x8x8` | 3.755 ± 0.019 | - | 3.765 ± 0.030 | 2.236 ± 0.040 | 4.675 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x128x128` | 0.666 ± 0.010 | - | 0.661 ± 0.008 | 0.436 ± 0.013 | 0.941 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.005 ± 0.001 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x32x32` | 0.047 ± 0.001 | - | 0.048 ± 0.000 | 0.029 ± 0.000 | 0.089 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | 0.006 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.013 ± 0.001 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | 0.014 ± 0.001 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x128x128` | 5.363 ± 0.068 | - | 5.347 ± 0.046 | 3.456 ± 0.047 | 7.200 ± 0.079 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x32x32` | 0.363 ± 0.010 | - | 0.364 ± 0.016 | 0.183 ± 0.012 | 0.534 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x8x8` | 0.030 ± 0.000 | - | 0.031 ± 0.000 | 0.022 ± 0.000 | 0.062 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.214 ± 0.002 | - | 0.319 ± 0.008 | 0.239 ± 0.006 | 0.250 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 0.422 ± 0.012 | - | 0.424 ± 0.011 | 0.744 ± 0.143 | 1.213 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 1.231 ± 0.003 | - | 1.225 ± 0.011 | 2.570 ± 0.099 | 2.722 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 0.658 ± 0.008 | - | 0.785 ± 0.009 | 0.509 ± 0.332 | 1.994 ± 0.824 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.002 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.048 ± 0.006 | - | 0.058 ± 0.002 | 0.035 ± 0.001 | 0.075 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.007 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.013 ± 0.000 | - | 0.017 ± 0.000 | 0.012 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.016 ± 0.000 | - | 0.021 ± 0.002 | 0.014 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 1.726 ± 0.013 | - | 1.725 ± 0.021 | 3.748 ± 0.080 | 9.994 ± 2.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | 0.013 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.129 ± 0.001 | - | 0.129 ± 0.002 | 0.212 ± 0.012 | 0.273 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.014 ± 0.003 | - | 0.015 ± 0.000 | 0.014 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.031 ± 0.000 | - | 0.038 ± 0.002 | 0.022 ± 0.000 | 0.050 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x2x2` | 0.086 ± 0.002 | - | 0.088 ± 0.001 | 0.114 ± 0.000 | 0.090 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x4x4` | 0.164 ± 0.009 | - | 0.162 ± 0.003 | 0.156 ± 0.001 | 0.137 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x8x8` | 0.424 ± 0.010 | - | 0.440 ± 0.033 | 0.347 ± 0.012 | 0.388 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x128x128` | 0.078 ± 0.001 | - | 0.080 ± 0.000 | 0.116 ± 0.010 | 0.127 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x32x32` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.001 | 0.034 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x64x24` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.000 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.009 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x128x128` | 0.601 ± 0.012 | - | 0.597 ± 0.015 | 0.894 ± 0.008 | 0.851 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x32x32` | 0.037 ± 0.001 | - | 0.039 ± 0.000 | 0.052 ± 0.001 | 0.067 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.086 ± 0.001 | - | 0.133 ± 0.001 | 0.100 ± 0.001 | 0.085 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.160 ± 0.004 | - | 0.257 ± 0.008 | 0.135 ± 0.009 | 0.136 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.207 ± 0.003 | - | 0.220 ± 0.012 | 0.255 ± 0.004 | 0.469 ± 0.076 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.107 ± 0.003 | - | 0.111 ± 0.004 | 0.133 ± 0.002 | 0.142 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.002 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.019 ± 0.001 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.021 ± 0.001 | 0.021 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.001 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.015 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.004 ± 0.001 | - | 0.005 ± 0.000 | 0.014 ± 0.001 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.015 ± 0.001 | 0.014 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.280 ± 0.012 | - | 0.289 ± 0.015 | 0.422 ± 0.018 | 0.632 ± 0.163 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.015 ± 0.000 | 0.009 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.028 ± 0.001 | - | 0.030 ± 0.011 | 0.039 ± 0.001 | 0.087 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.015 ± 0.000 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.009 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x2x2` | 0.171 ± 0.001 | - | 0.171 ± 0.001 | 0.129 ± 0.000 | 0.194 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x4x4` | 0.431 ± 0.014 | - | 0.439 ± 0.012 | 0.351 ± 0.006 | 0.531 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x8x8` | 1.338 ± 0.013 | - | 1.365 ± 0.012 | 0.922 ± 0.007 | 1.477 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x128x128` | 0.266 ± 0.008 | - | 0.263 ± 0.006 | 0.430 ± 0.009 | 0.389 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x32x32` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | 0.016 ± 0.000 | 0.043 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x64x24` | 0.017 ± 0.001 | - | 0.018 ± 0.000 | 0.019 ± 0.000 | 0.034 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.006 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x128x128` | 2.109 ± 0.010 | - | 2.099 ± 0.034 | 3.510 ± 0.024 | 3.087 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x32x32` | 0.139 ± 0.001 | - | 0.142 ± 0.001 | 0.109 ± 0.000 | 0.140 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.010 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.172 ± 0.014 | - | 0.218 ± 0.012 | 0.194 ± 0.001 | 0.188 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.178 ± 0.002 | - | 0.178 ± 0.003 | 0.488 ± 0.010 | 0.501 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.550 ± 0.012 | - | 0.574 ± 0.010 | 1.274 ± 0.022 | 0.843 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.269 ± 0.010 | - | 0.339 ± 0.009 | 0.368 ± 0.012 | 0.543 ± 0.069 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.020 ± 0.000 | - | 0.027 ± 0.007 | 0.026 ± 0.000 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.019 ± 0.002 | - | 0.024 ± 0.000 | 0.025 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 0.935 ± 0.018 | - | 0.951 ± 0.009 | 2.795 ± 0.232 | 4.207 ± 0.551 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.075 ± 0.001 | - | 0.075 ± 0.002 | 0.166 ± 0.001 | 0.186 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.016 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.114 ± 0.001 | - | 0.091 ± 0.014 | 0.057 ± 0.001 | 0.190 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.174 ± 0.008 | - | 0.151 ± 0.000 | 0.080 ± 0.001 | 0.266 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.445 ± 0.019 | - | 0.464 ± 0.011 | 0.304 ± 0.008 | 0.537 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x128x128,rhs=1` | 0.054 ± 0.001 | - | 0.054 ± 0.001 | 0.095 ± 0.001 | 0.117 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x2x2,rhs=1` | 0.001 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x32x32,rhs=1` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.001 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x4x4,rhs=1` | 0.001 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x128x128,rhs=1` | 0.411 ± 0.008 | - | 0.415 ± 0.020 | 0.724 ± 0.024 | 0.675 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x32x32,rhs=1` | 0.033 ± 0.001 | - | 0.035 ± 0.000 | 0.051 ± 0.000 | 0.076 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.115 ± 0.001 | - | 0.136 ± 0.002 | 0.076 ± 0.001 | 0.181 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.094 ± 0.003 | - | 0.104 ± 0.003 | 0.100 ± 0.001 | 0.254 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.212 ± 0.004 | - | 0.239 ± 0.009 | 0.244 ± 0.010 | 0.653 ± 0.095 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.075 ± 0.002 | - | 0.085 ± 0.001 | 0.118 ± 0.001 | 0.096 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.022 ± 0.001 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.002 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.017 ± 0.001 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.017 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.199 ± 0.002 | - | 0.233 ± 0.007 | 0.360 ± 0.015 | 0.515 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.017 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.025 ± 0.000 | - | 0.030 ± 0.000 | 0.040 ± 0.001 | 0.086 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.009 ± 0.002 | 0.017 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x2x2` | 0.839 ± 0.007 | - | 0.850 ± 0.011 | 1.069 ± 0.003 | 1.366 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x4x4` | 2.829 ± 0.040 | - | 2.828 ± 0.036 | 3.786 ± 0.024 | 3.642 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x8x8` | 8.921 ± 0.132 | - | 8.838 ± 0.067 | 11.814 ± 0.062 | 10.847 ± 0.144 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x128x128` | 2.223 ± 0.044 | - | 2.227 ± 0.027 | 4.254 ± 0.037 | 2.894 ± 0.130 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x32x32` | 0.123 ± 0.007 | - | 0.124 ± 0.001 | 0.157 ± 0.003 | 0.162 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x64x24` | 0.103 ± 0.001 | - | 0.103 ± 0.006 | 0.142 ± 0.005 | 0.146 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x8x8` | 0.027 ± 0.000 | - | 0.028 ± 0.000 | 0.041 ± 0.001 | 0.040 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.017 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x4x4` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.020 ± 0.001 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x8x8` | 0.035 ± 0.000 | - | 0.036 ± 0.001 | 0.052 ± 0.001 | 0.051 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x128x128` | 17.871 ± 0.041 | - | 18.161 ± 0.336 | 33.978 ± 0.510 | 22.606 ± 0.141 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x2x2` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x32x32` | 0.980 ± 0.007 | - | 0.972 ± 0.004 | 1.213 ± 0.009 | 1.088 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x4x4` | 0.024 ± 0.000 | - | 0.025 ± 0.000 | 0.035 ± 0.001 | 0.037 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x8x8` | 0.068 ± 0.000 | - | 0.070 ± 0.000 | 0.097 ± 0.000 | 0.113 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 0.318 ± 0.010 | - | 0.319 ± 0.008 | 1.018 ± 0.424 | 1.377 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 0.947 ± 0.008 | - | 0.954 ± 0.012 | 3.694 ± 0.023 | 1.821 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 2.824 ± 0.026 | - | 2.839 ± 0.076 | 13.821 ± 0.201 | 5.655 ± 0.130 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 2.261 ± 0.045 | - | 2.304 ± 0.030 | 3.288 ± 0.019 | 3.287 ± 0.080 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.125 ± 0.002 | - | 0.151 ± 0.002 | 0.196 ± 0.005 | 0.148 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.101 ± 0.001 | - | 0.125 ± 0.003 | 0.172 ± 0.005 | 0.153 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.011 ± 0.000 | - | 0.014 ± 0.000 | 0.018 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.011 ± 0.000 | - | 0.014 ± 0.000 | 0.016 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.027 ± 0.000 | - | 0.034 ± 0.002 | 0.039 ± 0.000 | 0.042 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.013 ± 0.000 | - | 0.018 ± 0.000 | 0.019 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.036 ± 0.000 | - | 0.044 ± 0.003 | 0.051 ± 0.000 | 0.052 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 7.847 ± 0.081 | - | 7.814 ± 0.061 | 26.048 ± 0.254 | 37.976 ± 17.414 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.002 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 0.364 ± 0.012 | - | 0.367 ± 0.011 | 1.499 ± 0.006 | 0.511 ± 0.140 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.024 ± 0.000 | - | 0.031 ± 0.002 | 0.034 ± 0.000 | 0.037 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.069 ± 0.000 | - | 0.085 ± 0.002 | 0.095 ± 0.000 | 0.099 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x2x2` | 0.669 ± 0.012 | - | 0.669 ± 0.010 | 0.761 ± 0.011 | 0.852 ± 0.442 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x4x4` | 2.489 ± 0.016 | - | 2.505 ± 0.017 | 3.143 ± 0.024 | 2.717 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x8x8` | 7.888 ± 0.064 | - | 7.932 ± 0.264 | 10.205 ± 0.131 | 8.910 ± 0.077 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x128x128` | 1.414 ± 0.014 | - | 1.399 ± 0.011 | 1.783 ± 0.009 | 1.552 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x32x32` | 0.094 ± 0.002 | - | 0.095 ± 0.000 | 0.108 ± 0.001 | 0.127 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x64x24` | 0.066 ± 0.001 | - | 0.067 ± 0.001 | 0.087 ± 0.002 | 0.117 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x8x8` | 0.024 ± 0.000 | - | 0.025 ± 0.000 | 0.034 ± 0.001 | 0.033 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x4x4` | 0.014 ± 0.003 | - | 0.013 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x8x8` | 0.031 ± 0.000 | - | 0.032 ± 0.000 | 0.043 ± 0.001 | 0.042 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x128x128` | 11.354 ± 0.237 | - | 11.329 ± 0.065 | 14.326 ± 0.342 | 11.983 ± 0.128 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x32x32` | 0.725 ± 0.007 | - | 0.729 ± 0.011 | 0.833 ± 0.007 | 0.815 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x4x4` | 0.021 ± 0.000 | - | 0.022 ± 0.000 | 0.029 ± 0.000 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x8x8` | 0.062 ± 0.000 | - | 0.063 ± 0.000 | 0.081 ± 0.001 | 0.087 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.670 ± 0.001 | - | 0.935 ± 0.004 | 1.020 ± 0.295 | 0.857 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 0.849 ± 0.005 | - | 0.856 ± 0.053 | 3.101 ± 0.042 | 1.368 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 2.556 ± 0.022 | - | 2.566 ± 0.037 | 12.614 ± 0.261 | 4.495 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 1.457 ± 0.019 | - | 1.463 ± 0.213 | 1.903 ± 0.020 | 1.904 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.097 ± 0.002 | - | 0.111 ± 0.001 | 0.147 ± 0.006 | 0.121 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.068 ± 0.001 | - | 0.082 ± 0.003 | 0.112 ± 0.002 | 0.102 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | 0.025 ± 0.010 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.010 ± 0.003 | - | 0.014 ± 0.001 | 0.015 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.025 ± 0.000 | - | 0.031 ± 0.002 | 0.042 ± 0.012 | 0.033 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.012 ± 0.003 | - | 0.017 ± 0.000 | 0.017 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.032 ± 0.000 | - | 0.040 ± 0.002 | 0.042 ± 0.000 | 0.041 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 4.780 ± 0.047 | - | 4.810 ± 0.082 | 14.791 ± 0.203 | 17.509 ± 3.984 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.010 ± 0.003 | - | 0.011 ± 0.000 | 0.016 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 0.256 ± 0.010 | - | 0.258 ± 0.010 | 1.140 ± 0.041 | 0.437 ± 0.090 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.022 ± 0.000 | - | 0.028 ± 0.002 | 0.029 ± 0.000 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.064 ± 0.001 | - | 0.077 ± 0.002 | 0.081 ± 0.001 | 0.080 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x2x2` | 0.406 ± 0.008 | - | unsupported | 0.207 ± 0.012 | 0.445 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x4x4` | 1.466 ± 0.014 | - | unsupported | 1.366 ± 0.005 | 1.729 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x8x8` | 4.102 ± 0.016 | - | unsupported | 3.694 ± 0.022 | 4.573 ± 0.111 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x128x128` | 0.899 ± 0.014 | - | unsupported | 0.789 ± 0.015 | 0.758 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | unsupported | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x32x32` | 0.043 ± 0.002 | - | unsupported | 0.040 ± 0.000 | 0.045 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x64x24` | 0.034 ± 0.001 | - | unsupported | 0.035 ± 0.001 | 0.040 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | 0.006 ± 0.001 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x8x8` | 0.013 ± 0.000 | - | unsupported | 0.016 ± 0.001 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x8x8` | 0.017 ± 0.000 | - | unsupported | 0.019 ± 0.001 | 0.026 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x128x128` | 7.211 ± 0.065 | - | unsupported | 6.159 ± 0.071 | 6.106 ± 0.122 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x32x32` | 0.327 ± 0.007 | - | unsupported | 0.287 ± 0.008 | 0.324 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | unsupported | 0.015 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x8x8` | 0.033 ± 0.000 | - | unsupported | 0.033 ± 0.000 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.404 ± 0.010 | - | unsupported | 0.334 ± 0.009 | 0.448 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 0.515 ± 0.010 | - | unsupported | 1.362 ± 0.021 | 0.925 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 1.380 ± 0.022 | - | unsupported | 4.909 ± 0.056 | 2.417 ± 0.264 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 0.995 ± 0.006 | - | unsupported | 0.928 ± 0.015 | 0.951 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.051 ± 0.003 | - | unsupported | 0.053 ± 0.002 | 0.048 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.008 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.042 ± 0.002 | - | unsupported | 0.046 ± 0.002 | 0.053 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | 0.013 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.016 ± 0.000 | - | unsupported | 0.015 ± 0.001 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | unsupported | 0.014 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.021 ± 0.000 | - | unsupported | 0.019 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 2.327 ± 0.015 | - | unsupported | 7.232 ± 0.158 | 8.030 ± 0.219 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.005 ± 0.003 | - | unsupported | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.120 ± 0.001 | - | unsupported | 0.372 ± 0.086 | 0.204 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.013 ± 0.000 | - | unsupported | 0.021 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.040 ± 0.002 | - | unsupported | 0.032 ± 0.000 | 0.040 ± 0.001 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x16x16,rhs=1` | 0.867 ± 0.011 | - | unsupported | 0.754 ± 0.006 | 2.567 ± 0.120 | 1.792 ± 0.126 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x2x2,rhs=1` | 0.069 ± 0.000 | - | unsupported | 0.035 ± 0.001 | 0.084 ± 0.002 | 0.095 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x4x4,rhs=1` | 0.119 ± 0.003 | - | unsupported | 0.051 ± 0.002 | 0.124 ± 0.010 | 0.148 ± 0.019 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x8x8,rhs=1` | 0.299 ± 0.010 | - | unsupported | 0.169 ± 0.001 | 0.325 ± 0.010 | 0.545 ± 0.139 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.396 ± 0.006 | - | unsupported | 0.350 ± 0.010 | 0.710 ± 0.027 | 1.913 ± 0.218 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.101 ± 0.002 | - | unsupported | 0.038 ± 0.004 | 0.071 ± 0.003 | 0.075 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.181 ± 0.003 | - | unsupported | 0.048 ± 0.001 | 0.118 ± 0.002 | 0.120 ± 0.007 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.141 ± 0.002 | - | unsupported | 0.101 ± 0.002 | 0.365 ± 0.017 | 0.500 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.383 ± 0.009 | - | unsupported | 0.268 ± 0.001 | 0.584 ± 0.027 | 0.246 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.033 ± 0.000 | - | unsupported | 0.026 ± 0.000 | 0.136 ± 0.001 | 0.039 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.041 ± 0.000 | - | unsupported | 0.033 ± 0.000 | 0.172 ± 0.003 | 0.063 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.130 ± 0.001 | - | unsupported | 0.121 ± 0.000 | 0.274 ± 0.015 | 0.116 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.199 ± 0.010 | - | unsupported | 0.335 ± 0.010 | 0.623 ± 0.060 | 0.254 ± 0.010 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.050 ± 0.002 | - | unsupported | 0.043 ± 0.002 | 0.127 ± 0.003 | 0.040 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.062 ± 0.001 | - | unsupported | 0.056 ± 0.002 | 0.152 ± 0.002 | 0.065 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.086 ± 0.001 | - | unsupported | 0.149 ± 0.003 | 0.250 ± 0.016 | 0.119 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.205 ± 0.001 | - | 0.204 ± 0.002 | 0.145 ± 0.005 | 0.260 ± 0.010 | 0.150 ± 0.007 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.025 ± 0.000 | - | 0.026 ± 0.000 | 0.045 ± 0.001 | 0.060 ± 0.001 | 0.031 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.029 ± 0.000 | - | 0.031 ± 0.000 | 0.056 ± 0.000 | 0.073 ± 0.002 | 0.043 ± 0.023 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.077 ± 0.000 | - | 0.081 ± 0.000 | 0.086 ± 0.001 | 0.122 ± 0.003 | 0.074 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.100 ± 0.012 | - | 0.100 ± 0.001 | 0.173 ± 0.002 | 0.296 ± 0.072 | 0.152 ± 0.005 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.037 ± 0.002 | - | 0.038 ± 0.002 | 0.071 ± 0.001 | 0.059 ± 0.002 | 0.030 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.043 ± 0.002 | - | 0.046 ± 0.002 | 0.083 ± 0.003 | 0.074 ± 0.002 | 0.044 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.045 ± 0.000 | - | 0.050 ± 0.001 | 0.111 ± 0.001 | 0.138 ± 0.009 | 0.075 ± 0.000 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 1 | `1536x1536` | 19.749 ± 0.211 | - | 19.231 ± 0.700 | 52.211 ± 0.585 | 56.403 ± 1.127 | 33.760 ± 6.591 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 10.057 ± 0.147 | - | 10.024 ± 0.273 | 20.880 ± 0.163 | 38.980 ± 8.148 | 23.928 ± 8.182 | - |
| cpu/linalg_uncovered | `det` | f64 | 1 | `1024x1024` | 12.215 ± 0.349 | - | 11.015 ± 0.134 | 19.398 ± 0.449 | 15.371 ± 0.192 | 11.986 ± 1.569 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 8.574 ± 0.951 | - | 6.301 ± 0.343 | 8.650 ± 0.152 | 8.281 ± 0.247 | 7.120 ± 0.657 | - |
| cpu/linalg_uncovered | `eig` | f64 | 1 | `160x160` | 5.186 ± 0.207 | - | 5.156 ± 0.070 | 5.725 ± 0.034 | 5.131 ± 0.029 | 5.077 ± 0.252 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 5.938 ± 0.081 | - | 6.119 ± 0.086 | 6.546 ± 0.082 | 7.268 ± 0.133 | 6.989 ± 0.198 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 1 | `192x192` | 6.431 ± 0.041 | - | 6.422 ± 0.073 | 6.214 ± 0.061 | 6.306 ± 0.556 | 6.211 ± 0.062 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 7.697 ± 0.054 | - | 7.729 ± 0.087 | 7.318 ± 0.152 | 9.035 ± 0.396 | 8.710 ± 0.052 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 1 | `512x512` | 12.515 ± 0.075 | - | 12.715 ± 0.058 | 13.113 ± 0.113 | 22.849 ± 0.325 | 8.707 ± 0.181 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 12.012 ± 0.190 | - | 11.869 ± 0.135 | 10.466 ± 0.110 | 20.938 ± 0.168 | 8.144 ± 0.190 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `256x128` | 0.150 ± 0.003 | 0.160 ± 0.001 | unsupported | 0.449 ± 0.009 | 0.501 ± 0.026 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `768x384` | 2.635 ± 0.048 | 2.769 ± 0.177 | unsupported | 6.694 ± 0.036 | 5.549 ± 0.074 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.172 ± 0.003 | 0.192 ± 0.003 | unsupported | 0.358 ± 0.007 | 0.708 ± 0.095 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 2.094 ± 0.011 | 2.167 ± 0.437 | unsupported | 4.172 ± 0.092 | 5.732 ± 0.259 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 1 | `768x768` | 15.127 ± 0.706 | - | 16.051 ± 0.536 | 32.416 ± 0.687 | 24.674 ± 0.684 | 16.343 ± 2.032 | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 8.535 ± 0.113 | - | 8.660 ± 0.183 | 16.299 ± 0.114 | 13.622 ± 0.696 | 9.331 ± 0.061 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 1 | `768x384,rhs=16` | - | 7.997 ± 0.135 | 7.862 ± 0.273 | 6.872 ± 0.140 | 34.957 ± 0.511 | 4.114 ± 0.037 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 5.317 ± 0.142 | 5.134 ± 0.053 | 4.394 ± 0.179 | 33.197 ± 1.531 | 3.689 ± 3.900 | - |
| cpu/linalg_uncovered | `lu` | f64 | 1 | `1024x1024` | 12.311 ± 0.110 | - | 12.277 ± 0.527 | 28.193 ± 0.623 | 25.548 ± 0.290 | 17.622 ± 19.218 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 8.499 ± 0.182 | - | 8.758 ± 0.248 | 13.177 ± 0.249 | 18.454 ± 0.237 | 14.096 ± 2.626 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 1 | `2048x2048` | 0.987 ± 0.070 | - | 1.070 ± 0.123 | 1.014 ± 0.060 | 17.532 ± 0.202 | 2.333 ± 0.022 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 0.549 ± 0.024 | - | 0.396 ± 0.074 | 1.009 ± 0.038 | 10.642 ± 2.906 | 2.387 ± 0.026 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 1 | `512x256` | 8.829 ± 0.159 | - | 8.673 ± 0.087 | 15.384 ± 0.158 | 12.690 ± 0.099 | 11.397 ± 0.212 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 9.287 ± 1.499 | - | 9.702 ± 0.245 | 12.153 ± 0.211 | 13.051 ± 0.560 | 11.531 ± 3.108 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 1 | `512x256` | 8.727 ± 0.098 | - | 8.541 ± 0.058 | 15.356 ± 0.332 | 12.601 ± 0.144 | 11.439 ± 0.449 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 9.353 ± 0.599 | - | 9.516 ± 0.075 | 12.380 ± 0.136 | 13.192 ± 0.831 | 11.503 ± 2.291 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `256x128` | 0.607 ± 0.072 | 0.637 ± 0.005 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `768x384` | 11.879 ± 1.687 | 11.939 ± 0.159 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 0.582 ± 0.016 | 0.575 ± 0.084 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 7.758 ± 0.644 | 7.280 ± 1.038 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `256x128` | 0.545 ± 0.070 | 0.594 ± 0.005 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `768x384` | 11.990 ± 0.230 | 12.545 ± 0.350 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 0.579 ± 0.008 | 0.584 ± 0.042 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 7.519 ± 0.025 | 7.401 ± 0.801 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 1 | `1024x1024` | 12.403 ± 0.607 | - | 11.183 ± 0.752 | 20.066 ± 0.415 | 15.226 ± 0.076 | 11.862 ± 0.563 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 8.759 ± 0.475 | - | 6.469 ± 0.080 | 8.587 ± 0.142 | 8.288 ± 0.066 | 6.989 ± 3.832 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 1 | `768x384` | - | 27.182 ± 0.106 | 27.288 ± 0.598 | 45.632 ± 0.449 | 36.745 ± 0.167 | 35.362 ± 6.124 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 17.450 ± 0.217 | 16.898 ± 0.424 | 28.497 ± 1.407 | 31.980 ± 1.552 | 34.103 ± 11.622 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 1 | `4096x4096,rhs=64` | 14.877 ± 0.114 | - | 15.415 ± 0.172 | 24.579 ± 0.167 | 123.085 ± 2.651 | 17.237 ± 0.141 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 9.840 ± 0.296 | - | 9.318 ± 0.169 | 17.263 ± 0.104 | 102.926 ± 11.203 | 13.069 ± 0.508 | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | 0.048 ± 0.000 | 0.048 ± 0.001 | unsupported | 0.122 ± 0.027 | 0.116 ± 0.005 | - | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | 0.794 ± 0.004 | 0.780 ± 0.013 | unsupported | 1.856 ± 0.046 | 1.192 ± 0.212 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.033 ± 0.002 | 0.033 ± 0.001 | unsupported | 0.057 ± 0.001 | 0.036 ± 0.001 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 0.336 ± 0.014 | 0.337 ± 0.147 | unsupported | 0.771 ± 0.012 | 0.584 ± 0.282 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | 0.023 ± 0.001 | 0.023 ± 0.001 | unsupported | 0.080 ± 0.003 | 0.166 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | 0.374 ± 0.005 | 0.368 ± 0.001 | unsupported | 0.998 ± 0.017 | 1.928 ± 0.032 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.020 ± 0.000 | 0.021 ± 0.000 | unsupported | 0.054 ± 0.019 | 0.105 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 0.182 ± 0.004 | 0.183 ± 0.005 | unsupported | 0.390 ± 0.020 | 0.776 ± 0.021 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | 0.081 ± 0.000 | 0.081 ± 0.001 | unsupported | 0.086 ± 0.001 | 0.145 ± 0.001 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | 1.298 ± 0.008 | 1.290 ± 0.010 | unsupported | 2.124 ± 0.148 | 1.416 ± 0.015 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.041 ± 0.000 | 0.042 ± 0.002 | unsupported | 0.057 ± 0.001 | 0.095 ± 0.008 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 0.521 ± 0.007 | 0.517 ± 0.038 | unsupported | 0.792 ± 0.025 | 0.769 ± 0.030 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `1024x64` | 0.039 ± 0.003 | 0.048 ± 0.003 | unsupported | 0.073 ± 0.001 | 0.145 ± 0.001 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `4096x256` | 0.419 ± 0.003 | 0.448 ± 0.019 | unsupported | 0.686 ± 0.014 | 1.488 ± 0.054 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.083 ± 0.000 | 0.095 ± 0.007 | unsupported | 0.053 ± 0.002 | 0.125 ± 0.001 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 0.325 ± 0.022 | 0.332 ± 0.017 | unsupported | 0.285 ± 0.002 | 1.170 ± 0.042 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `1024x64` | 0.049 ± 0.001 | 0.055 ± 0.004 | unsupported | 0.032 ± 0.000 | 0.198 ± 0.009 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `4096x256` | 0.601 ± 0.013 | 0.646 ± 0.020 | unsupported | 0.471 ± 0.010 | 2.385 ± 0.027 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.102 ± 0.002 | 0.108 ± 0.004 | unsupported | 0.039 ± 0.001 | 0.176 ± 0.003 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 0.402 ± 0.009 | 0.404 ± 0.022 | unsupported | 0.224 ± 0.006 | 1.468 ± 0.166 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `1024x64` | 0.058 ± 0.001 | 0.069 ± 0.002 | unsupported | unsupported | 0.213 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `4096x256` | 0.764 ± 0.008 | 0.803 ± 0.101 | unsupported | unsupported | 3.325 ± 0.070 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.119 ± 0.008 | 0.132 ± 0.001 | unsupported | unsupported | 0.200 ± 0.014 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 0.524 ± 0.020 | 0.559 ± 0.025 | unsupported | unsupported | 1.906 ± 0.133 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `1024x64` | 0.006 ± 0.000 | 0.009 ± 0.000 | unsupported | 0.008 ± 0.000 | 0.032 ± 0.003 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `4096x256` | 0.056 ± 0.000 | 0.059 ± 0.002 | unsupported | 0.048 ± 0.003 | 0.200 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.018 ± 0.001 | 0.020 ± 0.001 | unsupported | 0.009 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.055 ± 0.003 | 0.059 ± 0.004 | unsupported | 0.036 ± 0.012 | 0.183 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `1024x64` | 0.022 ± 0.002 | 0.029 ± 0.002 | unsupported | 0.028 ± 0.003 | 0.134 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `4096x256` | 0.234 ± 0.006 | 0.250 ± 0.006 | unsupported | 0.345 ± 0.024 | 1.496 ± 0.027 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.044 ± 0.004 | 0.052 ± 0.005 | unsupported | 0.068 ± 0.002 | 0.115 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 0.182 ± 0.013 | 0.179 ± 0.022 | unsupported | 0.230 ± 0.011 | 0.931 ± 0.023 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | 0.016 ± 0.000 | 0.017 ± 0.002 | unsupported | 0.065 ± 0.001 | 0.123 ± 0.003 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | 0.271 ± 0.002 | 0.271 ± 0.013 | unsupported | 0.973 ± 0.028 | 1.266 ± 0.028 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.017 ± 0.001 | 0.018 ± 0.000 | unsupported | 0.048 ± 0.001 | 0.090 ± 0.005 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.134 ± 0.001 | 0.134 ± 0.003 | unsupported | 0.385 ± 0.031 | 0.704 ± 0.103 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | 0.017 ± 0.000 | 0.018 ± 0.000 | unsupported | 0.065 ± 0.002 | 0.126 ± 0.002 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | 0.280 ± 0.004 | 0.283 ± 0.006 | unsupported | 0.979 ± 0.025 | 1.291 ± 0.038 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.018 ± 0.000 | 0.018 ± 0.000 | unsupported | 0.069 ± 0.002 | 0.099 ± 0.006 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 0.142 ± 0.002 | 0.141 ± 0.003 | unsupported | 0.383 ± 0.020 | 0.731 ± 0.036 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `1024x64` | 0.044 ± 0.001 | 0.053 ± 0.001 | unsupported | 0.041 ± 0.001 | 0.189 ± 0.005 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `4096x256` | 0.600 ± 0.015 | 0.639 ± 0.042 | unsupported | 0.524 ± 0.010 | 2.342 ± 0.041 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.094 ± 0.001 | 0.107 ± 0.003 | unsupported | 0.040 ± 0.002 | 0.172 ± 0.001 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 0.399 ± 0.018 | 0.410 ± 0.030 | unsupported | 0.217 ± 0.003 | 1.657 ± 0.219 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | 0.072 ± 0.001 | 0.073 ± 0.001 | unsupported | 0.126 ± 0.002 | 0.242 ± 0.005 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | 1.167 ± 0.007 | 1.174 ± 0.016 | unsupported | 1.911 ± 0.040 | 3.223 ± 0.024 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.039 ± 0.000 | 0.040 ± 0.000 | unsupported | 0.106 ± 0.003 | 0.153 ± 0.009 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 0.481 ± 0.002 | 0.469 ± 0.018 | unsupported | 0.740 ± 0.008 | 1.693 ± 0.016 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `1024x64` | 0.441 ± 0.004 | 0.942 ± 0.051 | unsupported | 0.205 ± 0.002 | 0.127 ± 0.003 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `4096x256` | 8.265 ± 0.100 | 17.087 ± 0.319 | unsupported | 4.798 ± 0.058 | 1.394 ± 0.053 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 0.360 ± 0.022 | 0.942 ± 0.019 | unsupported | 0.222 ± 0.002 | 0.089 ± 0.010 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 5.901 ± 0.452 | 16.220 ± 1.645 | unsupported | 1.983 ± 0.168 | 0.777 ± 0.025 | - | - |
| cpu/output_reuse | `add_into` | f64 | 1 | `33554432` | 20.288 ± 0.421 | - | unsupported | 20.122 ± 0.105 | - | 21.141 ± 0.470 | 75.295 ± 1.405 |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 19.682 ± 0.461 | - | unsupported | 19.613 ± 1.112 | - | 20.217 ± 0.564 | 27.729 ± 0.717 |
| cpu/output_reuse | `conj_into` | c64 | 1 | `16777216` | 14.332 ± 0.385 | - | unsupported | 13.781 ± 0.277 | - | 15.805 ± 0.300 | 15.092 ± 0.270 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 12.847 ± 0.223 | - | unsupported | 13.925 ± 0.658 | - | 14.240 ± 0.298 | 12.947 ± 0.225 |
| cpu/output_reuse | `copy_read_into` | f64 | 1 | `33554432` | 13.104 ± 0.163 | - | unsupported | 13.963 ± 0.183 | - | 13.739 ± 0.240 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 12.808 ± 0.252 | - | unsupported | 13.735 ± 0.416 | - | 13.620 ± 0.084 | - |
| cpu/output_reuse | `div_into` | f64 | 1 | `33554432` | 19.984 ± 0.286 | - | unsupported | 20.253 ± 0.208 | - | 21.471 ± 0.239 | 76.501 ± 0.513 |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 18.995 ± 0.667 | - | unsupported | 18.454 ± 0.718 | - | 20.837 ± 0.675 | 28.985 ± 2.127 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 1 | `1024x1024` | 20.861 ± 0.108 | - | unsupported | 41.474 ± 0.317 | - | 23.824 ± 0.203 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 11.359 ± 0.050 | - | unsupported | 21.693 ± 0.220 | - | 11.587 ± 0.144 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 1 | `1024x1024` | 21.638 ± 0.277 | - | unsupported | 40.605 ± 0.187 | - | 23.780 ± 0.293 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 11.413 ± 0.029 | - | unsupported | 21.825 ± 1.986 | - | 11.683 ± 0.083 | - |
| cpu/output_reuse | `mul_into` | f64 | 1 | `33554432` | 20.086 ± 0.697 | - | unsupported | 20.294 ± 0.297 | - | 20.661 ± 0.475 | 75.010 ± 0.493 |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 19.482 ± 0.542 | - | unsupported | 19.013 ± 0.385 | - | 20.579 ± 0.427 | 27.904 ± 1.507 |
| cpu/output_reuse | `neg_into` | f64 | 1 | `33554432` | 14.374 ± 0.590 | - | unsupported | 14.064 ± 0.412 | - | 14.556 ± 0.429 | 47.979 ± 0.730 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 13.353 ± 0.121 | - | unsupported | 13.114 ± 0.233 | - | 13.985 ± 0.497 | 18.110 ± 1.020 |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `256x256,rhs=16` | 0.271 ± 0.003 | unsupported | unsupported | 0.604 ± 0.008 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `768x768,rhs=16` | 4.367 ± 0.150 | unsupported | unsupported | 9.753 ± 0.314 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 0.288 ± 0.005 | unsupported | unsupported | 0.400 ± 0.005 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 2.851 ± 0.063 | unsupported | unsupported | 4.947 ± 0.148 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 1 | `33554432` | 20.129 ± 0.359 | - | unsupported | 20.583 ± 3.416 | - | 20.933 ± 0.633 | 76.398 ± 1.387 |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 19.333 ± 0.395 | - | unsupported | 19.334 ± 0.483 | - | 20.685 ± 0.675 | 28.006 ± 1.367 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 1 | `8192x1 -> 8192x4096` | 92.292 ± 1.254 | - | 0.001 ± 0.000 | 92.013 ± 1.127 | 88.879 ± 2.284 | 111.772 ± 4.823 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 35.392 ± 0.270 | - | 0.001 ± 0.000 | 28.037 ± 3.562 | 47.614 ± 1.089 | 110.557 ± 1.279 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 1 | `33554432` | 51.925 ± 0.831 | - | 50.523 ± 0.233 | 53.451 ± 1.764 | 57.248 ± 2.194 | 59.156 ± 0.553 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 18.885 ± 0.355 | - | 18.882 ± 0.402 | 19.369 ± 0.489 | 30.725 ± 0.685 | 62.200 ± 1.231 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 1 | `8192 -> 8192x8192` | 177.879 ± 0.817 | - | 176.005 ± 0.671 | 180.901 ± 2.371 | 180.522 ± 2.057 | 215.962 ± 2.142 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 55.817 ± 1.052 | - | 60.347 ± 0.690 | 54.563 ± 1.725 | 96.246 ± 2.002 | 218.444 ± 4.587 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 1 | `8388608x2x2 -> 8388608x2` | 47.335 ± 0.433 | - | 48.030 ± 1.035 | 62.366 ± 3.272 | 48.047 ± 0.547 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 16.752 ± 0.619 | - | 16.783 ± 4.838 | 22.061 ± 0.785 | 27.098 ± 0.753 | - | - |
| cpu/structural_shape | `reshape` | f64 | 1 | `33554432 -> 8192x4096` | 114.585 ± 1.032 | - | 0.001 ± 0.000 | 100.342 ± 3.301 | 101.395 ± 3.264 | 131.931 ± 0.982 | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 33.860 ± 1.911 | - | 0.002 ± 0.000 | 33.041 ± 0.586 | 38.171 ± 3.481 | 137.257 ± 3.928 | - |
| cpu/structural_shape | `transpose` | f64 | 1 | `4096x4096` | 75.107 ± 1.413 | - | 0.001 ± 0.000 | 60.882 ± 0.664 | 59.438 ± 0.876 | 155.791 ± 14.774 | 107.238 ± 2.842 |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 24.444 ± 0.392 | - | 0.001 ± 0.000 | 60.965 ± 0.671 | 32.876 ± 1.467 | 153.040 ± 3.784 | 46.529 ± 10.912 |
| cpu/structural_shape | `tril` | f64 | 1 | `4096x4096` | 47.995 ± 0.315 | - | 47.690 ± 0.431 | 56.342 ± 0.885 | 52.898 ± 1.949 | 70.527 ± 0.814 | - |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 16.944 ± 0.243 | - | 17.305 ± 2.147 | 19.108 ± 0.539 | 29.611 ± 0.859 | 70.411 ± 2.076 | - |
| cpu/structural_shape | `triu` | f64 | 1 | `4096x4096` | 47.644 ± 0.456 | - | 47.738 ± 0.260 | 53.489 ± 0.661 | 53.115 ± 1.223 | 69.456 ± 1.043 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 17.075 ± 4.958 | - | 17.144 ± 3.876 | 17.458 ± 0.366 | 29.329 ± 0.722 | 70.558 ± 0.894 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | f64 | 1 | `33554432 -> 8192x4096` | 0.001 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | f64 | 4 | `33554432 -> 8192x4096` | 0.001 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 5.523348 | 345209.25 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 1.832901 | 114556.31 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 1.951681 | 121980.06 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 3.810784 | 238174.00 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.372887 | 148305.44 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.595442 | 162215.12 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 13.046373 | 815398.31 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 12.243414 | 765213.38 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 4.940016 | 308751.00 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 4.251428 | 265714.25 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.009576 | 500598.50 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 7.188417 | 449276.06 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 2.404965 | 150310.31 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 2.565587 | 160349.19 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 88.786546 | 5549159.12 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 107.105179 | 6694073.69 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 42.155574 | 2634723.38 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 44.301408 | 2768838.00 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 11.330709 | 708169.31 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 5.728812 | 358050.75 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 2.745969 | 171623.06 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 3.071730 | 191983.12 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 91.713208 | 5732075.50 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 66.751440 | 4171965.00 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 33.498103 | 2093631.44 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 34.676489 | 2167280.56 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 9.717347 | 607334.19 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 10.199444 | 637465.25 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 190.057174 | 11878573.38 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 191.020416 | 11938776.00 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 9.314470 | 582154.38 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 9.197544 | 574846.50 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 124.132358 | 7758272.38 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 116.486808 | 7280425.50 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 8.722548 | 545159.25 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 9.504817 | 594051.06 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 191.843086 | 11990192.88 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 200.712736 | 12544546.00 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 9.264484 | 579030.25 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 9.345117 | 584069.81 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 120.305463 | 7519091.44 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 118.414603 | 7400912.69 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.418791 | 115918.61 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.834771 | 122418.30 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.044159 | 47564.98 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.100665 | 48447.89 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.537515 | 1192189.38 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.849455 | 1856181.88 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.351125 | 793890.62 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.239206 | 779900.75 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.294869 | 35857.33 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.616994 | 56515.53 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.091242 | 32675.66 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.083771 | 32558.92 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.673585 | 584198.12 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.164603 | 770575.38 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.685748 | 335718.50 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.693399 | 336674.88 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.596902 | 165576.59 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.108682 | 79823.16 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.471508 | 22992.31 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.493472 | 23335.50 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.421002 | 1927625.25 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.986689 | 998336.12 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.992972 | 374121.50 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.946211 | 368276.38 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.747911 | 105436.11 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.454878 | 53982.47 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.311396 | 20490.56 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.322934 | 20670.84 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.204633 | 775579.12 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.119823 | 389977.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.459780 | 182472.50 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.463516 | 182939.50 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.281910 | 145029.84 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.516466 | 86194.78 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.172297 | 80817.14 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.208682 | 81385.66 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.325259 | 1415657.38 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 16.989321 | 2123665.12 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.382541 | 1297817.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.316172 | 1289521.50 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.090796 | 95168.69 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.665688 | 57276.38 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.646658 | 41354.03 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.710856 | 42357.12 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.149089 | 768636.12 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.335269 | 791908.62 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.164677 | 520584.62 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.132098 | 516512.25 |
| layer_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.309811 | 145465.80 |
| layer_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.665493 | 72898.33 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.503374 | 39115.22 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.097269 | 48394.83 |
| layer_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.905029 | 1488128.62 |
| layer_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.487082 | 685885.25 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.351603 | 418950.38 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.583993 | 447999.12 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.017775 | 125277.73 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.376609 | 52759.52 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.311115 | 82986.17 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.083939 | 95061.55 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.360319 | 1170039.88 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.282000 | 285250.00 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.600399 | 325049.88 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.656975 | 332121.88 |
| log_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.646731 | 197605.17 |
| log_softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 2.045383 | 31959.11 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.163829 | 49434.83 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.491984 | 54562.25 |
| log_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 19.076832 | 2384604.00 |
| log_softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 3.770815 | 471351.88 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.811884 | 601485.50 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.164536 | 645567.00 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.291010 | 176422.03 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.477193 | 38706.14 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.534829 | 102106.70 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.926580 | 108227.81 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.743342 | 1467917.75 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.795527 | 224440.88 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.213803 | 401725.38 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.231640 | 403955.00 |
| masked_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.632467 | 213007.30 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.721681 | 58151.27 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.393934 | 68655.22 |
| masked_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 26.603657 | 3325457.12 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.112254 | 764031.75 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.426108 | 803263.50 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.808017 | 200125.27 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.591130 | 118611.41 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 8.448453 | 132007.08 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.248415 | 1906051.88 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.191798 | 523974.75 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.473382 | 559172.75 |
| reduce_mean | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.044833 | 31950.52 |
| reduce_mean | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.515447 | 8053.86 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.362417 | 5662.77 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.551151 | 8611.73 |
| reduce_mean | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.597548 | 199693.50 |
| reduce_mean | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.383889 | 47986.12 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.448246 | 56030.75 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.473754 | 59219.25 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.605400 | 25084.38 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.566761 | 8855.64 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.130464 | 17663.50 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.281201 | 20018.77 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.467743 | 183467.88 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.291269 | 36408.62 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.436978 | 54622.25 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.469859 | 58732.38 |
| rms_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.581033 | 134078.64 |
| rms_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.775637 | 27744.33 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.402004 | 21906.31 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.831481 | 28616.89 |
| rms_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.965831 | 1495728.88 |
| rms_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 2.762314 | 345289.25 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.870360 | 233795.00 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.003992 | 250499.00 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.357781 | 114965.33 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.376438 | 68381.84 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.820251 | 44066.42 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.344700 | 52260.94 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.444932 | 930616.50 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.838502 | 229812.75 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.456565 | 182070.62 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.435444 | 179430.50 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.840707 | 122511.05 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.185759 | 65402.48 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.036513 | 16195.52 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.068210 | 16690.78 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.132001 | 1266500.12 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.787820 | 973477.50 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.170452 | 271306.50 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.164994 | 270624.25 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.738481 | 89663.77 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.094610 | 48353.28 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.096192 | 17128.00 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.142512 | 17851.75 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.629526 | 703690.75 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.077865 | 384733.12 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.069442 | 133680.25 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.075120 | 134390.00 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.045026 | 125703.53 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.178969 | 65296.39 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.094110 | 17095.47 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.121150 | 17517.97 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.327776 | 1290972.00 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.834830 | 979353.75 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.239506 | 279938.25 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.262581 | 282822.62 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.346246 | 99160.09 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.436839 | 69325.61 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.122782 | 17543.47 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.155702 | 18057.84 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.850258 | 731282.25 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.066728 | 383341.00 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.135311 | 141913.88 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.125206 | 140650.75 |
| softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.106147 | 189158.55 |
| softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 2.632799 | 41137.48 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.815845 | 43997.58 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.374007 | 52718.86 |
| softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.734076 | 2341759.50 |
| softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.194933 | 524366.62 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.797813 | 599726.62 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.115472 | 639434.00 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.035465 | 172429.14 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.562823 | 40044.11 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.994274 | 93660.53 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.837285 | 106832.58 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 13.254600 | 1656825.00 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.735185 | 216898.12 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.193082 | 399135.25 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.279813 | 409976.62 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.496376 | 242130.88 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.086350 | 126349.22 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.617912 | 72154.88 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.665333 | 72895.83 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.786696 | 3223337.00 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 15.284681 | 1910585.12 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.332780 | 1166597.50 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.393961 | 1174245.12 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.808966 | 153265.09 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.802863 | 106294.73 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.519036 | 39359.94 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.549813 | 39840.83 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 13.544718 | 1693089.75 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.922857 | 740357.12 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.845466 | 480683.25 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.751063 | 468882.88 |
| take_along_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.129513 | 127023.64 |
| take_along_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 13.143433 | 205366.14 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 28.201034 | 440641.16 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 60.258370 | 941537.03 |
| take_along_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.151573 | 1393946.62 |
| take_along_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 38.382951 | 4797868.88 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 66.118886 | 8264860.75 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 136.692548 | 17086568.50 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.676577 | 88696.52 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 14.218467 | 222163.55 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 23.036638 | 359947.47 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 60.292087 | 942063.86 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.214027 | 776753.38 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 15.866866 | 1983358.25 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 47.211827 | 5901478.38 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 129.763659 | 16220457.37 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 9.667974 | 604248.38 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 4.334214 | 270888.38 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 156.053313 | 9753332.06 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 69.870915 | 4366932.19 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 6.394382 | 399648.88 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 4.610540 | 288158.75 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 79.159307 | 4947456.69 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 45.608607 | 2850537.94 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.016665 | 1041.56 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001442 | 90.12 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.016164 | 1010.25 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001622 | 101.38 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000120 | 7.50 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.014823 | 926.44 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.008643 | 540.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000210 | 13.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.014452 | 903.25 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.008593 | 537.06 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000240 | 15.00 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.015314 | 957.12 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.007080 | 442.50 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000331 | 20.69 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.015554 | 972.12 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.007091 | 443.19 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000080 | 5.00 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.014372 | 898.25 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.004887 | 305.44 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000070 | 4.38 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.014422 | 901.38 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.005018 | 313.62 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/elementwise_reduction/cos` (f64, threads=1, shape=`8388608`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`jax-cpu`, 98.207 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=1, shape=`8388608`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`jax-cpu`, 98.207 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 15.3x faster than the slowest successful cell (`julia-base`, 61.361 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 15.3x faster than the slowest successful cell (`julia-base`, 61.361 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=1, shape=`8388608`): `tenferro-direct` is 11.4x faster than the slowest successful cell (`strided-jl`, 58.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=1, shape=`8388608`): `tenferro-trace` is 11.5x faster than the slowest successful cell (`strided-jl`, 58.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 15.2x faster than the slowest successful cell (`julia-base`, 46.835 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 16.2x faster than the slowest successful cell (`julia-base`, 46.835 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 12.7x faster than the slowest successful cell (`julia-base`, 54.236 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 12.6x faster than the slowest successful cell (`julia-base`, 54.236 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 13.7x faster than the slowest successful cell (`julia-base`, 31.044 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 13.3x faster than the slowest successful cell (`julia-base`, 31.044 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `jax-cpu` is 15.6x faster than the slowest successful cell (`pytorch-cpu`, 26.908 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 23.8x faster than the slowest successful cell (`pytorch-cpu`, 26.908 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 16.8x faster than the slowest successful cell (`pytorch-cpu`, 26.908 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 17.1x faster than the slowest successful cell (`pytorch-cpu`, 26.908 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `jax-cpu` is 13.4x faster than the slowest successful cell (`pytorch-cpu`, 11.399 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `julia-base` is 12.7x faster than the slowest successful cell (`pytorch-cpu`, 11.399 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 17.3x faster than the slowest successful cell (`pytorch-cpu`, 11.399 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 17.2x faster than the slowest successful cell (`pytorch-cpu`, 11.399 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `jax-cpu` is 18.2x faster than the slowest successful cell (`pytorch-cpu`, 25.601 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 22.9x faster than the slowest successful cell (`pytorch-cpu`, 25.601 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 17.0x faster than the slowest successful cell (`pytorch-cpu`, 25.601 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 17.0x faster than the slowest successful cell (`pytorch-cpu`, 25.601 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `julia-base` is 11.8x faster than the slowest successful cell (`pytorch-cpu`, 11.250 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 16.8x faster than the slowest successful cell (`pytorch-cpu`, 11.250 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 17.0x faster than the slowest successful cell (`pytorch-cpu`, 11.250 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=1, shape=`8388608`): `tenferro-direct` is 13.5x faster than the slowest successful cell (`jax-cpu`, 96.560 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=1, shape=`8388608`): `tenferro-trace` is 13.5x faster than the slowest successful cell (`jax-cpu`, 96.560 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 17.9x faster than the slowest successful cell (`julia-base`, 59.725 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 17.0x faster than the slowest successful cell (`julia-base`, 59.725 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 21.0x faster than the slowest successful cell (`julia-base`, 6.008 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 25.8x faster than the slowest successful cell (`julia-base`, 6.008 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 23.9x faster than the slowest successful cell (`julia-base`, 6.008 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 19.5x faster than the slowest successful cell (`julia-base`, 6.680 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 19.9x faster than the slowest successful cell (`julia-base`, 6.680 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 27.3x faster than the slowest successful cell (`julia-base`, 6.680 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 24.8x faster than the slowest successful cell (`julia-base`, 6.680 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 5960.4x faster than the slowest successful cell (`julia-base`, 7.522 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `jax-cpu` is 10.8x faster than the slowest successful cell (`julia-base`, 8.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 11.0x faster than the slowest successful cell (`julia-base`, 8.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 5386.0x faster than the slowest successful cell (`julia-base`, 8.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 12.7x faster than the slowest successful cell (`jax-cpu`, 0.022 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `pytorch-cpu` is 17.3x faster than the slowest successful cell (`jax-cpu`, 17.532 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 17.8x faster than the slowest successful cell (`jax-cpu`, 17.532 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 16.4x faster than the slowest successful cell (`jax-cpu`, 17.532 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `pytorch-cpu` is 10.5x faster than the slowest successful cell (`jax-cpu`, 10.642 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 19.4x faster than the slowest successful cell (`jax-cpu`, 10.642 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 26.9x faster than the slowest successful cell (`jax-cpu`, 10.642 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`jax-cpu`, 102.926 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`jax-cpu`, 102.926 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=1, shape=`4096x256`): `jax-cpu` is 12.3x faster than the slowest successful cell (`tenferro-eager`, 17.087 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`1024x64`): `jax-cpu` is 10.6x faster than the slowest successful cell (`tenferro-eager`, 0.942 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 20.9x faster than the slowest successful cell (`tenferro-eager`, 16.220 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 91466.8x faster than the slowest successful cell (`julia-base`, 111.772 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 76669.2x faster than the slowest successful cell (`julia-base`, 110.557 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 109759.8x faster than the slowest successful cell (`julia-base`, 131.931 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 88439.0x faster than the slowest successful cell (`julia-base`, 137.257 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 138850.8x faster than the slowest successful cell (`julia-base`, 155.791 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 111545.4x faster than the slowest successful cell (`julia-base`, 153.040 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 115.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 69.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 63.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 46.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 179.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 225.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 13287.7 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 132.9x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 11239.3 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 28.1x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 219668.9 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2196.7x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 186155.0 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 465.4x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 223324.0 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2233.2x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 172961.0 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 432.4x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 119623.6 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1196.2x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 97826.3 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 244.6x faster than the bound.
