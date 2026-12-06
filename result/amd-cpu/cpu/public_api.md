# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261206_185612/run.yaml`
- Timestamp: `2026-12-06T18:56:12.172412+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261206_185612`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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

- CSV: `data/results/amd-cpu/cpu/public_api/20261206_185612/cpu_public_api_t1_20261206_185612.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261206_185612/cpu_public_api_t4_20261206_185612.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 1 | `448x448` | 3.706 ± 0.028 | - | 3.647 ± 0.026 | 4.511 ± 0.062 | 3.996 ± 0.081 | 3.725 ± 0.097 | - |
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 2.500 ± 0.035 | - | 2.441 ± 0.021 | 2.287 ± 0.061 | 3.067 ± 0.113 | 5.630 ± 3.084 | - |
| cpu/complex | `conj` | c64 | 1 | `16777216` | 124.579 ± 1.286 | - | 122.218 ± 7.281 | 125.454 ± 2.643 | 127.949 ± 0.944 | 146.261 ± 4.935 | 149.533 ± 5.773 |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 41.185 ± 0.661 | - | 40.890 ± 0.609 | 43.088 ± 2.056 | 64.763 ± 1.056 | 147.193 ± 2.052 | 62.937 ± 21.968 |
| cpu/complex | `div` | c64 | 1 | `8388608` | 109.886 ± 2.004 | - | 111.716 ± 1.958 | 95.146 ± 2.433 | 91.198 ± 1.576 | 129.221 ± 2.487 | 133.089 ± 0.665 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 43.898 ± 1.594 | - | 43.240 ± 1.059 | 31.261 ± 0.185 | 46.662 ± 0.339 | 130.126 ± 5.685 | 64.775 ± 2.667 |
| cpu/complex | `dot_general` | c64 | 1 | `640x640` | 47.311 ± 0.223 | - | 47.394 ± 0.175 | 42.543 ± 0.393 | 66.839 ± 0.215 | 47.125 ± 12.248 | - |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 23.605 ± 0.404 | - | 23.400 ± 0.047 | 29.242 ± 0.563 | 29.766 ± 0.790 | 24.318 ± 20.029 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 1 | `640x640` | 47.595 ± 0.276 | - | unsupported | 43.501 ± 0.344 | 66.927 ± 0.657 | 47.781 ± 4.603 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 23.538 ± 0.180 | - | unsupported | 29.506 ± 0.205 | 30.690 ± 0.919 | 27.230 ± 4.431 | - |
| cpu/complex | `eig` | c64 | 1 | `112x112` | 7.448 ± 0.077 | - | 7.467 ± 0.027 | 11.544 ± 0.018 | 11.947 ± 0.147 | 11.882 ± 0.105 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 10.227 ± 0.007 | - | 10.240 ± 0.066 | 14.009 ± 0.055 | 17.576 ± 0.185 | 17.617 ± 0.039 | - |
| cpu/complex | `exp` | c64 | 1 | `4194304` | 70.083 ± 0.228 | - | 69.963 ± 0.067 | 107.223 ± 0.869 | 105.392 ± 1.845 | 94.126 ± 28.747 | 83.231 ± 0.994 |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 31.055 ± 0.104 | - | 30.931 ± 0.233 | 43.129 ± 1.062 | 52.324 ± 0.430 | 86.980 ± 5.459 | 54.877 ± 5.779 |
| cpu/complex | `log` | c64 | 1 | `4194304` | 116.514 ± 0.275 | - | 116.571 ± 0.117 | 153.322 ± 1.890 | 177.502 ± 0.606 | 148.084 ± 4.796 | 160.172 ± 10.739 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 49.416 ± 1.523 | - | 49.637 ± 1.025 | 63.330 ± 1.661 | 72.757 ± 1.255 | 152.886 ± 0.629 | 64.049 ± 12.115 |
| cpu/complex | `mul` | c64 | 1 | `8388608` | 71.995 ± 1.521 | - | 70.072 ± 1.062 | 70.254 ± 0.568 | 70.398 ± 0.352 | 77.173 ± 0.577 | 78.253 ± 1.668 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 24.738 ± 0.759 | - | 24.406 ± 0.579 | 23.613 ± 0.725 | 38.418 ± 2.785 | 76.782 ± 2.204 | 35.092 ± 1.870 |
| cpu/complex | `norm_fro` | c64 | 1 | `2048x1536` | 2.366 ± 0.055 | - | 20.843 ± 0.054 | 24.129 ± 0.117 | 16.683 ± 0.328 | 4.081 ± 0.043 | - |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 0.905 ± 0.167 | - | 9.145 ± 0.116 | 11.258 ± 0.013 | 2.945 ± 0.120 | 4.241 ± 0.062 | - |
| cpu/complex | `qr` | c64 | 1 | `256x256` | 7.510 ± 0.021 | - | 7.421 ± 0.110 | 9.086 ± 0.098 | 7.618 ± 0.029 | 8.892 ± 0.252 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 4.380 ± 0.013 | - | 4.341 ± 0.245 | 5.669 ± 0.050 | 6.972 ± 0.023 | 7.280 ± 0.976 | - |
| cpu/complex | `solve` | c64 | 1 | `384x384,rhs=8` | 4.600 ± 0.029 | - | 4.648 ± 0.010 | 5.431 ± 0.044 | 5.149 ± 0.056 | 4.794 ± 0.029 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 3.239 ± 0.037 | - | 3.249 ± 0.025 | 3.590 ± 0.061 | 4.723 ± 0.394 | 4.312 ± 0.026 | - |
| cpu/complex | `svd` | c64 | 1 | `160x160` | 6.480 ± 0.017 | - | 6.476 ± 0.044 | 7.621 ± 0.028 | 5.470 ± 0.019 | 5.374 ± 0.192 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 6.450 ± 0.087 | - | 6.503 ± 0.034 | 5.870 ± 0.032 | 6.040 ± 0.084 | 6.002 ± 0.676 | - |
| cpu/complex | `tensordot` | c64 | 1 | `640x640` | 47.385 ± 0.441 | - | 47.363 ± 0.367 | 42.588 ± 0.264 | 66.597 ± 0.637 | 44.464 ± 0.066 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 23.645 ± 0.128 | - | 23.484 ± 0.203 | 29.165 ± 0.094 | 29.446 ± 0.448 | 22.377 ± 0.113 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 1 | `1024x1024` | 48.995 ± 0.202 | - | unsupported | 50.297 ± 0.295 | 60.705 ± 4.735 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 22.878 ± 0.089 | - | unsupported | 25.753 ± 2.715 | 34.789 ± 0.504 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 1 | `33554432` | 125.348 ± 4.126 | - | 123.887 ± 4.150 | 123.224 ± 1.678 | 127.977 ± 0.488 | 147.336 ± 23.006 | 155.850 ± 1.199 |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 40.656 ± 0.761 | - | 40.988 ± 0.861 | 40.849 ± 1.647 | 64.247 ± 1.716 | 140.553 ± 3.327 | 64.690 ± 0.833 |
| cpu/elementwise_reduction | `add` | f64 | 1 | `33554432` | 134.206 ± 4.275 | - | 133.234 ± 4.414 | 133.282 ± 3.012 | 136.526 ± 0.912 | 151.017 ± 15.379 | 168.578 ± 1.193 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 46.302 ± 0.846 | - | 45.242 ± 0.680 | 45.110 ± 0.496 | 72.613 ± 1.125 | 148.578 ± 4.065 | 69.435 ± 0.878 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 1 | `4194304` | 27.246 ± 0.540 | - | 57.749 ± 0.401 | 75.859 ± 3.355 | 51.108 ± 0.252 | 82.550 ± 8.607 | 85.691 ± 8.573 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 12.502 ± 0.408 | - | 25.536 ± 0.181 | 31.442 ± 1.819 | 26.018 ± 0.250 | 84.563 ± 11.026 | 40.716 ± 2.895 |
| cpu/elementwise_reduction | `clamp` | f64 | 1 | `8388608` | 10.044 ± 0.282 | - | 10.601 ± 0.239 | 34.975 ± 0.767 | 37.886 ± 0.572 | 36.625 ± 9.357 | 49.180 ± 8.614 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 6.813 ± 0.268 | - | 6.991 ± 0.090 | 12.795 ± 0.810 | 20.984 ± 0.302 | 38.693 ± 8.768 | 14.517 ± 17.214 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 1 | `33554432` | 22.177 ± 0.305 | - | 22.094 ± 0.423 | 43.476 ± 0.193 | 41.826 ± 0.526 | 23.683 ± 0.845 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 14.353 ± 0.220 | - | 14.590 ± 0.238 | 20.039 ± 0.492 | 24.095 ± 0.666 | 20.747 ± 2.492 | - |
| cpu/elementwise_reduction | `cos` | f64 | 1 | `8388608` | 28.212 ± 0.043 | - | 28.592 ± 0.038 | 56.217 ± 0.912 | 108.069 ± 0.503 | 74.352 ± 9.943 | 72.755 ± 10.030 |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 11.876 ± 0.553 | - | 11.991 ± 0.016 | 21.998 ± 0.175 | 55.601 ± 0.744 | 68.433 ± 15.095 | 29.624 ± 15.919 |
| cpu/elementwise_reduction | `div` | f64 | 1 | `33554432` | 137.829 ± 1.930 | - | 136.285 ± 1.756 | 132.683 ± 1.942 | 148.856 ± 3.830 | 153.230 ± 3.800 | 162.109 ± 2.621 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 44.923 ± 1.072 | - | 44.351 ± 0.517 | 44.567 ± 0.594 | 75.304 ± 1.575 | 150.144 ± 2.519 | 68.304 ± 11.868 |
| cpu/elementwise_reduction | `exp` | f64 | 1 | `8388608` | 20.504 ± 0.046 | - | 20.505 ± 0.060 | 44.350 ± 0.522 | 40.992 ± 0.562 | 63.288 ± 14.199 | 67.640 ± 12.683 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 8.423 ± 0.028 | - | 8.437 ± 0.039 | 16.734 ± 0.228 | 21.868 ± 1.038 | 64.225 ± 14.408 | 27.627 ± 16.912 |
| cpu/elementwise_reduction | `expm1` | f64 | 1 | `4194304` | 20.383 ± 0.069 | - | 20.650 ± 0.062 | 32.249 ± 0.522 | 27.840 ± 0.363 | 38.001 ± 8.748 | 41.050 ± 8.544 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 8.110 ± 0.240 | - | 8.100 ± 0.021 | 11.487 ± 0.151 | 14.174 ± 0.113 | 37.943 ± 10.451 | 19.302 ± 12.179 |
| cpu/elementwise_reduction | `log` | f64 | 1 | `8388608` | 25.304 ± 0.084 | - | 25.545 ± 0.096 | 50.071 ± 0.306 | 64.675 ± 0.330 | 83.245 ± 13.242 | 89.358 ± 12.952 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 10.575 ± 0.057 | - | 10.760 ± 0.066 | 18.996 ± 2.261 | 33.635 ± 0.689 | 83.386 ± 15.586 | 53.591 ± 30.061 |
| cpu/elementwise_reduction | `log1p` | f64 | 1 | `4194304` | 13.210 ± 0.019 | - | 13.325 ± 0.039 | 32.588 ± 0.486 | 37.098 ± 0.296 | 46.245 ± 8.581 | 50.033 ± 8.646 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 5.650 ± 0.021 | - | 5.659 ± 3.404 | 11.878 ± 0.324 | 19.249 ± 0.092 | 46.136 ± 9.240 | 24.466 ± 12.382 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 1 | `1024x64` | 0.315 ± 0.012 | 0.331 ± 0.010 | unsupported | unsupported | 0.491 ± 0.020 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.347 ± 0.008 | 0.386 ± 0.032 | unsupported | unsupported | 0.227 ± 0.040 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 1 | `33554432` | 138.392 ± 2.402 | - | 134.479 ± 7.598 | 132.793 ± 1.980 | 138.841 ± 0.898 | 157.724 ± 9.416 | 168.318 ± 4.049 |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 45.482 ± 1.136 | - | 44.350 ± 1.425 | 45.694 ± 1.590 | 72.608 ± 1.814 | 154.068 ± 4.790 | 69.278 ± 0.934 |
| cpu/elementwise_reduction | `minimum` | f64 | 1 | `33554432` | 139.744 ± 3.894 | - | 133.142 ± 1.881 | 133.568 ± 0.721 | 139.038 ± 1.905 | 154.844 ± 44.162 | 169.533 ± 1.200 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 44.930 ± 0.304 | - | 43.754 ± 0.280 | 45.112 ± 0.475 | 72.713 ± 0.519 | 149.802 ± 2.952 | 69.828 ± 1.345 |
| cpu/elementwise_reduction | `mul` | f64 | 1 | `33554432` | 134.723 ± 2.424 | - | 136.521 ± 4.278 | 133.378 ± 1.406 | 139.836 ± 0.981 | 151.016 ± 5.742 | 169.670 ± 1.637 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 45.119 ± 1.023 | - | 44.457 ± 0.666 | 45.014 ± 0.756 | 72.542 ± 0.718 | 150.935 ± 3.242 | 69.871 ± 1.073 |
| cpu/elementwise_reduction | `neg` | f64 | 1 | `33554432` | 122.746 ± 3.993 | - | 125.396 ± 3.362 | 123.100 ± 1.064 | 128.955 ± 1.569 | 141.197 ± 15.280 | 156.496 ± 4.513 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 41.021 ± 0.895 | - | 40.361 ± 0.511 | 40.594 ± 0.526 | 64.490 ± 4.095 | 139.102 ± 5.104 | 66.623 ± 17.493 |
| cpu/elementwise_reduction | `pow` | f64 | 1 | `4194304` | 58.361 ± 0.120 | - | 58.699 ± 0.107 | 62.871 ± 0.387 | 74.057 ± 0.064 | 125.904 ± 12.393 | 123.616 ± 8.768 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 23.595 ± 1.063 | - | 23.732 ± 0.992 | 21.918 ± 0.210 | 37.652 ± 0.423 | 126.132 ± 13.681 | 49.866 ± 14.587 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 1 | `8192x4096` | 16.203 ± 0.198 | - | 16.165 ± 0.218 | 14.022 ± 0.404 | 26.388 ± 0.063 | 14.042 ± 0.296 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 7.117 ± 0.372 | - | 7.640 ± 0.169 | 6.664 ± 0.068 | 14.344 ± 0.305 | 12.718 ± 0.204 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 1 | `2048x2048` | 1.898 ± 0.069 | - | 1.915 ± 0.125 | 24.458 ± 0.072 | 2.459 ± 0.033 | 1.415 ± 0.079 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 0.820 ± 0.019 | - | 0.890 ± 0.454 | 11.184 ± 0.240 | 1.609 ± 0.184 | 1.276 ± 0.165 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 1 | `2048x2048` | 2.504 ± 0.077 | - | 2.512 ± 0.054 | 4.069 ± 0.055 | 2.611 ± 0.453 | 1.433 ± 0.070 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 1.385 ± 0.087 | - | 1.315 ± 0.122 | 2.321 ± 0.026 | 1.521 ± 0.298 | 1.498 ± 0.133 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 1 | `8192x4096` | 15.951 ± 0.156 | - | 15.934 ± 0.235 | 13.136 ± 0.768 | 26.685 ± 1.684 | 13.603 ± 1.029 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 7.457 ± 0.118 | - | 6.828 ± 0.142 | 6.540 ± 0.133 | 14.586 ± 0.652 | 12.737 ± 0.268 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 1 | `2048x2048` | 1.853 ± 0.072 | - | 1.839 ± 0.064 | 23.283 ± 0.204 | 2.469 ± 0.020 | 1.336 ± 0.093 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 0.818 ± 0.018 | - | 0.865 ± 0.050 | 10.697 ± 4.659 | 1.612 ± 0.164 | 1.427 ± 0.092 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 1 | `4096x4096` | 10.223 ± 0.056 | - | 10.188 ± 0.076 | 16.422 ± 0.692 | 11.996 ± 0.237 | 7.104 ± 0.342 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 5.266 ± 0.407 | - | 5.239 ± 0.395 | 8.839 ± 0.040 | 7.076 ± 0.185 | 6.643 ± 0.231 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 1 | `8192x4096` | 11.340 ± 0.453 | - | 11.373 ± 0.219 | 11.450 ± 0.418 | 20.287 ± 0.406 | 11.865 ± 0.674 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 6.579 ± 0.150 | - | 6.548 ± 0.323 | 8.140 ± 7.665 | 11.319 ± 0.267 | 10.961 ± 0.151 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 1 | `2048x2048` | 1.064 ± 0.035 | - | 1.112 ± 0.215 | 2.065 ± 0.032 | 1.992 ± 0.015 | 1.032 ± 0.091 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.469 ± 0.073 | - | 0.460 ± 0.039 | 0.971 ± 0.087 | 1.181 ± 0.058 | 1.068 ± 0.150 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 1 | `2048x2048` | 1.323 ± 0.121 | - | 1.282 ± 0.139 | 0.862 ± 0.041 | 3.182 ± 0.382 | 1.172 ± 0.053 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 0.638 ± 0.031 | - | 0.760 ± 0.118 | 0.389 ± 0.065 | 1.738 ± 0.210 | 1.164 ± 0.031 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 1 | `8192x4096` | 11.040 ± 0.113 | - | 11.353 ± 0.277 | 11.369 ± 0.189 | 21.678 ± 0.640 | 12.077 ± 1.017 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 6.562 ± 0.358 | - | 6.826 ± 0.213 | 6.595 ± 0.391 | 11.593 ± 0.217 | 10.929 ± 0.254 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 1 | `2048x2048` | 1.041 ± 0.114 | - | 1.150 ± 0.142 | 2.075 ± 0.022 | 2.033 ± 0.019 | 1.037 ± 0.106 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 0.492 ± 0.035 | - | 0.457 ± 0.029 | 0.973 ± 0.064 | 1.818 ± 0.315 | 1.119 ± 0.187 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 1 | `2048x2048` | 1.430 ± 0.067 | - | 1.287 ± 0.178 | 0.901 ± 0.052 | 3.209 ± 0.410 | 1.128 ± 0.208 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 0.696 ± 0.075 | - | 0.689 ± 0.063 | 0.396 ± 0.075 | 1.798 ± 0.223 | 1.353 ± 0.142 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 1 | `2048x2048` | 1.201 ± 0.055 | 1.186 ± 0.110 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 0.430 ± 0.017 | 0.441 ± 0.029 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 1 | `8388608` | 37.131 ± 0.201 | - | 40.020 ± 2.311 | 55.000 ± 0.311 | 71.715 ± 0.470 | 70.661 ± 13.601 | 84.873 ± 6.904 |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 17.934 ± 0.046 | - | 17.940 ± 0.346 | 20.524 ± 0.589 | 37.457 ± 1.236 | 77.346 ± 13.326 | 33.923 ± 10.653 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 1 | `33554432` | 144.580 ± 1.793 | - | 144.673 ± 3.887 | 146.112 ± 3.029 | 249.773 ± 6.789 | 264.467 ± 0.541 | 265.131 ± 1.484 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 46.174 ± 0.951 | - | 45.724 ± 2.798 | 46.637 ± 0.556 | 127.807 ± 1.346 | 263.610 ± 0.836 | 109.244 ± 24.951 |
| cpu/elementwise_reduction | `select` | f64 | 1 | `33554432` | 138.939 ± 4.037 | - | 135.442 ± 3.669 | 143.981 ± 6.163 | 150.645 ± 1.434 | 155.606 ± 2.138 | - |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 47.564 ± 0.147 | - | 46.570 ± 3.995 | 52.429 ± 0.945 | 81.032 ± 2.731 | 150.306 ± 3.466 | - |
| cpu/elementwise_reduction | `sign` | f64 | 1 | `33554432` | 129.314 ± 4.454 | - | 128.670 ± 3.829 | 126.660 ± 2.037 | 128.765 ± 1.203 | 144.064 ± 24.740 | 150.791 ± 1.844 |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 40.811 ± 0.354 | - | 40.220 ± 0.322 | 41.079 ± 2.146 | 65.602 ± 1.431 | 142.076 ± 40.195 | 63.949 ± 2.500 |
| cpu/elementwise_reduction | `sin` | f64 | 1 | `8388608` | 24.407 ± 0.061 | - | 24.897 ± 0.051 | 56.690 ± 0.861 | 107.626 ± 0.373 | 67.153 ± 17.837 | 70.538 ± 9.179 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 10.247 ± 0.024 | - | 10.419 ± 0.024 | 22.239 ± 0.462 | 54.834 ± 0.368 | 76.328 ± 10.673 | 41.647 ± 12.119 |
| cpu/elementwise_reduction | `sqrt` | f64 | 1 | `33554432` | 133.469 ± 3.535 | - | 131.535 ± 4.028 | 187.801 ± 3.267 | 134.786 ± 2.110 | 214.309 ± 1.528 | 222.102 ± 2.119 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 43.247 ± 0.648 | - | 43.356 ± 0.793 | 69.830 ± 1.947 | 71.451 ± 2.599 | 215.582 ± 2.683 | 92.617 ± 1.931 |
| cpu/elementwise_reduction | `sub` | f64 | 1 | `33554432` | 133.731 ± 3.035 | - | 134.832 ± 4.736 | 133.721 ± 1.969 | 138.934 ± 0.963 | 150.329 ± 41.162 | 167.064 ± 3.343 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 45.559 ± 0.612 | - | 44.111 ± 0.519 | 45.359 ± 2.331 | 73.714 ± 2.694 | 151.089 ± 43.982 | 71.481 ± 4.317 |
| cpu/elementwise_reduction | `tanh` | f64 | 1 | `8388608` | 51.467 ± 0.017 | - | 51.949 ± 0.095 | 75.673 ± 1.007 | 39.431 ± 0.582 | 79.441 ± 14.387 | 87.741 ± 12.605 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 20.463 ± 0.051 | - | 20.602 ± 0.281 | 28.619 ± 0.369 | 21.041 ± 0.235 | 87.940 ± 13.411 | 34.617 ± 16.658 |
| cpu/elementwise_reduction | `where_select` | f64 | 1 | `33554432` | 137.782 ± 3.987 | 135.121 ± 4.743 | unsupported | 141.638 ± 1.973 | 152.676 ± 2.305 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 47.858 ± 0.880 | 46.114 ± 0.251 | unsupported | 52.658 ± 0.973 | 81.660 ± 1.758 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 1 | `1048576+1048576` | 0.815 ± 0.047 | - | 0.833 ± 0.036 | 0.863 ± 0.114 | 1.007 ± 0.387 | 7.799 ± 3.876 | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 0.336 ± 0.042 | - | 0.395 ± 0.071 | 0.346 ± 0.026 | 0.864 ± 0.095 | 7.680 ± 4.110 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 1 | `4194304 -> 2097152` | 0.878 ± 0.354 | - | 0.891 ± 0.266 | 0.914 ± 0.065 | 1.051 ± 0.447 | 7.774 ± 4.082 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 0.487 ± 0.238 | - | 0.434 ± 0.152 | 0.326 ± 0.031 | 0.596 ± 0.326 | 7.858 ± 3.977 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 1 | `2097152` | 1.177 ± 0.095 | - | unsupported | 1.489 ± 0.049 | 1.445 ± 0.225 | 8.371 ± 3.528 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 0.560 ± 0.068 | - | unsupported | 0.654 ± 0.140 | 0.941 ± 0.149 | 4.800 ± 8.671 | - |
| cpu/indexing_layout | `gather` | f64 | 1 | `262144` | 0.389 ± 0.021 | - | 0.485 ± 0.023 | 0.692 ± 0.028 | 0.420 ± 0.021 | 1.221 ± 0.108 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.336 ± 0.082 | - | 0.397 ± 0.024 | 0.346 ± 0.012 | 0.348 ± 0.028 | 1.274 ± 0.132 | - |
| cpu/indexing_layout | `pad` | f64 | 1 | `2097152` | 0.849 ± 0.152 | - | 0.867 ± 0.195 | 1.182 ± 0.271 | 0.998 ± 0.098 | - | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 0.483 ± 0.101 | - | 0.359 ± 0.074 | 0.572 ± 0.043 | 1.039 ± 0.043 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 1 | `2097152` | 0.786 ± 0.034 | - | 0.941 ± 0.120 | 0.838 ± 0.230 | 0.862 ± 0.107 | 1.552 ± 11.363 | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 0.370 ± 0.120 | - | 0.379 ± 0.090 | 0.376 ± 0.122 | 0.477 ± 0.056 | 8.307 ± 8.668 | - |
| cpu/indexing_layout | `scatter` | f64 | 1 | `262144` | 0.800 ± 0.011 | - | 0.906 ± 0.018 | 0.454 ± 0.031 | 0.449 ± 0.014 | 0.637 ± 0.902 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 1.184 ± 0.012 | - | 1.329 ± 0.025 | 0.631 ± 0.009 | 0.500 ± 0.016 | 1.311 ± 0.114 | - |
| cpu/indexing_layout | `slice` | f64 | 1 | `4194304 -> 2096128` | 1.677 ± 0.074 | - | 0.002 ± 0.000 | 1.820 ± 0.146 | 1.410 ± 0.062 | 9.147 ± 16.468 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 0.738 ± 0.261 | - | 0.003 ± 0.000 | 0.882 ± 0.209 | 0.987 ± 0.148 | 9.242 ± 4.809 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x2x2` | 0.075 ± 0.000 | - | 0.077 ± 0.001 | 0.075 ± 0.000 | 0.098 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x4x4` | 0.134 ± 0.001 | - | 0.137 ± 0.002 | 0.120 ± 0.001 | 0.149 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x8x8` | 0.255 ± 0.009 | - | 0.260 ± 0.010 | 0.280 ± 0.011 | 0.319 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x128x128` | 0.050 ± 0.000 | - | 0.053 ± 0.000 | 0.145 ± 0.002 | 0.118 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | 0.035 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | 0.005 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | 0.006 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | 0.043 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x128x128` | 0.406 ± 0.011 | - | 0.385 ± 0.009 | 1.157 ± 0.013 | 0.674 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x32x32` | 0.018 ± 0.000 | - | 0.021 ± 0.000 | 0.038 ± 0.001 | 0.067 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.007 ± 0.000 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.076 ± 0.000 | - | 0.116 ± 0.005 | 0.085 ± 0.001 | 0.098 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.134 ± 0.002 | - | 0.186 ± 0.003 | 0.123 ± 0.002 | 0.185 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.260 ± 0.023 | - | 0.371 ± 0.012 | 0.344 ± 0.013 | 0.350 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.061 ± 0.004 | - | 0.097 ± 0.002 | 0.183 ± 0.003 | 0.133 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.001 | 0.009 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.004 ± 0.000 | - | 0.009 ± 0.001 | 0.016 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.010 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.010 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.001 | 0.009 ± 0.001 | 0.017 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.009 ± 0.000 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.010 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.003 ± 0.000 | - | 0.007 ± 0.001 | 0.011 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.239 ± 0.020 | - | 0.246 ± 0.016 | 1.372 ± 0.030 | 1.172 ± 0.209 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.019 ± 0.000 | - | 0.037 ± 0.003 | 0.058 ± 0.001 | 0.048 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.007 ± 0.001 | 0.010 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x2x2` | 0.529 ± 0.021 | - | 0.531 ± 0.009 | 0.707 ± 0.018 | 0.853 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x4x4` | 2.130 ± 0.010 | - | 2.131 ± 0.021 | 2.124 ± 0.004 | 2.678 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x8x8` | 6.648 ± 0.032 | - | 6.626 ± 0.022 | 6.484 ± 0.012 | 8.858 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x128x128` | 2.402 ± 0.022 | - | 2.418 ± 0.014 | 3.236 ± 0.026 | 2.636 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.002 | 0.010 ± 0.001 | 0.026 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x32x32` | 0.103 ± 0.005 | - | 0.106 ± 0.005 | 0.124 ± 0.013 | 0.195 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | 0.026 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.017 ± 0.002 | 0.038 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.004 | 0.029 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x8x8` | 0.021 ± 0.001 | - | 0.023 ± 0.000 | 0.029 ± 0.019 | 0.070 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.001 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x4x4` | 0.010 ± 0.014 | - | 0.012 ± 0.000 | 0.018 ± 0.001 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x8x8` | 0.028 ± 0.000 | - | 0.029 ± 0.000 | 0.035 ± 0.001 | 0.084 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x128x128` | 19.306 ± 0.043 | - | 19.309 ± 0.078 | 25.648 ± 0.138 | 20.477 ± 0.121 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.001 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x32x32` | 0.822 ± 0.012 | - | 0.825 ± 0.015 | 0.875 ± 0.006 | 0.972 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x4x4` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.027 ± 0.001 | 0.046 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x8x8` | 0.054 ± 0.000 | - | 0.055 ± 0.000 | 0.060 ± 0.003 | 0.113 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.547 ± 0.008 | - | 0.872 ± 0.007 | 1.120 ± 0.021 | 0.893 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 0.852 ± 0.007 | - | 0.854 ± 0.690 | 2.188 ± 0.020 | 2.203 ± 0.273 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 2.464 ± 0.050 | - | 2.468 ± 0.022 | 10.268 ± 0.406 | 5.779 ± 0.123 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 2.430 ± 0.034 | - | 2.410 ± 0.029 | 9.520 ± 8.494 | 3.416 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.001 | 0.023 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.103 ± 0.001 | - | 0.156 ± 0.006 | 0.180 ± 0.010 | 0.200 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.008 ± 0.007 | - | 0.010 ± 0.000 | 0.018 ± 0.003 | 0.025 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.016 ± 0.001 | 0.015 ± 0.002 | 0.038 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.001 | 0.017 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.015 ± 0.006 | - | 0.015 ± 0.000 | 0.024 ± 0.001 | 0.034 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.022 ± 0.000 | - | 0.033 ± 0.003 | 0.028 ± 0.001 | 0.087 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.018 ± 0.001 | 0.026 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.011 ± 0.000 | - | 0.018 ± 0.001 | 0.028 ± 0.001 | 0.044 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.028 ± 0.001 | - | 0.042 ± 0.003 | 0.034 ± 0.002 | 0.083 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 8.186 ± 0.117 | - | 8.158 ± 0.165 | 79.182 ± 13.247 | 27.493 ± 5.040 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | 0.013 ± 0.001 | 0.022 ± 0.005 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.352 ± 0.015 | - | 0.353 ± 1.279 | 4.144 ± 2.905 | 1.996 ± 1.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.019 ± 0.000 | - | 0.030 ± 0.003 | 0.027 ± 0.023 | 0.055 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.054 ± 0.000 | - | 0.079 ± 0.005 | 0.061 ± 0.009 | 0.114 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x2x2` | 0.486 ± 0.021 | - | 0.492 ± 0.021 | 0.519 ± 0.014 | 0.479 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x4x4` | 1.933 ± 0.007 | - | 1.923 ± 0.003 | 1.916 ± 0.009 | 1.924 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x8x8` | 6.402 ± 0.091 | - | 6.387 ± 0.020 | 5.649 ± 0.012 | 6.447 ± 0.100 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x128x128` | 1.749 ± 0.020 | - | 1.667 ± 0.010 | 1.335 ± 0.016 | 1.466 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x32x32` | 0.084 ± 0.001 | - | 0.087 ± 0.005 | 0.089 ± 0.002 | 0.132 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | 0.033 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.001 | 0.014 ± 0.000 | 0.029 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x8x8` | 0.020 ± 0.000 | - | 0.022 ± 0.000 | 0.026 ± 0.001 | 0.049 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.001 | 0.010 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x8x8` | 0.026 ± 0.000 | - | 0.028 ± 0.000 | 0.031 ± 0.000 | 0.049 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x128x128` | 13.682 ± 0.047 | - | 13.910 ± 0.023 | 10.540 ± 0.110 | 11.194 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x2x2` | 0.006 ± 0.006 | - | 0.007 ± 0.000 | 0.012 ± 0.003 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x32x32` | 0.668 ± 0.014 | - | 0.677 ± 0.010 | 0.629 ± 0.012 | 0.740 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x4x4` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | 0.023 ± 0.000 | 0.036 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x8x8` | 0.051 ± 0.001 | - | 0.053 ± 0.000 | 0.053 ± 0.002 | 0.122 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.484 ± 0.010 | - | 0.774 ± 0.015 | 0.788 ± 0.077 | 0.461 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 1.939 ± 0.004 | - | 1.951 ± 0.038 | 1.889 ± 0.003 | 1.843 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 2.311 ± 0.016 | - | 2.298 ± 0.303 | 8.381 ± 0.015 | 3.662 ± 0.069 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 1.760 ± 0.053 | - | 1.739 ± 0.275 | 1.227 ± 0.054 | 1.763 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.001 | 0.011 ± 0.002 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.086 ± 0.002 | - | 0.129 ± 0.002 | 0.137 ± 0.005 | 0.149 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.005 ± 0.006 | - | 0.009 ± 0.001 | 0.010 ± 0.001 | 0.028 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.018 ± 0.003 | 0.014 ± 0.001 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.008 ± 0.003 | 0.014 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.014 ± 0.006 | - | 0.014 ± 0.000 | 0.014 ± 0.001 | 0.034 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.021 ± 0.000 | - | 0.032 ± 0.003 | 0.025 ± 0.001 | 0.048 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.001 | 0.014 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.017 ± 0.001 | 0.017 ± 0.001 | 0.029 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.027 ± 0.000 | - | 0.040 ± 0.004 | 0.031 ± 0.005 | 0.049 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 5.288 ± 0.030 | - | 5.585 ± 0.009 | 35.391 ± 7.532 | 14.988 ± 1.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.017 ± 0.002 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.274 ± 0.013 | - | 0.278 ± 0.021 | 0.929 ± 0.004 | 0.461 ± 0.062 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.017 ± 0.000 | - | 0.027 ± 0.001 | 0.023 ± 0.001 | 0.036 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.052 ± 0.000 | - | 0.075 ± 0.003 | 0.052 ± 0.001 | 0.114 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x2x2` | 0.346 ± 0.008 | - | 0.347 ± 0.008 | 0.240 ± 0.035 | 0.446 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x4x4` | 1.564 ± 0.010 | - | 1.565 ± 0.009 | 0.962 ± 0.015 | 1.922 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x8x8` | 4.929 ± 0.030 | - | 4.930 ± 0.021 | 2.889 ± 0.005 | 6.960 ± 3.139 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x128x128` | 0.911 ± 0.007 | - | 0.914 ± 0.003 | 0.546 ± 0.012 | 1.431 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.011 ± 0.002 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x32x32` | 0.062 ± 0.001 | - | 0.064 ± 0.001 | 0.040 ± 0.001 | 0.128 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.011 ± 0.001 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.001 | 0.013 ± 0.019 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | 0.019 ± 0.001 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | 0.023 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x8x8` | 0.020 ± 0.000 | - | 0.022 ± 0.000 | 0.021 ± 0.001 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x128x128` | 7.217 ± 0.041 | - | 7.259 ± 0.049 | 4.280 ± 0.010 | 11.021 ± 0.067 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x32x32` | 0.499 ± 0.023 | - | 0.499 ± 0.009 | 0.244 ± 0.015 | 0.739 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.017 ± 0.001 | 0.032 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x8x8` | 0.039 ± 0.000 | - | 0.041 ± 0.002 | 0.033 ± 0.001 | 0.089 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.349 ± 0.024 | - | 0.592 ± 0.019 | 0.407 ± 0.023 | 0.448 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 1.554 ± 0.015 | - | 1.573 ± 0.253 | 1.305 ± 0.039 | 1.286 ± 0.074 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 1.714 ± 0.009 | - | 1.723 ± 0.017 | 3.998 ± 0.385 | 3.680 ± 0.082 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 0.910 ± 0.011 | - | 1.177 ± 0.109 | 2.134 ± 2.869 | 1.788 ± 0.083 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.004 ± 0.003 | - | 0.006 ± 0.000 | 0.015 ± 0.003 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.063 ± 0.001 | - | 0.085 ± 0.003 | 0.056 ± 0.003 | 0.145 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.017 ± 0.001 | 0.021 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.019 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.001 | 0.016 ± 0.001 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.011 ± 0.005 | - | 0.012 ± 0.000 | 0.019 ± 0.001 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.016 ± 0.000 | - | 0.024 ± 0.001 | 0.027 ± 0.001 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.008 ± 0.001 | 0.010 ± 0.003 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.014 ± 0.005 | - | 0.014 ± 0.000 | 0.021 ± 0.005 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.021 ± 0.000 | - | 0.030 ± 0.003 | 0.031 ± 0.001 | 0.040 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 2.495 ± 0.010 | - | 2.500 ± 0.020 | 21.995 ± 4.620 | 15.002 ± 3.989 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.019 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.178 ± 0.002 | - | 0.181 ± 0.005 | 0.334 ± 0.082 | 0.445 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.014 ± 0.005 | - | 0.022 ± 0.001 | 0.024 ± 0.003 | 0.037 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.040 ± 0.000 | - | 0.056 ± 0.003 | 0.045 ± 0.007 | 0.102 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x2x2` | 0.137 ± 0.017 | - | 0.139 ± 0.002 | 0.192 ± 0.016 | 0.122 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x4x4` | 0.276 ± 0.014 | - | 0.280 ± 0.009 | 0.256 ± 0.003 | 0.209 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x8x8` | 0.729 ± 0.012 | - | 0.734 ± 0.020 | 0.546 ± 0.018 | 0.584 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x128x128` | 0.129 ± 0.000 | - | 0.132 ± 0.001 | 0.174 ± 0.013 | 0.203 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x32x32` | 0.011 ± 0.001 | - | 0.012 ± 0.000 | 0.025 ± 0.001 | 0.056 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.001 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x64x24` | 0.012 ± 0.001 | - | 0.014 ± 0.000 | 0.029 ± 0.001 | 0.081 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.000 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.016 ± 0.004 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.017 ± 0.001 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.001 | 0.046 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.016 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.016 ± 0.000 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.037 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x128x128` | 1.018 ± 0.032 | - | 0.994 ± 0.021 | 1.294 ± 0.014 | 1.324 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.016 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x32x32` | 0.064 ± 0.000 | - | 0.065 ± 0.000 | 0.087 ± 0.002 | 0.125 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.001 | 0.043 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.020 ± 0.001 | 0.043 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.139 ± 0.001 | - | 0.254 ± 0.010 | 0.172 ± 0.004 | 0.131 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.282 ± 0.013 | - | 0.480 ± 0.011 | 0.232 ± 0.028 | 0.214 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.338 ± 0.013 | - | 0.335 ± 0.014 | 0.376 ± 0.018 | 0.633 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.207 ± 0.007 | - | 0.212 ± 1.231 | 0.225 ± 0.017 | 0.209 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.023 ± 0.006 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.011 ± 0.000 | - | 0.020 ± 0.001 | 0.037 ± 0.001 | 0.053 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.006 ± 0.001 | - | 0.008 ± 0.000 | 0.023 ± 0.003 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.013 ± 0.000 | - | 0.023 ± 0.003 | 0.041 ± 0.001 | 0.060 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.022 ± 0.001 | 0.025 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.025 ± 0.005 | 0.020 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.027 ± 0.004 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.028 ± 0.003 | 0.021 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.026 ± 0.000 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.025 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.027 ± 0.000 | 0.021 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.494 ± 0.017 | - | 0.515 ± 0.030 | 0.690 ± 0.031 | 0.993 ± 0.064 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.027 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.064 ± 0.011 | - | 0.111 ± 0.004 | 0.077 ± 0.008 | 0.167 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.027 ± 0.001 | 0.019 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.009 ± 0.000 | - | 0.016 ± 0.017 | 0.030 ± 0.002 | 0.031 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x2x2` | 0.230 ± 0.009 | - | 0.233 ± 0.026 | 0.222 ± 0.013 | 0.324 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x4x4` | 0.684 ± 0.010 | - | 0.692 ± 0.010 | 0.531 ± 0.012 | 0.904 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x8x8` | 2.204 ± 0.021 | - | 2.188 ± 0.018 | 1.362 ± 0.022 | 2.354 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x128x128` | 0.463 ± 0.011 | - | 0.475 ± 0.051 | 0.568 ± 0.027 | 0.673 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x32x32` | 0.029 ± 0.001 | - | 0.031 ± 0.000 | 0.027 ± 0.001 | 0.095 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x64x24` | 0.026 ± 0.000 | - | 0.028 ± 0.016 | 0.029 ± 0.001 | 0.063 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.020 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x8x8` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.000 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x128x128` | 3.676 ± 0.041 | - | 3.677 ± 0.043 | 4.445 ± 0.017 | 4.759 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x32x32` | 0.218 ± 0.001 | - | 0.223 ± 0.012 | 0.175 ± 0.006 | 0.245 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x8x8` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | 0.016 ± 0.000 | 0.037 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.227 ± 0.002 | - | 0.376 ± 0.009 | 0.324 ± 0.009 | 0.339 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.685 ± 0.011 | - | 1.008 ± 0.003 | 0.761 ± 0.017 | 0.886 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.867 ± 0.008 | - | 0.876 ± 0.009 | 2.018 ± 0.011 | 1.366 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.474 ± 0.011 | - | 0.749 ± 0.015 | 0.517 ± 0.018 | 0.943 ± 0.088 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.030 ± 0.000 | - | 0.050 ± 0.004 | 0.044 ± 0.001 | 0.069 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.001 | 0.011 ± 0.000 | 0.022 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.027 ± 0.001 | - | 0.047 ± 0.003 | 0.048 ± 0.002 | 0.055 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.001 | 0.021 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.001 | 0.010 ± 0.000 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.001 | 0.012 ± 0.001 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.009 ± 0.000 | - | 0.015 ± 0.000 | 0.016 ± 0.001 | 0.028 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.000 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.000 | 0.030 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.011 ± 0.000 | - | 0.018 ± 0.000 | 0.018 ± 0.000 | 0.030 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 1.802 ± 0.013 | - | 1.810 ± 0.026 | 3.848 ± 0.382 | 8.995 ± 1.996 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.005 ± 0.002 | - | 0.009 ± 0.001 | 0.012 ± 0.000 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.119 ± 0.005 | - | 0.120 ± 0.003 | 0.291 ± 0.010 | 0.212 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.008 ± 0.000 | - | 0.014 ± 0.000 | 0.015 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.019 ± 0.000 | - | 0.031 ± 0.003 | 0.026 ± 0.000 | 0.038 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.187 ± 0.007 | - | 0.141 ± 0.007 | 0.099 ± 0.002 | 0.262 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.318 ± 0.020 | - | 0.267 ± 0.011 | 0.140 ± 0.002 | 0.383 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.832 ± 0.003 | - | 0.754 ± 0.004 | 0.405 ± 0.013 | 0.789 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x128x128,rhs=1` | 0.094 ± 0.001 | - | 0.129 ± 0.038 | 0.146 ± 0.002 | 0.181 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x32x32,rhs=1` | 0.008 ± 0.000 | - | 0.013 ± 0.003 | 0.030 ± 0.002 | 0.051 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.010 | 0.017 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.001 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.009 ± 0.002 | 0.020 ± 0.003 | 0.025 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.001 | 0.018 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.017 ± 0.001 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.019 ± 0.000 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x128x128,rhs=1` | 0.727 ± 0.018 | - | 0.764 ± 0.004 | 1.031 ± 0.035 | 1.043 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.017 ± 0.001 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x32x32,rhs=1` | 0.049 ± 0.001 | - | 0.073 ± 0.020 | 0.081 ± 0.003 | 0.121 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.018 ± 0.001 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x8x8,rhs=1` | 0.008 ± 0.000 | - | 0.013 ± 0.001 | 0.021 ± 0.000 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.185 ± 0.025 | - | 0.258 ± 0.020 | 0.130 ± 0.002 | 0.265 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.314 ± 0.010 | - | 0.431 ± 0.013 | 0.171 ± 0.003 | 0.383 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.383 ± 0.019 | - | 0.379 ± 0.013 | 0.386 ± 0.016 | 0.837 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.144 ± 0.010 | - | 0.173 ± 0.075 | 0.202 ± 0.015 | 0.189 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.027 ± 0.003 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.009 ± 0.000 | - | 0.026 ± 0.005 | 0.043 ± 0.004 | 0.039 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.013 ± 0.000 | 0.026 ± 0.004 | 0.015 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.026 ± 0.004 | 0.021 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.013 ± 0.002 | 0.026 ± 0.005 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.013 ± 0.002 | 0.026 ± 0.004 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.005 ± 0.007 | - | 0.016 ± 0.001 | 0.028 ± 0.004 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.013 ± 0.000 | 0.025 ± 0.001 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.014 ± 0.000 | 0.028 ± 0.004 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.016 ± 0.001 | 0.029 ± 0.004 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.353 ± 0.016 | - | 0.459 ± 0.332 | 0.567 ± 0.021 | 0.738 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.014 ± 0.004 | 0.029 ± 0.005 | 0.018 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.051 ± 0.000 | - | 0.090 ± 0.036 | 0.072 ± 0.003 | 0.164 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.005 ± 0.000 | - | 0.015 ± 0.001 | 0.029 ± 0.005 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.009 ± 0.000 | - | 0.022 ± 0.002 | 0.033 ± 0.006 | 0.031 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x2x2` | 1.156 ± 0.006 | - | 1.158 ± 0.020 | 1.537 ± 0.011 | 1.958 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x4x4` | 3.530 ± 0.041 | - | 3.525 ± 0.012 | 5.078 ± 0.026 | 5.037 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x8x8` | 10.980 ± 0.091 | - | 10.963 ± 0.041 | 15.908 ± 0.030 | 14.587 ± 0.086 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x128x128` | 4.183 ± 0.045 | - | 4.205 ± 0.032 | 5.584 ± 0.019 | 4.213 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.015 ± 0.000 | 0.037 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x32x32` | 0.183 ± 0.025 | - | 0.181 ± 0.002 | 0.237 ± 0.023 | 0.278 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.028 ± 0.024 | 0.035 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x64x24` | 0.153 ± 0.027 | - | 0.155 ± 0.001 | 0.207 ± 0.008 | 0.255 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x8x8` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.032 ± 0.001 | 0.045 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.018 ± 0.004 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.029 ± 0.001 | 0.051 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x8x8` | 0.034 ± 0.000 | - | 0.035 ± 0.000 | 0.062 ± 0.002 | 0.074 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.019 ± 0.001 | 0.032 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x4x4` | 0.016 ± 0.013 | - | 0.018 ± 0.000 | 0.035 ± 0.011 | 0.060 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x8x8` | 0.044 ± 0.000 | - | 0.046 ± 0.000 | 0.079 ± 0.001 | 0.087 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x128x128` | 33.568 ± 0.188 | - | 33.511 ± 0.084 | 44.062 ± 0.198 | 32.875 ± 0.081 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x2x2` | 0.012 ± 0.001 | - | 0.013 ± 0.000 | 0.025 ± 0.001 | 0.042 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x32x32` | 1.390 ± 0.018 | - | 1.392 ± 0.014 | 1.643 ± 0.020 | 1.590 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x4x4` | 0.030 ± 0.000 | - | 0.032 ± 0.001 | 0.056 ± 0.002 | 0.081 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x8x8` | 0.086 ± 0.005 | - | 0.088 ± 0.002 | 0.141 ± 0.008 | 0.163 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 1.149 ± 0.008 | - | 1.183 ± 0.738 | 1.474 ± 0.014 | 1.979 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 1.402 ± 0.010 | - | 1.416 ± 0.014 | 5.030 ± 0.035 | 2.728 ± 0.066 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 4.225 ± 0.005 | - | 4.229 ± 0.016 | 18.531 ± 0.059 | 7.585 ± 0.343 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 4.207 ± 0.101 | - | 4.228 ± 0.029 | 4.679 ± 0.012 | 4.916 ± 0.065 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.018 ± 0.005 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.182 ± 0.004 | - | 0.269 ± 0.016 | 0.329 ± 0.016 | 0.261 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.007 ± 0.000 | - | 0.013 ± 0.001 | 0.019 ± 0.001 | 0.034 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.152 ± 0.009 | - | 0.230 ± 0.004 | 0.287 ± 0.012 | 0.218 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.014 ± 0.000 | - | 0.023 ± 0.003 | 0.031 ± 0.005 | 0.058 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.007 ± 0.000 | - | 0.013 ± 0.001 | 0.025 ± 0.004 | 0.033 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.014 ± 0.000 | - | 0.022 ± 0.001 | 0.028 ± 0.007 | 0.042 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.035 ± 0.000 | - | 0.054 ± 0.003 | 0.062 ± 0.002 | 0.072 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.008 ± 0.000 | - | 0.014 ± 0.000 | 0.027 ± 0.004 | 0.036 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.017 ± 0.014 | - | 0.027 ± 0.004 | 0.033 ± 0.001 | 0.047 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.045 ± 0.000 | - | 0.070 ± 0.003 | 0.077 ± 0.001 | 0.087 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 15.834 ± 0.058 | - | 15.671 ± 0.063 | 36.558 ± 0.223 | 99.973 ± 110.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.013 ± 0.009 | - | 0.022 ± 0.001 | 0.036 ± 0.003 | 0.044 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 0.599 ± 0.017 | - | 0.599 ± 0.426 | 2.330 ± 0.015 | 0.790 ± 0.139 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.031 ± 0.000 | - | 0.048 ± 0.003 | 0.054 ± 0.001 | 0.067 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.088 ± 0.000 | - | 0.131 ± 0.002 | 0.139 ± 0.003 | 0.163 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x2x2` | 0.938 ± 0.002 | - | 0.940 ± 0.002 | 1.082 ± 0.005 | 1.291 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x4x4` | 3.203 ± 0.021 | - | 3.278 ± 0.707 | 4.316 ± 0.005 | 4.002 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x8x8` | 10.696 ± 0.046 | - | 10.654 ± 0.070 | 13.844 ± 0.098 | 12.167 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x128x128` | 2.245 ± 0.020 | - | 2.242 ± 0.012 | 2.460 ± 0.028 | 2.373 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.001 | 0.027 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x32x32` | 0.133 ± 0.002 | - | 0.134 ± 0.004 | 0.250 ± 0.041 | 0.182 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x64x24` | 0.096 ± 0.016 | - | 0.097 ± 0.002 | 0.135 ± 0.006 | 0.162 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.001 | 0.028 ± 0.001 | 0.048 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.016 ± 0.001 | 0.028 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.028 ± 0.001 | 0.039 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x8x8` | 0.032 ± 0.000 | - | 0.034 ± 0.001 | 0.051 ± 0.001 | 0.061 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x2x2` | 0.006 ± 0.001 | - | 0.008 ± 0.000 | 0.017 ± 0.000 | 0.028 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x4x4` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | 0.031 ± 0.001 | 0.042 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x8x8` | 0.042 ± 0.000 | - | 0.045 ± 0.005 | 0.065 ± 0.004 | 0.075 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x128x128` | 17.873 ± 0.123 | - | 17.825 ± 0.094 | 19.307 ± 0.060 | 18.495 ± 0.136 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x2x2` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.021 ± 0.000 | 0.035 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x32x32` | 1.229 ± 0.205 | - | 1.042 ± 0.015 | 1.763 ± 0.071 | 1.131 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x4x4` | 0.028 ± 0.000 | - | 0.030 ± 0.003 | 0.047 ± 0.001 | 0.057 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x8x8` | 0.084 ± 0.001 | - | 0.085 ± 0.002 | 0.117 ± 0.004 | 0.143 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.941 ± 0.016 | - | 1.122 ± 0.626 | 1.005 ± 0.030 | 1.290 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 3.195 ± 0.018 | - | 3.193 ± 0.010 | 4.258 ± 0.042 | 2.104 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 3.914 ± 0.017 | - | 3.928 ± 0.018 | 16.679 ± 0.092 | 6.245 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 2.261 ± 0.021 | - | 2.262 ± 0.014 | 2.785 ± 0.034 | 3.070 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.018 ± 0.006 | 0.031 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.137 ± 0.005 | - | 0.200 ± 0.011 | 0.254 ± 0.011 | 0.209 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.018 ± 0.001 | 0.030 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.097 ± 0.006 | - | 0.149 ± 0.008 | 0.196 ± 0.006 | 0.167 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.014 ± 0.000 | - | 0.022 ± 0.001 | 0.027 ± 0.002 | 0.040 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.022 ± 0.002 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.013 ± 0.007 | - | 0.021 ± 0.003 | 0.027 ± 0.004 | 0.038 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.033 ± 0.000 | - | 0.049 ± 0.003 | 0.052 ± 0.008 | 0.065 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.007 ± 0.000 | - | 0.013 ± 0.000 | 0.024 ± 0.003 | 0.037 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.016 ± 0.001 | - | 0.026 ± 0.003 | 0.030 ± 0.001 | 0.042 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.043 ± 0.007 | - | 0.064 ± 0.002 | 0.065 ± 0.003 | 0.075 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 8.109 ± 0.180 | - | 8.179 ± 0.121 | 21.692 ± 0.085 | 25.467 ± 4.110 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.010 ± 0.000 | - | 0.019 ± 0.001 | 0.029 ± 0.003 | 0.036 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 0.415 ± 0.016 | - | 0.434 ± 0.019 | 1.752 ± 0.042 | 0.576 ± 0.119 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.028 ± 0.000 | - | 0.045 ± 0.004 | 0.047 ± 0.003 | 0.057 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.084 ± 0.000 | - | 0.124 ± 0.003 | 0.117 ± 0.003 | 0.157 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x2x2` | 0.584 ± 0.038 | - | unsupported | 0.349 ± 0.015 | 0.748 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x4x4` | 1.984 ± 0.027 | - | unsupported | 1.939 ± 0.031 | 2.690 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x8x8` | 5.452 ± 0.073 | - | unsupported | 5.302 ± 0.068 | 6.822 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x128x128` | 1.194 ± 0.005 | - | unsupported | 1.147 ± 0.010 | 1.090 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x32x32` | 0.059 ± 0.001 | - | unsupported | 0.065 ± 0.004 | 0.076 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | 0.012 ± 0.001 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x64x24` | 0.047 ± 0.001 | - | unsupported | 0.054 ± 0.002 | 0.068 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | 0.016 ± 0.001 | 0.022 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | 0.011 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | 0.016 ± 0.000 | 0.026 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x8x8` | 0.017 ± 0.000 | - | unsupported | 0.027 ± 0.001 | 0.036 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | 0.011 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | 0.018 ± 0.000 | 0.026 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x8x8` | 0.023 ± 0.000 | - | unsupported | 0.032 ± 0.000 | 0.043 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x128x128` | 9.544 ± 0.069 | - | unsupported | 8.952 ± 0.021 | 8.501 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | unsupported | 0.012 ± 0.001 | 0.021 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x32x32` | 0.458 ± 0.009 | - | unsupported | 0.425 ± 0.015 | 0.479 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x4x4` | 0.016 ± 0.000 | - | unsupported | 0.025 ± 0.000 | 0.038 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x8x8` | 0.043 ± 0.000 | - | unsupported | 0.052 ± 0.001 | 0.071 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.569 ± 0.021 | - | unsupported | 0.574 ± 0.015 | 0.777 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 1.971 ± 0.029 | - | unsupported | 1.922 ± 0.004 | 1.400 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 1.953 ± 0.003 | - | unsupported | 7.623 ± 0.010 | 3.539 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 1.433 ± 0.266 | - | unsupported | 1.452 ± 0.008 | 1.418 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.005 ± 0.001 | - | unsupported | 0.013 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.079 ± 0.003 | - | unsupported | 0.088 ± 0.007 | 0.089 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | 0.017 ± 0.004 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.070 ± 0.004 | - | unsupported | 0.079 ± 0.005 | 0.096 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | unsupported | 0.016 ± 0.001 | 0.025 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | unsupported | 0.016 ± 0.006 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | unsupported | 0.023 ± 0.001 | 0.025 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.018 ± 0.000 | - | unsupported | 0.026 ± 0.001 | 0.036 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | 0.015 ± 0.002 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | unsupported | 0.025 ± 0.004 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.024 ± 0.000 | - | unsupported | 0.032 ± 0.002 | 0.043 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 3.239 ± 0.018 | - | unsupported | 11.284 ± 0.562 | 11.991 ± 5.691 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | unsupported | 0.018 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.169 ± 0.004 | - | unsupported | 0.421 ± 0.012 | 0.316 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.017 ± 0.000 | - | unsupported | 0.024 ± 0.002 | 0.037 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.044 ± 0.000 | - | unsupported | 0.052 ± 0.000 | 0.068 ± 0.003 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x16x16,rhs=1` | 1.487 ± 0.009 | - | unsupported | 0.964 ± 0.058 | 3.556 ± 0.091 | 2.560 ± 0.030 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x2x2,rhs=1` | 0.108 ± 0.001 | - | unsupported | 0.060 ± 0.003 | 0.108 ± 0.029 | 0.128 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x4x4,rhs=1` | 0.201 ± 0.002 | - | unsupported | 0.083 ± 0.001 | 0.180 ± 0.004 | 0.216 ± 0.016 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x8x8,rhs=1` | 0.511 ± 0.008 | - | unsupported | 0.242 ± 0.015 | 0.509 ± 0.029 | 0.717 ± 0.012 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.689 ± 0.008 | - | unsupported | 0.492 ± 0.016 | 1.099 ± 0.016 | 2.599 ± 0.805 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.196 ± 0.007 | - | unsupported | 0.061 ± 0.002 | 0.115 ± 0.054 | 0.103 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.337 ± 0.013 | - | unsupported | 0.079 ± 0.004 | 0.184 ± 0.019 | 0.183 ± 0.018 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.233 ± 0.014 | - | unsupported | 0.156 ± 0.006 | 0.525 ± 0.031 | 0.707 ± 0.024 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.575 ± 0.020 | - | unsupported | 0.372 ± 0.011 | 0.803 ± 0.014 | 0.464 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.055 ± 0.000 | - | unsupported | 0.045 ± 0.001 | 0.211 ± 0.012 | 0.073 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.070 ± 0.001 | - | unsupported | 0.062 ± 0.001 | 0.228 ± 0.016 | 0.116 ± 0.007 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.217 ± 0.013 | - | unsupported | 0.168 ± 0.003 | 0.382 ± 0.007 | 0.228 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.321 ± 0.042 | - | unsupported | 0.559 ± 0.013 | 0.838 ± 0.047 | 0.412 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.096 ± 0.003 | - | unsupported | 0.075 ± 0.006 | 0.195 ± 0.008 | 0.066 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.130 ± 0.001 | - | unsupported | 0.100 ± 0.004 | 0.232 ± 0.019 | 0.106 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.361 ± 0.011 | - | unsupported | 0.231 ± 0.014 | 0.387 ± 0.015 | 0.200 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.302 ± 0.008 | - | 0.295 ± 0.009 | 0.196 ± 0.005 | 0.398 ± 0.022 | 0.310 ± 0.008 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.039 ± 0.000 | - | 0.041 ± 0.001 | 0.073 ± 0.001 | 0.078 ± 0.007 | 0.057 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.047 ± 0.000 | - | 0.049 ± 0.000 | 0.088 ± 0.001 | 0.102 ± 0.006 | 0.090 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.126 ± 0.001 | - | 0.126 ± 0.001 | 0.123 ± 0.001 | 0.178 ± 0.015 | 0.161 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.138 ± 0.001 | - | 0.145 ± 0.007 | 0.256 ± 0.009 | 0.467 ± 0.037 | 0.260 ± 0.007 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.069 ± 0.002 | - | 0.071 ± 0.002 | 0.124 ± 0.004 | 0.080 ± 0.011 | 0.052 ± 0.018 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.047 ± 0.000 | - | 0.085 ± 0.005 | 0.142 ± 0.007 | 0.108 ± 0.022 | 0.078 ± 0.010 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.125 ± 0.001 | - | 0.206 ± 0.012 | 0.177 ± 0.003 | 0.201 ± 0.006 | 0.131 ± 0.007 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 1 | `1536x1536` | 39.255 ± 0.402 | - | 44.113 ± 0.183 | 60.729 ± 0.123 | 70.459 ± 0.246 | 53.532 ± 7.276 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 23.715 ± 0.114 | - | 23.676 ± 0.729 | 25.192 ± 0.429 | 46.983 ± 4.843 | 37.766 ± 7.701 | - |
| cpu/linalg_uncovered | `det` | f64 | 1 | `1024x1024` | 21.993 ± 0.317 | - | 20.871 ± 0.568 | 25.282 ± 0.246 | 21.720 ± 0.178 | 21.361 ± 2.423 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 17.044 ± 0.094 | - | 12.491 ± 0.301 | 11.262 ± 0.154 | 13.991 ± 0.919 | 12.523 ± 0.090 | - |
| cpu/linalg_uncovered | `eig` | f64 | 1 | `160x160` | 7.282 ± 0.068 | - | 7.264 ± 0.015 | 7.927 ± 0.075 | 7.956 ± 0.017 | 7.948 ± 0.102 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 10.086 ± 0.033 | - | 10.117 ± 0.041 | 10.588 ± 0.236 | 11.625 ± 0.990 | 11.850 ± 2.892 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 1 | `192x192` | 8.950 ± 0.014 | - | 8.867 ± 0.024 | 8.788 ± 1.357 | 9.532 ± 0.181 | 9.150 ± 0.056 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 12.855 ± 0.036 | - | 12.826 ± 0.072 | 11.944 ± 0.058 | 20.357 ± 6.075 | 13.754 ± 0.020 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 1 | `512x512` | 19.290 ± 0.136 | - | 19.604 ± 0.302 | 19.240 ± 0.090 | 38.127 ± 0.261 | 13.854 ± 0.445 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 19.499 ± 0.033 | - | 19.698 ± 0.149 | 15.133 ± 0.185 | 32.319 ± 5.068 | 12.450 ± 0.791 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `256x128` | 0.328 ± 0.002 | 0.349 ± 0.006 | unsupported | 0.610 ± 0.008 | 0.746 ± 0.020 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `768x384` | 6.299 ± 0.044 | 6.452 ± 0.039 | unsupported | 8.709 ± 0.066 | 9.698 ± 0.161 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.362 ± 0.010 | 0.382 ± 0.011 | unsupported | 0.517 ± 0.017 | 1.180 ± 0.144 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 4.112 ± 0.099 | 4.219 ± 0.836 | unsupported | 5.669 ± 0.162 | 9.430 ± 0.526 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 1 | `768x768` | 31.676 ± 0.544 | - | 31.931 ± 0.196 | 42.873 ± 0.292 | 32.002 ± 0.542 | 27.670 ± 0.509 | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 18.754 ± 0.141 | - | 18.137 ± 0.121 | 21.827 ± 0.185 | 20.126 ± 12.047 | 16.876 ± 5.555 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 1 | `768x384,rhs=16` | - | 15.481 ± 0.127 | 15.169 ± 0.033 | 9.045 ± 0.089 | 56.003 ± 0.246 | 9.652 ± 0.103 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 10.150 ± 0.113 | 9.834 ± 0.162 | 6.208 ± 1.233 | 55.028 ± 2.287 | 8.784 ± 0.035 | - |
| cpu/linalg_uncovered | `lu` | f64 | 1 | `1024x1024` | 22.094 ± 0.666 | - | 22.164 ± 0.540 | 33.175 ± 0.225 | 32.331 ± 0.164 | 31.587 ± 21.452 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 17.158 ± 0.227 | - | 16.918 ± 0.449 | 16.156 ± 0.243 | 23.110 ± 1.436 | 21.996 ± 15.253 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 1 | `2048x2048` | 1.622 ± 0.253 | - | 1.479 ± 0.134 | 1.374 ± 0.039 | 4.320 ± 0.211 | 2.720 ± 0.017 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 0.576 ± 0.079 | - | 0.608 ± 0.078 | 1.444 ± 0.075 | 3.444 ± 0.346 | 2.729 ± 0.057 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 1 | `512x256` | 16.074 ± 0.044 | - | 16.767 ± 0.191 | 19.720 ± 0.041 | 20.021 ± 0.120 | 19.649 ± 0.358 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 19.073 ± 0.234 | - | 18.808 ± 0.475 | 16.567 ± 0.331 | 19.338 ± 0.929 | 19.968 ± 0.757 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 1 | `512x256` | 16.096 ± 0.170 | - | 16.752 ± 0.378 | 19.816 ± 0.160 | 19.831 ± 0.311 | 19.326 ± 0.449 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 18.848 ± 0.073 | - | 18.880 ± 0.159 | 16.829 ± 0.426 | 21.082 ± 0.640 | 19.742 ± 2.845 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `256x128` | 1.000 ± 0.014 | 1.091 ± 0.012 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `768x384` | 22.066 ± 1.970 | 23.336 ± 0.277 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 1.091 ± 0.009 | 0.986 ± 0.013 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 22.928 ± 31.407 | 14.129 ± 0.937 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `256x128` | 1.001 ± 0.022 | 1.110 ± 0.011 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `768x384` | 21.786 ± 0.589 | 22.988 ± 0.261 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 1.090 ± 0.005 | 0.986 ± 0.004 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 13.985 ± 0.765 | 13.029 ± 1.050 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 1 | `1024x1024` | 21.888 ± 0.231 | - | 20.639 ± 1.080 | 25.569 ± 0.245 | 21.685 ± 0.120 | 21.349 ± 1.617 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 16.973 ± 0.205 | - | 12.573 ± 0.288 | 11.312 ± 0.078 | 14.181 ± 0.897 | 12.566 ± 3.583 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 1 | `768x384` | - | 54.991 ± 0.669 | 55.363 ± 0.908 | 61.555 ± 0.272 | 63.067 ± 0.288 | 62.880 ± 8.744 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 54.860 ± 0.472 | 54.381 ± 0.507 | 38.600 ± 0.183 | 52.919 ± 1.093 | 53.463 ± 9.176 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 1 | `4096x4096,rhs=64` | 35.683 ± 0.568 | - | 36.803 ± 0.194 | 30.644 ± 0.276 | 128.855 ± 1.452 | 29.981 ± 0.359 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 18.327 ± 0.190 | - | 18.306 ± 0.108 | 24.549 ± 1.364 | 123.749 ± 21.926 | 20.926 ± 0.913 | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | 0.140 ± 0.000 | 0.140 ± 0.000 | unsupported | 0.098 ± 0.000 | 0.142 ± 0.007 | - | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | 2.225 ± 0.010 | 2.216 ± 0.009 | unsupported | 2.376 ± 0.018 | 0.626 ± 0.401 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.082 ± 0.001 | 0.082 ± 0.001 | unsupported | 0.076 ± 0.003 | 0.046 ± 0.016 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 0.907 ± 0.002 | 0.909 ± 0.151 | unsupported | 0.748 ± 0.003 | 0.339 ± 0.479 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | 0.078 ± 0.000 | 0.079 ± 0.001 | unsupported | 0.133 ± 0.010 | 0.239 ± 0.024 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | 1.245 ± 0.006 | 1.234 ± 0.008 | unsupported | 1.743 ± 0.021 | 2.648 ± 0.017 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.046 ± 0.000 | 0.048 ± 0.001 | unsupported | 0.093 ± 0.027 | 0.160 ± 0.005 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 0.571 ± 0.004 | 0.573 ± 0.004 | unsupported | 0.735 ± 0.018 | 1.104 ± 0.051 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | 0.196 ± 0.001 | 0.198 ± 0.001 | unsupported | 0.279 ± 0.009 | 0.209 ± 0.024 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | 3.134 ± 0.007 | 3.122 ± 0.005 | unsupported | 4.400 ± 0.014 | 1.831 ± 0.015 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.085 ± 0.001 | 0.087 ± 0.000 | unsupported | 0.107 ± 0.001 | 0.146 ± 0.009 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 1.192 ± 0.147 | 1.190 ± 0.002 | unsupported | 1.528 ± 0.044 | 0.991 ± 0.019 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `1024x64` | 0.059 ± 0.003 | 0.084 ± 0.002 | unsupported | 0.160 ± 0.001 | 0.205 ± 0.026 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `4096x256` | 0.646 ± 0.028 | 0.688 ± 0.083 | unsupported | 1.741 ± 0.015 | 1.822 ± 0.053 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.133 ± 0.003 | 0.172 ± 0.014 | unsupported | 0.067 ± 0.001 | 0.184 ± 0.011 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 0.467 ± 0.004 | 0.489 ± 0.059 | unsupported | 0.364 ± 0.005 | 1.346 ± 0.235 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `1024x64` | 0.131 ± 0.007 | 0.143 ± 0.002 | unsupported | 0.134 ± 0.002 | 0.220 ± 0.002 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `4096x256` | 1.677 ± 0.029 | 1.734 ± 0.072 | unsupported | 1.936 ± 0.008 | 2.241 ± 0.052 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.205 ± 0.003 | 0.239 ± 0.007 | unsupported | 0.063 ± 0.001 | 0.214 ± 0.009 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 0.986 ± 0.028 | 1.019 ± 0.011 | unsupported | 0.498 ± 0.006 | 1.627 ± 0.248 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `1024x64` | 0.151 ± 0.007 | 0.170 ± 0.003 | unsupported | unsupported | 0.267 ± 0.001 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `4096x256` | 1.945 ± 0.046 | 1.993 ± 0.056 | unsupported | unsupported | 3.181 ± 0.095 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.233 ± 0.003 | 0.276 ± 0.007 | unsupported | unsupported | 0.243 ± 0.013 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 1.140 ± 0.012 | 1.212 ± 0.069 | unsupported | unsupported | 2.333 ± 0.314 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `1024x64` | 0.011 ± 0.001 | 0.015 ± 0.001 | unsupported | 0.013 ± 0.000 | 0.050 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `4096x256` | 0.102 ± 0.003 | 0.106 ± 0.009 | unsupported | 0.089 ± 0.004 | 0.223 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.029 ± 0.001 | 0.037 ± 0.001 | unsupported | 0.014 ± 0.000 | 0.039 ± 0.003 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.131 ± 0.003 | 0.125 ± 0.016 | unsupported | 0.096 ± 0.002 | 0.213 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `1024x64` | 0.031 ± 0.002 | 0.044 ± 0.004 | unsupported | 0.102 ± 0.004 | 0.165 ± 0.019 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `4096x256` | 0.349 ± 0.013 | 0.378 ± 0.036 | unsupported | 1.361 ± 0.028 | 1.647 ± 0.025 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.070 ± 0.004 | 0.091 ± 0.001 | unsupported | 0.100 ± 0.003 | 0.170 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 0.244 ± 0.019 | 0.265 ± 0.021 | unsupported | 0.289 ± 0.036 | 1.177 ± 0.071 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | 0.054 ± 0.000 | 0.055 ± 0.000 | unsupported | 0.112 ± 0.002 | 0.196 ± 0.001 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | 0.890 ± 0.002 | 0.862 ± 0.007 | unsupported | 1.701 ± 0.021 | 1.763 ± 0.026 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.036 ± 0.000 | 0.036 ± 0.001 | unsupported | 0.096 ± 0.004 | 0.138 ± 0.010 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.399 ± 0.003 | 0.401 ± 0.003 | unsupported | 0.693 ± 0.010 | 0.954 ± 0.025 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | 0.056 ± 0.001 | 0.057 ± 0.001 | unsupported | 0.120 ± 0.002 | 0.197 ± 0.004 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | 0.917 ± 0.001 | 0.897 ± 0.007 | unsupported | 1.821 ± 0.022 | 1.791 ± 0.027 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.037 ± 0.000 | 0.037 ± 0.000 | unsupported | 0.099 ± 0.001 | 0.146 ± 0.005 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 0.415 ± 0.001 | 0.416 ± 0.003 | unsupported | 0.734 ± 0.018 | 0.980 ± 0.307 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `1024x64` | 0.130 ± 0.006 | 0.147 ± 0.003 | unsupported | 0.138 ± 0.002 | 0.214 ± 0.004 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `4096x256` | 1.677 ± 0.038 | 1.714 ± 0.044 | unsupported | 1.238 ± 0.004 | 2.199 ± 0.088 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.199 ± 0.002 | 0.237 ± 0.002 | unsupported | 0.062 ± 0.002 | 0.208 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 1.054 ± 0.073 | 1.046 ± 0.029 | unsupported | 0.495 ± 0.004 | 1.680 ± 0.080 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | 0.183 ± 0.001 | 0.184 ± 0.000 | unsupported | 0.269 ± 0.000 | 0.338 ± 0.004 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | 2.917 ± 0.005 | 2.908 ± 0.009 | unsupported | 4.273 ± 0.030 | 4.016 ± 0.032 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.082 ± 0.000 | 0.083 ± 0.012 | unsupported | 0.200 ± 0.002 | 0.217 ± 0.003 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 1.138 ± 0.002 | 1.138 ± 0.049 | unsupported | 1.521 ± 0.044 | 2.102 ± 0.080 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `1024x64` | 0.744 ± 0.013 | 1.319 ± 0.018 | unsupported | 0.264 ± 0.005 | 0.218 ± 0.027 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `4096x256` | 18.980 ± 0.125 | 29.635 ± 0.295 | unsupported | 5.689 ± 0.061 | 2.326 ± 0.010 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 0.946 ± 0.037 | 1.658 ± 0.020 | unsupported | 0.261 ± 0.003 | 0.153 ± 0.005 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 9.158 ± 0.633 | 21.745 ± 1.326 | unsupported | 2.157 ± 0.028 | 1.233 ± 0.019 | - | - |
| cpu/output_reuse | `add_into` | f64 | 1 | `33554432` | 28.290 ± 0.251 | - | unsupported | 26.960 ± 0.580 | - | 32.731 ± 0.595 | 43.557 ± 2.950 |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 21.583 ± 0.227 | - | unsupported | 22.407 ± 0.477 | - | 30.222 ± 1.980 | 23.094 ± 0.899 |
| cpu/output_reuse | `conj_into` | c64 | 1 | `16777216` | 22.455 ± 0.633 | - | unsupported | 27.596 ± 0.497 | - | 21.997 ± 1.159 | 23.946 ± 2.008 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 15.216 ± 0.402 | - | unsupported | 16.075 ± 6.642 | - | 22.288 ± 0.205 | 16.252 ± 0.705 |
| cpu/output_reuse | `copy_read_into` | f64 | 1 | `33554432` | 14.646 ± 0.240 | - | unsupported | 23.584 ± 0.273 | - | 15.879 ± 0.728 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 15.355 ± 0.791 | - | unsupported | 17.102 ± 1.497 | - | 14.133 ± 0.283 | - |
| cpu/output_reuse | `div_into` | f64 | 1 | `33554432` | 27.336 ± 0.174 | - | unsupported | 28.708 ± 0.514 | - | 33.106 ± 1.204 | 38.532 ± 0.941 |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 21.733 ± 0.495 | - | unsupported | 22.429 ± 2.883 | - | 27.471 ± 0.768 | 22.243 ± 0.471 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 1 | `1024x1024` | 48.741 ± 0.278 | - | unsupported | 49.761 ± 0.476 | - | 48.582 ± 0.075 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 23.028 ± 0.164 | - | unsupported | 25.162 ± 0.210 | - | 23.478 ± 0.227 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 1 | `1024x1024` | 49.005 ± 0.267 | - | unsupported | 49.384 ± 0.346 | - | 48.109 ± 0.288 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 22.995 ± 0.181 | - | unsupported | 25.258 ± 0.445 | - | 23.458 ± 0.208 | - |
| cpu/output_reuse | `mul_into` | f64 | 1 | `33554432` | 29.343 ± 0.542 | - | unsupported | 27.584 ± 0.480 | - | 35.770 ± 1.351 | 42.289 ± 1.599 |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 21.292 ± 0.100 | - | unsupported | 24.753 ± 0.511 | - | 27.640 ± 0.300 | 22.125 ± 1.630 |
| cpu/output_reuse | `neg_into` | f64 | 1 | `33554432` | 23.005 ± 0.616 | - | unsupported | 23.410 ± 0.482 | - | 28.941 ± 0.891 | 31.228 ± 0.841 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 15.110 ± 0.612 | - | unsupported | 15.418 ± 0.343 | - | 21.690 ± 0.365 | 15.422 ± 0.397 |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `256x256,rhs=16` | 0.550 ± 0.002 | unsupported | unsupported | 0.898 ± 0.008 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `768x768,rhs=16` | 9.120 ± 0.095 | unsupported | unsupported | 12.963 ± 0.078 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 0.600 ± 0.002 | unsupported | unsupported | 0.610 ± 0.004 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 6.395 ± 0.188 | unsupported | unsupported | 6.692 ± 0.121 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 1 | `33554432` | 29.286 ± 1.331 | - | unsupported | 27.554 ± 0.658 | - | 35.350 ± 1.190 | 41.124 ± 1.425 |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 21.476 ± 0.479 | - | unsupported | 25.237 ± 1.308 | - | 28.566 ± 2.149 | 22.398 ± 0.343 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 1 | `8192x1 -> 8192x4096` | 108.446 ± 2.802 | - | 0.002 ± 0.000 | 109.343 ± 1.839 | 110.237 ± 4.199 | 135.714 ± 5.020 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 71.336 ± 29.740 | - | 0.002 ± 0.000 | 35.038 ± 0.143 | 56.279 ± 0.977 | 134.230 ± 20.705 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 1 | `33554432` | 67.566 ± 1.291 | - | 68.765 ± 1.404 | 69.565 ± 2.943 | 71.106 ± 3.654 | 77.939 ± 3.949 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 46.952 ± 2.866 | - | 40.145 ± 19.038 | 22.938 ± 0.627 | 36.043 ± 0.644 | 77.428 ± 1.392 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 1 | `8192 -> 8192x8192` | 221.464 ± 3.253 | - | 221.059 ± 6.443 | 222.408 ± 3.921 | 219.302 ± 2.969 | 255.203 ± 4.817 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 71.992 ± 0.654 | - | 72.785 ± 12.197 | 70.718 ± 6.749 | 113.265 ± 1.286 | 253.675 ± 2.423 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 1 | `8388608x2x2 -> 8388608x2` | 61.274 ± 1.276 | - | 61.441 ± 2.295 | 71.646 ± 2.691 | 72.142 ± 1.756 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 20.870 ± 0.995 | - | 20.548 ± 0.395 | 24.278 ± 0.291 | 36.117 ± 1.788 | - | - |
| cpu/structural_shape | `reshape` | f64 | 1 | `33554432 -> 8192x4096` | 136.788 ± 3.842 | - | 0.002 ± 0.000 | 126.729 ± 1.641 | 123.071 ± 3.175 | 155.200 ± 3.136 | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 41.490 ± 0.423 | - | 0.002 ± 0.000 | 40.830 ± 1.037 | 51.705 ± 3.803 | 155.081 ± 4.507 | - |
| cpu/structural_shape | `transpose` | f64 | 1 | `4096x4096` | 88.634 ± 0.880 | - | 0.002 ± 0.000 | 77.246 ± 1.257 | 84.895 ± 1.842 | 211.784 ± 11.663 | 129.615 ± 10.661 |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 30.261 ± 0.619 | - | 0.002 ± 0.000 | 79.237 ± 0.623 | 43.245 ± 0.285 | 212.011 ± 15.534 | 51.867 ± 1.170 |
| cpu/structural_shape | `tril` | f64 | 1 | `4096x4096` | 60.052 ± 0.654 | - | 60.274 ± 1.374 | 65.614 ± 1.274 | 63.481 ± 0.923 | 85.264 ± 1.367 | - |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 21.388 ± 0.142 | - | 21.511 ± 0.124 | 35.895 ± 2.390 | 33.890 ± 0.460 | 81.273 ± 1.864 | - |
| cpu/structural_shape | `triu` | f64 | 1 | `4096x4096` | 59.560 ± 0.570 | - | 59.371 ± 0.942 | 63.691 ± 1.309 | 63.343 ± 0.323 | 83.205 ± 4.094 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 21.174 ± 0.804 | - | 20.793 ± 0.363 | 22.784 ± 0.269 | 33.420 ± 0.905 | 84.479 ± 2.762 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | f64 | 1 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | f64 | 4 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 7.860001 | 491250.06 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 5.044858 | 315303.62 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 5.288564 | 330535.25 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 3.626828 | 226676.75 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 5.553350 | 347084.38 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 6.181465 | 386341.56 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 19.218851 | 1201178.19 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 18.973752 | 1185859.50 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 6.877485 | 429842.81 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 7.054846 | 440927.88 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 11.935376 | 745961.00 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 9.763934 | 610245.88 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 5.245364 | 327835.25 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 5.585389 | 349086.81 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 155.164922 | 9697807.62 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 139.346060 | 8709128.75 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 100.776161 | 6298510.06 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 103.224898 | 6451556.12 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 18.887390 | 1180461.88 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 8.275859 | 517241.19 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 5.793165 | 362072.81 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 6.111841 | 381990.06 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 150.872452 | 9429528.25 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 90.704745 | 5669046.56 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 65.792451 | 4112028.19 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 67.499601 | 4218725.06 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 15.992440 | 999527.50 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 17.452569 | 1090785.56 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 353.049410 | 22065588.12 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 373.372356 | 23335772.25 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 17.461860 | 1091366.25 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 15.775018 | 985938.62 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 366.849852 | 22928115.75 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 226.059840 | 14128740.00 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 16.019231 | 1001201.94 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 17.755265 | 1109704.06 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 348.576032 | 21786002.00 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 367.801107 | 22987569.19 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 17.432475 | 1089529.69 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 15.771421 | 985713.81 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 223.766163 | 13985385.19 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 208.467954 | 13029247.12 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.095560 | 142118.12 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.301404 | 98459.44 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.957391 | 139959.23 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 8.964555 | 140071.17 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 5.011346 | 626418.25 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 19.007145 | 2375893.12 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 17.798205 | 2224775.62 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 17.724837 | 2215604.62 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.935998 | 45874.97 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.886002 | 76343.78 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.216641 | 81510.02 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.273828 | 82403.56 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.709324 | 338665.50 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.982722 | 747840.25 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.254231 | 906778.88 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.275029 | 909378.62 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.317054 | 239328.97 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.532823 | 133325.36 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.988353 | 77943.02 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.078061 | 79344.70 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 21.180037 | 2647504.62 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 13.944616 | 1743077.00 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.960155 | 1245019.38 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.874966 | 1234370.75 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.262361 | 160349.39 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.971130 | 93298.91 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.974771 | 46480.80 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.055722 | 47745.66 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.830231 | 1103778.88 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.879900 | 734987.50 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.570383 | 571297.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.582817 | 572852.12 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.372765 | 208949.45 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 17.884467 | 279444.80 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.559063 | 196235.36 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.643921 | 197561.27 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.651063 | 1831382.88 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 35.202777 | 4400347.12 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 25.068202 | 3133525.25 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 24.976150 | 3122018.75 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.356868 | 146201.06 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.838221 | 106847.20 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.462410 | 85350.16 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.559772 | 86871.44 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.928849 | 991106.12 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.227364 | 1528420.50 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.533390 | 1191673.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.521838 | 1190229.75 |
| layer_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.140070 | 205313.59 |
| layer_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.232529 | 159883.27 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.758975 | 58733.98 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.394693 | 84292.08 |
| layer_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.579821 | 1822477.62 |
| layer_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 13.927861 | 1740982.62 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.167858 | 645982.25 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.502574 | 687821.75 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.777913 | 184029.89 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.304585 | 67259.14 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 8.491051 | 132672.67 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 11.026642 | 172291.28 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.768360 | 1346045.00 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.913847 | 364230.88 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.738038 | 467254.75 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.915950 | 489493.75 |
| log_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.073244 | 219894.44 |
| log_softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.570183 | 133909.11 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.386605 | 131040.70 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.168636 | 143259.94 |
| log_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.926766 | 2240845.75 |
| log_softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 15.490581 | 1936322.62 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.419301 | 1677412.62 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.872969 | 1734121.12 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.682071 | 213782.36 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.055129 | 63361.39 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 13.107711 | 204807.98 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 15.306622 | 239165.97 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 13.019724 | 1627465.50 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.980219 | 497527.38 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.889317 | 986164.62 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.150175 | 1018771.88 |
| masked_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 17.101524 | 267211.31 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 9.689670 | 151401.09 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 10.881137 | 170017.77 |
| masked_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.449166 | 3181145.75 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 15.561264 | 1945158.00 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 15.945603 | 1993200.38 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.544162 | 242877.53 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 14.900373 | 232818.33 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 17.659920 | 275936.25 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 18.660596 | 2332574.50 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.122653 | 1140331.62 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.694642 | 1211830.25 |
| reduce_mean | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 3.215660 | 50244.69 |
| reduce_mean | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.828718 | 12948.72 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.712662 | 11135.34 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.958321 | 14973.77 |
| reduce_mean | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.785597 | 223199.62 |
| reduce_mean | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.715166 | 89395.75 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.813321 | 101665.12 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.847604 | 105950.50 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.487679 | 38869.98 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.921693 | 14401.45 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.857272 | 29019.88 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.356365 | 36818.20 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.701861 | 212732.62 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.767414 | 95926.75 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.045294 | 130661.75 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.002494 | 125311.75 |
| rms_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.564416 | 165069.00 |
| rms_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.537766 | 102152.59 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.970332 | 30786.44 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.808509 | 43882.95 |
| rms_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.173251 | 1646656.38 |
| rms_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.886606 | 1360825.75 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.791968 | 348996.00 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.020776 | 377597.00 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.859091 | 169673.30 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.406173 | 100096.45 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.472951 | 69889.86 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.824798 | 91012.47 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.412895 | 1176611.88 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.310919 | 288864.88 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.954714 | 244339.25 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.121936 | 265242.00 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.550989 | 196109.20 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.181178 | 112205.91 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.439017 | 53734.64 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.494782 | 54605.97 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.101156 | 1762644.50 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 13.608989 | 1701123.62 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.122823 | 890352.88 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.897481 | 862185.12 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.837487 | 138085.73 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.140548 | 95946.06 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.327812 | 36372.06 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.326509 | 36351.70 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.631784 | 953973.00 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.545205 | 693150.62 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.191556 | 398944.50 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.204259 | 400532.38 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.587547 | 196680.42 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.705107 | 120392.30 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.594969 | 56171.39 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.642277 | 56910.58 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.324753 | 1790594.12 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.569924 | 1821240.50 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.337474 | 917184.25 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.172856 | 896607.00 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.324448 | 145694.50 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.323519 | 98804.98 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.353499 | 36773.42 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.389286 | 37332.59 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.841907 | 980238.38 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.869491 | 733686.38 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.318463 | 414807.88 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.329403 | 416175.38 |
| softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.702961 | 214108.77 |
| softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.832604 | 138009.44 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.324878 | 130076.22 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.389659 | 146713.42 |
| softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.595577 | 2199447.12 |
| softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.902828 | 1237853.50 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.417737 | 1677217.12 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.714112 | 1714264.00 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.291311 | 207676.73 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.952497 | 61757.77 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 12.759019 | 199359.67 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 15.160608 | 236884.50 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 13.438153 | 1679769.12 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.958929 | 494866.12 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.428745 | 1053593.12 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.370516 | 1046314.50 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 21.608768 | 337637.00 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 17.230094 | 269220.22 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 11.691892 | 182685.81 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 11.759919 | 183748.73 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 32.125304 | 4015663.00 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 34.183943 | 4272992.88 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 23.333631 | 2916703.88 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 23.263559 | 2907944.88 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.899468 | 217179.19 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 12.822476 | 200351.19 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.235176 | 81799.62 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.286302 | 82598.47 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.816410 | 2102051.25 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.170428 | 1521303.50 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.107464 | 1138433.00 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.105110 | 1138138.75 |
| take_along_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.974690 | 218354.53 |
| take_along_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 16.898425 | 264037.89 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 47.605515 | 743836.17 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 84.446591 | 1319477.98 |
| take_along_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.605564 | 2325695.50 |
| take_along_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 45.512741 | 5689092.62 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 151.841973 | 18980246.62 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 237.080053 | 29635006.62 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.774929 | 152733.27 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 16.709161 | 261080.64 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 60.529012 | 945765.81 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 106.119441 | 1658116.27 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.862784 | 1232848.00 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 17.259540 | 2157442.50 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 73.262669 | 9157833.62 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 173.957086 | 21744635.75 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 14.367456 | 897966.00 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 8.792233 | 549514.56 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 207.405449 | 12962840.56 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 145.927464 | 9120466.50 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 9.764791 | 610299.44 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 9.605001 | 600312.56 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 107.079971 | 6692498.19 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 102.318808 | 6394925.50 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.023154 | 1447.12 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002415 | 150.94 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.023013 | 1438.31 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002315 | 144.69 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000130 | 8.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.021710 | 1356.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.007584 | 474.00 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.021550 | 1346.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.006943 | 433.94 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000111 | 6.94 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.022322 | 1395.12 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.005360 | 335.00 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000190 | 11.88 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.021821 | 1363.81 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.005941 | 371.31 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000141 | 8.81 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.021190 | 1324.38 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003317 | 207.31 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.020458 | 1278.62 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003356 | 209.75 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`pytorch-cpu`, 24.129 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/norm_fro` (c64, threads=4, shape=`2048x1536`): `tenferro-direct` is 12.4x faster than the slowest successful cell (`pytorch-cpu`, 11.258 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 17.3x faster than the slowest successful cell (`pytorch-cpu`, 24.458 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 12.9x faster than the slowest successful cell (`pytorch-cpu`, 24.458 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 12.8x faster than the slowest successful cell (`pytorch-cpu`, 24.458 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 13.6x faster than the slowest successful cell (`pytorch-cpu`, 11.184 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 12.6x faster than the slowest successful cell (`pytorch-cpu`, 11.184 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 17.4x faster than the slowest successful cell (`pytorch-cpu`, 23.283 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 12.6x faster than the slowest successful cell (`pytorch-cpu`, 23.283 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 12.7x faster than the slowest successful cell (`pytorch-cpu`, 23.283 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 13.1x faster than the slowest successful cell (`pytorch-cpu`, 10.697 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 12.4x faster than the slowest successful cell (`pytorch-cpu`, 10.697 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 22.2x faster than the slowest successful cell (`julia-base`, 7.680 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 22.9x faster than the slowest successful cell (`julia-base`, 7.680 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 19.4x faster than the slowest successful cell (`julia-base`, 7.680 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `jax-cpu` is 13.2x faster than the slowest successful cell (`julia-base`, 7.858 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `pytorch-cpu` is 24.1x faster than the slowest successful cell (`julia-base`, 7.858 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-direct` is 16.1x faster than the slowest successful cell (`julia-base`, 7.858 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-trace` is 18.1x faster than the slowest successful cell (`julia-base`, 7.858 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 17.4x faster than the slowest successful cell (`julia-base`, 8.307 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 22.1x faster than the slowest successful cell (`julia-base`, 8.307 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 22.4x faster than the slowest successful cell (`julia-base`, 8.307 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 21.9x faster than the slowest successful cell (`julia-base`, 8.307 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 5402.9x faster than the slowest successful cell (`julia-base`, 9.147 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 10.5x faster than the slowest successful cell (`julia-base`, 9.242 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 12.5x faster than the slowest successful cell (`julia-base`, 9.242 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 3617.2x faster than the slowest successful cell (`julia-base`, 9.242 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.035 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`3x2x2`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.014 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 20.2x faster than the slowest successful cell (`jax-cpu`, 0.043 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 11.3x faster than the slowest successful cell (`jax-cpu`, 0.043 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 12.9x faster than the slowest successful cell (`jax-cpu`, 0.041 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=1, shape=`1x2x2`): `tenferro-direct` is 11.4x faster than the slowest successful cell (`jax-cpu`, 0.026 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=4, shape=`8x32x32`): `tenferro-direct` is 11.8x faster than the slowest successful cell (`pytorch-cpu`, 4.144 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=4, shape=`8x32x32`): `tenferro-trace` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 4.144 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=1, shape=`1x2x2,rhs=1`): `tenferro-direct` is 10.8x faster than the slowest successful cell (`jax-cpu`, 0.023 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=1, shape=`1x2x2`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.037 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=1, shape=`4096x256`): `jax-cpu` is 12.7x faster than the slowest successful cell (`tenferro-eager`, 29.635 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`1024x64`): `jax-cpu` is 10.9x faster than the slowest successful cell (`tenferro-eager`, 1.658 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 17.6x faster than the slowest successful cell (`tenferro-eager`, 21.745 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `pytorch-cpu` is 10.1x faster than the slowest successful cell (`tenferro-eager`, 21.745 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 81559.1x faster than the slowest successful cell (`julia-base`, 135.714 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 57758.1x faster than the slowest successful cell (`julia-base`, 134.230 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 94461.3x faster than the slowest successful cell (`julia-base`, 155.200 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 65324.9x faster than the slowest successful cell (`julia-base`, 155.081 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 139056.9x faster than the slowest successful cell (`julia-base`, 211.784 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 96588.2x faster than the slowest successful cell (`julia-base`, 212.011 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 169.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 192.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 199.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 113.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 147.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 182.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 9904.9 GB/s at 0.002 ms. The conservative physical lower bound is 0.168 ms, so the cell is 99.0x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 6563.2 GB/s at 0.003 ms. The conservative physical lower bound is 0.042 ms, so the cell is 16.4x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 161319.4 GB/s at 0.002 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1613.2x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 115505.8 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 288.8x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 163381.3 GB/s at 0.002 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1633.8x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 113073.1 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 282.7x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 88127.2 GB/s at 0.002 ms. The conservative physical lower bound is 1.342 ms, so the cell is 881.3x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 61147.0 GB/s at 0.002 ms. The conservative physical lower bound is 0.336 ms, so the cell is 152.9x faster than the bound.
