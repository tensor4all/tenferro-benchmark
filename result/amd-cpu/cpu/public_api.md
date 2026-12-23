# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261223_183729/run.yaml`
- Timestamp: `2026-12-23T18:37:29.321383+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261223_183729`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

## CPU Information

- Model: `Intel(R) Xeon(R) 6975P-C`
- Vendor: `GenuineIntel`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1021-aws-x86_64-with-glibc2.39`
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

- CSV: `data/results/amd-cpu/cpu/public_api/20261223_183729/cpu_public_api_t1_20261223_183729.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261223_183729/cpu_public_api_t4_20261223_183729.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 1 | `448x448` | 2.258 ± 0.028 | - | 2.252 ± 0.129 | - | 2.467 ± 0.071 | 3.214 ± 0.120 | 3.100 ± 1.434 | - |
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 1.730 ± 0.040 | - | 1.735 ± 0.022 | - | 1.384 ± 0.010 | 2.990 ± 0.471 | 3.972 ± 1.643 | - |
| cpu/complex | `conj` | - | c64 | 1 | `16777216` | 86.421 ± 0.933 | - | 85.241 ± 0.679 | - | 86.079 ± 1.458 | 88.289 ± 0.883 | 92.564 ± 2.257 | 100.637 ± 0.906 |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 34.500 ± 0.520 | - | 34.005 ± 0.891 | - | 34.389 ± 1.486 | 50.398 ± 0.655 | 89.899 ± 1.242 | 46.343 ± 7.078 |
| cpu/complex | `div` | - | c64 | 1 | `8388608` | 132.173 ± 10.669 | - | 112.705 ± 1.163 | - | 116.141 ± 1.943 | 123.216 ± 0.846 | 126.037 ± 2.765 | 121.803 ± 2.599 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 30.926 ± 0.442 | - | 30.617 ± 0.974 | - | 27.289 ± 0.691 | 69.492 ± 4.409 | 124.736 ± 0.616 | 38.864 ± 1.749 |
| cpu/complex | `dot_general` | - | c64 | 1 | `640x640` | 22.091 ± 0.123 | - | 22.272 ± 0.104 | - | 19.289 ± 0.087 | 58.473 ± 0.297 | 23.127 ± 0.299 | - |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 11.748 ± 0.142 | - | 11.799 ± 0.650 | - | 10.196 ± 0.162 | 33.583 ± 0.640 | 12.806 ± 0.699 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 1 | `640x640` | 22.087 ± 0.199 | - | unsupported | - | 19.857 ± 0.113 | 64.571 ± 0.424 | 24.924 ± 3.818 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 12.038 ± 0.133 | - | unsupported | - | 10.651 ± 0.161 | 35.188 ± 1.027 | 15.103 ± 2.706 | - |
| cpu/complex | `eig` | - | c64 | 1 | `112x112` | 5.116 ± 0.095 | - | 5.101 ± 0.050 | - | 8.183 ± 0.090 | 9.030 ± 0.111 | 8.713 ± 0.068 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 8.242 ± 0.113 | - | 8.237 ± 0.032 | - | 8.254 ± 0.140 | 12.791 ± 0.273 | 12.659 ± 0.133 | - |
| cpu/complex | `exp` | - | c64 | 1 | `4194304` | 40.842 ± 0.326 | - | 40.688 ± 0.258 | - | 84.580 ± 0.503 | 79.354 ± 0.992 | 63.287 ± 10.087 | 61.625 ± 1.197 |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 19.804 ± 0.144 | - | 19.897 ± 0.347 | - | 33.893 ± 0.114 | 39.327 ± 0.386 | 62.768 ± 7.418 | 27.300 ± 5.797 |
| cpu/complex | `log` | - | c64 | 1 | `4194304` | 74.611 ± 0.963 | - | 74.932 ± 0.144 | - | 118.531 ± 0.433 | 157.595 ± 2.468 | 121.620 ± 3.632 | 90.322 ± 11.572 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 31.776 ± 0.128 | - | 31.816 ± 0.225 | - | 43.315 ± 0.207 | 61.703 ± 0.361 | 91.542 ± 0.496 | 44.763 ± 9.907 |
| cpu/complex | `mul` | - | c64 | 1 | `8388608` | 50.009 ± 0.223 | - | 49.705 ± 0.213 | - | 52.565 ± 0.213 | 52.360 ± 0.582 | 54.468 ± 6.882 | 55.096 ± 1.003 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 20.645 ± 0.859 | - | 21.259 ± 0.526 | - | 22.918 ± 0.362 | 29.162 ± 0.552 | 54.315 ± 0.307 | 26.310 ± 1.397 |
| cpu/complex | `norm_fro` | - | c64 | 1 | `2048x1536` | 1.737 ± 0.086 | - | 20.582 ± 4.333 | - | 25.164 ± 1.204 | 12.313 ± 0.497 | 3.128 ± 1.582 | - |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.896 ± 0.012 | - | 7.596 ± 0.284 | - | 8.406 ± 0.196 | 4.369 ± 1.504 | 5.168 ± 0.268 | - |
| cpu/complex | `qr` | - | c64 | 1 | `256x256` | 3.972 ± 0.062 | - | 4.074 ± 0.105 | - | 3.792 ± 0.428 | 4.701 ± 0.095 | 5.296 ± 0.176 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 2.701 ± 0.047 | - | 2.721 ± 0.038 | - | 2.580 ± 0.019 | 6.018 ± 0.110 | 4.927 ± 0.229 | - |
| cpu/complex | `solve` | - | c64 | 1 | `384x384,rhs=8` | 2.753 ± 0.073 | - | 2.720 ± 0.122 | - | 2.607 ± 0.073 | 3.717 ± 0.063 | 3.329 ± 0.169 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 2.258 ± 0.045 | - | 2.261 ± 0.096 | - | 1.767 ± 0.051 | 2.990 ± 0.051 | 2.773 ± 0.138 | - |
| cpu/complex | `svd` | - | c64 | 1 | `160x160` | 3.976 ± 0.079 | - | 3.948 ± 0.045 | - | 2.950 ± 0.066 | 4.021 ± 0.277 | 3.975 ± 0.091 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 4.117 ± 0.108 | - | 4.191 ± 0.092 | - | 3.231 ± 0.283 | 5.576 ± 0.084 | 5.610 ± 0.163 | - |
| cpu/complex | `tensordot` | - | c64 | 1 | `640x640` | 22.098 ± 0.106 | - | 22.069 ± 0.183 | - | 19.292 ± 0.054 | 58.513 ± 0.250 | 22.854 ± 0.271 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 11.730 ± 0.095 | - | 11.690 ± 0.080 | - | 10.301 ± 0.113 | 33.645 ± 0.324 | 11.871 ± 0.239 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 1 | `1024x1024` | 23.192 ± 0.184 | - | unsupported | - | 21.003 ± 0.333 | 53.369 ± 0.394 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 14.005 ± 0.113 | - | unsupported | - | 11.068 ± 0.231 | 27.753 ± 0.255 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 1 | `33554432` | 87.275 ± 0.837 | - | 85.636 ± 0.384 | - | 86.291 ± 0.658 | 89.196 ± 1.251 | 90.160 ± 1.173 | 106.776 ± 0.583 |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 33.816 ± 0.355 | - | 33.238 ± 0.335 | - | 33.768 ± 0.496 | 51.893 ± 0.709 | 97.309 ± 0.953 | 47.652 ± 0.717 |
| cpu/elementwise_reduction | `add` | - | f64 | 1 | `33554432` | 98.682 ± 0.655 | - | 97.041 ± 1.242 | - | 97.555 ± 1.101 | 115.587 ± 5.118 | 101.720 ± 8.116 | 116.035 ± 1.362 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 40.015 ± 0.461 | - | 38.553 ± 0.311 | - | 40.344 ± 0.643 | 63.824 ± 1.525 | 102.345 ± 4.020 | 55.238 ± 1.825 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 1 | `4194304` | 37.503 ± 1.333 | - | 37.684 ± 0.625 | - | 49.239 ± 1.855 | 45.117 ± 0.339 | 48.981 ± 3.360 | 51.389 ± 5.449 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 7.444 ± 0.277 | - | 15.008 ± 0.210 | - | 19.643 ± 1.631 | 23.005 ± 0.252 | 49.230 ± 6.114 | 21.806 ± 7.236 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 1 | `8388608` | 14.838 ± 0.173 | - | 14.856 ± 0.149 | - | 28.838 ± 0.860 | 32.230 ± 0.418 | 30.001 ± 3.248 | 34.563 ± 3.650 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 7.809 ± 0.094 | - | 7.916 ± 0.262 | - | 11.796 ± 0.305 | 18.087 ± 0.261 | 32.316 ± 5.022 | 11.971 ± 8.452 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 1 | `33554432` | 32.116 ± 0.172 | - | 32.494 ± 0.118 | - | 52.811 ± 1.291 | 41.812 ± 0.637 | 30.195 ± 0.125 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 16.336 ± 0.263 | - | 16.190 ± 0.168 | - | 20.157 ± 0.749 | 22.065 ± 0.494 | 30.617 ± 0.174 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 1 | `8388608` | 16.285 ± 0.817 | - | 16.933 ± 0.426 | - | 26.373 ± 0.219 | 62.868 ± 0.159 | 51.899 ± 4.029 | 51.336 ± 4.249 |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 5.820 ± 0.048 | - | 5.853 ± 0.036 | - | 10.254 ± 0.204 | 34.285 ± 0.591 | 51.233 ± 3.472 | 22.779 ± 8.305 |
| cpu/elementwise_reduction | `div` | - | f64 | 1 | `33554432` | 98.588 ± 0.925 | - | 96.930 ± 0.509 | - | 97.328 ± 4.924 | 132.791 ± 0.613 | 102.785 ± 1.958 | 120.250 ± 5.320 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 39.511 ± 0.604 | - | 38.603 ± 0.868 | - | 39.651 ± 0.904 | 72.666 ± 1.073 | 105.518 ± 3.009 | 52.430 ± 0.558 |
| cpu/elementwise_reduction | `exp` | - | f64 | 1 | `8388608` | 12.555 ± 0.208 | - | 12.557 ± 0.356 | - | 24.549 ± 0.095 | 36.939 ± 1.060 | 49.057 ± 4.661 | 51.214 ± 4.438 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 4.348 ± 0.206 | - | 4.118 ± 0.114 | - | 9.458 ± 0.212 | 21.919 ± 0.456 | 49.611 ± 4.976 | 19.630 ± 7.818 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 1 | `4194304` | 26.449 ± 0.203 | - | 26.576 ± 0.342 | - | 28.756 ± 0.432 | 27.445 ± 0.193 | 27.613 ± 3.410 | 27.829 ± 5.484 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 5.143 ± 0.478 | - | 4.806 ± 0.304 | - | 8.528 ± 0.243 | 14.484 ± 0.234 | 27.473 ± 5.913 | 11.606 ± 6.086 |
| cpu/elementwise_reduction | `log` | - | f64 | 1 | `8388608` | 44.707 ± 2.300 | - | 47.136 ± 0.640 | - | 25.994 ± 0.315 | 60.869 ± 0.724 | 60.102 ± 5.099 | 62.564 ± 5.476 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 6.248 ± 0.071 | - | 6.254 ± 0.065 | - | 10.085 ± 0.131 | 32.931 ± 0.500 | 61.380 ± 6.127 | 24.454 ± 8.107 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 1 | `4194304` | 21.193 ± 0.564 | - | 23.074 ± 1.917 | - | 24.644 ± 0.285 | 35.231 ± 0.175 | 31.998 ± 3.356 | 33.487 ± 6.291 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 2.927 ± 0.084 | - | 3.032 ± 0.185 | - | 7.190 ± 0.147 | 20.934 ± 0.614 | 32.482 ± 5.763 | 13.221 ± 6.994 |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 1 | `1024x64` | 0.206 ± 0.016 | 0.208 ± 0.004 | unsupported | - | unsupported | 0.375 ± 0.008 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.111 ± 0.024 | 0.106 ± 0.011 | unsupported | - | unsupported | 0.345 ± 0.013 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 1 | `1024x64` | 0.174 ± 0.002 | 0.171 ± 0.007 | unsupported | - | unsupported | 0.331 ± 0.006 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.110 ± 0.003 | 0.111 ± 0.003 | unsupported | - | unsupported | 0.306 ± 0.031 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 1 | `33554432` | 99.672 ± 0.738 | - | 97.802 ± 0.839 | - | 100.117 ± 1.259 | 117.611 ± 0.817 | 105.536 ± 0.902 | 125.432 ± 1.710 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 39.576 ± 0.923 | - | 38.894 ± 0.422 | - | 40.242 ± 1.327 | 65.431 ± 2.166 | 111.531 ± 4.362 | 52.597 ± 1.853 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 1 | `33554432` | 101.602 ± 3.806 | - | 97.048 ± 0.701 | - | 99.864 ± 2.530 | 116.962 ± 0.911 | 107.825 ± 1.299 | 118.565 ± 5.821 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 39.550 ± 0.575 | - | 39.440 ± 0.317 | - | 40.022 ± 0.464 | 64.311 ± 1.206 | 106.174 ± 0.741 | 55.815 ± 2.047 |
| cpu/elementwise_reduction | `mul` | - | f64 | 1 | `33554432` | 98.423 ± 0.626 | - | 97.674 ± 1.248 | - | 95.832 ± 0.382 | 112.141 ± 0.339 | 104.041 ± 8.252 | 118.063 ± 1.246 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 39.923 ± 0.638 | - | 39.572 ± 0.765 | - | 39.804 ± 0.517 | 64.157 ± 1.165 | 104.681 ± 0.708 | 53.160 ± 1.277 |
| cpu/elementwise_reduction | `neg` | - | f64 | 1 | `33554432` | 84.272 ± 0.839 | - | 84.443 ± 0.601 | - | 85.599 ± 0.895 | 89.286 ± 0.560 | 90.122 ± 0.809 | 103.900 ± 0.966 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 33.630 ± 0.314 | - | 33.579 ± 0.338 | - | 33.702 ± 0.647 | 51.627 ± 1.040 | 93.320 ± 0.480 | 47.397 ± 1.942 |
| cpu/elementwise_reduction | `pow` | - | f64 | 1 | `4194304` | 52.860 ± 0.323 | - | 52.309 ± 0.174 | - | 29.410 ± 0.189 | 60.727 ± 0.207 | 96.049 ± 0.231 | 70.362 ± 7.696 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 25.472 ± 0.524 | - | 25.328 ± 0.949 | - | 10.974 ± 0.125 | 31.819 ± 0.332 | 96.258 ± 0.338 | 30.735 ± 11.898 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 1 | `8192x4096` | 27.932 ± 1.233 | - | 24.413 ± 1.410 | - | 14.448 ± 0.087 | 74.714 ± 0.646 | 26.614 ± 0.207 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 7.458 ± 0.154 | - | 7.467 ± 0.031 | - | 6.805 ± 0.169 | 42.209 ± 7.428 | 28.623 ± 0.418 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.796 ± 0.148 | - | 1.774 ± 0.179 | - | 1.172 ± 0.018 | 4.564 ± 0.330 | 1.354 ± 0.078 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.785 ± 0.033 | - | 0.786 ± 0.028 | - | 0.620 ± 0.012 | 2.989 ± 0.931 | 1.382 ± 0.249 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.343 ± 0.038 | - | 1.342 ± 0.045 | - | 1.672 ± 0.031 | 1.654 ± 0.117 | 1.178 ± 0.038 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.687 ± 0.026 | - | 0.689 ± 0.011 | - | 0.857 ± 0.003 | 0.814 ± 0.059 | 1.177 ± 0.052 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 1 | `8192x4096` | 29.173 ± 4.616 | - | 31.044 ± 1.674 | - | 14.398 ± 0.056 | 74.966 ± 0.673 | 22.964 ± 1.144 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 7.519 ± 0.054 | - | 7.545 ± 0.092 | - | 6.633 ± 0.130 | 37.336 ± 0.392 | 26.222 ± 1.639 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.757 ± 0.073 | - | 1.763 ± 0.080 | - | 1.168 ± 0.008 | 6.680 ± 3.276 | 1.365 ± 0.042 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.767 ± 0.015 | - | 0.793 ± 0.025 | - | 0.615 ± 0.027 | 2.342 ± 0.317 | 1.406 ± 0.184 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.323 ± 0.010 | - | 1.344 ± 0.040 | - | 1.672 ± 0.012 | 1.628 ± 0.094 | 1.171 ± 0.011 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.681 ± 0.024 | - | 0.690 ± 0.023 | - | 0.858 ± 0.010 | 0.822 ± 0.046 | 1.175 ± 0.045 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 1 | `8192x4096` | 16.330 ± 0.168 | - | 16.463 ± 0.351 | - | 14.970 ± 0.906 | 28.920 ± 0.358 | 15.699 ± 0.342 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 8.040 ± 0.077 | - | 8.049 ± 0.107 | - | 7.515 ± 0.030 | 14.707 ± 0.075 | 16.403 ± 0.240 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.145 ± 0.016 | - | 1.158 ± 0.013 | - | 1.162 ± 0.013 | 1.525 ± 0.174 | 1.153 ± 0.008 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.602 ± 0.021 | - | 0.609 ± 0.019 | - | 0.613 ± 0.015 | 0.841 ± 0.022 | 1.149 ± 0.015 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.165 ± 0.027 | - | 1.186 ± 0.014 | - | 1.638 ± 0.023 | 1.280 ± 0.052 | 1.166 ± 0.018 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.643 ± 0.020 | - | 0.651 ± 0.010 | - | 0.854 ± 0.014 | 0.734 ± 0.022 | 1.154 ± 0.015 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 1 | `8192x4096` | 16.296 ± 0.392 | - | 16.592 ± 0.400 | - | 15.398 ± 0.218 | 20.945 ± 0.207 | 15.982 ± 0.305 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 7.927 ± 0.136 | - | 8.232 ± 0.197 | - | 7.727 ± 0.104 | 10.373 ± 0.230 | 16.630 ± 0.102 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.145 ± 0.028 | - | 1.155 ± 0.017 | - | 1.161 ± 0.015 | 1.443 ± 0.198 | 1.144 ± 0.013 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.552 ± 0.021 | - | 0.609 ± 0.066 | - | 0.611 ± 0.016 | 0.804 ± 0.041 | 1.147 ± 0.014 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.161 ± 0.002 | 1.159 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.605 ± 0.005 | 0.606 ± 0.003 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.192 ± 0.011 | 1.195 ± 0.013 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.657 ± 0.008 | 0.657 ± 0.004 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.174 ± 0.018 | - | 1.171 ± 0.029 | - | 1.646 ± 0.015 | 1.275 ± 0.140 | 1.147 ± 0.015 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.651 ± 0.026 | - | 0.649 ± 0.020 | - | 3.145 ± 3.828 | 0.743 ± 0.014 | 1.146 ± 0.024 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 1 | `8388608` | 29.833 ± 0.137 | - | 29.636 ± 0.108 | - | 59.637 ± 0.561 | 60.478 ± 1.455 | 60.849 ± 11.465 | 61.325 ± 5.990 |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 10.747 ± 0.017 | - | 10.787 ± 0.044 | - | 17.126 ± 0.430 | 42.701 ± 1.656 | 64.845 ± 8.420 | 27.424 ± 6.071 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 1 | `33554432` | 117.235 ± 0.471 | - | 115.370 ± 0.710 | - | 114.520 ± 1.895 | 183.050 ± 1.356 | 186.786 ± 1.488 | 189.658 ± 3.259 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 38.919 ± 0.160 | - | 38.951 ± 0.502 | - | 36.735 ± 0.360 | 136.450 ± 1.846 | 190.638 ± 1.591 | 76.829 ± 3.719 |
| cpu/elementwise_reduction | `select` | - | f64 | 1 | `33554432` | 100.541 ± 1.613 | - | 100.356 ± 1.278 | - | 111.185 ± 0.384 | 106.263 ± 4.796 | 102.173 ± 0.451 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 41.503 ± 0.256 | - | 41.349 ± 0.596 | - | 42.101 ± 1.169 | 61.747 ± 1.060 | 110.859 ± 1.051 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 1 | `33554432` | 89.577 ± 0.681 | - | 87.999 ± 1.029 | - | 88.876 ± 0.785 | 98.235 ± 0.917 | 95.332 ± 8.052 | 107.403 ± 0.962 |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 34.348 ± 0.458 | - | 34.315 ± 0.451 | - | 34.560 ± 0.433 | 55.301 ± 0.917 | 96.579 ± 0.637 | 50.003 ± 0.732 |
| cpu/elementwise_reduction | `sin` | - | f64 | 1 | `8388608` | 21.893 ± 0.622 | - | 21.694 ± 1.190 | - | 27.187 ± 0.192 | 63.343 ± 0.235 | 48.834 ± 6.617 | 54.514 ± 3.725 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 4.948 ± 0.038 | - | 4.910 ± 0.088 | - | 10.329 ± 0.099 | 35.116 ± 0.509 | 51.368 ± 3.011 | 19.456 ± 7.142 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 1 | `33554432` | 100.014 ± 0.868 | - | 98.379 ± 1.081 | - | 98.374 ± 0.870 | 100.636 ± 0.925 | 166.625 ± 3.388 | 161.224 ± 1.319 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 35.711 ± 0.494 | - | 36.118 ± 1.357 | - | 35.993 ± 0.777 | 58.437 ± 1.463 | 165.664 ± 1.440 | 62.486 ± 11.489 |
| cpu/elementwise_reduction | `sub` | - | f64 | 1 | `33554432` | 97.458 ± 1.054 | - | 97.646 ± 1.107 | - | 97.559 ± 0.932 | 111.614 ± 4.617 | 101.940 ± 10.676 | 118.476 ± 1.500 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 40.118 ± 0.643 | - | 38.897 ± 0.686 | - | 40.329 ± 1.007 | 63.878 ± 2.590 | 106.068 ± 4.204 | 53.315 ± 1.015 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 1 | `8388608` | 50.471 ± 1.177 | - | 50.902 ± 0.407 | - | 28.935 ± 0.146 | 29.271 ± 0.618 | 57.035 ± 5.803 | 60.361 ± 5.077 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 12.451 ± 0.133 | - | 12.745 ± 0.199 | - | 11.623 ± 0.112 | 18.578 ± 0.422 | 56.580 ± 5.606 | 22.733 ± 8.341 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 1 | `33554432` | 101.017 ± 1.087 | 102.039 ± 0.826 | unsupported | - | 111.959 ± 1.182 | 106.758 ± 2.908 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 41.436 ± 0.896 | 41.337 ± 0.693 | unsupported | - | 42.718 ± 0.948 | 60.366 ± 1.945 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 1 | `1048576+1048576` | 1.152 ± 0.014 | - | 1.153 ± 0.018 | - | 1.154 ± 0.013 | 1.164 ± 0.018 | 6.138 ± 3.431 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.600 ± 0.020 | - | 0.607 ± 0.021 | - | 0.613 ± 0.021 | 1.191 ± 0.023 | 6.135 ± 3.395 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 1 | `4194304 -> 2097152` | 1.150 ± 0.019 | - | 1.143 ± 0.012 | - | 1.160 ± 0.011 | 1.168 ± 0.016 | 6.724 ± 3.977 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.592 ± 0.021 | - | 0.603 ± 0.021 | - | 0.607 ± 0.019 | 0.646 ± 0.008 | 6.444 ± 3.857 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 1 | `2097152` | 1.728 ± 0.012 | - | unsupported | - | 1.766 ± 0.025 | 1.762 ± 0.014 | 3.741 ± 11.858 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.887 ± 0.006 | - | unsupported | - | 0.926 ± 0.014 | 1.304 ± 0.140 | 7.037 ± 3.584 | - |
| cpu/indexing_layout | `gather` | - | f64 | 1 | `262144` | 0.521 ± 0.030 | - | 0.518 ± 0.014 | - | 0.757 ± 0.026 | 0.342 ± 0.017 | 0.933 ± 0.072 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.412 ± 0.044 | - | 0.372 ± 0.022 | - | 0.415 ± 0.022 | 0.348 ± 0.033 | 0.989 ± 0.086 | - |
| cpu/indexing_layout | `pad` | - | f64 | 1 | `2097152` | 1.246 ± 0.116 | - | 1.154 ± 0.016 | - | 1.750 ± 0.020 | 1.173 ± 0.031 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.597 ± 0.018 | - | 0.605 ± 0.019 | - | 0.918 ± 0.012 | 0.644 ± 0.022 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 1 | `2097152` | 1.149 ± 0.008 | - | 1.150 ± 0.022 | - | 1.161 ± 0.014 | 1.169 ± 0.021 | 5.991 ± 11.586 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.594 ± 0.018 | - | 0.602 ± 0.020 | - | 0.614 ± 0.011 | 0.638 ± 0.023 | 5.602 ± 8.025 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 1 | `262144` | 0.760 ± 0.017 | - | 0.853 ± 0.003 | - | 0.795 ± 0.014 | 0.636 ± 0.028 | 1.298 ± 0.077 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 0.926 ± 0.012 | - | 0.960 ± 0.010 | - | 0.668 ± 0.030 | 0.901 ± 0.218 | 1.367 ± 0.104 | - |
| cpu/indexing_layout | `slice` | - | f64 | 1 | `4194304 -> 2096128` | 1.746 ± 0.061 | - | 0.001 ± 0.000 | - | 1.757 ± 0.086 | 1.744 ± 0.034 | 7.921 ± 0.813 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.883 ± 0.005 | - | 0.001 ± 0.000 | - | 0.897 ± 0.011 | 0.937 ± 0.011 | 8.637 ± 1.548 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x2x2` | 0.058 ± 0.000 | - | 0.059 ± 0.002 | - | 0.055 ± 0.001 | 0.056 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x4x4` | 0.098 ± 0.005 | - | 0.100 ± 0.005 | - | 0.071 ± 0.001 | 0.090 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x8x8` | 0.182 ± 0.012 | - | 0.196 ± 0.006 | - | 0.260 ± 0.016 | 0.214 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x128x128` | 0.031 ± 0.000 | - | 0.032 ± 0.002 | - | 0.114 ± 0.007 | 0.074 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x32x32` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.001 | 0.023 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.001 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.027 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x128x128` | 0.247 ± 0.024 | - | 0.255 ± 0.029 | - | 0.910 ± 0.021 | 0.568 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x32x32` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.024 ± 0.002 | 0.029 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.031 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.058 ± 0.006 | - | 0.080 ± 0.005 | - | 0.047 ± 0.005 | 0.093 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.102 ± 0.006 | - | 0.129 ± 0.006 | - | 0.089 ± 0.001 | 0.117 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.071 ± 0.002 | - | 0.075 ± 0.004 | - | 0.259 ± 0.014 | 0.298 ± 0.077 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.050 ± 0.001 | - | 0.055 ± 0.002 | - | 0.090 ± 0.003 | 0.102 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.038 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.001 ± 0.001 | - | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.002 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.001 ± 0.001 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.137 ± 0.020 | - | 0.123 ± 0.017 | - | 0.622 ± 0.020 | 0.795 ± 0.091 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.036 ± 0.001 | 0.067 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.051 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x2x2` | 0.349 ± 0.013 | - | 0.347 ± 0.016 | - | 0.497 ± 0.010 | 0.542 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x4x4` | 1.446 ± 0.013 | - | 1.464 ± 0.026 | - | 1.695 ± 0.008 | 2.035 ± 0.068 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x8x8` | 4.787 ± 0.062 | - | 4.741 ± 0.062 | - | 5.418 ± 0.052 | 6.774 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x128x128` | 1.456 ± 0.121 | - | 1.478 ± 0.109 | - | 1.336 ± 0.051 | 2.078 ± 0.102 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x32x32` | 0.066 ± 0.002 | - | 0.067 ± 0.005 | - | 0.077 ± 0.002 | 0.126 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.022 ± 0.001 | 0.066 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x8x8` | 0.020 ± 0.000 | - | 0.021 ± 0.000 | - | 0.026 ± 0.001 | 0.261 ± 0.190 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x128x128` | 11.845 ± 0.246 | - | 11.938 ± 0.339 | - | 10.529 ± 0.097 | 15.611 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x32x32` | 0.523 ± 0.017 | - | 0.521 ± 0.011 | - | 0.568 ± 0.009 | 0.810 ± 0.151 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x4x4` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.019 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x8x8` | 0.039 ± 0.001 | - | 0.040 ± 0.002 | - | 0.046 ± 0.000 | 0.091 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.159 ± 0.009 | - | 0.158 ± 0.013 | - | 0.494 ± 0.115 | 0.571 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.584 ± 0.012 | - | 0.584 ± 0.015 | - | 1.690 ± 0.020 | 2.297 ± 0.220 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 1.787 ± 0.023 | - | 1.772 ± 0.008 | - | 6.261 ± 0.016 | 5.572 ± 0.065 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 1.502 ± 0.067 | - | 1.515 ± 0.056 | - | 1.223 ± 0.033 | 2.997 ± 1.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.071 ± 0.006 | - | 0.080 ± 0.005 | - | 0.095 ± 0.004 | 0.113 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.007 ± 0.003 | - | 0.011 ± 0.000 | - | 0.012 ± 0.002 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.016 ± 0.000 | - | 0.020 ± 0.002 | - | 0.023 ± 0.001 | 0.050 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.003 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.020 ± 0.000 | - | 0.025 ± 0.004 | - | 0.028 ± 0.001 | 0.075 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 5.314 ± 0.139 | - | 5.248 ± 0.535 | - | 9.628 ± 0.317 | 26.567 ± 5.506 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.215 ± 0.003 | - | 0.218 ± 0.016 | - | 0.688 ± 0.016 | 1.003 ± 1.218 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.013 ± 0.000 | - | 0.017 ± 0.000 | - | 0.020 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.039 ± 0.001 | - | 0.047 ± 0.001 | - | 0.049 ± 0.000 | 0.082 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x2x2` | 0.335 ± 0.022 | - | 0.338 ± 0.012 | - | 0.332 ± 0.012 | 0.272 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x4x4` | 1.275 ± 0.029 | - | 1.284 ± 0.021 | - | 1.325 ± 0.017 | 1.481 ± 0.150 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x8x8` | 4.056 ± 0.037 | - | 4.098 ± 0.057 | - | 3.970 ± 0.048 | 4.573 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x128x128` | 1.081 ± 0.041 | - | 1.124 ± 0.030 | - | 0.716 ± 0.032 | 0.994 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x32x32` | 0.056 ± 0.003 | - | 0.057 ± 0.004 | - | 0.051 ± 0.004 | 0.078 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.001 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.017 ± 0.001 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x8x8` | 0.017 ± 0.002 | - | 0.018 ± 0.000 | - | 0.021 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x128x128` | 8.779 ± 0.229 | - | 8.789 ± 0.236 | - | 5.763 ± 0.051 | 7.703 ± 0.058 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x32x32` | 0.449 ± 0.015 | - | 0.453 ± 0.016 | - | 0.357 ± 0.016 | 0.542 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.015 ± 0.000 | 0.019 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x8x8` | 0.033 ± 0.000 | - | 0.034 ± 0.000 | - | 0.036 ± 0.000 | 0.050 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.341 ± 0.013 | - | 0.453 ± 0.011 | - | 0.441 ± 0.115 | 0.270 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 0.518 ± 0.060 | - | 0.506 ± 0.018 | - | 1.347 ± 0.010 | 0.936 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 1.515 ± 0.014 | - | 1.513 ± 0.012 | - | 4.686 ± 0.020 | 3.104 ± 0.148 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 1.144 ± 0.036 | - | 1.147 ± 0.122 | - | 0.792 ± 0.007 | 1.222 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.004 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.061 ± 0.003 | - | 0.069 ± 0.000 | - | 0.065 ± 0.003 | 0.112 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.002 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.011 ± 0.002 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.005 ± 0.004 | - | 0.008 ± 0.000 | - | 0.010 ± 0.003 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.014 ± 0.000 | - | 0.020 ± 0.000 | - | 0.018 ± 0.001 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.018 ± 0.000 | - | 0.022 ± 0.000 | - | 0.023 ± 0.001 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 3.824 ± 0.031 | - | 3.659 ± 0.138 | - | 6.050 ± 0.051 | 10.999 ± 2.977 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.187 ± 0.002 | - | 0.191 ± 0.014 | - | 0.442 ± 0.017 | 0.336 ± 0.069 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.012 ± 0.000 | - | 0.015 ± 0.000 | - | 0.015 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.034 ± 0.001 | - | 0.041 ± 0.001 | - | 0.037 ± 0.001 | 0.082 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x2x2` | 0.252 ± 0.009 | - | 0.255 ± 0.010 | - | 0.164 ± 0.020 | 0.266 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x4x4` | 0.891 ± 0.011 | - | 0.888 ± 0.014 | - | 0.736 ± 0.021 | 1.305 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x8x8` | 2.622 ± 0.038 | - | 2.607 ± 0.014 | - | 2.258 ± 0.044 | 4.618 ± 0.250 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x128x128` | 0.431 ± 0.022 | - | 0.416 ± 0.011 | - | 0.351 ± 0.012 | 0.970 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.001 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x32x32` | 0.030 ± 0.001 | - | 0.031 ± 0.000 | - | 0.029 ± 0.002 | 0.100 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.001 | 0.011 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.001 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.016 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x128x128` | 3.373 ± 0.050 | - | 3.349 ± 0.028 | - | 2.891 ± 0.043 | 7.629 ± 0.107 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x32x32` | 0.228 ± 0.009 | - | 0.234 ± 0.006 | - | 0.180 ± 0.013 | 0.520 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.014 ± 0.005 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x8x8` | 0.021 ± 0.000 | - | 0.022 ± 0.000 | - | 0.024 ± 0.002 | 0.049 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.263 ± 0.011 | - | 0.356 ± 0.012 | - | 0.219 ± 0.015 | 0.268 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 0.362 ± 0.012 | - | 0.377 ± 0.017 | - | 0.755 ± 0.010 | 1.136 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 0.941 ± 0.027 | - | 0.944 ± 0.031 | - | 2.550 ± 0.013 | 2.986 ± 0.688 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.438 ± 0.013 | - | 0.497 ± 0.014 | - | 0.528 ± 0.050 | 1.226 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.033 ± 0.000 | - | 0.039 ± 0.000 | - | 0.035 ± 0.002 | 0.107 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.001 | - | 0.008 ± 0.001 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.014 ± 0.001 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.003 | - | 0.011 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.012 ± 0.000 | - | 0.016 ± 0.001 | - | 0.016 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.277 ± 0.016 | - | 1.280 ± 0.006 | - | 4.159 ± 0.111 | 9.997 ± 0.991 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.094 ± 0.001 | - | 0.098 ± 0.004 | - | 0.200 ± 0.025 | 0.308 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.014 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.024 ± 0.000 | - | 0.026 ± 0.000 | - | 0.025 ± 0.000 | 0.050 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x2x2` | 0.088 ± 0.001 | - | 0.092 ± 0.005 | - | 0.125 ± 0.005 | 0.115 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x4x4` | 0.175 ± 0.012 | - | 0.181 ± 0.011 | - | 0.164 ± 0.004 | 0.167 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x8x8` | 0.496 ± 0.008 | - | 0.491 ± 0.009 | - | 0.598 ± 0.028 | 0.441 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x128x128` | 0.091 ± 0.005 | - | 0.091 ± 0.005 | - | 0.100 ± 0.004 | 0.160 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x32x32` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.001 | 0.058 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x64x24` | 0.010 ± 0.000 | - | 0.010 ± 0.001 | - | 0.018 ± 0.001 | 0.056 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.051 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.047 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x128x128` | 0.706 ± 0.026 | - | 0.760 ± 0.037 | - | 0.947 ± 0.041 | 1.001 ± 0.142 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x32x32` | 0.050 ± 0.001 | - | 0.049 ± 0.002 | - | 0.052 ± 0.001 | 0.280 ± 0.225 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.055 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.014 ± 0.000 | 0.048 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.094 ± 0.007 | - | 0.129 ± 0.005 | - | 0.100 ± 0.011 | 0.114 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.180 ± 0.020 | - | 0.236 ± 0.013 | - | 0.125 ± 0.005 | 0.178 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.249 ± 0.008 | - | 0.267 ± 0.011 | - | 0.322 ± 0.029 | 0.729 ± 0.073 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.169 ± 0.012 | - | 0.169 ± 0.008 | - | 0.114 ± 0.005 | 0.162 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.010 ± 0.001 | - | 0.012 ± 0.000 | - | 0.019 ± 0.001 | 0.055 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.010 ± 0.003 | - | 0.012 ± 0.000 | - | 0.024 ± 0.003 | 0.058 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | - | 0.013 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.015 ± 0.001 | 0.044 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.003 ± 0.001 | - | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.001 | 0.059 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.338 ± 0.024 | - | 0.359 ± 0.020 | - | 0.474 ± 0.036 | 0.925 ± 0.077 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.015 ± 0.001 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.028 ± 0.001 | - | 0.028 ± 0.000 | - | 0.051 ± 0.004 | 0.114 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.000 | 0.053 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.021 ± 0.000 | 0.059 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x2x2` | 0.196 ± 0.006 | - | 0.194 ± 0.010 | - | 0.141 ± 0.012 | 0.193 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x4x4` | 0.444 ± 0.018 | - | 0.446 ± 0.018 | - | 0.511 ± 0.019 | 0.531 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x8x8` | 1.172 ± 0.029 | - | 1.166 ± 0.024 | - | 1.232 ± 0.038 | 1.497 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x128x128` | 0.245 ± 0.013 | - | 0.247 ± 0.025 | - | 0.295 ± 0.016 | 0.449 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x32x32` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | - | 0.012 ± 0.002 | 0.032 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x64x24` | 0.014 ± 0.000 | - | 0.016 ± 0.000 | - | 0.014 ± 0.000 | 0.029 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x128x128` | 2.016 ± 0.151 | - | 2.013 ± 0.118 | - | 2.432 ± 0.045 | 3.607 ± 0.065 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x32x32` | 0.108 ± 0.007 | - | 0.108 ± 0.010 | - | 0.078 ± 0.001 | 0.137 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x8x8` | 0.010 ± 0.001 | - | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.200 ± 0.007 | - | 0.257 ± 0.012 | - | 0.200 ± 0.003 | 0.193 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.175 ± 0.008 | - | 0.178 ± 0.005 | - | 0.661 ± 0.057 | 0.540 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.450 ± 0.039 | - | 0.448 ± 0.012 | - | 1.422 ± 0.020 | 1.022 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.253 ± 0.013 | - | 0.288 ± 0.010 | - | 0.292 ± 0.017 | 1.108 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.018 ± 0.003 | - | 0.026 ± 0.002 | - | 0.022 ± 0.000 | 0.036 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.015 ± 0.001 | - | 0.020 ± 0.000 | - | 0.022 ± 0.001 | 0.057 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.015 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.016 ± 0.002 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 0.980 ± 0.038 | - | 0.998 ± 0.038 | - | 2.145 ± 0.035 | 9.995 ± 1.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.065 ± 0.008 | - | 0.068 ± 0.005 | - | 0.105 ± 0.002 | 0.221 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.002 | - | 0.012 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.011 ± 0.000 | - | 0.015 ± 0.000 | - | 0.021 ± 0.001 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.117 ± 0.002 | - | 0.095 ± 0.002 | - | 0.061 ± 0.001 | 0.184 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.177 ± 0.023 | - | 0.154 ± 0.003 | - | 0.076 ± 0.000 | 0.256 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.469 ± 0.014 | - | 0.452 ± 0.008 | - | 0.555 ± 0.027 | 0.567 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x128x128,rhs=1` | 0.067 ± 0.003 | - | 0.062 ± 0.003 | - | 0.088 ± 0.009 | 0.120 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x32x32,rhs=1` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.016 ± 0.001 | 0.026 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x4x4,rhs=1` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.002 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x128x128,rhs=1` | 0.477 ± 0.019 | - | 0.487 ± 0.049 | - | 0.640 ± 0.044 | 0.833 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x32x32,rhs=1` | 0.032 ± 0.000 | - | 0.034 ± 0.000 | - | 0.048 ± 0.000 | 0.078 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x4x4,rhs=1` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.014 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.120 ± 0.003 | - | 0.137 ± 0.002 | - | 0.087 ± 0.001 | 0.216 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.117 ± 0.015 | - | 0.151 ± 0.007 | - | 0.133 ± 0.035 | 0.283 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.203 ± 0.014 | - | 0.237 ± 0.004 | - | 0.400 ± 0.014 | 0.786 ± 0.085 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.132 ± 0.008 | - | 0.104 ± 0.002 | - | 0.091 ± 0.002 | 0.122 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.003 ± 0.001 | - | 0.005 ± 0.001 | - | 0.013 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.020 ± 0.001 | 0.049 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.015 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.019 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.231 ± 0.005 | - | 0.279 ± 0.023 | - | 0.323 ± 0.029 | 0.721 ± 0.080 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.015 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.023 ± 0.001 | - | 0.030 ± 0.001 | - | 0.046 ± 0.004 | 0.106 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.015 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.023 ± 0.003 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x2x2` | 0.734 ± 0.009 | - | 0.735 ± 0.017 | - | 1.001 ± 0.016 | 1.295 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x4x4` | 2.618 ± 0.015 | - | 2.617 ± 0.043 | - | 3.835 ± 0.041 | 3.496 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x8x8` | 8.375 ± 0.071 | - | 8.369 ± 0.051 | - | 12.580 ± 0.115 | 10.421 ± 0.064 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x128x128` | 2.706 ± 0.061 | - | 2.706 ± 0.038 | - | 2.271 ± 0.055 | 2.954 ± 0.184 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x32x32` | 0.128 ± 0.009 | - | 0.123 ± 0.002 | - | 0.145 ± 0.005 | 0.157 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x64x24` | 0.094 ± 0.005 | - | 0.093 ± 0.004 | - | 0.121 ± 0.008 | 0.148 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.020 ± 0.001 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.017 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x8x8` | 0.025 ± 0.000 | - | 0.026 ± 0.000 | - | 0.042 ± 0.001 | 0.043 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x4x4` | 0.012 ± 0.002 | - | 0.013 ± 0.000 | - | 0.021 ± 0.001 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x8x8` | 0.033 ± 0.000 | - | 0.034 ± 0.002 | - | 0.055 ± 0.000 | 0.052 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x128x128` | 21.408 ± 0.113 | - | 21.404 ± 0.136 | - | 18.040 ± 0.061 | 23.650 ± 0.197 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x2x2` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.014 ± 0.000 | 0.022 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x32x32` | 0.956 ± 0.009 | - | 0.956 ± 0.005 | - | 1.079 ± 0.106 | 1.083 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x4x4` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | - | 0.036 ± 0.001 | 0.037 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x8x8` | 0.066 ± 0.004 | - | 0.067 ± 0.000 | - | 0.103 ± 0.014 | 0.103 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 0.308 ± 0.012 | - | 0.311 ± 0.016 | - | 0.993 ± 0.006 | 1.285 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 0.965 ± 0.019 | - | 0.958 ± 0.007 | - | 3.886 ± 0.017 | 1.849 ± 0.269 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 2.887 ± 0.025 | - | 2.922 ± 0.023 | - | 13.556 ± 0.072 | 5.758 ± 0.169 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 2.760 ± 0.040 | - | 2.706 ± 0.028 | - | 2.748 ± 0.064 | 4.704 ± 0.370 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.129 ± 0.009 | - | 0.144 ± 0.003 | - | 0.152 ± 0.017 | 0.158 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.002 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.094 ± 0.005 | - | 0.105 ± 0.004 | - | 0.146 ± 0.008 | 0.177 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.011 ± 0.002 | - | 0.014 ± 0.000 | - | 0.021 ± 0.002 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.019 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.026 ± 0.001 | - | 0.032 ± 0.000 | - | 0.046 ± 0.006 | 0.043 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.012 ± 0.000 | - | 0.016 ± 0.000 | - | 0.023 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.034 ± 0.000 | - | 0.041 ± 0.001 | - | 0.058 ± 0.001 | 0.059 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 10.048 ± 0.076 | - | 10.112 ± 0.154 | - | 21.584 ± 0.142 | 58.956 ± 18.561 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.017 ± 0.000 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.380 ± 0.018 | - | 0.382 ± 0.028 | - | 1.055 ± 0.069 | 0.554 ± 0.123 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.023 ± 0.000 | - | 0.028 ± 0.000 | - | 0.044 ± 0.007 | 0.039 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.067 ± 0.008 | - | 0.078 ± 0.004 | - | 0.104 ± 0.005 | 0.130 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x2x2` | 0.597 ± 0.016 | - | 0.593 ± 0.026 | - | 0.762 ± 0.036 | 0.858 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x4x4` | 2.148 ± 0.006 | - | 2.150 ± 0.028 | - | 3.125 ± 0.057 | 2.782 ± 0.093 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x8x8` | 6.862 ± 0.040 | - | 6.862 ± 0.040 | - | 9.220 ± 0.056 | 8.593 ± 0.126 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x128x128` | 1.480 ± 0.027 | - | 1.522 ± 0.034 | - | 1.376 ± 0.065 | 1.617 ± 0.066 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x2x2` | 0.003 ± 0.002 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x32x32` | 0.093 ± 0.003 | - | 0.091 ± 0.003 | - | 0.100 ± 0.013 | 0.144 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x4x4` | 0.006 ± 0.002 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x64x24` | 0.064 ± 0.001 | - | 0.066 ± 0.000 | - | 0.067 ± 0.003 | 0.097 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x8x8` | 0.009 ± 0.000 | - | 0.009 ± 0.000 | - | 0.016 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x4x4` | 0.009 ± 0.000 | - | 0.009 ± 0.000 | - | 0.016 ± 0.000 | 0.019 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x8x8` | 0.021 ± 0.000 | - | 0.022 ± 0.000 | - | 0.031 ± 0.002 | 0.035 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.018 ± 0.001 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x8x8` | 0.027 ± 0.001 | - | 0.028 ± 0.002 | - | 0.040 ± 0.000 | 0.042 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x128x128` | 11.908 ± 0.135 | - | 12.094 ± 0.060 | - | 10.925 ± 0.053 | 13.065 ± 0.106 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.014 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x32x32` | 0.712 ± 0.012 | - | 0.709 ± 0.019 | - | 0.702 ± 0.016 | 0.803 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x4x4` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.031 ± 0.002 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x8x8` | 0.055 ± 0.002 | - | 0.054 ± 0.000 | - | 0.074 ± 0.004 | 0.095 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.593 ± 0.015 | - | 0.738 ± 0.135 | - | 0.744 ± 0.009 | 0.835 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 0.766 ± 0.007 | - | 0.776 ± 0.019 | - | 3.144 ± 0.028 | 1.417 ± 0.090 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 2.315 ± 0.029 | - | 2.335 ± 0.028 | - | 10.238 ± 0.074 | 4.627 ± 0.091 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 1.529 ± 0.024 | - | 1.540 ± 0.011 | - | 1.519 ± 0.035 | 2.622 ± 0.057 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.002 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.095 ± 0.007 | - | 0.108 ± 0.011 | - | 0.096 ± 0.006 | 0.109 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.014 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.067 ± 0.003 | - | 0.075 ± 0.008 | - | 0.079 ± 0.005 | 0.130 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.003 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | - | 0.017 ± 0.000 | 0.020 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.022 ± 0.000 | - | 0.026 ± 0.000 | - | 0.033 ± 0.000 | 0.035 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.002 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.011 ± 0.000 | - | 0.014 ± 0.000 | - | 0.020 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.028 ± 0.000 | - | 0.034 ± 0.000 | - | 0.041 ± 0.000 | 0.048 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 5.303 ± 0.102 | - | 5.295 ± 0.057 | - | 11.851 ± 0.051 | 21.211 ± 3.907 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | - | 0.016 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.255 ± 0.016 | - | 0.260 ± 0.011 | - | 0.704 ± 0.054 | 0.402 ± 0.103 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.019 ± 0.000 | - | 0.024 ± 0.000 | - | 0.032 ± 0.000 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.056 ± 0.005 | - | 0.066 ± 0.002 | - | 0.076 ± 0.002 | 0.077 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x2x2` | 0.342 ± 0.016 | - | unsupported | - | 0.227 ± 0.017 | 0.503 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x4x4` | 1.460 ± 0.019 | - | unsupported | - | 1.286 ± 0.027 | 1.731 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x8x8` | 4.160 ± 0.059 | - | unsupported | - | 3.390 ± 0.068 | 4.401 ± 0.067 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x128x128` | 0.895 ± 0.018 | - | unsupported | - | 0.717 ± 0.022 | 0.840 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | unsupported | - | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x32x32` | 0.041 ± 0.001 | - | unsupported | - | 0.038 ± 0.001 | 0.047 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x64x24` | 0.030 ± 0.000 | - | unsupported | - | 0.033 ± 0.002 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x8x8` | 0.014 ± 0.001 | - | unsupported | - | 0.016 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x8x8` | 0.017 ± 0.000 | - | unsupported | - | 0.019 ± 0.002 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x128x128` | 7.155 ± 0.049 | - | unsupported | - | 5.721 ± 0.032 | 6.644 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x32x32` | 0.310 ± 0.010 | - | unsupported | - | 0.265 ± 0.011 | 0.322 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | unsupported | - | 0.015 ± 0.001 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x8x8` | 0.033 ± 0.000 | - | unsupported | - | 0.031 ± 0.002 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.350 ± 0.018 | - | unsupported | - | 0.343 ± 0.019 | 0.484 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 0.548 ± 0.006 | - | unsupported | - | 1.301 ± 0.008 | 0.910 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.441 ± 0.042 | - | unsupported | - | 4.557 ± 0.272 | 2.350 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 0.939 ± 0.060 | - | unsupported | - | 0.813 ± 0.017 | 1.575 ± 0.083 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.047 ± 0.003 | - | unsupported | - | 0.039 ± 0.002 | 0.050 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.037 ± 0.005 | - | unsupported | - | 0.037 ± 0.001 | 0.053 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | - | 0.013 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.016 ± 0.000 | - | unsupported | - | 0.017 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.012 ± 0.003 | 0.013 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.021 ± 0.000 | - | unsupported | - | 0.020 ± 0.001 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 2.449 ± 0.022 | - | unsupported | - | 6.320 ± 0.460 | 12.991 ± 1.233 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.115 ± 0.002 | - | unsupported | - | 0.251 ± 0.018 | 0.209 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.012 ± 0.000 | - | unsupported | - | 0.015 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.040 ± 0.000 | - | unsupported | - | 0.033 ± 0.000 | 0.041 ± 0.002 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x16x16,rhs=1` | 1.023 ± 0.035 | - | unsupported | - | 1.244 ± 0.027 | 2.516 ± 0.083 | 1.975 ± 0.111 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.075 ± 0.003 | - | unsupported | - | 0.038 ± 0.001 | 0.066 ± 0.007 | 0.087 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.122 ± 0.012 | - | unsupported | - | 0.048 ± 0.002 | 0.121 ± 0.016 | 0.145 ± 0.012 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.298 ± 0.009 | - | unsupported | - | 0.335 ± 0.019 | 0.343 ± 0.021 | 0.551 ± 0.059 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.546 ± 0.016 | - | unsupported | - | 0.475 ± 0.034 | 1.907 ± 0.169 | 2.077 ± 0.122 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.103 ± 0.003 | - | unsupported | - | 0.039 ± 0.004 | 0.107 ± 0.022 | 0.073 ± 0.018 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.162 ± 0.003 | - | unsupported | - | 0.059 ± 0.011 | 0.125 ± 0.062 | 0.126 ± 0.018 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.189 ± 0.008 | - | unsupported | - | 0.136 ± 0.016 | 0.549 ± 0.050 | 0.511 ± 0.018 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.433 ± 0.016 | - | unsupported | - | 0.450 ± 0.029 | 0.745 ± 0.035 | 0.262 ± 0.019 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.034 ± 0.002 | - | unsupported | - | 0.026 ± 0.001 | 0.124 ± 0.007 | 0.043 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.045 ± 0.001 | - | unsupported | - | 0.033 ± 0.001 | 0.151 ± 0.006 | 0.065 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.151 ± 0.009 | - | unsupported | - | 0.212 ± 0.011 | 0.271 ± 0.031 | 0.113 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.232 ± 0.014 | - | unsupported | - | 0.500 ± 0.026 | 0.848 ± 0.038 | 0.267 ± 0.020 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.045 ± 0.000 | - | unsupported | - | 0.037 ± 0.001 | 0.157 ± 0.010 | 0.046 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.057 ± 0.002 | - | unsupported | - | 0.051 ± 0.000 | 0.187 ± 0.015 | 0.067 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.089 ± 0.012 | - | unsupported | - | 0.252 ± 0.003 | 0.289 ± 0.025 | 0.122 ± 0.009 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.238 ± 0.023 | - | 0.223 ± 0.013 | - | 0.222 ± 0.024 | 0.382 ± 0.028 | 0.161 ± 0.004 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.025 ± 0.000 | - | 0.027 ± 0.000 | - | 0.048 ± 0.001 | 0.056 ± 0.002 | 0.036 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.031 ± 0.000 | - | 0.032 ± 0.000 | - | 0.063 ± 0.002 | 0.065 ± 0.000 | 0.052 ± 0.021 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.085 ± 0.001 | - | 0.087 ± 0.009 | - | 0.112 ± 0.003 | 0.110 ± 0.007 | 0.083 ± 0.008 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.094 ± 0.005 | - | 0.093 ± 0.001 | - | 0.247 ± 0.011 | 0.469 ± 0.170 | 0.149 ± 0.008 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.034 ± 0.000 | - | 0.036 ± 0.001 | - | 0.063 ± 0.001 | 0.060 ± 0.002 | 0.036 ± 0.009 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.031 ± 0.001 | - | 0.044 ± 0.000 | - | 0.088 ± 0.004 | 0.068 ± 0.002 | 0.052 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.045 ± 0.001 | - | 0.046 ± 0.000 | - | 0.137 ± 0.002 | 0.141 ± 0.012 | 0.084 ± 0.003 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 1 | `1536x1536` | 19.801 ± 0.284 | - | 20.786 ± 0.429 | - | 45.934 ± 0.454 | 60.636 ± 0.629 | 42.910 ± 19.899 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 13.332 ± 0.354 | - | 13.349 ± 1.100 | - | 17.076 ± 0.186 | 56.786 ± 6.324 | 33.333 ± 2.737 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 1 | `1024x1024` | 13.445 ± 0.119 | - | 11.080 ± 0.064 | - | 12.065 ± 0.091 | 15.580 ± 0.143 | 14.932 ± 0.217 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 11.295 ± 0.084 | - | 7.636 ± 0.033 | - | 5.932 ± 0.107 | 12.985 ± 0.010 | 9.243 ± 0.187 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 1 | `160x160` | 5.038 ± 0.178 | - | 5.110 ± 0.062 | - | 4.761 ± 0.030 | 5.547 ± 0.048 | 5.435 ± 0.189 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 7.974 ± 0.116 | - | 7.993 ± 0.197 | - | 6.608 ± 0.048 | 8.017 ± 0.121 | 8.241 ± 0.125 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 1 | `192x192` | 6.243 ± 0.190 | - | 6.200 ± 0.155 | - | 5.804 ± 0.030 | 6.758 ± 0.046 | 6.450 ± 0.043 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 9.467 ± 0.057 | - | 9.449 ± 0.058 | - | 7.467 ± 0.064 | 9.578 ± 0.145 | 9.326 ± 0.082 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 1 | `512x512` | 8.763 ± 0.076 | - | 8.779 ± 0.084 | - | 9.460 ± 0.025 | 23.033 ± 0.217 | 9.370 ± 0.369 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 9.501 ± 0.071 | - | 9.713 ± 0.275 | - | 9.624 ± 0.090 | 20.491 ± 0.424 | 9.227 ± 0.175 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `256x128` | 0.179 ± 0.007 | 0.178 ± 0.013 | unsupported | - | 0.232 ± 0.003 | 0.557 ± 0.010 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `768x384` | 3.349 ± 0.029 | 3.371 ± 0.043 | unsupported | - | 4.514 ± 0.064 | 6.305 ± 0.086 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.241 ± 0.014 | 0.240 ± 0.012 | unsupported | - | 0.197 ± 0.003 | 1.660 ± 0.038 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 3.046 ± 0.377 | 3.040 ± 0.033 | unsupported | - | 2.725 ± 0.013 | 9.555 ± 0.186 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 1 | `768x768` | 18.153 ± 0.056 | - | 17.856 ± 0.340 | - | 16.060 ± 0.667 | 31.132 ± 0.405 | 20.268 ± 2.723 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 14.815 ± 0.301 | - | 13.695 ± 0.179 | - | 8.795 ± 0.121 | 18.912 ± 0.347 | 13.330 ± 6.336 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 1 | `768x384,rhs=16` | - | 9.149 ± 0.104 | 8.967 ± 0.123 | - | 4.397 ± 0.065 | 35.587 ± 0.364 | 4.624 ± 0.091 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 6.364 ± 0.097 | 6.254 ± 0.076 | - | 2.958 ± 0.051 | 42.566 ± 0.699 | 4.590 ± 0.065 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 1 | `1024x1024` | 13.316 ± 0.568 | - | 13.361 ± 0.404 | - | 22.066 ± 0.502 | 29.918 ± 0.170 | 20.608 ± 16.159 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 11.294 ± 0.124 | - | 11.258 ± 0.176 | - | 11.840 ± 0.540 | 25.457 ± 0.851 | 22.115 ± 6.190 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 1 | `2048x2048` | 1.163 ± 0.025 | - | 1.154 ± 0.015 | - | 1.178 ± 0.032 | 14.080 ± 0.291 | 1.821 ± 0.712 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.607 ± 0.061 | - | 0.611 ± 0.023 | - | 1.182 ± 0.012 | 2.692 ± 0.363 | 1.575 ± 0.278 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 1 | `512x256` | 9.449 ± 0.081 | - | 9.516 ± 0.073 | - | 16.053 ± 0.191 | 11.541 ± 0.135 | 13.378 ± 1.403 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 10.419 ± 0.192 | - | 10.430 ± 0.185 | - | 42.734 ± 0.183 | 16.389 ± 0.741 | 17.556 ± 3.608 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 1 | `512x256` | 9.291 ± 0.184 | - | 9.437 ± 0.077 | - | 16.069 ± 0.373 | 11.448 ± 0.077 | 13.175 ± 2.383 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 10.439 ± 0.324 | - | 10.345 ± 0.138 | - | 42.496 ± 0.209 | 17.111 ± 0.620 | 17.048 ± 2.261 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `256x128` | 0.686 ± 0.010 | 0.705 ± 0.009 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `768x384` | 15.435 ± 0.109 | 14.827 ± 0.100 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.878 ± 0.013 | 0.904 ± 0.015 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 10.142 ± 0.911 | 9.867 ± 0.369 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `256x128` | 0.688 ± 0.011 | 0.707 ± 0.014 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `768x384` | 15.147 ± 0.032 | 15.286 ± 0.057 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.869 ± 0.007 | 0.888 ± 0.016 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 9.695 ± 0.184 | 10.048 ± 0.543 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 1 | `1024x1024` | 13.256 ± 0.083 | - | 10.998 ± 0.058 | - | 12.195 ± 0.098 | 15.775 ± 0.233 | 17.223 ± 2.438 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 11.228 ± 0.133 | - | 7.566 ± 0.079 | - | 6.018 ± 0.218 | 12.484 ± 0.166 | 9.317 ± 1.561 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 1 | `768x384` | - | 31.012 ± 0.927 | 31.517 ± 0.359 | - | 68.861 ± 0.565 | 38.729 ± 0.280 | 42.347 ± 2.459 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 25.696 ± 0.309 | 25.336 ± 0.486 | - | 155.659 ± 0.790 | 46.993 ± 2.202 | 48.102 ± 13.139 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 1 | `4096x4096,rhs=64` | 20.344 ± 0.382 | - | 20.975 ± 0.600 | - | 15.133 ± 0.116 | 112.011 ± 5.424 | 20.657 ± 0.237 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 14.621 ± 0.253 | - | 14.746 ± 3.416 | - | 8.367 ± 0.232 | 104.866 ± 19.497 | 14.197 ± 1.196 | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `1024x64` | 0.063 ± 0.001 | 0.065 ± 0.001 | 0.065 ± 0.001 | 1 | 0.065 ± 0.012 | 0.081 ± 0.010 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `4096x256` | 1.094 ± 0.025 | 1.112 ± 0.042 | 1.085 ± 0.017 | 1 | 0.505 ± 0.023 | 0.492 ± 0.253 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.036 ± 0.005 | 0.037 ± 0.008 | 0.037 ± 0.000 | 1 | 0.040 ± 0.059 | 0.083 ± 0.018 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.492 ± 0.113 | 0.494 ± 0.002 | 0.506 ± 0.001 | 1 | 0.497 ± 0.017 | 0.674 ± 0.073 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `1024x64` | 0.031 ± 0.001 | 0.033 ± 0.006 | 0.033 ± 0.004 | 1 | 0.055 ± 0.023 | 0.176 ± 0.024 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `4096x256` | 0.570 ± 0.049 | 0.529 ± 0.013 | 0.537 ± 0.024 | 1 | 1.023 ± 0.078 | 1.912 ± 0.023 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.020 ± 0.001 | 0.020 ± 0.001 | 0.021 ± 0.001 | 1 | 0.065 ± 0.010 | 0.097 ± 0.007 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.263 ± 0.002 | 0.265 ± 0.026 | 0.274 ± 0.002 | 1 | 0.458 ± 0.017 | 0.846 ± 0.063 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `1024x64` | 0.105 ± 0.001 | 0.105 ± 0.002 | 0.106 ± 0.003 | 1 | 0.131 ± 0.005 | 0.112 ± 0.005 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `4096x256` | 1.858 ± 0.061 | 1.766 ± 0.037 | 1.827 ± 0.062 | 1 | 2.509 ± 0.087 | 1.462 ± 0.049 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.048 ± 0.001 | 0.047 ± 0.001 | 0.048 ± 0.001 | 1 | 0.067 ± 0.003 | 0.102 ± 0.016 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 0.740 ± 0.014 | 0.709 ± 0.002 | 0.754 ± 0.005 | 1 | 0.967 ± 0.024 | 0.795 ± 0.036 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.029 ± 0.002 | 0.029 ± 0.002 | 0.117 ± 0.001 | 11 | 0.104 ± 0.001 | 0.121 ± 0.004 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.427 ± 0.032 | 0.411 ± 0.066 | 1.009 ± 0.021 | 11 | 0.854 ± 0.005 | 1.883 ± 0.039 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.017 ± 0.001 | 0.018 ± 0.001 | 0.078 ± 0.005 | 11 | 0.050 ± 0.001 | 0.112 ± 0.044 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.179 ± 0.020 | 0.177 ± 0.017 | 0.668 ± 0.034 | 11 | 0.496 ± 0.015 | 1.394 ± 0.056 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.025 ± 0.011 | 0.025 ± 0.005 | 0.048 ± 0.000 | 11 | 0.142 ± 0.001 | 0.104 ± 0.006 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.646 ± 0.074 | 0.672 ± 0.056 | 0.969 ± 0.025 | 11 | 1.461 ± 0.006 | 1.630 ± 0.030 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.036 ± 0.009 | 0.033 ± 0.001 | 0.088 ± 0.004 | 11 | 0.098 ± 0.001 | 0.102 ± 0.029 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.364 ± 0.019 | 0.396 ± 0.023 | 0.665 ± 0.036 | 11 | 1.407 ± 0.015 | 1.020 ± 0.028 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.087 ± 0.004 | 0.087 ± 0.003 | 0.175 ± 0.002 | 10 | 0.064 ± 0.001 | 0.191 ± 0.002 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.961 ± 0.097 | 1.048 ± 0.047 | 1.740 ± 0.034 | 10 | 0.720 ± 0.005 | 2.950 ± 0.068 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.048 ± 0.004 | 0.049 ± 0.001 | 0.107 ± 0.005 | 10 | 0.042 ± 0.001 | 0.157 ± 0.012 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.460 ± 0.020 | 0.451 ± 0.029 | 0.962 ± 0.026 | 10 | 0.540 ± 0.021 | 2.080 ± 0.236 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.053 ± 0.002 | 0.052 ± 0.002 | 0.061 ± 0.001 | 10 | 0.065 ± 0.001 | 0.128 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.103 ± 0.019 | 1.118 ± 0.018 | 1.372 ± 0.120 | 10 | 1.159 ± 0.003 | 2.025 ± 0.102 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.055 ± 0.008 | 0.051 ± 0.002 | 0.100 ± 0.004 | 10 | 0.085 ± 0.001 | 0.114 ± 0.009 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.589 ± 0.030 | 0.596 ± 0.008 | 0.861 ± 0.013 | 10 | 0.838 ± 0.015 | 1.611 ± 0.062 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.147 ± 0.006 | 0.148 ± 0.006 | 0.205 ± 0.003 | 13 | unsupported | 0.208 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 2.204 ± 0.033 | 2.209 ± 0.087 | 2.516 ± 0.023 | 13 | unsupported | 4.579 ± 0.113 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.076 ± 0.001 | 0.076 ± 0.002 | 0.135 ± 0.008 | 13 | unsupported | 0.269 ± 0.017 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 1.038 ± 0.056 | 1.042 ± 0.152 | 1.510 ± 0.034 | 13 | unsupported | 2.534 ± 0.247 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.117 ± 0.004 | 0.117 ± 0.004 | 0.091 ± 0.004 | 13 | unsupported | 0.148 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.957 ± 0.040 | 1.978 ± 0.061 | 2.122 ± 0.110 | 13 | unsupported | 2.876 ± 0.067 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.095 ± 0.003 | 0.092 ± 0.002 | 0.146 ± 0.004 | 13 | unsupported | 0.186 ± 0.013 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 1.086 ± 0.018 | 1.126 ± 0.015 | 1.384 ± 0.048 | 13 | unsupported | 1.752 ± 0.053 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.001 | 3 | 0.009 ± 0.000 | 0.019 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.158 ± 0.004 | 0.158 ± 0.005 | 0.158 ± 0.006 | 3 | 0.156 ± 0.004 | 0.219 ± 0.003 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.012 ± 0.001 | 0.013 ± 0.001 | 0.013 ± 0.001 | 3 | 0.010 ± 0.001 | 0.038 ± 0.016 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.065 ± 0.004 | 0.067 ± 0.010 | 0.070 ± 0.002 | 3 | 0.054 ± 0.005 | 0.152 ± 0.003 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.001 | 3 | 0.006 ± 0.000 | 0.041 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.161 ± 0.003 | 0.162 ± 0.003 | 0.165 ± 0.003 | 3 | 0.216 ± 0.007 | 0.186 ± 0.003 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.011 ± 0.000 | 0.012 ± 0.000 | 0.013 ± 0.001 | 3 | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.090 ± 0.003 | 0.093 ± 0.007 | 0.095 ± 0.004 | 3 | 0.100 ± 0.008 | 0.105 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.015 ± 0.005 | 0.015 ± 0.001 | 0.060 ± 0.001 | 7 | 0.055 ± 0.001 | 0.109 ± 0.025 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.351 ± 0.047 | 0.350 ± 0.060 | 0.513 ± 0.063 | 7 | 0.791 ± 0.005 | 1.751 ± 0.052 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.013 ± 0.002 | 0.014 ± 0.001 | 0.041 ± 0.001 | 7 | 0.065 ± 0.002 | 0.078 ± 0.024 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.158 ± 0.022 | 0.160 ± 0.021 | 0.340 ± 0.093 | 7 | 0.637 ± 0.036 | 1.148 ± 0.266 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.017 ± 0.001 | 0.017 ± 0.000 | 0.028 ± 0.001 | 7 | 0.090 ± 0.001 | 0.129 ± 0.040 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.487 ± 0.077 | 0.507 ± 0.061 | 0.500 ± 0.053 | 7 | 1.659 ± 0.004 | 1.508 ± 0.046 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.031 ± 0.001 | 0.026 ± 0.002 | 0.038 ± 0.007 | 7 | 0.145 ± 0.005 | 0.066 ± 0.007 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.263 ± 0.023 | 0.283 ± 0.028 | 0.317 ± 0.031 | 7 | 2.081 ± 0.009 | 0.965 ± 0.080 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `1024x64` | 0.024 ± 0.001 | 0.024 ± 0.000 | 0.025 ± 0.002 | 1 | 0.053 ± 0.001 | 0.110 ± 0.002 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `4096x256` | 0.391 ± 0.046 | 0.440 ± 0.016 | 0.435 ± 0.006 | 1 | 0.999 ± 0.100 | 1.392 ± 0.017 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.016 ± 0.000 | 0.016 ± 0.001 | 0.017 ± 0.002 | 1 | 0.050 ± 0.002 | 0.098 ± 0.010 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.200 ± 0.009 | 0.202 ± 0.007 | 0.212 ± 0.007 | 1 | 0.467 ± 0.018 | 0.807 ± 0.027 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `1024x64` | 0.025 ± 0.001 | 0.024 ± 0.001 | 0.027 ± 0.001 | 1 | 0.053 ± 0.000 | 0.113 ± 0.003 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `4096x256` | 0.410 ± 0.049 | 0.453 ± 0.010 | 0.453 ± 0.014 | 1 | 1.020 ± 0.098 | 1.371 ± 0.029 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.016 ± 0.001 | 0.016 ± 0.001 | 0.017 ± 0.001 | 1 | 0.050 ± 0.001 | 0.100 ± 0.004 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.206 ± 0.010 | 0.209 ± 0.008 | 0.216 ± 0.007 | 1 | 0.463 ± 0.005 | 0.826 ± 0.026 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.040 ± 0.005 | 0.040 ± 0.003 | 0.186 ± 0.006 | 9 | 0.071 ± 0.001 | 0.190 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.631 ± 0.093 | 0.639 ± 0.093 | 1.799 ± 0.038 | 9 | 0.855 ± 0.010 | 2.935 ± 0.155 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.030 ± 0.002 | 0.031 ± 0.002 | 0.107 ± 0.004 | 9 | 0.041 ± 0.001 | 0.221 ± 0.033 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.280 ± 0.018 | 0.264 ± 0.025 | 1.065 ± 0.022 | 9 | 0.352 ± 0.003 | 2.182 ± 0.128 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.044 ± 0.002 | 0.040 ± 0.001 | 0.068 ± 0.003 | 9 | 0.084 ± 0.000 | 0.131 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.837 ± 0.093 | 0.805 ± 0.026 | 1.333 ± 0.009 | 9 | 1.655 ± 0.009 | 1.962 ± 0.062 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.038 ± 0.001 | 0.038 ± 0.001 | 0.104 ± 0.007 | 9 | 0.081 ± 0.001 | 0.082 ± 0.032 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.512 ± 0.017 | 0.459 ± 0.007 | 0.860 ± 0.009 | 9 | 0.546 ± 0.047 | 1.629 ± 0.229 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `1024x64` | 0.076 ± 0.002 | 0.077 ± 0.003 | 0.077 ± 0.001 | 1 | 0.115 ± 0.001 | 0.205 ± 0.003 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `4096x256` | 1.248 ± 0.045 | 1.275 ± 0.018 | 1.289 ± 0.055 | 1 | 2.069 ± 0.102 | 2.771 ± 0.035 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.038 ± 0.001 | 0.038 ± 0.002 | 0.039 ± 0.001 | 1 | 0.088 ± 0.002 | 0.131 ± 0.009 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 0.556 ± 0.007 | 0.549 ± 0.005 | 0.571 ± 0.009 | 1 | 0.843 ± 0.014 | 1.513 ± 0.042 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.610 ± 0.004 | 0.621 ± 0.003 | 0.610 ± 0.009 | 43 | 0.257 ± 0.002 | 0.126 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 9.451 ± 0.121 | 9.864 ± 0.091 | 9.914 ± 0.604 | 49 | 4.522 ± 0.040 | 1.396 ± 0.034 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.421 ± 0.007 | 0.437 ± 0.022 | 0.428 ± 0.037 | 43 | 0.152 ± 0.001 | 0.104 ± 0.018 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 5.464 ± 0.017 | 5.698 ± 0.133 | 5.647 ± 0.122 | 49 | 2.405 ± 0.071 | 0.799 ± 0.019 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.609 ± 0.002 | 0.627 ± 0.005 | 0.611 ± 0.008 | 43 | 0.309 ± 0.003 | 0.138 ± 0.005 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 9.888 ± 0.082 | 9.999 ± 0.164 | 10.086 ± 0.175 | 49 | 5.804 ± 0.276 | 1.650 ± 0.010 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.448 ± 0.002 | 0.459 ± 0.004 | 0.451 ± 0.009 | 43 | 0.218 ± 0.002 | 0.113 ± 0.017 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 5.707 ± 0.012 | 5.849 ± 0.238 | 5.845 ± 0.039 | 49 | 2.437 ± 0.012 | 0.943 ± 0.031 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 1 | `33554432` | 45.257 ± 0.408 | - | unsupported | - | 44.045 ± 0.176 | - | 44.849 ± 0.340 | 47.040 ± 0.431 |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 23.442 ± 0.466 | - | unsupported | - | 23.551 ± 0.520 | - | 44.654 ± 0.255 | 23.963 ± 0.170 |
| cpu/output_reuse | `conj_into` | - | c64 | 1 | `16777216` | 34.968 ± 0.205 | - | unsupported | - | 29.702 ± 0.135 | - | 31.309 ± 0.138 | 31.649 ± 0.162 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 15.899 ± 0.153 | - | unsupported | - | 16.099 ± 2.248 | - | 30.856 ± 0.196 | 15.117 ± 0.164 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 1 | `33554432` | 21.418 ± 0.111 | - | unsupported | - | 29.837 ± 0.213 | - | 21.608 ± 0.314 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 15.873 ± 0.309 | - | unsupported | - | 16.264 ± 0.045 | - | 19.973 ± 0.091 | - |
| cpu/output_reuse | `div_into` | - | f64 | 1 | `33554432` | 45.616 ± 0.450 | - | unsupported | - | 44.498 ± 0.350 | - | 44.725 ± 0.364 | 46.073 ± 0.484 |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 23.209 ± 0.204 | - | unsupported | - | 23.879 ± 0.289 | - | 46.601 ± 0.544 | 24.021 ± 0.127 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 1 | `1024x1024` | 23.053 ± 0.205 | - | unsupported | - | 21.262 ± 0.231 | - | 23.718 ± 0.169 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 14.134 ± 0.168 | - | unsupported | - | 10.917 ± 0.213 | - | 12.733 ± 0.256 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 1 | `1024x1024` | 23.019 ± 0.129 | - | unsupported | - | 21.013 ± 0.168 | - | 23.377 ± 0.350 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 14.258 ± 0.124 | - | unsupported | - | 10.947 ± 0.116 | - | 12.357 ± 0.107 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 1 | `33554432` | 44.995 ± 0.306 | - | unsupported | - | 45.632 ± 0.411 | - | 46.749 ± 2.029 | 46.533 ± 0.141 |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 23.652 ± 0.168 | - | unsupported | - | 23.747 ± 1.884 | - | 43.899 ± 0.255 | 24.081 ± 0.415 |
| cpu/output_reuse | `neg_into` | - | f64 | 1 | `33554432` | 31.954 ± 0.083 | - | unsupported | - | 29.699 ± 0.123 | - | 29.380 ± 0.383 | 30.225 ± 0.217 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 15.893 ± 0.225 | - | unsupported | - | 15.939 ± 0.120 | - | 28.535 ± 0.148 | 15.633 ± 0.172 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `256x256,rhs=16` | 0.307 ± 0.006 | unsupported | unsupported | - | 0.356 ± 0.002 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `768x768,rhs=16` | 5.426 ± 0.062 | unsupported | unsupported | - | 6.277 ± 0.050 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.435 ± 0.025 | unsupported | unsupported | - | 0.330 ± 0.011 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 4.340 ± 0.037 | unsupported | unsupported | - | 3.532 ± 0.024 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 1 | `33554432` | 45.343 ± 0.805 | - | unsupported | - | 45.794 ± 0.652 | - | 45.045 ± 0.203 | 49.038 ± 1.666 |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 23.409 ± 0.390 | - | unsupported | - | 23.633 ± 0.397 | - | 44.738 ± 0.269 | 24.625 ± 1.307 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 1 | `8192x1 -> 8192x4096` | 76.370 ± 0.739 | - | 0.001 ± 0.000 | - | 74.517 ± 1.149 | 77.680 ± 1.173 | 85.488 ± 1.361 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 34.398 ± 1.108 | - | 0.001 ± 0.000 | - | 26.829 ± 0.315 | 45.177 ± 0.763 | 85.818 ± 1.056 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 1 | `33554432` | 52.504 ± 1.083 | - | 53.754 ± 0.225 | - | 54.452 ± 1.528 | 54.989 ± 2.813 | 59.318 ± 0.901 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 22.328 ± 0.274 | - | 21.349 ± 0.654 | - | 21.564 ± 0.268 | 32.012 ± 0.288 | 58.463 ± 1.042 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 1 | `8192 -> 8192x8192` | 150.962 ± 0.775 | - | 150.876 ± 0.554 | - | 152.453 ± 0.269 | 157.482 ± 2.579 | 165.237 ± 1.773 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 54.334 ± 1.007 | - | 54.259 ± 1.276 | - | 53.065 ± 0.652 | 88.272 ± 1.041 | 165.315 ± 1.681 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 1 | `8388608x2x2 -> 8388608x2` | 41.922 ± 0.220 | - | 41.862 ± 0.456 | - | 55.042 ± 0.924 | 47.597 ± 0.240 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 16.674 ± 0.122 | - | 16.401 ± 0.139 | - | 23.121 ± 0.716 | 28.548 ± 1.172 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 1 | `33554432 -> 8192x4096` | 142.272 ± 0.769 | - | 0.001 ± 0.000 | - | 87.644 ± 1.140 | 99.959 ± 0.588 | 150.955 ± 1.215 | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 33.549 ± 0.637 | - | 0.001 ± 0.000 | - | 33.267 ± 0.390 | 39.056 ± 0.630 | 151.929 ± 0.867 | - |
| cpu/structural_shape | `transpose` | - | f64 | 1 | `4096x4096` | 81.852 ± 2.763 | - | 0.001 ± 0.000 | - | 60.156 ± 0.569 | 75.649 ± 0.705 | 201.932 ± 9.209 | 87.616 ± 4.602 |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 39.503 ± 1.573 | - | 0.001 ± 0.000 | - | 61.124 ± 0.680 | 41.384 ± 0.642 | 188.785 ± 2.734 | 33.944 ± 0.573 |
| cpu/structural_shape | `tril` | - | f64 | 1 | `4096x4096` | 41.008 ± 0.250 | - | 41.566 ± 0.429 | - | 49.833 ± 0.358 | 46.556 ± 1.944 | 62.828 ± 0.560 | - |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 17.484 ± 0.077 | - | 17.534 ± 0.207 | - | 19.331 ± 0.844 | 25.789 ± 0.712 | 61.944 ± 1.811 | - |
| cpu/structural_shape | `triu` | - | f64 | 1 | `4096x4096` | 41.972 ± 0.421 | - | 41.802 ± 0.348 | - | 45.817 ± 0.653 | 46.276 ± 1.046 | 62.266 ± 2.935 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 17.624 ± 0.117 | - | 17.769 ± 0.236 | - | 16.700 ± 0.385 | 26.255 ± 0.321 | 62.123 ± 1.016 | - |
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
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 5.993018 | 374563.62 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 3.288961 | 205560.06 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 3.331515 | 208219.69 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 5.521536 | 345096.00 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 1.768834 | 110552.12 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 1.700721 | 106295.06 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 5.301374 | 331335.88 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 2.779858 | 173741.12 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 2.733465 | 170841.56 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 4.903586 | 306474.12 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 1.753154 | 109572.12 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 1.768704 | 110544.00 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 18.573261 | 1160828.81 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 18.551226 | 1159451.62 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 9.678721 | 604920.06 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 9.693778 | 605861.12 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 19.066011 | 1191625.69 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 19.114317 | 1194644.81 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 10.514840 | 657177.50 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 10.506639 | 656664.94 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.908647 | 556790.44 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 3.712920 | 232057.50 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 2.861188 | 178824.25 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 2.854518 | 178407.38 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 100.883813 | 6305238.31 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 72.222023 | 4513876.44 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 53.581177 | 3348823.56 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 53.930986 | 3370686.62 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 26.566617 | 1660413.56 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 3.144240 | 196515.00 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 3.857387 | 241086.69 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 3.837291 | 239830.69 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 152.874597 | 9554662.31 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 43.592949 | 2724559.31 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 48.735530 | 3045970.62 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 48.640155 | 3040009.69 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 10.981439 | 686339.94 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 11.278653 | 704915.81 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 246.955208 | 15434700.50 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 237.231182 | 14826948.88 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 14.045538 | 877846.12 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 14.461176 | 903823.50 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 162.276423 | 10142276.44 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 157.869079 | 9866817.44 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 11.015353 | 688459.56 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 11.317207 | 707325.44 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 242.346754 | 15146672.12 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 244.583787 | 15286486.69 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 13.905946 | 869121.62 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 14.200452 | 887528.25 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 155.127163 | 9695447.69 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 160.760336 | 10047521.00 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 5.200529 | 81258.27 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.142579 | 64727.80 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.048304 | 63254.75 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.148108 | 64814.19 |
| erf | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.189118 | 65454.97 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 3.934247 | 491780.88 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.043953 | 505494.12 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.748480 | 1093560.00 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.894584 | 1111823.00 |
| erf | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 8.677484 | 1084685.50 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.337375 | 83396.48 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.529816 | 39528.38 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.320924 | 36264.44 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.395976 | 37437.12 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.376360 | 37130.62 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.392606 | 674075.75 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.973784 | 496723.00 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.938435 | 492304.38 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.954243 | 494280.38 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.044414 | 505551.75 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.247087 | 175735.73 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.503394 | 54740.53 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.967544 | 30742.88 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.127063 | 33235.36 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.108837 | 32950.58 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.295731 | 1911966.38 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.186039 | 1023254.87 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.562030 | 570253.75 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.231061 | 528882.62 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.294783 | 536847.88 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.202790 | 96918.59 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.140158 | 64689.97 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.279707 | 19995.42 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.272703 | 19885.98 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.350770 | 21105.78 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.766933 | 845866.62 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.662410 | 457801.25 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.107089 | 263386.12 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.116969 | 264621.12 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.188654 | 273581.75 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.198619 | 112478.42 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.405398 | 131334.34 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.702152 | 104721.12 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.722576 | 105040.25 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 6.767132 | 105736.44 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.694289 | 1461786.12 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 20.075480 | 2509435.00 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 14.866670 | 1858333.75 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 14.128997 | 1766124.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 14.613062 | 1826632.75 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.518423 | 101850.36 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.294675 | 67104.30 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.065461 | 47897.83 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.027257 | 47300.89 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.093335 | 48333.36 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.361045 | 795130.62 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.733721 | 966715.12 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.923203 | 740400.38 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.670391 | 708798.88 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.034124 | 754265.50 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.719455 | 120616.48 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.642284 | 103785.69 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.852372 | 28943.31 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.831762 | 28621.28 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 7.500143 | 117189.73 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.061895 | 1882736.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.830848 | 853856.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.412115 | 426514.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.287869 | 410983.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 8.069088 | 1008636.00 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.144806 | 111637.59 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.230591 | 50477.98 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.119257 | 17488.39 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.129091 | 17642.05 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.014848 | 78357.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.152819 | 1394102.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.970936 | 496367.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.435385 | 179423.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.414467 | 176808.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.346539 | 668317.38 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.646963 | 103858.80 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.073001 | 141765.64 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.592840 | 24888.12 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.580965 | 24702.58 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.064349 | 47880.45 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.041314 | 1630164.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.691881 | 1461485.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.170129 | 646266.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.374338 | 671792.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.753136 | 969142.00 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.556194 | 102440.53 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.288488 | 98257.62 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.295022 | 35859.72 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.137224 | 33394.12 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.646479 | 88226.23 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.158810 | 1019851.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 11.255494 | 1406936.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.911848 | 363981.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.164728 | 395591.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.323577 | 665447.12 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.206201 | 190721.89 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.094860 | 63982.19 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.538160 | 86533.75 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.543504 | 86617.25 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 11.220613 | 175322.08 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 23.597781 | 2949722.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.761254 | 720156.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.687169 | 960896.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.385943 | 1048242.87 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.916910 | 1739613.75 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.072082 | 157376.28 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.668643 | 41697.55 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.086537 | 48227.14 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.120304 | 48754.75 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.818894 | 106545.22 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.640125 | 2080015.63 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.318291 | 539786.38 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.676997 | 459624.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.608693 | 451086.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 7.694028 | 961753.50 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.211687 | 128307.61 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.184968 | 65390.12 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.375743 | 52745.98 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.315829 | 51809.83 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.903477 | 60991.83 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.203132 | 2025391.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.269850 | 1158731.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.825441 | 1103180.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.945422 | 1118177.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 10.976653 | 1372081.62 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.289727 | 113901.98 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.435107 | 84923.55 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.520145 | 55002.27 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.295779 | 51496.55 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.405257 | 100082.14 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 12.890716 | 1611339.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.707599 | 838449.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.710937 | 588867.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.766948 | 595868.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.887550 | 860943.75 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.305257 | 207894.64 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 9.438689 | 147479.52 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.469225 | 147956.64 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 13.114300 | 204910.94 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 36.635215 | 4579401.88 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 17.635139 | 2204392.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 17.672662 | 2209082.75 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 20.128509 | 2516063.62 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 17.236947 | 269327.30 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.883245 | 76300.70 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.888957 | 76389.95 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 8.637239 | 134956.86 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 20.273929 | 2534241.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.303699 | 1037962.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.333252 | 1041656.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 12.077727 | 1509715.88 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.482388 | 148162.31 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 7.460596 | 116571.81 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 7.492283 | 117066.92 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.806599 | 90728.11 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 23.006400 | 2875800.00 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 15.657830 | 1957228.75 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 15.826795 | 1978349.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 16.976021 | 2122002.62 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.934144 | 186471.00 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.097194 | 95268.66 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.906202 | 92284.41 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 9.327206 | 145737.59 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.014068 | 1751758.50 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.689083 | 1086135.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.007181 | 1125897.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 11.075474 | 1384434.25 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.241789 | 19402.95 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.572674 | 8948.03 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.609743 | 9527.23 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.643813 | 10059.58 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.666611 | 10415.80 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.752053 | 219006.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.247065 | 155883.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.263027 | 157878.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.264226 | 158028.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 1.260022 | 157502.75 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.445632 | 38213.00 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.655349 | 10239.83 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.765508 | 11961.06 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.831125 | 12986.33 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.814529 | 12727.02 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.216820 | 152102.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.432759 | 54094.88 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.521110 | 65138.75 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.538349 | 67293.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.559238 | 69904.75 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.618604 | 40915.69 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.386205 | 6034.45 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.586238 | 9159.97 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.612780 | 9574.69 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.649279 | 10144.98 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.491261 | 186407.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.727704 | 215963.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.289238 | 161154.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.292004 | 161500.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 1.319690 | 164961.25 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 0.775822 | 12122.22 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.569999 | 8906.23 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.725458 | 11335.28 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.785286 | 12270.09 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.833300 | 13020.31 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.843788 | 105473.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.797713 | 99714.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.718120 | 89765.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.742268 | 92783.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.758227 | 94778.38 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.995738 | 109308.41 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.527727 | 55120.73 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.958438 | 14975.59 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.960577 | 15009.02 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.842136 | 60033.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.005798 | 1750724.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.327635 | 790954.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.804715 | 350589.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.802620 | 350327.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.100139 | 512517.38 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.010642 | 78291.28 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.129017 | 64515.89 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.860706 | 13448.53 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.872070 | 13626.09 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.604409 | 40693.89 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.180572 | 1147571.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.096601 | 637075.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.261594 | 157699.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.283587 | 160448.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.721620 | 340202.50 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.284673 | 129448.02 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.756409 | 89943.89 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.104052 | 17250.81 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.114054 | 17407.09 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.786948 | 27921.06 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.067934 | 1508491.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 13.273113 | 1659139.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.893314 | 486664.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.054962 | 506870.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.999242 | 499905.25 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.235374 | 66177.72 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.284451 | 145069.55 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.952132 | 30502.06 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.644773 | 25699.58 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.463543 | 38492.86 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.718986 | 964873.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 16.647998 | 2080999.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.106086 | 263260.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.264160 | 283020.00 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.538984 | 317373.00 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.055647 | 110244.48 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.370854 | 52669.59 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.535143 | 23986.61 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.513714 | 23651.78 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.603753 | 25058.64 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.132289 | 1391536.12 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.995711 | 999463.88 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.124878 | 390609.75 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.520519 | 440064.88 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.477443 | 434680.38 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.297504 | 98398.50 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.206346 | 50099.16 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.038689 | 16229.52 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.034127 | 16158.23 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.094500 | 17101.56 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.456242 | 807030.25 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.737131 | 467141.38 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.598229 | 199778.62 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.613233 | 201654.12 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.697061 | 212132.62 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.241654 | 113150.84 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.420449 | 53444.52 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.601159 | 25018.11 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.549069 | 24204.20 |
| silu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.715752 | 26808.62 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.969673 | 1371209.12 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.160018 | 1020002.25 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.282199 | 410274.88 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.623961 | 452995.12 |
| silu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.627204 | 453400.50 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.395553 | 99930.52 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.229582 | 50462.22 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.035793 | 16184.27 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.047473 | 16366.77 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.104859 | 17263.42 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.610381 | 826297.62 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.700548 | 462568.50 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.647990 | 205998.75 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.668169 | 208521.12 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.726994 | 215874.25 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.147118 | 189798.72 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.525610 | 70712.66 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.547477 | 39804.33 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.529840 | 39528.75 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 11.885163 | 185705.67 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 23.476864 | 2934608.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.839505 | 854938.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.045304 | 630663.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.111463 | 638932.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 14.390061 | 1798757.62 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.170532 | 221414.56 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.605218 | 40706.53 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.908949 | 29827.33 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.958151 | 30596.11 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.854967 | 107108.86 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 17.452417 | 2181552.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.816951 | 352118.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.238421 | 279802.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.108964 | 263620.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 8.519632 | 1064954.00 |
| softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.364325 | 130692.58 |
| softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.344274 | 83504.28 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.794782 | 43668.47 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.573285 | 40207.58 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.372443 | 68319.42 |
| softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.694315 | 1961789.38 |
| softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 13.241723 | 1655215.38 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.695053 | 836881.62 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.440559 | 805069.88 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 10.660097 | 1332512.12 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.232800 | 81762.50 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.152139 | 80502.17 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.411291 | 37676.42 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.400881 | 37513.77 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.643626 | 103806.66 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 13.032999 | 1629124.88 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.366444 | 545805.50 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.094299 | 511787.38 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.673582 | 459197.75 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.882075 | 860259.38 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.138701 | 205292.20 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.379360 | 115302.50 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.840265 | 75629.14 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.930784 | 77043.50 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.912318 | 76754.97 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 22.165047 | 2770630.88 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 16.548813 | 2068601.62 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.986038 | 1248254.75 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.198515 | 1274814.38 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 10.314188 | 1289273.50 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.382770 | 130980.78 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.654161 | 88346.27 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.423965 | 37874.45 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.412966 | 37702.59 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.477977 | 38718.39 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 12.102989 | 1512873.62 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.746390 | 843298.75 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.450998 | 556374.75 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.393120 | 549140.00 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.569334 | 571166.75 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.047601 | 125743.77 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 16.420536 | 256570.87 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 39.050844 | 610169.44 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 39.768565 | 621383.83 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 39.041499 | 610023.42 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.171564 | 1396445.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 36.178230 | 4522278.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 75.604704 | 9450588.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 78.910135 | 9863766.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 79.308479 | 9913559.88 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.632898 | 103639.03 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.755964 | 152436.94 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 26.935819 | 420872.17 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 27.959780 | 436871.56 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 27.421277 | 428457.45 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.395937 | 799492.12 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 19.240009 | 2405001.12 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 43.713594 | 5464199.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 45.582345 | 5697793.12 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 45.174646 | 5646830.75 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.817517 | 137773.70 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 19.798927 | 309358.23 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 38.990177 | 609221.52 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 40.150512 | 627351.75 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 39.089926 | 610780.09 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.199886 | 1649985.75 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 46.430330 | 5803791.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 79.107753 | 9888469.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 79.992002 | 9999000.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 80.691555 | 10086444.38 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.213508 | 112711.06 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 13.970435 | 218288.05 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 28.641602 | 447525.03 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 29.368750 | 458886.72 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 28.874922 | 451170.66 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.546082 | 943260.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 19.499035 | 2437379.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 45.654876 | 5706859.50 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 46.795762 | 5849470.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 46.760448 | 5845056.00 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 5.696709 | 356044.31 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 4.910806 | 306925.38 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 100.431639 | 6276977.44 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 86.819366 | 5426210.38 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 5.275101 | 329693.81 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 6.962299 | 435143.69 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 56.510515 | 3531907.19 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 69.445996 | 4340374.75 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.013809 | 863.06 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001615 | 100.94 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.014142 | 883.88 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001493 | 93.31 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000118 | 7.38 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.012638 | 789.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.006469 | 404.31 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000193 | 12.06 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.013042 | 815.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.006117 | 382.31 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000453 | 28.31 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.013015 | 813.44 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.005111 | 319.44 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000352 | 22.00 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.013243 | 827.69 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.005287 | 330.44 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000071 | 4.44 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.012139 | 758.69 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003141 | 196.31 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000099 | 6.19 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.011564 | 722.75 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003262 | 203.88 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `tenferro-direct` is 14.5x faster than the slowest successful cell (`pytorch-cpu`, 25.164 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 11.4x faster than the slowest successful cell (`julia-base`, 49.611 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 12.0x faster than the slowest successful cell (`julia-base`, 49.611 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 11.1x faster than the slowest successful cell (`julia-base`, 32.482 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`julia-base`, 32.482 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`julia-base`, 51.368 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`julia-base`, 51.368 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 10.0x faster than the slowest successful cell (`julia-base`, 6.135 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`julia-base`, 6.135 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`julia-base`, 6.135 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `pytorch-cpu` is 10.6x faster than the slowest successful cell (`julia-base`, 6.444 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`julia-base`, 6.444 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`julia-base`, 6.444 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 8233.5x faster than the slowest successful cell (`julia-base`, 7.921 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 7576.5x faster than the slowest successful cell (`julia-base`, 8.637 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.023 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 17.6x faster than the slowest successful cell (`jax-cpu`, 0.027 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`jax-cpu`, 0.027 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 13.1x faster than the slowest successful cell (`jax-cpu`, 0.031 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x32x32`): `tenferro-direct` is 14.8x faster than the slowest successful cell (`jax-cpu`, 0.038 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x8x8`): `tenferro-direct` is 19.2x faster than the slowest successful cell (`jax-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x8x8`): `tenferro-trace` is 11.2x faster than the slowest successful cell (`jax-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=1, shape=`4x8x8`): `tenferro-direct` is 13.1x faster than the slowest successful cell (`jax-cpu`, 0.261 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=1, shape=`4x8x8`): `tenferro-trace` is 12.7x faster than the slowest successful cell (`jax-cpu`, 0.261 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x8x8`): `tenferro-direct` is 15.3x faster than the slowest successful cell (`jax-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x8x8`): `tenferro-trace` is 11.7x faster than the slowest successful cell (`jax-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 12.3x faster than the slowest successful cell (`jax-cpu`, 0.047 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x4x4`): `tenferro-direct` is 16.3x faster than the slowest successful cell (`jax-cpu`, 0.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x4x4`): `tenferro-trace` is 12.7x faster than the slowest successful cell (`jax-cpu`, 0.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x8x8`): `tenferro-direct` is 11.7x faster than the slowest successful cell (`jax-cpu`, 0.044 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x8x8`): `tenferro-direct` is 13.7x faster than the slowest successful cell (`jax-cpu`, 0.059 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x4x4`): `tenferro-direct` is 13.8x faster than the slowest successful cell (`jax-cpu`, 0.053 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x128x128`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`jax-cpu`, 9.995 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x128x128`): `tenferro-trace` is 10.0x faster than the slowest successful cell (`jax-cpu`, 9.995 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `pytorch-cpu` is 14.4x faster than the slowest successful cell (`jax-cpu`, 42.566 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `pytorch-cpu` is 11.9x faster than the slowest successful cell (`jax-cpu`, 14.080 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 12.1x faster than the slowest successful cell (`jax-cpu`, 14.080 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 12.2x faster than the slowest successful cell (`jax-cpu`, 14.080 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `pytorch-cpu` is 12.5x faster than the slowest successful cell (`jax-cpu`, 104.866 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 88314.4x faster than the slowest successful cell (`julia-base`, 85.488 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 79905.4x faster than the slowest successful cell (`julia-base`, 85.818 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 159067.3x faster than the slowest successful cell (`julia-base`, 150.955 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 136503.7x faster than the slowest successful cell (`julia-base`, 151.929 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 224868.5x faster than the slowest successful cell (`julia-base`, 201.932 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 191465.0x faster than the slowest successful cell (`julia-base`, 188.785 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 112.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 67.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 29.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 37.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 189.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 120.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 17431.4 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 174.3x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 14709.7 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 36.8x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 277309.4 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2773.1x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 249939.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 624.8x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 282861.4 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2828.6x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 241181.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 603.0x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 149462.9 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1494.6x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 136123.5 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 340.3x faster than the bound.
