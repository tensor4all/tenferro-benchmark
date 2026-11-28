# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261128_184023/run.yaml`
- Timestamp: `2026-11-28T18:40:23.204150+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261128_184023`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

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

- CSV: `data/results/amd-cpu/cpu/public_api/20261128_184023/cpu_public_api_t1_20261128_184023.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261128_184023/cpu_public_api_t4_20261128_184023.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 1 | `448x448` | 1.593 ± 0.011 | - | 1.617 ± 0.097 | 3.994 ± 0.065 | 2.307 ± 0.034 | 2.188 ± 1.489 | - |
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 1.047 ± 0.010 | - | 1.072 ± 0.018 | 1.644 ± 0.021 | 2.199 ± 1.004 | 1.565 ± 0.072 | - |
| cpu/complex | `conj` | c64 | 1 | `16777216` | 95.215 ± 0.731 | - | 95.629 ± 0.986 | 93.448 ± 1.022 | 91.387 ± 1.136 | 106.213 ± 1.122 | 117.174 ± 3.040 |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 30.654 ± 0.523 | - | 30.205 ± 0.189 | 31.166 ± 7.701 | 50.141 ± 1.136 | 104.478 ± 1.255 | 55.004 ± 0.656 |
| cpu/complex | `div` | c64 | 1 | `8388608` | 72.816 ± 0.353 | - | 71.765 ± 0.850 | 72.577 ± 0.576 | 68.929 ± 1.184 | 92.515 ± 2.681 | 98.252 ± 0.989 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 27.821 ± 0.395 | - | 27.634 ± 0.341 | 25.198 ± 0.266 | 36.455 ± 1.436 | 88.291 ± 0.953 | 44.735 ± 1.090 |
| cpu/complex | `dot_general` | c64 | 1 | `640x640` | 17.675 ± 0.155 | - | 17.776 ± 0.108 | 39.032 ± 0.467 | 48.995 ± 0.238 | 24.134 ± 0.108 | - |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 9.563 ± 0.126 | - | 9.715 ± 0.062 | 22.908 ± 0.456 | 21.193 ± 0.203 | 11.767 ± 0.176 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 1 | `640x640` | 17.709 ± 0.091 | - | unsupported | 39.576 ± 0.581 | 54.255 ± 0.907 | 24.442 ± 3.551 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 9.613 ± 0.195 | - | unsupported | 23.299 ± 0.403 | 21.643 ± 0.966 | 14.617 ± 3.371 | - |
| cpu/complex | `eig` | c64 | 1 | `112x112` | 4.158 ± 0.057 | - | 4.157 ± 0.051 | 8.035 ± 0.096 | 8.002 ± 0.103 | 8.052 ± 0.096 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 5.031 ± 0.060 | - | 5.097 ± 0.094 | 8.249 ± 0.439 | 10.769 ± 0.381 | 10.102 ± 0.040 | - |
| cpu/complex | `exp` | c64 | 1 | `4194304` | 50.002 ± 0.438 | - | 50.624 ± 0.247 | 76.279 ± 0.596 | 63.928 ± 0.755 | 59.835 ± 14.135 | 56.470 ± 0.709 |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 19.334 ± 0.298 | - | 19.515 ± 0.570 | 29.369 ± 0.225 | 33.151 ± 0.170 | 58.429 ± 12.629 | 26.129 ± 9.879 |
| cpu/complex | `log` | c64 | 1 | `4194304` | 65.011 ± 0.813 | - | 65.264 ± 0.733 | 96.318 ± 1.069 | 111.139 ± 0.757 | 87.739 ± 0.939 | 95.162 ± 12.947 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 31.934 ± 3.450 | - | 29.986 ± 0.174 | 40.268 ± 0.609 | 46.048 ± 0.410 | 91.352 ± 5.480 | 36.232 ± 15.169 |
| cpu/complex | `mul` | c64 | 1 | `8388608` | 50.644 ± 1.127 | - | 48.967 ± 0.726 | 52.893 ± 0.912 | 54.397 ± 0.258 | 58.445 ± 0.967 | 64.793 ± 0.769 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 17.756 ± 0.829 | - | 18.186 ± 0.240 | 19.191 ± 0.096 | 28.310 ± 0.371 | 57.763 ± 0.528 | 31.263 ± 1.310 |
| cpu/complex | `norm_fro` | c64 | 1 | `2048x1536` | 1.379 ± 0.026 | - | 11.714 ± 0.050 | 12.372 ± 0.106 | 13.049 ± 0.212 | 3.188 ± 0.009 | - |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 1.124 ± 0.030 | - | 5.906 ± 0.054 | 6.382 ± 0.083 | 3.017 ± 0.097 | 3.224 ± 0.031 | - |
| cpu/complex | `qr` | c64 | 1 | `256x256` | 3.207 ± 0.015 | - | 3.246 ± 0.041 | 7.130 ± 0.125 | 4.459 ± 0.079 | 5.387 ± 0.041 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 2.097 ± 0.083 | - | 2.078 ± 0.045 | 4.010 ± 0.078 | 4.234 ± 0.066 | 4.942 ± 1.460 | - |
| cpu/complex | `solve` | c64 | 1 | `384x384,rhs=8` | 1.948 ± 0.031 | - | 2.005 ± 0.048 | 4.184 ± 0.093 | 2.749 ± 0.018 | 2.641 ± 0.023 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 1.428 ± 0.030 | - | 1.410 ± 0.013 | 2.314 ± 0.031 | 2.395 ± 0.859 | 1.800 ± 0.025 | - |
| cpu/complex | `svd` | c64 | 1 | `160x160` | 3.068 ± 0.058 | - | 3.065 ± 0.018 | 5.563 ± 0.039 | 3.222 ± 0.032 | 3.480 ± 3.971 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 3.107 ± 0.106 | - | 3.060 ± 0.033 | 3.902 ± 0.011 | 3.548 ± 0.008 | 3.639 ± 0.365 | - |
| cpu/complex | `tensordot` | c64 | 1 | `640x640` | 17.590 ± 0.169 | - | 17.916 ± 0.118 | 39.480 ± 0.601 | 48.860 ± 0.735 | 22.286 ± 0.097 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 9.602 ± 0.126 | - | 9.666 ± 0.188 | 23.356 ± 0.696 | 21.343 ± 0.102 | 10.816 ± 0.181 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 1 | `1024x1024` | 18.844 ± 0.150 | - | unsupported | 39.439 ± 0.521 | 37.221 ± 0.356 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 10.758 ± 0.099 | - | unsupported | 20.077 ± 3.963 | 19.698 ± 0.456 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 1 | `33554432` | 90.627 ± 4.941 | - | 86.781 ± 0.617 | 88.891 ± 1.270 | 96.507 ± 1.682 | 106.989 ± 43.449 | 155.333 ± 1.483 |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 30.912 ± 0.711 | - | 30.098 ± 0.366 | 30.018 ± 0.566 | 50.737 ± 0.883 | 110.780 ± 24.590 | 71.386 ± 11.980 |
| cpu/elementwise_reduction | `add` | f64 | 1 | `33554432` | 95.162 ± 0.696 | - | 93.891 ± 0.763 | 101.428 ± 0.896 | 104.882 ± 0.425 | 112.559 ± 7.753 | 171.177 ± 9.249 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 34.034 ± 0.918 | - | 33.512 ± 1.116 | 33.737 ± 1.389 | 55.627 ± 1.308 | 113.458 ± 1.406 | 74.717 ± 1.275 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 1 | `4194304` | 9.247 ± 0.065 | - | 29.634 ± 0.332 | 50.546 ± 0.326 | 35.193 ± 0.101 | 47.095 ± 11.192 | 50.746 ± 9.819 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 5.962 ± 0.106 | - | 16.046 ± 0.093 | 24.060 ± 0.790 | 17.152 ± 0.455 | 48.038 ± 12.136 | 22.182 ± 11.235 |
| cpu/elementwise_reduction | `clamp` | f64 | 1 | `8388608` | 7.857 ± 0.393 | - | 7.481 ± 0.357 | 26.647 ± 0.137 | 33.173 ± 0.920 | 32.899 ± 8.499 | 51.721 ± 8.829 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 6.298 ± 0.043 | - | 7.657 ± 1.048 | 9.998 ± 0.154 | 16.654 ± 1.154 | 35.445 ± 11.565 | 16.179 ± 16.639 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 1 | `33554432` | 15.527 ± 0.500 | - | 15.416 ± 1.744 | 33.161 ± 0.277 | 31.308 ± 1.981 | 15.539 ± 0.829 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 13.763 ± 0.617 | - | 15.679 ± 7.042 | 15.499 ± 0.520 | 20.036 ± 0.561 | 16.337 ± 0.703 | - |
| cpu/elementwise_reduction | `cos` | f64 | 1 | `8388608` | 8.706 ± 0.054 | - | 8.762 ± 0.049 | 41.092 ± 0.595 | 85.207 ± 1.525 | 56.326 ± 9.071 | 58.415 ± 9.312 |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 3.714 ± 0.090 | - | 3.713 ± 0.065 | 15.717 ± 0.487 | 44.311 ± 0.605 | 59.897 ± 11.666 | 21.717 ± 15.283 |
| cpu/elementwise_reduction | `div` | f64 | 1 | `33554432` | 96.182 ± 0.561 | - | 96.246 ± 0.533 | 99.398 ± 4.656 | 104.829 ± 2.879 | 114.669 ± 42.983 | 175.170 ± 2.011 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 32.672 ± 0.739 | - | 32.405 ± 0.652 | 32.638 ± 0.974 | 56.375 ± 2.144 | 114.357 ± 1.045 | 76.698 ± 4.178 |
| cpu/elementwise_reduction | `exp` | f64 | 1 | `8388608` | 4.581 ± 0.058 | - | 4.624 ± 0.175 | 32.489 ± 0.319 | 27.094 ± 0.229 | 42.046 ± 12.651 | 45.006 ± 12.822 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 3.481 ± 0.040 | - | 3.324 ± 0.152 | 13.677 ± 0.208 | 15.059 ± 0.556 | 46.165 ± 16.115 | 19.302 ± 19.071 |
| cpu/elementwise_reduction | `expm1` | f64 | 1 | `4194304` | 6.420 ± 0.052 | - | 6.434 ± 0.031 | 16.466 ± 0.166 | 15.900 ± 0.099 | 24.696 ± 9.022 | 26.115 ± 11.321 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 2.639 ± 0.037 | - | 2.667 ± 0.015 | 5.752 ± 0.244 | 8.131 ± 0.110 | 25.700 ± 0.699 | 11.389 ± 12.529 |
| cpu/elementwise_reduction | `log` | f64 | 1 | `8388608` | 8.719 ± 0.085 | - | 8.712 ± 0.074 | 36.961 ± 0.187 | 48.435 ± 0.739 | 48.666 ± 11.933 | 65.060 ± 14.733 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 3.947 ± 0.027 | - | 3.978 ± 0.046 | 12.993 ± 0.557 | 23.243 ± 0.076 | 52.449 ± 15.430 | 22.292 ± 19.286 |
| cpu/elementwise_reduction | `log1p` | f64 | 1 | `4194304` | 4.473 ± 0.014 | - | 4.432 ± 0.049 | 17.121 ± 0.295 | 23.013 ± 0.240 | 28.224 ± 9.840 | 29.617 ± 9.704 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 2.111 ± 0.013 | - | 2.153 ± 0.015 | 5.827 ± 0.155 | 11.931 ± 0.216 | 29.262 ± 0.462 | 12.606 ± 12.938 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 1 | `1024x64` | 0.166 ± 0.003 | 0.173 ± 0.004 | unsupported | unsupported | 0.330 ± 0.008 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.163 ± 0.006 | 0.178 ± 0.003 | unsupported | unsupported | 0.238 ± 0.027 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 1 | `33554432` | 104.100 ± 2.086 | - | 103.956 ± 4.045 | 101.634 ± 2.158 | 106.347 ± 1.786 | 119.944 ± 1.164 | 175.210 ± 3.590 |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 35.701 ± 0.719 | - | 35.587 ± 0.776 | 33.618 ± 0.927 | 55.851 ± 0.607 | 124.075 ± 23.459 | 78.035 ± 4.552 |
| cpu/elementwise_reduction | `minimum` | f64 | 1 | `33554432` | 103.083 ± 1.085 | - | 99.273 ± 0.625 | 99.901 ± 4.820 | 106.571 ± 1.271 | 120.867 ± 2.514 | 175.081 ± 0.725 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 35.810 ± 0.244 | - | 35.621 ± 0.366 | 33.160 ± 0.634 | 56.829 ± 1.086 | 123.605 ± 44.720 | 78.390 ± 1.602 |
| cpu/elementwise_reduction | `mul` | f64 | 1 | `33554432` | 98.779 ± 8.486 | - | 96.650 ± 2.619 | 100.177 ± 0.533 | 107.353 ± 1.194 | 113.838 ± 12.023 | 175.938 ± 2.712 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 34.078 ± 0.572 | - | 32.277 ± 0.470 | 32.666 ± 1.065 | 55.315 ± 0.339 | 115.704 ± 8.023 | 73.948 ± 2.133 |
| cpu/elementwise_reduction | `neg` | f64 | 1 | `33554432` | 91.179 ± 1.059 | - | 94.254 ± 0.728 | 89.834 ± 0.623 | 93.952 ± 1.971 | 104.096 ± 10.308 | 154.176 ± 1.394 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 30.525 ± 0.376 | - | 30.462 ± 0.463 | 29.765 ± 1.214 | 51.551 ± 2.649 | 109.493 ± 0.891 | 67.829 ± 1.533 |
| cpu/elementwise_reduction | `pow` | f64 | 1 | `4194304` | 35.487 ± 0.312 | - | 35.279 ± 0.504 | 27.468 ± 0.849 | 49.655 ± 1.010 | 99.990 ± 0.424 | 74.301 ± 14.547 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 16.227 ± 0.098 | - | 15.880 ± 0.199 | 10.370 ± 0.146 | 24.436 ± 0.316 | 103.040 ± 0.479 | 30.517 ± 17.326 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 1 | `8192x4096` | 11.174 ± 0.083 | - | 11.090 ± 0.148 | 9.435 ± 0.120 | 49.870 ± 0.751 | 12.365 ± 0.320 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 5.816 ± 0.363 | - | 5.780 ± 0.262 | 7.551 ± 0.344 | 25.342 ± 0.394 | 12.592 ± 0.481 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 1 | `2048x2048` | 1.419 ± 0.026 | - | 1.439 ± 0.016 | 23.861 ± 0.386 | 1.409 ± 0.062 | 1.304 ± 0.056 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 0.617 ± 0.018 | - | 0.603 ± 0.024 | 12.010 ± 2.688 | 0.785 ± 0.017 | 1.259 ± 0.368 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 1 | `2048x2048` | 1.262 ± 0.035 | - | 1.245 ± 0.028 | 2.106 ± 0.012 | 3.297 ± 0.034 | 0.910 ± 0.043 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 0.496 ± 0.064 | - | 0.572 ± 0.033 | 1.142 ± 0.024 | 2.503 ± 0.800 | 1.007 ± 0.091 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 1 | `8192x4096` | 10.469 ± 0.034 | - | 10.341 ± 0.036 | 9.449 ± 0.162 | 50.712 ± 1.923 | 12.286 ± 0.299 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 5.649 ± 0.118 | - | 5.847 ± 0.121 | 7.007 ± 0.429 | 24.772 ± 0.253 | 12.558 ± 0.223 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 1 | `2048x2048` | 1.348 ± 0.019 | - | 1.326 ± 0.012 | 23.271 ± 0.184 | 1.498 ± 0.024 | 1.307 ± 0.216 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 0.600 ± 0.013 | - | 0.603 ± 0.020 | 10.334 ± 0.144 | 0.847 ± 0.026 | 1.359 ± 0.085 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 1 | `4096x4096` | 6.810 ± 0.201 | - | 6.974 ± 0.166 | 8.406 ± 0.043 | 12.812 ± 0.237 | 5.895 ± 0.164 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 3.278 ± 0.110 | - | 3.210 ± 0.118 | 4.367 ± 0.056 | 6.991 ± 3.257 | 5.922 ± 0.136 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 1 | `8192x4096` | 7.050 ± 0.217 | - | 7.017 ± 0.621 | 6.518 ± 0.082 | 24.260 ± 0.253 | 6.858 ± 0.227 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 6.309 ± 0.224 | - | 7.094 ± 0.417 | 6.130 ± 0.166 | 12.729 ± 0.357 | 7.823 ± 0.346 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 1 | `2048x2048` | 0.787 ± 0.032 | - | 0.801 ± 0.067 | 2.345 ± 0.061 | 1.361 ± 0.011 | 0.761 ± 0.058 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.376 ± 0.036 | - | 0.342 ± 0.068 | 1.143 ± 0.136 | 1.170 ± 0.626 | 0.779 ± 0.063 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 1 | `2048x2048` | 1.089 ± 0.020 | - | 0.872 ± 0.037 | 0.788 ± 0.073 | 1.120 ± 0.009 | 0.903 ± 0.098 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 0.629 ± 0.015 | - | 0.695 ± 0.046 | 0.295 ± 0.028 | 0.833 ± 0.015 | 0.899 ± 0.028 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 1 | `8192x4096` | 6.781 ± 0.264 | - | 6.650 ± 0.142 | 6.808 ± 0.273 | 19.425 ± 0.132 | 7.097 ± 0.369 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 6.267 ± 0.148 | - | 6.257 ± 0.075 | 6.330 ± 0.056 | 10.581 ± 0.341 | 7.969 ± 0.445 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 1 | `2048x2048` | 0.826 ± 0.023 | - | 0.764 ± 0.025 | 2.332 ± 0.027 | 1.336 ± 0.016 | 0.802 ± 0.424 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 0.315 ± 0.064 | - | 0.349 ± 0.083 | 1.047 ± 0.056 | 0.778 ± 0.028 | 0.665 ± 0.101 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 1 | `2048x2048` | 1.084 ± 0.028 | - | 0.858 ± 0.036 | 0.702 ± 0.032 | 1.046 ± 0.069 | 0.877 ± 0.049 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 0.642 ± 0.038 | - | 0.656 ± 0.028 | 0.457 ± 0.074 | 0.747 ± 0.025 | 0.846 ± 0.026 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 1 | `2048x2048` | 0.793 ± 0.028 | 0.769 ± 0.011 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 0.298 ± 0.047 | 0.251 ± 0.023 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 1 | `8388608` | 22.369 ± 0.731 | - | 27.115 ± 0.298 | 42.976 ± 0.135 | 53.179 ± 0.711 | 52.529 ± 15.793 | 65.435 ± 8.795 |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 9.642 ± 0.138 | - | 9.553 ± 0.153 | 17.365 ± 0.304 | 26.206 ± 0.813 | 58.675 ± 15.213 | 31.892 ± 11.854 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 1 | `33554432` | 88.104 ± 0.929 | - | 88.047 ± 1.378 | 101.980 ± 1.182 | 147.642 ± 3.245 | 191.074 ± 1.609 | 187.257 ± 7.090 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 30.063 ± 0.432 | - | 29.887 ± 0.235 | 32.308 ± 0.758 | 78.107 ± 1.329 | 199.758 ± 1.770 | 83.566 ± 39.856 |
| cpu/elementwise_reduction | `select` | f64 | 1 | `33554432` | 99.816 ± 0.221 | - | 97.813 ± 1.140 | 115.704 ± 1.648 | 122.131 ± 1.935 | 118.759 ± 35.248 | - |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 34.799 ± 0.419 | - | 33.595 ± 0.631 | 38.914 ± 0.942 | 60.222 ± 0.234 | 123.065 ± 1.871 | - |
| cpu/elementwise_reduction | `sign` | f64 | 1 | `33554432` | 94.102 ± 1.372 | - | 91.178 ± 1.098 | 98.041 ± 1.236 | 100.595 ± 3.076 | 110.536 ± 1.882 | 157.919 ± 1.075 |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 31.068 ± 0.626 | - | 30.607 ± 0.104 | 32.699 ± 1.134 | 52.832 ± 1.307 | 117.737 ± 1.557 | 68.094 ± 1.416 |
| cpu/elementwise_reduction | `sin` | f64 | 1 | `8388608` | 6.571 ± 0.020 | - | 6.706 ± 0.146 | 41.632 ± 0.263 | 85.710 ± 1.155 | 47.275 ± 14.648 | 56.387 ± 9.130 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 3.288 ± 0.189 | - | 3.171 ± 0.104 | 16.281 ± 0.322 | 44.329 ± 0.543 | 60.218 ± 12.769 | 30.218 ± 11.031 |
| cpu/elementwise_reduction | `sqrt` | f64 | 1 | `33554432` | 90.145 ± 0.754 | - | 88.672 ± 4.723 | 138.245 ± 0.618 | 96.851 ± 1.639 | 155.267 ± 2.411 | 155.822 ± 27.273 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 30.401 ± 0.699 | - | 30.229 ± 1.090 | 47.231 ± 0.513 | 50.547 ± 0.555 | 164.294 ± 3.488 | 72.271 ± 0.996 |
| cpu/elementwise_reduction | `sub` | f64 | 1 | `33554432` | 95.662 ± 0.552 | - | 95.230 ± 1.101 | 101.036 ± 0.273 | 107.473 ± 0.924 | 112.844 ± 1.068 | 173.644 ± 30.936 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 34.595 ± 0.701 | - | 33.014 ± 0.484 | 33.106 ± 1.029 | 55.776 ± 0.718 | 113.467 ± 1.303 | 74.325 ± 4.965 |
| cpu/elementwise_reduction | `tanh` | f64 | 1 | `8388608` | 15.815 ± 0.122 | - | 15.856 ± 0.167 | 53.227 ± 0.263 | 26.651 ± 0.351 | 53.292 ± 13.419 | 57.240 ± 13.692 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 10.080 ± 0.411 | - | 9.370 ± 0.812 | 20.900 ± 0.243 | 14.556 ± 2.847 | 56.484 ± 14.842 | 23.948 ± 17.070 |
| cpu/elementwise_reduction | `where_select` | f64 | 1 | `33554432` | 96.452 ± 1.506 | 96.801 ± 1.023 | unsupported | 114.822 ± 1.605 | 122.932 ± 9.772 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 34.043 ± 0.643 | 33.736 ± 0.411 | unsupported | 39.073 ± 1.129 | 60.780 ± 1.072 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 1 | `1048576+1048576` | 0.616 ± 0.048 | - | 0.613 ± 0.031 | 0.696 ± 0.040 | 0.722 ± 0.033 | 5.796 ± 2.517 | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 0.251 ± 0.062 | - | 0.251 ± 0.060 | 0.295 ± 0.054 | 0.778 ± 0.077 | 6.284 ± 2.678 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 1 | `4194304 -> 2097152` | 0.685 ± 0.175 | - | 0.653 ± 0.054 | 0.582 ± 0.040 | 0.597 ± 0.015 | 5.957 ± 2.550 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 0.284 ± 0.127 | - | 0.308 ± 0.077 | 0.272 ± 0.070 | 0.438 ± 0.197 | 1.263 ± 1.245 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 1 | `2097152` | 0.932 ± 0.039 | - | unsupported | 1.030 ± 0.119 | 0.948 ± 0.106 | 6.016 ± 7.706 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 0.566 ± 0.071 | - | unsupported | 0.758 ± 0.136 | 0.898 ± 0.106 | 4.196 ± 8.039 | - |
| cpu/indexing_layout | `gather` | f64 | 1 | `262144` | 0.192 ± 0.019 | - | 0.231 ± 0.014 | 0.416 ± 0.033 | 0.207 ± 0.009 | 0.859 ± 0.092 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.180 ± 0.032 | - | 0.215 ± 0.021 | 0.193 ± 0.004 | 0.140 ± 0.072 | 0.910 ± 0.102 | - |
| cpu/indexing_layout | `pad` | f64 | 1 | `2097152` | 0.629 ± 0.027 | - | 0.630 ± 0.067 | 0.892 ± 0.024 | 0.708 ± 0.029 | - | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 0.268 ± 0.178 | - | 0.296 ± 0.097 | 0.457 ± 0.047 | 0.660 ± 0.027 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 1 | `2097152` | 0.603 ± 0.040 | - | 0.602 ± 0.061 | 0.600 ± 0.063 | 0.604 ± 0.023 | 0.907 ± 10.662 | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 0.274 ± 0.071 | - | 0.249 ± 0.089 | 0.263 ± 0.071 | 0.513 ± 0.031 | 6.639 ± 8.592 | - |
| cpu/indexing_layout | `scatter` | f64 | 1 | `262144` | 0.430 ± 0.015 | - | 0.491 ± 0.023 | 0.268 ± 0.069 | 0.204 ± 0.015 | 0.987 ± 0.122 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 0.697 ± 0.018 | - | 0.711 ± 0.024 | 0.291 ± 0.050 | 0.229 ± 0.027 | 1.105 ± 0.101 | - |
| cpu/indexing_layout | `slice` | f64 | 1 | `4194304 -> 2096128` | 1.241 ± 0.135 | - | 0.001 ± 0.000 | 1.398 ± 0.167 | 1.005 ± 0.062 | 7.488 ± 12.893 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 0.665 ± 0.036 | - | 0.002 ± 0.000 | 1.140 ± 0.123 | 0.946 ± 0.067 | 7.952 ± 1.994 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x2x2` | 0.050 ± 0.000 | - | 0.049 ± 0.000 | 0.045 ± 0.000 | 0.064 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x4x4` | 0.088 ± 0.000 | - | 0.088 ± 0.001 | 0.065 ± 0.000 | 0.099 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x8x8` | 0.195 ± 0.002 | - | 0.181 ± 0.001 | 0.168 ± 0.010 | 0.191 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x128x128` | 0.027 ± 0.000 | - | 0.028 ± 0.001 | 0.112 ± 0.001 | 0.073 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x32x32` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x128x128` | 0.213 ± 0.007 | - | 0.215 ± 0.008 | 0.884 ± 0.012 | 0.489 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x32x32` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.022 ± 0.000 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.051 ± 0.000 | - | 0.068 ± 0.002 | 0.050 ± 0.010 | 0.063 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.089 ± 0.001 | - | 0.113 ± 0.001 | 0.076 ± 0.000 | 0.105 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.072 ± 0.000 | - | 0.079 ± 0.000 | 0.189 ± 0.007 | 0.226 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.041 ± 0.001 | - | 0.044 ± 0.000 | 0.100 ± 0.001 | 0.080 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.127 ± 0.007 | - | 0.117 ± 0.002 | 0.810 ± 0.005 | 0.828 ± 0.234 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.016 ± 0.000 | - | 0.016 ± 0.000 | 0.030 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x2x2` | 0.294 ± 0.008 | - | 0.301 ± 0.009 | 0.440 ± 0.013 | 0.554 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x4x4` | 1.549 ± 0.009 | - | 1.525 ± 0.021 | 1.458 ± 0.023 | 1.885 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x8x8` | 4.756 ± 0.032 | - | 4.722 ± 0.024 | 4.513 ± 0.026 | 6.453 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x128x128` | 1.243 ± 0.018 | - | 1.243 ± 0.015 | 2.233 ± 0.032 | 1.725 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x32x32` | 0.065 ± 0.000 | - | 0.066 ± 0.000 | 0.073 ± 0.002 | 0.108 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.004 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | 0.018 ± 0.001 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.006 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x8x8` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | 0.022 ± 0.001 | 0.045 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x128x128` | 9.998 ± 0.062 | - | 9.900 ± 0.061 | 17.426 ± 0.192 | 13.898 ± 0.385 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x32x32` | 0.517 ± 0.015 | - | 0.521 ± 0.008 | 0.562 ± 0.010 | 0.664 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x4x4` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.015 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x8x8` | 0.038 ± 0.000 | - | 0.039 ± 0.000 | 0.039 ± 0.010 | 0.072 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.141 ± 0.000 | - | 0.141 ± 0.000 | 0.631 ± 0.012 | 0.581 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 0.567 ± 0.022 | - | 0.571 ± 0.009 | 1.487 ± 0.006 | 1.567 ± 0.059 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 1.635 ± 0.018 | - | 1.630 ± 0.016 | 5.809 ± 0.028 | 4.327 ± 0.084 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 1.236 ± 0.007 | - | 1.287 ± 0.311 | 1.445 ± 0.012 | 2.986 ± 0.999 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.068 ± 0.001 | - | 0.085 ± 0.001 | 0.094 ± 0.002 | 0.101 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.007 ± 0.002 | - | 0.010 ± 0.000 | 0.009 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.008 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.016 ± 0.000 | - | 0.020 ± 0.000 | 0.017 ± 0.000 | 0.037 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.020 ± 0.000 | - | 0.026 ± 0.000 | 0.022 ± 0.000 | 0.037 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 3.976 ± 0.024 | - | 3.933 ± 0.051 | 11.678 ± 0.453 | 15.986 ± 9.993 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.204 ± 0.005 | - | 0.204 ± 0.003 | 0.745 ± 0.009 | 0.956 ± 0.070 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.014 ± 0.000 | - | 0.018 ± 0.002 | 0.016 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.040 ± 0.001 | - | 0.049 ± 0.002 | 0.039 ± 0.000 | 0.062 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x2x2` | 0.271 ± 0.008 | - | 0.277 ± 0.010 | 0.251 ± 0.010 | 0.235 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x4x4` | 1.313 ± 0.013 | - | 1.317 ± 0.011 | 1.261 ± 0.008 | 1.271 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x8x8` | 4.264 ± 0.048 | - | 4.282 ± 0.031 | 3.868 ± 0.031 | 4.307 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x128x128` | 0.970 ± 0.010 | - | 0.972 ± 0.004 | 0.926 ± 0.019 | 0.888 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x32x32` | 0.054 ± 0.001 | - | 0.055 ± 0.006 | 0.054 ± 0.003 | 0.082 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.002 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.016 ± 0.001 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x8x8` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | 0.019 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x128x128` | 7.846 ± 0.069 | - | 7.867 ± 0.109 | 7.333 ± 0.099 | 6.951 ± 0.054 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x32x32` | 0.427 ± 0.012 | - | 0.424 ± 0.008 | 0.390 ± 0.006 | 0.488 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x8x8` | 0.034 ± 0.000 | - | 0.035 ± 0.000 | 0.032 ± 0.000 | 0.058 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.284 ± 0.011 | - | 0.415 ± 0.009 | 0.405 ± 0.008 | 0.220 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 0.472 ± 0.006 | - | 0.486 ± 0.010 | 1.268 ± 0.010 | 0.836 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 1.476 ± 0.009 | - | 1.473 ± 0.006 | 5.221 ± 0.049 | 2.548 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 0.990 ± 0.006 | - | 1.210 ± 0.274 | 0.739 ± 0.013 | 1.090 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.056 ± 0.001 | - | 0.067 ± 0.002 | 0.073 ± 0.003 | 0.070 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.006 ± 0.002 | - | 0.009 ± 0.000 | 0.008 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.015 ± 0.000 | - | 0.019 ± 0.000 | 0.015 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.019 ± 0.000 | - | 0.024 ± 0.000 | 0.019 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 3.015 ± 0.026 | - | 2.970 ± 0.009 | 5.826 ± 0.142 | 8.632 ± 0.705 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.156 ± 0.001 | - | 0.158 ± 0.010 | 0.533 ± 0.008 | 0.351 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.012 ± 0.000 | - | 0.016 ± 0.000 | 0.019 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.036 ± 0.000 | - | 0.045 ± 0.002 | 0.033 ± 0.000 | 0.047 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x2x2` | 0.189 ± 0.002 | - | 0.192 ± 0.001 | 0.128 ± 0.000 | 0.225 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x4x4` | 1.075 ± 0.009 | - | 1.065 ± 0.014 | 0.650 ± 0.008 | 1.305 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x8x8` | 3.426 ± 0.022 | - | 3.397 ± 0.026 | 2.043 ± 0.006 | 4.495 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x128x128` | 0.599 ± 0.004 | - | 0.596 ± 0.007 | 0.393 ± 0.007 | 0.916 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.005 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x32x32` | 0.042 ± 0.000 | - | 0.042 ± 0.000 | 0.027 ± 0.001 | 0.079 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x2x2` | 0.002 ± 0.001 | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x8x8` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | 0.013 ± 0.001 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x128x128` | 4.826 ± 0.043 | - | 4.856 ± 0.045 | 3.214 ± 0.030 | 7.034 ± 0.362 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x32x32` | 0.330 ± 0.018 | - | 0.329 ± 0.007 | 0.166 ± 0.002 | 0.508 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x8x8` | 0.027 ± 0.008 | - | 0.028 ± 0.000 | 0.021 ± 0.000 | 0.059 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.195 ± 0.016 | - | 0.292 ± 0.013 | 0.223 ± 0.008 | 0.221 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 0.387 ± 0.007 | - | 0.388 ± 0.008 | 0.680 ± 0.109 | 0.831 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 1.132 ± 0.014 | - | 1.130 ± 0.006 | 2.390 ± 0.021 | 2.558 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 0.606 ± 0.012 | - | 0.711 ± 0.011 | 0.447 ± 0.010 | 1.061 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.044 ± 0.001 | - | 0.053 ± 0.002 | 0.032 ± 0.002 | 0.075 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.012 ± 0.000 | - | 0.015 ± 0.002 | 0.011 ± 0.001 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.015 ± 0.001 | - | 0.019 ± 0.002 | 0.013 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 1.609 ± 0.040 | - | 1.595 ± 0.089 | 3.539 ± 0.030 | 8.982 ± 0.333 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.117 ± 0.001 | - | 0.118 ± 0.002 | 0.197 ± 0.003 | 0.266 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.010 ± 0.000 | - | 0.014 ± 0.000 | 0.013 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.029 ± 0.000 | - | 0.035 ± 0.002 | 0.021 ± 0.000 | 0.049 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x2x2` | 0.079 ± 0.001 | - | 0.078 ± 0.000 | 0.106 ± 0.001 | 0.081 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x4x4` | 0.145 ± 0.001 | - | 0.146 ± 0.001 | 0.144 ± 0.001 | 0.132 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x8x8` | 0.405 ± 0.012 | - | 0.393 ± 0.009 | 0.323 ± 0.009 | 0.370 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x128x128` | 0.071 ± 0.001 | - | 0.071 ± 0.000 | 0.107 ± 0.001 | 0.122 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x32x32` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x64x24` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.001 | 0.028 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x128x128` | 0.542 ± 0.011 | - | 0.533 ± 0.020 | 0.841 ± 0.003 | 0.871 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x32x32` | 0.035 ± 0.000 | - | 0.036 ± 0.000 | 0.048 ± 0.000 | 0.063 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.080 ± 0.000 | - | 0.124 ± 0.000 | 0.092 ± 0.001 | 0.082 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.152 ± 0.003 | - | 0.251 ± 0.006 | 0.122 ± 0.001 | 0.138 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.203 ± 0.013 | - | 0.207 ± 0.011 | 0.202 ± 0.011 | 0.428 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.106 ± 0.005 | - | 0.104 ± 0.004 | 0.122 ± 0.003 | 0.115 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.012 ± 0.001 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.012 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.020 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.000 | 0.010 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.014 ± 0.000 | 0.015 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.003 ± 0.001 | - | 0.005 ± 0.000 | 0.013 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.000 | 0.013 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.272 ± 0.017 | - | 0.266 ± 0.017 | 0.392 ± 0.011 | 0.641 ± 0.172 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.026 ± 0.000 | - | 0.028 ± 0.001 | 0.037 ± 0.000 | 0.092 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.015 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x2x2` | 0.150 ± 0.002 | - | 0.153 ± 0.001 | 0.118 ± 0.000 | 0.174 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x4x4` | 0.393 ± 0.008 | - | 0.389 ± 0.014 | 0.325 ± 0.005 | 0.461 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x8x8` | 1.228 ± 0.008 | - | 1.219 ± 0.006 | 0.841 ± 0.007 | 1.293 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x128x128` | 0.233 ± 0.008 | - | 0.234 ± 0.001 | 0.389 ± 0.010 | 0.359 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x32x32` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | 0.015 ± 0.000 | 0.034 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x64x24` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | 0.017 ± 0.000 | 0.046 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x128x128` | 1.856 ± 0.009 | - | 1.831 ± 0.063 | 3.225 ± 0.151 | 2.865 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x32x32` | 0.129 ± 0.001 | - | 0.129 ± 0.001 | 0.101 ± 0.001 | 0.122 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x8x8` | 0.011 ± 0.000 | - | 0.011 ± 0.000 | 0.009 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.159 ± 0.001 | - | 0.201 ± 0.002 | 0.172 ± 0.008 | 0.169 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.156 ± 0.003 | - | 0.159 ± 0.006 | 0.431 ± 0.009 | 0.468 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.486 ± 0.010 | - | 0.505 ± 0.029 | 1.139 ± 0.011 | 0.773 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.235 ± 0.003 | - | 0.294 ± 0.012 | 0.333 ± 0.010 | 0.484 ± 0.073 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.019 ± 0.000 | - | 0.025 ± 0.002 | 0.023 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.017 ± 0.005 | - | 0.022 ± 0.000 | 0.025 ± 0.000 | 0.025 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 0.879 ± 0.004 | - | 0.861 ± 0.037 | 2.598 ± 0.040 | 3.984 ± 0.072 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.069 ± 0.002 | - | 0.071 ± 0.001 | 0.147 ± 0.001 | 0.120 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.011 ± 0.000 | - | 0.017 ± 0.000 | 0.014 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.107 ± 0.000 | - | 0.083 ± 0.000 | 0.051 ± 0.001 | 0.183 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.162 ± 0.002 | - | 0.141 ± 0.003 | 0.074 ± 0.000 | 0.242 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.400 ± 0.003 | - | 0.414 ± 0.010 | 0.262 ± 0.012 | 0.516 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x128x128,rhs=1` | 0.050 ± 0.001 | - | 0.050 ± 0.001 | 0.086 ± 0.001 | 0.108 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.006 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x32x32,rhs=1` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.001 | 0.033 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x4x4,rhs=1` | 0.001 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x128x128,rhs=1` | 0.367 ± 0.020 | - | 0.383 ± 0.017 | 0.651 ± 0.009 | 0.638 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x32x32,rhs=1` | 0.030 ± 0.000 | - | 0.032 ± 0.001 | 0.046 ± 0.000 | 0.068 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.107 ± 0.004 | - | 0.125 ± 0.002 | 0.071 ± 0.001 | 0.177 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.084 ± 0.001 | - | 0.097 ± 0.002 | 0.094 ± 0.001 | 0.233 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.192 ± 0.002 | - | 0.221 ± 0.013 | 0.227 ± 0.002 | 0.543 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.069 ± 0.002 | - | 0.079 ± 0.004 | 0.107 ± 0.001 | 0.093 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.000 | 0.006 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.020 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.002 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.008 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.183 ± 0.011 | - | 0.212 ± 0.009 | 0.339 ± 0.011 | 0.456 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.023 ± 0.001 | - | 0.028 ± 0.000 | 0.036 ± 0.000 | 0.082 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.017 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x2x2` | 0.786 ± 0.011 | - | 0.788 ± 0.010 | 0.930 ± 0.008 | 1.287 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x4x4` | 2.571 ± 0.018 | - | 2.576 ± 0.010 | 3.395 ± 0.034 | 3.484 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x8x8` | 8.121 ± 0.074 | - | 8.174 ± 0.059 | 10.785 ± 0.139 | 10.390 ± 0.271 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x128x128` | 2.061 ± 0.028 | - | 2.034 ± 0.011 | 4.004 ± 0.050 | 2.753 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x32x32` | 0.114 ± 0.000 | - | 0.116 ± 0.000 | 0.145 ± 0.002 | 0.158 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x64x24` | 0.091 ± 0.001 | - | 0.091 ± 0.000 | 0.131 ± 0.009 | 0.146 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x8x8` | 0.024 ± 0.000 | - | 0.025 ± 0.000 | 0.036 ± 0.001 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.017 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x8x8` | 0.032 ± 0.000 | - | 0.033 ± 0.000 | 0.047 ± 0.000 | 0.050 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x128x128` | 16.401 ± 0.091 | - | 16.441 ± 0.119 | 31.498 ± 0.432 | 21.933 ± 0.632 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x2x2` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x32x32` | 0.893 ± 0.006 | - | 0.900 ± 0.024 | 1.111 ± 0.020 | 1.050 ± 0.073 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x4x4` | 0.021 ± 0.000 | - | 0.023 ± 0.000 | 0.033 ± 0.002 | 0.035 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x8x8` | 0.062 ± 0.000 | - | 0.064 ± 0.000 | 0.087 ± 0.001 | 0.102 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 0.297 ± 0.017 | - | 0.295 ± 0.010 | 0.967 ± 0.384 | 1.308 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 0.877 ± 0.011 | - | 0.894 ± 0.079 | 3.390 ± 0.010 | 1.717 ± 0.076 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 2.650 ± 0.022 | - | 2.656 ± 0.033 | 12.688 ± 0.052 | 5.365 ± 1.309 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 2.074 ± 0.015 | - | 2.069 ± 0.016 | 3.161 ± 0.037 | 3.050 ± 0.057 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.118 ± 0.001 | - | 0.139 ± 0.002 | 0.182 ± 0.004 | 0.146 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.092 ± 0.005 | - | 0.115 ± 0.001 | 0.165 ± 0.164 | 0.134 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | 0.016 ± 0.001 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | 0.015 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.025 ± 0.000 | - | 0.031 ± 0.002 | 0.036 ± 0.000 | 0.039 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.012 ± 0.000 | - | 0.016 ± 0.000 | 0.018 ± 0.001 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.033 ± 0.000 | - | 0.041 ± 0.002 | 0.047 ± 0.001 | 0.050 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 7.088 ± 0.093 | - | 7.263 ± 0.169 | 24.636 ± 0.312 | 44.363 ± 24.597 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.011 ± 0.003 | - | 0.012 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 0.333 ± 0.012 | - | 0.337 ± 0.010 | 1.399 ± 0.021 | 0.563 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.023 ± 0.005 | - | 0.029 ± 0.002 | 0.031 ± 0.001 | 0.035 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.064 ± 0.000 | - | 0.079 ± 0.002 | 0.088 ± 0.001 | 0.093 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x2x2` | 0.610 ± 0.009 | - | 0.616 ± 0.010 | 0.694 ± 0.014 | 0.825 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x4x4` | 2.219 ± 0.104 | - | 2.191 ± 0.028 | 2.858 ± 0.012 | 2.651 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x8x8` | 7.142 ± 0.025 | - | 7.127 ± 0.058 | 9.443 ± 0.206 | 8.427 ± 0.124 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x128x128` | 1.289 ± 0.010 | - | 1.277 ± 0.022 | 1.676 ± 0.014 | 1.480 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x32x32` | 0.086 ± 0.001 | - | 0.086 ± 0.001 | 0.098 ± 0.002 | 0.112 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x64x24` | 0.061 ± 0.001 | - | 0.061 ± 0.001 | 0.078 ± 0.001 | 0.100 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x8x8` | 0.021 ± 0.000 | - | 0.022 ± 0.000 | 0.031 ± 0.001 | 0.031 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x4x4` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.016 ± 0.001 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x8x8` | 0.028 ± 0.000 | - | 0.029 ± 0.000 | 0.039 ± 0.001 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x128x128` | 10.326 ± 0.034 | - | 10.316 ± 0.128 | 13.357 ± 0.185 | 11.433 ± 0.071 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x32x32` | 0.665 ± 0.006 | - | 0.662 ± 0.005 | 0.749 ± 0.003 | 0.787 ± 0.081 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x4x4` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | 0.027 ± 0.002 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x8x8` | 0.055 ± 0.000 | - | 0.057 ± 0.000 | 0.074 ± 0.000 | 0.084 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.626 ± 0.016 | - | 0.869 ± 0.004 | 0.942 ± 0.272 | 0.816 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 0.756 ± 0.005 | - | 0.758 ± 0.007 | 2.855 ± 0.047 | 1.298 ± 0.212 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 2.336 ± 0.029 | - | 2.343 ± 0.025 | 11.522 ± 0.049 | 4.371 ± 0.107 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 1.303 ± 0.029 | - | 1.341 ± 0.169 | 1.764 ± 0.327 | 1.827 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.089 ± 0.002 | - | 0.100 ± 0.001 | 0.137 ± 0.012 | 0.115 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.062 ± 0.001 | - | 0.074 ± 0.002 | 0.157 ± 9.842 | 0.112 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.022 ± 0.000 | - | 0.028 ± 0.002 | 0.030 ± 0.001 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.011 ± 0.000 | - | 0.015 ± 0.000 | 0.016 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.029 ± 0.000 | - | 0.036 ± 0.002 | 0.039 ± 0.000 | 0.040 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 4.446 ± 0.026 | - | 4.420 ± 0.047 | 13.715 ± 0.147 | 14.694 ± 1.194 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.007 ± 0.003 | - | 0.010 ± 0.000 | 0.014 ± 0.002 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 0.233 ± 0.003 | - | 0.233 ± 0.010 | 1.037 ± 0.012 | 0.343 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.020 ± 0.000 | - | 0.025 ± 0.000 | 0.027 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.057 ± 0.000 | - | 0.070 ± 0.002 | 0.074 ± 0.001 | 0.078 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x2x2` | 0.340 ± 0.020 | - | unsupported | 0.198 ± 0.009 | 0.437 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x4x4` | 1.354 ± 0.057 | - | unsupported | 1.240 ± 0.013 | 1.677 ± 0.112 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x8x8` | 3.710 ± 0.041 | - | unsupported | 3.408 ± 0.047 | 4.341 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x128x128` | 0.828 ± 0.009 | - | unsupported | 0.737 ± 0.013 | 0.732 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | unsupported | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x32x32` | 0.039 ± 0.001 | - | unsupported | 0.038 ± 0.001 | 0.043 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | unsupported | 0.005 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x64x24` | 0.031 ± 0.000 | - | unsupported | 0.032 ± 0.001 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | unsupported | 0.007 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x8x8` | 0.012 ± 0.000 | - | unsupported | 0.016 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | unsupported | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.012 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x8x8` | 0.015 ± 0.000 | - | unsupported | 0.018 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x128x128` | 6.649 ± 0.035 | - | unsupported | 5.794 ± 0.054 | 5.869 ± 0.123 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x32x32` | 0.297 ± 0.008 | - | unsupported | 0.264 ± 0.006 | 0.312 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x4x4` | 0.011 ± 0.000 | - | unsupported | 0.014 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x8x8` | 0.030 ± 0.000 | - | unsupported | 0.030 ± 0.001 | 0.038 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.358 ± 0.008 | - | unsupported | 0.307 ± 0.005 | 0.419 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 0.473 ± 0.009 | - | unsupported | 1.253 ± 0.012 | 0.857 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 1.255 ± 0.010 | - | unsupported | 4.506 ± 0.040 | 2.312 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 0.948 ± 0.027 | - | unsupported | 0.863 ± 0.018 | 0.872 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | 0.007 ± 0.001 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.048 ± 0.003 | - | unsupported | 0.048 ± 0.004 | 0.044 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.039 ± 0.001 | - | unsupported | 0.042 ± 0.002 | 0.049 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | unsupported | 0.008 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | 0.008 ± 0.001 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | unsupported | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.015 ± 0.000 | - | unsupported | 0.014 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | unsupported | 0.013 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.019 ± 0.000 | - | unsupported | 0.018 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 2.170 ± 0.016 | - | unsupported | 6.765 ± 0.064 | 7.645 ± 0.676 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | 0.009 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.112 ± 0.008 | - | unsupported | 0.336 ± 0.058 | 0.181 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.012 ± 0.000 | - | unsupported | 0.020 ± 0.002 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.036 ± 0.002 | - | unsupported | 0.030 ± 0.000 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x16x16,rhs=1` | 0.775 ± 0.002 | - | unsupported | 0.696 ± 0.016 | 2.637 ± 0.133 | 1.653 ± 0.043 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x2x2,rhs=1` | 0.063 ± 0.000 | - | unsupported | 0.033 ± 0.001 | 0.072 ± 0.002 | 0.083 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x4x4,rhs=1` | 0.112 ± 0.001 | - | unsupported | 0.047 ± 0.001 | 0.115 ± 0.002 | 0.133 ± 0.023 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x8x8,rhs=1` | 0.285 ± 0.008 | - | unsupported | 0.154 ± 0.024 | 0.281 ± 0.013 | 0.504 ± 0.041 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.379 ± 0.014 | - | unsupported | 0.319 ± 0.002 | 0.638 ± 0.079 | 1.790 ± 0.063 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.096 ± 0.001 | - | unsupported | 0.034 ± 0.002 | 0.065 ± 0.002 | 0.073 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.171 ± 0.011 | - | unsupported | 0.044 ± 0.002 | 0.107 ± 0.002 | 0.115 ± 0.011 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.147 ± 0.004 | - | unsupported | 0.090 ± 0.006 | 0.334 ± 0.004 | 0.493 ± 0.019 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.350 ± 0.005 | - | unsupported | 0.245 ± 0.007 | 0.564 ± 0.076 | 0.230 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.030 ± 0.000 | - | unsupported | 0.023 ± 0.000 | 0.121 ± 0.003 | 0.036 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.037 ± 0.001 | - | unsupported | 0.030 ± 0.000 | 0.144 ± 0.011 | 0.059 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.118 ± 0.001 | - | unsupported | 0.110 ± 0.001 | 0.237 ± 0.010 | 0.108 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.204 ± 0.010 | - | unsupported | 0.308 ± 0.011 | 0.574 ± 0.057 | 0.241 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.050 ± 0.002 | - | unsupported | 0.039 ± 0.002 | 0.125 ± 0.004 | 0.038 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.061 ± 0.002 | - | unsupported | 0.052 ± 0.002 | 0.155 ± 0.026 | 0.061 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.085 ± 0.002 | - | unsupported | 0.137 ± 0.002 | 0.246 ± 0.016 | 0.114 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.190 ± 0.003 | - | 0.188 ± 0.006 | 0.131 ± 0.011 | 0.243 ± 0.035 | 0.139 ± 0.008 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | 0.042 ± 0.001 | 0.054 ± 0.002 | 0.029 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.026 ± 0.000 | - | 0.028 ± 0.000 | 0.052 ± 0.002 | 0.065 ± 0.001 | 0.041 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.073 ± 0.000 | - | 0.075 ± 0.000 | 0.079 ± 0.001 | 0.107 ± 0.010 | 0.071 ± 0.005 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.087 ± 0.001 | - | 0.092 ± 0.004 | 0.159 ± 0.012 | 0.350 ± 0.088 | 0.139 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.034 ± 0.002 | - | 0.035 ± 0.002 | 0.064 ± 0.002 | 0.054 ± 0.003 | 0.028 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.040 ± 0.002 | - | 0.042 ± 0.001 | 0.076 ± 0.004 | 0.068 ± 0.005 | 0.041 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.044 ± 0.003 | - | 0.044 ± 0.000 | 0.103 ± 0.001 | 0.127 ± 0.007 | 0.070 ± 0.001 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 1 | `1536x1536` | 16.210 ± 0.641 | - | 17.367 ± 0.599 | 51.239 ± 0.310 | 43.375 ± 0.200 | 32.635 ± 15.474 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 9.826 ± 0.176 | - | 9.637 ± 0.294 | 19.454 ± 0.212 | 40.854 ± 12.406 | 30.202 ± 8.783 | - |
| cpu/linalg_uncovered | `det` | f64 | 1 | `1024x1024` | 12.037 ± 0.390 | - | 10.356 ± 0.245 | 18.370 ± 0.309 | 13.445 ± 0.073 | 10.986 ± 0.182 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 8.487 ± 0.295 | - | 6.149 ± 0.099 | 7.953 ± 0.106 | 7.986 ± 3.313 | 7.092 ± 0.416 | - |
| cpu/linalg_uncovered | `eig` | f64 | 1 | `160x160` | 4.544 ± 0.026 | - | 4.611 ± 0.052 | 5.374 ± 0.028 | 4.527 ± 0.099 | 4.701 ± 0.087 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 5.606 ± 0.073 | - | 5.612 ± 0.139 | 6.386 ± 0.055 | 6.792 ± 0.132 | 6.274 ± 0.041 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 1 | `192x192` | 5.646 ± 0.045 | - | 5.744 ± 0.038 | 5.906 ± 0.103 | 5.941 ± 0.057 | 5.524 ± 0.056 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 7.157 ± 0.203 | - | 7.166 ± 0.042 | 7.137 ± 3.623 | 8.688 ± 0.225 | 8.038 ± 0.062 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 1 | `512x512` | 11.032 ± 0.081 | - | 11.097 ± 0.204 | 12.282 ± 0.097 | 21.058 ± 0.132 | 7.915 ± 0.664 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 11.133 ± 0.290 | - | 11.322 ± 0.367 | 9.999 ± 0.152 | 19.994 ± 1.029 | 7.397 ± 0.143 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `256x128` | 0.138 ± 0.002 | 0.145 ± 0.002 | unsupported | 0.415 ± 0.001 | 0.448 ± 0.032 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `768x384` | 2.455 ± 0.056 | 2.498 ± 0.029 | unsupported | 6.100 ± 0.075 | 5.014 ± 0.087 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.159 ± 0.003 | 0.182 ± 0.004 | unsupported | 0.410 ± 0.003 | 0.708 ± 0.079 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 1.912 ± 0.068 | 1.969 ± 0.029 | unsupported | 4.072 ± 0.166 | 5.338 ± 0.175 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 1 | `768x768` | 13.774 ± 0.236 | - | 14.305 ± 0.256 | 30.756 ± 0.278 | 22.245 ± 0.434 | 15.088 ± 0.176 | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 8.149 ± 0.143 | - | 8.155 ± 0.335 | 15.275 ± 0.099 | 13.020 ± 0.767 | 9.325 ± 2.655 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 1 | `768x384,rhs=16` | - | 7.142 ± 0.040 | 6.981 ± 0.046 | 6.330 ± 0.052 | 32.184 ± 0.383 | 3.923 ± 0.114 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 4.881 ± 0.075 | 4.762 ± 0.065 | 4.116 ± 0.081 | 31.420 ± 0.604 | 3.714 ± 0.034 | - |
| cpu/linalg_uncovered | `lu` | f64 | 1 | `1024x1024` | 11.485 ± 0.214 | - | 11.313 ± 0.358 | 26.216 ± 0.557 | 21.224 ± 0.363 | 14.632 ± 4.932 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 8.325 ± 0.132 | - | 8.174 ± 0.096 | 12.508 ± 0.229 | 17.764 ± 0.304 | 10.392 ± 3.201 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 1 | `2048x2048` | 0.863 ± 0.035 | - | 0.805 ± 0.061 | 1.011 ± 0.085 | 16.737 ± 0.179 | 2.061 ± 0.011 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 0.542 ± 0.037 | - | 0.385 ± 0.138 | 1.051 ± 0.045 | 2.637 ± 0.246 | 2.155 ± 0.037 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 1 | `512x256` | 7.837 ± 0.086 | - | 7.781 ± 0.051 | 14.275 ± 0.210 | 11.159 ± 0.229 | 10.509 ± 0.398 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 8.922 ± 0.460 | - | 9.023 ± 0.101 | 11.592 ± 2.755 | 12.192 ± 1.246 | 11.483 ± 0.154 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 1 | `512x256` | 7.799 ± 0.081 | - | 7.724 ± 0.105 | 14.266 ± 0.276 | 11.116 ± 0.213 | 10.464 ± 1.766 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 9.199 ± 0.152 | - | 8.967 ± 0.069 | 11.459 ± 0.224 | 12.903 ± 0.236 | 11.544 ± 1.289 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `256x128` | 0.554 ± 0.087 | 0.557 ± 0.011 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `768x384` | 11.384 ± 0.390 | 11.510 ± 0.043 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 0.529 ± 0.034 | 0.534 ± 0.005 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 7.115 ± 0.198 | 6.686 ± 0.838 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `256x128` | 0.577 ± 0.088 | 0.553 ± 0.009 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `768x384` | 11.210 ± 0.175 | 11.209 ± 0.092 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 0.513 ± 0.045 | 0.513 ± 0.005 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 6.928 ± 0.267 | 6.765 ± 1.005 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 1 | `1024x1024` | 11.464 ± 0.766 | - | 10.240 ± 0.161 | 18.551 ± 0.251 | 13.214 ± 0.183 | 11.339 ± 0.689 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 8.415 ± 0.207 | - | 6.433 ± 0.120 | 7.849 ± 0.080 | 7.584 ± 0.057 | 7.102 ± 0.463 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 1 | `768x384` | - | 24.887 ± 0.122 | 24.789 ± 0.541 | 41.469 ± 0.136 | 34.179 ± 0.302 | 33.040 ± 0.760 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 15.895 ± 0.133 | 15.716 ± 0.370 | 26.198 ± 0.341 | 31.295 ± 3.271 | 31.774 ± 10.532 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 1 | `4096x4096,rhs=64` | 14.231 ± 0.211 | - | 14.111 ± 0.250 | 23.267 ± 0.169 | 109.523 ± 2.440 | 15.637 ± 0.135 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 8.807 ± 0.115 | - | 9.025 ± 0.121 | 16.327 ± 0.215 | 109.027 ± 1.061 | 12.212 ± 0.167 | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | 0.045 ± 0.001 | 0.045 ± 0.000 | unsupported | 0.117 ± 0.023 | 0.029 ± 0.003 | - | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | 0.703 ± 0.009 | 0.698 ± 0.009 | unsupported | 1.742 ± 0.014 | 0.727 ± 0.512 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.030 ± 0.000 | 0.030 ± 0.000 | unsupported | 0.051 ± 0.044 | 0.023 ± 0.005 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 0.320 ± 0.048 | 0.311 ± 0.005 | unsupported | 0.684 ± 0.009 | 0.699 ± 0.501 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | 0.021 ± 0.000 | 0.021 ± 0.000 | unsupported | 0.081 ± 0.014 | 0.166 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | 0.330 ± 0.004 | 0.348 ± 0.003 | unsupported | 0.945 ± 0.009 | 1.813 ± 0.043 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.019 ± 0.000 | 0.019 ± 0.001 | unsupported | 0.071 ± 0.032 | 0.100 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 0.169 ± 0.004 | 0.173 ± 0.003 | unsupported | 0.345 ± 0.024 | 0.745 ± 0.024 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | 0.075 ± 0.001 | 0.075 ± 0.000 | unsupported | 0.128 ± 0.001 | 0.130 ± 0.005 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | 1.186 ± 0.008 | 1.195 ± 0.009 | unsupported | 1.943 ± 0.015 | 1.327 ± 0.023 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.038 ± 0.000 | 0.038 ± 0.000 | unsupported | 0.050 ± 0.002 | 0.090 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 0.478 ± 0.003 | 0.485 ± 0.028 | unsupported | 0.691 ± 0.093 | 0.744 ± 0.215 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `1024x64` | 0.033 ± 0.001 | 0.045 ± 0.000 | unsupported | 0.116 ± 0.001 | 0.123 ± 0.003 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `4096x256` | 0.388 ± 0.011 | 0.442 ± 0.027 | unsupported | 1.332 ± 0.009 | 1.500 ± 0.187 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.076 ± 0.002 | 0.090 ± 0.002 | unsupported | 0.049 ± 0.002 | 0.116 ± 0.001 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 0.302 ± 0.013 | 0.330 ± 0.020 | unsupported | 0.257 ± 0.021 | 0.907 ± 0.068 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `1024x64` | 0.047 ± 0.001 | 0.051 ± 0.001 | unsupported | 0.076 ± 0.000 | 0.188 ± 0.009 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `4096x256` | 0.537 ± 0.008 | 0.584 ± 0.031 | unsupported | 1.093 ± 0.014 | 2.275 ± 0.091 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.092 ± 0.001 | 0.097 ± 0.041 | unsupported | 0.036 ± 0.000 | 0.168 ± 0.002 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 0.383 ± 0.020 | 0.415 ± 0.021 | unsupported | 0.202 ± 0.007 | 1.348 ± 0.102 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `1024x64` | 0.117 ± 0.002 | 0.126 ± 0.003 | unsupported | unsupported | 0.199 ± 0.003 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `4096x256` | 1.692 ± 0.020 | 1.732 ± 0.036 | unsupported | unsupported | 3.199 ± 0.099 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.139 ± 0.004 | 0.150 ± 0.007 | unsupported | unsupported | 0.194 ± 0.009 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 0.960 ± 0.014 | 1.015 ± 0.054 | unsupported | unsupported | 1.886 ± 0.074 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `1024x64` | 0.006 ± 0.000 | 0.009 ± 0.000 | unsupported | 0.008 ± 0.001 | 0.030 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `4096x256` | 0.054 ± 0.001 | 0.065 ± 0.005 | unsupported | 0.041 ± 0.003 | 0.184 ± 0.004 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.016 ± 0.000 | 0.018 ± 0.001 | unsupported | 0.008 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.050 ± 0.006 | 0.055 ± 0.005 | unsupported | 0.031 ± 0.006 | 0.117 ± 0.021 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `1024x64` | 0.020 ± 0.002 | 0.028 ± 0.001 | unsupported | 0.070 ± 0.001 | 0.127 ± 0.007 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `4096x256` | 0.219 ± 0.003 | 0.252 ± 0.030 | unsupported | 1.002 ± 0.020 | 1.485 ± 0.088 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.042 ± 0.001 | 0.050 ± 0.001 | unsupported | 0.062 ± 0.002 | 0.112 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 0.164 ± 0.007 | 0.181 ± 0.023 | unsupported | 0.201 ± 0.032 | 0.876 ± 0.038 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | 0.015 ± 0.000 | 0.016 ± 0.000 | unsupported | 0.063 ± 0.001 | 0.128 ± 0.004 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | 0.230 ± 0.003 | 0.239 ± 0.001 | unsupported | 0.925 ± 0.006 | 1.190 ± 0.169 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.016 ± 0.000 | 0.017 ± 0.004 | unsupported | 0.047 ± 0.002 | 0.089 ± 0.007 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.123 ± 0.010 | 0.135 ± 0.008 | unsupported | 0.345 ± 0.011 | 0.805 ± 0.127 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | 0.016 ± 0.000 | 0.016 ± 0.000 | unsupported | 0.064 ± 0.001 | 0.124 ± 0.003 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | 0.243 ± 0.003 | 0.254 ± 0.006 | unsupported | 0.933 ± 0.008 | 1.237 ± 0.018 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.016 ± 0.000 | 0.017 ± 0.000 | unsupported | 0.107 ± 0.020 | 0.090 ± 0.003 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 0.132 ± 0.007 | 0.131 ± 0.050 | unsupported | 0.347 ± 0.005 | 0.707 ± 0.040 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `1024x64` | 0.040 ± 0.001 | 0.049 ± 0.001 | unsupported | 0.084 ± 0.001 | 0.188 ± 0.006 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `4096x256` | 0.548 ± 0.010 | 0.575 ± 0.026 | unsupported | 0.488 ± 0.006 | 2.237 ± 0.183 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.086 ± 0.008 | 0.100 ± 0.003 | unsupported | 0.038 ± 0.003 | 0.162 ± 0.003 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 0.376 ± 0.010 | 0.412 ± 0.008 | unsupported | 0.188 ± 0.005 | 1.388 ± 0.073 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | 0.066 ± 0.001 | 0.066 ± 0.001 | unsupported | 0.120 ± 0.002 | 0.233 ± 0.009 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | 1.044 ± 0.009 | 1.057 ± 0.011 | unsupported | 1.805 ± 0.013 | 3.030 ± 0.042 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.037 ± 0.004 | 0.036 ± 0.001 | unsupported | 0.152 ± 0.006 | 0.143 ± 0.029 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 0.437 ± 0.005 | 0.449 ± 0.007 | unsupported | 0.657 ± 0.019 | 1.643 ± 0.036 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `1024x64` | 0.397 ± 0.002 | 0.856 ± 0.008 | unsupported | 0.195 ± 0.002 | 0.124 ± 0.004 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `4096x256` | 7.664 ± 0.093 | 15.950 ± 0.197 | unsupported | 4.642 ± 0.071 | 1.474 ± 0.066 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 0.348 ± 0.012 | 0.883 ± 0.096 | unsupported | 0.199 ± 0.005 | 0.089 ± 0.006 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 6.131 ± 0.176 | 15.619 ± 1.689 | unsupported | 1.641 ± 0.055 | 0.704 ± 0.022 | - | - |
| cpu/output_reuse | `add_into` | f64 | 1 | `33554432` | 21.228 ± 0.911 | - | unsupported | 21.855 ± 1.046 | - | 20.907 ± 0.315 | 70.026 ± 1.794 |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 20.370 ± 0.693 | - | unsupported | 21.440 ± 1.258 | - | 21.589 ± 0.703 | 30.839 ± 0.914 |
| cpu/output_reuse | `conj_into` | c64 | 1 | `16777216` | 14.459 ± 1.049 | - | unsupported | 14.596 ± 0.520 | - | 14.398 ± 0.337 | 14.845 ± 0.576 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 13.494 ± 0.193 | - | unsupported | 14.894 ± 0.896 | - | 15.009 ± 3.360 | 14.408 ± 0.329 |
| cpu/output_reuse | `copy_read_into` | f64 | 1 | `33554432` | 13.229 ± 0.304 | - | unsupported | 14.585 ± 0.825 | - | 13.489 ± 0.175 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 13.969 ± 0.738 | - | unsupported | 15.632 ± 1.036 | - | 13.706 ± 0.372 | - |
| cpu/output_reuse | `div_into` | f64 | 1 | `33554432` | 21.004 ± 0.403 | - | unsupported | 21.345 ± 0.792 | - | 20.863 ± 1.002 | 70.392 ± 11.997 |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 19.983 ± 0.685 | - | unsupported | 21.345 ± 1.991 | - | 20.583 ± 0.776 | 30.752 ± 7.755 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 1 | `1024x1024` | 18.679 ± 0.209 | - | unsupported | 39.617 ± 0.355 | - | 21.957 ± 0.151 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 10.497 ± 0.118 | - | unsupported | 20.555 ± 0.476 | - | 11.267 ± 0.095 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 1 | `1024x1024` | 19.606 ± 0.252 | - | unsupported | 38.819 ± 0.472 | - | 21.822 ± 0.667 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 10.598 ± 0.037 | - | unsupported | 20.133 ± 0.451 | - | 11.085 ± 0.048 | - |
| cpu/output_reuse | `mul_into` | f64 | 1 | `33554432` | 21.442 ± 1.126 | - | unsupported | 21.356 ± 0.626 | - | 20.993 ± 1.011 | 71.010 ± 0.738 |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 20.390 ± 0.653 | - | unsupported | 21.886 ± 0.440 | - | 21.040 ± 0.515 | 30.038 ± 0.204 |
| cpu/output_reuse | `neg_into` | f64 | 1 | `33554432` | 14.792 ± 0.847 | - | unsupported | 14.444 ± 0.253 | - | 13.969 ± 0.315 | 59.551 ± 1.617 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 13.364 ± 0.237 | - | unsupported | 14.933 ± 0.671 | - | 15.308 ± 0.260 | 21.664 ± 0.184 |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `256x256,rhs=16` | 0.259 ± 0.008 | unsupported | unsupported | 0.562 ± 0.004 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `768x768,rhs=16` | 3.941 ± 0.035 | unsupported | unsupported | 9.030 ± 0.128 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 0.274 ± 0.005 | unsupported | unsupported | 0.523 ± 0.009 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 2.715 ± 0.069 | unsupported | unsupported | 4.495 ± 0.074 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 1 | `33554432` | 21.389 ± 0.901 | - | unsupported | 21.622 ± 1.089 | - | 20.562 ± 0.559 | 70.534 ± 0.366 |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 20.743 ± 1.046 | - | unsupported | 22.239 ± 5.316 | - | 20.421 ± 0.639 | 30.441 ± 0.481 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 1 | `8192x1 -> 8192x4096` | 81.667 ± 0.587 | - | 0.001 ± 0.000 | 83.373 ± 0.962 | 81.042 ± 0.516 | 101.712 ± 1.923 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 32.344 ± 0.456 | - | 0.001 ± 0.000 | 25.408 ± 2.376 | 44.988 ± 0.696 | 103.601 ± 1.548 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 1 | `33554432` | 46.305 ± 0.432 | - | 46.610 ± 0.634 | 51.339 ± 0.372 | 55.117 ± 1.591 | 56.639 ± 0.636 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 17.955 ± 0.405 | - | 17.567 ± 0.177 | 17.993 ± 0.147 | 29.123 ± 0.996 | 57.309 ± 0.758 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 1 | `8192 -> 8192x8192` | 166.878 ± 3.023 | - | 158.125 ± 3.009 | 163.946 ± 0.962 | 165.168 ± 3.669 | 194.345 ± 1.717 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 51.365 ± 0.748 | - | 51.726 ± 1.253 | 51.604 ± 0.900 | 89.865 ± 1.463 | 201.787 ± 1.956 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 1 | `8388608x2x2 -> 8388608x2` | 51.663 ± 0.777 | - | 51.689 ± 0.385 | 58.051 ± 0.807 | 46.051 ± 1.080 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 30.773 ± 0.333 | - | 31.182 ± 0.781 | 21.117 ± 0.869 | 26.811 ± 0.520 | - | - |
| cpu/structural_shape | `reshape` | f64 | 1 | `33554432 -> 8192x4096` | 103.024 ± 0.269 | - | 0.001 ± 0.000 | 89.928 ± 2.274 | 93.121 ± 1.074 | 122.380 ± 2.318 | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 30.628 ± 0.555 | - | 0.001 ± 0.000 | 30.165 ± 0.346 | 38.729 ± 6.994 | 129.512 ± 1.999 | - |
| cpu/structural_shape | `transpose` | f64 | 1 | `4096x4096` | 70.866 ± 0.394 | - | 0.001 ± 0.000 | 54.694 ± 2.204 | 55.011 ± 0.535 | 157.381 ± 12.586 | 100.085 ± 4.071 |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 23.299 ± 0.309 | - | 0.001 ± 0.000 | 55.588 ± 1.022 | 30.990 ± 0.894 | 173.829 ± 14.068 | 43.623 ± 1.181 |
| cpu/structural_shape | `tril` | f64 | 1 | `4096x4096` | 43.645 ± 0.792 | - | 44.409 ± 1.000 | 53.053 ± 0.223 | 49.184 ± 1.314 | 63.913 ± 0.648 | - |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 16.042 ± 0.406 | - | 15.684 ± 0.135 | 17.648 ± 1.385 | 27.702 ± 1.189 | 66.417 ± 0.515 | - |
| cpu/structural_shape | `triu` | f64 | 1 | `4096x4096` | 44.782 ± 0.310 | - | 44.861 ± 0.346 | 50.604 ± 0.397 | 50.351 ± 1.366 | 63.625 ± 8.031 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 15.906 ± 0.279 | - | 15.740 ± 1.822 | 16.583 ± 0.167 | 27.172 ± 0.792 | 65.674 ± 0.771 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | f64 | 1 | `33554432 -> 8192x4096` | 0.001 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | f64 | 4 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 5.284038 | 330252.38 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 2.663101 | 166443.81 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 2.762789 | 172674.31 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 3.813025 | 238314.06 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.608740 | 163046.25 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.840363 | 177522.69 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 12.691208 | 793200.50 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 12.307779 | 769236.19 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 4.763997 | 297749.81 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 4.023559 | 251472.44 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 7.165059 | 447816.19 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 6.645107 | 415319.19 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 2.210799 | 138174.94 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 2.320121 | 145007.56 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 80.224162 | 5014010.12 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 97.607704 | 6100481.50 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 39.277794 | 2454862.12 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 39.975660 | 2498478.75 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 11.334922 | 708432.62 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 6.563897 | 410243.56 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 2.545145 | 159071.56 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 2.916106 | 182256.62 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 85.414694 | 5338418.38 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 65.158224 | 4072389.00 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 30.588464 | 1911779.00 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 31.510812 | 1969425.75 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 8.865531 | 554095.69 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 8.908835 | 556802.19 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 182.149311 | 11384331.94 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 184.166834 | 11510427.12 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 8.466108 | 529131.75 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 8.543303 | 533956.44 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 113.832686 | 7114542.88 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 106.983646 | 6686477.88 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 9.238013 | 577375.81 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 8.840163 | 552510.19 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 179.352372 | 11209523.25 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 179.338043 | 11208627.69 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 8.213494 | 513343.38 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 8.210259 | 513141.19 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 110.850482 | 6928155.12 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 108.247962 | 6765497.62 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.846198 | 28846.84 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.503070 | 117235.47 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.887363 | 45115.05 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.901805 | 45340.70 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 5.818400 | 727300.00 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 13.936312 | 1742039.00 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.626086 | 703260.75 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.586227 | 698278.38 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.489680 | 23276.25 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.265103 | 51017.23 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.889362 | 29521.28 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.910625 | 29853.52 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.592778 | 699097.25 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.469783 | 683722.88 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.562871 | 320358.88 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.489212 | 311151.50 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.593272 | 165519.88 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.155718 | 80558.09 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.340979 | 20952.80 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.361920 | 21280.00 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.500667 | 1812583.38 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.558271 | 944783.88 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.643913 | 330489.12 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.785492 | 348186.50 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.418007 | 100281.36 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.563009 | 71297.02 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.194712 | 18667.38 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.220941 | 19077.20 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.958494 | 744811.75 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.760996 | 345124.50 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.353388 | 169173.50 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.381990 | 172748.75 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.313871 | 129904.23 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.189648 | 127963.25 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.782585 | 74727.89 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.812679 | 75198.11 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.618179 | 1327272.38 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 15.547872 | 1943484.00 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.490329 | 1186291.12 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.561624 | 1195203.00 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.750692 | 89854.56 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.216802 | 50262.53 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.412939 | 37702.17 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.451136 | 38299.00 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.948906 | 743613.25 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.526068 | 690758.50 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.822439 | 477804.88 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.883290 | 485411.25 |
| layer_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.854100 | 122720.31 |
| layer_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.450271 | 116410.48 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.133656 | 33338.38 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.898570 | 45290.16 |
| layer_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.996854 | 1499606.75 |
| layer_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.653191 | 1331648.88 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.101100 | 387637.50 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.539751 | 442468.88 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.447350 | 116364.84 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.131645 | 48931.95 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.874851 | 76169.55 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.743380 | 89740.31 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.258779 | 907347.38 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.057803 | 257225.37 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.415984 | 301998.00 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.638414 | 329801.75 |
| log_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.059287 | 188426.36 |
| log_softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.855342 | 75864.72 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.982465 | 46601.02 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.260126 | 50939.47 |
| log_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.201768 | 2275221.00 |
| log_softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.747606 | 1093450.75 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.298277 | 537284.62 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.670879 | 583859.88 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.738492 | 167788.94 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.277518 | 35586.22 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.864780 | 91637.19 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.200327 | 96880.11 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.783529 | 1347941.12 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.619202 | 202400.25 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.061972 | 382746.50 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.321197 | 415149.62 |
| masked_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.739746 | 199058.53 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 7.457513 | 116523.64 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 8.089270 | 126394.84 |
| masked_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.593641 | 3199205.12 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.537172 | 1692146.50 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.854753 | 1731844.12 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.427308 | 194176.69 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 8.913963 | 139280.67 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 9.612909 | 150201.70 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.085151 | 1885643.88 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.680863 | 960107.88 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.120695 | 1015086.88 |
| reduce_mean | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.898816 | 29669.00 |
| reduce_mean | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.503036 | 7859.94 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.381837 | 5966.20 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.545750 | 8527.34 |
| reduce_mean | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.468348 | 183543.50 |
| reduce_mean | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.327616 | 40952.00 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.430589 | 53823.62 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.517528 | 64691.00 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.482840 | 23169.38 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.512690 | 8010.78 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.005842 | 15716.28 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.181012 | 18453.31 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.933395 | 116674.38 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.247357 | 30919.62 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.399382 | 49922.75 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.436638 | 54579.75 |
| rms_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.120845 | 126888.20 |
| rms_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.466675 | 69791.80 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.258857 | 19669.64 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.769585 | 27649.77 |
| rms_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.880541 | 1485067.62 |
| rms_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.019275 | 1002409.38 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.753041 | 219130.12 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.012376 | 251547.00 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.153784 | 111777.88 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.940535 | 61570.86 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.712383 | 42380.98 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.196111 | 49939.23 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.006163 | 875770.38 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.611701 | 201462.62 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.315581 | 164447.62 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.450111 | 181263.88 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.174845 | 127731.95 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.024199 | 62878.11 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.982377 | 15349.64 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.994605 | 15540.70 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.518899 | 1189862.38 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.402630 | 925328.75 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.840750 | 230093.75 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.908691 | 238586.38 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.710492 | 89226.44 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.979179 | 46549.67 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.011560 | 15805.62 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.066251 | 16660.17 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.437391 | 804673.88 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.760484 | 345060.50 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.980735 | 122591.88 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.078350 | 134793.75 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.937402 | 124021.91 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.101915 | 64092.42 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.025081 | 16016.89 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.013794 | 15840.53 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.895086 | 1236885.75 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.462629 | 932828.62 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.947529 | 243441.12 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.032386 | 254048.25 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.743360 | 89740.00 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.857321 | 107145.64 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.037158 | 16205.59 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.075495 | 16804.61 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.657544 | 707193.00 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.776139 | 347017.38 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.058350 | 132293.75 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.045671 | 130708.88 |
| softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.061009 | 188453.27 |
| softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.348954 | 83577.41 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.561590 | 40024.84 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.135511 | 48992.36 |
| softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.899844 | 2237480.50 |
| softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 3.902208 | 487776.00 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.385876 | 548234.50 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.603690 | 575461.25 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.354301 | 161785.95 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.401412 | 37522.06 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.476403 | 85568.80 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.390129 | 99845.77 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.103884 | 1387985.50 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.506635 | 188329.38 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.010866 | 376358.25 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.294186 | 411773.25 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.901532 | 232836.44 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.694784 | 120231.00 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.195914 | 65561.16 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.224647 | 66010.11 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 24.239513 | 3029939.12 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.442563 | 1805320.38 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.353642 | 1044205.25 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.456866 | 1057108.25 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.146579 | 142915.30 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.700219 | 151565.92 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.336716 | 36511.19 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.309165 | 36080.70 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 13.141908 | 1642738.50 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.255486 | 656935.75 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.499862 | 437482.75 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.592459 | 449057.38 |
| take_along_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.910443 | 123600.67 |
| take_along_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 12.466071 | 194782.36 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 25.435443 | 397428.80 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 54.802598 | 856290.59 |
| take_along_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.790387 | 1473798.38 |
| take_along_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 37.139470 | 4642433.75 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 61.315480 | 7664435.00 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 127.601354 | 15950169.25 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.701579 | 89087.17 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 12.714830 | 198669.22 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 22.246440 | 347600.62 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 56.529422 | 883272.22 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.629502 | 703687.75 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 13.125330 | 1640666.25 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 49.046983 | 6130872.88 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 124.950163 | 15618770.38 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 8.999068 | 562441.75 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 4.149225 | 259326.56 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 144.477968 | 9029873.00 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 63.054236 | 3940889.75 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 8.365849 | 522865.56 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 4.384003 | 274000.19 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 71.920365 | 4495022.81 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 43.446288 | 2715393.00 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.014832 | 927.00 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001513 | 94.56 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.014782 | 923.88 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001523 | 95.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000170 | 10.62 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.013921 | 870.06 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.008974 | 560.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000200 | 12.50 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.013921 | 870.06 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.007912 | 494.50 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000150 | 9.38 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.014311 | 894.44 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.006960 | 435.00 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000200 | 12.50 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.014010 | 875.62 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.006850 | 428.12 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000070 | 4.38 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.013580 | 848.75 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.004477 | 279.81 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000070 | 4.38 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.013280 | 830.00 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.004537 | 283.56 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 16.1x faster than the slowest successful cell (`julia-base`, 59.897 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 16.1x faster than the slowest successful cell (`julia-base`, 59.897 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 13.3x faster than the slowest successful cell (`julia-base`, 46.165 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 13.9x faster than the slowest successful cell (`julia-base`, 46.165 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 13.3x faster than the slowest successful cell (`julia-base`, 52.449 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 13.2x faster than the slowest successful cell (`julia-base`, 52.449 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 13.9x faster than the slowest successful cell (`julia-base`, 29.262 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 13.6x faster than the slowest successful cell (`julia-base`, 29.262 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `jax-cpu` is 16.9x faster than the slowest successful cell (`pytorch-cpu`, 23.861 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 18.3x faster than the slowest successful cell (`pytorch-cpu`, 23.861 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 16.8x faster than the slowest successful cell (`pytorch-cpu`, 23.861 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 16.6x faster than the slowest successful cell (`pytorch-cpu`, 23.861 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `jax-cpu` is 15.3x faster than the slowest successful cell (`pytorch-cpu`, 12.010 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 19.5x faster than the slowest successful cell (`pytorch-cpu`, 12.010 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 19.9x faster than the slowest successful cell (`pytorch-cpu`, 12.010 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `jax-cpu` is 15.5x faster than the slowest successful cell (`pytorch-cpu`, 23.271 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 17.8x faster than the slowest successful cell (`pytorch-cpu`, 23.271 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 17.3x faster than the slowest successful cell (`pytorch-cpu`, 23.271 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 17.5x faster than the slowest successful cell (`pytorch-cpu`, 23.271 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `jax-cpu` is 12.2x faster than the slowest successful cell (`pytorch-cpu`, 10.334 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 17.2x faster than the slowest successful cell (`pytorch-cpu`, 10.334 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 17.1x faster than the slowest successful cell (`pytorch-cpu`, 10.334 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=1, shape=`8388608`): `tenferro-direct` is 13.0x faster than the slowest successful cell (`jax-cpu`, 85.710 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=1, shape=`8388608`): `tenferro-trace` is 12.8x faster than the slowest successful cell (`jax-cpu`, 85.710 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 18.3x faster than the slowest successful cell (`julia-base`, 60.218 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 19.0x faster than the slowest successful cell (`julia-base`, 60.218 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 21.3x faster than the slowest successful cell (`julia-base`, 6.284 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 25.0x faster than the slowest successful cell (`julia-base`, 6.284 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 25.1x faster than the slowest successful cell (`julia-base`, 6.284 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `pytorch-cpu` is 10.2x faster than the slowest successful cell (`julia-base`, 5.957 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 12.9x faster than the slowest successful cell (`julia-base`, 6.639 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 25.2x faster than the slowest successful cell (`julia-base`, 6.639 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 24.3x faster than the slowest successful cell (`julia-base`, 6.639 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 26.7x faster than the slowest successful cell (`julia-base`, 6.639 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 6281.6x faster than the slowest successful cell (`julia-base`, 7.488 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 12.0x faster than the slowest successful cell (`julia-base`, 7.952 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 5153.7x faster than the slowest successful cell (`julia-base`, 7.952 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.021 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 14.1x faster than the slowest successful cell (`jax-cpu`, 0.021 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `pytorch-cpu` is 16.6x faster than the slowest successful cell (`jax-cpu`, 16.737 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 19.4x faster than the slowest successful cell (`jax-cpu`, 16.737 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 20.8x faster than the slowest successful cell (`jax-cpu`, 16.737 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-direct` is 12.4x faster than the slowest successful cell (`jax-cpu`, 109.027 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-trace` is 12.1x faster than the slowest successful cell (`jax-cpu`, 109.027 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=1, shape=`4096x256`): `jax-cpu` is 10.8x faster than the slowest successful cell (`tenferro-eager`, 15.950 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 22.2x faster than the slowest successful cell (`tenferro-eager`, 15.619 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 88291.7x faster than the slowest successful cell (`julia-base`, 101.712 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 69437.8x faster than the slowest successful cell (`julia-base`, 103.601 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 108109.3x faster than the slowest successful cell (`julia-base`, 122.380 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 89195.8x faster than the slowest successful cell (`julia-base`, 129.512 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 144254.1x faster than the slowest successful cell (`julia-base`, 157.381 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 131489.1x faster than the slowest successful cell (`julia-base`, 173.829 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 79.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 72.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 99.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 73.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 212.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 207.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 14068.0 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 140.7x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 10867.8 GB/s at 0.002 ms. The conservative physical lower bound is 0.042 ms, so the cell is 27.2x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 233016.9 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2330.2x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 179916.5 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 449.8x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 237133.8 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2371.3x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 184872.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 462.2x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 123022.7 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1230.2x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 101526.3 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 253.8x faster than the bound.
