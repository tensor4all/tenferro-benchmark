# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261225_184242/run.yaml`
- Timestamp: `2026-12-25T18:42:42.634936+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261225_184242`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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

- CSV: `data/results/amd-cpu/cpu/public_api/20261225_184242/cpu_public_api_t1_20261225_184242.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261225_184242/cpu_public_api_t4_20261225_184242.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 1 | `448x448` | 1.781 ± 0.013 | - | 1.749 ± 0.008 | - | 4.845 ± 0.051 | 2.633 ± 0.022 | 2.711 ± 2.119 | - |
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 1.170 ± 0.006 | - | 1.153 ± 0.025 | - | 1.879 ± 0.055 | 1.997 ± 0.987 | 1.612 ± 0.168 | - |
| cpu/complex | `conj` | - | c64 | 1 | `16777216` | 100.631 ± 2.358 | - | 101.566 ± 1.191 | - | 103.150 ± 2.394 | 98.893 ± 1.599 | 111.803 ± 3.181 | 129.527 ± 4.992 |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 35.985 ± 0.903 | - | 35.872 ± 0.370 | - | 36.275 ± 0.622 | 55.662 ± 1.271 | 122.615 ± 1.817 | 64.779 ± 4.159 |
| cpu/complex | `div` | - | c64 | 1 | `8388608` | 78.912 ± 1.353 | - | 79.860 ± 2.072 | - | 83.286 ± 0.515 | 80.165 ± 0.760 | 106.562 ± 1.167 | 100.729 ± 2.045 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 31.842 ± 0.349 | - | 31.558 ± 0.653 | - | 27.216 ± 1.054 | 43.371 ± 1.577 | 98.609 ± 1.278 | 45.146 ± 0.270 |
| cpu/complex | `dot_general` | - | c64 | 1 | `640x640` | 19.293 ± 0.157 | - | 19.247 ± 0.084 | - | 48.136 ± 1.211 | 53.609 ± 3.903 | 28.304 ± 0.313 | - |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 11.409 ± 0.188 | - | 11.255 ± 0.346 | - | 26.447 ± 0.503 | 24.182 ± 0.300 | 13.321 ± 0.166 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 1 | `640x640` | 19.827 ± 0.249 | - | unsupported | - | 48.075 ± 0.802 | 61.986 ± 0.963 | 28.736 ± 4.215 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 11.585 ± 0.121 | - | unsupported | - | 26.722 ± 0.176 | 25.081 ± 0.986 | 16.414 ± 4.380 | - |
| cpu/complex | `eig` | - | c64 | 1 | `112x112` | 4.634 ± 0.034 | - | 4.628 ± 0.060 | - | 9.830 ± 0.066 | 9.127 ± 0.098 | 9.417 ± 0.244 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 6.068 ± 0.097 | - | 6.219 ± 0.071 | - | 9.709 ± 0.116 | 12.169 ± 0.287 | 11.014 ± 2.938 | - |
| cpu/complex | `exp` | - | c64 | 1 | `4194304` | 60.199 ± 0.849 | - | 59.729 ± 0.660 | - | 92.453 ± 1.008 | 72.617 ± 4.196 | 72.488 ± 15.964 | 68.105 ± 3.155 |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 23.321 ± 0.605 | - | 23.112 ± 1.577 | - | 31.793 ± 0.637 | 37.888 ± 0.776 | 66.916 ± 6.077 | 31.014 ± 8.039 |
| cpu/complex | `log` | - | c64 | 1 | `4194304` | 77.035 ± 0.386 | - | 81.347 ± 2.548 | - | 118.358 ± 1.260 | 131.112 ± 1.923 | 103.922 ± 5.547 | 112.297 ± 16.763 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 40.743 ± 6.098 | - | 35.420 ± 0.673 | - | 45.238 ± 0.607 | 53.062 ± 1.786 | 106.570 ± 2.743 | 52.326 ± 14.343 |
| cpu/complex | `mul` | - | c64 | 1 | `8388608` | 54.625 ± 1.145 | - | 53.856 ± 0.425 | - | 58.525 ± 3.058 | 60.916 ± 1.223 | 68.692 ± 2.139 | 78.761 ± 0.494 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 20.434 ± 0.425 | - | 20.292 ± 0.414 | - | 20.857 ± 0.367 | 31.690 ± 4.995 | 64.090 ± 1.940 | 31.770 ± 0.621 |
| cpu/complex | `norm_fro` | - | c64 | 1 | `2048x1536` | 1.333 ± 0.024 | - | 13.588 ± 0.107 | - | 15.659 ± 0.166 | 14.790 ± 0.397 | 3.655 ± 0.012 | - |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.693 ± 0.131 | - | 6.911 ± 0.104 | - | 7.385 ± 7.860 | 2.051 ± 0.251 | 3.618 ± 0.041 | - |
| cpu/complex | `qr` | - | c64 | 1 | `256x256` | 3.710 ± 0.021 | - | 3.745 ± 0.221 | - | 8.834 ± 0.193 | 4.992 ± 0.051 | 5.956 ± 0.110 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 2.496 ± 0.070 | - | 2.508 ± 0.038 | - | 4.741 ± 0.025 | 4.582 ± 0.060 | 5.550 ± 0.043 | - |
| cpu/complex | `solve` | - | c64 | 1 | `384x384,rhs=8` | 2.234 ± 0.012 | - | 2.187 ± 0.007 | - | 5.087 ± 0.042 | 3.226 ± 0.042 | 2.973 ± 0.026 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 1.594 ± 0.025 | - | 1.537 ± 0.036 | - | 2.675 ± 0.055 | 2.994 ± 0.643 | 1.986 ± 0.010 | - |
| cpu/complex | `svd` | - | c64 | 1 | `160x160` | 3.278 ± 0.028 | - | 3.256 ± 0.030 | - | 6.486 ± 0.024 | 3.777 ± 0.031 | 3.631 ± 0.050 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 3.426 ± 0.047 | - | 3.375 ± 0.055 | - | 4.534 ± 0.110 | 3.725 ± 0.093 | 3.990 ± 0.108 | - |
| cpu/complex | `tensordot` | - | c64 | 1 | `640x640` | 19.671 ± 0.177 | - | 19.782 ± 0.446 | - | 47.151 ± 0.345 | 56.130 ± 0.717 | 25.416 ± 0.496 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 11.415 ± 0.200 | - | 11.478 ± 0.152 | - | 26.796 ± 0.506 | 23.565 ± 0.422 | 11.860 ± 0.279 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 1 | `1024x1024` | 21.546 ± 0.179 | - | unsupported | - | 45.842 ± 2.445 | 44.749 ± 0.788 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 12.528 ± 0.148 | - | unsupported | - | 23.883 ± 0.302 | 22.897 ± 0.667 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 1 | `33554432` | 99.101 ± 0.634 | - | 100.218 ± 2.029 | - | 96.711 ± 1.511 | 112.967 ± 1.651 | 120.676 ± 39.176 | 181.343 ± 16.643 |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 34.729 ± 3.189 | - | 33.134 ± 0.422 | - | 35.743 ± 1.379 | 58.322 ± 2.696 | 115.668 ± 48.170 | 77.739 ± 5.439 |
| cpu/elementwise_reduction | `add` | - | f64 | 1 | `33554432` | 105.860 ± 0.999 | - | 100.946 ± 1.329 | - | 107.150 ± 2.212 | 126.973 ± 2.241 | 129.636 ± 5.633 | 175.505 ± 8.400 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 39.664 ± 3.010 | - | 38.530 ± 1.048 | - | 38.136 ± 0.887 | 64.924 ± 1.669 | 127.712 ± 6.921 | 76.811 ± 2.585 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 1 | `4194304` | 10.343 ± 0.116 | - | 30.858 ± 0.360 | - | 56.821 ± 3.173 | 38.240 ± 0.661 | 56.478 ± 11.049 | 60.861 ± 10.508 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 6.624 ± 0.481 | - | 16.088 ± 0.531 | - | 27.280 ± 0.649 | 19.149 ± 0.204 | 54.550 ± 2.345 | 24.465 ± 12.976 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 1 | `8388608` | 6.560 ± 0.563 | - | 6.707 ± 0.666 | - | 29.468 ± 0.313 | 37.804 ± 1.187 | 39.955 ± 13.670 | 57.904 ± 12.070 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 7.023 ± 0.455 | - | 6.806 ± 0.306 | - | 10.790 ± 0.294 | 18.948 ± 0.707 | 35.752 ± 10.218 | 17.821 ± 15.300 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 1 | `33554432` | 14.701 ± 0.103 | - | 14.752 ± 0.096 | - | 34.939 ± 0.710 | 37.095 ± 1.473 | 19.062 ± 7.100 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 14.359 ± 0.970 | - | 13.548 ± 0.668 | - | 14.064 ± 0.226 | 18.330 ± 0.372 | 15.825 ± 0.310 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 1 | `8388608` | 10.357 ± 0.085 | - | 10.497 ± 0.075 | - | 47.589 ± 0.667 | 109.452 ± 1.456 | 64.836 ± 9.988 | 68.784 ± 11.046 |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 4.521 ± 0.056 | - | 4.479 ± 0.078 | - | 19.344 ± 1.845 | 50.834 ± 0.481 | 67.451 ± 10.364 | 24.104 ± 18.952 |
| cpu/elementwise_reduction | `div` | - | f64 | 1 | `33554432` | 108.054 ± 1.959 | - | 107.168 ± 2.286 | - | 107.673 ± 1.574 | 125.194 ± 3.065 | 130.015 ± 21.689 | 203.076 ± 22.699 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 34.632 ± 0.848 | - | 37.945 ± 1.087 | - | 37.715 ± 1.488 | 65.518 ± 2.530 | 132.030 ± 1.782 | 82.183 ± 3.148 |
| cpu/elementwise_reduction | `exp` | - | f64 | 1 | `8388608` | 5.450 ± 0.034 | - | 5.436 ± 0.027 | - | 36.754 ± 0.482 | 33.424 ± 0.509 | 50.884 ± 16.111 | 58.075 ± 16.396 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 3.181 ± 0.115 | - | 3.262 ± 0.326 | - | 14.541 ± 0.441 | 16.718 ± 0.211 | 50.955 ± 15.571 | 21.403 ± 18.378 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 1 | `4194304` | 7.761 ± 0.027 | - | 7.932 ± 0.074 | - | 18.303 ± 0.123 | 17.182 ± 0.281 | 28.644 ± 9.849 | 30.072 ± 13.917 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 3.122 ± 0.036 | - | 3.131 ± 0.067 | - | 6.781 ± 0.245 | 8.976 ± 0.160 | 29.459 ± 0.565 | 12.926 ± 13.151 |
| cpu/elementwise_reduction | `log` | - | f64 | 1 | `8388608` | 10.265 ± 0.102 | - | 10.425 ± 0.105 | - | 42.142 ± 1.053 | 57.667 ± 4.627 | 57.855 ± 14.485 | 60.046 ± 14.753 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 4.874 ± 0.050 | - | 4.899 ± 0.079 | - | 14.855 ± 0.770 | 29.369 ± 1.812 | 59.705 ± 14.310 | 25.181 ± 16.505 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 1 | `4194304` | 5.646 ± 0.093 | - | 5.425 ± 0.052 | - | 18.082 ± 0.642 | 26.140 ± 0.909 | 31.503 ± 9.488 | 36.831 ± 8.786 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 2.614 ± 0.060 | - | 2.660 ± 0.041 | - | 6.739 ± 0.234 | 13.683 ± 0.430 | 33.784 ± 1.119 | 14.507 ± 13.704 |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 1 | `1024x64` | 0.179 ± 0.002 | 0.180 ± 0.001 | unsupported | - | unsupported | 0.373 ± 0.008 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.094 ± 0.002 | 0.094 ± 0.002 | unsupported | - | unsupported | 0.269 ± 0.013 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 1 | `1024x64` | 0.166 ± 0.003 | 0.165 ± 0.002 | unsupported | - | unsupported | 0.358 ± 0.021 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.089 ± 0.001 | 0.122 ± 0.048 | unsupported | - | unsupported | 0.228 ± 0.007 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 1 | `33554432` | 110.876 ± 1.193 | - | 108.957 ± 2.494 | - | 109.872 ± 0.600 | 126.109 ± 2.218 | 134.958 ± 38.816 | 196.729 ± 20.911 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 43.006 ± 0.820 | - | 39.562 ± 1.232 | - | 37.011 ± 0.474 | 63.751 ± 2.003 | 140.399 ± 3.714 | 79.867 ± 13.534 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 1 | `33554432` | 110.786 ± 1.214 | - | 111.677 ± 0.335 | - | 108.957 ± 1.762 | 127.098 ± 8.893 | 138.933 ± 3.335 | 195.039 ± 16.969 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 39.300 ± 3.225 | - | 41.775 ± 0.950 | - | 36.795 ± 4.896 | 63.006 ± 2.132 | 140.167 ± 14.057 | 82.275 ± 6.718 |
| cpu/elementwise_reduction | `mul` | - | f64 | 1 | `33554432` | 107.593 ± 2.858 | - | 105.621 ± 0.505 | - | 108.773 ± 2.051 | 125.255 ± 1.923 | 124.800 ± 11.142 | 201.005 ± 1.522 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 39.175 ± 0.775 | - | 37.198 ± 2.513 | - | 37.597 ± 0.386 | 66.422 ± 1.103 | 127.945 ± 35.065 | 74.729 ± 17.165 |
| cpu/elementwise_reduction | `neg` | - | f64 | 1 | `33554432` | 101.687 ± 2.889 | - | 103.040 ± 1.198 | - | 99.988 ± 2.934 | 114.654 ± 2.435 | 125.385 ± 3.179 | 176.259 ± 5.094 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 37.108 ± 0.369 | - | 36.778 ± 0.796 | - | 35.035 ± 0.914 | 58.693 ± 2.170 | 121.472 ± 18.096 | 76.735 ± 0.371 |
| cpu/elementwise_reduction | `pow` | - | f64 | 1 | `4194304` | 42.443 ± 0.800 | - | 42.567 ± 0.488 | - | 30.491 ± 0.580 | 57.266 ± 1.657 | 112.561 ± 0.828 | 85.298 ± 19.440 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 18.839 ± 0.137 | - | 18.908 ± 0.475 | - | 11.980 ± 0.119 | 27.766 ± 0.369 | 120.552 ± 10.175 | 35.004 ± 18.551 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 1 | `8192x4096` | 13.408 ± 0.094 | - | 13.451 ± 0.081 | - | 7.216 ± 0.100 | 61.098 ± 3.519 | 11.777 ± 0.199 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 6.149 ± 0.327 | - | 6.082 ± 0.374 | - | 5.291 ± 0.232 | 31.850 ± 0.269 | 13.915 ± 3.675 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.688 ± 0.064 | - | 1.633 ± 0.017 | - | 0.882 ± 0.040 | 3.693 ± 0.050 | 1.455 ± 0.161 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.710 ± 0.029 | - | 0.705 ± 0.026 | - | 0.329 ± 0.035 | 2.077 ± 0.038 | 1.225 ± 0.098 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.168 ± 0.040 | - | 0.700 ± 0.049 | - | 2.475 ± 0.048 | 1.433 ± 0.038 | 1.087 ± 0.234 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.534 ± 0.023 | - | 0.548 ± 0.025 | - | 0.937 ± 0.022 | 1.564 ± 0.055 | 0.817 ± 0.056 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 1 | `8192x4096` | 12.272 ± 0.639 | - | 12.364 ± 0.102 | - | 7.221 ± 0.036 | 61.812 ± 1.041 | 12.167 ± 0.078 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 6.205 ± 0.319 | - | 5.804 ± 0.323 | - | 5.207 ± 0.125 | 31.526 ± 0.077 | 13.998 ± 0.422 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.544 ± 0.016 | - | 1.564 ± 0.012 | - | 0.761 ± 0.010 | 3.757 ± 0.064 | 1.366 ± 0.123 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.693 ± 0.019 | - | 0.688 ± 0.014 | - | 0.280 ± 0.023 | 3.132 ± 0.855 | 1.196 ± 0.169 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.113 ± 0.018 | - | 0.666 ± 0.024 | - | 2.197 ± 0.029 | 1.624 ± 0.015 | 1.010 ± 0.089 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.568 ± 0.090 | - | 0.573 ± 0.042 | - | 0.954 ± 0.048 | 0.978 ± 0.043 | 0.809 ± 0.055 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 1 | `8192x4096` | 6.835 ± 0.051 | - | 6.452 ± 0.083 | - | 6.244 ± 0.062 | 28.118 ± 0.256 | 7.437 ± 0.184 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 6.036 ± 0.160 | - | 6.154 ± 0.506 | - | 5.217 ± 0.096 | 15.511 ± 0.264 | 7.005 ± 0.117 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.582 ± 0.010 | - | 0.678 ± 0.041 | - | 0.577 ± 0.024 | 1.072 ± 0.017 | 0.640 ± 0.079 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.299 ± 0.019 | - | 0.339 ± 0.075 | - | 0.307 ± 0.033 | 0.689 ± 0.032 | 0.679 ± 0.049 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 0.986 ± 0.062 | - | 1.071 ± 0.078 | - | 1.990 ± 0.031 | 1.289 ± 0.019 | 0.811 ± 0.204 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.601 ± 0.037 | - | 0.684 ± 0.054 | - | 1.066 ± 0.024 | 0.867 ± 0.021 | 0.865 ± 0.063 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 1 | `8192x4096` | 6.553 ± 0.027 | - | 6.415 ± 0.367 | - | 6.287 ± 0.135 | 22.093 ± 0.266 | 7.138 ± 0.125 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 6.215 ± 0.472 | - | 6.757 ± 0.483 | - | 5.247 ± 0.078 | 12.429 ± 0.225 | 6.880 ± 0.156 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.698 ± 0.039 | - | 0.569 ± 0.017 | - | 0.584 ± 0.016 | 1.028 ± 0.055 | 0.709 ± 0.081 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.291 ± 0.043 | - | 0.289 ± 0.039 | - | 0.236 ± 0.041 | 0.662 ± 0.028 | 0.677 ± 0.121 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.654 ± 0.012 | 0.652 ± 0.015 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.259 ± 0.036 | 0.276 ± 0.031 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.083 ± 0.021 | 1.101 ± 0.011 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.595 ± 0.036 | 0.580 ± 0.010 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.094 ± 0.085 | - | 0.648 ± 0.050 | - | 2.006 ± 0.015 | 1.365 ± 0.110 | 0.924 ± 0.066 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.567 ± 0.032 | - | 0.622 ± 0.072 | - | 1.051 ± 0.020 | 0.880 ± 0.031 | 1.082 ± 0.333 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 1 | `8388608` | 27.032 ± 0.641 | - | 29.394 ± 1.281 | - | 47.033 ± 0.143 | 58.726 ± 0.447 | 70.355 ± 23.356 | 78.657 ± 10.968 |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 11.456 ± 0.179 | - | 11.484 ± 0.207 | - | 20.649 ± 0.325 | 31.620 ± 0.265 | 69.550 ± 16.438 | 34.153 ± 12.413 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 1 | `33554432` | 101.783 ± 0.380 | - | 102.210 ± 2.291 | - | 117.879 ± 1.984 | 179.748 ± 2.195 | 220.512 ± 4.699 | 228.543 ± 14.833 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 33.598 ± 1.103 | - | 34.709 ± 1.959 | - | 38.391 ± 1.594 | 93.139 ± 2.010 | 220.870 ± 10.167 | 99.017 ± 43.069 |
| cpu/elementwise_reduction | `select` | - | f64 | 1 | `33554432` | 108.193 ± 0.572 | - | 109.094 ± 0.188 | - | 123.831 ± 0.654 | 140.038 ± 3.757 | 137.680 ± 11.961 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 37.454 ± 1.235 | - | 39.806 ± 0.606 | - | 41.297 ± 0.743 | 70.216 ± 4.241 | 136.665 ± 1.793 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 1 | `33554432` | 103.974 ± 1.749 | - | 103.232 ± 1.402 | - | 105.576 ± 2.476 | 117.827 ± 4.793 | 131.927 ± 62.194 | 165.993 ± 3.239 |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 34.740 ± 0.676 | - | 38.414 ± 0.457 | - | 38.382 ± 0.887 | 60.525 ± 0.485 | 126.990 ± 40.220 | 71.025 ± 2.936 |
| cpu/elementwise_reduction | `sin` | - | f64 | 1 | `8388608` | 7.783 ± 0.075 | - | 7.991 ± 0.202 | - | 48.465 ± 0.501 | 108.447 ± 1.707 | 55.680 ± 16.159 | 68.708 ± 11.829 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 3.698 ± 0.055 | - | 3.763 ± 0.071 | - | 19.105 ± 0.198 | 50.721 ± 1.251 | 54.816 ± 9.359 | 23.440 ± 10.614 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 1 | `33554432` | 99.747 ± 1.919 | - | 99.565 ± 1.548 | - | 154.530 ± 3.451 | 112.049 ± 2.916 | 186.057 ± 2.896 | 180.454 ± 7.626 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 35.501 ± 0.916 | - | 36.083 ± 1.117 | - | 54.452 ± 1.255 | 58.216 ± 1.129 | 183.483 ± 12.203 | 80.310 ± 25.718 |
| cpu/elementwise_reduction | `sub` | - | f64 | 1 | `33554432` | 103.992 ± 0.484 | - | 103.337 ± 1.309 | - | 107.593 ± 2.106 | 126.149 ± 1.382 | 127.378 ± 11.561 | 197.509 ± 16.411 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 38.362 ± 2.331 | - | 39.270 ± 1.557 | - | 37.550 ± 0.504 | 65.538 ± 1.594 | 132.921 ± 2.384 | 85.207 ± 1.983 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 1 | `8388608` | 18.936 ± 0.181 | - | 19.009 ± 0.216 | - | 62.092 ± 1.336 | 32.043 ± 0.690 | 62.779 ± 14.993 | 67.039 ± 13.334 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 10.829 ± 0.867 | - | 10.749 ± 0.902 | - | 26.141 ± 0.560 | 15.343 ± 0.341 | 68.501 ± 15.813 | 26.466 ± 15.159 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 1 | `33554432` | 110.821 ± 1.176 | 109.837 ± 0.409 | unsupported | - | 125.943 ± 1.325 | 138.869 ± 2.055 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 39.752 ± 0.916 | 36.039 ± 0.488 | unsupported | - | 41.683 ± 0.847 | 70.121 ± 5.637 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 1 | `1048576+1048576` | 0.607 ± 0.019 | - | 0.605 ± 0.034 | - | 0.482 ± 0.018 | 0.653 ± 0.045 | 1.180 ± 5.347 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.325 ± 0.046 | - | 0.320 ± 0.078 | - | 0.299 ± 0.036 | 0.759 ± 0.037 | 6.617 ± 3.199 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 1 | `4194304 -> 2097152` | 0.574 ± 0.038 | - | 0.584 ± 0.078 | - | 0.560 ± 0.034 | 0.588 ± 0.070 | 0.935 ± 1.348 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.487 ± 0.142 | - | 0.322 ± 0.090 | - | 0.288 ± 0.069 | 0.388 ± 0.030 | 1.072 ± 1.431 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 1 | `2097152` | 0.894 ± 0.133 | - | unsupported | - | 0.906 ± 0.144 | 0.788 ± 0.197 | 6.823 ± 11.615 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.554 ± 0.072 | - | unsupported | - | 0.461 ± 0.033 | 0.767 ± 0.094 | 4.363 ± 8.499 | - |
| cpu/indexing_layout | `gather` | - | f64 | 1 | `262144` | 0.313 ± 0.011 | - | 0.320 ± 0.013 | - | 0.447 ± 0.012 | 0.262 ± 0.031 | 1.025 ± 0.069 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.201 ± 0.051 | - | 0.201 ± 0.013 | - | 0.259 ± 0.023 | 0.169 ± 0.034 | 1.009 ± 0.158 | - |
| cpu/indexing_layout | `pad` | - | f64 | 1 | `2097152` | 0.487 ± 0.018 | - | 0.620 ± 0.137 | - | 0.722 ± 0.045 | 0.719 ± 0.007 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.329 ± 0.094 | - | 0.330 ± 0.054 | - | 0.428 ± 0.039 | 0.442 ± 0.037 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 1 | `2097152` | 0.598 ± 0.027 | - | 0.546 ± 0.087 | - | 0.557 ± 0.021 | 0.556 ± 0.070 | 1.312 ± 5.632 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.312 ± 0.051 | - | 0.347 ± 0.079 | - | 0.287 ± 0.030 | 0.361 ± 0.050 | 5.300 ± 8.660 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 1 | `262144` | 0.499 ± 0.011 | - | 0.495 ± 0.010 | - | 0.267 ± 0.054 | 0.256 ± 0.014 | 1.113 ± 0.134 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 0.726 ± 0.024 | - | 0.720 ± 0.007 | - | 0.306 ± 0.012 | 0.291 ± 0.027 | 1.225 ± 0.148 | - |
| cpu/indexing_layout | `slice` | - | f64 | 1 | `4194304 -> 2096128` | 1.166 ± 0.150 | - | 0.001 ± 0.000 | - | 1.343 ± 0.060 | 0.989 ± 0.146 | 8.204 ± 0.655 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.601 ± 0.101 | - | 0.001 ± 0.000 | - | 0.614 ± 0.122 | 0.838 ± 0.072 | 8.900 ± 1.617 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x2x2` | 0.065 ± 0.000 | - | 0.065 ± 0.001 | - | 0.056 ± 0.000 | 0.073 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x4x4` | 0.111 ± 0.001 | - | 0.112 ± 0.001 | - | 0.080 ± 0.004 | 0.123 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x8x8` | 0.215 ± 0.010 | - | 0.243 ± 0.009 | - | 0.205 ± 0.013 | 0.232 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x128x128` | 0.026 ± 0.000 | - | 0.027 ± 0.000 | - | 0.131 ± 0.003 | 0.081 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.025 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x128x128` | 0.208 ± 0.010 | - | 0.219 ± 0.011 | - | 1.065 ± 0.010 | 0.501 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x32x32` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.026 ± 0.000 | 0.037 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.067 ± 0.000 | - | 0.096 ± 0.002 | - | 0.061 ± 0.000 | 0.070 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.114 ± 0.001 | - | 0.158 ± 0.003 | - | 0.091 ± 0.001 | 0.107 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.096 ± 0.001 | - | 0.094 ± 0.003 | - | 0.229 ± 0.002 | 0.245 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.047 ± 0.001 | - | 0.049 ± 0.001 | - | 0.121 ± 0.002 | 0.096 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.006 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.006 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.134 ± 0.004 | - | 0.131 ± 0.003 | - | 0.990 ± 0.005 | 0.984 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.018 ± 0.000 | - | 0.019 ± 0.000 | - | 0.036 ± 0.000 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x2x2` | 0.395 ± 0.013 | - | 0.396 ± 0.007 | - | 0.522 ± 0.008 | 0.641 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x4x4` | 1.653 ± 0.017 | - | 1.657 ± 0.013 | - | 1.761 ± 0.009 | 2.036 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x8x8` | 5.012 ± 0.030 | - | 4.981 ± 0.065 | - | 5.311 ± 0.070 | 7.360 ± 0.208 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x128x128` | 1.199 ± 0.008 | - | 1.201 ± 0.008 | - | 2.562 ± 0.025 | 1.884 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x32x32` | 0.063 ± 0.002 | - | 0.064 ± 0.000 | - | 0.086 ± 0.001 | 0.121 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x8x8` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | - | 0.021 ± 0.000 | 0.048 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x8x8` | 0.021 ± 0.000 | - | 0.022 ± 0.000 | - | 0.025 ± 0.000 | 0.057 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x128x128` | 9.777 ± 0.133 | - | 9.641 ± 0.075 | - | 21.406 ± 0.920 | 14.903 ± 0.640 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x32x32` | 0.488 ± 0.010 | - | 0.498 ± 0.007 | - | 0.669 ± 0.032 | 0.766 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x4x4` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.018 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x8x8` | 0.040 ± 0.000 | - | 0.042 ± 0.000 | - | 0.046 ± 0.000 | 0.088 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.181 ± 0.003 | - | 0.184 ± 0.006 | - | 0.774 ± 0.014 | 0.701 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.645 ± 0.009 | - | 0.644 ± 0.010 | - | 1.844 ± 0.016 | 1.821 ± 0.075 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 1.887 ± 0.039 | - | 1.836 ± 0.052 | - | 7.108 ± 0.050 | 4.909 ± 0.084 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 1.383 ± 0.009 | - | 1.388 ± 0.407 | - | 1.786 ± 0.044 | 7.008 ± 1.034 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.072 ± 0.001 | - | 0.091 ± 0.002 | - | 0.120 ± 0.003 | 0.136 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | - | 0.011 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | - | 0.014 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.018 ± 0.000 | - | 0.023 ± 0.002 | - | 0.021 ± 0.000 | 0.037 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.013 ± 0.000 | - | 0.017 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.023 ± 0.000 | - | 0.030 ± 0.002 | - | 0.027 ± 0.000 | 0.044 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 4.566 ± 0.258 | - | 4.410 ± 0.090 | - | 14.128 ± 0.298 | 17.983 ± 1.602 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.222 ± 0.014 | - | 0.227 ± 0.009 | - | 0.926 ± 0.008 | 1.196 ± 1.817 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.016 ± 0.000 | - | 0.022 ± 0.002 | - | 0.019 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.045 ± 0.000 | - | 0.056 ± 0.002 | - | 0.049 ± 0.001 | 0.074 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x2x2` | 0.338 ± 0.015 | - | 0.342 ± 0.008 | - | 0.312 ± 0.009 | 0.261 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x4x4` | 1.457 ± 0.011 | - | 1.465 ± 0.015 | - | 1.550 ± 0.008 | 1.529 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x8x8` | 4.487 ± 0.062 | - | 4.505 ± 0.089 | - | 4.716 ± 0.032 | 5.073 ± 0.091 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x128x128` | 0.976 ± 0.009 | - | 1.031 ± 0.013 | - | 1.127 ± 0.021 | 1.069 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x32x32` | 0.061 ± 0.002 | - | 0.061 ± 0.001 | - | 0.062 ± 0.000 | 0.091 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.002 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x8x8` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.018 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x8x8` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | - | 0.023 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x128x128` | 7.571 ± 0.066 | - | 7.510 ± 0.040 | - | 8.758 ± 0.052 | 8.036 ± 0.190 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x32x32` | 0.459 ± 0.009 | - | 0.451 ± 0.007 | - | 0.472 ± 0.012 | 0.584 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.016 ± 0.005 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x8x8` | 0.036 ± 0.000 | - | 0.037 ± 0.000 | - | 0.041 ± 0.000 | 0.064 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.346 ± 0.019 | - | 0.518 ± 0.011 | - | 0.510 ± 0.012 | 0.254 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 0.533 ± 0.010 | - | 0.544 ± 0.010 | - | 1.578 ± 0.016 | 1.358 ± 0.352 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 1.588 ± 0.017 | - | 1.628 ± 0.020 | - | 6.359 ± 0.087 | 3.776 ± 0.483 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 1.043 ± 0.015 | - | 1.380 ± 0.276 | - | 0.894 ± 0.044 | 1.304 ± 0.079 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.064 ± 0.002 | - | 0.079 ± 0.002 | - | 0.091 ± 0.002 | 0.089 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.015 ± 0.000 | - | 0.020 ± 0.000 | - | 0.019 ± 0.000 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.015 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.020 ± 0.000 | - | 0.026 ± 0.000 | - | 0.023 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 3.453 ± 0.077 | - | 3.492 ± 0.119 | - | 6.991 ± 0.319 | 9.818 ± 1.135 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.002 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.196 ± 0.010 | - | 0.197 ± 0.010 | - | 0.670 ± 0.010 | 0.325 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.013 ± 0.000 | - | 0.018 ± 0.000 | - | 0.023 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.038 ± 0.000 | - | 0.048 ± 0.002 | - | 0.041 ± 0.000 | 0.057 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x2x2` | 0.266 ± 0.018 | - | 0.267 ± 0.017 | - | 0.162 ± 0.009 | 0.262 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x4x4` | 0.972 ± 0.005 | - | 0.973 ± 0.005 | - | 0.815 ± 0.005 | 1.459 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x8x8` | 2.782 ± 0.064 | - | 2.862 ± 0.023 | - | 2.527 ± 0.015 | 5.045 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x128x128` | 0.419 ± 0.010 | - | 0.414 ± 0.008 | - | 0.490 ± 0.007 | 1.039 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x32x32` | 0.031 ± 0.001 | - | 0.032 ± 0.001 | - | 0.032 ± 0.000 | 0.096 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.002 | - | 0.007 ± 0.001 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.001 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.001 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.016 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x128x128` | 3.253 ± 0.030 | - | 3.214 ± 0.009 | - | 3.904 ± 0.039 | 7.854 ± 0.123 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x32x32` | 0.236 ± 0.007 | - | 0.238 ± 0.008 | - | 0.206 ± 0.001 | 0.573 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x8x8` | 0.023 ± 0.000 | - | 0.024 ± 0.000 | - | 0.025 ± 0.000 | 0.067 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.290 ± 0.010 | - | 0.423 ± 0.011 | - | 0.273 ± 0.010 | 0.270 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 0.388 ± 0.009 | - | 0.393 ± 0.011 | - | 0.828 ± 0.193 | 1.038 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 1.036 ± 0.015 | - | 1.048 ± 0.007 | - | 4.954 ± 4.007 | 3.183 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.470 ± 0.010 | - | 0.592 ± 0.009 | - | 0.554 ± 0.047 | 1.370 ± 0.650 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.001 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.036 ± 0.007 | - | 0.044 ± 0.002 | - | 0.039 ± 0.001 | 0.098 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.013 ± 0.003 | - | 0.014 ± 0.000 | - | 0.014 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.016 ± 0.003 | - | 0.018 ± 0.000 | - | 0.016 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.404 ± 0.128 | - | 1.349 ± 0.070 | - | 4.335 ± 0.034 | 10.993 ± 5.363 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.007 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.099 ± 0.002 | - | 0.102 ± 0.001 | - | 0.244 ± 0.008 | 0.324 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.010 ± 0.000 | - | 0.014 ± 0.000 | - | 0.016 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.026 ± 0.000 | - | 0.032 ± 0.000 | - | 0.025 ± 0.000 | 0.064 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x2x2` | 0.091 ± 0.000 | - | 0.092 ± 0.001 | - | 0.123 ± 0.001 | 0.089 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x4x4` | 0.166 ± 0.007 | - | 0.166 ± 0.003 | - | 0.167 ± 0.002 | 0.152 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x8x8` | 0.466 ± 0.014 | - | 0.477 ± 0.011 | - | 0.375 ± 0.009 | 0.419 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x128x128` | 0.084 ± 0.001 | - | 0.084 ± 0.002 | - | 0.125 ± 0.005 | 0.142 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x32x32` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.014 ± 0.000 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x64x24` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.015 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.002 | - | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x128x128` | 0.625 ± 0.006 | - | 0.664 ± 0.010 | - | 0.952 ± 0.007 | 0.917 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x32x32` | 0.041 ± 0.000 | - | 0.042 ± 0.001 | - | 0.057 ± 0.000 | 0.074 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.095 ± 0.000 | - | 0.142 ± 0.001 | - | 0.114 ± 0.001 | 0.088 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.174 ± 0.017 | - | 0.284 ± 0.008 | - | 0.156 ± 0.002 | 0.143 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.232 ± 0.002 | - | 0.242 ± 0.012 | - | 0.257 ± 0.012 | 0.429 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.135 ± 0.004 | - | 0.130 ± 0.002 | - | 0.157 ± 0.004 | 0.147 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.015 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.008 ± 0.000 | - | 0.013 ± 0.003 | - | 0.023 ± 0.001 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.015 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.009 ± 0.000 | - | 0.013 ± 0.001 | - | 0.025 ± 0.000 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.015 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.001 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.000 | 0.010 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.018 ± 0.001 | 0.010 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.000 | 0.012 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.018 ± 0.000 | 0.013 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.323 ± 0.015 | - | 0.321 ± 0.013 | - | 0.503 ± 0.015 | 0.681 ± 0.071 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.031 ± 0.001 | - | 0.033 ± 0.000 | - | 0.047 ± 0.000 | 0.104 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.018 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.020 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x2x2` | 0.197 ± 0.016 | - | 0.202 ± 0.001 | - | 0.144 ± 0.011 | 0.198 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x4x4` | 0.475 ± 0.010 | - | 0.472 ± 0.009 | - | 0.387 ± 0.010 | 0.527 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x8x8` | 1.293 ± 0.018 | - | 1.277 ± 0.014 | - | 1.024 ± 0.013 | 1.515 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x128x128` | 0.225 ± 0.004 | - | 0.231 ± 0.019 | - | 0.489 ± 0.008 | 0.445 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x32x32` | 0.017 ± 0.001 | - | 0.017 ± 0.000 | - | 0.018 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x64x24` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.021 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x128x128` | 1.811 ± 0.033 | - | 1.805 ± 0.060 | - | 3.839 ± 0.017 | 3.275 ± 0.066 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x32x32` | 0.109 ± 0.004 | - | 0.111 ± 0.002 | - | 0.123 ± 0.004 | 0.148 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.011 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.202 ± 0.019 | - | 0.281 ± 0.012 | - | 0.211 ± 0.009 | 0.193 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.194 ± 0.013 | - | 0.205 ± 1.536 | - | 0.529 ± 0.011 | 0.544 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.518 ± 0.010 | - | 0.526 ± 0.013 | - | 1.410 ± 0.018 | 0.928 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.243 ± 0.012 | - | 0.315 ± 0.015 | - | 0.416 ± 0.017 | 0.544 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.002 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.019 ± 0.001 | - | 0.023 ± 0.001 | - | 0.029 ± 0.000 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.015 ± 0.000 | - | 0.021 ± 0.000 | - | 0.030 ± 0.001 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.002 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 0.946 ± 0.022 | - | 0.889 ± 0.006 | - | 3.157 ± 0.064 | 4.575 ± 0.516 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.061 ± 0.005 | - | 0.062 ± 0.001 | - | 0.182 ± 0.002 | 0.143 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.013 ± 0.000 | - | 0.018 ± 0.000 | - | 0.018 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.127 ± 0.001 | - | 0.099 ± 0.001 | - | 0.063 ± 0.004 | 0.193 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.184 ± 0.008 | - | 0.161 ± 0.001 | - | 0.089 ± 0.001 | 0.306 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.480 ± 0.009 | - | 0.463 ± 0.016 | - | 0.324 ± 0.011 | 0.607 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x128x128,rhs=1` | 0.057 ± 0.002 | - | 0.056 ± 0.001 | - | 0.104 ± 0.002 | 0.124 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.011 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x32x32,rhs=1` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.017 ± 0.001 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.011 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.011 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x128x128,rhs=1` | 0.417 ± 0.010 | - | 0.429 ± 0.015 | - | 0.791 ± 0.007 | 0.699 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x32x32,rhs=1` | 0.035 ± 0.000 | - | 0.036 ± 0.000 | - | 0.056 ± 0.001 | 0.074 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.014 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.131 ± 0.001 | - | 0.145 ± 0.005 | - | 0.086 ± 0.001 | 0.213 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.099 ± 0.001 | - | 0.103 ± 0.001 | - | 0.115 ± 0.001 | 0.284 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.232 ± 0.002 | - | 0.218 ± 0.002 | - | 0.277 ± 0.012 | 0.664 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.085 ± 0.003 | - | 0.081 ± 0.002 | - | 0.131 ± 0.002 | 0.109 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.025 ± 0.001 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.018 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | - | 0.019 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.219 ± 0.007 | - | 0.235 ± 0.011 | - | 0.425 ± 0.033 | 0.508 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.019 ± 0.002 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.028 ± 0.000 | - | 0.030 ± 0.000 | - | 0.045 ± 0.000 | 0.109 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.019 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.021 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x2x2` | 0.918 ± 0.008 | - | 0.902 ± 0.005 | - | 1.110 ± 0.007 | 1.446 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x4x4` | 3.010 ± 0.031 | - | 3.021 ± 0.036 | - | 3.973 ± 0.025 | 3.907 ± 0.079 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x8x8` | 8.777 ± 0.320 | - | 8.703 ± 0.056 | - | 12.480 ± 0.085 | 11.528 ± 0.110 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x128x128` | 2.233 ± 0.015 | - | 2.234 ± 0.018 | - | 4.459 ± 0.027 | 3.120 ± 0.114 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x32x32` | 0.120 ± 0.001 | - | 0.121 ± 0.001 | - | 0.165 ± 0.013 | 0.162 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x64x24` | 0.089 ± 0.001 | - | 0.090 ± 0.001 | - | 0.152 ± 0.007 | 0.163 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.018 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.017 ± 0.001 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x8x8` | 0.027 ± 0.000 | - | 0.028 ± 0.000 | - | 0.042 ± 0.000 | 0.043 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x4x4` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.021 ± 0.001 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x8x8` | 0.036 ± 0.003 | - | 0.037 ± 0.000 | - | 0.055 ± 0.000 | 0.056 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x128x128` | 17.558 ± 0.270 | - | 17.720 ± 0.304 | - | 37.056 ± 0.590 | 24.446 ± 0.520 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x2x2` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x32x32` | 0.938 ± 0.012 | - | 0.938 ± 0.003 | - | 1.283 ± 0.005 | 1.139 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x4x4` | 0.025 ± 0.000 | - | 0.026 ± 0.000 | - | 0.036 ± 0.000 | 0.040 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x8x8` | 0.071 ± 0.000 | - | 0.072 ± 0.004 | - | 0.102 ± 0.000 | 0.119 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 0.362 ± 0.015 | - | 0.362 ± 0.014 | - | 1.180 ± 0.483 | 1.560 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 1.076 ± 0.010 | - | 1.093 ± 0.012 | - | 4.280 ± 0.043 | 1.961 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 3.134 ± 0.049 | - | 3.164 ± 0.036 | - | 15.766 ± 0.212 | 6.048 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 2.364 ± 0.078 | - | 2.408 ± 0.062 | - | 3.768 ± 0.093 | 3.731 ± 0.328 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.132 ± 0.001 | - | 0.155 ± 0.005 | - | 0.237 ± 0.014 | 0.169 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.095 ± 0.001 | - | 0.116 ± 0.002 | - | 0.202 ± 0.007 | 0.162 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.012 ± 0.000 | - | 0.016 ± 0.000 | - | 0.020 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.014 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.012 ± 0.000 | - | 0.016 ± 0.000 | - | 0.018 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.031 ± 0.000 | - | 0.038 ± 0.002 | - | 0.046 ± 0.001 | 0.045 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.015 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.015 ± 0.000 | - | 0.020 ± 0.000 | - | 0.022 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.040 ± 0.000 | - | 0.048 ± 0.002 | - | 0.060 ± 0.001 | 0.058 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 8.347 ± 0.095 | - | 8.308 ± 0.088 | - | 30.696 ± 0.613 | 36.014 ± 19.932 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.010 ± 0.000 | - | 0.015 ± 0.002 | - | 0.021 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.372 ± 0.012 | - | 0.359 ± 0.016 | - | 1.741 ± 0.097 | 0.646 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.028 ± 0.000 | - | 0.035 ± 0.002 | - | 0.039 ± 0.001 | 0.040 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.077 ± 0.000 | - | 0.094 ± 0.002 | - | 0.112 ± 0.000 | 0.118 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x2x2` | 0.698 ± 0.009 | - | 0.690 ± 0.013 | - | 0.873 ± 0.004 | 0.937 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x4x4` | 2.336 ± 0.008 | - | 2.351 ± 0.014 | - | 3.506 ± 0.020 | 3.080 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x8x8` | 7.477 ± 0.018 | - | 7.588 ± 0.063 | - | 10.995 ± 0.103 | 9.368 ± 0.074 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x128x128` | 1.415 ± 0.024 | - | 1.429 ± 0.014 | - | 1.938 ± 0.032 | 1.630 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x32x32` | 0.096 ± 0.001 | - | 0.097 ± 0.000 | - | 0.114 ± 0.001 | 0.135 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x64x24` | 0.068 ± 0.001 | - | 0.068 ± 0.001 | - | 0.091 ± 0.002 | 0.114 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.017 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.003 | - | 0.009 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.001 | - | 0.017 ± 0.002 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x8x8` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | - | 0.036 ± 0.000 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.019 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x8x8` | 0.029 ± 0.000 | - | 0.030 ± 0.000 | - | 0.047 ± 0.000 | 0.045 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x128x128` | 11.273 ± 0.109 | - | 11.810 ± 0.296 | - | 15.217 ± 0.356 | 12.576 ± 0.101 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x32x32` | 0.748 ± 0.005 | - | 0.747 ± 0.003 | - | 0.884 ± 0.004 | 0.866 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x4x4` | 0.020 ± 0.000 | - | 0.021 ± 0.000 | - | 0.033 ± 0.000 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x8x8` | 0.058 ± 0.000 | - | 0.059 ± 0.001 | - | 0.089 ± 0.001 | 0.095 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.787 ± 0.004 | - | 1.105 ± 0.005 | - | 1.222 ± 0.375 | 0.994 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 0.904 ± 0.007 | - | 0.906 ± 0.038 | - | 3.606 ± 0.041 | 1.599 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 2.641 ± 0.116 | - | 2.612 ± 0.059 | - | 14.363 ± 0.139 | 5.392 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 1.558 ± 0.011 | - | 1.573 ± 0.233 | - | 2.197 ± 0.027 | 2.219 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.106 ± 0.002 | - | 0.122 ± 0.002 | - | 0.169 ± 0.010 | 0.143 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.005 ± 0.001 | - | 0.008 ± 0.000 | - | 0.009 ± 0.001 | 0.014 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.072 ± 0.002 | - | 0.085 ± 0.002 | - | 0.127 ± 0.003 | 0.161 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.010 ± 0.000 | - | 0.014 ± 0.000 | - | 0.017 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.013 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.013 ± 0.003 | - | 0.015 ± 0.003 | - | 0.016 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.026 ± 0.000 | - | 0.032 ± 0.000 | - | 0.037 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.014 ± 0.004 | - | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.024 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.034 ± 0.000 | - | 0.041 ± 0.002 | - | 0.048 ± 0.000 | 0.050 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 5.302 ± 0.064 | - | 5.213 ± 0.034 | - | 16.945 ± 0.163 | 17.363 ± 5.077 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.009 ± 0.000 | - | 0.014 ± 0.001 | - | 0.018 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.270 ± 0.016 | - | 0.268 ± 0.003 | - | 1.299 ± 0.013 | 0.423 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.023 ± 0.000 | - | 0.030 ± 0.000 | - | 0.034 ± 0.000 | 0.036 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.066 ± 0.000 | - | 0.080 ± 0.002 | - | 0.092 ± 0.000 | 0.096 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x2x2` | 0.395 ± 0.011 | - | unsupported | - | 0.227 ± 0.009 | 0.478 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x4x4` | 1.568 ± 0.024 | - | unsupported | - | 1.469 ± 0.014 | 1.924 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x8x8` | 4.409 ± 0.041 | - | unsupported | - | 3.959 ± 0.021 | 4.847 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x128x128` | 0.863 ± 0.007 | - | unsupported | - | 0.862 ± 0.007 | 0.814 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.005 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x32x32` | 0.043 ± 0.000 | - | unsupported | - | 0.043 ± 0.001 | 0.050 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x64x24` | 0.032 ± 0.007 | - | unsupported | - | 0.036 ± 0.001 | 0.041 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x8x8` | 0.014 ± 0.000 | - | unsupported | - | 0.017 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.009 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x8x8` | 0.018 ± 0.000 | - | unsupported | - | 0.020 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x128x128` | 6.870 ± 0.038 | - | unsupported | - | 6.749 ± 0.040 | 6.309 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x32x32` | 0.323 ± 0.008 | - | unsupported | - | 0.311 ± 0.007 | 0.345 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x4x4` | 0.013 ± 0.000 | - | unsupported | - | 0.017 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x8x8` | 0.035 ± 0.000 | - | unsupported | - | 0.035 ± 0.000 | 0.042 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.411 ± 0.005 | - | unsupported | - | 0.388 ± 0.011 | 0.456 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 0.579 ± 0.007 | - | unsupported | - | 1.585 ± 0.017 | 1.139 ± 0.061 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.547 ± 0.018 | - | unsupported | - | 5.623 ± 0.058 | 2.577 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 0.997 ± 0.010 | - | unsupported | - | 1.108 ± 0.014 | 1.011 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.053 ± 0.003 | - | unsupported | - | 0.059 ± 0.003 | 0.051 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.041 ± 0.002 | - | unsupported | - | 0.052 ± 0.002 | 0.058 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.015 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.018 ± 0.000 | - | unsupported | - | 0.018 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | unsupported | - | 0.016 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.024 ± 0.000 | - | unsupported | - | 0.022 ± 0.000 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 2.522 ± 0.033 | - | unsupported | - | 8.405 ± 0.092 | 8.763 ± 0.711 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.125 ± 0.002 | - | unsupported | - | 0.426 ± 0.093 | 0.214 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.014 ± 0.000 | - | unsupported | - | 0.025 ± 0.002 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.045 ± 0.002 | - | unsupported | - | 0.038 ± 0.000 | 0.044 ± 0.001 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.926 ± 0.006 | - | unsupported | - | 0.828 ± 0.008 | 2.627 ± 0.079 | 2.027 ± 0.264 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.078 ± 0.000 | - | unsupported | - | 0.040 ± 0.005 | 0.085 ± 0.002 | 0.105 ± 0.015 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.136 ± 0.001 | - | unsupported | - | 0.056 ± 0.001 | 0.136 ± 0.002 | 0.172 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.352 ± 0.012 | - | unsupported | - | 0.186 ± 0.011 | 0.337 ± 0.012 | 0.344 ± 0.241 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.444 ± 0.011 | - | unsupported | - | 0.406 ± 0.017 | 0.792 ± 0.289 | 2.034 ± 0.218 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.126 ± 0.027 | - | unsupported | - | 0.042 ± 0.002 | 0.075 ± 0.002 | 0.081 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.201 ± 0.042 | - | unsupported | - | 0.054 ± 0.001 | 0.127 ± 0.002 | 0.125 ± 0.012 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.158 ± 0.002 | - | unsupported | - | 0.112 ± 0.001 | 0.403 ± 0.017 | 0.539 ± 0.019 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.441 ± 0.013 | - | unsupported | - | 0.295 ± 0.010 | 0.587 ± 0.011 | 0.286 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.035 ± 0.000 | - | unsupported | - | 0.028 ± 0.000 | 0.137 ± 0.015 | 0.046 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.044 ± 0.000 | - | unsupported | - | 0.036 ± 0.000 | 0.161 ± 0.012 | 0.076 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.147 ± 0.001 | - | unsupported | - | 0.132 ± 0.001 | 0.270 ± 0.013 | 0.137 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.232 ± 0.012 | - | unsupported | - | 0.385 ± 0.009 | 0.620 ± 0.072 | 0.275 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.058 ± 0.002 | - | unsupported | - | 0.049 ± 0.001 | 0.142 ± 0.004 | 0.043 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.070 ± 0.003 | - | unsupported | - | 0.065 ± 0.002 | 0.184 ± 0.005 | 0.072 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.099 ± 0.001 | - | unsupported | - | 0.171 ± 0.003 | 0.282 ± 0.019 | 0.133 ± 0.006 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.246 ± 0.012 | - | 0.232 ± 0.011 | - | 0.158 ± 0.002 | 0.268 ± 0.010 | 0.167 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.027 ± 0.000 | - | 0.028 ± 0.001 | - | 0.050 ± 0.001 | 0.063 ± 0.002 | 0.033 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.032 ± 0.001 | - | 0.034 ± 0.000 | - | 0.064 ± 0.001 | 0.077 ± 0.002 | 0.049 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.089 ± 0.001 | - | 0.096 ± 0.001 | - | 0.093 ± 0.001 | 0.127 ± 0.013 | 0.085 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.109 ± 0.001 | - | 0.112 ± 0.001 | - | 0.194 ± 0.004 | 0.378 ± 0.066 | 0.172 ± 0.014 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.045 ± 0.001 | - | 0.047 ± 0.002 | - | 0.081 ± 0.002 | 0.062 ± 0.001 | 0.032 ± 0.008 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.034 ± 0.000 | - | 0.054 ± 0.002 | - | 0.096 ± 0.010 | 0.078 ± 0.002 | 0.046 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.052 ± 0.001 | - | 0.053 ± 0.001 | - | 0.128 ± 0.002 | 0.150 ± 0.010 | 0.082 ± 0.001 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 1 | `1536x1536` | 17.754 ± 0.285 | - | 18.458 ± 0.092 | - | 59.120 ± 1.411 | 58.804 ± 0.628 | 28.504 ± 24.650 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 11.031 ± 0.199 | - | 10.695 ± 0.060 | - | 24.570 ± 0.187 | 45.954 ± 13.818 | 30.506 ± 7.145 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 1 | `1024x1024` | 11.109 ± 0.244 | - | 9.245 ± 0.034 | - | 23.472 ± 2.699 | 15.482 ± 0.171 | 12.571 ± 0.242 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 8.912 ± 0.155 | - | 5.547 ± 0.059 | - | 9.878 ± 0.200 | 8.781 ± 0.205 | 7.701 ± 2.922 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 1 | `160x160` | 4.987 ± 0.046 | - | 4.906 ± 0.035 | - | 6.403 ± 0.042 | 5.629 ± 0.036 | 5.417 ± 0.161 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 6.066 ± 0.056 | - | 6.113 ± 0.667 | - | 7.915 ± 0.197 | 7.816 ± 0.131 | 7.371 ± 0.129 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 1 | `192x192` | 6.287 ± 0.066 | - | 6.280 ± 0.128 | - | 6.902 ± 1.500 | 6.925 ± 0.096 | 6.811 ± 0.133 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 7.982 ± 0.037 | - | 7.887 ± 0.335 | - | 8.515 ± 0.071 | 10.066 ± 0.313 | 9.571 ± 1.041 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 1 | `512x512` | 8.983 ± 0.073 | - | 9.056 ± 0.052 | - | 14.433 ± 0.171 | 23.695 ± 0.191 | 9.684 ± 0.190 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 8.373 ± 0.177 | - | 8.155 ± 0.209 | - | 12.162 ± 0.211 | 22.855 ± 2.629 | 8.629 ± 0.161 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `256x128` | 0.159 ± 0.003 | 0.160 ± 0.002 | unsupported | - | 0.400 ± 0.069 | 0.496 ± 0.021 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `768x384` | 2.852 ± 0.089 | 2.814 ± 0.073 | unsupported | - | 6.560 ± 0.122 | 5.811 ± 0.202 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.190 ± 0.012 | 0.193 ± 0.003 | unsupported | - | 0.407 ± 0.011 | 0.910 ± 1.472 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 2.187 ± 0.460 | 2.333 ± 0.148 | unsupported | - | 4.611 ± 0.058 | 5.855 ± 0.261 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 1 | `768x768` | 15.547 ± 0.136 | - | 15.879 ± 0.165 | - | 33.508 ± 0.504 | 24.756 ± 0.405 | 16.789 ± 0.131 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 9.039 ± 0.089 | - | 9.202 ± 0.300 | - | 18.519 ± 0.252 | 15.038 ± 3.191 | 10.112 ± 8.135 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 1 | `768x384,rhs=16` | - | 8.011 ± 0.036 | 7.846 ± 0.038 | - | 7.265 ± 0.165 | 36.236 ± 0.435 | 4.592 ± 0.034 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 5.329 ± 0.143 | 5.251 ± 0.072 | - | 5.015 ± 0.157 | 35.902 ± 0.456 | 4.128 ± 1.054 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 1 | `1024x1024` | 11.001 ± 0.203 | - | 11.360 ± 0.068 | - | 26.509 ± 1.543 | 23.217 ± 0.238 | 21.495 ± 10.121 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 8.642 ± 0.486 | - | 8.575 ± 0.097 | - | 13.612 ± 0.183 | 18.884 ± 6.627 | 17.660 ± 13.680 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 1 | `2048x2048` | 0.679 ± 0.013 | - | 0.623 ± 0.035 | - | 0.883 ± 0.040 | 3.940 ± 0.023 | 2.581 ± 0.045 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.262 ± 0.026 | - | 0.312 ± 0.066 | - | 1.027 ± 0.045 | 11.578 ± 0.653 | 2.555 ± 0.019 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 1 | `512x256` | 8.218 ± 0.155 | - | 8.513 ± 0.190 | - | 16.234 ± 0.256 | 12.633 ± 0.164 | 12.870 ± 0.328 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 9.174 ± 0.076 | - | 9.092 ± 0.068 | - | 13.853 ± 0.140 | 14.576 ± 0.459 | 12.258 ± 2.403 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 1 | `512x256` | 8.356 ± 0.169 | - | 8.360 ± 0.086 | - | 16.627 ± 0.276 | 12.654 ± 0.268 | 12.751 ± 0.242 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 9.201 ± 0.209 | - | 8.939 ± 0.255 | - | 13.951 ± 0.286 | 14.505 ± 0.199 | 12.083 ± 2.320 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `256x128` | 0.646 ± 0.016 | 0.656 ± 0.006 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `768x384` | 13.217 ± 0.329 | 12.078 ± 0.288 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.589 ± 0.039 | 0.574 ± 0.012 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 8.070 ± 0.811 | 8.528 ± 0.975 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `256x128` | 0.637 ± 0.013 | 0.658 ± 0.008 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `768x384` | 12.658 ± 0.246 | 12.930 ± 0.640 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.598 ± 0.039 | 0.582 ± 0.006 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 8.809 ± 0.565 | 8.214 ± 0.913 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 1 | `1024x1024` | 11.070 ± 0.135 | - | 9.382 ± 0.076 | - | 22.506 ± 0.557 | 15.248 ± 0.360 | 12.395 ± 0.350 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 8.977 ± 0.077 | - | 5.372 ± 0.080 | - | 9.764 ± 0.152 | 8.985 ± 0.584 | 7.775 ± 2.437 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 1 | `768x384` | - | 27.106 ± 0.258 | 26.926 ± 0.219 | - | 48.041 ± 0.650 | 39.640 ± 1.051 | 39.239 ± 1.157 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 16.937 ± 0.377 | 16.730 ± 0.089 | - | 32.487 ± 0.653 | 34.119 ± 1.265 | 33.951 ± 0.997 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 1 | `4096x4096,rhs=64` | 15.227 ± 0.272 | - | 15.631 ± 0.067 | - | 25.924 ± 0.273 | 123.198 ± 3.769 | 18.720 ± 0.330 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 9.324 ± 0.038 | - | 9.184 ± 1.372 | - | 19.827 ± 2.533 | 104.764 ± 18.164 | 13.682 ± 0.217 | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `1024x64` | 0.052 ± 0.000 | 0.052 ± 0.000 | 0.052 ± 0.001 | 1 | 0.078 ± 0.001 | 0.134 ± 0.008 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `4096x256` | 0.781 ± 0.002 | 0.785 ± 0.008 | 0.797 ± 0.008 | 1 | 1.204 ± 0.006 | 1.144 ± 0.196 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.037 ± 0.005 | 0.036 ± 0.000 | 0.037 ± 0.004 | 1 | 0.062 ± 0.002 | 0.096 ± 0.014 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.355 ± 0.003 | 0.360 ± 0.008 | 0.360 ± 0.003 | 1 | 0.817 ± 0.016 | 0.230 ± 0.323 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `1024x64` | 0.024 ± 0.000 | 0.025 ± 0.000 | 0.025 ± 0.000 | 1 | 0.020 ± 0.001 | 0.190 ± 0.008 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `4096x256` | 0.371 ± 0.005 | 0.384 ± 0.014 | 0.386 ± 0.004 | 1 | 0.966 ± 0.013 | 2.042 ± 0.033 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.022 ± 0.003 | 0.022 ± 0.000 | 0.024 ± 0.002 | 1 | 0.066 ± 0.027 | 0.107 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.202 ± 0.008 | 0.216 ± 0.030 | 0.212 ± 0.003 | 1 | 0.411 ± 0.036 | 0.882 ± 0.017 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `1024x64` | 0.089 ± 0.002 | 0.087 ± 0.001 | 0.088 ± 0.002 | 1 | 0.089 ± 0.001 | 0.149 ± 0.007 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `4096x256` | 1.353 ± 0.008 | 1.361 ± 0.009 | 1.371 ± 0.019 | 1 | 2.075 ± 0.040 | 1.483 ± 0.044 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.046 ± 0.000 | 0.045 ± 0.000 | 0.047 ± 0.000 | 1 | 0.061 ± 0.001 | 0.104 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 0.572 ± 0.012 | 0.589 ± 0.009 | 0.579 ± 0.002 | 1 | 0.813 ± 0.007 | 0.866 ± 0.034 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.027 ± 0.001 | 0.027 ± 0.001 | 0.101 ± 0.002 | 11 | 0.075 ± 0.000 | 0.142 ± 0.007 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.306 ± 0.005 | 0.315 ± 0.002 | 0.492 ± 0.010 | 11 | 0.751 ± 0.006 | 1.557 ± 0.038 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.024 ± 0.000 | 0.023 ± 0.011 | 0.109 ± 0.002 | 11 | 0.056 ± 0.002 | 0.137 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.145 ± 0.002 | 0.141 ± 0.008 | 0.588 ± 0.009 | 11 | 0.535 ± 0.008 | 0.949 ± 0.082 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.025 ± 0.002 | 0.024 ± 0.002 | 0.038 ± 0.002 | 11 | 0.157 ± 0.001 | 0.131 ± 0.007 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.474 ± 0.017 | 0.479 ± 0.016 | 0.424 ± 0.006 | 11 | 1.183 ± 0.055 | 1.396 ± 0.060 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.030 ± 0.001 | 0.030 ± 0.001 | 0.092 ± 0.004 | 11 | 0.111 ± 0.006 | 0.126 ± 0.005 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.266 ± 0.008 | 0.275 ± 0.003 | 0.396 ± 0.022 | 11 | 1.238 ± 0.033 | 0.904 ± 0.050 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.071 ± 0.003 | 0.070 ± 0.001 | 0.125 ± 0.001 | 10 | 0.029 ± 0.000 | 0.203 ± 0.020 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.826 ± 0.008 | 0.837 ± 0.117 | 0.906 ± 0.022 | 10 | 0.463 ± 0.006 | 2.542 ± 0.012 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.048 ± 0.001 | 0.051 ± 0.020 | 0.133 ± 0.032 | 10 | 0.041 ± 0.002 | 0.197 ± 0.003 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.404 ± 0.003 | 0.407 ± 0.005 | 0.821 ± 0.023 | 10 | 0.453 ± 0.017 | 1.455 ± 0.160 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.053 ± 0.003 | 0.053 ± 0.004 | 0.052 ± 0.001 | 10 | 0.028 ± 0.001 | 0.149 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.840 ± 0.021 | 0.845 ± 0.008 | 0.584 ± 0.013 | 10 | 0.640 ± 0.005 | 1.764 ± 0.064 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.039 ± 0.001 | 0.039 ± 0.001 | 0.109 ± 0.002 | 10 | 0.097 ± 0.017 | 0.136 ± 0.010 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.433 ± 0.015 | 0.429 ± 0.004 | 0.483 ± 0.029 | 10 | 0.631 ± 0.006 | 1.039 ± 0.249 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.129 ± 0.001 | 0.130 ± 0.003 | 0.162 ± 0.002 | 13 | unsupported | 0.212 ± 0.010 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 1.930 ± 0.024 | 1.936 ± 0.032 | 1.199 ± 0.015 | 13 | unsupported | 3.334 ± 0.092 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.072 ± 0.002 | 0.073 ± 0.001 | 0.178 ± 0.007 | 13 | unsupported | 0.223 ± 0.003 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.927 ± 0.019 | 0.936 ± 0.006 | 1.093 ± 0.022 | 13 | unsupported | 2.043 ± 0.219 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.114 ± 0.004 | 0.110 ± 0.002 | 0.069 ± 0.001 | 13 | unsupported | 0.158 ± 0.009 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.826 ± 0.051 | 1.835 ± 0.022 | 0.846 ± 0.023 | 13 | unsupported | 2.511 ± 0.026 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.072 ± 0.001 | 0.072 ± 0.001 | 0.156 ± 0.052 | 13 | unsupported | 0.156 ± 0.014 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.955 ± 0.025 | 0.954 ± 0.020 | 0.702 ± 0.040 | 13 | unsupported | 1.383 ± 0.172 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.003 | 3 | 0.008 ± 0.000 | 0.042 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.062 ± 0.002 | 0.061 ± 0.002 | 0.062 ± 0.002 | 3 | 0.045 ± 0.002 | 0.215 ± 0.004 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.018 ± 0.000 | 0.020 ± 0.000 | 0.020 ± 0.001 | 3 | 0.010 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.053 ± 0.002 | 0.055 ± 0.003 | 0.055 ± 0.002 | 3 | 0.050 ± 0.009 | 0.130 ± 0.010 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.002 | 3 | 0.010 ± 0.000 | 0.037 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.062 ± 0.002 | 0.064 ± 0.002 | 0.062 ± 0.002 | 3 | 0.190 ± 0.002 | 0.115 ± 0.003 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.019 ± 0.000 | 0.019 ± 0.022 | 0.019 ± 0.000 | 3 | 0.011 ± 0.000 | 0.027 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.061 ± 0.005 | 0.064 ± 0.002 | 0.062 ± 0.002 | 3 | 0.070 ± 0.003 | 0.104 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.015 ± 0.002 | 0.015 ± 0.003 | 0.060 ± 0.000 | 7 | 0.023 ± 0.001 | 0.151 ± 0.005 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.182 ± 0.002 | 0.188 ± 0.005 | 0.272 ± 0.012 | 7 | 0.275 ± 0.009 | 1.494 ± 0.041 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.019 ± 0.001 | 0.019 ± 0.001 | 0.055 ± 0.001 | 7 | 0.071 ± 0.002 | 0.127 ± 0.001 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.106 ± 0.010 | 0.099 ± 0.018 | 0.303 ± 0.012 | 7 | 0.446 ± 0.022 | 0.955 ± 0.031 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.013 ± 0.003 | 0.014 ± 0.003 | 0.022 ± 0.001 | 7 | 0.103 ± 0.002 | 0.140 ± 0.006 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.352 ± 0.022 | 0.363 ± 0.012 | 0.224 ± 0.010 | 7 | 0.845 ± 0.010 | 1.509 ± 0.049 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.022 ± 0.002 | 0.022 ± 0.002 | 0.046 ± 0.004 | 7 | 0.156 ± 0.002 | 0.116 ± 0.001 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.189 ± 0.010 | 0.193 ± 0.006 | 0.203 ± 0.004 | 7 | 1.848 ± 0.122 | 0.930 ± 0.055 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `1024x64` | 0.017 ± 0.000 | 0.017 ± 0.000 | 0.018 ± 0.000 | 1 | 0.017 ± 0.000 | 0.145 ± 0.003 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `4096x256` | 0.261 ± 0.002 | 0.281 ± 0.002 | 0.272 ± 0.003 | 1 | 0.968 ± 0.011 | 1.346 ± 0.018 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.019 ± 0.000 | 0.019 ± 0.000 | 0.021 ± 0.001 | 1 | 0.055 ± 0.002 | 0.094 ± 0.005 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.142 ± 0.003 | 0.150 ± 0.010 | 0.158 ± 0.010 | 1 | 0.398 ± 0.022 | 0.733 ± 0.035 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `1024x64` | 0.018 ± 0.000 | 0.018 ± 0.000 | 0.019 ± 0.000 | 1 | 0.017 ± 0.000 | 0.148 ± 0.007 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `4096x256` | 0.273 ± 0.001 | 0.291 ± 0.004 | 0.293 ± 0.012 | 1 | 0.974 ± 0.021 | 1.416 ± 0.063 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.019 ± 0.000 | 0.019 ± 0.000 | 0.020 ± 0.001 | 1 | 0.071 ± 0.004 | 0.097 ± 0.002 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.162 ± 0.027 | 0.162 ± 0.002 | 0.156 ± 0.003 | 1 | 0.407 ± 0.017 | 0.735 ± 0.187 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.028 ± 0.002 | 0.026 ± 0.001 | 0.145 ± 0.003 | 9 | 0.040 ± 0.000 | 0.208 ± 0.004 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.369 ± 0.006 | 0.355 ± 0.007 | 0.979 ± 0.017 | 9 | 0.545 ± 0.001 | 2.374 ± 0.050 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.026 ± 0.001 | 0.027 ± 0.002 | 0.133 ± 0.004 | 9 | 0.044 ± 0.001 | 0.194 ± 0.006 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.209 ± 0.007 | 0.200 ± 0.015 | 0.824 ± 0.018 | 9 | 0.229 ± 0.002 | 1.588 ± 0.091 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.029 ± 0.003 | 0.026 ± 0.003 | 0.052 ± 0.002 | 9 | 0.082 ± 0.003 | 0.150 ± 0.001 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.481 ± 0.016 | 0.457 ± 0.021 | 0.592 ± 0.018 | 9 | 1.767 ± 0.017 | 1.687 ± 0.032 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.031 ± 0.003 | 0.030 ± 0.001 | 0.105 ± 0.003 | 9 | 0.095 ± 0.001 | 0.138 ± 0.006 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.294 ± 0.005 | 0.263 ± 0.032 | 0.495 ± 0.488 | 9 | 0.623 ± 0.032 | 1.044 ± 0.054 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `1024x64` | 0.076 ± 0.000 | 0.076 ± 0.000 | 0.078 ± 0.001 | 1 | 0.081 ± 0.001 | 0.274 ± 0.013 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `4096x256` | 1.180 ± 0.011 | 1.190 ± 0.010 | 1.188 ± 0.016 | 1 | 2.018 ± 0.030 | 3.467 ± 0.065 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.043 ± 0.000 | 0.043 ± 0.004 | 0.044 ± 0.000 | 1 | 0.118 ± 0.003 | 0.157 ± 0.003 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 0.531 ± 0.010 | 0.545 ± 0.195 | 0.539 ± 0.010 | 1 | 0.780 ± 0.016 | 1.853 ± 0.053 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.454 ± 0.006 | 0.467 ± 0.004 | 0.454 ± 0.006 | 43 | 0.212 ± 0.002 | 0.138 ± 0.014 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 7.480 ± 0.082 | 7.508 ± 0.188 | 7.339 ± 0.044 | 49 | 4.579 ± 0.072 | 1.451 ± 0.035 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.384 ± 0.009 | 0.395 ± 0.015 | 0.383 ± 0.019 | 43 | 0.256 ± 0.018 | 0.103 ± 0.004 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 5.887 ± 0.117 | 5.791 ± 0.057 | 5.946 ± 0.049 | 49 | 2.058 ± 0.067 | 0.797 ± 0.039 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.446 ± 0.006 | 0.469 ± 0.003 | 0.455 ± 0.003 | 43 | 0.297 ± 0.008 | 0.166 ± 0.003 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 7.737 ± 0.123 | 7.813 ± 0.192 | 7.801 ± 0.222 | 49 | 4.633 ± 0.101 | 2.304 ± 0.021 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.392 ± 0.022 | 0.398 ± 0.006 | 0.377 ± 0.004 | 43 | 0.358 ± 0.034 | 0.113 ± 0.020 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 5.657 ± 0.086 | 6.082 ± 0.248 | 6.132 ± 0.647 | 49 | 2.513 ± 0.095 | 1.198 ± 0.025 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 1 | `33554432` | 19.425 ± 0.209 | - | unsupported | - | 20.021 ± 0.171 | - | 19.390 ± 0.189 | 98.010 ± 5.265 |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 19.253 ± 0.781 | - | unsupported | - | 18.230 ± 5.257 | - | 21.273 ± 0.447 | 32.922 ± 1.296 |
| cpu/output_reuse | `conj_into` | - | c64 | 1 | `16777216` | 13.319 ± 0.193 | - | unsupported | - | 13.142 ± 0.112 | - | 17.145 ± 1.403 | 17.197 ± 0.353 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 13.305 ± 0.254 | - | unsupported | - | 12.865 ± 0.352 | - | 14.105 ± 0.258 | 12.810 ± 0.357 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 1 | `33554432` | 12.758 ± 0.077 | - | unsupported | - | 13.384 ± 0.132 | - | 15.907 ± 0.898 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 12.840 ± 0.297 | - | unsupported | - | 12.912 ± 0.256 | - | 13.549 ± 0.071 | - |
| cpu/output_reuse | `div_into` | - | f64 | 1 | `33554432` | 19.314 ± 0.243 | - | unsupported | - | 19.820 ± 0.167 | - | 23.167 ± 1.128 | 75.458 ± 2.853 |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 18.859 ± 0.437 | - | unsupported | - | 18.298 ± 0.330 | - | 21.051 ± 0.295 | 33.876 ± 0.498 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 1 | `1024x1024` | 21.184 ± 0.211 | - | unsupported | - | 45.832 ± 1.409 | - | 24.978 ± 0.361 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 12.376 ± 0.271 | - | unsupported | - | 23.582 ± 0.128 | - | 13.007 ± 0.226 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 1 | `1024x1024` | 21.652 ± 0.153 | - | unsupported | - | 45.511 ± 0.948 | - | 24.218 ± 0.344 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 12.301 ± 0.241 | - | unsupported | - | 23.862 ± 2.355 | - | 13.301 ± 0.237 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 1 | `33554432` | 19.370 ± 0.064 | - | unsupported | - | 20.030 ± 0.119 | - | 25.486 ± 1.991 | 97.865 ± 8.240 |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 19.039 ± 0.294 | - | unsupported | - | 18.878 ± 0.464 | - | 21.227 ± 0.579 | 33.401 ± 1.213 |
| cpu/output_reuse | `neg_into` | - | f64 | 1 | `33554432` | 13.084 ± 0.076 | - | unsupported | - | 13.226 ± 0.465 | - | 17.340 ± 3.007 | 59.857 ± 5.099 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 13.042 ± 0.323 | - | unsupported | - | 12.836 ± 0.306 | - | 14.205 ± 0.249 | 23.691 ± 11.137 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `256x256,rhs=16` | 0.289 ± 0.003 | unsupported | unsupported | - | 0.633 ± 0.010 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `768x768,rhs=16` | 4.555 ± 0.061 | unsupported | unsupported | - | 9.779 ± 0.090 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.299 ± 0.004 | unsupported | unsupported | - | 0.469 ± 0.006 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 3.115 ± 0.100 | unsupported | unsupported | - | 5.369 ± 0.033 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 1 | `33554432` | 19.561 ± 0.257 | - | unsupported | - | 19.916 ± 0.231 | - | 23.627 ± 0.864 | 72.339 ± 4.486 |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 18.969 ± 0.487 | - | unsupported | - | 19.663 ± 0.899 | - | 21.146 ± 0.556 | 32.959 ± 1.539 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 1 | `8192x1 -> 8192x4096` | 95.121 ± 3.093 | - | 0.001 ± 0.000 | - | 90.625 ± 4.359 | 96.418 ± 3.258 | 117.622 ± 9.618 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 35.227 ± 0.756 | - | 0.001 ± 0.000 | - | 29.298 ± 0.739 | 50.308 ± 2.490 | 114.110 ± 3.892 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 1 | `33554432` | 54.440 ± 1.509 | - | 53.748 ± 0.933 | - | 52.700 ± 0.581 | 60.531 ± 3.316 | 65.331 ± 5.526 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 20.178 ± 1.922 | - | 20.894 ± 0.677 | - | 19.835 ± 0.251 | 33.798 ± 1.012 | 63.032 ± 2.021 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 1 | `8192 -> 8192x8192` | 183.423 ± 4.531 | - | 186.771 ± 1.211 | - | 189.244 ± 3.788 | 191.369 ± 9.058 | 236.884 ± 9.554 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 57.943 ± 0.717 | - | 61.450 ± 0.924 | - | 57.481 ± 3.211 | 99.915 ± 2.264 | 231.232 ± 11.273 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 1 | `8388608x2x2 -> 8388608x2` | 50.088 ± 0.560 | - | 48.871 ± 0.322 | - | 64.616 ± 0.781 | 53.374 ± 0.475 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 18.364 ± 0.157 | - | 18.367 ± 0.379 | - | 22.777 ± 0.449 | 28.632 ± 1.102 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 1 | `33554432 -> 8192x4096` | 114.391 ± 1.074 | - | 0.001 ± 0.000 | - | 98.753 ± 1.681 | 109.814 ± 2.460 | 138.464 ± 1.248 | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 36.908 ± 0.854 | - | 0.001 ± 0.000 | - | 34.814 ± 1.371 | 39.604 ± 7.843 | 141.296 ± 3.942 | - |
| cpu/structural_shape | `transpose` | - | f64 | 1 | `4096x4096` | 71.116 ± 0.936 | - | 0.001 ± 0.000 | - | 60.671 ± 0.727 | 61.783 ± 0.508 | 169.713 ± 12.846 | 122.626 ± 7.326 |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 29.618 ± 3.722 | - | 0.001 ± 0.000 | - | 62.132 ± 1.186 | 32.953 ± 0.858 | 169.125 ± 1.425 | 45.523 ± 1.906 |
| cpu/structural_shape | `tril` | - | f64 | 1 | `4096x4096` | 49.824 ± 0.344 | - | 49.365 ± 0.496 | - | 57.485 ± 0.805 | 59.138 ± 1.353 | 76.445 ± 1.389 | - |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 18.616 ± 0.086 | - | 18.199 ± 0.714 | - | 19.730 ± 0.925 | 29.459 ± 0.523 | 74.824 ± 0.408 | - |
| cpu/structural_shape | `triu` | - | f64 | 1 | `4096x4096` | 48.641 ± 1.087 | - | 49.158 ± 0.614 | - | 56.267 ± 2.037 | 54.150 ± 0.739 | 72.377 ± 12.760 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 17.659 ± 0.261 | - | 17.007 ± 0.188 | - | 19.142 ± 0.648 | 28.817 ± 0.476 | 74.431 ± 1.299 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 1 | `33554432 -> 8192x4096` | 0.001 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 4 | `33554432 -> 8192x4096` | 0.001 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 4 | `4194304 -> 2096128` | 0.001 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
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
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 5.972720 | 373295.00 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 2.857343 | 178583.94 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 2.872445 | 179527.81 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 4.306452 | 269153.25 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 1.505501 | 94093.81 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 1.511379 | 94461.19 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 5.732546 | 358284.12 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 2.649407 | 165587.94 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 2.642407 | 165150.44 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 3.641095 | 227568.44 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 1.428895 | 89305.94 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 1.958546 | 122409.12 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 10.463325 | 653957.81 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 10.429434 | 651839.62 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 4.151159 | 259447.44 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 4.419535 | 276220.94 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 17.323298 | 1082706.12 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 17.615291 | 1100955.69 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 9.527902 | 595493.88 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 9.274069 | 579629.31 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 7.932209 | 495763.06 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 6.395871 | 399741.94 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 2.544157 | 159009.81 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 2.555414 | 159713.38 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 92.968453 | 5810528.31 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 104.960435 | 6560027.19 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 45.633471 | 2852091.94 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 45.018769 | 2813673.06 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 14.563347 | 910209.19 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 6.506926 | 406682.88 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 3.033294 | 189580.88 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 3.090471 | 193154.44 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 93.681387 | 5855086.69 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 73.777994 | 4611124.62 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 34.991522 | 2186970.12 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 37.321651 | 2332603.19 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 10.330982 | 645686.38 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 10.488791 | 655549.44 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 211.478764 | 13217422.75 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 193.246072 | 12077879.50 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 9.420579 | 588786.19 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 9.189830 | 574364.38 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 129.128000 | 8070500.00 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 136.452033 | 8528252.06 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 10.191099 | 636943.69 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 10.531225 | 658201.56 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 202.528804 | 12658050.25 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 206.873612 | 12929600.75 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 9.560742 | 597546.38 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 9.310112 | 581882.00 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 140.947860 | 8809241.25 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 131.427139 | 8214196.19 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.565158 | 133830.59 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.981841 | 77841.27 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.301676 | 51588.69 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.323108 | 51923.56 |
| erf | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.316878 | 51826.22 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.152677 | 1144084.62 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.632140 | 1204017.50 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.246069 | 780758.62 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.279389 | 784923.62 |
| erf | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 6.374233 | 796779.12 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.162268 | 96285.44 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.988742 | 62324.09 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.355588 | 36806.06 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.274656 | 35541.50 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.352022 | 36750.34 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.836497 | 229562.12 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.533886 | 816735.75 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.842416 | 355302.00 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.880473 | 360059.12 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.877229 | 359653.62 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.144091 | 189751.42 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.267922 | 19811.28 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.553866 | 24279.16 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.592213 | 24878.33 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.618804 | 25293.81 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.338714 | 2042339.25 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.725430 | 965678.75 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.970624 | 371328.00 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.073218 | 384152.25 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.089924 | 386240.50 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.824949 | 106639.83 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.239681 | 66245.02 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.439240 | 22488.12 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.438879 | 22482.48 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.520664 | 23760.38 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.052262 | 881532.75 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.285546 | 410693.25 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.618872 | 202359.00 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.725233 | 215654.12 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.697731 | 212216.38 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.554467 | 149288.55 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.712048 | 89250.75 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.677276 | 88707.44 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.599367 | 87490.11 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.658918 | 88420.59 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.866358 | 1483294.75 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 16.599121 | 2074890.12 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.821704 | 1352713.00 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.886081 | 1360760.12 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 10.964480 | 1370560.00 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.651467 | 103929.17 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.934229 | 61472.33 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.918120 | 45595.62 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.905221 | 45394.08 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.988307 | 46692.30 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.931108 | 866388.50 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.507366 | 813420.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.573637 | 571704.62 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.715082 | 589385.25 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.630293 | 578786.62 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.090153 | 142033.64 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.823781 | 75371.58 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.724354 | 26943.03 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.741600 | 27212.50 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 6.432601 | 100509.39 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.456432 | 1557054.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.008017 | 751002.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.446097 | 305762.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.523725 | 315465.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.933272 | 491659.00 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.746695 | 136667.11 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.603548 | 56305.44 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.513482 | 23648.16 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.495935 | 23373.98 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.005481 | 109460.64 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.589315 | 948664.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.279442 | 534930.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.163372 | 145421.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.125164 | 140645.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.703544 | 587943.00 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.356502 | 130570.34 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.054781 | 157105.95 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.570480 | 24538.75 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.566044 | 24469.44 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.461241 | 38456.89 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.165577 | 1395697.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.461662 | 1182707.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.790426 | 473803.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.831468 | 478933.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.392913 | 424114.12 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.050213 | 125784.58 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.112633 | 111134.89 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.910454 | 29850.84 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.901841 | 29716.27 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.870672 | 91729.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.235880 | 904485.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 9.907326 | 1238415.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.127803 | 265975.38 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.196797 | 274599.62 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.168780 | 396097.50 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.993548 | 203024.19 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.859318 | 29051.84 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.556547 | 71196.05 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.474332 | 69911.44 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 7.988469 | 124819.83 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 20.337943 | 2542242.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 3.700249 | 462531.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.605964 | 825745.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.692996 | 836624.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.247596 | 905949.50 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.579261 | 196550.95 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.628781 | 41074.70 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.084922 | 48201.91 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.261621 | 50962.83 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 8.503920 | 132873.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.639680 | 1454960.00 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.624259 | 453032.38 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.232647 | 404080.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.255841 | 406980.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.565776 | 820722.00 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.540756 | 149074.31 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.783554 | 27868.03 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.368556 | 52633.69 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.407726 | 53245.72 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.326532 | 51977.06 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.112741 | 1764092.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.120071 | 640008.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.721810 | 840226.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.759186 | 844898.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.672232 | 584029.00 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.714036 | 136156.81 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.176315 | 96504.92 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.489621 | 38900.33 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.490122 | 38908.16 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.996918 | 109326.84 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.308299 | 1038537.38 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.047214 | 630901.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.465539 | 433192.38 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.435664 | 429458.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.865355 | 483169.38 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.542150 | 211596.09 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.275324 | 129301.94 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 8.298980 | 129671.56 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 10.367786 | 161996.66 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 26.669576 | 3333697.00 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 15.436159 | 1929519.88 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 15.485203 | 1935650.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.593873 | 1199234.12 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.283057 | 223172.77 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.617675 | 72151.17 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.640099 | 72501.55 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 11.360908 | 177514.19 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.343764 | 2042970.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.415192 | 926899.00 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.486760 | 935845.00 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 8.747981 | 1093497.62 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.083809 | 157559.52 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 7.272845 | 113638.20 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 7.037177 | 109955.89 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.393109 | 68642.33 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 20.084530 | 2510566.25 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 14.608233 | 1826029.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 14.676938 | 1834617.25 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 6.765686 | 845710.75 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.984057 | 156000.89 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.579126 | 71548.84 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.601890 | 71904.53 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 9.979405 | 155928.20 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.065771 | 1383221.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.640403 | 955050.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.632391 | 954048.88 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.617248 | 702156.00 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.674792 | 41793.62 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.537034 | 8391.16 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.575302 | 8989.09 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.601091 | 9392.05 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.626740 | 9792.81 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.716451 | 214556.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.363782 | 45472.75 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.494449 | 61806.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.487659 | 60957.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.499357 | 62419.62 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.846302 | 28848.47 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.654190 | 10221.72 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.176902 | 18389.09 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.252667 | 19572.92 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.282773 | 20043.33 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.040005 | 130000.63 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.401067 | 50133.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.425014 | 53126.75 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.442380 | 55297.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.440597 | 55074.62 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.353025 | 36766.02 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.663406 | 10365.72 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.427508 | 6679.81 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.474990 | 7421.72 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.468671 | 7322.98 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 0.918151 | 114768.88 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.516969 | 189621.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.496573 | 62071.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.510133 | 63766.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.499147 | 62393.38 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.731187 | 27049.80 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.684116 | 10689.31 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.190102 | 18595.34 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.234771 | 19293.30 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.240679 | 19385.61 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.832891 | 104111.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.562652 | 70331.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.491544 | 61443.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.515921 | 64490.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.495070 | 61883.75 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.663292 | 150988.94 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.442396 | 22537.44 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.931743 | 14558.48 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.937170 | 14643.28 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.827752 | 59808.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.949985 | 1493748.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 2.202148 | 275268.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.459663 | 182457.88 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.500014 | 187501.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.173184 | 271648.00 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.145917 | 127279.95 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.570122 | 71408.16 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.230995 | 19234.30 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.194639 | 18666.23 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.493662 | 54588.47 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.638520 | 954815.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.565881 | 445735.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.851640 | 106455.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.790918 | 98864.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.422460 | 302807.50 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.953436 | 139897.44 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.590640 | 102978.75 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.858962 | 13421.28 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.895978 | 13999.66 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.384849 | 21638.27 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.070046 | 1508755.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.762651 | 845331.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.816129 | 352016.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.905294 | 363161.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 1.794871 | 224358.88 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.398076 | 115594.94 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.954658 | 155541.53 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.397687 | 21838.86 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.404277 | 21941.83 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.951471 | 46116.73 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.437665 | 929708.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 14.785334 | 1848166.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.511981 | 188997.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.545451 | 193181.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.627255 | 203406.88 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.301714 | 145339.28 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.082431 | 16912.98 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.091024 | 17047.25 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.094439 | 17100.61 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.132808 | 17700.12 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.765470 | 1345683.75 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.743337 | 967917.12 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.084179 | 260522.37 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.244712 | 280589.00 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.178772 | 272346.50 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.015726 | 93995.72 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.535796 | 55246.81 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.211865 | 18935.39 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.230103 | 19220.36 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.341653 | 20963.33 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.864567 | 733070.88 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.183121 | 397890.12 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.136852 | 142106.50 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.198956 | 149869.50 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.265177 | 158147.12 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.447735 | 147620.86 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.117084 | 17454.44 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.141530 | 17836.41 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.141881 | 17841.89 |
| silu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.184936 | 18514.62 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.331097 | 1416387.12 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.789307 | 973663.38 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.183360 | 272920.00 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.326617 | 290827.12 |
| silu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.344033 | 293004.12 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.221006 | 97203.22 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.516331 | 70567.67 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.226518 | 19164.34 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.240920 | 19389.38 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.302813 | 20356.45 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.878389 | 734798.62 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.254849 | 406856.12 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.294761 | 161845.12 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.295242 | 161905.25 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.248582 | 156072.75 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.304980 | 207890.31 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 2.581393 | 40334.27 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.783954 | 27874.28 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.692044 | 26438.19 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 9.311735 | 145495.86 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.995900 | 2374487.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.362894 | 545361.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.948670 | 368583.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.842930 | 355366.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.828547 | 978568.38 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.409295 | 193895.23 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.804988 | 43827.94 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.692033 | 26438.02 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.713726 | 26776.97 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 8.503290 | 132863.91 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 12.705854 | 1588231.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.832135 | 229016.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.670931 | 208866.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.602227 | 200278.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.590873 | 823859.12 |
| softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.591003 | 149859.42 |
| softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.258410 | 82162.66 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.836975 | 28702.73 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.649350 | 25771.09 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.337289 | 52145.14 |
| softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.498350 | 1687293.75 |
| softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.139743 | 1767467.88 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.851649 | 481456.12 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.655461 | 456932.62 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.733886 | 591735.75 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.800718 | 137511.22 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.100931 | 95327.05 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.963815 | 30684.61 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.925908 | 30092.31 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.739228 | 105300.44 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.348095 | 1043511.88 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.980183 | 622522.88 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.353946 | 294243.25 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.101793 | 262724.12 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.957465 | 494683.12 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 17.511654 | 273619.59 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.171559 | 80805.61 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.894550 | 76477.34 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.874620 | 76165.94 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.995183 | 78049.73 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 27.736402 | 3467050.25 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 16.142028 | 2017753.50 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.439319 | 1179914.88 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.518869 | 1189858.62 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.506971 | 1188371.38 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.067362 | 157302.53 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.575294 | 118363.97 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.729234 | 42644.28 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.737716 | 42776.81 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.833432 | 44272.38 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.821751 | 1852718.88 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.243066 | 780383.25 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.250268 | 531283.50 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.358913 | 544864.12 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.310720 | 538840.00 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.828936 | 137952.12 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 13.583169 | 212237.02 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 29.032018 | 453625.28 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 29.879353 | 466864.89 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 29.061773 | 454090.20 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.604121 | 1450515.12 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 36.632157 | 4579019.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 59.839267 | 7479908.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 60.066201 | 7508275.12 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 58.708523 | 7338565.38 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.617316 | 103395.56 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 16.388843 | 256075.67 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 24.583946 | 384124.16 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 25.264578 | 394759.03 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 24.512048 | 383000.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.378731 | 797341.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 16.465027 | 2058128.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 47.095696 | 5886962.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 46.329315 | 5791164.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 47.567982 | 5945997.75 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.634794 | 166168.66 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 18.997335 | 296833.36 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 28.558561 | 446227.52 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 30.033647 | 469275.73 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 29.148885 | 455451.33 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.431594 | 2303949.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 37.061928 | 4632741.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 61.896407 | 7737050.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 62.501384 | 7812673.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 62.406731 | 7800841.38 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.253578 | 113337.16 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 22.904962 | 357890.03 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 25.100269 | 392191.70 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 25.456198 | 397753.09 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 24.127145 | 376986.64 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.583276 | 1197909.50 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 20.106963 | 2513370.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 45.257422 | 5657177.75 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 48.659295 | 6082411.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 49.059682 | 6132460.25 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 10.127441 | 632965.06 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 4.623609 | 288975.56 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 156.458428 | 9778651.75 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 72.874118 | 4554632.38 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 7.511927 | 469495.44 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 4.785398 | 299087.38 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 85.907815 | 5369238.44 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 49.846082 | 3115380.12 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.017657 | 1103.56 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001632 | 102.00 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.018378 | 1148.62 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001712 | 107.00 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.016825 | 1051.56 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.008763 | 547.69 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000240 | 15.00 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.017466 | 1091.62 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.009134 | 570.88 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000180 | 11.25 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.017577 | 1098.56 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.006600 | 412.50 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000221 | 13.81 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.018518 | 1157.38 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.008293 | 518.31 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000080 | 5.00 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.016214 | 1013.38 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.004647 | 290.44 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000091 | 5.69 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.016484 | 1030.25 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.004516 | 282.25 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `tenferro-direct` is 11.8x faster than the slowest successful cell (`pytorch-cpu`, 15.659 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/norm_fro` (c64, threads=4, shape=`2048x1536`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 7.385 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=1, shape=`8388608`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`jax-cpu`, 109.452 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=1, shape=`8388608`): `tenferro-trace` is 10.4x faster than the slowest successful cell (`jax-cpu`, 109.452 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 14.9x faster than the slowest successful cell (`julia-base`, 67.451 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 15.1x faster than the slowest successful cell (`julia-base`, 67.451 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=1, shape=`8388608`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`strided-jl`, 58.075 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=1, shape=`8388608`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`strided-jl`, 58.075 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 16.0x faster than the slowest successful cell (`julia-base`, 50.955 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 15.6x faster than the slowest successful cell (`julia-base`, 50.955 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 12.3x faster than the slowest successful cell (`julia-base`, 59.705 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 12.2x faster than the slowest successful cell (`julia-base`, 59.705 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 12.9x faster than the slowest successful cell (`julia-base`, 33.784 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 12.7x faster than the slowest successful cell (`julia-base`, 33.784 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `pytorch-cpu` is 10.1x faster than the slowest successful cell (`julia-base`, 120.552 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_contiguous_axis` (f64, threads=4, shape=`2048x2048`): `pytorch-cpu` is 11.2x faster than the slowest successful cell (`jax-cpu`, 3.132 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=1, shape=`8388608`): `tenferro-direct` is 13.9x faster than the slowest successful cell (`jax-cpu`, 108.447 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=1, shape=`8388608`): `tenferro-trace` is 13.6x faster than the slowest successful cell (`jax-cpu`, 108.447 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 14.8x faster than the slowest successful cell (`julia-base`, 54.816 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 14.6x faster than the slowest successful cell (`julia-base`, 54.816 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 22.1x faster than the slowest successful cell (`julia-base`, 6.617 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 20.3x faster than the slowest successful cell (`julia-base`, 6.617 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 20.6x faster than the slowest successful cell (`julia-base`, 6.617 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 14.7x faster than the slowest successful cell (`julia-base`, 5.300 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 18.4x faster than the slowest successful cell (`julia-base`, 5.300 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 17.0x faster than the slowest successful cell (`julia-base`, 5.300 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 15.3x faster than the slowest successful cell (`julia-base`, 5.300 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 7582.6x faster than the slowest successful cell (`julia-base`, 8.204 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `jax-cpu` is 10.6x faster than the slowest successful cell (`julia-base`, 8.900 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 14.5x faster than the slowest successful cell (`julia-base`, 8.900 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 14.8x faster than the slowest successful cell (`julia-base`, 8.900 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 6631.8x faster than the slowest successful cell (`julia-base`, 8.900 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 12.1x faster than the slowest successful cell (`jax-cpu`, 0.022 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `pytorch-cpu` is 11.3x faster than the slowest successful cell (`jax-cpu`, 11.578 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 44.2x faster than the slowest successful cell (`jax-cpu`, 11.578 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 37.1x faster than the slowest successful cell (`jax-cpu`, 11.578 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-direct` is 11.2x faster than the slowest successful cell (`jax-cpu`, 104.764 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-trace` is 11.4x faster than the slowest successful cell (`jax-cpu`, 104.764 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_contiguous_axis` (f32, threads=1, shape=`1024x64`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.151 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_contiguous_axis` (f32, threads=1, shape=`1024x64`): `tenferro-eager` is 10.3x faster than the slowest successful cell (`jax-cpu`, 0.151 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=1, shape=`1024x64`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.140 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 105775.1x faster than the slowest successful cell (`julia-base`, 117.622 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 87641.9x faster than the slowest successful cell (`julia-base`, 114.110 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 119263.1x faster than the slowest successful cell (`julia-base`, 138.464 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 102240.2x faster than the slowest successful cell (`julia-base`, 141.296 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 156851.3x faster than the slowest successful cell (`julia-base`, 169.713 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 137276.8x faster than the slowest successful cell (`julia-base`, 169.125 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 150.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 72.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 99.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 82.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 202.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 171.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 15498.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 155.0x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 12495.5 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 31.2x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 241398.8 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2414.0x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 206171.6 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 515.4x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 231210.6 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2312.1x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 194236.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 485.6x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 124046.0 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1240.5x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 108943.0 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 272.4x faster than the bound.
