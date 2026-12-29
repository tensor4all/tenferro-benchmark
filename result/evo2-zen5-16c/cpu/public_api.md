# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/public_api/20261226_090438/run.yaml`
- Timestamp: `2026-12-26T00:04:38.531945+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 4 8`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/evo2-zen5-16c/cpu/public_api/20261226_090438`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

## CPU Information

- Model: `AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`
- Vendor: `AuthenticAMD`
- Logical CPUs: `16`
- Sockets: `1`
- Cores per socket: `16`
- Threads per core: `1`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-44-generic-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-7; 8-15`
- CPU boost: `disabled`
- Container: `none`

## Thread Environments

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

### Threads: 8

- OMP_NUM_THREADS: `8`
- OMP_THREAD_LIMIT: `8`
- OMP_DYNAMIC: `FALSE`
- RAYON_NUM_THREADS: `8`
- OPENBLAS_NUM_THREADS: `8`
- GOTO_NUM_THREADS: `8`
- MKL_NUM_THREADS: `8`
- VECLIB_MAXIMUM_THREADS: `8`
- VECLIB_NUM_THREADS: `8`
- NUMEXPR_NUM_THREADS: `8`
- BLIS_NUM_THREADS: `8`
- XLA_FLAGS: `--xla_cpu_multi_thread_eigen=true --xla_cpu_experimental_ynn_fusion_type= intra_op_parallelism_threads=8`
- JULIA_NUM_THREADS: `8`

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

## Threads: 4 8

- CSV: `data/results/evo2-zen5-16c/cpu/public_api/20261226_090438/cpu_public_api_t4_20261226_090438.csv`
- CSV: `data/results/evo2-zen5-16c/cpu/public_api/20261226_090438/cpu_public_api_t8_20261226_090438.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 0.789 ± 0.024 | - | 0.818 ± 0.003 | - | 1.436 ± 0.008 | 1.194 ± 0.027 | 1.256 ± 0.047 | - |
| cpu/complex | `cholesky` | - | c64 | 8 | `448x448` | 0.665 ± 0.005 | - | 0.673 ± 0.003 | - | 0.773 ± 0.005 | 1.433 ± 0.084 | 0.959 ± 0.042 | - |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 17.848 ± 0.632 | - | 17.674 ± 0.437 | - | 17.157 ± 0.128 | 16.040 ± 0.134 | 64.271 ± 1.227 | 34.953 ± 3.169 |
| cpu/complex | `conj` | - | c64 | 8 | `16777216` | 11.568 ± 0.119 | - | 11.350 ± 0.088 | - | 11.921 ± 0.313 | 17.273 ± 0.193 | 66.619 ± 0.894 | 23.297 ± 2.216 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 17.334 ± 0.304 | - | 17.457 ± 0.209 | - | 15.929 ± 0.075 | 16.458 ± 0.347 | 78.022 ± 0.298 | 27.576 ± 3.262 |
| cpu/complex | `div` | - | c64 | 8 | `8388608` | 9.525 ± 0.196 | - | 9.494 ± 0.145 | - | 9.369 ± 0.253 | 15.635 ± 0.335 | 75.063 ± 1.256 | 19.425 ± 1.997 |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 6.273 ± 0.018 | - | 6.252 ± 0.011 | - | 17.746 ± 0.044 | 16.333 ± 0.186 | 7.917 ± 0.422 | - |
| cpu/complex | `dot_general` | - | c64 | 8 | `640x640` | 3.198 ± 0.020 | - | 3.196 ± 0.019 | - | 6.702 ± 0.013 | 8.641 ± 0.100 | 4.754 ± 0.864 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 6.257 ± 0.009 | - | unsupported | - | 17.850 ± 0.038 | 16.654 ± 0.206 | 7.958 ± 0.429 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 8 | `640x640` | 3.202 ± 0.027 | - | unsupported | - | 6.819 ± 0.021 | 8.857 ± 0.277 | 4.584 ± 0.601 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 5.417 ± 0.012 | - | 5.385 ± 0.009 | - | 8.981 ± 0.013 | 10.860 ± 0.021 | 10.924 ± 0.016 | - |
| cpu/complex | `eig` | - | c64 | 8 | `112x112` | 5.497 ± 0.020 | - | 5.523 ± 0.015 | - | 8.638 ± 0.031 | 10.915 ± 0.099 | 10.965 ± 0.035 | - |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 17.680 ± 0.018 | - | 17.677 ± 0.006 | - | 22.613 ± 0.204 | 17.916 ± 0.063 | 56.806 ± 3.773 | 18.747 ± 1.893 |
| cpu/complex | `exp` | - | c64 | 8 | `4194304` | 8.894 ± 0.010 | - | 8.834 ± 0.033 | - | 11.972 ± 0.122 | 18.785 ± 0.269 | 55.612 ± 4.555 | 11.503 ± 2.180 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 22.676 ± 0.030 | - | 22.704 ± 0.011 | - | 29.387 ± 0.381 | 33.421 ± 0.057 | 98.893 ± 0.320 | 29.765 ± 1.803 |
| cpu/complex | `log` | - | c64 | 8 | `4194304` | 11.343 ± 0.017 | - | 11.353 ± 0.020 | - | 15.240 ± 0.175 | 17.757 ± 0.341 | 99.766 ± 1.362 | 18.155 ± 2.649 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 10.808 ± 0.573 | - | 10.926 ± 0.359 | - | 11.190 ± 0.346 | 11.169 ± 0.189 | 34.768 ± 0.906 | 18.540 ± 1.883 |
| cpu/complex | `mul` | - | c64 | 8 | `8388608` | 8.211 ± 0.113 | - | 8.214 ± 0.065 | - | 8.150 ± 0.137 | 11.504 ± 0.780 | 35.280 ± 0.267 | 16.361 ± 13.048 |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.512 ± 0.020 | - | 3.982 ± 0.010 | - | 4.384 ± 0.068 | 1.707 ± 0.179 | 4.236 ± 0.012 | - |
| cpu/complex | `norm_fro` | - | c64 | 8 | `2048x1536` | 0.392 ± 0.044 | - | 2.084 ± 0.008 | - | 2.168 ± 0.012 | 1.522 ± 0.237 | 4.251 ± 0.014 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 1.652 ± 0.007 | - | 1.667 ± 0.026 | - | 3.750 ± 0.013 | 4.227 ± 0.059 | 4.722 ± 0.080 | - |
| cpu/complex | `qr` | - | c64 | 8 | `256x256` | 1.353 ± 0.009 | - | 1.350 ± 0.007 | - | 3.015 ± 0.021 | 6.205 ± 1.029 | 4.375 ± 0.160 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 1.152 ± 0.009 | - | 1.122 ± 0.008 | - | 1.815 ± 0.013 | 1.664 ± 0.063 | 1.549 ± 0.031 | - |
| cpu/complex | `solve` | - | c64 | 8 | `384x384,rhs=8` | 0.946 ± 0.006 | - | 0.879 ± 0.004 | - | 1.323 ± 0.014 | 1.963 ± 0.054 | 1.192 ± 0.029 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 3.741 ± 0.017 | - | 3.747 ± 0.017 | - | 3.257 ± 0.031 | 3.882 ± 2.025 | 3.162 ± 0.214 | - |
| cpu/complex | `svd` | - | c64 | 8 | `160x160` | 3.732 ± 0.020 | - | 3.723 ± 0.034 | - | 2.618 ± 0.030 | 4.449 ± 0.324 | 3.302 ± 0.047 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 6.262 ± 0.013 | - | 6.330 ± 0.011 | - | 17.749 ± 0.030 | 16.329 ± 0.121 | 7.521 ± 0.041 | - |
| cpu/complex | `tensordot` | - | c64 | 8 | `640x640` | 3.201 ± 0.032 | - | 3.204 ± 0.015 | - | 6.726 ± 0.014 | 8.968 ± 0.054 | 3.923 ± 0.066 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 6.160 ± 0.008 | - | unsupported | - | 17.195 ± 0.021 | 13.881 ± 1.042 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 8 | `1024x1024` | 3.178 ± 0.012 | - | unsupported | - | 8.855 ± 0.014 | 7.165 ± 0.225 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 16.438 ± 0.096 | - | 16.450 ± 0.255 | - | 16.467 ± 0.143 | 19.001 ± 0.218 | 66.702 ± 0.895 | 37.352 ± 0.871 |
| cpu/elementwise_reduction | `abs` | - | f64 | 8 | `33554432` | 11.281 ± 0.085 | - | 11.183 ± 0.040 | - | 11.231 ± 0.204 | 17.756 ± 0.216 | 68.343 ± 1.023 | 25.191 ± 0.378 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 20.332 ± 0.121 | - | 20.323 ± 0.115 | - | 21.352 ± 0.210 | 22.483 ± 0.503 | 73.909 ± 2.684 | 43.520 ± 2.235 |
| cpu/elementwise_reduction | `add` | - | f64 | 8 | `33554432` | 15.869 ± 0.058 | - | 15.813 ± 0.044 | - | 16.082 ± 0.170 | 21.878 ± 0.098 | 69.985 ± 0.429 | 32.520 ± 0.993 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 3.965 ± 0.028 | - | 9.525 ± 0.037 | - | 13.752 ± 0.520 | 11.712 ± 0.243 | 56.086 ± 3.789 | 15.702 ± 6.421 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 8 | `4194304` | 3.293 ± 0.011 | - | 4.653 ± 0.029 | - | 8.783 ± 0.573 | 9.905 ± 0.268 | 55.547 ± 0.090 | 7.754 ± 5.362 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 4.404 ± 0.037 | - | 4.306 ± 0.061 | - | 6.560 ± 0.065 | 7.376 ± 0.168 | 17.278 ± 4.431 | 10.201 ± 7.497 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 8 | `8388608` | 4.326 ± 0.061 | - | 4.142 ± 0.048 | - | 5.227 ± 0.121 | 7.321 ± 0.352 | 17.054 ± 5.288 | 6.992 ± 6.458 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 9.339 ± 0.107 | - | 9.379 ± 0.101 | - | 11.665 ± 0.385 | 11.766 ± 0.193 | 15.460 ± 0.075 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 8 | `33554432` | 9.459 ± 0.142 | - | 9.535 ± 0.069 | - | 9.955 ± 0.052 | 11.683 ± 0.115 | 15.503 ± 0.055 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 3.028 ± 0.015 | - | 3.033 ± 0.008 | - | 10.851 ± 0.144 | 26.208 ± 0.203 | 48.902 ± 6.679 | 13.647 ± 8.086 |
| cpu/elementwise_reduction | `cos` | - | f64 | 8 | `8388608` | 1.835 ± 0.018 | - | 1.834 ± 0.337 | - | 6.511 ± 0.180 | 25.956 ± 0.200 | 48.504 ± 6.121 | 7.603 ± 8.206 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 20.169 ± 0.249 | - | 20.037 ± 0.225 | - | 20.667 ± 0.201 | 22.279 ± 0.227 | 77.203 ± 0.997 | 44.187 ± 1.526 |
| cpu/elementwise_reduction | `div` | - | f64 | 8 | `33554432` | 15.772 ± 0.050 | - | 15.758 ± 0.055 | - | 15.872 ± 0.051 | 21.751 ± 0.099 | 79.257 ± 3.381 | 29.784 ± 0.503 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 1.864 ± 0.089 | - | 1.890 ± 0.345 | - | 7.802 ± 0.216 | 5.869 ± 0.281 | 40.540 ± 6.191 | 11.842 ± 8.331 |
| cpu/elementwise_reduction | `exp` | - | f64 | 8 | `8388608` | 1.832 ± 0.054 | - | 1.840 ± 0.067 | - | 4.701 ± 0.208 | 5.826 ± 0.262 | 40.496 ± 6.143 | 6.896 ± 8.802 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 2.263 ± 0.007 | - | 2.262 ± 0.010 | - | 4.000 ± 0.180 | 3.774 ± 0.158 | 24.977 ± 4.345 | 7.299 ± 4.929 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 8 | `4194304` | 1.142 ± 0.004 | - | 1.143 ± 0.012 | - | 2.023 ± 0.068 | 3.869 ± 0.071 | 25.730 ± 0.232 | 3.900 ± 5.735 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 2.989 ± 0.010 | - | 2.999 ± 0.006 | - | 10.278 ± 0.207 | 11.426 ± 0.161 | 50.820 ± 6.749 | 15.719 ± 7.551 |
| cpu/elementwise_reduction | `log` | - | f64 | 8 | `8388608` | 1.822 ± 0.444 | - | 1.861 ± 0.370 | - | 5.238 ± 0.099 | 11.642 ± 0.257 | 50.974 ± 6.661 | 7.656 ± 7.326 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 1.574 ± 0.011 | - | 1.580 ± 0.008 | - | 3.878 ± 0.232 | 6.668 ± 0.253 | 29.994 ± 4.558 | 8.592 ± 5.573 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 8 | `4194304` | 0.882 ± 0.082 | - | 0.880 ± 0.104 | - | 2.058 ± 0.095 | 6.159 ± 0.178 | 29.833 ± 0.391 | 4.425 ± 4.653 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | - | f64 | 4 | `1024x64` | 0.097 ± 0.001 (superseded) | 0.111 ± 0.001 (superseded) | unsupported | - | unsupported | 0.103 ± 0.005 (superseded) | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | - | f64 | 8 | `1024x64` | 0.093 ± 0.001 (superseded) | 0.110 ± 0.001 (superseded) | unsupported | - | unsupported | 0.148 ± 0.003 (superseded) | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.059 ± 0.001 | 0.059 ± 0.001 | unsupported | - | unsupported | 0.147 ± 0.005 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 8 | `1024x64` | 0.035 ± 0.000 | 0.035 ± 0.000 | unsupported | - | unsupported | 0.151 ± 0.074 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.055 ± 0.000 | 0.054 ± 0.004 | unsupported | - | unsupported | 0.131 ± 0.007 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 8 | `1024x64` | 0.036 ± 0.000 | 0.035 ± 0.000 | unsupported | - | unsupported | 0.130 ± 0.008 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 20.707 ± 0.304 | - | 20.708 ± 0.153 | - | 20.942 ± 0.095 | 22.821 ± 0.244 | 75.435 ± 0.707 | 45.460 ± 1.212 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 8 | `33554432` | 15.884 ± 0.098 | - | 15.811 ± 0.059 | - | 15.750 ± 0.168 | 22.295 ± 0.181 | 78.674 ± 2.056 | 29.179 ± 0.227 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 20.778 ± 0.225 | - | 20.683 ± 0.351 | - | 21.064 ± 0.143 | 22.885 ± 0.290 | 78.209 ± 0.442 | 45.360 ± 1.743 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 8 | `33554432` | 15.941 ± 0.051 | - | 15.828 ± 0.076 | - | 15.644 ± 0.119 | 22.286 ± 0.143 | 78.147 ± 3.318 | 28.997 ± 0.549 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 20.578 ± 0.515 | - | 20.190 ± 0.497 | - | 21.209 ± 0.220 | 22.637 ± 0.260 | 75.654 ± 0.880 | 42.707 ± 1.285 |
| cpu/elementwise_reduction | `mul` | - | f64 | 8 | `33554432` | 15.874 ± 0.048 | - | 15.732 ± 0.058 | - | 16.039 ± 0.063 | 21.869 ± 0.082 | 75.220 ± 2.135 | 30.000 ± 0.618 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 16.588 ± 0.145 | - | 16.792 ± 0.242 | - | 16.577 ± 0.105 | 18.963 ± 0.398 | 68.162 ± 1.487 | 37.305 ± 1.248 |
| cpu/elementwise_reduction | `neg` | - | f64 | 8 | `33554432` | 11.250 ± 0.044 | - | 11.202 ± 0.067 | - | 11.192 ± 0.178 | 17.704 ± 0.306 | 67.136 ± 1.372 | 25.083 ± 0.427 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 12.337 ± 0.014 | - | 12.384 ± 0.032 | - | 7.781 ± 0.162 | 16.167 ± 0.357 | 125.298 ± 6.596 | 22.174 ± 6.720 |
| cpu/elementwise_reduction | `pow` | - | f64 | 8 | `4194304` | 6.204 ± 0.014 | - | 6.219 ± 0.063 | - | 3.962 ± 0.151 | 14.899 ± 0.149 | 127.257 ± 0.381 | 11.291 ± 5.383 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 4.323 ± 0.034 | - | 4.243 ± 0.037 | - | 4.217 ± 0.026 | 17.027 ± 0.025 | 11.422 ± 0.316 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 8 | `8192x4096` | 4.259 ± 0.021 | - | 4.242 ± 0.014 | - | 4.054 ± 0.042 | 16.997 ± 0.020 | 11.386 ± 0.216 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | - | f64 | 4 | `2048x2048` | 0.504 ± 0.014 (superseded) | - | 0.507 ± 0.027 (superseded) | - | 8.231 ± 0.059 (superseded) | 0.462 ± 0.021 (superseded) | 1.124 ± 0.131 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | - | f64 | 8 | `2048x2048` | 0.253 ± 0.003 (superseded) | - | 0.259 ± 0.012 (superseded) | - | 5.639 ± 0.029 (superseded) | 0.452 ± 0.063 (superseded) | 1.214 ± 0.067 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | - | f64 | 4 | `2048x2048` | 0.460 ± 0.009 (superseded) | - | 0.471 ± 0.007 (superseded) | - | 0.787 ± 0.012 (superseded) | 1.171 ± 0.040 (superseded) | 0.622 ± 0.036 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | - | f64 | 8 | `2048x2048` | 0.332 ± 0.003 (superseded) | - | 0.273 ± 0.005 (superseded) | - | 0.397 ± 0.008 (superseded) | 1.180 ± 0.037 (superseded) | 0.594 ± 0.020 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.492 ± 0.014 | - | 0.522 ± 0.009 | - | 0.206 ± 0.010 | 1.187 ± 0.053 | 1.128 ± 0.120 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.257 ± 0.008 | - | 0.254 ± 0.006 | - | 0.112 ± 0.011 | 1.216 ± 0.052 | 1.057 ± 0.053 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.391 ± 0.011 | - | 0.391 ± 0.012 | - | 0.615 ± 0.009 | 0.525 ± 0.094 | 0.614 ± 0.021 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.234 ± 0.014 | - | 0.224 ± 0.005 | - | 0.403 ± 0.004 | 0.451 ± 0.057 | 0.622 ± 0.010 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 4.314 ± 0.027 | - | 4.276 ± 0.033 | - | 4.205 ± 0.003 | 17.014 ± 0.024 | 12.553 ± 0.066 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 8 | `8192x4096` | 4.249 ± 0.032 | - | 4.242 ± 0.016 | - | 4.036 ± 0.031 | 16.992 ± 0.037 | 11.862 ± 0.030 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | - | f64 | 4 | `2048x2048` | 0.483 ± 0.024 (superseded) | - | 0.522 ± 0.066 (superseded) | - | 8.177 ± 0.144 (superseded) | 0.485 ± 0.056 (superseded) | 1.109 ± 0.084 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | - | f64 | 8 | `2048x2048` | 0.237 ± 0.004 (superseded) | - | 0.240 ± 0.006 (superseded) | - | 6.321 ± 0.025 (superseded) | 0.531 ± 0.030 (superseded) | 1.121 ± 0.127 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | - | f64 | 4 | `4096x4096` | 2.525 ± 0.039 (superseded) | - | 2.583 ± 0.022 (superseded) | - | 2.915 ± 0.014 (superseded) | 4.541 ± 0.103 (superseded) | 4.537 ± 0.079 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | - | f64 | 8 | `4096x4096` | 2.091 ± 0.011 (superseded) | - | 2.134 ± 0.026 (superseded) | - | 1.941 ± 0.016 (superseded) | 4.549 ± 0.093 (superseded) | 4.500 ± 0.042 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.492 ± 0.011 | - | 0.474 ± 0.009 | - | 0.195 ± 0.009 | 1.209 ± 0.041 | 1.130 ± 0.157 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.246 ± 0.032 | - | 0.240 ± 0.006 | - | 0.112 ± 0.005 | 1.190 ± 0.043 | 1.064 ± 0.042 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.445 ± 0.012 | - | 0.460 ± 0.015 | - | 0.620 ± 0.199 | 0.533 ± 0.023 | 0.590 ± 0.055 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.251 ± 0.006 | - | 0.244 ± 0.004 | - | 0.420 ± 0.005 | 0.477 ± 0.038 | 0.591 ± 0.029 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 4.935 ± 0.012 | - | 4.943 ± 0.009 | - | 4.132 ± 0.013 | 8.589 ± 0.039 | 7.010 ± 0.020 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 8 | `8192x4096` | 4.658 ± 0.012 | - | 4.693 ± 0.004 | - | 4.197 ± 0.036 | 8.260 ± 0.038 | 6.873 ± 0.019 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | - | f64 | 4 | `2048x2048` | 0.178 ± 0.008 (superseded) | - | 0.170 ± 0.005 (superseded) | - | 0.684 ± 0.025 (superseded) | 0.428 ± 0.045 (superseded) | 0.590 ± 0.021 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | - | f64 | 8 | `2048x2048` | 0.094 ± 0.005 (superseded) | - | 0.099 ± 0.004 (superseded) | - | 0.570 ± 0.005 (superseded) | 0.442 ± 0.074 (superseded) | 0.611 ± 0.045 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | - | f64 | 4 | `2048x2048` | 0.413 ± 0.006 (superseded) | - | 0.415 ± 0.006 (superseded) | - | 0.168 ± 0.008 (superseded) | 0.368 ± 0.064 (superseded) | 0.569 ± 0.063 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | - | f64 | 8 | `2048x2048` | 0.239 ± 0.004 (superseded) | - | 0.240 ± 0.004 (superseded) | - | 0.096 ± 0.009 (superseded) | 0.367 ± 0.050 (superseded) | 0.591 ± 0.030 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.178 ± 0.009 | - | 0.193 ± 0.017 | - | 0.177 ± 0.008 | 0.366 ± 0.025 | 0.538 ± 0.020 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.096 ± 0.002 | - | 0.099 ± 0.001 | - | 0.087 ± 0.003 | 0.350 ± 0.043 | 0.602 ± 0.029 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.391 ± 0.010 | - | 0.381 ± 0.008 | - | 0.693 ± 0.019 | 0.436 ± 0.056 | 0.565 ± 0.052 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.231 ± 0.006 | - | 0.236 ± 0.005 | - | 0.662 ± 0.006 | 0.432 ± 0.090 | 0.607 ± 0.040 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 4.932 ± 0.012 | - | 4.941 ± 0.019 | - | 4.191 ± 0.039 | 6.066 ± 0.118 | 6.810 ± 0.278 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 8 | `8192x4096` | 4.672 ± 0.005 | - | 4.688 ± 0.009 | - | 4.161 ± 0.087 | 5.924 ± 0.185 | 7.144 ± 0.038 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | - | f64 | 4 | `2048x2048` | 0.181 ± 0.007 (superseded) | - | 0.174 ± 0.015 (superseded) | - | 0.647 ± 0.010 (superseded) | 0.454 ± 0.054 (superseded) | 0.656 ± 0.072 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | - | f64 | 8 | `2048x2048` | 0.089 ± 0.005 (superseded) | - | 0.098 ± 0.004 (superseded) | - | 0.431 ± 0.006 (superseded) | 0.426 ± 0.059 (superseded) | 0.573 ± 0.028 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | - | f64 | 4 | `2048x2048` | 0.410 ± 0.008 (superseded) | - | 0.413 ± 0.006 (superseded) | - | 0.181 ± 0.014 (superseded) | 0.329 ± 0.032 (superseded) | 0.577 ± 0.021 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | - | f64 | 8 | `2048x2048` | 0.240 ± 0.003 (superseded) | - | 0.246 ± 0.004 (superseded) | - | 0.093 ± 0.003 (superseded) | 0.304 ± 0.045 (superseded) | 0.591 ± 0.048 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.178 ± 0.005 | - | 0.178 ± 0.011 | - | 0.167 ± 0.011 | 0.318 ± 0.039 | 0.546 ± 0.060 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.092 ± 0.003 | - | 0.096 ± 0.008 | - | 0.094 ± 0.005 | 0.353 ± 0.052 | 0.542 ± 0.100 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | - | f64 | 4 | `2048x2048` | 0.172 ± 0.002 (superseded) | 0.166 ± 0.002 (superseded) | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | - | f64 | 8 | `2048x2048` | 0.088 ± 0.001 (superseded) | 0.085 ± 0.004 (superseded) | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.151 ± 0.002 | 0.155 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.086 ± 0.003 | 0.087 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.369 ± 0.002 | 0.347 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.234 ± 0.003 | 0.236 ± 0.008 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.387 ± 0.008 | - | 0.410 ± 0.007 | - | 0.634 ± 0.009 | 0.469 ± 0.094 | 0.577 ± 0.013 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.231 ± 0.005 | - | 0.236 ± 0.003 | - | 0.452 ± 0.008 | 0.488 ± 0.039 | 0.561 ± 0.021 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 8.479 ± 0.142 | - | 10.919 ± 0.261 | - | 10.924 ± 0.231 | 14.007 ± 0.377 | 47.615 ± 4.069 | 16.326 ± 6.421 |
| cpu/elementwise_reduction | `rem` | - | f64 | 8 | `8388608` | 4.476 ± 0.056 | - | 4.248 ± 0.037 | - | 6.160 ± 0.086 | 13.909 ± 0.243 | 47.223 ± 4.167 | 7.669 ± 6.779 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 17.521 ± 0.737 | - | 17.891 ± 0.182 | - | 21.569 ± 0.106 | 35.003 ± 0.485 | 182.950 ± 0.480 | 58.380 ± 3.408 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 8 | `33554432` | 11.189 ± 0.114 | - | 11.215 ± 0.119 | - | 11.898 ± 1.042 | 34.896 ± 1.301 | 182.664 ± 0.138 | 35.840 ± 1.700 |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 21.716 ± 0.324 | - | 21.617 ± 0.158 | - | 25.255 ± 0.300 | 24.066 ± 0.229 | 76.753 ± 1.274 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 8 | `33554432` | 17.583 ± 0.078 | - | 17.504 ± 0.058 | - | 16.775 ± 0.122 | 23.964 ± 0.214 | 77.972 ± 3.635 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 16.914 ± 0.216 | - | 16.933 ± 0.254 | - | 18.296 ± 0.187 | 19.250 ± 0.242 | 66.082 ± 0.735 | 38.168 ± 0.362 |
| cpu/elementwise_reduction | `sign` | - | f64 | 8 | `33554432` | 11.410 ± 0.092 | - | 11.336 ± 0.052 | - | 11.557 ± 0.213 | 19.100 ± 0.284 | 70.401 ± 0.419 | 25.190 ± 0.753 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 2.259 ± 0.006 | - | 2.278 ± 0.208 | - | 11.151 ± 0.200 | 26.096 ± 0.170 | 47.721 ± 4.940 | 13.317 ± 5.912 |
| cpu/elementwise_reduction | `sin` | - | f64 | 8 | `8388608` | 1.822 ± 0.018 | - | 1.810 ± 0.185 | - | 6.627 ± 0.125 | 25.936 ± 0.242 | 50.570 ± 4.195 | 11.179 ± 6.105 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 16.361 ± 0.141 | - | 16.124 ± 0.124 | - | 32.041 ± 0.095 | 19.065 ± 0.517 | 138.098 ± 0.264 | 49.290 ± 0.304 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 8 | `33554432` | 11.233 ± 0.204 | - | 11.163 ± 0.090 | - | 16.469 ± 0.068 | 18.733 ± 0.525 | 138.435 ± 0.329 | 31.214 ± 1.584 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 20.646 ± 0.590 | - | 20.270 ± 0.225 | - | 21.429 ± 0.288 | 22.572 ± 0.359 | 76.238 ± 3.093 | 42.264 ± 1.238 |
| cpu/elementwise_reduction | `sub` | - | f64 | 8 | `33554432` | 15.856 ± 0.096 | - | 15.745 ± 0.058 | - | 16.143 ± 0.058 | 21.953 ± 0.081 | 73.499 ± 2.042 | 30.137 ± 1.237 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 5.429 ± 0.028 | - | 5.449 ± 0.038 | - | 15.180 ± 0.255 | 5.713 ± 0.205 | 54.945 ± 6.961 | 16.912 ± 7.345 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 8 | `8388608` | 2.726 ± 0.007 | - | 2.737 ± 0.015 | - | 8.865 ± 0.126 | 5.599 ± 0.305 | 54.986 ± 7.018 | 8.609 ± 7.292 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 21.586 ± 0.232 | 21.383 ± 0.204 | unsupported | - | 25.008 ± 0.318 | 24.029 ± 0.268 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 8 | `33554432` | 17.396 ± 0.066 | 17.294 ± 0.147 | unsupported | - | 16.787 ± 0.182 | 25.662 ± 0.380 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.161 ± 0.008 | - | 0.157 ± 0.007 | - | 0.155 ± 0.005 | 0.643 ± 0.170 | 3.457 ± 1.584 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 8 | `1048576+1048576` | 0.092 ± 0.004 | - | 0.098 ± 0.011 | - | 0.081 ± 0.004 | 0.653 ± 0.015 | 3.375 ± 1.778 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.157 ± 0.006 | - | 0.152 ± 0.008 | - | 0.143 ± 0.005 | 0.179 ± 0.044 | 0.880 ± 0.204 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 8 | `4194304 -> 2097152` | 0.090 ± 0.002 | - | 0.093 ± 0.003 | - | 0.079 ± 0.006 | 0.186 ± 0.065 | 3.531 ± 1.718 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.271 ± 0.009 | - | unsupported | - | 0.271 ± 0.032 | 0.667 ± 0.018 | 4.016 ± 1.331 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 8 | `2097152` | 0.205 ± 0.058 | - | unsupported | - | 0.193 ± 0.016 | 0.623 ± 0.074 | 3.726 ± 2.707 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.128 ± 0.003 | - | 0.131 ± 0.002 | - | 0.142 ± 0.005 | 0.091 ± 0.046 | 0.647 ± 0.073 | - |
| cpu/indexing_layout | `gather` | - | f64 | 8 | `262144` | 0.069 ± 0.002 | - | 0.070 ± 0.002 | - | 0.074 ± 0.002 | 0.111 ± 0.051 | 0.644 ± 0.369 | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.155 ± 0.006 | - | 0.149 ± 0.006 | - | 0.237 ± 0.006 | 0.233 ± 0.014 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 8 | `2097152` | 0.080 ± 0.003 | - | 0.087 ± 0.003 | - | 0.125 ± 0.009 | 0.244 ± 0.030 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.158 ± 0.010 | - | 0.152 ± 0.005 | - | 0.150 ± 0.012 | 0.169 ± 0.056 | 4.276 ± 3.622 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 8 | `2097152` | 0.096 ± 0.004 | - | 0.099 ± 0.002 | - | 0.082 ± 0.011 | 0.163 ± 0.046 | 4.271 ± 3.906 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 0.662 ± 0.004 | - | 0.662 ± 0.005 | - | 0.252 ± 0.002 | 0.283 ± 0.063 | 0.302 ± 0.588 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 8 | `262144` | 0.665 ± 0.002 | - | 0.668 ± 0.005 | - | 0.245 ± 0.001 | 0.326 ± 0.057 | 0.289 ± 0.015 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.503 ± 0.015 | - | 0.001 ± 0.000 | - | 0.427 ± 0.020 | 0.718 ± 0.179 | 5.299 ± 2.568 | - |
| cpu/indexing_layout | `slice` | - | f64 | 8 | `4194304 -> 2096128` | 0.397 ± 0.033 | - | 0.001 ± 0.000 | - | 0.359 ± 0.015 | 0.692 ± 0.257 | 5.279 ± 2.439 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.072 ± 0.001 | - | 0.074 ± 0.000 | - | 0.035 ± 0.000 | 0.077 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.126 ± 0.000 | - | 0.129 ± 0.000 | - | 0.054 ± 0.000 | 0.132 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.069 ± 0.000 | - | 0.076 ± 0.000 | - | 0.172 ± 0.001 | 0.255 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.034 ± 0.000 | - | 0.036 ± 0.000 | - | 0.111 ± 0.003 | 0.089 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.068 ± 0.000 | - | 0.068 ± 0.000 | - | 0.787 ± 0.004 | 0.293 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.027 ± 0.000 | 0.033 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1024x2x2` | 0.073 ± 0.000 | - | 0.075 ± 0.000 | - | 0.032 ± 0.000 | 0.077 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1024x4x4` | 0.128 ± 0.001 | - | 0.130 ± 0.001 | - | 0.050 ± 0.000 | 0.143 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1024x8x8` | 0.040 ± 0.000 | - | 0.041 ± 0.000 | - | 0.165 ± 0.001 | 0.284 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x128x128` | 0.034 ± 0.000 | - | 0.037 ± 0.000 | - | 0.099 ± 0.001 | 0.087 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.013 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x128x128` | 0.038 ± 0.000 | - | 0.039 ± 0.000 | - | 0.726 ± 0.004 | 0.354 ± 0.057 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x32x32` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.027 ± 0.000 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.114 ± 0.001 | - | 0.115 ± 0.001 | - | 0.584 ± 0.002 | 0.784 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.490 ± 0.002 | - | 0.490 ± 0.003 | - | 2.010 ± 0.003 | 1.592 ± 0.107 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 1.509 ± 0.008 | - | 1.509 ± 0.008 | - | 6.152 ± 0.013 | 4.943 ± 0.388 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 1.491 ± 0.011 | - | 1.483 ± 0.004 | - | 1.292 ± 0.017 | 2.207 ± 0.869 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.077 ± 0.001 | - | 0.079 ± 0.000 | - | 0.103 ± 0.001 | 0.120 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.023 ± 0.000 | 0.034 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.025 ± 0.000 | - | 0.026 ± 0.000 | - | 0.029 ± 0.000 | 0.043 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 2.983 ± 0.008 | - | 2.989 ± 0.007 | - | 9.992 ± 0.023 | 9.653 ± 0.308 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.159 ± 0.002 | - | 0.161 ± 0.001 | - | 0.794 ± 0.002 | 0.552 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | - | 0.021 ± 0.000 | 0.029 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.048 ± 0.000 | - | 0.050 ± 0.000 | - | 0.053 ± 0.000 | 0.086 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1024x2x2` | 0.063 ± 0.001 | - | 0.064 ± 0.001 | - | 0.574 ± 0.003 | 0.778 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1024x4x4` | 0.248 ± 0.002 | - | 0.249 ± 0.002 | - | 2.003 ± 0.002 | 3.359 ± 0.386 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1024x8x8` | 0.763 ± 0.002 | - | 0.767 ± 0.002 | - | 6.139 ± 0.006 | 7.800 ± 3.638 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x128x128` | 1.485 ± 0.003 | - | 1.482 ± 0.036 | - | 1.059 ± 0.007 | 2.116 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x32x32` | 0.076 ± 0.000 | - | 0.078 ± 0.000 | - | 0.104 ± 0.001 | 0.118 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `3x8x8` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.023 ± 0.000 | 0.046 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `4x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `4x8x8` | 0.025 ± 0.000 | - | 0.026 ± 0.000 | - | 0.029 ± 0.000 | 0.051 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x128x128` | 1.500 ± 0.005 | - | 1.517 ± 0.005 | - | 8.150 ± 0.023 | 6.903 ± 0.364 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x32x32` | 0.084 ± 0.001 | - | 0.085 ± 0.001 | - | 0.802 ± 0.003 | 0.446 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x4x4` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | - | 0.021 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x8x8` | 0.048 ± 0.000 | - | 0.049 ± 0.000 | - | 0.053 ± 0.000 | 0.097 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.388 ± 0.003 | - | 0.390 ± 0.003 | - | 0.342 ± 0.003 | 0.298 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 0.434 ± 0.003 | - | 0.435 ± 0.003 | - | 1.734 ± 0.004 | 1.155 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 1.323 ± 0.004 | - | 1.325 ± 0.006 | - | 5.263 ± 0.004 | 3.065 ± 1.283 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 1.135 ± 0.010 | - | 1.228 ± 0.006 | - | 0.724 ± 0.009 | 1.204 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.070 ± 0.002 | - | 0.070 ± 0.001 | - | 0.073 ± 0.001 | 0.093 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | - | 0.025 ± 0.000 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 2.441 ± 0.011 | - | 2.457 ± 0.010 | - | 5.569 ± 0.015 | 4.912 ± 0.061 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.142 ± 0.003 | - | 0.142 ± 0.001 | - | 0.552 ± 0.003 | 0.230 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.018 ± 0.000 | 0.022 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.043 ± 0.000 | - | 0.044 ± 0.000 | - | 0.045 ± 0.000 | 0.056 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1024x2x2` | 0.384 ± 0.002 | - | 0.387 ± 0.004 | - | 0.333 ± 0.003 | 0.299 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1024x4x4` | 0.219 ± 0.001 | - | 0.221 ± 0.003 | - | 1.744 ± 0.004 | 1.182 ± 0.127 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1024x8x8` | 0.663 ± 0.003 | - | 0.665 ± 0.002 | - | 5.298 ± 0.012 | 4.267 ± 0.331 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x128x128` | 1.139 ± 0.004 | - | 1.232 ± 0.013 | - | 0.694 ± 0.011 | 1.213 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x32x32` | 0.069 ± 0.002 | - | 0.070 ± 0.001 | - | 0.074 ± 0.001 | 0.098 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `3x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `3x8x8` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | - | 0.020 ± 0.000 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `4x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `4x8x8` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | - | 0.025 ± 0.000 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x128x128` | 1.285 ± 0.010 | - | 1.282 ± 0.008 | - | 5.273 ± 0.028 | 4.089 ± 0.291 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x32x32` | 0.075 ± 0.001 | - | 0.077 ± 0.001 | - | 0.563 ± 0.003 | 0.328 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x4x4` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.018 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x8x8` | 0.043 ± 0.001 | - | 0.044 ± 0.000 | - | 0.046 ± 0.000 | 0.056 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.312 ± 0.003 | - | 0.313 ± 0.002 | - | 0.178 ± 0.001 | 0.303 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 0.309 ± 0.002 | - | 0.309 ± 0.002 | - | 0.880 ± 0.001 | 1.150 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 0.887 ± 0.002 | - | 0.890 ± 0.003 | - | 2.769 ± 0.006 | 3.235 ± 0.945 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.519 ± 0.006 | - | 0.525 ± 0.005 | - | 0.495 ± 0.004 | 1.195 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.039 ± 0.000 | - | 0.040 ± 0.000 | - | 0.035 ± 0.000 | 0.108 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.017 ± 0.000 | 0.029 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.049 ± 0.003 | - | 1.051 ± 0.005 | - | 3.817 ± 0.008 | 4.828 ± 0.134 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.079 ± 0.001 | - | 0.080 ± 0.000 | - | 0.228 ± 0.000 | 0.241 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.028 ± 0.000 | - | 0.030 ± 0.000 | - | 0.027 ± 0.000 | 0.055 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1024x2x2` | 0.312 ± 0.004 | - | 0.313 ± 0.002 | - | 0.177 ± 0.000 | 0.299 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1024x4x4` | 0.157 ± 0.001 | - | 0.158 ± 0.003 | - | 0.882 ± 0.004 | 1.319 ± 0.113 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1024x8x8` | 0.443 ± 0.002 | - | 0.446 ± 0.002 | - | 2.772 ± 0.004 | 3.987 ± 0.238 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x128x128` | 0.515 ± 0.003 | - | 0.518 ± 0.031 | - | 0.507 ± 0.006 | 1.249 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x32x32` | 0.039 ± 0.000 | - | 0.040 ± 0.000 | - | 0.034 ± 0.000 | 0.096 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `3x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `4x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.017 ± 0.000 | 0.029 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x128x128` | 0.532 ± 0.002 | - | 0.529 ± 0.004 | - | 3.928 ± 0.016 | 3.389 ± 0.110 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x32x32` | 0.043 ± 0.000 | - | 0.044 ± 0.000 | - | 0.229 ± 0.002 | 0.294 ± 0.112 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.012 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x8x8` | 0.028 ± 0.000 | - | 0.029 ± 0.000 | - | 0.027 ± 0.000 | 0.061 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.107 ± 0.001 | - | 0.109 ± 0.000 | - | 0.074 ± 0.000 | 0.094 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.200 ± 0.004 | - | 0.217 ± 0.001 | - | 0.110 ± 0.001 | 0.180 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.155 ± 0.001 | - | 0.165 ± 0.002 | - | 0.179 ± 0.001 | 0.412 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.108 ± 0.002 | - | 0.108 ± 0.001 | - | 0.137 ± 0.004 | 0.146 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.016 ± 0.000 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.212 ± 0.003 | - | 0.212 ± 0.002 | - | 0.299 ± 0.003 | 0.530 ± 0.070 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.033 ± 0.000 | 0.078 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.013 ± 0.000 | 0.016 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1024x2x2` | 0.107 ± 0.001 | - | 0.111 ± 0.001 | - | 0.065 ± 0.000 | 0.116 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1024x4x4` | 0.204 ± 0.007 | - | 0.198 ± 0.002 | - | 0.098 ± 0.000 | 0.188 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1024x8x8` | 0.086 ± 0.001 | - | 0.087 ± 0.001 | - | 0.148 ± 0.001 | 0.666 ± 0.282 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x128x128` | 0.100 ± 0.001 | - | 0.098 ± 0.003 | - | 0.137 ± 0.001 | 0.146 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x32x32` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.016 ± 0.000 | 0.034 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x64x24` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.001 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `3x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.018 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `4x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x128x128` | 0.112 ± 0.001 | - | 0.112 ± 0.001 | - | 0.207 ± 0.001 | 0.458 ± 0.060 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x32x32` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.028 ± 0.001 | 0.100 ± 0.082 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.027 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.013 ± 0.000 | 0.015 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.227 ± 0.002 | - | 0.229 ± 0.002 | - | 0.139 ± 0.001 | 0.240 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.142 ± 0.001 | - | 0.139 ± 0.002 | - | 0.420 ± 0.003 | 0.662 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.382 ± 0.002 | - | 0.390 ± 0.011 | - | 1.091 ± 0.006 | 0.824 ± 0.198 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.264 ± 0.002 | - | 0.271 ± 0.003 | - | 0.324 ± 0.006 | 0.558 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.019 ± 0.002 | - | 0.019 ± 0.001 | - | 0.021 ± 0.000 | 0.027 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | - | 0.025 ± 0.000 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 0.570 ± 0.005 | - | 0.565 ± 0.004 | - | 2.379 ± 0.006 | 2.685 ± 0.280 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.040 ± 0.002 | - | 0.040 ± 0.001 | - | 0.135 ± 0.000 | 0.130 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.013 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1024x2x2` | 0.224 ± 0.003 | - | 0.226 ± 0.002 | - | 0.133 ± 0.000 | 0.230 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1024x4x4` | 0.076 ± 0.000 | - | 0.076 ± 0.000 | - | 0.406 ± 0.002 | 0.651 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1024x8x8` | 0.195 ± 0.002 | - | 0.196 ± 0.002 | - | 1.076 ± 0.003 | 0.748 ± 0.083 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x128x128` | 0.266 ± 0.009 | - | 0.274 ± 0.002 | - | 0.282 ± 0.010 | 0.998 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x32x32` | 0.020 ± 0.002 | - | 0.021 ± 0.001 | - | 0.023 ± 0.000 | 0.028 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x64x24` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | - | 0.027 ± 0.000 | 0.025 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `3x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `4x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x128x128` | 0.319 ± 0.004 | - | 0.317 ± 0.003 | - | 2.111 ± 0.020 | 5.547 ± 0.354 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x32x32` | 0.024 ± 0.001 | - | 0.025 ± 0.001 | - | 0.134 ± 0.000 | 0.138 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x8x8` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.013 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.146 ± 0.001 | - | 0.112 ± 0.000 | - | 0.055 ± 0.000 | 0.231 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.061 ± 0.000 | - | 0.080 ± 0.001 | - | 0.076 ± 0.001 | 0.346 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.146 ± 0.001 | - | 0.177 ± 0.003 | - | 0.222 ± 0.001 | 0.621 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.065 ± 0.002 | - | 0.063 ± 0.001 | - | 0.118 ± 0.001 | 0.118 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.019 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.001 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.139 ± 0.002 | - | 0.151 ± 0.002 | - | 0.266 ± 0.002 | 0.449 ± 0.105 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.016 ± 0.000 | - | 0.019 ± 0.000 | - | 0.032 ± 0.000 | 0.084 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.015 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.147 ± 0.001 | - | 0.113 ± 0.001 | - | 0.053 ± 0.000 | 0.259 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.035 ± 0.000 | - | 0.046 ± 0.000 | - | 0.072 ± 0.000 | 0.328 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.079 ± 0.001 | - | 0.095 ± 0.007 | - | 0.200 ± 0.002 | 0.772 ± 0.205 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x128x128,rhs=1` | 0.064 ± 0.001 | - | 0.063 ± 0.001 | - | 0.117 ± 0.001 | 0.137 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x32x32,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.019 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.014 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x128x128,rhs=1` | 0.078 ± 0.000 | - | 0.110 ± 0.001 | - | 0.186 ± 0.002 | 0.493 ± 0.061 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x32x32,rhs=1` | 0.011 ± 0.000 | - | 0.015 ± 0.000 | - | 0.028 ± 0.000 | 0.080 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x8x8,rhs=1` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.015 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 0.277 ± 0.002 | - | 0.279 ± 0.003 | - | 1.295 ± 0.011 | 1.744 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 0.886 ± 0.001 | - | 0.894 ± 0.003 | - | 4.640 ± 0.005 | 1.609 ± 0.061 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 2.671 ± 0.007 | - | 2.683 ± 0.010 | - | 14.661 ± 0.014 | 6.920 ± 3.295 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 2.654 ± 0.037 | - | 2.649 ± 0.012 | - | 3.016 ± 0.008 | 3.343 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.150 ± 0.014 | - | 0.144 ± 0.001 | - | 0.199 ± 0.002 | 0.183 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.108 ± 0.003 | - | 0.107 ± 0.001 | - | 0.173 ± 0.006 | 0.187 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.021 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.019 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.033 ± 0.000 | - | 0.034 ± 0.000 | - | 0.049 ± 0.000 | 0.051 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | - | 0.024 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.043 ± 0.000 | - | 0.044 ± 0.000 | - | 0.064 ± 0.000 | 0.067 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 5.334 ± 0.007 | - | 5.339 ± 0.008 | - | 23.828 ± 0.016 | 15.038 ± 0.326 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.016 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.289 ± 0.002 | - | 0.290 ± 0.002 | - | 1.540 ± 0.005 | 0.439 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.030 ± 0.000 | - | 0.031 ± 0.000 | - | 0.042 ± 0.000 | 0.047 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.084 ± 0.000 | - | 0.084 ± 0.000 | - | 0.120 ± 0.000 | 0.127 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1024x2x2` | 0.141 ± 0.001 | - | 0.143 ± 0.000 | - | 1.321 ± 0.003 | 1.729 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1024x4x4` | 0.449 ± 0.002 | - | 0.455 ± 0.002 | - | 4.642 ± 0.005 | 1.593 ± 0.081 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1024x8x8` | 1.358 ± 0.002 | - | 1.355 ± 0.003 | - | 14.665 ± 0.020 | 3.503 ± 1.625 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x128x128` | 2.660 ± 0.041 | - | 2.649 ± 0.028 | - | 2.692 ± 0.027 | 3.623 ± 0.511 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x32x32` | 0.145 ± 0.004 | - | 0.145 ± 0.001 | - | 0.200 ± 0.002 | 0.195 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x64x24` | 0.107 ± 0.004 | - | 0.107 ± 0.001 | - | 0.172 ± 0.002 | 0.171 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.020 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `3x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `3x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.019 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `3x8x8` | 0.033 ± 0.000 | - | 0.034 ± 0.000 | - | 0.049 ± 0.000 | 0.050 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `4x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `4x4x4` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | - | 0.024 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `4x8x8` | 0.043 ± 0.000 | - | 0.044 ± 0.000 | - | 0.064 ± 0.000 | 0.065 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x128x128` | 2.707 ± 0.019 | - | 2.712 ± 0.010 | - | 21.157 ± 0.095 | 12.316 ± 0.353 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x2x2` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.016 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x32x32` | 0.149 ± 0.000 | - | 0.152 ± 0.003 | - | 1.550 ± 0.002 | 0.351 ± 0.131 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x4x4` | 0.030 ± 0.000 | - | 0.031 ± 0.000 | - | 0.042 ± 0.000 | 0.047 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x8x8` | 0.084 ± 0.001 | - | 0.085 ± 0.000 | - | 0.120 ± 0.000 | 0.120 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.878 ± 0.002 | - | 0.890 ± 0.012 | - | 0.901 ± 0.007 | 1.075 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 0.734 ± 0.002 | - | 0.732 ± 0.006 | - | 3.900 ± 0.004 | 1.181 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 2.244 ± 0.005 | - | 2.242 ± 0.009 | - | 12.751 ± 0.022 | 5.686 ± 0.088 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 1.709 ± 0.031 | - | 1.708 ± 0.041 | - | 1.808 ± 0.012 | 1.978 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.116 ± 0.004 | - | 0.116 ± 0.002 | - | 0.139 ± 0.002 | 0.156 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.080 ± 0.002 | - | 0.081 ± 0.001 | - | 0.107 ± 0.001 | 0.137 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.017 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.027 ± 0.000 | - | 0.028 ± 0.000 | - | 0.040 ± 0.000 | 0.041 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.021 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.035 ± 0.000 | - | 0.037 ± 0.000 | - | 0.052 ± 0.000 | 0.052 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 3.416 ± 0.011 | - | 3.415 ± 0.013 | - | 14.136 ± 0.028 | 6.892 ± 2.685 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.230 ± 0.003 | - | 0.231 ± 0.002 | - | 1.065 ± 0.006 | 0.328 ± 0.078 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.025 ± 0.000 | - | 0.026 ± 0.000 | - | 0.036 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.070 ± 0.000 | - | 0.071 ± 0.000 | - | 0.101 ± 0.000 | 0.096 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1024x2x2` | 0.859 ± 0.002 | - | 0.861 ± 0.005 | - | 0.918 ± 0.005 | 1.106 ± 0.077 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1024x4x4` | 0.365 ± 0.003 | - | 0.365 ± 0.003 | - | 3.899 ± 0.003 | 1.188 ± 0.058 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1024x8x8` | 1.131 ± 0.001 | - | 1.134 ± 0.004 | - | 12.797 ± 0.006 | 2.996 ± 0.077 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x128x128` | 1.681 ± 0.005 | - | 1.706 ± 0.066 | - | 1.756 ± 0.017 | 2.857 ± 0.875 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x32x32` | 0.115 ± 0.003 | - | 0.116 ± 0.001 | - | 0.140 ± 0.002 | 0.151 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x64x24` | 0.078 ± 0.001 | - | 0.080 ± 0.001 | - | 0.107 ± 0.001 | 0.136 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `3x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.017 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `3x8x8` | 0.027 ± 0.000 | - | 0.028 ± 0.000 | - | 0.040 ± 0.000 | 0.041 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `4x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `4x4x4` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.021 ± 0.000 | 0.024 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `4x8x8` | 0.036 ± 0.000 | - | 0.037 ± 0.000 | - | 0.052 ± 0.000 | 0.052 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x128x128` | 1.744 ± 0.015 | - | 1.741 ± 0.010 | - | 13.682 ± 0.025 | 8.507 ± 1.390 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x2x2` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x32x32` | 0.121 ± 0.001 | - | 0.122 ± 0.001 | - | 1.081 ± 0.003 | 0.224 ± 0.116 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x4x4` | 0.025 ± 0.000 | - | 0.026 ± 0.000 | - | 0.036 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x8x8` | 0.070 ± 0.000 | - | 0.071 ± 0.000 | - | 0.101 ± 0.000 | 0.111 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.470 ± 0.008 | - | unsupported | - | 0.260 ± 0.003 | 0.562 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 0.460 ± 0.003 | - | unsupported | - | 1.701 ± 0.006 | 0.765 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.284 ± 0.002 | - | unsupported | - | 4.609 ± 0.006 | 2.966 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 1.020 ± 0.013 | - | unsupported | - | 0.977 ± 0.013 | 1.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.050 ± 0.001 | - | unsupported | - | 0.049 ± 0.000 | 0.058 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.037 ± 0.002 | - | unsupported | - | 0.041 ± 0.000 | 0.049 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.016 ± 0.000 | - | unsupported | - | 0.019 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.021 ± 0.000 | - | unsupported | - | 0.023 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 2.089 ± 0.005 | - | unsupported | - | 7.553 ± 0.015 | 3.020 ± 1.731 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.103 ± 0.001 | - | unsupported | - | 0.362 ± 0.002 | 0.129 ± 0.061 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | unsupported | - | 0.018 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.041 ± 0.000 | - | unsupported | - | 0.041 ± 0.000 | 0.050 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1024x2x2` | 0.457 ± 0.004 | - | unsupported | - | 0.260 ± 0.002 | 0.576 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1024x4x4` | 0.231 ± 0.001 | - | unsupported | - | 1.716 ± 0.002 | 0.793 ± 0.053 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1024x8x8` | 0.645 ± 0.002 | - | unsupported | - | 4.584 ± 0.011 | 0.892 ± 0.633 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x128x128` | 1.016 ± 0.009 | - | unsupported | - | 0.963 ± 0.015 | 1.060 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x32x32` | 0.050 ± 0.001 | - | unsupported | - | 0.049 ± 0.001 | 0.057 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x64x24` | 0.037 ± 0.001 | - | unsupported | - | 0.041 ± 0.000 | 0.050 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `3x8x8` | 0.017 ± 0.000 | - | unsupported | - | 0.018 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `4x8x8` | 0.021 ± 0.000 | - | unsupported | - | 0.023 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x128x128` | 1.048 ± 0.003 | - | unsupported | - | 7.550 ± 0.016 | 6.279 ± 0.870 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x32x32` | 0.054 ± 0.001 | - | unsupported | - | 0.361 ± 0.003 | 0.105 ± 0.086 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x4x4` | 0.015 ± 0.000 | - | unsupported | - | 0.018 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x8x8` | 0.041 ± 0.000 | - | unsupported | - | 0.040 ± 0.000 | 0.051 ± 0.001 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.329 ± 0.003 | - | unsupported | - | 0.251 ± 0.001 | 0.759 ± 0.047 | 1.371 ± 0.391 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.088 ± 0.000 | - | unsupported | - | 0.029 ± 0.002 | 0.086 ± 0.020 | 0.078 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.149 ± 0.000 | - | unsupported | - | 0.038 ± 0.000 | 0.173 ± 0.011 | 0.148 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.132 ± 0.001 | - | unsupported | - | 0.071 ± 0.001 | 0.335 ± 0.035 | 0.504 ± 0.144 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x16x16,rhs=1` | 0.199 ± 0.004 | - | unsupported | - | 0.128 ± 0.001 | 1.051 ± 0.137 | 1.409 ± 0.669 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.089 ± 0.000 | - | unsupported | - | 0.025 ± 0.001 | 0.105 ± 0.022 | 0.079 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.152 ± 0.001 | - | unsupported | - | 0.035 ± 0.001 | 0.176 ± 0.026 | 0.148 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.080 ± 0.002 | - | unsupported | - | 0.051 ± 0.001 | 0.662 ± 0.091 | 0.535 ± 0.045 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.171 ± 0.001 | - | unsupported | - | 0.336 ± 0.003 | 0.605 ± 0.045 | 0.325 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.043 ± 0.000 | - | unsupported | - | 0.031 ± 0.000 | 0.183 ± 0.012 | 0.051 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.053 ± 0.000 | - | unsupported | - | 0.040 ± 0.000 | 0.197 ± 0.024 | 0.081 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.067 ± 0.000 | - | unsupported | - | 0.150 ± 0.001 | 0.323 ± 0.027 | 0.150 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x16x16,rhs=1` | 0.116 ± 0.001 | - | unsupported | - | 0.336 ± 0.002 | 0.633 ± 0.031 | 0.319 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.043 ± 0.000 | - | unsupported | - | 0.031 ± 0.000 | 0.159 ± 0.005 | 0.050 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.053 ± 0.000 | - | unsupported | - | 0.040 ± 0.000 | 0.219 ± 0.024 | 0.084 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.049 ± 0.000 | - | unsupported | - | 0.150 ± 0.001 | 0.331 ± 0.029 | 0.152 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.074 ± 0.000 | - | 0.074 ± 0.001 | - | 0.179 ± 0.002 | 0.293 ± 0.045 | 0.186 ± 0.004 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.032 ± 0.000 | - | 0.033 ± 0.000 | - | 0.056 ± 0.001 | 0.076 ± 0.000 | 0.038 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.038 ± 0.000 | - | 0.039 ± 0.000 | - | 0.069 ± 0.001 | 0.095 ± 0.001 | 0.055 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.031 ± 0.000 | - | 0.034 ± 0.000 | - | 0.103 ± 0.001 | 0.159 ± 0.018 | 0.095 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x16x16,rhs=1` | 0.040 ± 0.000 | - | 0.041 ± 0.000 | - | 0.177 ± 0.001 | 0.296 ± 0.062 | 0.191 ± 0.005 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.032 ± 0.000 | - | 0.033 ± 0.000 | - | 0.055 ± 0.001 | 0.080 ± 0.001 | 0.038 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.038 ± 0.000 | - | 0.039 ± 0.000 | - | 0.068 ± 0.001 | 0.096 ± 0.001 | 0.055 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.102 ± 0.001 | 0.177 ± 0.024 | 0.094 ± 0.001 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 7.410 ± 0.247 | - | 7.164 ± 0.254 | - | 18.301 ± 0.193 | 18.605 ± 1.377 | 22.050 ± 4.200 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 8 | `1536x1536` | 5.168 ± 0.074 | - | 4.947 ± 0.099 | - | 9.474 ± 0.062 | 16.918 ± 1.697 | 19.782 ± 4.816 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 6.255 ± 0.038 | - | 3.703 ± 0.009 | - | 5.946 ± 0.013 | 6.268 ± 0.040 | 5.567 ± 0.385 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 8 | `1024x1024` | 5.047 ± 0.074 | - | 2.643 ± 0.015 | - | 3.517 ± 0.016 | 5.490 ± 0.390 | 3.536 ± 0.464 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 5.756 ± 0.017 | - | 5.779 ± 0.015 | - | 6.288 ± 0.013 | 6.464 ± 0.035 | 6.288 ± 0.051 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 8 | `160x160` | 5.804 ± 0.007 | - | 5.845 ± 0.020 | - | 6.311 ± 0.022 | 6.419 ± 0.020 | 7.402 ± 0.077 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 7.663 ± 0.011 | - | 7.662 ± 0.010 | - | 7.160 ± 0.009 | 8.142 ± 0.024 | 7.930 ± 0.013 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 8 | `192x192` | 7.784 ± 0.016 | - | 7.787 ± 0.021 | - | 7.121 ± 0.023 | 8.206 ± 0.010 | 8.774 ± 0.019 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 7.569 ± 0.023 | - | 7.455 ± 0.011 | - | 8.940 ± 0.013 | 22.221 ± 0.071 | 7.978 ± 0.026 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 8 | `512x512` | 7.166 ± 0.016 | - | 7.193 ± 0.009 | - | 7.583 ± 0.025 | 22.057 ± 1.047 | 7.941 ± 0.052 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.147 ± 0.005 | 0.149 ± 0.001 | unsupported | - | 0.233 ± 0.002 | 1.557 ± 0.356 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 1.509 ± 0.008 | 1.494 ± 0.015 | unsupported | - | 3.089 ± 0.024 | 4.616 ± 1.377 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 8 | `256x128` | 0.142 ± 0.003 | 0.145 ± 0.000 | unsupported | - | 0.257 ± 0.005 | 0.741 ± 0.795 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 8 | `768x384` | 1.245 ± 0.004 | 1.256 ± 0.002 | unsupported | - | 1.766 ± 0.004 | 7.325 ± 1.031 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 5.726 ± 0.034 | - | 5.832 ± 0.046 | - | 10.890 ± 0.019 | 8.882 ± 0.062 | 7.080 ± 0.330 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 8 | `768x768` | 3.795 ± 0.037 | - | 3.911 ± 0.042 | - | 5.957 ± 0.019 | 6.470 ± 0.080 | 4.735 ± 0.137 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 3.713 ± 0.019 | 3.699 ± 0.012 | - | 3.418 ± 0.012 | 31.277 ± 0.229 | 3.151 ± 0.012 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 8 | `768x384,rhs=16` | - | 3.000 ± 0.012 | 3.035 ± 0.015 | - | 1.992 ± 0.013 | 30.939 ± 0.423 | 3.097 ± 0.028 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 6.212 ± 0.055 | - | 6.275 ± 0.049 | - | 9.947 ± 0.073 | 10.942 ± 0.911 | 13.032 ± 5.411 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 8 | `1024x1024` | 5.084 ± 0.075 | - | 5.120 ± 0.060 | - | 6.062 ± 0.496 | 12.636 ± 0.446 | 9.214 ± 5.683 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.197 ± 0.006 | - | 0.167 ± 0.015 | - | 0.862 ± 0.012 | 5.062 ± 0.593 | 2.827 ± 0.151 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 8 | `2048x2048` | 0.102 ± 0.003 | - | 0.121 ± 0.009 | - | 0.872 ± 0.014 | 2.505 ± 0.432 | 2.829 ± 0.006 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 8.879 ± 0.082 | - | 8.935 ± 0.035 | - | 11.650 ± 0.019 | 11.909 ± 0.105 | 12.211 ± 0.230 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 8 | `512x256` | 8.788 ± 0.057 | - | 9.046 ± 0.024 | - | 9.533 ± 0.024 | 14.967 ± 4.625 | 12.351 ± 0.651 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 8.879 ± 0.069 | - | 8.923 ± 0.036 | - | 11.661 ± 0.020 | 11.868 ± 0.095 | 12.184 ± 0.284 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 8 | `512x256` | 8.878 ± 0.083 | - | 8.982 ± 0.069 | - | 9.543 ± 0.032 | 14.093 ± 3.578 | 12.261 ± 0.548 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.507 ± 0.021 | 0.501 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 5.417 ± 0.219 | 5.301 ± 0.041 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 8 | `256x128` | 0.499 ± 0.021 | 0.501 ± 0.003 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 8 | `768x384` | 4.113 ± 0.257 | 4.010 ± 0.009 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.492 ± 0.021 | 0.499 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 5.357 ± 0.050 | 5.256 ± 0.015 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 8 | `256x128` | 0.503 ± 0.023 | 0.498 ± 0.003 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 8 | `768x384` | 4.067 ± 0.024 | 4.015 ± 0.011 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 6.239 ± 0.054 | - | 3.700 ± 0.009 | - | 5.940 ± 0.007 | 6.279 ± 0.039 | 5.661 ± 0.401 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 8 | `1024x1024` | 5.038 ± 0.126 | - | 2.639 ± 0.009 | - | 3.522 ± 0.010 | 5.304 ± 0.459 | 4.670 ± 1.489 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 12.102 ± 0.095 | 12.063 ± 0.017 | - | 22.741 ± 0.152 | 31.595 ± 0.231 | 32.016 ± 0.776 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 8 | `768x384` | - | 9.580 ± 0.035 | 9.473 ± 0.030 | - | 19.466 ± 0.040 | 30.626 ± 0.432 | 30.216 ± 2.448 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 7.360 ± 0.046 | - | 7.304 ± 0.027 | - | 10.051 ± 0.020 | 41.518 ± 2.047 | 9.007 ± 0.156 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 8 | `4096x4096,rhs=64` | 6.731 ± 0.067 | - | 6.647 ± 0.040 | - | 7.297 ± 0.166 | 42.591 ± 7.175 | 7.443 ± 0.284 | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.020 ± 0.000 | 0.021 ± 0.001 | 0.021 ± 0.000 | 1 | 0.038 ± 0.002 | 0.025 ± 0.001 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.246 ± 0.003 | 0.250 ± 0.005 | 0.252 ± 0.003 | 1 | 0.494 ± 0.007 | 0.204 ± 0.116 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 8 | `1024x64` | 0.013 ± 0.000 | 0.014 ± 0.001 | 0.014 ± 0.000 | 1 | 0.022 ± 0.001 | 0.030 ± 0.001 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 8 | `4096x256` | 0.129 ± 0.003 | 0.131 ± 0.001 | 0.130 ± 0.003 | 1 | 0.257 ± 0.002 | 0.341 ± 0.111 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.011 ± 0.000 | 0.011 ± 0.000 | 0.012 ± 0.000 | 1 | 0.031 ± 0.011 | 0.062 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.117 ± 0.001 | 0.122 ± 0.002 | 0.124 ± 0.003 | 1 | 0.228 ± 0.013 | 0.486 ± 0.015 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 8 | `1024x64` | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.000 | 1 | 0.026 ± 0.001 | 0.059 ± 0.005 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 8 | `4096x256` | 0.063 ± 0.001 | 0.064 ± 0.002 | 0.064 ± 0.002 | 1 | 0.127 ± 0.008 | 0.292 ± 0.025 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.030 ± 0.000 | 0.030 ± 0.000 | 0.031 ± 0.000 | 1 | 0.040 ± 0.002 | 0.071 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 0.415 ± 0.001 | 0.421 ± 0.002 | 0.421 ± 0.003 | 1 | 0.573 ± 0.020 | 0.339 ± 0.014 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 8 | `1024x64` | 0.017 ± 0.000 | 0.017 ± 0.000 | 0.018 ± 0.000 | 1 | 0.016 ± 0.000 | 0.060 ± 0.005 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 8 | `4096x256` | 0.209 ± 0.002 | 0.213 ± 0.001 | 0.213 ± 0.003 | 1 | 0.293 ± 0.004 | 0.348 ± 0.022 | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 4 | `1024x64` | 0.050 ± 0.000 (superseded) | 0.063 ± 0.001 (superseded) | unsupported | - | 0.037 ± 0.001 (superseded) | 0.084 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 4 | `4096x256` | 0.213 ± 0.006 (superseded) | 0.230 ± 0.005 (superseded) | unsupported | - | 0.224 ± 0.004 (superseded) | 0.404 ± 0.016 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 8 | `1024x64` | 0.051 ± 0.001 (superseded) | 0.063 ± 0.000 (superseded) | unsupported | - | 0.023 ± 0.001 (superseded) | 0.083 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 8 | `4096x256` | 0.199 ± 0.005 (superseded) | 0.212 ± 0.004 (superseded) | unsupported | - | 0.192 ± 0.010 (superseded) | 0.550 ± 0.141 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.013 ± 0.000 | 0.013 ± 0.000 | 0.055 ± 0.000 | 11 | 0.036 ± 0.001 | 0.082 ± 0.003 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.102 ± 0.001 | 0.105 ± 0.001 | 0.336 ± 0.004 | 11 | 0.367 ± 0.026 | 0.394 ± 0.023 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.013 ± 0.000 | 0.013 ± 0.000 | 0.048 ± 0.000 | 11 | 0.015 ± 0.000 | 0.085 ± 0.005 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.054 ± 0.002 | 0.056 ± 0.002 | 0.194 ± 0.010 | 11 | 0.197 ± 0.009 | 0.415 ± 0.099 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.021 ± 0.000 | 0.021 ± 0.000 | 0.053 ± 0.000 | 11 | 0.081 ± 0.001 | 0.063 ± 0.004 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.153 ± 0.003 | 0.154 ± 0.002 | 0.212 ± 0.009 | 11 | 0.941 ± 0.021 | 0.347 ± 0.015 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.021 ± 0.000 | 0.021 ± 0.000 | 0.052 ± 0.001 | 11 | 0.085 ± 0.020 | 0.068 ± 0.005 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.103 ± 0.001 | 0.087 ± 0.003 | 0.210 ± 0.010 | 11 | 0.780 ± 0.014 | 0.537 ± 0.038 | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 4 | `1024x64` | 0.060 ± 0.002 (superseded) | 0.070 ± 0.001 (superseded) | unsupported | - | 0.021 ± 0.000 (superseded) | 0.151 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 4 | `4096x256` | 0.256 ± 0.005 (superseded) | 0.278 ± 0.001 (superseded) | unsupported | - | 0.139 ± 0.003 (superseded) | 0.675 ± 0.019 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 8 | `1024x64` | 0.060 ± 0.001 (superseded) | 0.069 ± 0.001 (superseded) | unsupported | - | 0.018 ± 0.001 (superseded) | 0.147 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 8 | `4096x256` | 0.238 ± 0.008 (superseded) | 0.242 ± 0.010 (superseded) | unsupported | - | 0.155 ± 0.021 (superseded) | 0.855 ± 0.037 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.027 ± 0.000 | 0.027 ± 0.000 | 0.070 ± 0.001 | 10 | 0.022 ± 0.001 | 0.145 ± 0.003 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.255 ± 0.001 | 0.257 ± 0.001 | 0.412 ± 0.013 | 10 | 0.268 ± 0.020 | 0.691 ± 0.046 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.019 ± 0.000 | 0.019 ± 0.000 | 0.063 ± 0.000 | 10 | 0.007 ± 0.000 | 0.147 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.135 ± 0.001 | 0.135 ± 0.001 | 0.240 ± 0.008 | 10 | 0.149 ± 0.005 | 0.823 ± 0.044 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.025 ± 0.000 | 0.025 ± 0.000 | 0.061 ± 0.000 | 10 | 0.044 ± 0.001 | 0.080 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.261 ± 0.002 | 0.262 ± 0.003 | 0.267 ± 0.003 | 10 | 0.358 ± 0.021 | 0.443 ± 0.032 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.022 ± 0.000 | 0.023 ± 0.000 | 0.059 ± 0.001 | 10 | 0.018 ± 0.000 | 0.085 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.154 ± 0.003 | 0.150 ± 0.001 | 0.232 ± 0.007 | 10 | 0.353 ± 0.009 | 0.475 ± 0.046 | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 4 | `1024x64` | 0.074 ± 0.001 (superseded) | 0.086 ± 0.001 (superseded) | unsupported | - | unsupported | 0.166 ± 0.004 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 4 | `4096x256` | 0.353 ± 0.005 (superseded) | 0.371 ± 0.012 (superseded) | unsupported | - | unsupported | 0.849 ± 0.033 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 8 | `1024x64` | 0.074 ± 0.001 (superseded) | 0.087 ± 0.001 (superseded) | unsupported | - | unsupported | 0.168 ± 0.062 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 8 | `4096x256` | 0.329 ± 0.010 (superseded) | 0.340 ± 0.011 (superseded) | unsupported | - | unsupported | 0.888 ± 0.228 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.045 ± 0.000 | 0.046 ± 0.001 | 0.090 ± 0.001 | 13 | unsupported | 0.211 ± 0.005 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.592 ± 0.004 | 0.617 ± 0.003 | 0.637 ± 0.011 | 13 | unsupported | 0.856 ± 0.033 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.028 ± 0.000 | 0.028 ± 0.000 | 0.083 ± 0.000 | 13 | unsupported | 0.168 ± 0.006 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.303 ± 0.006 | 0.303 ± 0.003 | 0.375 ± 0.017 | 13 | unsupported | 0.907 ± 0.036 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.048 ± 0.000 | 0.048 ± 0.001 | 0.088 ± 0.000 | 13 | unsupported | 0.101 ± 0.045 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.552 ± 0.010 | 0.549 ± 0.008 | 0.431 ± 0.004 | 13 | unsupported | 0.596 ± 0.018 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.033 ± 0.000 | 0.032 ± 0.000 | 0.087 ± 0.000 | 13 | unsupported | 0.104 ± 0.005 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.320 ± 0.004 | 0.316 ± 0.005 | 0.404 ± 0.004 | 13 | unsupported | 0.631 ± 0.078 | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 4 | `1024x64` | 0.010 ± 0.000 (superseded) | 0.012 ± 0.001 (superseded) | unsupported | - | 0.007 ± 0.000 (superseded) | 0.022 ± 0.000 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 4 | `4096x256` | 0.033 ± 0.001 (superseded) | 0.033 ± 0.000 (superseded) | unsupported | - | 0.019 ± 0.000 (superseded) | 0.076 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 8 | `1024x64` | 0.010 ± 0.000 (superseded) | 0.012 ± 0.000 (superseded) | unsupported | - | 0.006 ± 0.000 (superseded) | 0.022 ± 0.000 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 8 | `4096x256` | 0.023 ± 0.001 (superseded) | 0.026 ± 0.000 (superseded) | unsupported | - | 0.012 ± 0.000 (superseded) | 0.078 ± 0.002 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.000 | 3 | 0.006 ± 0.000 | 0.022 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.027 ± 0.001 | 0.024 ± 0.001 | 0.028 ± 0.001 | 3 | 0.019 ± 0.001 | 0.079 ± 0.007 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.010 ± 0.000 | 0.010 ± 0.001 | 0.010 ± 0.000 | 3 | 0.006 ± 0.000 | 0.022 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.015 ± 0.000 | 0.017 ± 0.000 | 0.016 ± 0.000 | 3 | 0.012 ± 0.000 | 0.077 ± 0.010 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.000 | 3 | 0.007 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.029 ± 0.000 | 0.035 ± 0.000 | 0.031 ± 0.003 | 3 | 0.062 ± 0.000 | 0.056 ± 0.004 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.000 | 3 | 0.007 ± 0.000 | 0.016 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.024 ± 0.000 | 0.022 ± 0.000 | 0.024 ± 0.001 | 3 | 0.041 ± 0.001 | 0.053 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 4 | `1024x64` | 0.026 ± 0.000 (superseded) | 0.033 ± 0.000 (superseded) | unsupported | - | 0.040 ± 0.002 (superseded) | 0.072 ± 0.003 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 4 | `4096x256` | 0.111 ± 0.003 (superseded) | 0.121 ± 0.003 (superseded) | unsupported | - | 0.105 ± 0.001 (superseded) | 0.384 ± 0.027 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 8 | `1024x64` | 0.026 ± 0.001 (superseded) | 0.033 ± 0.000 (superseded) | unsupported | - | 0.040 ± 0.002 (superseded) | 0.075 ± 0.006 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 8 | `4096x256` | 0.103 ± 0.003 (superseded) | 0.110 ± 0.002 (superseded) | unsupported | - | 0.146 ± 0.010 (superseded) | 0.494 ± 0.048 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.009 ± 0.001 | 0.030 ± 0.000 | 7 | 0.041 ± 0.002 | 0.071 ± 0.005 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.065 ± 0.001 | 0.063 ± 0.001 | 0.190 ± 0.012 | 7 | 0.249 ± 0.030 | 0.381 ± 0.017 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.026 ± 0.000 | 7 | 0.025 ± 0.001 | 0.075 ± 0.005 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.037 ± 0.001 | 0.037 ± 0.001 | 0.102 ± 0.004 | 7 | 0.144 ± 0.008 | 0.526 ± 0.142 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.027 ± 0.000 | 7 | 0.088 ± 0.001 | 0.087 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.104 ± 0.002 | 0.109 ± 0.002 | 0.110 ± 0.007 | 7 | 1.178 ± 0.005 | 0.346 ± 0.018 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.027 ± 0.000 | 7 | 0.068 ± 0.022 | 0.067 ± 0.005 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.072 ± 0.002 | 0.064 ± 0.003 | 0.110 ± 0.001 | 7 | 1.177 ± 0.045 | 0.375 ± 0.019 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.000 | 1 | 0.027 ± 0.002 | 0.066 ± 0.003 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.083 ± 0.001 | 0.087 ± 0.002 | 0.089 ± 0.002 | 1 | 0.211 ± 0.007 | 0.343 ± 0.012 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 8 | `1024x64` | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.000 | 1 | 0.027 ± 0.001 | 0.064 ± 0.018 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 8 | `4096x256` | 0.045 ± 0.001 | 0.047 ± 0.002 | 0.048 ± 0.002 | 1 | 0.120 ± 0.004 | 0.300 ± 0.012 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.000 | 1 | 0.028 ± 0.001 | 0.071 ± 0.011 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.087 ± 0.001 | 0.091 ± 0.001 | 0.093 ± 0.002 | 1 | 0.218 ± 0.027 | 0.360 ± 0.028 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 8 | `1024x64` | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.000 | 1 | 0.028 ± 0.001 | 0.057 ± 0.029 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 8 | `4096x256` | 0.047 ± 0.002 | 0.049 ± 0.002 | 0.049 ± 0.003 | 1 | 0.123 ± 0.006 | 0.306 ± 0.023 | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 4 | `1024x64` | 0.059 ± 0.000 (superseded) | 0.070 ± 0.001 (superseded) | unsupported | - | 0.025 ± 0.001 (superseded) | 0.145 ± 0.003 (superseded) | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 4 | `4096x256` | 0.256 ± 0.003 (superseded) | 0.276 ± 0.004 (superseded) | unsupported | - | 0.171 ± 0.003 (superseded) | 0.666 ± 0.025 (superseded) | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 8 | `1024x64` | 0.059 ± 0.000 (superseded) | 0.071 ± 0.000 (superseded) | unsupported | - | 0.017 ± 0.000 (superseded) | 0.144 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 8 | `4096x256` | 0.239 ± 0.015 (superseded) | 0.247 ± 0.011 (superseded) | unsupported | - | 0.089 ± 0.002 (superseded) | 0.860 ± 0.027 (superseded) | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.014 ± 0.000 | 0.014 ± 0.001 | 0.068 ± 0.000 | 9 | 0.025 ± 0.001 | 0.148 ± 0.004 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.122 ± 0.001 | 0.120 ± 0.001 | 0.446 ± 0.007 | 9 | 0.169 ± 0.003 | 0.660 ± 0.015 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.015 ± 0.000 | 0.014 ± 0.000 | 0.062 ± 0.000 | 9 | 0.008 ± 0.000 | 0.148 ± 0.006 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.064 ± 0.002 | 0.067 ± 0.002 | 0.256 ± 0.008 | 9 | 0.088 ± 0.002 | 0.802 ± 0.022 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.020 ± 0.000 | 0.021 ± 0.000 | 0.061 ± 0.000 | 9 | 0.053 ± 0.000 | 0.080 ± 0.001 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.176 ± 0.003 | 0.172 ± 0.002 | 0.260 ± 0.003 | 9 | 0.746 ± 0.004 | 0.397 ± 0.022 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.018 ± 0.000 | 0.017 ± 0.000 | 0.060 ± 0.000 | 9 | 0.016 ± 0.000 | 0.083 ± 0.006 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.115 ± 0.004 | 0.124 ± 0.002 | 0.243 ± 0.008 | 9 | 0.409 ± 0.004 | 0.570 ± 0.050 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.026 ± 0.000 | 0.027 ± 0.000 | 0.027 ± 0.000 | 1 | 0.065 ± 0.002 | 0.132 ± 0.020 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 0.364 ± 0.002 | 0.370 ± 0.002 | 0.371 ± 0.003 | 1 | 0.526 ± 0.016 | 0.942 ± 0.056 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 8 | `1024x64` | 0.015 ± 0.000 | 0.015 ± 0.000 | 0.016 ± 0.000 | 1 | 0.065 ± 0.002 | 0.126 ± 0.005 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 8 | `4096x256` | 0.185 ± 0.001 | 0.188 ± 0.001 | 0.188 ± 0.002 | 1 | 0.269 ± 0.008 | 0.955 ± 0.047 | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 4 | `1024x64` | 0.240 ± 0.003 (superseded) | 0.565 ± 0.010 (superseded) | unsupported | - | 0.116 ± 0.002 (superseded) | 0.041 ± 0.002 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 4 | `4096x256` | 3.178 ± 0.027 (superseded) | 8.718 ± 0.122 (superseded) | unsupported | - | 1.089 ± 0.017 (superseded) | 0.311 ± 0.021 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 8 | `1024x64` | 0.244 ± 0.003 (superseded) | 0.561 ± 0.003 (superseded) | unsupported | - | 0.116 ± 0.002 (superseded) | 0.055 ± 0.007 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 8 | `4096x256` | 2.475 ± 0.017 (superseded) | 8.023 ± 0.031 (superseded) | unsupported | - | 0.637 ± 0.016 (superseded) | 0.320 ± 0.036 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.245 ± 0.002 | 0.250 ± 0.001 | 0.243 ± 0.002 | 43 | 0.122 ± 0.002 | 0.052 ± 0.009 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 3.205 ± 0.209 | 3.478 ± 0.021 | 3.493 ± 0.027 | 49 | 1.259 ± 0.043 | 0.295 ± 0.010 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.238 ± 0.002 | 0.251 ± 0.005 | 0.249 ± 0.004 | 43 | 0.100 ± 0.002 | 0.043 ± 0.003 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 2.349 ± 0.024 | 2.403 ± 0.018 | 2.423 ± 0.020 | 49 | 0.617 ± 0.016 | 0.323 ± 0.010 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.234 ± 0.000 | 0.256 ± 0.000 | 0.244 ± 0.001 | 43 | 0.183 ± 0.000 | 0.052 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 3.249 ± 0.040 | 3.537 ± 0.024 | 3.376 ± 0.023 | 49 | 1.338 ± 0.005 | 0.467 ± 0.018 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.241 ± 0.001 | 0.250 ± 0.002 | 0.246 ± 0.001 | 43 | 0.155 ± 0.000 | 0.053 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 2.507 ± 0.011 | 2.562 ± 0.030 | 2.582 ± 0.012 | 49 | 0.759 ± 0.005 | 0.590 ± 0.022 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 13.388 ± 0.013 | - | unsupported | - | 13.204 ± 0.021 | - | 21.979 ± 0.018 | 21.644 ± 0.133 |
| cpu/output_reuse | `add_into` | - | f64 | 8 | `33554432` | 13.478 ± 0.010 | - | unsupported | - | 13.046 ± 0.010 | - | 21.875 ± 0.024 | 15.224 ± 0.269 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 9.294 ± 0.010 | - | unsupported | - | 8.814 ± 0.074 | - | 14.280 ± 0.020 | 8.890 ± 0.087 |
| cpu/output_reuse | `conj_into` | - | c64 | 8 | `16777216` | 9.279 ± 0.004 | - | unsupported | - | 8.726 ± 0.111 | - | 14.295 ± 0.234 | 8.804 ± 0.142 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 8.934 ± 0.162 | - | unsupported | - | 8.839 ± 0.095 | - | 10.808 ± 0.084 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 8 | `33554432` | 9.082 ± 0.013 | - | unsupported | - | 8.610 ± 0.091 | - | 10.994 ± 0.046 | - |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 13.310 ± 0.018 | - | unsupported | - | 13.154 ± 0.019 | - | 22.150 ± 0.021 | 22.193 ± 0.251 |
| cpu/output_reuse | `div_into` | - | f64 | 8 | `33554432` | 13.310 ± 0.013 | - | unsupported | - | 12.979 ± 0.018 | - | 22.026 ± 0.030 | 20.670 ± 0.577 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 6.149 ± 0.042 | - | unsupported | - | 17.404 ± 0.378 | - | 7.570 ± 0.018 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 8 | `1024x1024` | 3.174 ± 0.002 | - | unsupported | - | 8.791 ± 0.017 | - | 4.312 ± 0.034 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 6.160 ± 0.015 | - | unsupported | - | 16.980 ± 0.026 | - | 7.489 ± 0.015 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 8 | `1024x1024` | 3.197 ± 0.010 | - | unsupported | - | 8.755 ± 0.015 | - | 3.666 ± 0.009 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 13.306 ± 0.011 | - | unsupported | - | 13.163 ± 0.016 | - | 21.986 ± 0.037 | 21.723 ± 0.156 |
| cpu/output_reuse | `mul_into` | - | f64 | 8 | `33554432` | 13.372 ± 0.018 | - | unsupported | - | 12.911 ± 6.167 | - | 21.987 ± 0.026 | 15.290 ± 0.160 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 8.908 ± 0.120 | - | unsupported | - | 8.824 ± 0.067 | - | 14.412 ± 0.112 | 16.571 ± 0.128 |
| cpu/output_reuse | `neg_into` | - | f64 | 8 | `33554432` | 9.084 ± 0.015 | - | unsupported | - | 8.578 ± 0.101 | - | 14.361 ± 0.027 | 10.288 ± 0.035 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.245 ± 0.001 | unsupported | unsupported | - | 0.312 ± 0.001 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 2.109 ± 0.002 | unsupported | unsupported | - | 3.516 ± 0.005 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 8 | `256x256,rhs=16` | 0.227 ± 0.000 | unsupported | unsupported | - | 0.362 ± 0.107 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 8 | `768x768,rhs=16` | 1.652 ± 0.003 | unsupported | unsupported | - | 2.056 ± 0.006 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 13.342 ± 0.017 | - | unsupported | - | 13.208 ± 0.024 | - | 21.981 ± 0.011 | 21.954 ± 0.309 |
| cpu/output_reuse | `sub_into` | - | f64 | 8 | `33554432` | 13.462 ± 0.017 | - | unsupported | - | 13.625 ± 2.684 | - | 21.979 ± 0.019 | 15.220 ± 0.056 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 19.007 ± 0.163 | - | 0.001 ± 0.000 | - | 14.018 ± 0.114 | 14.790 ± 0.259 | 62.844 ± 0.727 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 8 | `8192x1 -> 8192x4096` | 9.868 ± 0.068 | - | 0.001 ± 0.000 | - | 7.506 ± 0.146 | 14.344 ± 0.150 | 62.762 ± 0.885 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 10.720 ± 0.249 | - | 10.494 ± 0.172 | - | 10.508 ± 0.179 | 11.860 ± 0.187 | 32.702 ± 0.635 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 8 | `33554432` | 8.095 ± 0.104 | - | 8.046 ± 0.079 | - | 8.011 ± 0.080 | 11.879 ± 0.266 | 32.538 ± 0.350 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 28.686 ± 0.658 | - | 28.692 ± 0.332 | - | 27.754 ± 0.193 | 28.613 ± 0.304 | 123.403 ± 1.372 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 8 | `8192 -> 8192x8192` | 14.823 ± 0.145 | - | 14.977 ± 0.336 | - | 15.037 ± 0.241 | 28.734 ± 0.301 | 124.206 ± 0.201 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 8.682 ± 0.405 | - | 8.319 ± 0.084 | - | 11.498 ± 0.283 | 10.671 ± 0.230 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 8 | `8388608x2x2 -> 8388608x2` | 5.694 ± 0.080 | - | 5.673 ± 0.091 | - | 8.255 ± 0.110 | 10.548 ± 0.315 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 17.009 ± 0.429 | - | 0.001 ± 0.000 | - | 16.304 ± 0.095 | 21.561 ± 0.576 | 79.268 ± 0.571 | - |
| cpu/structural_shape | `reshape` | - | f64 | 8 | `33554432 -> 8192x4096` | 11.255 ± 0.038 | - | 0.001 ± 0.000 | - | 11.116 ± 0.103 | 13.795 ± 0.341 | 78.783 ± 0.216 | - |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 17.391 ± 0.175 | - | 0.001 ± 0.000 | - | 40.201 ± 0.219 | 19.952 ± 2.646 | 156.849 ± 0.501 | 34.715 ± 2.126 |
| cpu/structural_shape | `transpose` | - | f64 | 8 | `4096x4096` | 9.043 ± 0.111 | - | 0.001 ± 0.000 | - | 39.723 ± 0.094 | 19.498 ± 1.234 | 213.407 ± 0.377 | 24.123 ± 1.738 |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 8.582 ± 0.427 | - | 8.637 ± 0.316 | - | 11.006 ± 0.158 | 9.922 ± 0.358 | 40.524 ± 0.079 | - |
| cpu/structural_shape | `tril` | - | f64 | 8 | `4096x4096` | 4.849 ± 0.157 | - | 4.950 ± 0.050 | - | 5.581 ± 0.312 | 10.036 ± 0.244 | 40.986 ± 0.352 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 8.543 ± 0.137 | - | 8.482 ± 0.327 | - | 9.401 ± 0.213 | 9.827 ± 0.345 | 45.064 ± 0.724 | - |
| cpu/structural_shape | `triu` | - | f64 | 8 | `4096x4096` | 4.685 ± 0.306 | - | 4.942 ± 0.637 | - | 4.774 ± 0.096 | 10.132 ± 0.356 | 40.743 ± 0.526 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 8 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 4 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 8 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 8 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | - | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | - | f64 | 8 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Superseded rows

The following legacy axis-specific rows are preserved with their original recorded values for historical traceability, marked `superseded` (`benchmarks/superseded-rows.yaml`). Do not read ratios across backends from these rows; use the `contiguous_axis` and `strided_axis` replacement rows instead.

- `cpu/elementwise_reduction/masked_log_softmax_axis1` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `masked_log_softmax_contiguous_axis`, `masked_log_softmax_strided_axis`.
- `cpu/elementwise_reduction/reduce_max_axis0` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_max_contiguous_axis`, `reduce_max_strided_axis`.
- `cpu/elementwise_reduction/reduce_max_axis1` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_max_contiguous_axis`, `reduce_max_strided_axis`.
- `cpu/elementwise_reduction/reduce_min_axis0` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_min_contiguous_axis`, `reduce_min_strided_axis`.
- `cpu/elementwise_reduction/reduce_min_axis1` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_min_contiguous_axis`, `reduce_min_strided_axis`.
- `cpu/elementwise_reduction/reduce_prod_axis0` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_prod_contiguous_axis`, `reduce_prod_strided_axis`.
- `cpu/elementwise_reduction/reduce_prod_axis1` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_prod_contiguous_axis`, `reduce_prod_strided_axis`.
- `cpu/elementwise_reduction/reduce_sum_axis0` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_sum_contiguous_axis`, `reduce_sum_strided_axis`.
- `cpu/elementwise_reduction/reduce_sum_axis1` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_sum_contiguous_axis`, `reduce_sum_strided_axis`.
- `cpu/elementwise_reduction/reduce_sum_squares_axis0` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_sum_squares_contiguous_axis`, `reduce_sum_squares_strided_axis`.
- `cpu/neural_public_api/layer_norm` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `layer_norm_contiguous_axis`, `layer_norm_strided_axis`.
- `cpu/neural_public_api/log_softmax` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `log_softmax_contiguous_axis`, `log_softmax_strided_axis`.
- `cpu/neural_public_api/masked_softmax` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `masked_softmax_contiguous_axis`, `masked_softmax_strided_axis`.
- `cpu/neural_public_api/reduce_mean` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_mean_contiguous_axis`, `reduce_mean_strided_axis`.
- `cpu/neural_public_api/rms_norm` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `rms_norm_contiguous_axis`, `rms_norm_strided_axis`.
- `cpu/neural_public_api/softmax` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `softmax_contiguous_axis`, `softmax_strided_axis`.
- `cpu/neural_public_api/take_along_axis` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `take_along_axis_contiguous_axis`, `take_along_axis_strided_axis`.

## Trace launch counts

Per-operation trace launch and elementwise-region counters recorded on a steady-state untimed pass.

| suite | benchmark | dtype | threads | shape | backend | launches/op | planned commands | submissions/op | planned regions (ops) | fused/op | fallback/op |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `erf` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `erf` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 2.359533 | 147470.81 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 0.946129 | 59133.06 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 0.942990 | 58936.88 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 16 | 2.411604 | 150725.25 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 8 | tenferro-rs direct API (ms) | 16 | 0.557552 | 34847.00 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 16 | 0.560512 | 35032.00 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 2.089072 | 130567.00 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 0.875162 | 54697.62 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 0.862403 | 53900.19 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 16 | 2.087225 | 130451.56 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 8 | tenferro-rs direct API (ms) | 16 | 0.575941 | 35996.31 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 16 | 0.562532 | 35158.25 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 2.419502 | 151218.88 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 2.485410 | 155338.12 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 8 | tenferro-rs direct API (ms) | 16 | 1.368216 | 85513.50 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 8 | tenferro-rs eager mode (ms) | 16 | 1.397665 | 87354.06 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 5.902019 | 368876.19 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 5.549591 | 346849.44 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 8 | tenferro-rs direct API (ms) | 16 | 3.748191 | 234261.94 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 8 | tenferro-rs eager mode (ms) | 16 | 3.782360 | 236397.50 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 24.917341 | 1557333.81 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 3.722399 | 232649.94 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 2.345527 | 146595.44 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 2.379816 | 148738.50 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 73.854113 | 4615882.06 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 49.428093 | 3089255.81 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 24.151023 | 1509438.94 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 23.902052 | 1493878.25 |
| householder_qr | f64 | `256x128` | 8 | JAX Python (XLA CPU) (ms) | 16 | 11.849698 | 740606.12 |
| householder_qr | f64 | `256x128` | 8 | PyTorch Python (ms) | 16 | 4.113379 | 257086.19 |
| householder_qr | f64 | `256x128` | 8 | tenferro-rs direct API (ms) | 16 | 2.278988 | 142436.75 |
| householder_qr | f64 | `256x128` | 8 | tenferro-rs eager mode (ms) | 16 | 2.319868 | 144991.75 |
| householder_qr | f64 | `768x384` | 8 | JAX Python (XLA CPU) (ms) | 16 | 117.198266 | 7324891.62 |
| householder_qr | f64 | `768x384` | 8 | PyTorch Python (ms) | 16 | 28.249600 | 1765600.00 |
| householder_qr | f64 | `768x384` | 8 | tenferro-rs direct API (ms) | 16 | 19.922325 | 1245145.31 |
| householder_qr | f64 | `768x384` | 8 | tenferro-rs eager mode (ms) | 16 | 20.101109 | 1256319.31 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 8.109246 | 506827.88 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 8.018419 | 501151.19 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 86.671791 | 5416986.94 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 84.820885 | 5301305.31 |
| rank_revealing_qr | f64 | `256x128` | 8 | tenferro-rs direct API (ms) | 16 | 7.978160 | 498635.00 |
| rank_revealing_qr | f64 | `256x128` | 8 | tenferro-rs eager mode (ms) | 16 | 8.020378 | 501273.62 |
| rank_revealing_qr | f64 | `768x384` | 8 | tenferro-rs direct API (ms) | 16 | 65.815705 | 4113481.56 |
| rank_revealing_qr | f64 | `768x384` | 8 | tenferro-rs eager mode (ms) | 16 | 64.162397 | 4010149.81 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 7.877194 | 492324.62 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 7.979370 | 498710.62 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 85.719754 | 5357484.62 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 84.090401 | 5255650.06 |
| rank_revealing_qr_deficient | f64 | `256x128` | 8 | tenferro-rs direct API (ms) | 16 | 8.040398 | 502524.88 |
| rank_revealing_qr_deficient | f64 | `256x128` | 8 | tenferro-rs eager mode (ms) | 16 | 7.969469 | 498091.81 |
| rank_revealing_qr_deficient | f64 | `768x384` | 8 | tenferro-rs direct API (ms) | 16 | 65.068839 | 4066802.44 |
| rank_revealing_qr_deficient | f64 | `768x384` | 8 | tenferro-rs eager mode (ms) | 16 | 64.247005 | 4015437.81 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.580699 | 24698.42 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.410092 | 37657.69 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.300458 | 20319.66 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.318867 | 20607.30 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.363016 | 21297.12 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.635577 | 204447.12 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.954272 | 494284.00 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.964067 | 245508.38 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.000026 | 250003.25 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.012915 | 251614.38 |
| erf | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 1.931209 | 30175.14 |
| erf | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.416945 | 22139.77 |
| erf | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.860352 | 13443.00 |
| erf | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.871032 | 13609.88 |
| erf | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.914371 | 14287.05 |
| erf | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.727374 | 340921.75 |
| erf | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.054285 | 256785.63 |
| erf | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.032588 | 129073.50 |
| erf | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.046756 | 130844.50 |
| erf | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.037087 | 129635.88 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.949963 | 61718.17 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.990016 | 31094.00 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.704898 | 11014.03 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.713307 | 11145.42 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.765676 | 11963.69 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.884555 | 485569.38 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.821271 | 227658.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.938540 | 117317.50 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.974659 | 121832.38 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.988119 | 123514.88 |
| gelu | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.784400 | 59131.25 |
| gelu | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.645918 | 25717.47 |
| gelu | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.496265 | 7754.14 |
| gelu | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.504814 | 7887.72 |
| gelu | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.549073 | 8579.27 |
| gelu | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.337106 | 292138.25 |
| gelu | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.018417 | 127302.12 |
| gelu | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.502974 | 62871.75 |
| gelu | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.515794 | 64474.25 |
| gelu | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.514034 | 64254.25 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.525484 | 70710.69 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.551187 | 39862.30 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.894009 | 29593.89 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.902189 | 29721.70 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.958207 | 30596.98 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.713423 | 339177.88 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.584012 | 573001.50 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.318684 | 414835.50 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.369101 | 421137.62 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.371792 | 421474.00 |
| gelu_tanh | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.814210 | 59597.03 |
| gelu_tanh | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.020348 | 15942.94 |
| gelu_tanh | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.084695 | 16948.36 |
| gelu_tanh | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.087786 | 16996.66 |
| gelu_tanh | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.145834 | 17903.66 |
| gelu_tanh | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.780572 | 347571.50 |
| gelu_tanh | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.340205 | 292525.62 |
| gelu_tanh | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.672897 | 209112.12 |
| gelu_tanh | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.702835 | 212854.38 |
| gelu_tanh | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.703196 | 212899.50 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.274080 | 82407.50 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.319205 | 36237.58 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.825133 | 12892.70 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.827784 | 12934.12 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.537526 | 55273.84 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.155588 | 394448.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.936645 | 367080.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.819104 | 102388.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.843123 | 105390.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.691604 | 336450.50 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 5.435568 | 84930.75 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.965629 | 15087.95 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.831634 | 12994.28 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.832533 | 13008.33 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 3.101971 | 48468.30 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.316566 | 414570.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.573739 | 196717.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.431366 | 53920.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.449006 | 56125.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.554670 | 194333.75 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.022661 | 62854.08 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.197222 | 81206.59 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.341077 | 20954.33 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.352517 | 21133.08 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.383942 | 52874.09 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.772110 | 346513.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.530796 | 941349.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.221791 | 152723.88 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.232290 | 154036.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.699425 | 212428.12 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 4.378522 | 68414.41 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 5.468456 | 85444.62 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.359007 | 21234.48 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.348917 | 21076.83 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 3.303985 | 51624.77 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 4.297496 | 537187.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 6.240661 | 780082.62 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.820104 | 102513.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.696928 | 87116.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.683036 | 210379.50 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.310560 | 145477.50 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.397235 | 21831.80 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.744014 | 27250.22 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.754513 | 27414.27 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.498655 | 70291.48 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.531842 | 691480.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.145511 | 268188.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.042254 | 255281.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.058374 | 257296.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.295004 | 411875.50 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 9.439891 | 147498.30 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.420357 | 6568.08 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.228050 | 19188.28 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.225290 | 19145.16 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 4.060260 | 63441.56 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 6.587671 | 823458.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.189412 | 148676.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.080095 | 135011.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.079646 | 134955.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.920579 | 240072.38 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.147195 | 80424.92 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.837108 | 44329.81 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.630597 | 25478.08 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.623308 | 25364.19 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.928073 | 61376.14 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.541266 | 442658.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.867018 | 358377.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.087963 | 260995.37 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.095533 | 261941.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.137741 | 267217.62 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 5.420658 | 84697.78 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.156643 | 18072.55 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.415025 | 22109.77 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.485222 | 23206.59 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 3.798829 | 59356.70 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.800950 | 475118.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.827730 | 353466.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.230700 | 153837.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.199552 | 149944.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.858531 | 232316.38 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.507815 | 211059.61 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.903527 | 45367.61 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.917576 | 45587.12 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.738615 | 89665.86 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.846389 | 855798.62 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.738337 | 592292.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.932191 | 616523.88 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.092386 | 636548.25 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 10.738110 | 167782.97 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.800532 | 28133.31 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.780863 | 27825.98 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 5.317100 | 83079.69 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 7.255650 | 906956.25 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 2.424243 | 303030.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 2.427963 | 303495.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 2.999224 | 374903.00 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.435073 | 100548.02 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.069351 | 47958.61 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.060352 | 47818.00 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.655548 | 88367.94 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.771526 | 596440.75 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.419268 | 552408.50 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.393499 | 549187.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.446359 | 430794.88 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 6.670938 | 104233.41 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 2.105873 | 32904.27 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 2.020516 | 31570.56 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 5.586172 | 87283.94 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 5.044932 | 630616.50 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 2.563618 | 320452.25 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 2.525420 | 315677.50 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 3.235437 | 404429.62 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.406425 | 21975.39 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.413047 | 6453.86 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.607140 | 9486.56 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.640399 | 10006.23 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.662059 | 10344.67 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.633100 | 79137.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.152595 | 19074.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.215433 | 26929.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.191113 | 23889.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.225683 | 28210.38 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 1.406326 | 21973.84 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.399497 | 6242.14 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.610711 | 9542.36 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.650529 | 10164.52 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.666319 | 10411.23 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 0.618490 | 77311.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.092387 | 11548.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.121236 | 15154.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.139156 | 17394.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.129706 | 16213.25 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 0.989808 | 15465.75 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.422706 | 6604.78 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.602221 | 9409.70 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.627899 | 9810.92 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.651389 | 10177.95 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.444396 | 55549.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.492644 | 61580.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.229033 | 28629.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.278041 | 34755.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.244472 | 30559.00 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 1.003268 | 15676.06 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.429376 | 6709.00 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.599870 | 9372.97 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.638240 | 9972.50 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.659069 | 10297.95 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 0.425886 | 53235.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.328239 | 41029.88 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.188444 | 23555.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.175765 | 21970.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.193044 | 24130.50 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.550454 | 71100.84 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.623145 | 40986.64 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.588071 | 9188.61 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.593651 | 9275.80 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.888949 | 29514.83 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.044512 | 380564.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.995776 | 249472.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.516044 | 64505.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.505384 | 63173.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.517022 | 189627.75 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 4.809968 | 75155.75 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.582360 | 24724.38 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.594821 | 9294.08 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.600370 | 9380.78 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.676147 | 26189.80 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 4.208808 | 526101.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.154783 | 144347.88 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.296430 | 37053.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.298691 | 37336.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.814364 | 101795.50 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.586580 | 87290.31 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.639808 | 88122.00 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.870612 | 13603.31 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.905571 | 14149.55 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.717585 | 26837.27 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.766901 | 345862.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 9.426125 | 1178265.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.831823 | 103977.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.869992 | 108749.00 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.876311 | 109538.88 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 4.285524 | 66961.31 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 4.352742 | 68011.59 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.871192 | 13612.38 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.894241 | 13972.52 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.699475 | 26554.30 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.001581 | 375197.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 9.417430 | 1177178.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.572542 | 71567.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.514424 | 64303.00 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.880782 | 110097.75 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.220814 | 65950.22 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.745114 | 27267.41 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.566542 | 8852.22 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.574071 | 8969.86 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.627330 | 9802.03 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.743892 | 342986.50 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.686525 | 210815.62 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.667769 | 83471.12 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.696448 | 87056.00 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.711267 | 88908.38 |
| sigmoid | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 4.108050 | 64188.28 |
| sigmoid | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.747514 | 27304.91 |
| sigmoid | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.422037 | 6594.33 |
| sigmoid | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.430276 | 6723.06 |
| sigmoid | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.482355 | 7536.80 |
| sigmoid | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.397404 | 299675.50 |
| sigmoid | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.957659 | 119707.38 |
| sigmoid | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.361299 | 45162.38 |
| sigmoid | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.379438 | 47429.75 |
| sigmoid | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.381908 | 47738.50 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.526445 | 70725.70 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.771532 | 27680.19 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.579552 | 9055.50 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.588971 | 9202.67 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.644619 | 10072.17 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.877968 | 359746.00 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.746424 | 218303.00 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.697897 | 87237.12 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.727576 | 90947.00 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.745976 | 93247.00 |
| silu | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.651194 | 57049.91 |
| silu | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.760754 | 27511.78 |
| silu | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.432757 | 6761.83 |
| silu | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.437557 | 6836.83 |
| silu | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.487254 | 7613.34 |
| silu | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.451792 | 306474.00 |
| silu | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.984249 | 123031.12 |
| silu | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.373288 | 46661.00 |
| silu | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.392287 | 49035.88 |
| silu | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.394138 | 49267.25 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.478785 | 148106.02 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.614728 | 25230.12 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.905550 | 14149.22 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.905921 | 14155.02 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.376469 | 68382.33 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.283680 | 660460.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.351256 | 168907.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.977138 | 122142.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.962809 | 120351.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.569945 | 446243.12 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 9.449541 | 147649.08 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.528143 | 8252.23 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.928601 | 14509.39 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.927271 | 14488.61 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 3.942585 | 61602.89 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 6.415417 | 801927.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.707658 | 88457.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.512363 | 64045.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.534803 | 66850.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 2.046845 | 255855.62 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.123095 | 80048.36 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.423740 | 53495.94 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.285628 | 20087.94 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.322768 | 20668.25 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.898834 | 60919.28 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.179388 | 397423.50 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.964947 | 745618.38 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.407604 | 175950.50 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.374556 | 171819.50 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.083323 | 260415.38 |
| softmax_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 5.340761 | 83449.39 |
| softmax_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.000728 | 15636.38 |
| softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.140823 | 17825.36 |
| softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.119145 | 17486.64 |
| softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 3.828088 | 59813.88 |
| softmax_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 4.559285 | 569910.62 |
| softmax_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 3.273356 | 409169.50 |
| softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.918011 | 114751.38 |
| softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.988488 | 123561.00 |
| softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.947508 | 243438.50 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.441768 | 131902.62 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.163005 | 65046.95 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.693855 | 26466.48 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.702915 | 26608.05 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.757484 | 27460.69 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.537458 | 942182.25 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.204164 | 525520.50 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.910516 | 363814.50 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.960265 | 370033.12 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.971304 | 371413.00 |
| softplus | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 8.075404 | 126178.19 |
| softplus | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 4.152298 | 64879.66 |
| softplus | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.986759 | 15418.11 |
| softplus | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.986438 | 15413.09 |
| softplus | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.046957 | 16358.70 |
| softplus | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 7.636008 | 954501.00 |
| softplus | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.148852 | 268606.50 |
| softplus | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.478763 | 184845.38 |
| softplus | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.500913 | 187614.12 |
| softplus | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.501453 | 187681.62 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.299264 | 51551.00 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.821677 | 122213.70 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 15.671166 | 244861.97 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 15.993805 | 249903.20 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 15.551890 | 242998.28 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.356714 | 294589.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 10.070815 | 1258851.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 25.641855 | 3205231.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 27.826644 | 3478330.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 27.943751 | 3492968.88 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 2.779262 | 43425.97 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 6.423075 | 100360.55 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 15.201086 | 237516.97 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 16.058238 | 250909.97 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 15.921493 | 248773.33 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.587200 | 323400.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 4.933183 | 616647.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 18.789482 | 2348685.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 19.227677 | 2403459.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 19.380843 | 2422605.38 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.307263 | 51675.98 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.719392 | 183115.50 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 14.975358 | 233989.97 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 16.359103 | 255610.98 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 15.602349 | 243786.70 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.732570 | 466571.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 10.707784 | 1338473.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 25.989724 | 3248715.50 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 28.295300 | 3536912.50 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 27.005671 | 3375708.88 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.368364 | 52630.69 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 9.898324 | 154661.31 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 15.422069 | 240969.83 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 16.012180 | 250190.31 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 15.718270 | 245597.97 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 4.721808 | 590226.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 6.072676 | 759084.50 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 20.055051 | 2506881.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 20.497147 | 2562143.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 20.658853 | 2582356.62 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 4.988579 | 311786.19 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 3.914783 | 244673.94 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 56.257572 | 3516098.25 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 33.744176 | 2109011.00 |
| solve_read_into | f64 | `256x256,rhs=16` | 8 | PyTorch Python (ms) | 16 | 5.798735 | 362420.94 |
| solve_read_into | f64 | `256x256,rhs=16` | 8 | tenferro-rs direct API (ms) | 16 | 3.636016 | 227251.00 |
| solve_read_into | f64 | `768x768,rhs=16` | 8 | PyTorch Python (ms) | 16 | 32.892953 | 2055809.56 |
| solve_read_into | f64 | `768x768,rhs=16` | 8 | tenferro-rs direct API (ms) | 16 | 26.439651 | 1652478.19 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.019739 | 1233.69 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001840 | 115.00 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 8 | PyTorch Python (ms) | 16 | 0.019770 | 1235.62 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 8 | tenferro-rs direct API (ms) | 16 | 0.001800 | 112.50 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000120 | 7.50 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.018259 | 1141.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.007310 | 456.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 8 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 8 | PyTorch Python (ms) | 16 | 0.018109 | 1131.81 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 8 | tenferro-rs direct API (ms) | 16 | 0.007760 | 485.00 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000180 | 11.25 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.018789 | 1174.31 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.006830 | 426.88 |
| slice_view | f64 | `4194304 -> 2096128` | 8 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000170 | 10.62 |
| slice_view | f64 | `4194304 -> 2096128` | 8 | PyTorch Python (ms) | 16 | 0.018590 | 1161.88 |
| slice_view | f64 | `4194304 -> 2096128` | 8 | tenferro-rs direct API (ms) | 16 | 0.006859 | 428.69 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000100 | 6.25 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.017650 | 1103.12 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003260 | 203.75 |
| transpose_view | f64 | `4096x4096` | 8 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000100 | 6.25 |
| transpose_view | f64 | `4096x4096` | 8 | PyTorch Python (ms) | 16 | 0.017550 | 1096.88 |
| transpose_view | f64 | `4096x4096` | 8 | tenferro-rs direct API (ms) | 16 | 0.003400 | 212.50 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=8, shape=`2048x1536`): `tenferro-direct` is 10.8x faster than the slowest successful cell (`julia-base`, 4.251 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/chain_log1p_exp_mul` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 14.1x faster than the slowest successful cell (`julia-base`, 56.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/chain_log1p_exp_mul` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 16.9x faster than the slowest successful cell (`julia-base`, 55.547 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/chain_log1p_exp_mul` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 11.9x faster than the slowest successful cell (`julia-base`, 55.547 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 16.1x faster than the slowest successful cell (`julia-base`, 48.902 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 16.1x faster than the slowest successful cell (`julia-base`, 48.902 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 26.4x faster than the slowest successful cell (`julia-base`, 48.504 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 26.4x faster than the slowest successful cell (`julia-base`, 48.504 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 21.7x faster than the slowest successful cell (`julia-base`, 40.540 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 21.5x faster than the slowest successful cell (`julia-base`, 40.540 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 22.1x faster than the slowest successful cell (`julia-base`, 40.496 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 22.0x faster than the slowest successful cell (`julia-base`, 40.496 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 11.0x faster than the slowest successful cell (`julia-base`, 24.977 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`julia-base`, 24.977 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=8, shape=`4194304`): `pytorch-cpu` is 12.7x faster than the slowest successful cell (`julia-base`, 25.730 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 22.5x faster than the slowest successful cell (`julia-base`, 25.730 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 22.5x faster than the slowest successful cell (`julia-base`, 25.730 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 17.0x faster than the slowest successful cell (`julia-base`, 50.820 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 16.9x faster than the slowest successful cell (`julia-base`, 50.820 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 28.0x faster than the slowest successful cell (`julia-base`, 50.974 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 27.4x faster than the slowest successful cell (`julia-base`, 50.974 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 19.1x faster than the slowest successful cell (`julia-base`, 29.994 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 19.0x faster than the slowest successful cell (`julia-base`, 29.994 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=8, shape=`4194304`): `pytorch-cpu` is 14.5x faster than the slowest successful cell (`julia-base`, 29.833 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 33.8x faster than the slowest successful cell (`julia-base`, 29.833 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 33.9x faster than the slowest successful cell (`julia-base`, 29.833 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `pytorch-cpu` is 16.1x faster than the slowest successful cell (`julia-base`, 125.298 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`julia-base`, 125.298 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`julia-base`, 125.298 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `pytorch-cpu` is 32.1x faster than the slowest successful cell (`julia-base`, 127.257 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `strided-jl` is 11.3x faster than the slowest successful cell (`julia-base`, 127.257 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 20.5x faster than the slowest successful cell (`julia-base`, 127.257 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 20.5x faster than the slowest successful cell (`julia-base`, 127.257 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_contiguous_axis` (f64, threads=8, shape=`2048x2048`): `pytorch-cpu` is 10.8x faster than the slowest successful cell (`jax-cpu`, 1.216 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_contiguous_axis` (f64, threads=8, shape=`2048x2048`): `pytorch-cpu` is 10.6x faster than the slowest successful cell (`jax-cpu`, 1.190 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rem` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`julia-base`, 47.223 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rem` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 11.1x faster than the slowest successful cell (`julia-base`, 47.223 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=4, shape=`33554432`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`julia-base`, 182.950 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=4, shape=`33554432`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`julia-base`, 182.950 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=8, shape=`33554432`): `pytorch-cpu` is 15.4x faster than the slowest successful cell (`julia-base`, 182.664 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=8, shape=`33554432`): `tenferro-direct` is 16.3x faster than the slowest successful cell (`julia-base`, 182.664 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=8, shape=`33554432`): `tenferro-trace` is 16.3x faster than the slowest successful cell (`julia-base`, 182.664 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 21.1x faster than the slowest successful cell (`julia-base`, 47.721 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 20.9x faster than the slowest successful cell (`julia-base`, 47.721 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 27.8x faster than the slowest successful cell (`julia-base`, 50.570 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 27.9x faster than the slowest successful cell (`julia-base`, 50.570 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sqrt` (f64, threads=8, shape=`33554432`): `tenferro-direct` is 12.3x faster than the slowest successful cell (`julia-base`, 138.435 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sqrt` (f64, threads=8, shape=`33554432`): `tenferro-trace` is 12.4x faster than the slowest successful cell (`julia-base`, 138.435 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`julia-base`, 54.945 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`julia-base`, 54.945 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 20.2x faster than the slowest successful cell (`julia-base`, 54.986 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 20.1x faster than the slowest successful cell (`julia-base`, 54.986 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 22.4x faster than the slowest successful cell (`julia-base`, 3.457 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 21.5x faster than the slowest successful cell (`julia-base`, 3.457 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 22.1x faster than the slowest successful cell (`julia-base`, 3.457 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=8, shape=`1048576+1048576`): `pytorch-cpu` is 41.5x faster than the slowest successful cell (`julia-base`, 3.375 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=8, shape=`1048576+1048576`): `tenferro-direct` is 36.6x faster than the slowest successful cell (`julia-base`, 3.375 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=8, shape=`1048576+1048576`): `tenferro-trace` is 34.3x faster than the slowest successful cell (`julia-base`, 3.375 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=8, shape=`4194304 -> 2097152`): `jax-cpu` is 18.9x faster than the slowest successful cell (`julia-base`, 3.531 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=8, shape=`4194304 -> 2097152`): `pytorch-cpu` is 44.7x faster than the slowest successful cell (`julia-base`, 3.531 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=8, shape=`4194304 -> 2097152`): `tenferro-direct` is 39.2x faster than the slowest successful cell (`julia-base`, 3.531 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=8, shape=`4194304 -> 2097152`): `tenferro-trace` is 37.9x faster than the slowest successful cell (`julia-base`, 3.531 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 14.8x faster than the slowest successful cell (`julia-base`, 4.016 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 14.8x faster than the slowest successful cell (`julia-base`, 4.016 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=8, shape=`2097152`): `pytorch-cpu` is 19.3x faster than the slowest successful cell (`julia-base`, 3.726 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=8, shape=`2097152`): `tenferro-direct` is 18.2x faster than the slowest successful cell (`julia-base`, 3.726 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 25.3x faster than the slowest successful cell (`julia-base`, 4.276 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 28.6x faster than the slowest successful cell (`julia-base`, 4.276 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 27.1x faster than the slowest successful cell (`julia-base`, 4.276 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 28.2x faster than the slowest successful cell (`julia-base`, 4.276 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `jax-cpu` is 26.2x faster than the slowest successful cell (`julia-base`, 4.271 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `pytorch-cpu` is 52.1x faster than the slowest successful cell (`julia-base`, 4.271 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `tenferro-direct` is 44.5x faster than the slowest successful cell (`julia-base`, 4.271 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `tenferro-trace` is 43.0x faster than the slowest successful cell (`julia-base`, 4.271 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 12.4x faster than the slowest successful cell (`julia-base`, 5.299 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`julia-base`, 5.299 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 4172.8x faster than the slowest successful cell (`julia-base`, 5.299 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`): `pytorch-cpu` is 14.7x faster than the slowest successful cell (`julia-base`, 5.279 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`): `tenferro-direct` is 13.3x faster than the slowest successful cell (`julia-base`, 5.279 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`): `tenferro-trace` is 4291.9x faster than the slowest successful cell (`julia-base`, 5.279 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x128x128`): `tenferro-direct` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 0.787 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x128x128`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 0.787 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=8, shape=`8x128x128`): `tenferro-direct` is 19.2x faster than the slowest successful cell (`pytorch-cpu`, 0.726 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=8, shape=`8x128x128`): `tenferro-trace` is 18.7x faster than the slowest successful cell (`pytorch-cpu`, 0.726 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x2x2`): `tenferro-direct` is 12.3x faster than the slowest successful cell (`jax-cpu`, 0.778 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x2x2`): `tenferro-trace` is 12.1x faster than the slowest successful cell (`jax-cpu`, 0.778 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x4x4`): `tenferro-direct` is 13.5x faster than the slowest successful cell (`jax-cpu`, 3.359 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x4x4`): `tenferro-trace` is 13.5x faster than the slowest successful cell (`jax-cpu`, 3.359 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x8x8`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`jax-cpu`, 7.800 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x8x8`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`jax-cpu`, 7.800 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=8, shape=`8x128x128`): `tenferro-direct` is 17.4x faster than the slowest successful cell (`jax-cpu`, 5.547 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=8, shape=`8x128x128`): `tenferro-trace` is 17.5x faster than the slowest successful cell (`jax-cpu`, 5.547 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x2x2`): `tenferro-direct` is 12.2x faster than the slowest successful cell (`jax-cpu`, 1.729 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x2x2`): `tenferro-trace` is 12.1x faster than the slowest successful cell (`jax-cpu`, 1.729 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x4x4`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 4.642 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x4x4`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`pytorch-cpu`, 4.642 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x8x8`): `tenferro-direct` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 14.665 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x8x8`): `tenferro-trace` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 14.665 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`8x32x32`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 1.550 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`8x32x32`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`pytorch-cpu`, 1.550 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x4x4`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 3.899 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x4x4`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 3.899 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x8x8`): `tenferro-direct` is 11.3x faster than the slowest successful cell (`pytorch-cpu`, 12.797 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x8x8`): `tenferro-trace` is 11.3x faster than the slowest successful cell (`pytorch-cpu`, 12.797 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batched/batched_lu_factor` (f64, threads=8, shape=`1024x16x16,rhs=1`): `pytorch-cpu` is 11.0x faster than the slowest successful cell (`julia-base`, 1.409 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batched/batched_lu_factor` (f64, threads=8, shape=`1024x8x8,rhs=1`): `pytorch-cpu` is 13.0x faster than the slowest successful cell (`jax-cpu`, 0.662 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/householder_qr` (f64, threads=4, shape=`256x128`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`jax-cpu`, 1.557 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/householder_qr` (f64, threads=4, shape=`256x128`): `tenferro-eager` is 10.5x faster than the slowest successful cell (`jax-cpu`, 1.557 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `pytorch-cpu` is 15.5x faster than the slowest successful cell (`jax-cpu`, 30.939 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `tenferro-eager` is 10.3x faster than the slowest successful cell (`jax-cpu`, 30.939 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`jax-cpu`, 30.939 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 25.7x faster than the slowest successful cell (`jax-cpu`, 5.062 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 30.3x faster than the slowest successful cell (`jax-cpu`, 5.062 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=8, shape=`2048x2048`): `tenferro-direct` is 27.8x faster than the slowest successful cell (`julia-base`, 2.829 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=8, shape=`2048x2048`): `tenferro-trace` is 23.4x faster than the slowest successful cell (`julia-base`, 2.829 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/log_softmax_contiguous_axis` (f32, threads=8, shape=`1024x64`): `pytorch-cpu` is 22.5x faster than the slowest successful cell (`jax-cpu`, 0.147 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_contiguous_axis` (f32, threads=8, shape=`4096x256`): `tenferro-direct` is 14.2x faster than the slowest successful cell (`jax-cpu`, 0.526 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_contiguous_axis` (f32, threads=8, shape=`4096x256`): `tenferro-eager` is 14.1x faster than the slowest successful cell (`jax-cpu`, 0.526 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-direct` is 11.3x faster than the slowest successful cell (`pytorch-cpu`, 1.178 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-eager` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 1.178 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-trace` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 1.178 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=8, shape=`4096x256`): `tenferro-direct` is 16.4x faster than the slowest successful cell (`pytorch-cpu`, 1.177 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=8, shape=`4096x256`): `tenferro-eager` is 18.3x faster than the slowest successful cell (`pytorch-cpu`, 1.177 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=8, shape=`4096x256`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 1.177 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=4, shape=`1024x64`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.148 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=4, shape=`1024x64`): `tenferro-eager` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.148 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=8, shape=`1024x64`): `pytorch-cpu` is 17.9x faster than the slowest successful cell (`jax-cpu`, 0.148 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=8, shape=`1024x64`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.148 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=8, shape=`1024x64`): `tenferro-eager` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.148 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=8, shape=`4096x256`): `tenferro-direct` is 12.5x faster than the slowest successful cell (`jax-cpu`, 0.802 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=8, shape=`4096x256`): `tenferro-eager` is 12.0x faster than the slowest successful cell (`jax-cpu`, 0.802 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis_contiguous_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 11.9x faster than the slowest successful cell (`tenferro-trace`, 3.493 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 50275.0x faster than the slowest successful cell (`julia-base`, 62.844 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=8, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 53188.2x faster than the slowest successful cell (`julia-base`, 62.762 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 60509.8x faster than the slowest successful cell (`julia-base`, 79.268 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=8, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 63534.8x faster than the slowest successful cell (`julia-base`, 78.783 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 135214.3x faster than the slowest successful cell (`julia-base`, 156.849 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`): `jax-cpu` is 10.9x faster than the slowest successful cell (`julia-base`, 213.407 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`): `tenferro-direct` is 23.6x faster than the slowest successful cell (`julia-base`, 213.407 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`): `tenferro-trace` is 183971.7x faster than the slowest successful cell (`julia-base`, 213.407 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=8, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 11.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 142.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=8, shape=`33554432 -> 8192x4096`): `julia-base` is 161.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 106.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=8, shape=`4194304 -> 2096128`): `julia-base` is 105.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 183.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=8, shape=`4096x4096`): `julia-base` is 182.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 13204.0 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 33.0x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 13633.4 GB/s at 0.001 ms. The conservative physical lower bound is 0.021 ms, so the cell is 17.0x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 214748.4 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 536.9x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=8, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 227487.7 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 284.4x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 204912.6 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 512.3x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=8, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 216480.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 270.6x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 115704.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 289.3x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 115704.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 144.6x faster than the bound.
