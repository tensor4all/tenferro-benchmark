# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/public_api/20261221_111854/run.yaml`
- Timestamp: `2026-12-21T02:18:54.711986+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 4 8`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/evo2-zen5-16c/cpu/public_api/20261221_111854`.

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

- CSV: `data/results/evo2-zen5-16c/cpu/public_api/20261221_111854/cpu_public_api_t4_20261221_111854.csv`
- CSV: `data/results/evo2-zen5-16c/cpu/public_api/20261221_111854/cpu_public_api_t8_20261221_111854.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 0.808 ± 0.003 | - | 0.813 ± 0.003 | - | 1.436 ± 0.012 | 1.730 ± 0.022 | 1.248 ± 0.051 | - |
| cpu/complex | `cholesky` | - | c64 | 8 | `448x448` | 0.672 ± 0.002 | - | 0.675 ± 0.003 | - | 0.772 ± 0.006 | 1.469 ± 0.044 | 1.107 ± 0.443 | - |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 19.162 ± 0.286 | - | 18.330 ± 0.551 | - | 18.141 ± 0.163 | 18.368 ± 0.486 | 70.286 ± 0.161 | 35.030 ± 0.488 |
| cpu/complex | `conj` | - | c64 | 8 | `16777216` | 12.249 ± 0.165 | - | 12.039 ± 0.407 | - | 12.843 ± 0.719 | 18.340 ± 0.375 | 71.065 ± 0.364 | 28.040 ± 3.273 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 17.822 ± 0.288 | - | 17.738 ± 0.297 | - | 16.925 ± 0.133 | 16.152 ± 0.230 | 77.392 ± 2.479 | 30.790 ± 3.710 |
| cpu/complex | `div` | - | c64 | 8 | `8388608` | 10.009 ± 0.171 | - | 9.975 ± 0.217 | - | 10.602 ± 0.087 | 16.589 ± 0.262 | 75.169 ± 1.458 | 19.543 ± 1.708 |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 6.277 ± 0.012 | - | 6.248 ± 0.008 | - | 17.702 ± 0.047 | 16.416 ± 0.229 | 8.411 ± 0.779 | - |
| cpu/complex | `dot_general` | - | c64 | 8 | `640x640` | 3.195 ± 0.016 | - | 3.193 ± 0.010 | - | 6.692 ± 0.045 | 8.858 ± 0.341 | 4.569 ± 0.703 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 6.280 ± 0.015 | - | unsupported | - | 17.831 ± 0.051 | 16.622 ± 0.575 | 8.210 ± 0.495 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 8 | `640x640` | 3.192 ± 0.019 | - | unsupported | - | 6.814 ± 0.023 | 8.833 ± 0.498 | 4.321 ± 0.346 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 5.362 ± 0.032 | - | 5.383 ± 0.014 | - | 8.947 ± 0.008 | 10.807 ± 0.023 | 10.910 ± 0.018 | - |
| cpu/complex | `eig` | - | c64 | 8 | `112x112` | 5.515 ± 0.051 | - | 5.544 ± 0.010 | - | 8.642 ± 0.029 | 10.920 ± 0.014 | 11.037 ± 0.074 | - |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 17.712 ± 0.026 | - | 17.677 ± 0.022 | - | 22.526 ± 0.229 | 18.384 ± 0.205 | 55.528 ± 4.422 | 17.734 ± 1.372 |
| cpu/complex | `exp` | - | c64 | 8 | `4194304` | 8.835 ± 0.010 | - | 8.842 ± 0.015 | - | 11.511 ± 0.680 | 18.482 ± 0.083 | 56.216 ± 2.898 | 12.040 ± 1.499 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 22.485 ± 0.019 | - | 22.634 ± 0.032 | - | 29.309 ± 0.297 | 34.016 ± 0.151 | 99.333 ± 0.900 | 29.709 ± 1.605 |
| cpu/complex | `log` | - | c64 | 8 | `4194304` | 11.342 ± 0.016 | - | 11.340 ± 0.028 | - | 15.592 ± 0.902 | 17.622 ± 0.708 | 100.269 ± 1.185 | 17.929 ± 1.137 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 11.395 ± 0.285 | - | 11.382 ± 0.183 | - | 11.793 ± 0.128 | 11.890 ± 0.441 | 35.462 ± 0.239 | 22.312 ± 2.814 |
| cpu/complex | `mul` | - | c64 | 8 | `8388608` | 8.455 ± 0.230 | - | 8.351 ± 0.156 | - | 8.967 ± 0.488 | 12.011 ± 0.397 | 35.627 ± 0.188 | 14.949 ± 3.045 |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.517 ± 0.028 | - | 3.992 ± 0.018 | - | 4.291 ± 0.019 | 1.717 ± 0.172 | 4.255 ± 0.110 | - |
| cpu/complex | `norm_fro` | - | c64 | 8 | `2048x1536` | 0.390 ± 0.049 | - | 2.076 ± 0.012 | - | 2.153 ± 0.013 | 1.690 ± 0.142 | 4.251 ± 0.190 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 1.660 ± 0.009 | - | 1.630 ± 0.007 | - | 3.736 ± 0.020 | 5.910 ± 1.055 | 4.726 ± 0.040 | - |
| cpu/complex | `qr` | - | c64 | 8 | `256x256` | 1.356 ± 0.005 | - | 1.358 ± 0.012 | - | 3.068 ± 0.018 | 5.404 ± 1.335 | 4.841 ± 0.518 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 1.195 ± 0.003 | - | 1.090 ± 0.004 | - | 1.821 ± 0.009 | 2.406 ± 0.495 | 1.542 ± 0.014 | - |
| cpu/complex | `solve` | - | c64 | 8 | `384x384,rhs=8` | 0.953 ± 0.017 | - | 0.883 ± 0.004 | - | 1.345 ± 0.015 | 2.137 ± 0.091 | 1.118 ± 0.125 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 3.731 ± 0.009 | - | 3.742 ± 0.017 | - | 3.265 ± 0.015 | 3.371 ± 0.057 | 3.374 ± 0.035 | - |
| cpu/complex | `svd` | - | c64 | 8 | `160x160` | 3.724 ± 0.012 | - | 3.717 ± 0.012 | - | 2.650 ± 0.019 | 5.071 ± 0.399 | 3.322 ± 0.063 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 6.275 ± 0.008 | - | 6.260 ± 0.010 | - | 17.722 ± 0.041 | 16.375 ± 0.132 | 7.547 ± 0.021 | - |
| cpu/complex | `tensordot` | - | c64 | 8 | `640x640` | 3.201 ± 0.018 | - | 3.201 ± 0.020 | - | 6.707 ± 0.018 | 8.392 ± 0.205 | 3.929 ± 0.044 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 6.166 ± 0.008 | - | unsupported | - | 17.434 ± 0.016 | 12.850 ± 0.054 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 8 | `1024x1024` | 3.172 ± 0.010 | - | unsupported | - | 10.897 ± 0.018 | 7.017 ± 0.253 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 17.513 ± 0.362 | - | 17.399 ± 0.606 | - | 17.412 ± 0.112 | 19.976 ± 0.376 | 74.646 ± 0.472 | 45.213 ± 0.329 |
| cpu/elementwise_reduction | `abs` | - | f64 | 8 | `33554432` | 11.730 ± 0.433 | - | 11.498 ± 0.200 | - | 12.538 ± 0.224 | 19.554 ± 0.291 | 71.345 ± 1.294 | 27.518 ± 0.292 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 21.280 ± 0.261 | - | 21.051 ± 0.622 | - | 22.122 ± 0.186 | 23.547 ± 1.014 | 71.920 ± 0.477 | 52.157 ± 3.381 |
| cpu/elementwise_reduction | `add` | - | f64 | 8 | `33554432` | 16.369 ± 0.132 | - | 16.156 ± 0.106 | - | 17.178 ± 0.331 | 23.399 ± 0.403 | 71.297 ± 0.301 | 33.293 ± 3.654 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 3.896 ± 0.023 | - | 9.290 ± 0.042 | - | 14.782 ± 0.396 | 9.765 ± 0.216 | 56.151 ± 5.031 | 15.455 ± 5.799 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 8 | `4194304` | 3.318 ± 0.094 | - | 4.667 ± 0.025 | - | 9.827 ± 0.814 | 12.007 ± 0.345 | 55.651 ± 4.583 | 8.118 ± 2.823 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 4.178 ± 0.021 | - | 4.276 ± 0.105 | - | 6.769 ± 0.314 | 7.302 ± 0.151 | 18.010 ± 6.535 | 10.647 ± 8.186 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 8 | `8388608` | 4.274 ± 0.132 | - | 4.292 ± 0.126 | - | 5.570 ± 0.271 | 7.501 ± 0.218 | 17.380 ± 5.239 | 7.459 ± 7.145 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 9.411 ± 0.033 | - | 9.463 ± 0.021 | - | 11.747 ± 0.467 | 11.808 ± 0.331 | 15.778 ± 0.146 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 8 | `33554432` | 9.548 ± 0.009 | - | 9.514 ± 0.097 | - | 10.297 ± 0.251 | 11.732 ± 0.222 | 15.723 ± 0.105 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 3.022 ± 0.008 | - | 3.036 ± 0.016 | - | 10.857 ± 0.174 | 26.157 ± 0.122 | 51.930 ± 3.951 | 14.280 ± 9.585 |
| cpu/elementwise_reduction | `cos` | - | f64 | 8 | `8388608` | 1.819 ± 0.042 | - | 1.806 ± 0.258 | - | 6.638 ± 0.904 | 26.577 ± 0.121 | 52.307 ± 3.862 | 7.466 ± 10.426 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 21.289 ± 0.777 | - | 21.328 ± 0.205 | - | 21.505 ± 0.451 | 23.113 ± 0.194 | 82.033 ± 1.141 | 51.460 ± 1.104 |
| cpu/elementwise_reduction | `div` | - | f64 | 8 | `33554432` | 16.232 ± 0.164 | - | 16.093 ± 0.213 | - | 16.710 ± 0.130 | 22.587 ± 0.349 | 78.802 ± 0.735 | 32.650 ± 1.711 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 1.882 ± 0.100 | - | 1.874 ± 0.287 | - | 7.980 ± 0.271 | 6.030 ± 0.305 | 41.044 ± 7.311 | 12.129 ± 8.445 |
| cpu/elementwise_reduction | `exp` | - | f64 | 8 | `8388608` | 1.793 ± 0.011 | - | 1.895 ± 0.013 | - | 5.436 ± 1.148 | 6.307 ± 0.308 | 41.365 ± 6.194 | 6.231 ± 9.368 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 2.262 ± 0.007 | - | 2.268 ± 0.009 | - | 4.198 ± 0.378 | 3.575 ± 0.139 | 25.135 ± 4.530 | 7.636 ± 6.494 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 8 | `4194304` | 1.147 ± 0.013 | - | 1.148 ± 0.007 | - | 2.118 ± 0.477 | 3.785 ± 0.349 | 25.150 ± 5.628 | 4.190 ± 3.523 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 2.990 ± 0.009 | - | 3.004 ± 0.024 | - | 10.656 ± 0.329 | 11.335 ± 0.224 | 50.838 ± 6.239 | 17.341 ± 9.407 |
| cpu/elementwise_reduction | `log` | - | f64 | 8 | `8388608` | 1.821 ± 0.445 | - | 1.815 ± 0.038 | - | 5.604 ± 0.714 | 11.366 ± 0.220 | 51.418 ± 7.182 | 11.067 ± 9.191 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 1.577 ± 0.005 | - | 1.579 ± 0.009 | - | 4.142 ± 0.508 | 6.371 ± 0.261 | 33.444 ± 5.064 | 8.506 ± 6.255 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 8 | `4194304` | 0.852 ± 0.077 | - | 0.822 ± 0.097 | - | 2.284 ± 0.262 | 6.631 ± 0.298 | 29.835 ± 4.426 | 4.932 ± 0.654 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | - | f64 | 4 | `1024x64` | 0.097 ± 0.001 (superseded) | 0.111 ± 0.001 (superseded) | unsupported | - | unsupported | 0.103 ± 0.005 (superseded) | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | - | f64 | 8 | `1024x64` | 0.093 ± 0.001 (superseded) | 0.110 ± 0.001 (superseded) | unsupported | - | unsupported | 0.148 ± 0.003 (superseded) | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.059 ± 0.001 | 0.059 ± 0.032 | unsupported | - | unsupported | 0.150 ± 0.006 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 8 | `1024x64` | 0.035 ± 0.000 | 0.035 ± 0.000 | unsupported | - | unsupported | 0.153 ± 0.009 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.054 ± 0.000 | 0.054 ± 0.039 | unsupported | - | unsupported | 0.133 ± 0.007 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 8 | `1024x64` | 0.036 ± 0.000 | 0.035 ± 0.000 | unsupported | - | unsupported | 0.134 ± 0.015 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 21.811 ± 0.343 | - | 21.434 ± 0.639 | - | 21.728 ± 0.103 | 23.637 ± 0.304 | 84.839 ± 0.457 | 51.906 ± 1.461 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 8 | `33554432` | 16.286 ± 0.152 | - | 16.205 ± 0.162 | - | 16.744 ± 0.100 | 23.391 ± 0.354 | 79.259 ± 0.913 | 33.138 ± 1.200 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 22.072 ± 0.706 | - | 21.315 ± 0.267 | - | 21.898 ± 0.176 | 23.556 ± 0.444 | 84.036 ± 0.775 | 52.488 ± 0.472 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 8 | `33554432` | 16.330 ± 0.170 | - | 16.155 ± 0.135 | - | 16.675 ± 0.188 | 23.467 ± 0.541 | 79.580 ± 0.571 | 33.458 ± 1.383 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 21.702 ± 0.225 | - | 20.843 ± 0.492 | - | 22.288 ± 0.301 | 23.589 ± 0.273 | 82.561 ± 0.484 | 48.583 ± 1.067 |
| cpu/elementwise_reduction | `mul` | - | f64 | 8 | `33554432` | 16.350 ± 0.165 | - | 16.197 ± 0.212 | - | 16.982 ± 0.954 | 23.640 ± 0.283 | 81.502 ± 1.055 | 31.614 ± 0.845 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 18.427 ± 0.345 | - | 17.356 ± 0.255 | - | 17.513 ± 0.085 | 19.862 ± 0.444 | 74.209 ± 0.467 | 44.637 ± 0.654 |
| cpu/elementwise_reduction | `neg` | - | f64 | 8 | `33554432` | 11.601 ± 0.256 | - | 11.488 ± 0.223 | - | 12.565 ± 0.175 | 19.509 ± 0.319 | 70.555 ± 1.011 | 28.511 ± 0.206 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 12.374 ± 0.039 | - | 12.395 ± 0.064 | - | 8.021 ± 0.319 | 14.598 ± 0.389 | 124.814 ± 5.574 | 22.664 ± 7.146 |
| cpu/elementwise_reduction | `pow` | - | f64 | 8 | `4194304` | 6.202 ± 0.037 | - | 6.195 ± 0.014 | - | 4.206 ± 0.227 | 16.256 ± 0.468 | 124.901 ± 5.743 | 11.611 ± 1.042 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 4.262 ± 0.027 | - | 4.302 ± 0.046 | - | 4.259 ± 0.027 | 16.994 ± 0.042 | 12.837 ± 0.032 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 8 | `8192x4096` | 4.219 ± 0.043 | - | 4.241 ± 0.019 | - | 4.180 ± 0.042 | 16.979 ± 0.023 | 11.512 ± 0.190 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | - | f64 | 4 | `2048x2048` | 0.504 ± 0.014 (superseded) | - | 0.507 ± 0.027 (superseded) | - | 8.231 ± 0.059 (superseded) | 0.462 ± 0.021 (superseded) | 1.124 ± 0.131 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | - | f64 | 8 | `2048x2048` | 0.253 ± 0.003 (superseded) | - | 0.259 ± 0.012 (superseded) | - | 5.639 ± 0.029 (superseded) | 0.452 ± 0.063 (superseded) | 1.214 ± 0.067 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | - | f64 | 4 | `2048x2048` | 0.460 ± 0.009 (superseded) | - | 0.471 ± 0.007 (superseded) | - | 0.787 ± 0.012 (superseded) | 1.171 ± 0.040 (superseded) | 0.622 ± 0.036 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | - | f64 | 8 | `2048x2048` | 0.332 ± 0.003 (superseded) | - | 0.273 ± 0.005 (superseded) | - | 0.397 ± 0.008 (superseded) | 1.180 ± 0.037 (superseded) | 0.594 ± 0.020 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.510 ± 0.030 | - | 0.508 ± 0.021 | - | 0.209 ± 0.016 | 1.193 ± 0.047 | 1.086 ± 0.029 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.254 ± 0.007 | - | 0.253 ± 0.011 | - | 0.109 ± 0.008 | 1.188 ± 0.043 | 1.076 ± 0.103 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.379 ± 0.016 | - | 0.400 ± 0.012 | - | 0.651 ± 0.150 | 0.467 ± 0.048 | 0.659 ± 0.039 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.222 ± 0.008 | - | 0.225 ± 0.004 | - | 0.403 ± 0.008 | 0.477 ± 0.034 | 0.571 ± 0.033 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 4.286 ± 0.024 | - | 4.295 ± 0.039 | - | 4.244 ± 0.010 | 16.990 ± 0.040 | 12.964 ± 0.037 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 8 | `8192x4096` | 4.397 ± 0.004 | - | 4.199 ± 0.015 | - | 4.132 ± 0.005 | 16.973 ± 0.020 | 12.751 ± 0.034 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | - | f64 | 4 | `2048x2048` | 0.483 ± 0.024 (superseded) | - | 0.522 ± 0.066 (superseded) | - | 8.177 ± 0.144 (superseded) | 0.485 ± 0.056 (superseded) | 1.109 ± 0.084 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | - | f64 | 8 | `2048x2048` | 0.237 ± 0.004 (superseded) | - | 0.240 ± 0.006 (superseded) | - | 6.321 ± 0.025 (superseded) | 0.531 ± 0.030 (superseded) | 1.121 ± 0.127 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | - | f64 | 4 | `4096x4096` | 2.525 ± 0.039 (superseded) | - | 2.583 ± 0.022 (superseded) | - | 2.915 ± 0.014 (superseded) | 4.541 ± 0.103 (superseded) | 4.537 ± 0.079 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | - | f64 | 8 | `4096x4096` | 2.091 ± 0.011 (superseded) | - | 2.134 ± 0.026 (superseded) | - | 1.941 ± 0.016 (superseded) | 4.549 ± 0.093 (superseded) | 4.500 ± 0.042 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.489 ± 0.008 | - | 0.497 ± 0.043 | - | 0.200 ± 0.010 | 1.181 ± 0.035 | 1.243 ± 0.090 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.255 ± 0.015 | - | 0.239 ± 0.016 | - | 0.109 ± 0.007 | 1.183 ± 0.030 | 1.120 ± 0.138 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.445 ± 0.024 | - | 0.480 ± 0.012 | - | 0.625 ± 0.003 | 0.506 ± 0.016 | 0.636 ± 0.035 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.260 ± 0.008 | - | 0.251 ± 0.007 | - | 0.430 ± 0.005 | 0.443 ± 0.037 | 0.593 ± 0.026 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 4.940 ± 0.014 | - | 4.950 ± 0.009 | - | 4.152 ± 0.013 | 8.298 ± 0.027 | 6.745 ± 0.025 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 8 | `8192x4096` | 4.676 ± 0.006 | - | 4.683 ± 0.005 | - | 4.178 ± 0.019 | 8.298 ± 0.052 | 7.132 ± 0.044 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | - | f64 | 4 | `2048x2048` | 0.178 ± 0.008 (superseded) | - | 0.170 ± 0.005 (superseded) | - | 0.684 ± 0.025 (superseded) | 0.428 ± 0.045 (superseded) | 0.590 ± 0.021 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | - | f64 | 8 | `2048x2048` | 0.094 ± 0.005 (superseded) | - | 0.099 ± 0.004 (superseded) | - | 0.570 ± 0.005 (superseded) | 0.442 ± 0.074 (superseded) | 0.611 ± 0.045 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | - | f64 | 4 | `2048x2048` | 0.413 ± 0.006 (superseded) | - | 0.415 ± 0.006 (superseded) | - | 0.168 ± 0.008 (superseded) | 0.368 ± 0.064 (superseded) | 0.569 ± 0.063 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | - | f64 | 8 | `2048x2048` | 0.239 ± 0.004 (superseded) | - | 0.240 ± 0.004 (superseded) | - | 0.096 ± 0.009 (superseded) | 0.367 ± 0.050 (superseded) | 0.591 ± 0.030 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.188 ± 0.010 | - | 0.191 ± 0.004 | - | 0.187 ± 0.008 | 0.364 ± 0.048 | 0.584 ± 0.040 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.104 ± 0.003 | - | 0.101 ± 0.004 | - | 0.092 ± 0.009 | 0.354 ± 0.021 | 0.578 ± 0.023 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.411 ± 0.007 | - | 0.419 ± 0.007 | - | 0.654 ± 0.015 | 0.457 ± 0.076 | 0.630 ± 0.036 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.235 ± 0.006 | - | 0.236 ± 0.006 | - | 0.461 ± 0.008 | 0.410 ± 0.067 | 0.587 ± 0.030 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 4.926 ± 0.011 | - | 4.940 ± 0.010 | - | 4.238 ± 0.033 | 6.161 ± 0.160 | 6.937 ± 0.047 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 8 | `8192x4096` | 4.674 ± 0.005 | - | 4.683 ± 0.005 | - | 4.252 ± 0.125 | 6.062 ± 0.164 | 7.261 ± 0.034 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | - | f64 | 4 | `2048x2048` | 0.181 ± 0.007 (superseded) | - | 0.174 ± 0.015 (superseded) | - | 0.647 ± 0.010 (superseded) | 0.454 ± 0.054 (superseded) | 0.656 ± 0.072 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | - | f64 | 8 | `2048x2048` | 0.089 ± 0.005 (superseded) | - | 0.098 ± 0.004 (superseded) | - | 0.431 ± 0.006 (superseded) | 0.426 ± 0.059 (superseded) | 0.573 ± 0.028 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | - | f64 | 4 | `2048x2048` | 0.410 ± 0.008 (superseded) | - | 0.413 ± 0.006 (superseded) | - | 0.181 ± 0.014 (superseded) | 0.329 ± 0.032 (superseded) | 0.577 ± 0.021 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | - | f64 | 8 | `2048x2048` | 0.240 ± 0.003 (superseded) | - | 0.246 ± 0.004 (superseded) | - | 0.093 ± 0.003 (superseded) | 0.304 ± 0.045 (superseded) | 0.591 ± 0.048 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.171 ± 0.008 | - | 0.174 ± 0.009 | - | 0.166 ± 0.010 | 0.329 ± 0.044 | 0.652 ± 0.078 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.097 ± 0.004 | - | 0.099 ± 0.003 | - | 0.097 ± 0.004 | 0.319 ± 0.043 | 0.565 ± 0.038 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | - | f64 | 4 | `2048x2048` | 0.172 ± 0.002 (superseded) | 0.166 ± 0.002 (superseded) | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | - | f64 | 8 | `2048x2048` | 0.088 ± 0.001 (superseded) | 0.085 ± 0.004 (superseded) | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.170 ± 0.002 | 0.169 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.087 ± 0.003 | 0.086 ± 0.004 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.388 ± 0.003 | 0.394 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.239 ± 0.003 | 0.238 ± 0.001 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.411 ± 0.005 | - | 0.418 ± 0.007 | - | 0.643 ± 0.006 | 0.469 ± 0.040 | 0.621 ± 0.028 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.236 ± 0.003 | - | 0.239 ± 0.006 | - | 0.457 ± 0.004 | 0.402 ± 0.124 | 0.565 ± 0.031 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 10.065 ± 0.032 | - | 8.426 ± 0.076 | - | 11.371 ± 0.161 | 13.162 ± 0.279 | 48.063 ± 3.903 | 16.843 ± 9.397 |
| cpu/elementwise_reduction | `rem` | - | f64 | 8 | `8388608` | 4.558 ± 0.019 | - | 4.341 ± 0.011 | - | 6.895 ± 0.244 | 15.715 ± 0.556 | 47.740 ± 4.069 | 7.932 ± 7.494 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 18.270 ± 0.898 | - | 17.849 ± 0.706 | - | 22.206 ± 0.176 | 35.717 ± 0.411 | 182.951 ± 0.186 | 64.934 ± 2.817 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 8 | `33554432` | 11.375 ± 0.128 | - | 11.254 ± 0.060 | - | 13.756 ± 0.346 | 35.632 ± 0.380 | 183.529 ± 0.277 | 39.315 ± 2.702 |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 23.414 ± 0.239 | - | 22.352 ± 0.094 | - | 26.843 ± 0.331 | 25.285 ± 0.329 | 79.376 ± 0.931 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 8 | `33554432` | 17.797 ± 0.146 | - | 17.703 ± 0.075 | - | 18.132 ± 0.119 | 24.609 ± 0.270 | 78.451 ± 0.705 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 18.015 ± 0.427 | - | 17.859 ± 0.547 | - | 19.063 ± 0.124 | 20.419 ± 0.235 | 76.865 ± 1.281 | 45.346 ± 2.753 |
| cpu/elementwise_reduction | `sign` | - | f64 | 8 | `33554432` | 11.781 ± 0.326 | - | 11.659 ± 0.126 | - | 12.895 ± 0.168 | 19.928 ± 0.167 | 68.761 ± 0.607 | 28.708 ± 0.498 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 2.270 ± 0.157 | - | 2.284 ± 0.133 | - | 11.126 ± 0.132 | 26.043 ± 0.167 | 50.469 ± 4.735 | 20.460 ± 8.316 |
| cpu/elementwise_reduction | `sin` | - | f64 | 8 | `8388608` | 1.820 ± 0.012 | - | 1.818 ± 0.078 | - | 7.387 ± 1.230 | 26.585 ± 0.271 | 51.487 ± 5.323 | 11.457 ± 6.233 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 17.478 ± 0.625 | - | 16.819 ± 0.691 | - | 32.960 ± 0.555 | 19.757 ± 0.196 | 143.859 ± 2.869 | 55.521 ± 3.066 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 8 | `33554432` | 11.398 ± 0.129 | - | 11.267 ± 0.087 | - | 18.328 ± 0.221 | 19.903 ± 0.377 | 139.293 ± 0.954 | 35.266 ± 2.391 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 21.334 ± 0.634 | - | 21.456 ± 0.658 | - | 22.032 ± 0.169 | 23.480 ± 0.482 | 78.335 ± 0.360 | 50.044 ± 2.286 |
| cpu/elementwise_reduction | `sub` | - | f64 | 8 | `33554432` | 16.422 ± 0.196 | - | 16.232 ± 0.117 | - | 17.092 ± 0.366 | 23.510 ± 0.376 | 73.348 ± 1.662 | 32.894 ± 2.708 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 5.430 ± 0.006 | - | 5.449 ± 0.007 | - | 15.076 ± 0.118 | 5.752 ± 0.293 | 55.046 ± 6.336 | 16.219 ± 8.120 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 8 | `8388608` | 2.722 ± 0.025 | - | 2.736 ± 0.036 | - | 9.182 ± 0.946 | 6.030 ± 0.277 | 59.746 ± 7.680 | 9.016 ± 7.094 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 21.894 ± 0.140 | 22.287 ± 0.579 | unsupported | - | 26.799 ± 0.181 | 25.470 ± 0.367 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 8 | `33554432` | 17.595 ± 0.088 | 17.541 ± 0.096 | unsupported | - | 18.118 ± 0.188 | 24.921 ± 0.506 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.154 ± 0.005 | - | 0.154 ± 0.007 | - | 0.160 ± 0.006 | 0.656 ± 0.132 | 3.396 ± 1.753 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 8 | `1048576+1048576` | 0.095 ± 0.004 | - | 0.094 ± 0.010 | - | 0.081 ± 0.005 | 0.642 ± 0.135 | 3.444 ± 1.883 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.159 ± 0.011 | - | 0.163 ± 0.004 | - | 0.146 ± 0.004 | 0.170 ± 0.074 | 0.764 ± 0.111 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 8 | `4194304 -> 2097152` | 0.091 ± 0.005 | - | 0.091 ± 0.003 | - | 0.076 ± 0.004 | 0.186 ± 0.067 | 0.788 ± 0.107 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.267 ± 0.009 | - | unsupported | - | 0.275 ± 0.018 | 0.649 ± 0.032 | 4.090 ± 1.487 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 8 | `2097152` | 0.173 ± 0.060 | - | unsupported | - | 0.178 ± 0.022 | 0.607 ± 0.085 | 4.482 ± 1.425 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.129 ± 0.003 | - | 0.130 ± 0.002 | - | 0.142 ± 0.004 | 0.092 ± 0.018 | 0.625 ± 0.325 | - |
| cpu/indexing_layout | `gather` | - | f64 | 8 | `262144` | 0.070 ± 0.002 | - | 0.070 ± 0.002 | - | 0.072 ± 0.002 | 0.100 ± 0.055 | 0.692 ± 0.441 | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.162 ± 0.006 | - | 0.167 ± 0.008 | - | 0.232 ± 0.008 | 0.244 ± 0.035 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 8 | `2097152` | 0.080 ± 0.003 | - | 0.085 ± 0.005 | - | 0.122 ± 0.008 | 0.233 ± 0.028 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.151 ± 0.009 | - | 0.150 ± 0.007 | - | 0.155 ± 0.005 | 0.211 ± 0.064 | 3.272 ± 3.667 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 8 | `2097152` | 0.086 ± 0.011 | - | 0.094 ± 0.014 | - | 0.078 ± 0.012 | 0.217 ± 0.074 | 4.549 ± 3.550 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 0.662 ± 0.004 | - | 0.668 ± 0.006 | - | 0.248 ± 0.003 | 0.294 ± 0.069 | 0.296 ± 0.524 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 8 | `262144` | 0.666 ± 0.003 | - | 0.665 ± 0.003 | - | 0.266 ± 0.007 | 0.330 ± 0.068 | 0.286 ± 0.016 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.511 ± 0.019 | - | 0.001 ± 0.000 | - | 0.418 ± 0.024 | 0.688 ± 0.207 | 5.261 ± 2.414 | - |
| cpu/indexing_layout | `slice` | - | f64 | 8 | `4194304 -> 2096128` | 0.371 ± 0.025 | - | 0.001 ± 0.000 | - | 0.328 ± 0.019 | 0.712 ± 0.225 | 5.237 ± 2.246 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.074 ± 0.001 | - | 0.075 ± 0.000 | - | 0.035 ± 0.000 | 0.083 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.130 ± 0.001 | - | 0.132 ± 0.000 | - | 0.054 ± 0.000 | 0.141 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.070 ± 0.000 | - | 0.077 ± 0.000 | - | 0.173 ± 0.000 | 0.285 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.034 ± 0.000 | - | 0.036 ± 0.000 | - | 0.112 ± 0.002 | 0.127 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.069 ± 0.001 | - | 0.069 ± 0.001 | - | 0.795 ± 0.002 | 0.339 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.027 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1024x2x2` | 0.074 ± 0.001 | - | 0.075 ± 0.000 | - | 0.032 ± 0.000 | 0.076 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1024x4x4` | 0.129 ± 0.001 | - | 0.131 ± 0.001 | - | 0.050 ± 0.000 | 0.118 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1024x8x8` | 0.040 ± 0.000 | - | 0.040 ± 0.000 | - | 0.164 ± 0.001 | 0.271 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x128x128` | 0.036 ± 0.000 | - | 0.037 ± 0.000 | - | 0.097 ± 0.004 | 0.105 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x32x32` | 0.004 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `4x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x128x128` | 0.038 ± 0.000 | - | 0.039 ± 0.000 | - | 0.728 ± 0.003 | 0.328 ± 0.062 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x32x32` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.026 ± 0.000 | 0.027 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.112 ± 0.001 | - | 0.114 ± 0.001 | - | 0.576 ± 0.008 | 0.758 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.494 ± 0.003 | - | 0.494 ± 0.002 | - | 1.999 ± 0.003 | 1.620 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 1.504 ± 0.006 | - | 1.513 ± 0.007 | - | 6.115 ± 0.005 | 4.762 ± 1.458 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 1.492 ± 0.011 | - | 1.493 ± 0.011 | - | 1.286 ± 0.014 | 2.223 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.077 ± 0.009 | - | 0.078 ± 0.000 | - | 0.102 ± 0.001 | 0.126 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.023 ± 0.000 | 0.035 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.025 ± 0.001 | - | 0.026 ± 0.000 | - | 0.029 ± 0.000 | 0.043 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 3.000 ± 0.006 | - | 2.992 ± 0.004 | - | 10.004 ± 0.013 | 9.602 ± 0.146 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.159 ± 0.002 | - | 0.161 ± 0.002 | - | 0.789 ± 0.002 | 0.355 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | - | 0.021 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.048 ± 0.000 | - | 0.049 ± 0.000 | - | 0.053 ± 0.000 | 0.090 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1024x2x2` | 0.060 ± 0.001 | - | 0.061 ± 0.000 | - | 0.573 ± 0.004 | 0.766 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1024x4x4` | 0.251 ± 0.002 | - | 0.251 ± 0.001 | - | 2.026 ± 0.002 | 2.113 ± 1.286 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1024x8x8` | 0.757 ± 0.003 | - | 0.761 ± 0.003 | - | 6.150 ± 0.008 | 5.260 ± 0.109 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x128x128` | 1.487 ± 0.013 | - | 1.470 ± 0.046 | - | 1.078 ± 0.007 | 2.382 ± 1.120 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x32x32` | 0.077 ± 0.000 | - | 0.078 ± 0.000 | - | 0.105 ± 0.001 | 0.164 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `3x8x8` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.023 ± 0.000 | 0.039 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `4x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `4x8x8` | 0.025 ± 0.000 | - | 0.026 ± 0.000 | - | 0.029 ± 0.000 | 0.052 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x128x128` | 1.501 ± 0.005 | - | 1.515 ± 0.008 | - | 8.273 ± 0.017 | 6.850 ± 0.217 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x32x32` | 0.083 ± 0.001 | - | 0.085 ± 0.001 | - | 0.803 ± 0.002 | 0.549 ± 0.174 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x4x4` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | - | 0.021 ± 0.000 | 0.029 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x8x8` | 0.048 ± 0.000 | - | 0.049 ± 0.000 | - | 0.053 ± 0.000 | 0.093 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.387 ± 0.004 | - | 0.390 ± 0.002 | - | 0.334 ± 0.004 | 0.309 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 0.436 ± 0.003 | - | 0.434 ± 0.003 | - | 1.728 ± 0.016 | 1.202 ± 0.148 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 1.329 ± 0.007 | - | 1.331 ± 0.011 | - | 5.223 ± 0.004 | 2.563 ± 1.303 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 1.139 ± 0.027 | - | 1.251 ± 0.015 | - | 0.731 ± 0.010 | 1.205 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.070 ± 0.003 | - | 0.070 ± 0.000 | - | 0.073 ± 0.001 | 0.101 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | - | 0.025 ± 0.000 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 2.487 ± 0.014 | - | 2.474 ± 0.007 | - | 5.611 ± 0.024 | 4.997 ± 0.613 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.142 ± 0.002 | - | 0.141 ± 0.001 | - | 0.552 ± 0.002 | 0.257 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.018 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.043 ± 0.000 | - | 0.044 ± 0.000 | - | 0.045 ± 0.000 | 0.056 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1024x2x2` | 0.398 ± 0.003 | - | 0.388 ± 0.003 | - | 0.332 ± 0.003 | 0.317 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1024x4x4` | 0.221 ± 0.002 | - | 0.222 ± 0.002 | - | 1.712 ± 0.004 | 1.185 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1024x8x8` | 0.664 ± 0.003 | - | 0.666 ± 0.002 | - | 5.256 ± 0.004 | 2.404 ± 0.333 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x128x128` | 1.221 ± 0.028 | - | 1.230 ± 0.029 | - | 0.708 ± 0.009 | 1.237 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x32x32` | 0.070 ± 0.002 | - | 0.071 ± 0.001 | - | 0.074 ± 0.001 | 0.101 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `3x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `3x8x8` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `4x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `4x8x8` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | - | 0.025 ± 0.000 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x128x128` | 1.295 ± 0.009 | - | 1.290 ± 0.007 | - | 5.391 ± 0.034 | 3.699 ± 0.841 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x32x32` | 0.076 ± 0.002 | - | 0.077 ± 0.001 | - | 0.559 ± 0.003 | 0.265 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x4x4` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.018 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x8x8` | 0.043 ± 0.001 | - | 0.044 ± 0.000 | - | 0.045 ± 0.000 | 0.063 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.317 ± 0.003 | - | 0.319 ± 0.002 | - | 0.178 ± 0.000 | 0.308 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 0.310 ± 0.003 | - | 0.310 ± 0.003 | - | 0.876 ± 0.003 | 1.160 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 0.883 ± 0.002 | - | 0.888 ± 0.002 | - | 2.746 ± 0.002 | 3.013 ± 1.313 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.519 ± 0.007 | - | 0.525 ± 0.012 | - | 0.495 ± 0.003 | 1.186 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.039 ± 0.000 | - | 0.040 ± 0.000 | - | 0.034 ± 0.000 | 0.087 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.017 ± 0.000 | 0.030 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.046 ± 0.005 | - | 1.057 ± 0.004 | - | 3.796 ± 0.008 | 4.767 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.079 ± 0.001 | - | 0.079 ± 0.000 | - | 0.227 ± 0.000 | 0.225 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.012 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.028 ± 0.000 | - | 0.030 ± 0.000 | - | 0.027 ± 0.000 | 0.055 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1024x2x2` | 0.318 ± 0.003 | - | 0.317 ± 0.002 | - | 0.176 ± 0.001 | 0.307 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1024x4x4` | 0.159 ± 0.002 | - | 0.159 ± 0.002 | - | 0.880 ± 0.001 | 1.255 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1024x8x8` | 0.448 ± 0.003 | - | 0.448 ± 0.003 | - | 2.753 ± 0.009 | 4.078 ± 0.465 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x128x128` | 0.512 ± 0.003 | - | 0.514 ± 0.007 | - | 0.521 ± 0.004 | 1.178 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x32x32` | 0.039 ± 0.000 | - | 0.040 ± 0.000 | - | 0.034 ± 0.000 | 0.087 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `3x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `4x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.017 ± 0.000 | 0.029 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x128x128` | 0.529 ± 0.003 | - | 0.532 ± 0.003 | - | 4.019 ± 0.011 | 3.793 ± 0.491 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x32x32` | 0.043 ± 0.000 | - | 0.044 ± 0.000 | - | 0.228 ± 0.003 | 0.298 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.012 ± 0.000 | 0.020 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x8x8` | 0.029 ± 0.001 | - | 0.030 ± 0.000 | - | 0.027 ± 0.000 | 0.066 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.108 ± 0.000 | - | 0.109 ± 0.001 | - | 0.074 ± 0.001 | 0.107 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.204 ± 0.010 | - | 0.213 ± 0.001 | - | 0.109 ± 0.001 | 0.169 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.155 ± 0.001 | - | 0.162 ± 0.001 | - | 0.180 ± 0.001 | 0.406 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.098 ± 0.003 | - | 0.105 ± 0.001 | - | 0.137 ± 0.002 | 0.173 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.016 ± 0.000 | 0.017 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.019 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.209 ± 0.003 | - | 0.207 ± 0.002 | - | 0.297 ± 0.003 | 0.545 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | - | 0.033 ± 0.000 | 0.097 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.013 ± 0.000 | 0.016 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1024x2x2` | 0.109 ± 0.010 | - | 0.109 ± 0.000 | - | 0.064 ± 0.000 | 0.106 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1024x4x4` | 0.198 ± 0.003 | - | 0.199 ± 0.002 | - | 0.097 ± 0.000 | 0.177 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1024x8x8` | 0.086 ± 0.003 | - | 0.087 ± 0.001 | - | 0.146 ± 0.001 | 0.680 ± 0.114 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x128x128` | 0.101 ± 0.001 | - | 0.101 ± 0.001 | - | 0.135 ± 0.002 | 0.169 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x32x32` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.017 ± 0.000 | 0.034 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x64x24` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.019 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `3x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `4x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x128x128` | 0.109 ± 0.001 | - | 0.111 ± 0.001 | - | 0.210 ± 0.002 | 0.487 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x32x32` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.028 ± 0.001 | 0.106 ± 0.072 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.013 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.226 ± 0.003 | - | 0.225 ± 0.002 | - | 0.138 ± 0.000 | 0.226 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.150 ± 0.001 | - | 0.139 ± 0.001 | - | 0.412 ± 0.002 | 0.673 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.391 ± 0.004 | - | 0.396 ± 0.006 | - | 1.086 ± 0.003 | 0.879 ± 0.066 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.262 ± 0.002 | - | 0.268 ± 0.003 | - | 0.324 ± 0.004 | 0.571 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.020 ± 0.001 | - | 0.020 ± 0.000 | - | 0.021 ± 0.000 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | - | 0.025 ± 0.001 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.007 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 0.565 ± 0.003 | - | 0.565 ± 0.006 | - | 2.384 ± 0.008 | 3.567 ± 0.433 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.040 ± 0.001 | - | 0.040 ± 0.001 | - | 0.136 ± 0.001 | 0.161 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.013 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1024x2x2` | 0.224 ± 0.003 | - | 0.226 ± 0.002 | - | 0.134 ± 0.000 | 0.240 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1024x4x4` | 0.077 ± 0.000 | - | 0.076 ± 0.000 | - | 0.411 ± 0.002 | 0.679 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1024x8x8` | 0.202 ± 0.002 | - | 0.200 ± 0.003 | - | 1.077 ± 0.007 | 0.634 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x128x128` | 0.274 ± 0.009 | - | 0.271 ± 0.003 | - | 0.283 ± 0.005 | 0.568 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x32x32` | 0.020 ± 0.001 | - | 0.020 ± 0.001 | - | 0.023 ± 0.001 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x64x24` | 0.018 ± 0.000 | - | 0.019 ± 0.000 | - | 0.027 ± 0.001 | 0.033 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `3x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `4x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.009 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x128x128` | 0.318 ± 0.002 | - | 0.313 ± 0.003 | - | 2.100 ± 0.010 | 5.582 ± 0.391 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x32x32` | 0.024 ± 0.001 | - | 0.025 ± 0.000 | - | 0.135 ± 0.000 | 0.141 ± 0.060 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x8x8` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.013 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.148 ± 0.000 | - | 0.114 ± 0.000 | - | 0.055 ± 0.000 | 0.248 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.062 ± 0.000 | - | 0.081 ± 0.001 | - | 0.077 ± 0.000 | 0.333 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.147 ± 0.001 | - | 0.160 ± 0.006 | - | 0.221 ± 0.001 | 0.903 ± 0.076 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.064 ± 0.001 | - | 0.064 ± 0.001 | - | 0.118 ± 0.001 | 0.137 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.018 ± 0.000 | 0.018 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.140 ± 0.002 | - | 0.151 ± 0.001 | - | 0.266 ± 0.002 | 0.657 ± 0.162 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | - | 0.033 ± 0.000 | 0.082 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.015 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.146 ± 0.002 | - | 0.113 ± 0.001 | - | 0.052 ± 0.000 | 0.260 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.036 ± 0.000 | - | 0.045 ± 0.001 | - | 0.071 ± 0.001 | 0.349 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.081 ± 0.002 | - | 0.097 ± 0.005 | - | 0.198 ± 0.001 | 0.741 ± 0.195 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x128x128,rhs=1` | 0.067 ± 0.001 | - | 0.065 ± 0.001 | - | 0.117 ± 0.001 | 0.125 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x32x32,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.018 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x128x128,rhs=1` | 0.079 ± 0.001 | - | 0.102 ± 0.001 | - | 0.185 ± 0.001 | 0.482 ± 0.088 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x32x32,rhs=1` | 0.012 ± 0.000 | - | 0.015 ± 0.001 | - | 0.027 ± 0.000 | 0.079 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x8x8,rhs=1` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.014 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 0.294 ± 0.002 | - | 0.295 ± 0.002 | - | 1.280 ± 0.017 | 1.716 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 0.910 ± 0.001 | - | 0.914 ± 0.004 | - | 4.659 ± 0.005 | 1.538 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 2.707 ± 0.007 | - | 2.700 ± 0.005 | - | 14.706 ± 0.019 | 6.861 ± 3.293 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 2.674 ± 0.024 | - | 2.635 ± 0.019 | - | 3.021 ± 0.009 | 3.351 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.147 ± 0.020 | - | 0.145 ± 0.001 | - | 0.198 ± 0.003 | 0.179 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.106 ± 0.002 | - | 0.107 ± 0.001 | - | 0.172 ± 0.002 | 0.188 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.021 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.019 ± 0.000 | 0.024 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.032 ± 0.000 | - | 0.034 ± 0.000 | - | 0.049 ± 0.000 | 0.050 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | - | 0.024 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.043 ± 0.001 | - | 0.044 ± 0.000 | - | 0.064 ± 0.000 | 0.065 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 5.342 ± 0.014 | - | 5.336 ± 0.008 | - | 23.759 ± 0.030 | 14.989 ± 0.145 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.016 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.287 ± 0.002 | - | 0.288 ± 0.002 | - | 1.528 ± 0.003 | 0.401 ± 0.063 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.031 ± 0.000 | - | 0.032 ± 0.000 | - | 0.042 ± 0.000 | 0.046 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.084 ± 0.000 | - | 0.085 ± 0.000 | - | 0.120 ± 0.000 | 0.119 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1024x2x2` | 0.149 ± 0.001 | - | 0.152 ± 0.001 | - | 1.286 ± 0.004 | 1.848 ± 0.376 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1024x4x4` | 0.462 ± 0.003 | - | 0.464 ± 0.003 | - | 4.648 ± 0.005 | 1.584 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1024x8x8` | 1.362 ± 0.003 | - | 1.365 ± 0.003 | - | 14.664 ± 0.008 | 3.602 ± 1.687 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x128x128` | 2.631 ± 0.006 | - | 2.639 ± 0.032 | - | 2.729 ± 0.007 | 4.767 ± 0.108 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x32x32` | 0.144 ± 0.004 | - | 0.144 ± 0.001 | - | 0.201 ± 0.002 | 0.197 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x64x24` | 0.106 ± 0.003 | - | 0.107 ± 0.001 | - | 0.171 ± 0.002 | 0.200 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.020 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `3x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `3x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.019 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `3x8x8` | 0.032 ± 0.000 | - | 0.034 ± 0.000 | - | 0.049 ± 0.000 | 0.051 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `4x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `4x4x4` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | - | 0.024 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `4x8x8` | 0.043 ± 0.000 | - | 0.044 ± 0.000 | - | 0.064 ± 0.000 | 0.064 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x128x128` | 2.705 ± 0.018 | - | 2.700 ± 0.011 | - | 21.508 ± 0.034 | 13.661 ± 3.474 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x2x2` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.016 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x32x32` | 0.151 ± 0.001 | - | 0.150 ± 0.001 | - | 1.552 ± 0.003 | 0.304 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x4x4` | 0.030 ± 0.000 | - | 0.032 ± 0.000 | - | 0.042 ± 0.000 | 0.047 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x8x8` | 0.083 ± 0.000 | - | 0.085 ± 0.000 | - | 0.120 ± 0.000 | 0.121 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.879 ± 0.011 | - | 0.879 ± 0.003 | - | 0.901 ± 0.005 | 1.100 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 0.740 ± 0.004 | - | 0.741 ± 0.005 | - | 3.918 ± 0.004 | 1.175 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 2.267 ± 0.008 | - | 2.265 ± 0.007 | - | 12.757 ± 0.010 | 5.629 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 1.691 ± 0.015 | - | 1.694 ± 0.014 | - | 1.811 ± 0.015 | 1.961 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.116 ± 0.004 | - | 0.114 ± 0.001 | - | 0.138 ± 0.001 | 0.136 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.080 ± 0.003 | - | 0.080 ± 0.001 | - | 0.107 ± 0.001 | 0.119 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.018 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.027 ± 0.000 | - | 0.028 ± 0.000 | - | 0.040 ± 0.000 | 0.041 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.021 ± 0.000 | 0.024 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.036 ± 0.000 | - | 0.037 ± 0.000 | - | 0.052 ± 0.000 | 0.052 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 3.409 ± 0.014 | - | 3.404 ± 0.008 | - | 14.141 ± 0.047 | 5.662 ± 3.030 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.230 ± 0.002 | - | 0.230 ± 0.002 | - | 1.063 ± 0.002 | 0.351 ± 0.063 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.025 ± 0.000 | - | 0.027 ± 0.000 | - | 0.036 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.071 ± 0.009 | - | 0.072 ± 0.000 | - | 0.100 ± 0.000 | 0.098 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1024x2x2` | 0.845 ± 0.010 | - | 0.847 ± 0.011 | - | 0.908 ± 0.006 | 1.099 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1024x4x4` | 0.366 ± 0.002 | - | 0.367 ± 0.004 | - | 3.922 ± 0.003 | 1.291 ± 0.384 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1024x8x8` | 1.125 ± 0.004 | - | 1.125 ± 0.002 | - | 12.769 ± 0.017 | 2.952 ± 1.405 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x128x128` | 1.701 ± 0.008 | - | 1.707 ± 0.041 | - | 1.749 ± 0.010 | 1.992 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x32x32` | 0.114 ± 0.004 | - | 0.114 ± 0.001 | - | 0.140 ± 0.001 | 0.152 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x64x24` | 0.079 ± 0.002 | - | 0.080 ± 0.001 | - | 0.107 ± 0.001 | 0.133 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `3x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.017 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `3x8x8` | 0.027 ± 0.000 | - | 0.028 ± 0.000 | - | 0.040 ± 0.000 | 0.041 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `4x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `4x4x4` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.021 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `4x8x8` | 0.035 ± 0.000 | - | 0.037 ± 0.000 | - | 0.052 ± 0.000 | 0.052 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x128x128` | 1.739 ± 0.010 | - | 1.747 ± 0.012 | - | 13.717 ± 0.029 | 9.450 ± 1.606 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x2x2` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x32x32` | 0.119 ± 0.002 | - | 0.121 ± 0.003 | - | 1.078 ± 0.003 | 0.241 ± 0.114 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x4x4` | 0.025 ± 0.000 | - | 0.026 ± 0.000 | - | 0.036 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x8x8` | 0.070 ± 0.000 | - | 0.071 ± 0.000 | - | 0.100 ± 0.000 | 0.130 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.455 ± 0.005 | - | unsupported | - | 0.261 ± 0.003 | 0.563 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 0.458 ± 0.003 | - | unsupported | - | 1.733 ± 0.004 | 0.739 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.278 ± 0.003 | - | unsupported | - | 4.559 ± 0.002 | 2.959 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 1.020 ± 0.008 | - | unsupported | - | 0.967 ± 0.009 | 1.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.051 ± 0.000 | - | unsupported | - | 0.049 ± 0.000 | 0.057 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.037 ± 0.002 | - | unsupported | - | 0.041 ± 0.000 | 0.049 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.016 ± 0.000 | - | unsupported | - | 0.019 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.012 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.021 ± 0.000 | - | unsupported | - | 0.023 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 2.069 ± 0.004 | - | unsupported | - | 7.583 ± 0.006 | 2.992 ± 1.695 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.101 ± 0.001 | - | unsupported | - | 0.360 ± 0.002 | 0.134 ± 0.059 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | unsupported | - | 0.018 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.041 ± 0.000 | - | unsupported | - | 0.041 ± 0.000 | 0.050 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1024x2x2` | 0.454 ± 0.005 | - | unsupported | - | 0.255 ± 0.004 | 0.578 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1024x4x4` | 0.231 ± 0.004 | - | unsupported | - | 1.701 ± 0.005 | 0.802 ± 0.074 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1024x8x8` | 0.639 ± 0.002 | - | unsupported | - | 4.573 ± 0.003 | 1.556 ± 0.754 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x128x128` | 1.016 ± 0.010 | - | unsupported | - | 0.970 ± 0.014 | 1.061 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x32x32` | 0.050 ± 0.001 | - | unsupported | - | 0.049 ± 0.001 | 0.058 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x64x24` | 0.037 ± 0.001 | - | unsupported | - | 0.041 ± 0.001 | 0.049 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `3x8x8` | 0.016 ± 0.000 | - | unsupported | - | 0.018 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `4x8x8` | 0.021 ± 0.000 | - | unsupported | - | 0.023 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x128x128` | 1.045 ± 0.005 | - | unsupported | - | 7.531 ± 0.018 | 4.454 ± 0.215 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x32x32` | 0.054 ± 0.000 | - | unsupported | - | 0.362 ± 0.003 | 0.145 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x4x4` | 0.015 ± 0.000 | - | unsupported | - | 0.018 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x8x8` | 0.041 ± 0.000 | - | unsupported | - | 0.040 ± 0.000 | 0.050 ± 0.000 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.330 ± 0.002 | - | unsupported | - | 0.253 ± 0.004 | 0.866 ± 0.111 | 1.407 ± 0.378 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.089 ± 0.000 | - | unsupported | - | 0.030 ± 0.003 | 0.113 ± 0.025 | 0.080 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.152 ± 0.001 | - | unsupported | - | 0.039 ± 0.001 | 0.151 ± 0.026 | 0.147 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.132 ± 0.007 | - | unsupported | - | 0.072 ± 0.001 | 0.585 ± 0.110 | 0.504 ± 0.048 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x16x16,rhs=1` | 0.197 ± 0.003 | - | unsupported | - | 0.128 ± 0.002 | 0.590 ± 0.061 | 1.411 ± 0.398 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.090 ± 0.000 | - | unsupported | - | 0.025 ± 0.002 | 0.096 ± 0.024 | 0.078 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.154 ± 0.000 | - | unsupported | - | 0.035 ± 0.001 | 0.157 ± 0.004 | 0.148 ± 0.006 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.083 ± 0.001 | - | unsupported | - | 0.052 ± 0.001 | 0.380 ± 0.038 | 0.520 ± 0.120 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.171 ± 0.001 | - | unsupported | - | 0.350 ± 0.019 | 0.607 ± 0.017 | 0.323 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.043 ± 0.000 | - | unsupported | - | 0.031 ± 0.000 | 0.164 ± 0.026 | 0.050 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.053 ± 0.000 | - | unsupported | - | 0.040 ± 0.000 | 0.199 ± 0.025 | 0.081 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.066 ± 0.000 | - | unsupported | - | 0.150 ± 0.000 | 0.323 ± 0.028 | 0.150 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x16x16,rhs=1` | 0.117 ± 0.000 | - | unsupported | - | 0.335 ± 0.003 | 0.642 ± 0.016 | 0.321 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.043 ± 0.000 | - | unsupported | - | 0.031 ± 0.000 | 0.172 ± 0.022 | 0.050 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.053 ± 0.000 | - | unsupported | - | 0.040 ± 0.000 | 0.203 ± 0.024 | 0.081 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.052 ± 0.000 | - | unsupported | - | 0.150 ± 0.000 | 0.342 ± 0.007 | 0.150 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.073 ± 0.000 | - | 0.074 ± 0.000 | - | 0.173 ± 0.001 | 0.280 ± 0.042 | 0.192 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.032 ± 0.000 | - | 0.033 ± 0.000 | - | 0.056 ± 0.001 | 0.073 ± 0.001 | 0.038 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.038 ± 0.000 | - | 0.039 ± 0.000 | - | 0.069 ± 0.001 | 0.093 ± 0.001 | 0.055 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.031 ± 0.000 | - | 0.033 ± 0.000 | - | 0.102 ± 0.001 | 0.159 ± 0.018 | 0.097 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x16x16,rhs=1` | 0.040 ± 0.000 | - | 0.042 ± 0.000 | - | 0.178 ± 0.002 | 0.366 ± 0.033 | 0.191 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.032 ± 0.000 | - | 0.033 ± 0.000 | - | 0.055 ± 0.001 | 0.077 ± 0.000 | 0.038 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.038 ± 0.000 | - | 0.039 ± 0.000 | - | 0.069 ± 0.001 | 0.096 ± 0.001 | 0.055 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.101 ± 0.001 | 0.194 ± 0.056 | 0.096 ± 0.001 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 7.435 ± 0.124 | - | 6.982 ± 0.069 | - | 18.386 ± 0.055 | 18.516 ± 0.139 | 21.822 ± 2.467 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 8 | `1536x1536` | 5.037 ± 0.127 | - | 4.918 ± 0.053 | - | 9.233 ± 0.044 | 20.643 ± 4.096 | 19.442 ± 4.278 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 6.256 ± 0.065 | - | 3.692 ± 0.019 | - | 5.903 ± 0.020 | 6.235 ± 0.059 | 5.735 ± 0.331 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 8 | `1024x1024` | 5.125 ± 0.069 | - | 2.600 ± 0.015 | - | 3.509 ± 0.021 | 8.079 ± 2.128 | 3.437 ± 0.369 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 5.752 ± 0.025 | - | 5.780 ± 0.016 | - | 6.302 ± 0.011 | 6.416 ± 0.019 | 6.258 ± 0.006 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 8 | `160x160` | 5.804 ± 0.019 | - | 5.817 ± 0.012 | - | 6.301 ± 0.050 | 6.465 ± 0.037 | 6.325 ± 0.016 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 7.655 ± 0.011 | - | 7.664 ± 0.005 | - | 7.176 ± 0.009 | 8.113 ± 0.013 | 7.911 ± 0.012 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 8 | `192x192` | 7.779 ± 0.007 | - | 7.827 ± 0.017 | - | 7.105 ± 0.017 | 8.460 ± 0.263 | 7.995 ± 0.015 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 7.625 ± 0.015 | - | 7.448 ± 0.012 | - | 8.918 ± 0.009 | 22.264 ± 0.620 | 7.993 ± 0.020 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 8 | `512x512` | 7.207 ± 0.019 | - | 7.122 ± 0.008 | - | 7.631 ± 0.024 | 22.429 ± 0.293 | 7.991 ± 0.415 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.145 ± 0.001 | 0.149 ± 0.001 | unsupported | - | 0.279 ± 0.009 | 0.683 ± 0.048 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 1.493 ± 0.003 | 1.500 ± 0.002 | unsupported | - | 3.127 ± 0.020 | 4.620 ± 0.028 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 8 | `256x128` | 0.143 ± 0.003 | 0.146 ± 0.001 | unsupported | - | 0.282 ± 0.016 | 1.123 ± 0.196 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 8 | `768x384` | 1.251 ± 0.003 | 1.250 ± 0.003 | unsupported | - | 1.800 ± 0.008 | 7.782 ± 1.054 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 5.713 ± 0.049 | - | 5.780 ± 0.030 | - | 10.922 ± 0.016 | 8.894 ± 0.038 | 7.134 ± 0.070 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 8 | `768x768` | 3.764 ± 0.064 | - | 3.914 ± 0.017 | - | 5.923 ± 0.023 | 6.616 ± 0.194 | 4.737 ± 0.304 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 3.703 ± 0.016 | 3.687 ± 0.026 | - | 3.421 ± 0.008 | 31.113 ± 0.299 | 3.156 ± 0.027 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 8 | `768x384,rhs=16` | - | 2.979 ± 0.020 | 3.028 ± 0.025 | - | 2.031 ± 0.022 | 31.153 ± 7.919 | 3.081 ± 0.035 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 6.152 ± 0.045 | - | 6.236 ± 0.056 | - | 9.455 ± 0.035 | 10.933 ± 0.086 | 13.647 ± 5.515 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 8 | `1024x1024` | 5.122 ± 0.052 | - | 5.122 ± 0.081 | - | 5.890 ± 0.804 | 9.975 ± 0.250 | 14.081 ± 7.423 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.203 ± 0.009 | - | 0.165 ± 0.010 | - | 0.846 ± 0.014 | 5.639 ± 0.924 | 2.910 ± 0.004 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 8 | `2048x2048` | 0.099 ± 0.009 | - | 0.098 ± 0.005 | - | 0.858 ± 0.021 | 1.704 ± 0.394 | 2.905 ± 0.004 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 8.849 ± 0.104 | - | 8.911 ± 0.031 | - | 11.313 ± 0.035 | 11.974 ± 0.268 | 12.482 ± 0.404 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 8 | `512x256` | 8.749 ± 0.103 | - | 8.810 ± 0.036 | - | 9.805 ± 0.031 | 14.150 ± 4.317 | 12.203 ± 0.830 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 8.907 ± 0.084 | - | 8.902 ± 0.024 | - | 11.460 ± 0.091 | 12.310 ± 0.357 | 12.465 ± 0.276 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 8 | `512x256` | 8.859 ± 0.086 | - | 8.823 ± 0.031 | - | 9.776 ± 0.104 | 14.089 ± 3.931 | 12.167 ± 0.417 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.503 ± 0.021 | 0.497 ± 0.003 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 5.363 ± 0.227 | 5.295 ± 0.011 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 8 | `256x128` | 0.517 ± 0.004 | 0.516 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 8 | `768x384` | 4.094 ± 0.106 | 4.028 ± 0.022 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.504 ± 0.020 | 0.492 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 5.351 ± 0.051 | 5.246 ± 0.009 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 8 | `256x128` | 0.516 ± 0.005 | 0.511 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 8 | `768x384` | 4.102 ± 0.021 | 4.055 ± 0.023 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 6.156 ± 0.038 | - | 3.694 ± 0.006 | - | 5.910 ± 0.006 | 6.260 ± 0.044 | 5.755 ± 0.394 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 8 | `1024x1024` | 5.104 ± 0.064 | - | 2.600 ± 0.017 | - | 3.502 ± 0.007 | 5.319 ± 0.156 | 3.709 ± 0.711 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 12.076 ± 0.066 | 12.039 ± 0.056 | - | 22.455 ± 0.029 | 31.239 ± 0.172 | 31.441 ± 0.648 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 8 | `768x384` | - | 9.552 ± 0.051 | 9.513 ± 0.132 | - | 19.563 ± 0.062 | 31.238 ± 18.803 | 29.906 ± 1.289 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 7.434 ± 0.027 | - | 7.323 ± 0.029 | - | 10.053 ± 0.031 | 45.255 ± 3.988 | 8.951 ± 0.219 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 8 | `4096x4096,rhs=64` | 6.814 ± 0.073 | - | 6.988 ± 0.070 | - | 7.418 ± 0.054 | 49.298 ± 10.844 | 8.397 ± 0.040 | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.020 ± 0.000 | 0.021 ± 0.000 | 0.021 ± 0.000 | 1 | 0.026 ± 0.000 | 0.030 ± 0.001 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.247 ± 0.004 | 0.251 ± 0.002 | 0.252 ± 0.002 | 1 | 0.507 ± 0.028 | 0.275 ± 0.047 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 8 | `1024x64` | 0.014 ± 0.000 | 0.014 ± 0.001 | 0.014 ± 0.000 | 1 | 0.024 ± 0.002 | 0.030 ± 0.001 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 8 | `4096x256` | 0.129 ± 0.001 | 0.129 ± 0.003 | 0.130 ± 0.002 | 1 | 0.268 ± 0.010 | 0.323 ± 0.191 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.011 ± 0.000 | 0.011 ± 0.000 | 0.012 ± 0.000 | 1 | 0.011 ± 0.000 | 0.058 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.117 ± 0.001 | 0.122 ± 0.002 | 0.124 ± 0.002 | 1 | 0.209 ± 0.025 | 0.505 ± 0.021 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 8 | `1024x64` | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.000 | 1 | 0.032 ± 0.004 | 0.057 ± 0.006 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 8 | `4096x256` | 0.062 ± 0.002 | 0.065 ± 0.001 | 0.065 ± 0.002 | 1 | 0.139 ± 0.020 | 0.313 ± 0.009 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.030 ± 0.000 | 0.030 ± 0.000 | 0.031 ± 0.000 | 1 | 0.029 ± 0.000 | 0.061 ± 0.005 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 0.415 ± 0.002 | 0.421 ± 0.002 | 0.421 ± 0.003 | 1 | 0.561 ± 0.030 | 0.349 ± 0.023 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 8 | `1024x64` | 0.017 ± 0.000 | 0.017 ± 0.000 | 0.018 ± 0.000 | 1 | 0.016 ± 0.000 | 0.060 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 8 | `4096x256` | 0.210 ± 0.001 | 0.213 ± 0.001 | 0.212 ± 0.001 | 1 | 0.304 ± 0.024 | 0.344 ± 0.017 | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 4 | `1024x64` | 0.050 ± 0.000 (superseded) | 0.063 ± 0.001 (superseded) | unsupported | - | 0.037 ± 0.001 (superseded) | 0.084 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 4 | `4096x256` | 0.213 ± 0.006 (superseded) | 0.230 ± 0.005 (superseded) | unsupported | - | 0.224 ± 0.004 (superseded) | 0.404 ± 0.016 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 8 | `1024x64` | 0.051 ± 0.001 (superseded) | 0.063 ± 0.000 (superseded) | unsupported | - | 0.023 ± 0.001 (superseded) | 0.083 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 8 | `4096x256` | 0.199 ± 0.005 (superseded) | 0.212 ± 0.004 (superseded) | unsupported | - | 0.192 ± 0.010 (superseded) | 0.550 ± 0.141 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.013 ± 0.000 | 0.013 ± 0.000 | 0.055 ± 0.001 | 11 | 0.026 ± 0.000 | 0.085 ± 0.004 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.104 ± 0.001 | 0.111 ± 0.001 | 0.339 ± 0.006 | 11 | 0.236 ± 0.010 | 0.432 ± 0.034 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.013 ± 0.000 | 0.013 ± 0.000 | 0.049 ± 0.000 | 11 | 0.015 ± 0.000 | 0.084 ± 0.005 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.056 ± 0.002 | 0.056 ± 0.002 | 0.192 ± 0.010 | 11 | 0.205 ± 0.016 | 0.418 ± 0.041 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.021 ± 0.000 | 0.014 ± 0.000 | 0.053 ± 0.000 | 11 | 0.070 ± 0.001 | 0.068 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.153 ± 0.003 | 0.160 ± 0.003 | 0.218 ± 0.011 | 11 | 0.875 ± 0.011 | 0.359 ± 0.023 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.021 ± 0.000 | 0.014 ± 0.000 | 0.053 ± 0.001 | 11 | 0.060 ± 0.000 | 0.066 ± 0.005 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.101 ± 0.002 | 0.104 ± 0.002 | 0.210 ± 0.010 | 11 | 0.798 ± 0.024 | 0.374 ± 0.041 | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 4 | `1024x64` | 0.060 ± 0.002 (superseded) | 0.070 ± 0.001 (superseded) | unsupported | - | 0.021 ± 0.000 (superseded) | 0.151 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 4 | `4096x256` | 0.256 ± 0.005 (superseded) | 0.278 ± 0.001 (superseded) | unsupported | - | 0.139 ± 0.003 (superseded) | 0.675 ± 0.019 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 8 | `1024x64` | 0.060 ± 0.001 (superseded) | 0.069 ± 0.001 (superseded) | unsupported | - | 0.018 ± 0.001 (superseded) | 0.147 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 8 | `4096x256` | 0.238 ± 0.008 (superseded) | 0.242 ± 0.010 (superseded) | unsupported | - | 0.155 ± 0.021 (superseded) | 0.855 ± 0.037 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.027 ± 0.000 | 0.027 ± 0.000 | 0.070 ± 0.000 | 10 | 0.011 ± 0.000 | 0.150 ± 0.006 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.256 ± 0.002 | 0.257 ± 0.001 | 0.413 ± 0.010 | 10 | 0.140 ± 0.002 | 0.711 ± 0.045 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.019 ± 0.000 | 0.020 ± 0.000 | 0.066 ± 0.003 | 10 | 0.007 ± 0.000 | 0.146 ± 0.006 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.136 ± 0.002 | 0.135 ± 0.001 | 0.237 ± 0.013 | 10 | 0.162 ± 0.009 | 0.693 ± 0.030 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.026 ± 0.000 | 0.026 ± 0.000 | 0.061 ± 0.000 | 10 | 0.019 ± 0.000 | 0.084 ± 0.006 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.260 ± 0.001 | 0.261 ± 0.004 | 0.267 ± 0.004 | 10 | 0.203 ± 0.004 | 0.453 ± 0.031 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.023 ± 0.001 | 0.019 ± 0.000 | 0.060 ± 0.001 | 10 | 0.019 ± 0.001 | 0.083 ± 0.006 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.156 ± 0.001 | 0.150 ± 0.003 | 0.240 ± 0.007 | 10 | 0.362 ± 0.004 | 0.459 ± 0.021 | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 4 | `1024x64` | 0.074 ± 0.001 (superseded) | 0.086 ± 0.001 (superseded) | unsupported | - | unsupported | 0.166 ± 0.004 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 4 | `4096x256` | 0.353 ± 0.005 (superseded) | 0.371 ± 0.012 (superseded) | unsupported | - | unsupported | 0.849 ± 0.033 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 8 | `1024x64` | 0.074 ± 0.001 (superseded) | 0.087 ± 0.001 (superseded) | unsupported | - | unsupported | 0.168 ± 0.062 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 8 | `4096x256` | 0.329 ± 0.010 (superseded) | 0.340 ± 0.011 (superseded) | unsupported | - | unsupported | 0.888 ± 0.228 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.045 ± 0.001 | 0.045 ± 0.001 | 0.089 ± 0.001 | 13 | unsupported | 0.170 ± 0.008 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.592 ± 0.001 | 0.592 ± 0.001 | 0.637 ± 0.011 | 13 | unsupported | 0.896 ± 0.088 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.028 ± 0.000 | 0.028 ± 0.000 | 0.083 ± 0.000 | 13 | unsupported | 0.165 ± 0.009 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.303 ± 0.005 | 0.303 ± 0.005 | 0.380 ± 0.013 | 13 | unsupported | 0.877 ± 0.015 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.048 ± 0.001 | 0.046 ± 0.001 | 0.088 ± 0.001 | 13 | unsupported | 0.101 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.552 ± 0.006 | 0.544 ± 0.013 | 0.431 ± 0.004 | 13 | unsupported | 0.642 ± 0.043 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.033 ± 0.000 | 0.033 ± 0.000 | 0.088 ± 0.000 | 13 | unsupported | 0.104 ± 0.004 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.320 ± 0.005 | 0.315 ± 0.006 | 0.408 ± 0.006 | 13 | unsupported | 0.636 ± 0.051 | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 4 | `1024x64` | 0.010 ± 0.000 (superseded) | 0.012 ± 0.001 (superseded) | unsupported | - | 0.007 ± 0.000 (superseded) | 0.022 ± 0.000 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 4 | `4096x256` | 0.033 ± 0.001 (superseded) | 0.033 ± 0.000 (superseded) | unsupported | - | 0.019 ± 0.000 (superseded) | 0.076 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 8 | `1024x64` | 0.010 ± 0.000 (superseded) | 0.012 ± 0.000 (superseded) | unsupported | - | 0.006 ± 0.000 (superseded) | 0.022 ± 0.000 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 8 | `4096x256` | 0.023 ± 0.001 (superseded) | 0.026 ± 0.000 (superseded) | unsupported | - | 0.012 ± 0.000 (superseded) | 0.078 ± 0.002 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.000 | 3 | 0.006 ± 0.000 | 0.022 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.027 ± 0.001 | 0.024 ± 0.003 | 0.028 ± 0.000 | 3 | 0.019 ± 0.002 | 0.082 ± 0.008 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.000 | 3 | 0.006 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.017 ± 0.000 | 0.018 ± 0.000 | 0.018 ± 0.000 | 3 | 0.012 ± 0.000 | 0.080 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.000 | 3 | 0.008 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.030 ± 0.000 | 0.035 ± 0.000 | 0.031 ± 0.002 | 3 | 0.092 ± 0.001 | 0.055 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.000 | 3 | 0.007 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.024 ± 0.001 | 0.026 ± 0.000 | 0.025 ± 0.001 | 3 | 0.038 ± 0.001 | 0.054 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 4 | `1024x64` | 0.026 ± 0.000 (superseded) | 0.033 ± 0.000 (superseded) | unsupported | - | 0.040 ± 0.002 (superseded) | 0.072 ± 0.003 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 4 | `4096x256` | 0.111 ± 0.003 (superseded) | 0.121 ± 0.003 (superseded) | unsupported | - | 0.105 ± 0.001 (superseded) | 0.384 ± 0.027 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 8 | `1024x64` | 0.026 ± 0.001 (superseded) | 0.033 ± 0.000 (superseded) | unsupported | - | 0.040 ± 0.002 (superseded) | 0.075 ± 0.006 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 8 | `4096x256` | 0.103 ± 0.003 (superseded) | 0.110 ± 0.002 (superseded) | unsupported | - | 0.146 ± 0.010 (superseded) | 0.494 ± 0.048 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.009 ± 0.001 | 0.030 ± 0.000 | 7 | 0.025 ± 0.000 | 0.073 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.065 ± 0.002 | 0.063 ± 0.002 | 0.188 ± 0.005 | 7 | 0.106 ± 0.003 | 0.391 ± 0.027 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.027 ± 0.000 | 7 | 0.025 ± 0.000 | 0.076 ± 0.005 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.037 ± 0.002 | 0.037 ± 0.002 | 0.101 ± 0.004 | 7 | 0.160 ± 0.011 | 0.392 ± 0.022 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.027 ± 0.000 | 7 | 0.065 ± 0.001 | 0.066 ± 0.005 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.104 ± 0.003 | 0.111 ± 0.002 | 0.110 ± 0.006 | 7 | 0.877 ± 0.023 | 0.368 ± 0.028 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.027 ± 0.000 | 7 | 0.111 ± 0.027 | 0.069 ± 0.006 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.071 ± 0.002 | 0.072 ± 0.002 | 0.110 ± 0.002 | 7 | 1.094 ± 0.014 | 0.371 ± 0.025 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.000 | 1 | 0.011 ± 0.000 | 0.068 ± 0.010 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.084 ± 0.002 | 0.087 ± 0.002 | 0.089 ± 0.002 | 1 | 0.212 ± 0.024 | 0.302 ± 0.026 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 8 | `1024x64` | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.000 | 1 | 0.028 ± 0.002 | 0.068 ± 0.003 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 8 | `4096x256` | 0.045 ± 0.002 | 0.047 ± 0.002 | 0.048 ± 0.002 | 1 | 0.134 ± 0.027 | 0.355 ± 0.017 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.000 | 1 | 0.012 ± 0.000 | 0.066 ± 0.004 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.087 ± 0.002 | 0.091 ± 0.002 | 0.093 ± 0.002 | 1 | 0.213 ± 0.029 | 0.323 ± 0.024 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 8 | `1024x64` | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.000 | 1 | 0.029 ± 0.003 | 0.077 ± 0.025 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 8 | `4096x256` | 0.047 ± 0.001 | 0.049 ± 0.002 | 0.049 ± 0.002 | 1 | 0.144 ± 0.009 | 0.366 ± 0.039 | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 4 | `1024x64` | 0.059 ± 0.000 (superseded) | 0.070 ± 0.001 (superseded) | unsupported | - | 0.025 ± 0.001 (superseded) | 0.145 ± 0.003 (superseded) | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 4 | `4096x256` | 0.256 ± 0.003 (superseded) | 0.276 ± 0.004 (superseded) | unsupported | - | 0.171 ± 0.003 (superseded) | 0.666 ± 0.025 (superseded) | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 8 | `1024x64` | 0.059 ± 0.000 (superseded) | 0.071 ± 0.000 (superseded) | unsupported | - | 0.017 ± 0.000 (superseded) | 0.144 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 8 | `4096x256` | 0.239 ± 0.015 (superseded) | 0.247 ± 0.011 (superseded) | unsupported | - | 0.089 ± 0.002 (superseded) | 0.860 ± 0.027 (superseded) | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.069 ± 0.000 | 9 | 0.014 ± 0.000 | 0.146 ± 0.006 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.121 ± 0.001 | 0.119 ± 0.001 | 0.445 ± 0.009 | 9 | 0.167 ± 0.003 | 0.683 ± 0.044 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.061 ± 0.000 | 9 | 0.008 ± 0.000 | 0.145 ± 0.004 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.066 ± 0.003 | 0.068 ± 0.003 | 0.254 ± 0.009 | 9 | 0.088 ± 0.002 | 0.690 ± 0.033 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.020 ± 0.000 | 0.017 ± 0.000 | 0.060 ± 0.000 | 9 | 0.027 ± 0.000 | 0.081 ± 0.003 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.177 ± 0.004 | 0.169 ± 0.001 | 0.265 ± 0.004 | 9 | 0.605 ± 0.003 | 0.457 ± 0.044 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.018 ± 0.000 | 0.018 ± 0.000 | 0.060 ± 0.000 | 9 | 0.016 ± 0.000 | 0.090 ± 0.010 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.115 ± 0.002 | 0.110 ± 0.003 | 0.253 ± 0.007 | 9 | 0.380 ± 0.009 | 0.444 ± 0.020 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.026 ± 0.000 | 0.027 ± 0.000 | 0.027 ± 0.000 | 1 | 0.050 ± 0.000 | 0.142 ± 0.006 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 0.364 ± 0.003 | 0.370 ± 0.002 | 0.370 ± 0.005 | 1 | 0.517 ± 0.021 | 0.923 ± 0.046 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 8 | `1024x64` | 0.015 ± 0.000 | 0.016 ± 0.001 | 0.016 ± 0.000 | 1 | 0.066 ± 0.002 | 0.126 ± 0.005 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 8 | `4096x256` | 0.184 ± 0.001 | 0.188 ± 0.001 | 0.188 ± 0.002 | 1 | 0.279 ± 0.016 | 0.977 ± 0.028 | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 4 | `1024x64` | 0.240 ± 0.003 (superseded) | 0.565 ± 0.010 (superseded) | unsupported | - | 0.116 ± 0.002 (superseded) | 0.041 ± 0.002 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 4 | `4096x256` | 3.178 ± 0.027 (superseded) | 8.718 ± 0.122 (superseded) | unsupported | - | 1.089 ± 0.017 (superseded) | 0.311 ± 0.021 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 8 | `1024x64` | 0.244 ± 0.003 (superseded) | 0.561 ± 0.003 (superseded) | unsupported | - | 0.116 ± 0.002 (superseded) | 0.055 ± 0.007 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 8 | `4096x256` | 2.475 ± 0.017 (superseded) | 8.023 ± 0.031 (superseded) | unsupported | - | 0.637 ± 0.016 (superseded) | 0.320 ± 0.036 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.248 ± 0.002 | 0.250 ± 0.001 | 0.243 ± 0.002 | 43 | 0.117 ± 0.002 | 0.041 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 3.183 ± 0.026 | 3.559 ± 0.033 | 3.542 ± 0.019 | 49 | 1.242 ± 0.050 | 0.315 ± 0.016 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.240 ± 0.003 | 0.255 ± 0.001 | 0.249 ± 0.003 | 43 | 0.099 ± 0.002 | 0.047 ± 0.008 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 2.351 ± 0.020 | 2.419 ± 0.026 | 2.427 ± 0.015 | 49 | 0.660 ± 0.026 | 0.326 ± 0.040 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.236 ± 0.000 | 0.250 ± 0.002 | 0.242 ± 0.001 | 43 | 0.175 ± 0.001 | 0.054 ± 0.003 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 3.254 ± 0.031 | 3.499 ± 0.158 | 3.517 ± 0.021 | 49 | 1.609 ± 0.009 | 0.492 ± 0.016 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.243 ± 0.001 | 0.256 ± 0.002 | 0.251 ± 0.000 | 43 | 0.181 ± 0.000 | 0.058 ± 0.005 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 2.467 ± 0.019 | 2.599 ± 0.029 | 2.615 ± 0.019 | 49 | 0.762 ± 0.005 | 0.548 ± 0.052 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 13.376 ± 0.057 | - | unsupported | - | 13.194 ± 0.020 | - | 21.647 ± 0.037 | 22.049 ± 0.618 |
| cpu/output_reuse | `add_into` | - | f64 | 8 | `33554432` | 13.479 ± 0.018 | - | unsupported | - | 13.171 ± 0.009 | - | 21.759 ± 0.035 | 11.832 ± 0.201 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 9.199 ± 0.006 | - | unsupported | - | 8.797 ± 0.056 | - | 14.387 ± 0.207 | 8.749 ± 0.131 |
| cpu/output_reuse | `conj_into` | - | c64 | 8 | `16777216` | 9.278 ± 0.005 | - | unsupported | - | 8.832 ± 0.012 | - | 14.270 ± 0.028 | 4.723 ± 0.981 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 8.972 ± 0.160 | - | unsupported | - | 8.903 ± 0.067 | - | 11.135 ± 0.064 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 8 | `33554432` | 9.079 ± 0.033 | - | unsupported | - | 8.844 ± 0.034 | - | 11.030 ± 0.024 | - |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 13.275 ± 0.021 | - | unsupported | - | 13.136 ± 0.020 | - | 22.084 ± 0.018 | 22.347 ± 0.045 |
| cpu/output_reuse | `div_into` | - | f64 | 8 | `33554432` | 13.320 ± 0.013 | - | unsupported | - | 13.108 ± 0.011 | - | 22.077 ± 0.033 | 11.786 ± 0.326 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 6.160 ± 0.014 | - | unsupported | - | 17.335 ± 0.130 | - | 7.271 ± 0.008 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 8 | `1024x1024` | 3.154 ± 0.008 | - | unsupported | - | 10.856 ± 0.035 | - | 4.294 ± 0.018 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 6.183 ± 0.008 | - | unsupported | - | 17.320 ± 0.031 | - | 7.237 ± 0.009 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 8 | `1024x1024` | 3.172 ± 0.014 | - | unsupported | - | 10.811 ± 0.018 | - | 4.117 ± 0.012 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 13.290 ± 0.013 | - | unsupported | - | 13.147 ± 0.017 | - | 21.689 ± 0.061 | 22.175 ± 0.065 |
| cpu/output_reuse | `mul_into` | - | f64 | 8 | `33554432` | 13.389 ± 0.019 | - | unsupported | - | 13.113 ± 0.010 | - | 21.650 ± 0.032 | 11.841 ± 0.028 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 8.920 ± 0.132 | - | unsupported | - | 8.808 ± 0.070 | - | 14.302 ± 0.049 | 16.466 ± 0.098 |
| cpu/output_reuse | `neg_into` | - | f64 | 8 | `33554432` | 9.088 ± 0.022 | - | unsupported | - | 8.854 ± 0.020 | - | 14.392 ± 0.032 | 8.849 ± 0.087 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.245 ± 0.001 | unsupported | unsupported | - | 0.310 ± 0.003 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 2.142 ± 0.003 | unsupported | unsupported | - | 3.528 ± 0.003 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 8 | `256x256,rhs=16` | 0.230 ± 0.001 | unsupported | unsupported | - | 0.298 ± 0.001 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 8 | `768x768,rhs=16` | 1.674 ± 0.001 | unsupported | unsupported | - | 2.223 ± 0.004 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 13.317 ± 0.020 | - | unsupported | - | 13.193 ± 0.017 | - | 21.646 ± 0.019 | 22.160 ± 0.061 |
| cpu/output_reuse | `sub_into` | - | f64 | 8 | `33554432` | 13.473 ± 0.024 | - | unsupported | - | 13.170 ± 0.009 | - | 21.757 ± 0.020 | 11.833 ± 0.061 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 19.346 ± 0.256 | - | 0.001 ± 0.000 | - | 14.350 ± 0.138 | 15.234 ± 0.345 | 63.858 ± 0.396 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 8 | `8192x1 -> 8192x4096` | 10.554 ± 0.128 | - | 0.001 ± 0.000 | - | 9.226 ± 0.261 | 15.110 ± 0.286 | 63.515 ± 0.434 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 10.897 ± 0.172 | - | 10.788 ± 0.381 | - | 10.815 ± 0.213 | 12.201 ± 0.270 | 32.978 ± 0.622 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 8 | `33554432` | 8.527 ± 0.214 | - | 8.356 ± 0.221 | - | 8.518 ± 0.110 | 12.269 ± 0.214 | 33.247 ± 2.134 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 29.286 ± 0.723 | - | 29.195 ± 0.507 | - | 28.457 ± 0.130 | 32.030 ± 0.531 | 127.903 ± 0.399 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 8 | `8192 -> 8192x8192` | 17.046 ± 1.001 | - | 17.143 ± 0.635 | - | 17.319 ± 0.298 | 30.411 ± 0.420 | 128.252 ± 0.162 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 9.063 ± 0.333 | - | 9.017 ± 0.401 | - | 12.110 ± 0.326 | 11.136 ± 0.459 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 8 | `8388608x2x2 -> 8388608x2` | 6.200 ± 0.312 | - | 6.193 ± 0.182 | - | 8.957 ± 0.203 | 11.155 ± 0.293 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 18.233 ± 0.288 | - | 0.001 ± 0.000 | - | 17.107 ± 0.191 | 21.918 ± 0.347 | 84.477 ± 2.644 | - |
| cpu/structural_shape | `reshape` | - | f64 | 8 | `33554432 -> 8192x4096` | 11.928 ± 0.378 | - | 0.001 ± 0.000 | - | 12.313 ± 0.141 | 14.260 ± 0.601 | 77.971 ± 0.393 | - |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 16.967 ± 0.412 | - | 0.001 ± 0.000 | - | 40.925 ± 0.252 | 20.061 ± 2.277 | 156.443 ± 0.168 | 37.821 ± 0.834 |
| cpu/structural_shape | `transpose` | - | f64 | 8 | `4096x4096` | 9.282 ± 0.277 | - | 0.001 ± 0.000 | - | 41.135 ± 0.337 | 20.348 ± 1.698 | 160.069 ± 0.614 | 27.482 ± 2.885 |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 9.074 ± 0.656 | - | 8.682 ± 0.446 | - | 11.700 ± 0.174 | 10.071 ± 0.613 | 40.812 ± 0.571 | - |
| cpu/structural_shape | `tril` | - | f64 | 8 | `4096x4096` | 5.746 ± 0.244 | - | 4.973 ± 0.834 | - | 6.969 ± 0.168 | 9.740 ± 0.158 | 40.833 ± 0.771 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 9.133 ± 0.221 | - | 9.146 ± 0.304 | - | 10.119 ± 0.229 | 9.496 ± 0.124 | 46.138 ± 4.496 | - |
| cpu/structural_shape | `triu` | - | f64 | 8 | `4096x4096` | 4.741 ± 0.206 | - | 5.782 ± 0.351 | - | 6.530 ± 0.186 | 9.631 ± 0.208 | 42.136 ± 2.489 | - |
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
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 2.395039 | 149689.94 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 0.938830 | 58676.88 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 0.948700 | 59293.75 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 16 | 2.455115 | 153444.69 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 8 | tenferro-rs direct API (ms) | 16 | 0.565232 | 35327.00 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 16 | 0.564213 | 35263.31 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 2.131337 | 133208.56 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 0.868722 | 54295.12 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 0.870582 | 54411.38 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 16 | 2.137775 | 133610.94 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 8 | tenferro-rs direct API (ms) | 16 | 0.573852 | 35865.75 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 16 | 0.565253 | 35328.31 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 2.714314 | 169644.62 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 2.704303 | 169018.94 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 8 | tenferro-rs direct API (ms) | 16 | 1.388317 | 86769.81 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 8 | tenferro-rs eager mode (ms) | 16 | 1.372618 | 85788.62 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 6.208102 | 388006.38 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 6.303289 | 393955.56 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 8 | tenferro-rs direct API (ms) | 16 | 3.825254 | 239078.38 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 8 | tenferro-rs eager mode (ms) | 16 | 3.807544 | 237971.50 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 10.923957 | 682747.31 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 4.470157 | 279384.81 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 2.318758 | 144922.38 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 2.380207 | 148762.94 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 73.916142 | 4619758.88 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 50.026243 | 3126640.19 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 23.889700 | 1493106.25 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 24.001898 | 1500118.62 |
| householder_qr | f64 | `256x128` | 8 | JAX Python (XLA CPU) (ms) | 16 | 17.969738 | 1123108.62 |
| householder_qr | f64 | `256x128` | 8 | PyTorch Python (ms) | 16 | 4.512291 | 282018.19 |
| householder_qr | f64 | `256x128` | 8 | tenferro-rs direct API (ms) | 16 | 2.287430 | 142964.38 |
| householder_qr | f64 | `256x128` | 8 | tenferro-rs eager mode (ms) | 16 | 2.332598 | 145787.38 |
| householder_qr | f64 | `768x384` | 8 | JAX Python (XLA CPU) (ms) | 16 | 124.506756 | 7781672.25 |
| householder_qr | f64 | `768x384` | 8 | PyTorch Python (ms) | 16 | 28.805854 | 1800365.88 |
| householder_qr | f64 | `768x384` | 8 | tenferro-rs direct API (ms) | 16 | 20.008885 | 1250555.31 |
| householder_qr | f64 | `768x384` | 8 | tenferro-rs eager mode (ms) | 16 | 19.998165 | 1249885.31 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 8.047592 | 502974.50 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 7.956653 | 497290.81 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 85.806056 | 5362878.50 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 84.720450 | 5295028.12 |
| rank_revealing_qr | f64 | `256x128` | 8 | tenferro-rs direct API (ms) | 16 | 8.275646 | 517227.88 |
| rank_revealing_qr | f64 | `256x128` | 8 | tenferro-rs eager mode (ms) | 16 | 8.249237 | 515577.31 |
| rank_revealing_qr | f64 | `768x384` | 8 | tenferro-rs direct API (ms) | 16 | 65.506898 | 4094181.13 |
| rank_revealing_qr | f64 | `768x384` | 8 | tenferro-rs eager mode (ms) | 16 | 64.444250 | 4027765.62 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 8.056182 | 503511.38 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 7.868015 | 491750.94 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 85.615740 | 5350983.75 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 83.938457 | 5246153.56 |
| rank_revealing_qr_deficient | f64 | `256x128` | 8 | tenferro-rs direct API (ms) | 16 | 8.249056 | 515566.00 |
| rank_revealing_qr_deficient | f64 | `256x128` | 8 | tenferro-rs eager mode (ms) | 16 | 8.177089 | 511068.06 |
| rank_revealing_qr_deficient | f64 | `768x384` | 8 | tenferro-rs direct API (ms) | 16 | 65.624524 | 4101532.75 |
| rank_revealing_qr_deficient | f64 | `768x384` | 8 | tenferro-rs eager mode (ms) | 16 | 64.876567 | 4054785.44 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.920002 | 30000.03 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.633888 | 25529.50 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.307021 | 20422.20 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.319351 | 20614.86 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.366389 | 21349.83 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.199164 | 274895.50 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.054091 | 506761.37 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.972816 | 246602.00 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.010846 | 251355.75 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.014756 | 251844.50 |
| erf | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 1.910791 | 29856.11 |
| erf | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.504964 | 23515.06 |
| erf | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.865094 | 13517.09 |
| erf | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.873603 | 13650.05 |
| erf | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.924761 | 14449.39 |
| erf | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.582870 | 322858.75 |
| erf | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.140274 | 267534.25 |
| erf | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.030548 | 128818.50 |
| erf | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.034788 | 129348.50 |
| erf | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.039138 | 129892.25 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.739458 | 58429.03 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.690058 | 10782.16 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.701845 | 10966.33 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.710584 | 11102.88 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.767732 | 11995.81 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.036928 | 504616.00 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.669566 | 208695.75 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.937590 | 117198.75 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.974488 | 121811.00 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.988848 | 123606.00 |
| gelu | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.658238 | 57159.97 |
| gelu | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 2.049167 | 32018.23 |
| gelu | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.490285 | 7660.70 |
| gelu | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.495435 | 7741.17 |
| gelu | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.554223 | 8659.73 |
| gelu | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.500184 | 312523.00 |
| gelu | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.111016 | 138877.00 |
| gelu | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.496484 | 62060.50 |
| gelu | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.518144 | 64768.00 |
| gelu | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.522294 | 65286.75 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.899302 | 60926.59 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.852531 | 28945.80 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.897528 | 29648.88 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.904108 | 29751.69 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.955456 | 30554.00 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.794366 | 349295.75 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.491656 | 561457.00 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.320516 | 415064.50 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.370306 | 421288.25 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.367776 | 420972.00 |
| gelu_tanh | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.827742 | 59808.47 |
| gelu_tanh | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.021018 | 15953.41 |
| gelu_tanh | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.082446 | 16913.22 |
| gelu_tanh | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.094137 | 17095.89 |
| gelu_tanh | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.147625 | 17931.64 |
| gelu_tanh | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.753196 | 344149.50 |
| gelu_tanh | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.428356 | 303544.50 |
| gelu_tanh | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.678868 | 209858.50 |
| gelu_tanh | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.702348 | 212793.50 |
| gelu_tanh | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.699467 | 212433.38 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.461116 | 85329.94 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.666867 | 26044.80 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.830121 | 12970.64 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.834681 | 13041.89 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.542201 | 55346.89 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.458506 | 432313.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.890299 | 236287.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.833751 | 104218.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.884120 | 110515.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.708220 | 338527.50 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 5.351666 | 83619.78 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.965850 | 15091.41 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.827504 | 12929.75 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.850564 | 13290.06 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 3.108804 | 48575.06 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.347817 | 418477.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.640630 | 205078.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.446177 | 55772.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.449966 | 56245.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.538923 | 192365.38 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.333740 | 67714.69 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.478427 | 69975.42 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.345900 | 21029.69 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.919340 | 14364.69 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.386485 | 52913.83 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.873123 | 359140.38 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.002206 | 875275.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.222093 | 152761.62 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.279592 | 159949.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.741601 | 217700.12 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 4.193001 | 65515.64 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 3.834032 | 59906.75 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.345829 | 21028.58 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.916112 | 14314.25 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 3.364277 | 52566.83 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.989018 | 373627.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 6.384554 | 798069.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.807606 | 100950.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.835134 | 104391.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.681838 | 210229.75 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.575232 | 149613.00 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.680288 | 10629.50 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.740252 | 27191.44 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.751371 | 27365.17 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.490311 | 70161.11 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.688619 | 711077.38 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.118775 | 139846.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.044524 | 255565.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.058415 | 257301.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.300777 | 412597.12 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 9.363792 | 146309.25 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.421047 | 6578.86 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.224752 | 19136.75 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.268291 | 19817.05 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 4.247749 | 66371.08 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 5.546910 | 693363.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.294420 | 161802.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.084557 | 135569.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.077107 | 134638.38 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.896081 | 237010.12 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.372978 | 83952.78 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.195042 | 18672.53 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.646064 | 25719.75 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.644384 | 25693.50 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.935043 | 61485.05 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.624461 | 453057.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.620498 | 202562.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.079274 | 259909.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.091364 | 261420.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.133953 | 266744.12 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 5.336016 | 83375.25 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.185813 | 18528.33 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.482264 | 23160.38 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.241081 | 19391.89 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 3.851611 | 60181.42 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.672637 | 459079.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.899591 | 362448.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.249011 | 156126.38 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.201083 | 150135.38 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.922951 | 240368.88 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.848653 | 169510.20 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.857786 | 44652.91 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.866587 | 44790.42 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.706024 | 89156.62 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.166115 | 895764.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.736915 | 592114.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.736595 | 592074.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.093087 | 636635.88 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 10.581555 | 165336.80 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.782145 | 27846.02 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.807564 | 28243.19 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 5.315616 | 83056.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 7.015654 | 876956.75 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 2.422956 | 302869.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 2.424515 | 303064.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 3.042787 | 380348.38 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.490835 | 101419.30 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.067732 | 47933.31 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.958174 | 46221.47 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.650085 | 88282.58 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.137736 | 642217.00 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.412652 | 551581.50 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.350593 | 543824.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.446234 | 430779.25 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 6.629747 | 103589.80 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 2.138434 | 33413.03 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 2.099745 | 32808.52 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 5.660126 | 88439.47 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 5.089553 | 636194.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 2.562911 | 320363.88 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 2.519272 | 314909.00 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 3.263279 | 407909.88 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.408437 | 22006.83 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.411117 | 6423.70 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.608197 | 9503.08 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.645275 | 10082.42 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.694634 | 10853.66 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.652330 | 81541.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.155155 | 19394.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.216045 | 27005.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.189376 | 23672.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.222775 | 27846.88 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 1.419016 | 22172.12 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.390747 | 6105.42 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.616331 | 9630.17 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.669389 | 10459.20 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.665050 | 10391.41 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 0.638891 | 79861.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.094017 | 11752.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.137835 | 17229.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.140345 | 17543.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.141925 | 17740.62 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 0.990410 | 15475.16 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.482615 | 7540.86 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.594736 | 9292.75 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.629446 | 9835.09 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.648845 | 10138.20 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.436327 | 54540.88 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.739046 | 92380.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.237584 | 29698.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.279974 | 34996.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.251404 | 31425.50 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 0.991890 | 15498.28 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.428417 | 6694.02 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.591852 | 9247.69 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.632181 | 9877.83 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.652690 | 10198.28 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 0.431836 | 53979.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.305980 | 38247.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.189305 | 23663.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.205334 | 25666.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.197964 | 24745.50 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.683839 | 73184.98 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.586499 | 24789.05 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.591516 | 9242.44 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.594777 | 9293.39 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.895648 | 29619.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.130916 | 391364.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.845763 | 105720.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.519748 | 64968.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.507059 | 63382.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.503337 | 187917.12 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 4.842030 | 75656.72 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.580531 | 24695.80 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.596601 | 9321.89 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.607571 | 9493.30 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.759526 | 27492.59 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.133443 | 391680.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.277841 | 159730.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.295011 | 36876.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.297621 | 37202.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.809835 | 101229.38 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.218303 | 65910.98 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.154927 | 64920.73 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.867041 | 13547.52 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.915200 | 14300.00 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.704552 | 26633.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.940312 | 367539.00 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.013426 | 876678.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.828902 | 103612.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.884131 | 110516.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.876171 | 109521.38 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 4.395115 | 68673.67 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 7.100592 | 110946.75 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.871953 | 13624.27 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.880552 | 13758.62 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.715747 | 26808.55 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.971389 | 371423.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 8.749301 | 1093662.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.568693 | 71086.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.577652 | 72206.50 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.877643 | 109705.38 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.373198 | 68331.22 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.728897 | 11389.02 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.565627 | 8837.92 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.571427 | 8928.55 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.624856 | 9763.38 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.419677 | 302459.62 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.696926 | 212115.75 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.669275 | 83659.38 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.698214 | 87276.75 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.711755 | 88969.38 |
| sigmoid | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 4.345277 | 67894.95 |
| sigmoid | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.805824 | 28216.00 |
| sigmoid | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.422277 | 6598.08 |
| sigmoid | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.429857 | 6716.52 |
| sigmoid | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.481325 | 7520.70 |
| sigmoid | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.836183 | 354522.88 |
| sigmoid | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.068277 | 133534.62 |
| sigmoid | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.360419 | 45052.38 |
| sigmoid | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.376938 | 47117.25 |
| sigmoid | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.380479 | 47559.88 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.244492 | 66320.19 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.751096 | 11735.88 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.580617 | 9072.14 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.586667 | 9166.67 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.641915 | 10029.92 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.581253 | 322656.62 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.703516 | 212939.50 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.698615 | 87326.88 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.730094 | 91261.75 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.743433 | 92929.12 |
| silu | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 4.900050 | 76563.28 |
| silu | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.844883 | 28826.30 |
| silu | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.428817 | 6700.27 |
| silu | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.440307 | 6879.80 |
| silu | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.523214 | 8175.22 |
| silu | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.927890 | 365986.25 |
| silu | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.149875 | 143734.38 |
| silu | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.375138 | 46892.25 |
| silu | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.390928 | 48866.00 |
| silu | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.393608 | 49201.00 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.325949 | 145717.95 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.893512 | 13961.12 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.904430 | 14131.72 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.911600 | 14243.75 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.394282 | 68660.66 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.460005 | 682500.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.337567 | 167195.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.969919 | 121239.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.950389 | 118798.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.562330 | 445291.25 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 9.291325 | 145176.95 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.530934 | 8295.84 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.927502 | 14492.22 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.925681 | 14463.77 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 3.911319 | 61114.36 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 5.517820 | 689727.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.705949 | 88243.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.528614 | 66076.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.540704 | 67588.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 2.033588 | 254198.50 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.193604 | 81150.06 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.731505 | 27054.77 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.280532 | 20008.31 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.102735 | 17230.23 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.858404 | 60287.56 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.654071 | 456758.88 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.838366 | 604795.75 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.413858 | 176732.25 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.351930 | 168991.25 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.122173 | 265271.62 |
| softmax_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 5.760103 | 90001.61 |
| softmax_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.010629 | 15791.08 |
| softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.130616 | 17665.88 |
| softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.123376 | 17552.75 |
| softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 3.861201 | 60331.27 |
| softmax_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.553321 | 444165.12 |
| softmax_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 3.039407 | 379925.88 |
| softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.918822 | 114852.75 |
| softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.883423 | 110427.88 |
| softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 2.025688 | 253211.00 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.060268 | 141566.69 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.185388 | 49771.69 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.695892 | 26498.31 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.700732 | 26573.94 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.753491 | 27398.30 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.383348 | 922918.50 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.138468 | 517308.50 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.911345 | 363918.12 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.958135 | 369766.88 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.961045 | 370130.62 |
| softplus | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 8.092911 | 126451.73 |
| softplus | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 4.192471 | 65507.36 |
| softplus | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.985580 | 15399.69 |
| softplus | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.995269 | 15551.08 |
| softplus | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.044768 | 16324.50 |
| softplus | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 7.818289 | 977286.12 |
| softplus | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.235031 | 279378.88 |
| softplus | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.475295 | 184411.88 |
| softplus | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.506704 | 188338.00 |
| softplus | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.501383 | 187672.88 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.638130 | 41220.78 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.510221 | 117347.20 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 15.848989 | 247640.45 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 15.991315 | 249864.30 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 15.524455 | 242569.61 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.519514 | 314939.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 9.938511 | 1242313.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 25.467564 | 3183445.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 28.473488 | 3559186.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 28.333562 | 3541695.25 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 2.990688 | 46729.50 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 6.318386 | 98724.78 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 15.387816 | 240434.62 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 16.339068 | 255297.94 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 15.923540 | 248805.31 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.605040 | 325630.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 5.279998 | 659999.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 18.807012 | 2350876.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 19.351794 | 2418974.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 19.419003 | 2427375.38 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.486515 | 54476.80 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.193573 | 174899.58 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 15.092955 | 235827.42 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 15.974076 | 249594.94 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 15.491096 | 242048.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.936461 | 492057.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.874901 | 1609362.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 26.030183 | 3253772.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 27.991269 | 3498908.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 28.133016 | 3516627.00 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.689407 | 57646.98 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 11.606753 | 181355.52 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 15.553642 | 243025.66 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 16.369606 | 255775.09 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 16.067306 | 251051.66 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 4.386375 | 548296.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 6.097623 | 762202.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 19.736873 | 2467109.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 20.792761 | 2599095.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 20.923236 | 2615404.50 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 4.964101 | 310256.31 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 3.914545 | 244659.06 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 56.441298 | 3527581.12 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 34.273926 | 2142120.38 |
| solve_read_into | f64 | `256x256,rhs=16` | 8 | PyTorch Python (ms) | 16 | 4.767364 | 297960.25 |
| solve_read_into | f64 | `256x256,rhs=16` | 8 | tenferro-rs direct API (ms) | 16 | 3.672887 | 229555.44 |
| solve_read_into | f64 | `768x768,rhs=16` | 8 | PyTorch Python (ms) | 16 | 35.571566 | 2223222.88 |
| solve_read_into | f64 | `768x768,rhs=16` | 8 | tenferro-rs direct API (ms) | 16 | 26.784428 | 1674026.75 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.019809 | 1238.06 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001880 | 117.50 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 8 | PyTorch Python (ms) | 16 | 0.019429 | 1214.31 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 8 | tenferro-rs direct API (ms) | 16 | 0.001840 | 115.00 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000120 | 7.50 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.018299 | 1143.69 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.007950 | 496.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 8 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000100 | 6.25 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 8 | PyTorch Python (ms) | 16 | 0.017970 | 1123.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 8 | tenferro-rs direct API (ms) | 16 | 0.006880 | 430.00 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.018679 | 1167.44 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.006130 | 383.12 |
| slice_view | f64 | `4194304 -> 2096128` | 8 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000150 | 9.38 |
| slice_view | f64 | `4194304 -> 2096128` | 8 | PyTorch Python (ms) | 16 | 0.018320 | 1145.00 |
| slice_view | f64 | `4194304 -> 2096128` | 8 | tenferro-rs direct API (ms) | 16 | 0.005240 | 327.50 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000100 | 6.25 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.017909 | 1119.31 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002970 | 185.62 |
| transpose_view | f64 | `4096x4096` | 8 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000100 | 6.25 |
| transpose_view | f64 | `4096x4096` | 8 | PyTorch Python (ms) | 16 | 0.017390 | 1086.88 |
| transpose_view | f64 | `4096x4096` | 8 | tenferro-rs direct API (ms) | 16 | 0.003330 | 208.12 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=8, shape=`2048x1536`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`julia-base`, 4.251 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/chain_log1p_exp_mul` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 14.4x faster than the slowest successful cell (`julia-base`, 56.151 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/chain_log1p_exp_mul` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 16.8x faster than the slowest successful cell (`julia-base`, 55.651 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/chain_log1p_exp_mul` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 11.9x faster than the slowest successful cell (`julia-base`, 55.651 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 17.2x faster than the slowest successful cell (`julia-base`, 51.930 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 17.1x faster than the slowest successful cell (`julia-base`, 51.930 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 28.8x faster than the slowest successful cell (`julia-base`, 52.307 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 29.0x faster than the slowest successful cell (`julia-base`, 52.307 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 21.8x faster than the slowest successful cell (`julia-base`, 41.044 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 21.9x faster than the slowest successful cell (`julia-base`, 41.044 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 23.1x faster than the slowest successful cell (`julia-base`, 41.365 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 21.8x faster than the slowest successful cell (`julia-base`, 41.365 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 11.1x faster than the slowest successful cell (`julia-base`, 25.135 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 11.1x faster than the slowest successful cell (`julia-base`, 25.135 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=8, shape=`4194304`): `pytorch-cpu` is 11.9x faster than the slowest successful cell (`julia-base`, 25.150 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 21.9x faster than the slowest successful cell (`julia-base`, 25.150 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 21.9x faster than the slowest successful cell (`julia-base`, 25.150 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 17.0x faster than the slowest successful cell (`julia-base`, 50.838 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 16.9x faster than the slowest successful cell (`julia-base`, 50.838 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 28.2x faster than the slowest successful cell (`julia-base`, 51.418 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 28.3x faster than the slowest successful cell (`julia-base`, 51.418 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 21.2x faster than the slowest successful cell (`julia-base`, 33.444 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 21.2x faster than the slowest successful cell (`julia-base`, 33.444 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=8, shape=`4194304`): `pytorch-cpu` is 13.1x faster than the slowest successful cell (`julia-base`, 29.835 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 35.0x faster than the slowest successful cell (`julia-base`, 29.835 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 36.3x faster than the slowest successful cell (`julia-base`, 29.835 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `pytorch-cpu` is 15.6x faster than the slowest successful cell (`julia-base`, 124.814 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`julia-base`, 124.814 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`julia-base`, 124.814 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `pytorch-cpu` is 29.7x faster than the slowest successful cell (`julia-base`, 124.901 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `strided-jl` is 10.8x faster than the slowest successful cell (`julia-base`, 124.901 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 20.1x faster than the slowest successful cell (`julia-base`, 124.901 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 20.2x faster than the slowest successful cell (`julia-base`, 124.901 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_contiguous_axis` (f64, threads=8, shape=`2048x2048`): `pytorch-cpu` is 10.9x faster than the slowest successful cell (`jax-cpu`, 1.188 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_contiguous_axis` (f64, threads=8, shape=`2048x2048`): `pytorch-cpu` is 10.8x faster than the slowest successful cell (`jax-cpu`, 1.183 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rem` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`julia-base`, 47.740 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rem` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`julia-base`, 47.740 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=4, shape=`33554432`): `tenferro-direct` is 10.0x faster than the slowest successful cell (`julia-base`, 182.951 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=4, shape=`33554432`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`julia-base`, 182.951 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=8, shape=`33554432`): `pytorch-cpu` is 13.3x faster than the slowest successful cell (`julia-base`, 183.529 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=8, shape=`33554432`): `tenferro-direct` is 16.1x faster than the slowest successful cell (`julia-base`, 183.529 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=8, shape=`33554432`): `tenferro-trace` is 16.3x faster than the slowest successful cell (`julia-base`, 183.529 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 22.2x faster than the slowest successful cell (`julia-base`, 50.469 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 22.1x faster than the slowest successful cell (`julia-base`, 50.469 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 28.3x faster than the slowest successful cell (`julia-base`, 51.487 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 28.3x faster than the slowest successful cell (`julia-base`, 51.487 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sqrt` (f64, threads=8, shape=`33554432`): `tenferro-direct` is 12.2x faster than the slowest successful cell (`julia-base`, 139.293 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sqrt` (f64, threads=8, shape=`33554432`): `tenferro-trace` is 12.4x faster than the slowest successful cell (`julia-base`, 139.293 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`julia-base`, 55.046 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`julia-base`, 55.046 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 21.9x faster than the slowest successful cell (`julia-base`, 59.746 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 21.8x faster than the slowest successful cell (`julia-base`, 59.746 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 21.2x faster than the slowest successful cell (`julia-base`, 3.396 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 22.0x faster than the slowest successful cell (`julia-base`, 3.396 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 22.0x faster than the slowest successful cell (`julia-base`, 3.396 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=8, shape=`1048576+1048576`): `pytorch-cpu` is 42.6x faster than the slowest successful cell (`julia-base`, 3.444 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=8, shape=`1048576+1048576`): `tenferro-direct` is 36.2x faster than the slowest successful cell (`julia-base`, 3.444 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=8, shape=`1048576+1048576`): `tenferro-trace` is 36.7x faster than the slowest successful cell (`julia-base`, 3.444 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=8, shape=`4194304 -> 2097152`): `pytorch-cpu` is 10.4x faster than the slowest successful cell (`julia-base`, 0.788 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 14.9x faster than the slowest successful cell (`julia-base`, 4.090 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 15.3x faster than the slowest successful cell (`julia-base`, 4.090 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=8, shape=`2097152`): `pytorch-cpu` is 25.2x faster than the slowest successful cell (`julia-base`, 4.482 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=8, shape=`2097152`): `tenferro-direct` is 25.9x faster than the slowest successful cell (`julia-base`, 4.482 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 15.5x faster than the slowest successful cell (`julia-base`, 3.272 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 21.1x faster than the slowest successful cell (`julia-base`, 3.272 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 21.7x faster than the slowest successful cell (`julia-base`, 3.272 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 21.7x faster than the slowest successful cell (`julia-base`, 3.272 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `jax-cpu` is 21.0x faster than the slowest successful cell (`julia-base`, 4.549 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `pytorch-cpu` is 58.1x faster than the slowest successful cell (`julia-base`, 4.549 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `tenferro-direct` is 52.7x faster than the slowest successful cell (`julia-base`, 4.549 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `tenferro-trace` is 48.5x faster than the slowest successful cell (`julia-base`, 4.549 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 12.6x faster than the slowest successful cell (`julia-base`, 5.261 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`julia-base`, 5.261 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 4142.8x faster than the slowest successful cell (`julia-base`, 5.261 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`): `pytorch-cpu` is 16.0x faster than the slowest successful cell (`julia-base`, 5.237 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`): `tenferro-direct` is 14.1x faster than the slowest successful cell (`julia-base`, 5.237 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`): `tenferro-trace` is 4060.0x faster than the slowest successful cell (`julia-base`, 5.237 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x128x128`): `tenferro-direct` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 0.795 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x128x128`): `tenferro-trace` is 11.5x faster than the slowest successful cell (`pytorch-cpu`, 0.795 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=8, shape=`8x128x128`): `tenferro-direct` is 19.4x faster than the slowest successful cell (`pytorch-cpu`, 0.728 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=8, shape=`8x128x128`): `tenferro-trace` is 18.7x faster than the slowest successful cell (`pytorch-cpu`, 0.728 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x2x2`): `tenferro-direct` is 12.9x faster than the slowest successful cell (`jax-cpu`, 0.766 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x2x2`): `tenferro-trace` is 12.5x faster than the slowest successful cell (`jax-cpu`, 0.766 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=8, shape=`8x128x128`): `tenferro-direct` is 17.6x faster than the slowest successful cell (`jax-cpu`, 5.582 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=8, shape=`8x128x128`): `tenferro-trace` is 17.9x faster than the slowest successful cell (`jax-cpu`, 5.582 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x2x2`): `tenferro-direct` is 12.4x faster than the slowest successful cell (`jax-cpu`, 1.848 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x2x2`): `tenferro-trace` is 12.1x faster than the slowest successful cell (`jax-cpu`, 1.848 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x4x4`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 4.648 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x4x4`): `tenferro-trace` is 10.0x faster than the slowest successful cell (`pytorch-cpu`, 4.648 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x8x8`): `tenferro-direct` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 14.664 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x8x8`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 14.664 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`8x32x32`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 1.552 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`8x32x32`): `tenferro-trace` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 1.552 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x4x4`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 3.922 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x4x4`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 3.922 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x8x8`): `tenferro-direct` is 11.3x faster than the slowest successful cell (`pytorch-cpu`, 12.769 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x8x8`): `tenferro-trace` is 11.4x faster than the slowest successful cell (`pytorch-cpu`, 12.769 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batched/batched_lu_factor` (f64, threads=8, shape=`1024x16x16,rhs=1`): `pytorch-cpu` is 11.1x faster than the slowest successful cell (`julia-base`, 1.411 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batched/batched_triangular_solve` (f64, threads=8, shape=`1024x8x8,rhs=1`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`jax-cpu`, 0.194 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `julia-base` is 10.1x faster than the slowest successful cell (`jax-cpu`, 31.153 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `pytorch-cpu` is 15.3x faster than the slowest successful cell (`jax-cpu`, 31.153 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `tenferro-eager` is 10.5x faster than the slowest successful cell (`jax-cpu`, 31.153 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`jax-cpu`, 31.153 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 27.7x faster than the slowest successful cell (`jax-cpu`, 5.639 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 34.1x faster than the slowest successful cell (`jax-cpu`, 5.639 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=8, shape=`2048x2048`): `tenferro-direct` is 29.4x faster than the slowest successful cell (`julia-base`, 2.905 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=8, shape=`2048x2048`): `tenferro-trace` is 29.8x faster than the slowest successful cell (`julia-base`, 2.905 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/log_softmax_contiguous_axis` (f32, threads=4, shape=`1024x64`): `pytorch-cpu` is 14.1x faster than the slowest successful cell (`jax-cpu`, 0.150 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/log_softmax_contiguous_axis` (f32, threads=8, shape=`1024x64`): `pytorch-cpu` is 22.2x faster than the slowest successful cell (`jax-cpu`, 0.146 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_contiguous_axis` (f32, threads=8, shape=`4096x256`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`jax-cpu`, 0.392 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_contiguous_axis` (f32, threads=8, shape=`4096x256`): `tenferro-eager` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.392 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=8, shape=`4096x256`): `tenferro-direct` is 15.4x faster than the slowest successful cell (`pytorch-cpu`, 1.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=8, shape=`4096x256`): `tenferro-eager` is 15.1x faster than the slowest successful cell (`pytorch-cpu`, 1.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/sigmoid` (f32, threads=8, shape=`1024x64`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`jax-cpu`, 0.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/sigmoid` (f32, threads=8, shape=`1024x64`): `tenferro-eager` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/silu` (f32, threads=8, shape=`1024x64`): `tenferro-direct` is 11.4x faster than the slowest successful cell (`jax-cpu`, 0.077 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/silu` (f32, threads=8, shape=`1024x64`): `tenferro-eager` is 11.1x faster than the slowest successful cell (`jax-cpu`, 0.077 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=4, shape=`1024x64`): `pytorch-cpu` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.146 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=4, shape=`1024x64`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`jax-cpu`, 0.146 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=4, shape=`1024x64`): `tenferro-eager` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.146 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=8, shape=`1024x64`): `pytorch-cpu` is 17.5x faster than the slowest successful cell (`jax-cpu`, 0.145 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=8, shape=`1024x64`): `tenferro-direct` is 10.0x faster than the slowest successful cell (`jax-cpu`, 0.145 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=8, shape=`1024x64`): `tenferro-eager` is 10.0x faster than the slowest successful cell (`jax-cpu`, 0.145 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=8, shape=`4096x256`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.690 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=8, shape=`4096x256`): `tenferro-eager` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.690 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis_contiguous_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 11.3x faster than the slowest successful cell (`tenferro-eager`, 3.559 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 49502.3x faster than the slowest successful cell (`julia-base`, 63.858 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=8, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 48895.0x faster than the slowest successful cell (`julia-base`, 63.515 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 65486.1x faster than the slowest successful cell (`julia-base`, 84.477 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=8, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 59977.4x faster than the slowest successful cell (`julia-base`, 77.971 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 133711.9x faster than the slowest successful cell (`julia-base`, 156.443 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`): `tenferro-direct` is 17.2x faster than the slowest successful cell (`julia-base`, 160.069 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`): `tenferro-trace` is 135651.5x faster than the slowest successful cell (`julia-base`, 160.069 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=8, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 143.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=8, shape=`33554432 -> 8192x4096`): `julia-base` is 187.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 166.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=8, shape=`4194304 -> 2096128`): `julia-base` is 127.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 186.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=8, shape=`4096x4096`): `julia-base` is 181.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 13204.0 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 33.0x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 12999.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.021 ms, so the cell is 16.2x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 208089.5 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 520.2x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=8, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 206647.8 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 258.3x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 208089.5 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 520.2x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=8, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 206488.8 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 258.1x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 114716.0 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 286.8x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 113743.8 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 142.2x faster than the bound.
