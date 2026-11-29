# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/mac-cpu/cpu/public_api/20261129_182137/run.yaml`
- Timestamp: `2026-11-29T18:21:37.214013+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/mac-cpu/cpu/public_api/20261129_182137`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

## CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 192 KiB, L1d 128 KiB, L2 12 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.2-arm64-arm-64bit-Mach-O`
- Container: `none`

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

- CSV: `data/results/mac-cpu/cpu/public_api/20261129_182137/cpu_public_api_t1_20261129_182137.csv`
- CSV: `data/results/mac-cpu/cpu/public_api/20261129_182137/cpu_public_api_t4_20261129_182137.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 1 | `448x448` | 4.731 ± 0.142 | - | 4.926 ± 0.405 | 4.165 ± 0.368 | 1.755 ± 0.099 | 19.167 ± 9.248 | - |
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 8.554 ± 3.901 | - | 3.240 ± 0.974 | 7.143 ± 2.173 | 1.449 ± 0.153 | 74.056 ± 9.604 | - |
| cpu/complex | `conj` | c64 | 1 | `16777216` | 15.090 ± 2.981 | - | 14.881 ± 2.660 | 11.654 ± 0.537 | 11.275 ± 0.999 | 12.884 ± 2.524 | 14.253 ± 5.200 |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 12.597 ± 1.201 | - | 10.025 ± 0.848 | 13.284 ± 6.986 | 12.385 ± 1.596 | 10.354 ± 0.699 | 12.209 ± 6.291 |
| cpu/complex | `div` | c64 | 1 | `8388608` | 48.731 ± 2.728 | - | 45.977 ± 1.460 | 21.392 ± 5.963 | 38.073 ± 1.089 | 50.125 ± 8.053 | 54.394 ± 0.942 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 23.183 ± 6.877 | - | 20.612 ± 4.863 | 13.339 ± 2.490 | 28.796 ± 6.035 | 71.562 ± 25.487 | 23.732 ± 10.145 |
| cpu/complex | `dot_general` | c64 | 1 | `640x640` | 74.308 ± 7.544 | - | 72.350 ± 12.998 | 11.367 ± 1.009 | 55.589 ± 1.784 | 74.243 ± 9.818 | - |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 24.812 ± 2.433 | - | 24.520 ± 1.703 | 11.278 ± 1.505 | 20.050 ± 3.272 | 57.565 ± 19.582 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 1 | `640x640` | 67.375 ± 1.692 | - | unsupported | 11.126 ± 0.055 | 52.883 ± 5.029 | 68.036 ± 14.349 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 24.935 ± 1.650 | - | unsupported | 12.865 ± 0.743 | 18.185 ± 1.578 | 39.796 ± 5.026 | - |
| cpu/complex | `eig` | c64 | 1 | `112x112` | 7.120 ± 0.060 | - | 7.333 ± 0.577 | 11.182 ± 0.172 | 20.745 ± 0.355 | 9.949 ± 3.154 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 12.656 ± 4.359 | - | 15.937 ± 5.283 | 12.861 ± 2.525 | 21.872 ± 0.638 | 480.112 ± 669.527 | - |
| cpu/complex | `exp` | c64 | 1 | `4194304` | 35.882 ± 2.779 | - | 35.567 ± 0.870 | 34.824 ± 0.736 | 47.240 ± 1.416 | 55.273 ± 13.886 | 49.385 ± 3.219 |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 23.904 ± 9.764 | - | 21.974 ± 4.831 | 15.519 ± 2.724 | 27.633 ± 13.432 | 52.138 ± 16.997 | 22.520 ± 5.792 |
| cpu/complex | `log` | c64 | 1 | `4194304` | 46.632 ± 2.136 | - | 48.714 ± 3.583 | 51.283 ± 5.827 | 108.171 ± 18.947 | 84.689 ± 33.191 | 88.685 ± 29.440 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 23.409 ± 0.395 | - | 20.540 ± 8.431 | 28.433 ± 5.030 | 32.588 ± 3.953 | 73.082 ± 12.149 | 41.904 ± 10.710 |
| cpu/complex | `mul` | c64 | 1 | `8388608` | 10.902 ± 5.873 | - | 9.565 ± 0.730 | 10.610 ± 2.696 | 9.829 ± 0.345 | 11.499 ± 1.727 | 10.514 ± 3.448 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 10.877 ± 2.143 | - | 9.802 ± 2.056 | 9.814 ± 1.137 | 10.335 ± 1.530 | 10.488 ± 2.267 | 12.121 ± 1.725 |
| cpu/complex | `norm_fro` | c64 | 1 | `2048x1536` | 1.220 ± 0.115 | - | 7.214 ± 0.137 | 5.990 ± 0.093 | 4.804 ± 0.259 | 9.806 ± 0.622 | - |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 1.175 ± 0.184 | - | 4.016 ± 0.206 | 4.990 ± 1.117 | 4.297 ± 1.100 | 11.486 ± 1.409 | - |
| cpu/complex | `qr` | c64 | 1 | `256x256` | 9.417 ± 1.361 | - | 9.407 ± 0.057 | 7.778 ± 0.124 | 8.199 ± 1.744 | 13.641 ± 3.928 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 10.055 ± 4.474 | - | 12.242 ± 5.368 | 8.224 ± 2.806 | 6.840 ± 0.209 | 155.095 ± 37.032 | - |
| cpu/complex | `solve` | c64 | 1 | `384x384,rhs=8` | 5.972 ± 0.297 | - | 6.154 ± 0.310 | 4.996 ± 0.476 | 2.581 ± 0.032 | 7.437 ± 2.534 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 9.829 ± 3.075 | - | 10.611 ± 2.101 | 6.431 ± 3.754 | 2.376 ± 0.958 | 141.665 ± 33.056 | - |
| cpu/complex | `svd` | c64 | 1 | `160x160` | 7.972 ± 0.127 | - | 8.362 ± 0.533 | 7.372 ± 0.086 | 7.424 ± 0.640 | 10.277 ± 4.761 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 9.069 ± 0.783 | - | 9.794 ± 0.839 | 8.350 ± 0.171 | 6.345 ± 0.386 | 592.142 ± 83.097 | - |
| cpu/complex | `tensordot` | c64 | 1 | `640x640` | 66.328 ± 0.987 | - | 76.910 ± 6.060 | 10.858 ± 0.668 | 61.884 ± 6.733 | 59.486 ± 1.051 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 27.360 ± 3.658 | - | 31.541 ± 7.293 | 13.442 ± 2.057 | 18.180 ± 1.049 | 35.112 ± 17.990 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 1 | `1024x1024` | 63.745 ± 9.249 | - | unsupported | 11.165 ± 0.437 | 53.266 ± 5.928 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 33.234 ± 9.754 | - | unsupported | 11.829 ± 0.786 | 17.953 ± 1.486 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 1 | `33554432` | 18.165 ± 6.645 | - | 15.192 ± 4.837 | 11.713 ± 0.500 | 16.715 ± 2.248 | 11.521 ± 4.208 | 15.894 ± 4.867 |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 14.486 ± 1.670 | - | 13.907 ± 1.188 | 11.291 ± 1.723 | 15.032 ± 3.743 | 14.624 ± 4.654 | 11.795 ± 4.480 |
| cpu/elementwise_reduction | `add` | f64 | 1 | `33554432` | 20.300 ± 1.465 | - | 22.890 ± 10.493 | 18.436 ± 0.217 | 25.700 ± 2.436 | 20.476 ± 9.443 | 21.053 ± 6.724 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 21.023 ± 2.522 | - | 19.814 ± 4.333 | 16.886 ± 4.385 | 28.634 ± 1.841 | 29.876 ± 19.675 | 23.430 ± 12.264 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 1 | `4194304` | 28.091 ± 1.281 | - | 34.841 ± 1.423 | 38.874 ± 1.766 | 29.264 ± 2.296 | 71.296 ± 11.922 | 98.829 ± 18.632 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 16.518 ± 9.792 | - | 15.845 ± 3.013 | 25.081 ± 3.625 | 24.473 ± 5.392 | 53.592 ± 6.878 | 28.922 ± 6.526 |
| cpu/elementwise_reduction | `clamp` | f64 | 1 | `8388608` | 7.564 ± 0.859 | - | 8.269 ± 2.576 | 6.441 ± 0.268 | 10.651 ± 2.646 | 7.409 ± 2.439 | 8.012 ± 5.146 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 6.959 ± 0.737 | - | 8.314 ± 2.119 | 5.428 ± 0.234 | 9.592 ± 1.487 | 5.673 ± 1.532 | 5.885 ± 33.137 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 1 | `33554432` | 16.130 ± 3.361 | - | 14.331 ± 4.245 | 18.077 ± 2.956 | 20.402 ± 7.975 | 14.966 ± 0.862 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 16.042 ± 2.854 | - | 14.572 ± 1.537 | 12.028 ± 3.467 | 13.882 ± 2.726 | 16.265 ± 1.879 | - |
| cpu/elementwise_reduction | `cos` | f64 | 1 | `8388608` | 32.757 ± 2.348 | - | 33.847 ± 4.650 | 41.846 ± 13.451 | 28.454 ± 1.208 | 40.526 ± 3.746 | 38.465 ± 4.426 |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 16.834 ± 4.938 | - | 19.017 ± 7.551 | 12.325 ± 0.673 | 19.234 ± 12.480 | 34.983 ± 0.575 | 15.857 ± 4.251 |
| cpu/elementwise_reduction | `div` | f64 | 1 | `33554432` | 34.519 ± 3.787 | - | 31.308 ± 9.092 | 18.505 ± 1.098 | 26.638 ± 1.968 | 20.603 ± 39.255 | 20.440 ± 13.192 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 21.415 ± 1.721 | - | 21.244 ± 2.902 | 19.738 ± 3.544 | 25.584 ± 4.730 | 24.768 ± 8.021 | 19.505 ± 11.632 |
| cpu/elementwise_reduction | `exp` | f64 | 1 | `8388608` | 19.857 ± 0.435 | - | 18.438 ± 2.136 | 27.209 ± 5.059 | 17.381 ± 0.887 | 36.311 ± 54.573 | 33.394 ± 0.708 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 10.926 ± 3.484 | - | 12.269 ± 3.076 | 10.519 ± 1.054 | 14.529 ± 6.099 | 40.858 ± 7.848 | 17.181 ± 3.593 |
| cpu/elementwise_reduction | `expm1` | f64 | 1 | `4194304` | 27.609 ± 2.835 | - | 27.661 ± 3.504 | 35.599 ± 8.262 | 16.539 ± 0.305 | 35.553 ± 11.066 | 38.921 ± 16.854 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 13.652 ± 2.715 | - | 13.404 ± 7.934 | 16.724 ± 4.341 | 14.727 ± 5.988 | 24.523 ± 0.351 | 10.666 ± 3.873 |
| cpu/elementwise_reduction | `log` | f64 | 1 | `8388608` | 31.993 ± 1.699 | - | 34.036 ± 3.574 | 49.574 ± 19.725 | 26.061 ± 0.378 | 42.666 ± 1.155 | 46.375 ± 2.642 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 21.982 ± 3.527 | - | 16.680 ± 2.793 | 15.741 ± 2.072 | 18.939 ± 9.988 | 41.236 ± 1.191 | 21.128 ± 4.373 |
| cpu/elementwise_reduction | `log1p` | f64 | 1 | `4194304` | 15.859 ± 3.917 | - | 15.814 ± 1.413 | 28.717 ± 7.582 | 17.772 ± 0.442 | 37.578 ± 13.863 | 30.426 ± 9.718 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 8.780 ± 2.141 | - | 9.779 ± 2.835 | 12.536 ± 0.591 | 14.637 ± 5.992 | 24.680 ± 0.347 | 15.129 ± 5.420 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 1 | `1024x64` | 0.291 ± 0.024 | 0.329 ± 0.048 | unsupported | unsupported | 0.256 ± 0.021 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.340 ± 0.093 | 0.316 ± 0.133 | unsupported | unsupported | 0.229 ± 0.241 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 1 | `33554432` | 27.113 ± 2.575 | - | 25.849 ± 6.338 | 18.605 ± 1.107 | 31.451 ± 5.497 | 24.578 ± 17.026 | 19.560 ± 6.544 |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 23.628 ± 2.720 | - | 20.773 ± 1.791 | 23.930 ± 5.902 | 26.438 ± 2.939 | 19.819 ± 4.520 | 23.005 ± 13.068 |
| cpu/elementwise_reduction | `minimum` | f64 | 1 | `33554432` | 27.518 ± 8.251 | - | 28.875 ± 11.390 | 18.845 ± 0.959 | 32.926 ± 5.300 | 19.767 ± 6.275 | 19.526 ± 0.952 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 22.106 ± 1.384 | - | 21.426 ± 4.599 | 17.689 ± 4.183 | 22.534 ± 1.978 | 19.080 ± 2.755 | 22.086 ± 7.279 |
| cpu/elementwise_reduction | `mul` | f64 | 1 | `33554432` | 43.180 ± 29.393 | - | 33.959 ± 16.257 | 18.059 ± 0.621 | 25.332 ± 2.616 | 24.237 ± 19.183 | 23.094 ± 2.293 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 23.594 ± 2.093 | - | 21.401 ± 1.857 | 18.381 ± 4.638 | 22.885 ± 0.835 | 27.838 ± 15.196 | 24.064 ± 16.080 |
| cpu/elementwise_reduction | `neg` | f64 | 1 | `33554432` | 18.677 ± 6.818 | - | 16.554 ± 7.965 | 11.642 ± 0.326 | 14.517 ± 0.847 | 14.756 ± 6.329 | 14.552 ± 5.347 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 14.266 ± 2.410 | - | 12.883 ± 2.096 | 11.248 ± 2.905 | 15.270 ± 4.026 | 13.331 ± 2.766 | 13.822 ± 7.152 |
| cpu/elementwise_reduction | `pow` | f64 | 1 | `4194304` | 54.382 ± 7.489 | - | 45.342 ± 8.403 | 75.075 ± 7.393 | 46.967 ± 4.611 | 103.244 ± 12.848 | 90.325 ± 13.552 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 16.324 ± 4.634 | - | 25.245 ± 8.127 | 31.037 ± 16.274 | 31.111 ± 2.258 | 98.903 ± 4.067 | 40.848 ± 8.418 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 1 | `8192x4096` | 8.103 ± 1.032 | - | 7.966 ± 1.336 | 11.852 ± 0.488 | 22.213 ± 0.672 | 6.346 ± 0.356 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 5.744 ± 0.172 | - | 6.332 ± 0.420 | 8.130 ± 1.697 | 12.295 ± 2.896 | 10.622 ± 8.215 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 1 | `2048x2048` | 1.238 ± 0.150 | - | 1.090 ± 0.093 | 15.904 ± 0.998 | 2.869 ± 0.290 | 0.922 ± 0.232 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 0.814 ± 0.105 | - | 0.845 ± 0.117 | 10.914 ± 1.495 | 1.955 ± 0.344 | 0.708 ± 0.042 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 1 | `2048x2048` | 0.968 ± 0.106 | - | 0.926 ± 0.111 | 1.741 ± 0.192 | 1.292 ± 0.335 | 0.881 ± 0.051 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 1.928 ± 0.221 | - | 2.059 ± 0.564 | 1.128 ± 0.079 | 1.002 ± 0.034 | 1.104 ± 0.147 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 1 | `8192x4096` | 8.476 ± 0.825 | - | 8.497 ± 0.802 | 13.334 ± 0.424 | 22.022 ± 0.621 | 6.303 ± 0.711 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 5.979 ± 0.238 | - | 6.531 ± 0.093 | 7.312 ± 0.370 | 17.743 ± 0.667 | 7.363 ± 1.296 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 1 | `2048x2048` | 1.052 ± 0.073 | - | 1.063 ± 0.074 | 15.584 ± 0.327 | 3.322 ± 1.244 | 1.002 ± 0.176 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 1.059 ± 0.201 | - | 1.137 ± 0.656 | 16.620 ± 2.894 | 3.274 ± 1.166 | 0.620 ± 0.040 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 1 | `4096x4096` | 3.811 ± 0.559 | - | 3.679 ± 0.521 | 6.058 ± 0.162 | 5.874 ± 4.596 | 3.646 ± 0.216 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 6.896 ± 1.445 | - | 6.658 ± 1.403 | 3.969 ± 1.997 | 3.737 ± 0.826 | 3.509 ± 0.549 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 1 | `8192x4096` | 10.952 ± 0.948 | - | 7.502 ± 0.987 | 8.530 ± 3.107 | 43.789 ± 5.566 | 6.971 ± 0.517 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 5.597 ± 0.113 | - | 5.267 ± 0.536 | 6.830 ± 1.270 | 20.795 ± 0.959 | 7.405 ± 1.369 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 1 | `2048x2048` | 0.866 ± 0.061 | - | 0.906 ± 0.191 | 4.499 ± 0.398 | 3.636 ± 1.038 | 0.816 ± 0.108 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.905 ± 0.110 | - | 0.903 ± 0.183 | 2.916 ± 0.268 | 2.386 ± 1.052 | 0.672 ± 0.075 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 1 | `2048x2048` | 0.859 ± 0.090 | - | 1.002 ± 0.109 | 0.832 ± 0.086 | 1.274 ± 0.120 | 1.007 ± 0.086 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 1.979 ± 0.233 | - | 2.009 ± 0.281 | 0.802 ± 0.103 | 1.233 ± 0.344 | 0.957 ± 0.239 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 1 | `8192x4096` | 6.763 ± 0.421 | - | 10.873 ± 6.559 | 6.389 ± 0.929 | 31.115 ± 0.057 | 7.851 ± 1.355 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 5.739 ± 0.286 | - | 5.759 ± 0.294 | 6.532 ± 1.558 | 19.269 ± 5.246 | 7.931 ± 3.956 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 1 | `2048x2048` | 0.769 ± 0.069 | - | 0.930 ± 0.139 | 4.570 ± 0.336 | 2.975 ± 3.655 | 0.834 ± 0.062 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 1.742 ± 0.394 | - | 0.776 ± 0.414 | 3.074 ± 0.225 | 3.260 ± 0.592 | 0.628 ± 0.100 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 1 | `2048x2048` | 0.869 ± 0.046 | - | 0.859 ± 0.105 | 0.781 ± 0.009 | 2.195 ± 2.089 | 0.935 ± 0.147 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 1.960 ± 0.446 | - | 2.203 ± 0.633 | 0.835 ± 0.057 | 1.329 ± 0.312 | 0.720 ± 0.018 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 1 | `2048x2048` | 0.813 ± 0.115 | 0.952 ± 0.236 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 0.856 ± 0.104 | 0.846 ± 0.093 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 1 | `8388608` | 33.433 ± 1.633 | - | 31.266 ± 1.056 | 31.669 ± 0.719 | 38.294 ± 1.702 | 79.111 ± 16.182 | 41.281 ± 7.496 |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 23.131 ± 6.972 | - | 20.614 ± 5.414 | 12.580 ± 3.453 | 27.067 ± 5.727 | 28.786 ± 4.413 | 12.102 ± 1.188 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 1 | `33554432` | 20.907 ± 3.610 | - | 21.385 ± 3.111 | 19.104 ± 0.960 | 42.639 ± 1.829 | 47.988 ± 8.536 | 44.553 ± 3.762 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 18.103 ± 6.453 | - | 18.851 ± 2.942 | 10.174 ± 0.233 | 19.304 ± 1.194 | 42.114 ± 3.757 | 16.255 ± 3.851 |
| cpu/elementwise_reduction | `select` | f64 | 1 | `33554432` | 39.794 ± 9.723 | - | 30.722 ± 2.634 | 20.209 ± 0.767 | 39.366 ± 8.188 | 79.389 ± 177.945 | - |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 26.827 ± 2.998 | - | 27.688 ± 4.008 | 16.843 ± 1.671 | 29.152 ± 5.398 | 29.803 ± 6.084 | - |
| cpu/elementwise_reduction | `sign` | f64 | 1 | `33554432` | 21.523 ± 18.376 | - | 16.845 ± 7.705 | 12.402 ± 2.327 | 15.681 ± 0.963 | 15.859 ± 11.248 | 21.167 ± 4.324 |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 14.013 ± 3.231 | - | 15.725 ± 2.480 | 11.624 ± 2.373 | 11.639 ± 2.957 | 12.106 ± 0.697 | 11.495 ± 8.455 |
| cpu/elementwise_reduction | `sin` | f64 | 1 | `8388608` | 27.872 ± 1.304 | - | 26.907 ± 2.381 | 36.558 ± 6.736 | 25.354 ± 0.074 | 32.283 ± 5.800 | 32.663 ± 9.476 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 14.308 ± 3.568 | - | 13.469 ± 1.092 | 11.032 ± 0.172 | 21.718 ± 6.561 | 29.388 ± 0.865 | 12.028 ± 0.586 |
| cpu/elementwise_reduction | `sqrt` | f64 | 1 | `33554432` | 13.673 ± 2.649 | - | 13.827 ± 1.154 | 16.876 ± 1.840 | 24.804 ± 3.932 | 31.718 ± 8.174 | 42.771 ± 16.300 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 12.957 ± 2.335 | - | 15.965 ± 4.807 | 10.650 ± 0.102 | 12.398 ± 2.366 | 34.883 ± 12.539 | 13.930 ± 1.237 |
| cpu/elementwise_reduction | `sub` | f64 | 1 | `33554432` | 20.465 ± 5.051 | - | 25.973 ± 15.209 | 18.718 ± 0.717 | 26.030 ± 0.642 | 22.571 ± 14.423 | 23.390 ± 5.538 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 20.056 ± 0.991 | - | 19.583 ± 2.312 | 22.174 ± 1.889 | 29.759 ± 2.306 | 24.676 ± 10.911 | 28.123 ± 4.599 |
| cpu/elementwise_reduction | `tanh` | f64 | 1 | `8388608` | 70.261 ± 2.654 | - | 108.141 ± 31.039 | 92.190 ± 19.262 | 13.822 ± 0.568 | 85.961 ± 14.160 | 89.196 ± 36.454 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 36.279 ± 4.887 | - | 38.882 ± 9.666 | 24.309 ± 0.513 | 11.899 ± 2.773 | 41.674 ± 1.539 | 18.487 ± 3.257 |
| cpu/elementwise_reduction | `where_select` | f64 | 1 | `33554432` | 29.128 ± 0.654 | 29.362 ± 1.419 | unsupported | 20.160 ± 5.650 | 32.982 ± 7.513 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 26.646 ± 2.129 | 27.042 ± 4.912 | unsupported | 15.426 ± 1.328 | 25.825 ± 2.474 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 1 | `1048576+1048576` | 0.916 ± 0.131 | - | 0.793 ± 0.046 | 0.648 ± 0.056 | 0.694 ± 0.038 | 0.873 ± 0.131 | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 1.538 ± 1.482 | - | 0.991 ± 0.274 | 0.764 ± 0.181 | 0.709 ± 0.042 | 0.855 ± 0.088 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 1 | `4194304 -> 2097152` | 0.720 ± 0.175 | - | 0.755 ± 0.056 | 0.764 ± 0.076 | 0.767 ± 0.068 | 1.324 ± 0.960 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 1.350 ± 0.482 | - | 1.136 ± 0.497 | 0.894 ± 0.214 | 0.824 ± 0.051 | 1.273 ± 0.597 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 1 | `2097152` | 1.029 ± 0.133 | - | unsupported | 1.124 ± 0.073 | 1.326 ± 0.136 | 1.680 ± 5.853 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 2.156 ± 2.252 | - | unsupported | 1.609 ± 0.925 | 1.038 ± 0.070 | 1.181 ± 3.785 | - |
| cpu/indexing_layout | `gather` | f64 | 1 | `262144` | 0.347 ± 0.047 | - | 0.556 ± 0.133 | 0.337 ± 0.059 | 0.360 ± 0.078 | 2.552 ± 1.965 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.439 ± 0.593 | - | 0.711 ± 0.104 | 0.349 ± 0.022 | 0.419 ± 0.010 | 1.306 ± 2.478 | - |
| cpu/indexing_layout | `pad` | f64 | 1 | `2097152` | 0.736 ± 0.067 | - | 0.770 ± 0.098 | 1.163 ± 0.075 | 0.802 ± 0.035 | - | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 0.912 ± 0.368 | - | 2.144 ± 0.495 | 1.456 ± 0.602 | 0.979 ± 0.060 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 1 | `2097152` | 0.802 ± 0.101 | - | 0.843 ± 0.061 | 0.776 ± 0.176 | 0.793 ± 0.076 | 1.277 ± 12.489 | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 0.789 ± 0.124 | - | 1.228 ± 0.332 | 0.849 ± 0.102 | 0.693 ± 0.053 | 1.227 ± 5.911 | - |
| cpu/indexing_layout | `scatter` | f64 | 1 | `262144` | 0.643 ± 0.087 | - | 0.845 ± 1.733 | 0.439 ± 0.071 | 0.385 ± 0.021 | 0.355 ± 0.690 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 0.785 ± 0.068 | - | 0.952 ± 0.078 | 0.418 ± 0.049 | 0.416 ± 0.066 | 1.170 ± 0.884 | - |
| cpu/indexing_layout | `slice` | f64 | 1 | `4194304 -> 2096128` | 1.195 ± 0.120 | - | 0.002 ± 0.000 | 1.331 ± 0.173 | 1.413 ± 0.042 | 1.937 ± 0.784 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 2.321 ± 0.937 | - | 0.004 ± 0.000 | 1.563 ± 0.097 | 1.360 ± 0.075 | 1.775 ± 0.270 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x2x2` | 0.048 ± 0.000 | - | 0.049 ± 0.002 | 0.111 ± 0.013 | 0.135 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x4x4` | 0.099 ± 0.010 | - | 0.099 ± 0.000 | 0.165 ± 0.008 | 0.163 ± 0.129 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x8x8` | 0.218 ± 0.010 | - | 0.219 ± 0.005 | 0.274 ± 0.008 | 0.237 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x128x128` | 0.049 ± 0.000 | - | 0.050 ± 0.000 | 0.050 ± 0.002 | 0.187 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.068 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.001 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.063 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x128x128` | 0.380 ± 0.001 | - | 0.392 ± 0.021 | 0.259 ± 0.019 | 0.253 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.001 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x32x32` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.018 ± 0.002 | 0.065 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.061 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.048 ± 0.002 | - | 0.049 ± 0.002 | 0.218 ± 0.071 | 0.165 ± 0.071 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.096 ± 0.001 | - | 0.102 ± 0.008 | 0.269 ± 0.058 | 0.210 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.212 ± 0.001 | - | 0.212 ± 0.006 | 0.387 ± 0.064 | 0.300 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.055 ± 0.026 | - | 0.060 ± 0.009 | 0.068 ± 0.022 | 0.124 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.020 ± 0.016 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.004 ± 0.000 | - | 0.004 ± 0.001 | 0.024 ± 0.041 | 0.079 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.019 ± 0.002 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.029 ± 0.051 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.019 ± 0.015 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.024 ± 0.049 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | 0.036 ± 0.056 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.001 | 0.039 ± 0.052 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.001 | 0.027 ± 0.008 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.034 ± 0.035 | 0.082 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.247 ± 0.097 | - | 0.277 ± 0.080 | 0.545 ± 0.178 | 0.519 ± 0.138 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.019 ± 0.002 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.055 ± 0.050 | 0.088 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | 0.027 ± 0.030 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.026 ± 0.048 | 0.086 ± 0.094 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x2x2` | 0.331 ± 0.008 | - | 0.315 ± 0.023 | 0.454 ± 0.014 | 0.813 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x4x4` | 1.526 ± 0.039 | - | 1.523 ± 0.087 | 1.780 ± 0.156 | 2.356 ± 0.113 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x8x8` | 4.967 ± 0.227 | - | 4.941 ± 0.135 | 7.154 ± 1.802 | 7.433 ± 0.358 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x128x128` | 2.510 ± 0.241 | - | 2.507 ± 0.064 | 3.570 ± 1.138 | 5.691 ± 1.230 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x32x32` | 0.077 ± 0.001 | - | 0.079 ± 0.008 | 0.097 ± 0.004 | 0.174 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.006 ± 0.000 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.017 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.009 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | 0.023 ± 0.000 | 0.064 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | 0.006 ± 0.005 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x8x8` | 0.022 ± 0.005 | - | 0.022 ± 0.004 | 0.029 ± 0.000 | 0.168 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x128x128` | 19.727 ± 0.850 | - | 19.740 ± 0.070 | 28.287 ± 5.505 | 38.117 ± 7.078 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.018 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x32x32` | 0.617 ± 0.032 | - | 0.620 ± 0.026 | 0.749 ± 0.030 | 1.079 ± 0.875 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x4x4` | 0.014 ± 0.003 | - | 0.014 ± 0.000 | 0.017 ± 0.004 | 0.076 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x8x8` | 0.041 ± 0.005 | - | 0.039 ± 0.003 | 0.055 ± 0.001 | 0.098 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.333 ± 0.024 | - | 0.386 ± 0.038 | 0.469 ± 0.207 | 2.040 ± 2.172 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 1.350 ± 0.186 | - | 0.923 ± 0.263 | 4.798 ± 3.123 | 1.708 ± 0.362 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 3.073 ± 0.175 | - | 3.035 ± 0.694 | 7.501 ± 5.217 | 11.720 ± 6.601 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 4.893 ± 2.666 | - | 4.198 ± 3.107 | 6.420 ± 4.112 | 4.723 ± 1.140 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.078 ± 0.003 | - | 0.085 ± 0.009 | 0.094 ± 0.008 | 0.269 ± 0.118 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.008 ± 0.001 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.001 | 0.007 ± 0.001 | 0.041 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.007 ± 0.002 | - | 0.009 ± 0.000 | 0.010 ± 0.002 | 0.018 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.016 ± 0.001 | - | 0.016 ± 0.000 | 0.024 ± 0.004 | 0.113 ± 0.054 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.003 ± 0.001 | - | 0.004 ± 0.001 | 0.007 ± 0.000 | 0.041 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.009 ± 0.002 | - | 0.009 ± 0.002 | 0.012 ± 0.000 | 0.020 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.023 ± 0.004 | - | 0.021 ± 0.000 | 0.033 ± 0.007 | 0.103 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 18.479 ± 13.961 | - | 14.061 ± 4.050 | 27.398 ± 2.493 | 16.438 ± 2.180 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.004 ± 0.001 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.021 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.560 ± 0.122 | - | 0.517 ± 0.106 | 0.719 ± 0.033 | 0.885 ± 0.420 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.014 ± 0.004 | - | 0.034 ± 0.001 | 0.021 ± 0.004 | 0.077 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.049 ± 0.019 | - | 0.048 ± 0.007 | 0.056 ± 0.009 | 0.139 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x2x2` | 0.761 ± 0.027 | - | 0.291 ± 0.002 | 0.293 ± 0.070 | 0.618 ± 0.082 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x4x4` | 1.357 ± 0.091 | - | 1.261 ± 0.020 | 1.316 ± 1.666 | 1.737 ± 0.078 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x8x8` | 4.161 ± 0.036 | - | 4.265 ± 0.142 | 7.652 ± 3.949 | 6.870 ± 1.926 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x128x128` | 1.617 ± 0.248 | - | 1.418 ± 0.037 | 1.544 ± 0.577 | 1.258 ± 0.104 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.002 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x32x32` | 0.061 ± 0.001 | - | 0.062 ± 0.005 | 0.071 ± 0.002 | 0.170 ± 0.065 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x4x4` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.006 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x8x8` | 0.005 ± 0.001 | - | 0.006 ± 0.000 | 0.011 ± 0.003 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x2x2` | 0.002 ± 0.013 | - | 0.010 ± 0.000 | 0.006 ± 0.000 | 0.012 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x4x4` | 0.011 ± 0.000 | - | 0.016 ± 0.000 | 0.008 ± 0.001 | 0.017 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.018 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.006 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x4x4` | 0.013 ± 0.000 | - | 0.018 ± 0.000 | 0.010 ± 0.000 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x8x8` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | 0.023 ± 0.000 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x128x128` | 11.718 ± 0.518 | - | 11.821 ± 0.830 | 8.613 ± 2.892 | 9.295 ± 0.303 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x2x2` | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.007 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x32x32` | 0.489 ± 0.020 | - | 0.487 ± 0.025 | 0.536 ± 0.030 | 0.642 ± 0.135 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x4x4` | 0.023 ± 0.000 | - | 0.028 ± 0.000 | 0.014 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x8x8` | 0.033 ± 0.004 | - | 0.034 ± 0.000 | 0.042 ± 0.002 | 0.099 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.294 ± 0.009 | - | 0.317 ± 0.029 | 0.429 ± 0.026 | 0.873 ± 1.082 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 1.209 ± 0.047 | - | 1.527 ± 1.234 | 1.338 ± 0.141 | 1.518 ± 0.102 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 2.667 ± 0.916 | - | 2.307 ± 0.962 | 5.371 ± 0.649 | 4.315 ± 2.886 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 1.807 ± 0.348 | - | 1.627 ± 1.514 | 1.023 ± 0.035 | 2.566 ± 1.362 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.005 ± 0.002 | - | 0.009 ± 0.000 | 0.005 ± 0.001 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.059 ± 0.000 | - | 0.061 ± 0.002 | 0.071 ± 0.002 | 0.256 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.001 | 0.006 ± 0.002 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.007 ± 0.001 | - | 0.018 ± 0.002 | 0.009 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.002 | 0.009 ± 0.002 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.029 ± 0.001 | - | 0.015 ± 0.009 | 0.020 ± 0.001 | 0.033 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.005 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.008 ± 0.001 | - | 0.008 ± 0.002 | 0.010 ± 0.000 | 0.020 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.038 ± 0.032 | - | 0.043 ± 0.001 | 0.029 ± 0.005 | 0.086 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 5.990 ± 1.446 | - | 7.176 ± 2.539 | 13.374 ± 5.386 | 5.493 ± 1.978 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.009 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.014 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.282 ± 0.002 | - | 0.758 ± 0.472 | 0.601 ± 0.084 | 0.696 ± 0.314 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.011 ± 0.003 | - | 0.012 ± 0.002 | 0.014 ± 0.000 | 0.026 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.034 ± 0.007 | - | 0.035 ± 0.007 | 0.044 ± 0.001 | 0.156 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x2x2` | 0.225 ± 0.005 | - | 0.216 ± 0.001 | 0.134 ± 0.019 | 0.853 ± 0.587 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x4x4` | 1.145 ± 0.026 | - | 1.165 ± 0.027 | 0.899 ± 0.400 | 1.565 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x8x8` | 3.791 ± 0.023 | - | 3.816 ± 0.056 | 2.522 ± 0.221 | 5.598 ± 0.245 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x128x128` | 0.748 ± 0.016 | - | 0.748 ± 0.027 | 0.508 ± 0.484 | 1.073 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x32x32` | 0.046 ± 0.001 | - | 0.047 ± 0.004 | 0.029 ± 0.001 | 0.117 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.040 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.004 | 0.012 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.003 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.055 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | 0.017 ± 0.003 | 0.034 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x128x128` | 6.116 ± 0.273 | - | 6.082 ± 0.079 | 4.007 ± 0.231 | 8.389 ± 0.232 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x32x32` | 0.367 ± 0.005 | - | 0.368 ± 0.010 | 0.199 ± 0.013 | 0.594 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.002 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x8x8` | 0.030 ± 0.000 | - | 0.031 ± 0.005 | 0.025 ± 0.006 | 0.090 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.251 ± 0.111 | - | 0.254 ± 0.056 | 0.129 ± 0.007 | 0.626 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 1.422 ± 0.248 | - | 1.801 ± 0.899 | 0.776 ± 0.044 | 1.408 ± 0.087 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 3.236 ± 1.453 | - | 2.458 ± 0.558 | 2.523 ± 0.322 | 4.027 ± 0.911 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 0.917 ± 0.148 | - | 1.152 ± 0.810 | 0.438 ± 0.005 | 1.099 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.058 ± 0.011 | - | 0.056 ± 0.022 | 0.029 ± 0.001 | 0.160 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.005 ± 0.001 | - | 0.004 ± 0.001 | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.002 | 0.007 ± 0.000 | 0.015 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.013 ± 0.002 | - | 0.030 ± 0.006 | 0.012 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.003 | 0.008 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.016 ± 0.004 | - | 0.019 ± 0.006 | 0.015 ± 0.003 | 0.030 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 4.155 ± 1.158 | - | 3.872 ± 0.812 | 4.105 ± 0.798 | 7.849 ± 4.031 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.003 ± 0.001 | - | 0.004 ± 0.001 | 0.006 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.558 ± 0.116 | - | 0.433 ± 0.024 | 0.213 ± 0.040 | 0.531 ± 0.072 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.010 ± 0.003 | - | 0.013 ± 0.002 | 0.011 ± 0.000 | 0.027 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.034 ± 0.011 | - | 0.032 ± 0.000 | 0.023 ± 0.000 | 0.142 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x2x2` | 0.072 ± 0.001 | - | 0.073 ± 0.002 | 0.149 ± 0.001 | 0.424 ± 0.067 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x4x4` | 0.165 ± 0.001 | - | 0.166 ± 0.001 | 0.244 ± 0.034 | 0.224 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x8x8` | 0.431 ± 0.011 | - | 0.434 ± 0.012 | 0.489 ± 0.056 | 0.510 ± 0.168 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x128x128` | 0.133 ± 0.014 | - | 0.132 ± 0.003 | 0.067 ± 0.001 | 0.133 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x32x32` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.071 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x64x24` | 0.019 ± 0.006 | - | 0.024 ± 0.001 | 0.013 ± 0.004 | 0.053 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.013 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | 0.072 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.009 ± 0.002 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.002 | 0.108 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x128x128` | 1.046 ± 0.024 | - | 1.078 ± 0.055 | 0.485 ± 0.005 | 0.712 ± 0.078 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.002 | 0.013 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x32x32` | 0.053 ± 0.001 | - | 0.058 ± 0.004 | 0.042 ± 0.002 | 0.094 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.002 | 0.048 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.062 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.072 ± 0.011 | - | 0.075 ± 0.004 | 0.319 ± 0.033 | 0.371 ± 0.054 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.187 ± 0.051 | - | 0.178 ± 0.019 | 0.289 ± 0.043 | 0.409 ± 0.422 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.481 ± 0.168 | - | 0.527 ± 0.076 | 0.605 ± 0.524 | 0.841 ± 0.323 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.389 ± 0.085 | - | 0.209 ± 0.029 | 0.085 ± 0.009 | 0.172 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | 0.082 ± 0.097 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.008 ± 0.000 | - | 0.025 ± 0.000 | 0.030 ± 0.049 | 0.054 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.091 ± 0.043 | 0.037 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.011 ± 0.003 | - | 0.013 ± 0.001 | 0.048 ± 0.019 | 0.077 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.055 ± 0.209 | 0.037 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.120 ± 0.086 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.001 | 0.095 ± 0.019 | 0.019 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.023 ± 0.005 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.118 ± 0.049 | 0.034 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.117 ± 0.060 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.022 ± 0.004 | 0.113 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.723 ± 0.232 | - | 0.578 ± 0.015 | 0.767 ± 0.278 | 0.814 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | 0.183 ± 0.036 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.057 ± 0.005 | - | 0.058 ± 0.007 | 0.058 ± 0.007 | 0.192 ± 0.100 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.201 ± 0.311 | 0.054 ± 0.054 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.007 ± 0.001 | - | 0.006 ± 0.000 | 0.030 ± 0.035 | 0.064 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x2x2` | 0.148 ± 0.001 | - | 0.150 ± 0.000 | 0.311 ± 0.028 | 0.512 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x4x4` | 0.355 ± 0.009 | - | 0.360 ± 0.025 | 1.129 ± 0.520 | 0.909 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x8x8` | 0.989 ± 0.034 | - | 1.018 ± 0.031 | 1.382 ± 0.108 | 1.800 ± 0.127 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x128x128` | 0.397 ± 0.013 | - | 0.404 ± 0.041 | 0.361 ± 0.058 | 0.476 ± 0.076 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x32x32` | 0.020 ± 0.000 | - | 0.021 ± 0.000 | 0.014 ± 0.000 | 0.093 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x64x24` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | 0.023 ± 0.008 | 0.061 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.014 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.020 ± 0.001 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.023 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x128x128` | 3.203 ± 0.027 | - | 3.252 ± 0.134 | 2.963 ± 0.136 | 3.147 ± 0.249 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x32x32` | 0.150 ± 0.001 | - | 0.151 ± 0.001 | 0.093 ± 0.005 | 0.203 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.036 ± 0.000 | 0.023 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.152 ± 0.016 | - | 0.162 ± 0.042 | 0.730 ± 0.582 | 0.496 ± 0.176 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.399 ± 0.038 | - | 0.402 ± 0.038 | 0.604 ± 0.018 | 0.697 ± 0.108 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.521 ± 0.016 | - | 0.521 ± 0.005 | 1.371 ± 0.048 | 1.407 ± 0.175 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.367 ± 0.001 | - | 0.391 ± 0.032 | 0.397 ± 0.022 | 0.471 ± 0.107 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.030 ± 0.095 | 0.012 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.020 ± 0.000 | - | 0.021 ± 0.000 | 0.039 ± 0.009 | 0.175 ± 0.144 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | 0.049 ± 0.027 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.023 ± 0.001 | - | 0.024 ± 0.000 | 0.073 ± 0.044 | 0.092 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.007 ± 0.009 | - | 0.004 ± 0.000 | 0.034 ± 0.028 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.056 ± 0.026 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | 0.058 ± 0.031 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.032 ± 0.030 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.005 ± 0.001 | - | 0.003 ± 0.000 | 0.051 ± 0.016 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.032 ± 0.029 | 0.015 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.001 | 0.034 ± 0.033 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 2.610 ± 0.347 | - | 2.571 ± 0.280 | 3.003 ± 0.183 | 2.283 ± 0.382 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.004 | 0.081 ± 0.016 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.139 ± 0.001 | - | 0.141 ± 0.009 | 0.146 ± 0.001 | 0.400 ± 0.069 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.036 ± 0.027 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.012 ± 0.002 | - | 0.012 ± 0.003 | 0.038 ± 0.006 | 0.026 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.100 ± 0.001 | - | 0.077 ± 0.006 | 0.113 ± 0.007 | 0.170 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.150 ± 0.001 | - | 0.134 ± 0.002 | 0.180 ± 0.012 | 0.263 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.362 ± 0.030 | - | 0.349 ± 0.008 | 0.375 ± 0.051 | 0.476 ± 0.080 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x128x128,rhs=1` | 0.085 ± 0.001 | - | 0.088 ± 0.001 | 0.066 ± 0.011 | 0.238 ± 0.116 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x2x2,rhs=1` | 0.001 ± 0.000 | - | 0.006 ± 0.017 | 0.010 ± 0.002 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x32x32,rhs=1` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.084 ± 0.171 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x4x4,rhs=1` | 0.001 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.006 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.003 | 0.056 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.043 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x128x128,rhs=1` | 0.652 ± 0.015 | - | 0.676 ± 0.012 | 0.443 ± 0.297 | 0.607 ± 0.203 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.003 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x32x32,rhs=1` | 0.034 ± 0.000 | - | 0.039 ± 0.000 | 0.043 ± 0.007 | 0.085 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.002 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.002 | 0.012 ± 0.003 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.101 ± 0.011 | - | 0.077 ± 0.007 | 0.168 ± 0.017 | 0.180 ± 0.171 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.157 ± 0.030 | - | 0.362 ± 0.019 | 0.245 ± 0.051 | 0.275 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.317 ± 0.039 | - | 0.565 ± 0.011 | 0.464 ± 0.047 | 0.650 ± 0.149 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.167 ± 0.060 | - | 0.203 ± 0.063 | 0.065 ± 0.001 | 0.198 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.007 | 0.010 ± 0.001 | 0.009 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.000 | 0.071 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.006 ± 0.001 | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.005 ± 0.000 | - | 0.015 ± 0.005 | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.005 ± 0.000 | - | 0.014 ± 0.001 | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.001 | 0.011 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.005 ± 0.000 | - | 0.015 ± 0.001 | 0.010 ± 0.000 | 0.010 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.008 ± 0.001 | - | 0.006 ± 0.001 | 0.011 ± 0.000 | 0.021 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.368 ± 0.032 | - | 0.439 ± 0.307 | 0.483 ± 0.059 | 1.235 ± 0.249 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.006 ± 0.000 | - | 0.016 ± 0.002 | 0.040 ± 0.033 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.035 ± 0.039 | - | 0.040 ± 0.000 | 0.108 ± 0.049 | 0.151 ± 0.075 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.007 ± 0.000 | - | 0.006 ± 0.000 | 0.035 ± 0.015 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.005 ± 0.001 | - | 0.007 ± 0.000 | 0.024 ± 0.013 | 0.045 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x2x2` | 0.755 ± 0.019 | - | 0.697 ± 0.018 | 1.265 ± 0.054 | 2.996 ± 0.149 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x4x4` | 2.863 ± 0.118 | - | 2.774 ± 0.303 | 4.735 ± 4.107 | 6.099 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x8x8` | 10.315 ± 0.291 | - | 9.184 ± 0.934 | 16.753 ± 2.167 | 17.040 ± 0.099 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x128x128` | 4.632 ± 0.128 | - | 4.644 ± 0.049 | 4.858 ± 0.209 | 5.564 ± 0.969 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.023 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x32x32` | 0.143 ± 0.010 | - | 0.153 ± 0.020 | 0.185 ± 0.009 | 0.355 ± 0.577 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.003 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x64x24` | 0.141 ± 0.015 | - | 0.139 ± 0.023 | 0.173 ± 0.004 | 0.235 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x8x8` | 0.010 ± 0.003 | - | 0.011 ± 0.000 | 0.022 ± 0.005 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.029 ± 0.001 | 0.023 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.003 | 0.018 ± 0.005 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x8x8` | 0.032 ± 0.005 | - | 0.028 ± 0.006 | 0.057 ± 0.009 | 0.063 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.035 ± 0.016 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.003 | 0.025 ± 0.005 | 0.036 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x8x8` | 0.036 ± 0.005 | - | 0.035 ± 0.004 | 0.076 ± 0.002 | 0.098 ± 0.071 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x128x128` | 37.297 ± 0.625 | - | 44.053 ± 8.341 | 37.150 ± 0.822 | 47.276 ± 3.165 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.044 ± 0.003 | 0.036 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x32x32` | 1.126 ± 0.041 | - | 1.149 ± 0.066 | 1.452 ± 0.023 | 1.702 ± 0.064 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x4x4` | 0.023 ± 0.000 | - | 0.023 ± 0.000 | 0.040 ± 0.009 | 0.059 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x8x8` | 0.070 ± 0.010 | - | 0.075 ± 0.007 | 0.141 ± 0.017 | 0.307 ± 0.073 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 1.234 ± 1.020 | - | 0.862 ± 1.054 | 1.119 ± 0.038 | 3.156 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 2.160 ± 0.867 | - | 1.807 ± 1.439 | 4.186 ± 0.201 | 5.337 ± 0.989 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 5.107 ± 1.647 | - | 8.561 ± 3.851 | 15.021 ± 0.819 | 11.968 ± 5.730 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 7.940 ± 3.448 | - | 5.944 ± 3.475 | 4.583 ± 1.510 | 5.707 ± 0.435 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.006 ± 0.004 | - | 0.005 ± 0.001 | 0.009 ± 0.016 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.167 ± 0.063 | - | 0.173 ± 0.082 | 0.177 ± 0.004 | 0.401 ± 0.187 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.011 ± 0.000 | - | 0.016 ± 0.001 | 0.010 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.151 ± 0.011 | - | 0.150 ± 0.017 | 0.184 ± 0.019 | 0.347 ± 0.152 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.025 ± 0.001 | - | 0.031 ± 0.001 | 0.021 ± 0.001 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.028 ± 0.019 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.021 ± 0.005 | - | 0.013 ± 0.002 | 0.018 ± 0.000 | 0.036 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.064 ± 0.001 | - | 0.067 ± 0.001 | 0.047 ± 0.001 | 0.064 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.035 ± 0.017 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.015 ± 0.004 | - | 0.013 ± 0.002 | 0.022 ± 0.000 | 0.044 ± 0.155 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.082 ± 0.001 | - | 0.085 ± 0.001 | 0.064 ± 0.003 | 0.084 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 28.088 ± 11.410 | - | 30.999 ± 10.664 | 44.291 ± 13.865 | 24.469 ± 3.925 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.009 ± 0.001 | - | 0.010 ± 0.002 | 0.016 ± 0.001 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 1.325 ± 1.445 | - | 1.020 ± 0.489 | 1.400 ± 0.105 | 1.188 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.027 ± 0.005 | - | 0.023 ± 0.000 | 0.037 ± 0.005 | 0.060 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.083 ± 0.085 | - | 0.069 ± 0.011 | 0.117 ± 0.001 | 0.242 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x2x2` | 0.584 ± 0.161 | - | 0.526 ± 0.061 | 0.583 ± 0.023 | 1.946 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x4x4` | 2.217 ± 0.117 | - | 2.140 ± 0.079 | 2.960 ± 1.595 | 4.183 ± 0.059 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x8x8` | 7.449 ± 0.468 | - | 7.875 ± 0.605 | 11.036 ± 0.699 | 12.164 ± 0.374 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x128x128` | 2.051 ± 0.043 | - | 2.017 ± 0.087 | 1.583 ± 0.136 | 1.656 ± 0.058 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | 0.007 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x32x32` | 0.109 ± 0.009 | - | 0.105 ± 0.010 | 0.126 ± 0.009 | 0.183 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x64x24` | 0.075 ± 0.001 | - | 0.077 ± 0.002 | 0.107 ± 0.010 | 0.165 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.019 ± 0.002 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.003 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.003 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x8x8` | 0.021 ± 0.000 | - | 0.023 ± 0.000 | 0.033 ± 0.001 | 0.045 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.001 | 0.009 ± 0.002 | 0.021 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.004 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x8x8` | 0.028 ± 0.000 | - | 0.029 ± 0.000 | 0.044 ± 0.001 | 0.059 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x128x128` | 16.545 ± 2.529 | - | 16.126 ± 0.848 | 17.683 ± 6.933 | 12.937 ± 0.720 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.002 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x32x32` | 0.850 ± 0.040 | - | 0.842 ± 0.047 | 1.015 ± 0.060 | 1.056 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x4x4` | 0.018 ± 0.000 | - | 0.019 ± 0.000 | 0.028 ± 0.006 | 0.048 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x8x8` | 0.062 ± 0.010 | - | 0.057 ± 0.000 | 0.090 ± 0.009 | 0.142 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.821 ± 0.776 | - | 0.704 ± 0.315 | 0.692 ± 0.047 | 2.600 ± 0.180 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 2.409 ± 1.024 | - | 2.511 ± 1.067 | 2.971 ± 0.051 | 3.081 ± 0.877 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 4.531 ± 3.325 | - | 4.349 ± 2.076 | 11.709 ± 0.912 | 7.832 ± 3.681 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 2.451 ± 0.899 | - | 2.520 ± 0.389 | 1.517 ± 0.166 | 1.950 ± 0.269 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.009 ± 0.007 | 0.047 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.105 ± 0.003 | - | 0.109 ± 0.008 | 0.120 ± 0.002 | 0.270 ± 0.077 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.002 | 0.009 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.085 ± 0.171 | - | 0.156 ± 0.071 | 0.110 ± 0.037 | 0.409 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.017 ± 0.003 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.020 ± 0.005 | 0.051 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.002 | 0.014 ± 0.000 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.024 ± 0.006 | - | 0.028 ± 0.002 | 0.034 ± 0.003 | 0.045 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.017 | 0.020 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.013 ± 0.003 | 0.017 ± 0.000 | 0.029 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.029 ± 0.002 | - | 0.033 ± 0.007 | 0.044 ± 0.004 | 0.163 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 11.595 ± 4.942 | - | 9.055 ± 2.911 | 10.867 ± 0.048 | 8.587 ± 3.225 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.001 | 0.048 ± 0.074 | 0.062 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 0.728 ± 0.153 | - | 0.721 ± 0.192 | 0.958 ± 0.030 | 1.479 ± 0.423 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.018 ± 0.005 | - | 0.019 ± 0.000 | 0.028 ± 0.000 | 0.049 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.059 ± 0.008 | - | 0.058 ± 0.009 | 0.088 ± 0.006 | 0.163 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x2x2` | 0.321 ± 0.020 | - | unsupported | 0.227 ± 0.024 | 1.408 ± 0.067 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x4x4` | 1.539 ± 0.097 | - | unsupported | 1.508 ± 0.780 | 2.858 ± 0.335 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x8x8` | 4.317 ± 0.146 | - | unsupported | 4.128 ± 0.289 | 6.609 ± 5.488 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x128x128` | 1.204 ± 0.035 | - | unsupported | 0.791 ± 0.048 | 0.805 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | unsupported | 0.006 ± 0.001 | 0.062 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x32x32` | 0.046 ± 0.000 | - | unsupported | 0.042 ± 0.003 | 0.048 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x64x24` | 0.036 ± 0.001 | - | unsupported | 0.039 ± 0.007 | 0.042 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | unsupported | 0.009 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | 0.007 ± 0.001 | 0.037 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x8x8` | 0.013 ± 0.000 | - | unsupported | 0.016 ± 0.001 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x8x8` | 0.017 ± 0.003 | - | unsupported | 0.020 ± 0.000 | 0.030 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x128x128` | 9.600 ± 0.138 | - | unsupported | 6.559 ± 0.360 | 8.397 ± 6.179 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x32x32` | 0.355 ± 0.010 | - | unsupported | 0.330 ± 0.026 | 0.324 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | unsupported | 0.015 ± 0.000 | 0.031 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x8x8` | 0.033 ± 0.000 | - | unsupported | 0.041 ± 0.007 | 0.048 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.373 ± 0.029 | - | unsupported | 0.242 ± 0.052 | 1.389 ± 0.814 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 1.510 ± 0.143 | - | unsupported | 1.491 ± 0.071 | 1.825 ± 0.356 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 2.499 ± 0.070 | - | unsupported | 5.202 ± 1.285 | 3.285 ± 0.701 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 1.371 ± 0.033 | - | unsupported | 0.761 ± 0.059 | 1.075 ± 0.147 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.002 ± 0.001 | - | unsupported | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.049 ± 0.012 | - | unsupported | 0.050 ± 0.008 | 0.047 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.003 ± 0.001 | - | unsupported | 0.008 ± 0.001 | 0.020 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.037 ± 0.000 | - | unsupported | 0.043 ± 0.002 | 0.104 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.002 ± 0.001 | - | unsupported | 0.007 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | 0.010 ± 0.003 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.013 ± 0.000 | - | unsupported | 0.016 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.008 ± 0.001 | - | unsupported | 0.010 ± 0.003 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.018 ± 0.004 | - | unsupported | 0.025 ± 0.005 | 0.075 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 10.002 ± 8.793 | - | unsupported | 7.475 ± 1.251 | 4.352 ± 0.915 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.024 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.252 ± 0.025 | - | unsupported | 0.273 ± 0.025 | 0.384 ± 0.180 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.015 ± 0.001 | - | unsupported | 0.017 ± 0.004 | 0.075 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.034 ± 0.006 | - | unsupported | 0.039 ± 0.006 | 0.123 ± 0.012 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x16x16,rhs=1` | 0.742 ± 0.012 | - | unsupported | 0.971 ± 0.126 | 1.052 ± 0.066 | 3.588 ± 2.490 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x2x2,rhs=1` | 0.055 ± 0.001 | - | unsupported | 0.088 ± 0.030 | 0.165 ± 0.033 | 0.158 ± 0.084 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x4x4,rhs=1` | 0.099 ± 0.000 | - | unsupported | 0.137 ± 0.009 | 0.197 ± 0.078 | 0.155 ± 0.026 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x8x8,rhs=1` | 0.205 ± 0.011 | - | unsupported | 0.287 ± 0.028 | 0.346 ± 0.005 | 0.801 ± 0.072 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.619 ± 0.452 | - | unsupported | 0.700 ± 0.127 | 0.609 ± 0.017 | 2.908 ± 1.537 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.071 ± 0.013 | - | unsupported | 0.203 ± 0.043 | 0.145 ± 0.038 | 0.072 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.113 ± 0.017 | - | unsupported | 0.197 ± 0.017 | 0.211 ± 0.021 | 0.246 ± 0.046 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.210 ± 0.018 | - | unsupported | 0.314 ± 0.043 | 0.332 ± 0.103 | 0.912 ± 0.796 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.424 ± 0.008 | - | unsupported | 0.220 ± 0.030 | 0.597 ± 0.223 | 0.506 ± 0.057 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.032 ± 0.000 | - | unsupported | 0.043 ± 0.002 | 0.102 ± 0.019 | 0.060 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.042 ± 0.000 | - | unsupported | 0.050 ± 0.001 | 0.111 ± 0.020 | 0.085 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.128 ± 0.001 | - | unsupported | 0.081 ± 0.013 | 0.318 ± 0.146 | 0.216 ± 0.015 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.435 ± 0.090 | - | unsupported | 0.191 ± 0.009 | 0.695 ± 0.045 | 0.617 ± 0.132 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.038 ± 0.004 | - | unsupported | 0.049 ± 0.019 | 0.080 ± 0.018 | 0.067 ± 0.048 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.051 ± 0.003 | - | unsupported | 0.057 ± 0.014 | 0.081 ± 0.002 | 0.096 ± 0.013 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.154 ± 0.012 | - | unsupported | 0.092 ± 0.015 | 0.192 ± 0.037 | 0.270 ± 0.069 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.193 ± 0.002 | - | 0.348 ± 0.200 | 0.143 ± 0.038 | 0.182 ± 0.004 | 0.247 ± 0.017 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.021 ± 0.000 | - | 0.023 ± 0.002 | 0.094 ± 0.014 | 0.026 ± 0.003 | 0.038 ± 0.005 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.025 ± 0.000 | - | 0.028 ± 0.000 | 0.110 ± 0.121 | 0.031 ± 0.002 | 0.044 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.063 ± 0.002 | - | 0.064 ± 0.000 | 0.060 ± 0.149 | 0.059 ± 0.003 | 0.102 ± 0.008 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.218 ± 0.117 | - | 0.222 ± 0.034 | 0.105 ± 0.013 | 0.337 ± 0.111 | 0.261 ± 0.027 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.025 ± 0.005 | - | 0.024 ± 0.008 | 0.045 ± 0.014 | 0.027 ± 0.009 | 0.044 ± 0.004 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.032 ± 0.004 | - | 0.034 ± 0.003 | 0.027 ± 0.015 | 0.034 ± 0.006 | 0.052 ± 0.009 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.089 ± 0.045 | - | 0.097 ± 0.052 | 0.059 ± 0.007 | 0.081 ± 0.015 | 0.139 ± 0.018 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 1 | `1536x1536` | 48.696 ± 7.837 | - | 50.000 ± 3.004 | 25.098 ± 0.270 | 21.528 ± 12.625 | 46.011 ± 21.079 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 31.454 ± 4.508 | - | 31.911 ± 7.487 | 18.500 ± 1.602 | 13.742 ± 14.543 | 384.741 ± 27.535 | - |
| cpu/linalg_uncovered | `det` | f64 | 1 | `1024x1024` | 24.751 ± 1.570 | - | 21.038 ± 0.502 | 7.500 ± 0.737 | 9.788 ± 0.267 | 28.900 ± 8.983 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 25.065 ± 4.220 | - | 21.627 ± 4.097 | 7.354 ± 0.185 | 7.557 ± 0.285 | 251.435 ± 43.045 | - |
| cpu/linalg_uncovered | `eig` | f64 | 1 | `160x160` | 7.038 ± 2.138 | - | 6.929 ± 0.277 | 7.061 ± 0.252 | 8.432 ± 4.038 | 10.165 ± 2.440 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 9.468 ± 0.461 | - | 10.360 ± 2.693 | 7.448 ± 1.101 | 8.467 ± 0.298 | 310.095 ± 25.753 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 1 | `192x192` | 8.278 ± 2.430 | - | 8.257 ± 2.521 | 7.860 ± 0.192 | 7.467 ± 0.113 | 8.786 ± 0.598 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 13.413 ± 2.041 | - | 18.102 ± 1.322 | 7.786 ± 0.718 | 6.868 ± 0.106 | 329.652 ± 343.254 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 1 | `512x512` | 21.694 ± 3.783 | - | 23.423 ± 3.787 | 21.846 ± 0.572 | 28.965 ± 1.468 | 14.081 ± 2.249 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 24.527 ± 5.433 | - | 22.680 ± 4.319 | 20.253 ± 0.453 | 24.882 ± 0.684 | 643.361 ± 63.948 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `256x128` | 0.336 ± 0.013 | 0.351 ± 0.011 | unsupported | 0.321 ± 0.006 | 0.364 ± 0.013 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `768x384` | 7.277 ± 1.139 | 7.143 ± 1.301 | unsupported | 3.964 ± 0.141 | 4.640 ± 0.138 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.901 ± 0.303 | 1.131 ± 0.399 | unsupported | 0.329 ± 0.030 | 0.369 ± 0.063 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 11.910 ± 2.948 | 9.614 ± 1.017 | unsupported | 3.884 ± 0.349 | 4.436 ± 0.993 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 1 | `768x768` | 38.501 ± 5.774 | - | 38.602 ± 3.788 | 10.094 ± 0.351 | 10.120 ± 0.486 | 35.529 ± 5.072 | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 29.565 ± 2.325 | - | 36.606 ± 9.685 | 9.735 ± 0.897 | 8.175 ± 1.158 | 391.517 ± 30.233 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 1 | `768x384,rhs=16` | - | 19.889 ± 4.340 | 19.977 ± 1.885 | 5.362 ± 0.359 | 31.489 ± 1.799 | 14.160 ± 13.387 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 29.658 ± 19.781 | 23.543 ± 3.290 | 5.490 ± 0.420 | 30.534 ± 2.145 | 165.094 ± 56.369 | - |
| cpu/linalg_uncovered | `lu` | f64 | 1 | `1024x1024` | 24.490 ± 0.566 | - | 26.835 ± 1.760 | 15.682 ± 6.401 | 13.925 ± 0.562 | 45.813 ± 37.819 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 33.377 ± 9.494 | - | 34.618 ± 11.244 | 11.769 ± 0.860 | 7.974 ± 1.002 | 281.952 ± 153.833 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 1 | `2048x2048` | 0.816 ± 0.044 | - | 0.760 ± 0.019 | 2.314 ± 0.218 | 7.396 ± 1.968 | 6.146 ± 0.593 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 0.983 ± 0.739 | - | 0.795 ± 0.030 | 2.512 ± 0.263 | 3.512 ± 0.142 | 8.466 ± 6.416 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 1 | `512x256` | 17.668 ± 0.387 | - | 18.079 ± 2.050 | 12.114 ± 0.401 | 12.898 ± 0.177 | 33.244 ± 26.457 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 19.351 ± 4.874 | - | 24.660 ± 17.290 | 11.053 ± 0.742 | 11.018 ± 1.119 | 1027.208 ± 53.320 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 1 | `512x256` | 17.407 ± 0.946 | - | 17.037 ± 0.963 | 12.537 ± 0.921 | 13.411 ± 0.539 | 41.804 ± 11.199 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 27.874 ± 11.953 | - | 26.513 ± 10.520 | 10.815 ± 0.384 | 11.149 ± 0.357 | 1126.826 ± 322.608 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `256x128` | 1.123 ± 0.063 | 1.230 ± 0.304 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `768x384` | 34.615 ± 10.200 | 29.857 ± 1.929 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 1.593 ± 0.682 | 1.573 ± 0.606 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 31.108 ± 3.835 | 38.027 ± 11.391 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `256x128` | 1.165 ± 0.068 | 1.184 ± 0.082 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `768x384` | 28.985 ± 2.884 | 33.315 ± 5.012 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 1.795 ± 0.469 | 1.944 ± 0.843 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 30.219 ± 3.193 | 26.305 ± 4.556 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 1 | `1024x1024` | 24.903 ± 1.546 | - | 21.995 ± 2.131 | 7.869 ± 0.437 | 10.089 ± 0.666 | 23.471 ± 3.362 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 24.172 ± 4.609 | - | 19.396 ± 0.835 | 7.402 ± 0.386 | 7.407 ± 0.653 | 366.931 ± 289.262 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 1 | `768x384` | - | 61.100 ± 1.340 | 60.564 ± 3.082 | 37.593 ± 4.320 | 35.196 ± 0.365 | 75.107 ± 8.683 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 104.393 ± 37.639 | 78.218 ± 19.397 | 32.257 ± 7.857 | 32.320 ± 1.149 | 1740.284 ± 75.646 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 1 | `4096x4096,rhs=64` | 38.002 ± 0.443 | - | 37.035 ± 1.099 | 13.553 ± 1.403 | 69.319 ± 2.989 | 41.114 ± 8.158 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 35.110 ± 8.620 | - | 34.909 ± 4.196 | 12.570 ± 0.402 | 41.820 ± 1.485 | 26.330 ± 2.753 | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | 0.178 ± 0.032 | 0.187 ± 0.024 | unsupported | 0.054 ± 0.027 | 0.037 ± 0.108 | - | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | 2.794 ± 0.478 | 2.807 ± 0.104 | unsupported | 0.949 ± 1.410 | 0.531 ± 0.495 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.199 ± 0.027 | 0.186 ± 0.012 | unsupported | 0.102 ± 0.042 | 0.101 ± 0.037 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 1.610 ± 0.110 | 1.528 ± 0.098 | unsupported | 0.650 ± 0.261 | 0.671 ± 0.656 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | 0.079 ± 0.000 | 0.080 ± 0.001 | unsupported | 0.092 ± 0.021 | 0.295 ± 0.083 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | 1.626 ± 0.457 | 1.313 ± 0.129 | unsupported | 1.498 ± 0.081 | 2.346 ± 0.051 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.054 ± 0.002 | 0.055 ± 0.009 | unsupported | 0.093 ± 0.016 | 0.237 ± 0.084 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 0.635 ± 0.014 | 0.735 ± 0.134 | unsupported | 0.768 ± 0.297 | 1.368 ± 0.204 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | 0.273 ± 0.021 | 0.269 ± 0.005 | unsupported | 0.330 ± 0.108 | 0.124 ± 0.074 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | 4.274 ± 0.135 | 4.252 ± 0.069 | unsupported | 5.207 ± 0.641 | 0.903 ± 0.014 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.167 ± 0.004 | 0.175 ± 0.022 | unsupported | 0.182 ± 0.015 | 0.071 ± 0.011 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 2.381 ± 0.341 | 2.067 ± 0.062 | unsupported | 2.863 ± 0.655 | 0.686 ± 0.595 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `1024x64` | 0.048 ± 0.001 | 0.060 ± 0.000 | unsupported | 0.048 ± 0.015 | 0.122 ± 0.039 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `4096x256` | 0.650 ± 0.049 | 0.648 ± 0.145 | unsupported | 0.556 ± 0.017 | 0.767 ± 0.087 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.046 ± 0.004 | 0.063 ± 0.002 | unsupported | 0.081 ± 0.056 | 0.103 ± 0.038 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 1.525 ± 0.557 | 1.097 ± 1.135 | unsupported | 0.302 ± 0.006 | 0.631 ± 0.192 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `1024x64` | 0.093 ± 0.002 | 0.107 ± 0.052 | unsupported | 0.092 ± 0.010 | 0.209 ± 0.100 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `4096x256` | 1.696 ± 0.381 | 1.367 ± 0.113 | unsupported | 1.485 ± 0.058 | 1.191 ± 0.026 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.097 ± 0.005 | 0.109 ± 0.005 | unsupported | 0.125 ± 0.069 | 0.180 ± 0.114 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 1.016 ± 0.083 | 1.059 ± 0.084 | unsupported | 0.723 ± 0.053 | 1.057 ± 0.578 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `1024x64` | 0.126 ± 0.007 | 0.141 ± 0.004 | unsupported | unsupported | 0.268 ± 0.113 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `4096x256` | 1.937 ± 0.256 | 1.973 ± 0.098 | unsupported | unsupported | 1.650 ± 0.094 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.133 ± 0.012 | 0.134 ± 0.007 | unsupported | unsupported | 0.219 ± 0.150 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 1.232 ± 0.013 | 1.248 ± 0.028 | unsupported | unsupported | 1.928 ± 0.107 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `1024x64` | 0.012 ± 0.001 | 0.014 ± 0.000 | unsupported | 0.008 ± 0.005 | 0.086 ± 0.053 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `4096x256` | 0.107 ± 0.004 | 0.108 ± 0.005 | unsupported | 0.062 ± 0.010 | 0.237 ± 0.011 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.015 ± 0.004 | 0.017 ± 0.003 | unsupported | 0.041 ± 0.011 | 0.093 ± 0.015 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.096 ± 0.014 | 0.092 ± 0.004 | unsupported | 0.089 ± 0.029 | 0.367 ± 0.072 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `1024x64` | 0.027 ± 0.001 | 0.037 ± 0.002 | unsupported | 0.027 ± 0.003 | 0.132 ± 0.017 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `4096x256` | 0.341 ± 0.006 | 0.364 ± 0.083 | unsupported | 0.369 ± 0.037 | 0.638 ± 0.033 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.025 ± 0.002 | 0.035 ± 0.004 | unsupported | 0.135 ± 0.023 | 0.112 ± 0.029 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 0.373 ± 0.018 | 0.405 ± 0.014 | unsupported | 0.290 ± 0.028 | 0.754 ± 0.053 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | 0.050 ± 0.005 | 0.050 ± 0.003 | unsupported | 0.078 ± 0.000 | 0.090 ± 0.018 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | 0.772 ± 0.006 | 0.771 ± 0.007 | unsupported | 1.289 ± 0.064 | 0.821 ± 0.285 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.029 ± 0.001 | 0.030 ± 0.004 | unsupported | 0.094 ± 0.029 | 0.160 ± 0.028 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.422 ± 0.021 | 0.433 ± 0.065 | unsupported | 0.691 ± 0.017 | 0.857 ± 0.573 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | 0.055 ± 0.006 | 0.054 ± 0.003 | unsupported | 0.079 ± 0.001 | 0.089 ± 0.006 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | 0.802 ± 0.004 | 0.803 ± 0.007 | unsupported | 1.285 ± 0.350 | 0.934 ± 0.044 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.033 ± 0.021 | 0.047 ± 0.034 | unsupported | 0.082 ± 0.003 | 0.177 ± 0.016 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 0.683 ± 0.092 | 0.437 ± 0.008 | unsupported | 0.680 ± 0.022 | 1.231 ± 0.342 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `1024x64` | 0.090 ± 0.002 | 0.101 ± 0.002 | unsupported | 0.101 ± 0.052 | 0.200 ± 0.092 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `4096x256` | 1.241 ± 0.030 | 1.505 ± 0.594 | unsupported | 1.820 ± 0.407 | 1.180 ± 0.041 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.096 ± 0.007 | 0.123 ± 0.052 | unsupported | 0.104 ± 0.048 | 0.239 ± 0.138 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 1.238 ± 0.383 | 1.427 ± 0.851 | unsupported | 0.919 ± 0.083 | 1.165 ± 0.149 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | 0.227 ± 0.009 | 0.224 ± 0.006 | unsupported | 0.300 ± 0.065 | 0.384 ± 0.052 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | 3.517 ± 0.025 | 3.689 ± 0.183 | unsupported | 5.656 ± 1.633 | 4.558 ± 0.309 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.151 ± 0.028 | 0.147 ± 0.014 | unsupported | 0.228 ± 0.040 | 0.352 ± 0.165 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 1.736 ± 0.028 | 1.944 ± 0.254 | unsupported | 2.476 ± 0.243 | 3.361 ± 1.859 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `1024x64` | 0.546 ± 0.017 | 0.664 ± 0.019 | unsupported | 0.121 ± 0.009 | 0.172 ± 0.027 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `4096x256` | 10.008 ± 0.336 | 11.223 ± 2.608 | unsupported | 2.243 ± 0.098 | 1.433 ± 0.314 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 0.711 ± 0.116 | 0.705 ± 0.166 | unsupported | 0.139 ± 0.014 | 0.133 ± 0.061 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 9.769 ± 2.213 | 8.575 ± 2.793 | unsupported | 1.086 ± 0.089 | 1.026 ± 0.352 | - | - |
| cpu/output_reuse | `add_into` | f64 | 1 | `33554432` | 18.893 ± 2.742 | - | unsupported | 21.364 ± 4.215 | - | 20.360 ± 4.304 | 28.052 ± 6.932 |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 20.288 ± 1.598 | - | unsupported | 18.142 ± 1.503 | - | 19.993 ± 4.533 | 21.520 ± 1.811 |
| cpu/output_reuse | `conj_into` | c64 | 1 | `16777216` | 12.559 ± 1.074 | - | unsupported | 11.827 ± 1.086 | - | 14.710 ± 1.375 | 16.173 ± 4.961 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 12.110 ± 1.633 | - | unsupported | 11.919 ± 1.389 | - | 11.630 ± 0.815 | 13.980 ± 4.986 |
| cpu/output_reuse | `copy_read_into` | f64 | 1 | `33554432` | 12.770 ± 0.534 | - | unsupported | 11.761 ± 1.554 | - | 13.412 ± 1.945 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 12.829 ± 1.037 | - | unsupported | 12.870 ± 2.160 | - | 12.690 ± 2.351 | - |
| cpu/output_reuse | `div_into` | f64 | 1 | `33554432` | 19.065 ± 3.653 | - | unsupported | 18.848 ± 1.821 | - | 27.162 ± 15.787 | 26.594 ± 7.027 |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 23.855 ± 6.017 | - | unsupported | 20.392 ± 1.420 | - | 18.985 ± 5.322 | 19.413 ± 1.674 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 1 | `1024x1024` | 54.696 ± 5.517 | - | unsupported | 11.113 ± 0.676 | - | 51.641 ± 3.746 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 27.715 ± 5.019 | - | unsupported | 12.425 ± 1.284 | - | 29.253 ± 8.560 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 1 | `1024x1024` | 52.719 ± 2.502 | - | unsupported | 12.076 ± 1.016 | - | 54.980 ± 16.162 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 29.706 ± 4.145 | - | unsupported | 11.166 ± 1.572 | - | 62.549 ± 21.052 | - |
| cpu/output_reuse | `mul_into` | f64 | 1 | `33554432` | 19.843 ± 3.676 | - | unsupported | 18.695 ± 0.693 | - | 19.681 ± 1.113 | 21.131 ± 3.909 |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 19.106 ± 2.051 | - | unsupported | 17.222 ± 1.103 | - | 19.924 ± 9.824 | 20.925 ± 3.553 |
| cpu/output_reuse | `neg_into` | f64 | 1 | `33554432` | 11.723 ± 0.302 | - | unsupported | 11.674 ± 1.183 | - | 15.300 ± 3.124 | 18.958 ± 1.782 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 12.809 ± 2.529 | - | unsupported | 12.077 ± 2.792 | - | 11.163 ± 0.673 | 13.251 ± 2.182 |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `256x256,rhs=16` | 0.541 ± 0.010 | unsupported | unsupported | 0.276 ± 0.013 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `768x768,rhs=16` | 10.836 ± 2.977 | unsupported | unsupported | 3.810 ± 0.188 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 1.070 ± 0.121 | unsupported | unsupported | 0.289 ± 0.155 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 12.785 ± 2.288 | unsupported | unsupported | 3.408 ± 0.509 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 1 | `33554432` | 18.862 ± 0.755 | - | unsupported | 19.352 ± 2.489 | - | 20.040 ± 6.039 | 20.766 ± 1.343 |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 20.921 ± 1.482 | - | unsupported | 20.553 ± 6.089 | - | 21.926 ± 4.819 | 20.246 ± 1.910 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 1 | `8192x1 -> 8192x4096` | 8.572 ± 0.965 | - | 0.001 ± 0.000 | 8.716 ± 3.538 | 5.537 ± 0.339 | 20.642 ± 18.283 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 12.232 ± 1.823 | - | 0.002 ± 0.022 | 7.982 ± 1.564 | 8.088 ± 2.039 | 14.222 ± 12.275 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 1 | `33554432` | 9.605 ± 0.537 | - | 10.913 ± 3.359 | 9.511 ± 0.424 | 9.782 ± 0.289 | 10.786 ± 7.864 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 10.477 ± 1.067 | - | 11.495 ± 2.996 | 10.228 ± 1.065 | 10.191 ± 1.690 | 9.027 ± 1.061 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 1 | `8192 -> 8192x8192` | 13.326 ± 6.767 | - | 12.821 ± 2.274 | 12.024 ± 0.627 | 16.620 ± 0.959 | 21.758 ± 8.490 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 13.377 ± 0.918 | - | 12.994 ± 0.757 | 14.684 ± 5.601 | 16.635 ± 6.341 | 12.899 ± 3.294 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 1 | `8388608x2x2 -> 8388608x2` | 6.688 ± 1.948 | - | 5.390 ± 0.314 | 10.268 ± 0.818 | 9.391 ± 0.358 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 5.994 ± 0.843 | - | 5.992 ± 0.138 | 13.878 ± 2.592 | 11.463 ± 1.744 | - | - |
| cpu/structural_shape | `reshape` | f64 | 1 | `33554432 -> 8192x4096` | 12.608 ± 2.697 | - | 0.001 ± 0.000 | 11.508 ± 0.856 | 11.827 ± 0.454 | 12.292 ± 1.020 | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 13.076 ± 1.408 | - | 0.002 ± 0.000 | 13.960 ± 1.751 | 11.642 ± 2.213 | 10.243 ± 3.158 | - |
| cpu/structural_shape | `transpose` | f64 | 1 | `4096x4096` | 38.469 ± 4.762 | - | 0.002 ± 0.018 | 46.992 ± 0.319 | 50.814 ± 1.039 | 198.263 ± 18.668 | 36.242 ± 14.643 |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 19.317 ± 4.579 | - | 0.004 ± 0.005 | 41.758 ± 3.597 | 32.413 ± 2.858 | 218.409 ± 37.264 | 17.035 ± 2.003 |
| cpu/structural_shape | `tril` | f64 | 1 | `4096x4096` | 8.217 ± 0.254 | - | 8.000 ± 0.082 | 8.325 ± 0.537 | 6.200 ± 0.420 | 14.544 ± 6.130 | - |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 6.741 ± 1.294 | - | 6.369 ± 0.674 | 8.410 ± 4.333 | 6.707 ± 0.441 | 8.581 ± 0.507 | - |
| cpu/structural_shape | `triu` | f64 | 1 | `4096x4096` | 8.083 ± 0.453 | - | 8.213 ± 0.322 | 8.158 ± 0.118 | 6.212 ± 0.200 | 14.365 ± 10.834 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 6.709 ± 1.132 | - | 7.266 ± 0.377 | 8.352 ± 1.186 | 7.089 ± 1.371 | 10.360 ± 4.195 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.002 ± 0.001 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | f64 | 1 | `33554432 -> 8192x4096` | 0.004 ± 0.009 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | f64 | 4 | `33554432 -> 8192x4096` | 0.000 ± 0.001 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 4.091334 | 255708.38 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 4.654791 | 290924.44 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 5.262750 | 328921.88 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 3.670708 | 229419.25 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 5.446209 | 340388.06 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 5.054250 | 315890.62 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 13.004458 | 812778.62 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 15.229000 | 951812.50 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 13.701708 | 856356.75 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 13.530375 | 845648.44 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 5.821042 | 363815.12 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 5.142417 | 321401.06 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 5.369417 | 335588.56 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 5.621750 | 351359.38 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 74.246667 | 4640416.69 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 63.420125 | 3963757.81 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 116.439709 | 7277481.81 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 114.284125 | 7142757.81 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 5.896084 | 368505.25 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 5.269583 | 329348.94 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 14.417833 | 901114.56 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 18.090584 | 1130661.50 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 70.975958 | 4435997.38 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 62.141834 | 3883864.62 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 190.562125 | 11910132.81 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 153.829250 | 9614328.12 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 17.960917 | 1122557.31 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 19.681250 | 1230078.12 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 553.846917 | 34615432.31 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 477.706541 | 29856658.81 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 25.495875 | 1593492.19 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 25.160375 | 1572523.44 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 497.723959 | 31107747.44 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 608.428125 | 38026757.81 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 18.634250 | 1164640.62 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 18.947833 | 1184239.56 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 463.760125 | 28985007.81 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 533.035083 | 33314692.69 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 28.715250 | 1794703.12 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 31.107875 | 1944242.19 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 483.503958 | 30218997.38 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 420.883750 | 26305234.38 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.370084 | 37032.56 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.446875 | 53857.42 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 11.418458 | 178413.41 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 11.946959 | 186671.23 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 4.245959 | 530744.88 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.589792 | 948724.00 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 22.348875 | 2793609.38 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 22.456708 | 2807088.50 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.433750 | 100527.34 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.529209 | 102018.89 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 12.713708 | 198651.69 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 11.922250 | 186285.16 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.368000 | 671000.00 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.202125 | 650265.62 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 12.878583 | 1609822.88 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 12.225750 | 1528218.75 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 18.852208 | 294565.75 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.913583 | 92399.73 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.046375 | 78849.61 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.091459 | 79554.05 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.765542 | 2345692.75 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.985208 | 1498151.00 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.010958 | 1626369.75 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.506250 | 1313281.25 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.171666 | 237057.28 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.975500 | 93367.19 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.455875 | 53998.05 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.549917 | 55467.45 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.942500 | 1367812.50 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.143292 | 767911.50 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.082458 | 635307.25 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.880083 | 735010.38 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.907917 | 123561.20 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 21.106125 | 329783.20 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 17.456792 | 272762.38 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 17.200041 | 268750.64 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 7.225333 | 903166.62 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 41.657917 | 5207239.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 34.193666 | 4274208.25 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 34.014709 | 4251838.62 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.537459 | 70897.80 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.648750 | 182011.72 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 10.658625 | 166541.02 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 11.226459 | 175413.42 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.486791 | 685848.88 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 22.906959 | 2863369.88 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 19.050792 | 2381349.00 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 16.537542 | 2067192.75 |
| layer_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.823792 | 122246.75 |
| layer_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.080291 | 48129.55 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.082709 | 48167.33 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.870917 | 60483.08 |
| layer_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 6.136416 | 767052.00 |
| layer_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.445583 | 555697.88 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.201250 | 650156.25 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.182125 | 647765.62 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.615708 | 103370.44 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.166459 | 80725.92 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.950000 | 46093.75 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.016250 | 62753.91 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.051334 | 631416.75 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.418667 | 302333.38 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 12.197208 | 1524651.00 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.772166 | 1096520.75 |
| log_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.378875 | 209044.92 |
| log_softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.902333 | 92223.95 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.928333 | 92630.20 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.840250 | 106878.91 |
| log_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.524417 | 1190552.12 |
| log_softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.877542 | 1484692.75 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.568959 | 1696119.88 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.934250 | 1366781.25 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.545209 | 180393.89 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.990000 | 124843.75 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.227625 | 97306.64 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.975250 | 108988.28 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.459959 | 1057494.88 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.784791 | 723098.88 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.125958 | 1015744.75 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.471208 | 1058901.00 |
| masked_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 17.158375 | 268099.61 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.040375 | 125630.86 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.039333 | 141239.58 |
| masked_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.200375 | 1650046.88 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 15.497417 | 1937177.12 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 15.785916 | 1973239.50 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.992708 | 218636.06 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 8.520166 | 133127.59 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 8.574750 | 133980.47 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.422375 | 1927796.88 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.858084 | 1232260.50 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.982125 | 1247765.62 |
| reduce_mean | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 5.498375 | 85912.11 |
| reduce_mean | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.482959 | 7546.23 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.760667 | 11885.42 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.925833 | 14466.14 |
| reduce_mean | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.893584 | 236698.00 |
| reduce_mean | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.495625 | 61953.12 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.859292 | 107411.50 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.864625 | 108078.12 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.965875 | 93216.80 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.614208 | 40847.00 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.958500 | 14976.56 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.082291 | 16910.80 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.938958 | 367369.75 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.708375 | 88546.88 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.764833 | 95604.12 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.734542 | 91817.75 |
| rms_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.425791 | 131652.98 |
| rms_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.709792 | 26715.50 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.729250 | 27019.53 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.354709 | 36792.33 |
| rms_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 5.100166 | 637520.75 |
| rms_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 2.952709 | 369088.62 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.727334 | 340916.75 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.915875 | 364484.38 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.163250 | 111925.78 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 8.630916 | 134858.06 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.603417 | 25053.39 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.210500 | 34539.06 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.030875 | 753859.38 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.318083 | 289760.38 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.983667 | 372958.38 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.242833 | 405354.12 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 5.746500 | 89789.06 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.976958 | 77764.97 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.193625 | 49900.39 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.170459 | 49538.42 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 6.565792 | 820724.00 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.309208 | 1288651.00 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.179083 | 772385.38 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.164916 | 770614.50 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.230708 | 159854.81 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.000917 | 93764.33 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.837750 | 28714.84 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.947250 | 30425.78 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.858125 | 857265.62 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.530250 | 691281.25 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.379459 | 422432.38 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.463333 | 432916.62 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 5.681750 | 88777.34 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.058167 | 79033.86 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.493166 | 54580.72 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.461583 | 54087.23 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 7.475167 | 934395.88 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.277917 | 1284739.62 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.419292 | 802411.50 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.420208 | 802526.00 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.308958 | 176702.47 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.253625 | 82087.89 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.138334 | 33411.47 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.019875 | 47185.55 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.845416 | 1230677.00 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.443625 | 680453.12 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.463833 | 682979.12 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.495000 | 436875.00 |
| softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.809667 | 200151.05 |
| softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.488958 | 101389.97 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.741458 | 89710.28 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.458791 | 100918.61 |
| softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.437208 | 1179651.00 |
| softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.560417 | 1820052.12 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.929375 | 1241171.88 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 12.040334 | 1505041.75 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.323375 | 239427.73 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.643584 | 103806.00 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.168125 | 96376.95 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.858625 | 122791.02 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.319292 | 1164911.50 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.354500 | 919312.50 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.903208 | 1237901.00 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 11.417292 | 1427161.50 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 24.572750 | 383949.22 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 19.180750 | 299699.22 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 14.508667 | 226697.92 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 14.332959 | 223952.48 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 36.467083 | 4558385.38 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 45.244708 | 5655588.50 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 28.138167 | 3517270.88 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 29.510875 | 3688859.38 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 22.528333 | 352005.20 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 14.585916 | 227904.94 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 9.691250 | 151425.78 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 9.406041 | 146969.39 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 26.891500 | 3361437.50 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 19.809667 | 2476208.38 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 13.891042 | 1736380.25 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 15.553750 | 1944218.75 |
| take_along_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.034500 | 172414.06 |
| take_along_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.739125 | 120923.83 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 34.965208 | 546331.38 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 42.517625 | 664337.89 |
| take_along_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.466333 | 1433291.62 |
| take_along_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 17.941500 | 2242687.50 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 80.066125 | 10008265.62 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 89.781666 | 11222708.25 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.484125 | 132564.45 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 8.893208 | 138956.38 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 45.521209 | 711268.89 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 45.146750 | 705417.97 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.206292 | 1025786.50 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.690916 | 1086364.50 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 78.148625 | 9768578.12 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 68.599959 | 8574994.88 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 4.411500 | 275718.75 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 8.654084 | 540880.25 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 60.963375 | 3810210.94 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 173.373083 | 10835817.69 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 4.619666 | 288729.12 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 17.125958 | 1070372.38 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 54.531375 | 3408210.94 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 204.553333 | 12784583.31 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.035125 | 2195.31 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001292 | 80.75 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.013750 | 859.38 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001333 | 83.31 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000084 | 5.25 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.012833 | 802.06 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.070833 | 4427.06 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000083 | 5.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.012833 | 802.06 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.006667 | 416.69 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000125 | 7.81 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.012209 | 763.06 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.002958 | 184.88 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000291 | 18.19 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.011208 | 700.50 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.004375 | 273.44 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000084 | 5.25 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.013792 | 862.00 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002667 | 166.69 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000083 | 5.19 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.011541 | 721.31 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003000 | 187.50 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/cholesky` (c64, threads=1, shape=`448x448`): `jax-cpu` is 10.9x faster than the slowest successful cell (`julia-base`, 19.167 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `jax-cpu` is 51.1x faster than the slowest successful cell (`julia-base`, 74.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `pytorch-cpu` is 10.4x faster than the slowest successful cell (`julia-base`, 74.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `tenferro-trace` is 22.9x faster than the slowest successful cell (`julia-base`, 74.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `jax-cpu` is 22.0x faster than the slowest successful cell (`julia-base`, 480.112 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `pytorch-cpu` is 37.3x faster than the slowest successful cell (`julia-base`, 480.112 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `tenferro-direct` is 37.9x faster than the slowest successful cell (`julia-base`, 480.112 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `tenferro-trace` is 30.1x faster than the slowest successful cell (`julia-base`, 480.112 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `jax-cpu` is 22.7x faster than the slowest successful cell (`julia-base`, 155.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `pytorch-cpu` is 18.9x faster than the slowest successful cell (`julia-base`, 155.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `tenferro-direct` is 15.4x faster than the slowest successful cell (`julia-base`, 155.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `tenferro-trace` is 12.7x faster than the slowest successful cell (`julia-base`, 155.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `jax-cpu` is 59.6x faster than the slowest successful cell (`julia-base`, 141.665 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `pytorch-cpu` is 22.0x faster than the slowest successful cell (`julia-base`, 141.665 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `tenferro-direct` is 14.4x faster than the slowest successful cell (`julia-base`, 141.665 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `tenferro-trace` is 13.4x faster than the slowest successful cell (`julia-base`, 141.665 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `jax-cpu` is 93.3x faster than the slowest successful cell (`julia-base`, 592.142 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `pytorch-cpu` is 70.9x faster than the slowest successful cell (`julia-base`, 592.142 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `tenferro-direct` is 65.3x faster than the slowest successful cell (`julia-base`, 592.142 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `tenferro-trace` is 60.5x faster than the slowest successful cell (`julia-base`, 592.142 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 17.2x faster than the slowest successful cell (`pytorch-cpu`, 15.904 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 12.8x faster than the slowest successful cell (`pytorch-cpu`, 15.904 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 14.6x faster than the slowest successful cell (`pytorch-cpu`, 15.904 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `julia-base` is 15.4x faster than the slowest successful cell (`pytorch-cpu`, 10.914 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 13.4x faster than the slowest successful cell (`pytorch-cpu`, 10.914 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 12.9x faster than the slowest successful cell (`pytorch-cpu`, 10.914 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 15.6x faster than the slowest successful cell (`pytorch-cpu`, 15.584 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 14.8x faster than the slowest successful cell (`pytorch-cpu`, 15.584 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 14.7x faster than the slowest successful cell (`pytorch-cpu`, 15.584 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `julia-base` is 26.8x faster than the slowest successful cell (`pytorch-cpu`, 16.620 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 15.7x faster than the slowest successful cell (`pytorch-cpu`, 16.620 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 14.6x faster than the slowest successful cell (`pytorch-cpu`, 16.620 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 1192.3x faster than the slowest successful cell (`julia-base`, 1.937 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 625.7x faster than the slowest successful cell (`tenferro-direct`, 2.321 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `pytorch-cpu` is 13.1x faster than the slowest successful cell (`jax-cpu`, 0.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 22.8x faster than the slowest successful cell (`jax-cpu`, 0.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-trace` is 16.4x faster than the slowest successful cell (`jax-cpu`, 0.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `pytorch-cpu` is 14.2x faster than the slowest successful cell (`jax-cpu`, 0.063 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 38.9x faster than the slowest successful cell (`jax-cpu`, 0.063 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 22.0x faster than the slowest successful cell (`jax-cpu`, 0.063 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `pytorch-cpu` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.061 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 25.2x faster than the slowest successful cell (`jax-cpu`, 0.061 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-trace` is 16.4x faster than the slowest successful cell (`jax-cpu`, 0.061 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 15.7x faster than the slowest successful cell (`pytorch-cpu`, 0.020 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x32x32`): `tenferro-direct` is 21.1x faster than the slowest successful cell (`jax-cpu`, 0.079 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x32x32`): `tenferro-trace` is 18.1x faster than the slowest successful cell (`jax-cpu`, 0.079 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x4x4`): `tenferro-direct` is 16.1x faster than the slowest successful cell (`pytorch-cpu`, 0.019 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x8x8`): `tenferro-direct` is 25.5x faster than the slowest successful cell (`pytorch-cpu`, 0.029 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x8x8`): `tenferro-trace` is 11.9x faster than the slowest successful cell (`pytorch-cpu`, 0.029 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 18.1x faster than the slowest successful cell (`jax-cpu`, 0.023 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x4x4`): `tenferro-direct` is 20.2x faster than the slowest successful cell (`pytorch-cpu`, 0.024 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x8x8`): `tenferro-direct` is 18.4x faster than the slowest successful cell (`pytorch-cpu`, 0.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x8x8`): `tenferro-trace` is 12.9x faster than the slowest successful cell (`pytorch-cpu`, 0.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x2x2`): `tenferro-direct` is 36.0x faster than the slowest successful cell (`pytorch-cpu`, 0.039 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x2x2`): `tenferro-trace` is 13.6x faster than the slowest successful cell (`pytorch-cpu`, 0.039 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x4x4`): `tenferro-direct` is 21.2x faster than the slowest successful cell (`pytorch-cpu`, 0.027 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x8x8`): `tenferro-direct` is 45.5x faster than the slowest successful cell (`jax-cpu`, 0.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x8x8`): `tenferro-trace` is 21.8x faster than the slowest successful cell (`jax-cpu`, 0.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x2x2`): `tenferro-direct` is 15.5x faster than the slowest successful cell (`pytorch-cpu`, 0.019 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x4x4`): `tenferro-direct` is 16.4x faster than the slowest successful cell (`pytorch-cpu`, 0.027 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x8x8`): `tenferro-direct` is 34.0x faster than the slowest successful cell (`jax-cpu`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x8x8`): `tenferro-trace` is 18.3x faster than the slowest successful cell (`jax-cpu`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=4, shape=`3x2x2`): `tenferro-direct` is 18.3x faster than the slowest successful cell (`jax-cpu`, 0.041 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=4, shape=`4x2x2`): `tenferro-direct` is 12.5x faster than the slowest successful cell (`jax-cpu`, 0.041 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigvalsh` (f64, threads=1, shape=`1x4x4`): `tenferro-direct` is 17.6x faster than the slowest successful cell (`jax-cpu`, 0.033 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigvalsh` (f64, threads=1, shape=`1x4x4`): `tenferro-trace` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.033 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigvalsh` (f64, threads=1, shape=`4x4x4`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x8x8`): `tenferro-direct` is 23.8x faster than the slowest successful cell (`jax-cpu`, 0.072 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x8x8`): `tenferro-trace` is 17.4x faster than the slowest successful cell (`jax-cpu`, 0.072 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x8x8`): `pytorch-cpu` is 10.6x faster than the slowest successful cell (`jax-cpu`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 31.0x faster than the slowest successful cell (`jax-cpu`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 23.9x faster than the slowest successful cell (`jax-cpu`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x4x4`): `tenferro-direct` is 15.4x faster than the slowest successful cell (`jax-cpu`, 0.048 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x4x4`): `tenferro-trace` is 11.2x faster than the slowest successful cell (`jax-cpu`, 0.048 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 11.9x faster than the slowest successful cell (`jax-cpu`, 0.062 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 41.8x faster than the slowest successful cell (`pytorch-cpu`, 0.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x2x2`): `tenferro-trace` is 23.7x faster than the slowest successful cell (`pytorch-cpu`, 0.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x4x4`): `tenferro-direct` is 43.8x faster than the slowest successful cell (`pytorch-cpu`, 0.091 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x4x4`): `tenferro-trace` is 28.9x faster than the slowest successful cell (`pytorch-cpu`, 0.091 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x8x8`): `tenferro-direct` is 22.9x faster than the slowest successful cell (`pytorch-cpu`, 0.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x8x8`): `tenferro-trace` is 13.1x faster than the slowest successful cell (`pytorch-cpu`, 0.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x2x2`): `jax-cpu` is 11.5x faster than the slowest successful cell (`pytorch-cpu`, 0.120 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 45.2x faster than the slowest successful cell (`pytorch-cpu`, 0.120 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x2x2`): `tenferro-trace` is 36.2x faster than the slowest successful cell (`pytorch-cpu`, 0.120 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x4x4`): `tenferro-direct` is 31.5x faster than the slowest successful cell (`pytorch-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x4x4`): `tenferro-trace` is 21.6x faster than the slowest successful cell (`pytorch-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x2x2`): `tenferro-direct` is 52.4x faster than the slowest successful cell (`pytorch-cpu`, 0.118 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x2x2`): `tenferro-trace` is 35.4x faster than the slowest successful cell (`pytorch-cpu`, 0.118 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x4x4`): `tenferro-direct` is 45.3x faster than the slowest successful cell (`pytorch-cpu`, 0.117 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x4x4`): `tenferro-trace` is 31.9x faster than the slowest successful cell (`pytorch-cpu`, 0.117 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x8x8`): `tenferro-direct` is 31.9x faster than the slowest successful cell (`jax-cpu`, 0.113 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x8x8`): `tenferro-trace` is 23.6x faster than the slowest successful cell (`jax-cpu`, 0.113 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x2x2`): `jax-cpu` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 0.183 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x2x2`): `tenferro-direct` is 71.8x faster than the slowest successful cell (`pytorch-cpu`, 0.183 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x2x2`): `tenferro-trace` is 50.4x faster than the slowest successful cell (`pytorch-cpu`, 0.183 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x4x4`): `tenferro-direct` is 62.5x faster than the slowest successful cell (`pytorch-cpu`, 0.201 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x4x4`): `tenferro-trace` is 45.4x faster than the slowest successful cell (`pytorch-cpu`, 0.201 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x8x8`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.064 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 19.8x faster than the slowest successful cell (`pytorch-cpu`, 0.030 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x2x2`): `tenferro-trace` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 0.030 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x4x4`): `tenferro-direct` is 22.0x faster than the slowest successful cell (`pytorch-cpu`, 0.049 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x4x4`): `tenferro-trace` is 15.6x faster than the slowest successful cell (`pytorch-cpu`, 0.049 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 24.7x faster than the slowest successful cell (`pytorch-cpu`, 0.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x2x2`): `tenferro-trace` is 15.0x faster than the slowest successful cell (`pytorch-cpu`, 0.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x4x4`): `tenferro-direct` is 23.5x faster than the slowest successful cell (`pytorch-cpu`, 0.058 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x4x4`): `tenferro-trace` is 13.2x faster than the slowest successful cell (`pytorch-cpu`, 0.058 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`4x2x2`): `tenferro-trace` is 16.5x faster than the slowest successful cell (`pytorch-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`4x4x4`): `tenferro-direct` is 11.8x faster than the slowest successful cell (`pytorch-cpu`, 0.032 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x2x2`): `tenferro-direct` is 30.5x faster than the slowest successful cell (`pytorch-cpu`, 0.081 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x2x2`): `tenferro-trace` is 16.7x faster than the slowest successful cell (`pytorch-cpu`, 0.081 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=1, shape=`1x32x32,rhs=1`): `tenferro-direct` is 15.4x faster than the slowest successful cell (`jax-cpu`, 0.084 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=1, shape=`3x8x8,rhs=1`): `tenferro-direct` is 24.1x faster than the slowest successful cell (`jax-cpu`, 0.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=1, shape=`3x8x8,rhs=1`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=1, shape=`4x8x8,rhs=1`): `tenferro-direct` is 13.1x faster than the slowest successful cell (`jax-cpu`, 0.043 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`1x32x32,rhs=1`): `tenferro-direct` is 12.8x faster than the slowest successful cell (`jax-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 20.3x faster than the slowest successful cell (`jax-cpu`, 0.047 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=4, shape=`1x2x2`): `tenferro-trace` is 14.0x faster than the slowest successful cell (`jax-cpu`, 0.047 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 12.9x faster than the slowest successful cell (`jax-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=4, shape=`8x2x2`): `tenferro-direct` is 10.8x faster than the slowest successful cell (`jax-cpu`, 0.062 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svdvals` (f64, threads=1, shape=`1x2x2`): `pytorch-cpu` is 11.2x faster than the slowest successful cell (`jax-cpu`, 0.062 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svdvals` (f64, threads=1, shape=`1x2x2`): `tenferro-direct` is 51.7x faster than the slowest successful cell (`jax-cpu`, 0.062 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svdvals` (f64, threads=1, shape=`3x2x2`): `tenferro-direct` is 19.5x faster than the slowest successful cell (`jax-cpu`, 0.037 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `jax-cpu` is 28.0x faster than the slowest successful cell (`julia-base`, 384.741 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `pytorch-cpu` is 20.8x faster than the slowest successful cell (`julia-base`, 384.741 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `tenferro-direct` is 12.2x faster than the slowest successful cell (`julia-base`, 384.741 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `tenferro-trace` is 12.1x faster than the slowest successful cell (`julia-base`, 384.741 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `jax-cpu` is 33.3x faster than the slowest successful cell (`julia-base`, 251.435 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `pytorch-cpu` is 34.2x faster than the slowest successful cell (`julia-base`, 251.435 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `tenferro-direct` is 10.0x faster than the slowest successful cell (`julia-base`, 251.435 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`julia-base`, 251.435 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `jax-cpu` is 36.6x faster than the slowest successful cell (`julia-base`, 310.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `pytorch-cpu` is 41.6x faster than the slowest successful cell (`julia-base`, 310.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `tenferro-direct` is 32.8x faster than the slowest successful cell (`julia-base`, 310.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `tenferro-trace` is 29.9x faster than the slowest successful cell (`julia-base`, 310.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `jax-cpu` is 48.0x faster than the slowest successful cell (`julia-base`, 329.652 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `pytorch-cpu` is 42.3x faster than the slowest successful cell (`julia-base`, 329.652 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `tenferro-direct` is 24.6x faster than the slowest successful cell (`julia-base`, 329.652 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `tenferro-trace` is 18.2x faster than the slowest successful cell (`julia-base`, 329.652 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `jax-cpu` is 25.9x faster than the slowest successful cell (`julia-base`, 643.361 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `pytorch-cpu` is 31.8x faster than the slowest successful cell (`julia-base`, 643.361 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `tenferro-direct` is 26.2x faster than the slowest successful cell (`julia-base`, 643.361 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `tenferro-trace` is 28.4x faster than the slowest successful cell (`julia-base`, 643.361 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `jax-cpu` is 47.9x faster than the slowest successful cell (`julia-base`, 391.517 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `pytorch-cpu` is 40.2x faster than the slowest successful cell (`julia-base`, 391.517 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `tenferro-direct` is 13.2x faster than the slowest successful cell (`julia-base`, 391.517 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`julia-base`, 391.517 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `pytorch-cpu` is 30.1x faster than the slowest successful cell (`julia-base`, 165.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lu` (f64, threads=4, shape=`1024x1024`): `jax-cpu` is 35.4x faster than the slowest successful cell (`julia-base`, 281.952 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lu` (f64, threads=4, shape=`1024x1024`): `pytorch-cpu` is 24.0x faster than the slowest successful cell (`julia-base`, 281.952 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 10.6x faster than the slowest successful cell (`julia-base`, 8.466 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `jax-cpu` is 93.2x faster than the slowest successful cell (`julia-base`, 1027.208 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `pytorch-cpu` is 92.9x faster than the slowest successful cell (`julia-base`, 1027.208 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `tenferro-direct` is 53.1x faster than the slowest successful cell (`julia-base`, 1027.208 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `tenferro-trace` is 41.7x faster than the slowest successful cell (`julia-base`, 1027.208 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `jax-cpu` is 101.1x faster than the slowest successful cell (`julia-base`, 1126.826 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `pytorch-cpu` is 104.2x faster than the slowest successful cell (`julia-base`, 1126.826 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `tenferro-direct` is 40.4x faster than the slowest successful cell (`julia-base`, 1126.826 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `tenferro-trace` is 42.5x faster than the slowest successful cell (`julia-base`, 1126.826 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `jax-cpu` is 49.5x faster than the slowest successful cell (`julia-base`, 366.931 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `pytorch-cpu` is 49.6x faster than the slowest successful cell (`julia-base`, 366.931 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `tenferro-direct` is 15.2x faster than the slowest successful cell (`julia-base`, 366.931 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `tenferro-trace` is 18.9x faster than the slowest successful cell (`julia-base`, 366.931 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `jax-cpu` is 53.8x faster than the slowest successful cell (`julia-base`, 1740.284 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `pytorch-cpu` is 54.0x faster than the slowest successful cell (`julia-base`, 1740.284 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `tenferro-eager` is 16.7x faster than the slowest successful cell (`julia-base`, 1740.284 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `tenferro-trace` is 22.2x faster than the slowest successful cell (`julia-base`, 1740.284 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/reduce_mean` (f32, threads=1, shape=`1024x64`): `pytorch-cpu` is 11.4x faster than the slowest successful cell (`jax-cpu`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 15473.5x faster than the slowest successful cell (`julia-base`, 20.642 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 7111.0x faster than the slowest successful cell (`julia-base`, 14.222 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 9169.4x faster than the slowest successful cell (`tenferro-direct`, 12.608 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 7790.0x faster than the slowest successful cell (`pytorch-cpu`, 13.960 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 83479.2x faster than the slowest successful cell (`julia-base`, 198.263 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `strided-jl` is 12.8x faster than the slowest successful cell (`julia-base`, 218.409 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-direct` is 11.3x faster than the slowest successful cell (`julia-base`, 218.409 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 60957.1x faster than the slowest successful cell (`julia-base`, 218.409 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 27.1x faster than the slowest successful cell (`pytorch-cpu`, 0.002 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 885.4x faster than the slowest successful cell (`tenferro-direct`, 0.004 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 160.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 95.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 38.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 172.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 144.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 10319.4 GB/s at 0.002 ms. The conservative physical lower bound is 0.168 ms, so the cell is 103.2x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 4521.2 GB/s at 0.004 ms. The conservative physical lower bound is 0.042 ms, so the cell is 11.3x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 201226.0 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2012.3x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 134217.7 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 335.5x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 195225.8 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1952.3x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 149796.6 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 374.5x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 56512.7 GB/s at 0.002 ms. The conservative physical lower bound is 1.342 ms, so the cell is 565.1x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 37459.6 GB/s at 0.004 ms. The conservative physical lower bound is 0.336 ms, so the cell is 93.6x faster than the bound.
