# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/mac-cpu/cpu/public_api/20261213_182451/run.yaml`
- Timestamp: `2026-12-13T18:24:51.231472+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/mac-cpu/cpu/public_api/20261213_182451`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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
- Python platform: `macOS-26.7.3-arm64-arm-64bit-Mach-O`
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

- CSV: `data/results/mac-cpu/cpu/public_api/20261213_182451/cpu_public_api_t1_20261213_182451.csv`
- CSV: `data/results/mac-cpu/cpu/public_api/20261213_182451/cpu_public_api_t4_20261213_182451.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 1 | `448x448` | 5.221 ± 0.264 | - | 5.376 ± 0.352 | 4.023 ± 0.156 | 1.806 ± 0.171 | 11.771 ± 3.632 | - |
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 5.175 ± 1.422 | - | 3.529 ± 0.289 | 4.334 ± 0.095 | 2.184 ± 0.666 | 84.946 ± 8.333 | - |
| cpu/complex | `conj` | c64 | 1 | `16777216` | 11.150 ± 4.313 | - | 11.532 ± 1.122 | 16.774 ± 6.633 | 17.992 ± 3.444 | 13.430 ± 3.159 | 20.594 ± 20.302 |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 13.747 ± 2.294 | - | 13.682 ± 1.689 | 13.151 ± 1.727 | 14.672 ± 0.750 | 12.447 ± 2.442 | 16.865 ± 13.659 |
| cpu/complex | `div` | c64 | 1 | `8388608` | 48.470 ± 7.812 | - | 47.654 ± 6.202 | 19.719 ± 0.986 | 59.040 ± 10.987 | 53.820 ± 7.080 | 58.823 ± 13.696 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 26.565 ± 5.189 | - | 21.980 ± 4.561 | 14.675 ± 2.530 | 26.211 ± 6.047 | 49.413 ± 4.985 | 20.175 ± 0.900 |
| cpu/complex | `dot_general` | c64 | 1 | `640x640` | 75.528 ± 8.002 | - | 108.852 ± 17.320 | 15.768 ± 5.419 | 68.859 ± 13.240 | 68.273 ± 7.657 | - |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 28.574 ± 6.086 | - | 32.202 ± 5.717 | 16.050 ± 2.769 | 24.921 ± 3.847 | 34.725 ± 17.295 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 1 | `640x640` | 76.047 ± 13.648 | - | unsupported | 16.895 ± 4.082 | 61.662 ± 6.788 | 76.137 ± 9.299 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 31.858 ± 5.517 | - | unsupported | 13.867 ± 5.835 | 25.801 ± 5.339 | 43.237 ± 13.383 | - |
| cpu/complex | `eig` | c64 | 1 | `112x112` | 12.148 ± 6.962 | - | 7.509 ± 2.510 | 12.221 ± 6.605 | 35.078 ± 14.004 | 25.144 ± 5.999 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 12.922 ± 4.106 | - | 14.211 ± 5.891 | 12.110 ± 1.276 | 22.074 ± 3.497 | 483.779 ± 115.808 | - |
| cpu/complex | `exp` | c64 | 1 | `4194304` | 33.056 ± 0.978 | - | 36.587 ± 4.794 | 43.202 ± 7.088 | 48.672 ± 7.657 | 57.034 ± 4.848 | 65.466 ± 16.038 |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 21.094 ± 5.871 | - | 19.438 ± 1.805 | 21.452 ± 5.342 | 31.830 ± 8.294 | 49.140 ± 3.937 | 24.125 ± 11.134 |
| cpu/complex | `log` | c64 | 1 | `4194304` | 49.645 ± 8.763 | - | 46.244 ± 1.823 | 57.764 ± 6.672 | 117.347 ± 11.519 | 97.406 ± 13.451 | 98.413 ± 13.118 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 28.352 ± 11.770 | - | 26.653 ± 5.110 | 35.344 ± 7.616 | 45.662 ± 11.298 | 76.096 ± 0.701 | 47.331 ± 7.265 |
| cpu/complex | `mul` | c64 | 1 | `8388608` | 8.914 ± 3.786 | - | 13.797 ± 2.877 | 9.209 ± 1.956 | 13.922 ± 7.303 | 13.325 ± 1.442 | 12.068 ± 0.737 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 11.038 ± 2.922 | - | 10.781 ± 1.255 | 11.174 ± 0.736 | 10.476 ± 1.785 | 8.433 ± 3.669 | 10.941 ± 0.904 |
| cpu/complex | `norm_fro` | c64 | 1 | `2048x1536` | 1.324 ± 0.053 | - | 8.556 ± 0.484 | 7.159 ± 0.749 | 5.255 ± 1.896 | 9.349 ± 0.869 | - |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 1.150 ± 0.224 | - | 8.584 ± 2.351 | 4.463 ± 0.471 | 6.393 ± 2.004 | 12.014 ± 37.759 | - |
| cpu/complex | `qr` | c64 | 1 | `256x256` | 10.338 ± 0.401 | - | 13.078 ± 6.840 | 8.508 ± 2.472 | 9.005 ± 2.998 | 14.132 ± 4.501 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 8.416 ± 1.721 | - | 7.677 ± 2.598 | 7.972 ± 0.504 | 7.179 ± 0.615 | 330.437 ± 116.443 | - |
| cpu/complex | `solve` | c64 | 1 | `384x384,rhs=8` | 6.448 ± 2.637 | - | 6.604 ± 0.238 | 6.168 ± 2.109 | 3.383 ± 2.404 | 10.963 ± 4.276 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 6.474 ± 2.398 | - | 6.528 ± 2.478 | 6.403 ± 0.422 | 2.586 ± 0.104 | 159.443 ± 13.011 | - |
| cpu/complex | `svd` | c64 | 1 | `160x160` | 8.964 ± 0.744 | - | 8.872 ± 0.568 | 9.337 ± 1.481 | 7.344 ± 0.372 | 7.334 ± 0.734 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 8.441 ± 0.591 | - | 9.342 ± 0.895 | 7.769 ± 0.586 | 6.638 ± 0.167 | 623.095 ± 40.898 | - |
| cpu/complex | `tensordot` | c64 | 1 | `640x640` | 74.859 ± 5.719 | - | 73.841 ± 4.870 | 12.297 ± 1.536 | 66.436 ± 15.721 | 76.069 ± 12.241 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 27.574 ± 5.197 | - | 27.161 ± 7.224 | 11.215 ± 2.284 | 29.115 ± 8.696 | 44.058 ± 12.132 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 1 | `1024x1024` | 51.098 ± 3.342 | - | unsupported | 12.864 ± 6.298 | 89.386 ± 24.494 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 36.950 ± 16.539 | - | unsupported | 12.847 ± 5.271 | 23.184 ± 2.849 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 1 | `33554432` | 14.227 ± 4.463 | - | 20.679 ± 8.496 | 9.977 ± 0.445 | 18.171 ± 7.575 | 23.285 ± 17.013 | 25.292 ± 3.317 |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 15.327 ± 1.290 | - | 19.098 ± 2.150 | 10.029 ± 1.873 | 15.135 ± 2.642 | 12.028 ± 0.609 | 11.973 ± 0.486 |
| cpu/elementwise_reduction | `add` | f64 | 1 | `33554432` | 19.063 ± 0.451 | - | 22.019 ± 2.703 | 21.865 ± 5.179 | 30.926 ± 6.906 | 33.936 ± 27.429 | 26.002 ± 9.458 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 20.285 ± 3.110 | - | 23.802 ± 2.759 | 18.256 ± 1.513 | 28.155 ± 4.108 | 25.667 ± 30.950 | 17.814 ± 1.625 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 1 | `4194304` | 25.657 ± 3.461 | - | 36.897 ± 0.367 | 50.348 ± 18.064 | 49.502 ± 21.144 | 61.627 ± 8.524 | 59.546 ± 4.421 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 18.583 ± 5.680 | - | 22.686 ± 9.377 | 22.437 ± 5.255 | 21.809 ± 6.001 | 73.654 ± 14.581 | 38.634 ± 12.668 |
| cpu/elementwise_reduction | `clamp` | f64 | 1 | `8388608` | 7.823 ± 1.320 | - | 7.305 ± 0.304 | 6.664 ± 0.845 | 10.243 ± 1.041 | 6.672 ± 0.623 | 11.172 ± 5.313 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 7.768 ± 0.928 | - | 7.895 ± 1.758 | 6.945 ± 0.776 | 8.873 ± 1.830 | 6.974 ± 1.196 | 7.155 ± 1.126 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 1 | `33554432` | 19.036 ± 6.901 | - | 17.033 ± 3.706 | 14.820 ± 1.394 | 18.909 ± 4.066 | 17.999 ± 7.628 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 17.422 ± 3.019 | - | 15.220 ± 2.031 | 12.259 ± 0.508 | 15.297 ± 1.896 | 12.743 ± 1.205 | - |
| cpu/elementwise_reduction | `cos` | f64 | 1 | `8388608` | 32.119 ± 1.628 | - | 35.475 ± 13.566 | 37.153 ± 11.476 | 34.531 ± 3.850 | 41.934 ± 5.826 | 48.408 ± 6.470 |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 20.662 ± 4.865 | - | 18.389 ± 6.458 | 18.289 ± 4.187 | 22.383 ± 0.546 | 43.748 ± 4.361 | 27.310 ± 9.194 |
| cpu/elementwise_reduction | `div` | f64 | 1 | `33554432` | 26.052 ± 7.747 | - | 24.263 ± 7.195 | 16.896 ± 1.844 | 33.804 ± 8.236 | 22.465 ± 4.168 | 25.620 ± 1.857 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 23.614 ± 2.196 | - | 24.989 ± 1.782 | 19.822 ± 1.583 | 31.569 ± 5.480 | 16.748 ± 1.249 | 18.762 ± 1.813 |
| cpu/elementwise_reduction | `exp` | f64 | 1 | `8388608` | 17.917 ± 3.450 | - | 17.397 ± 0.843 | 28.048 ± 10.686 | 21.272 ± 2.300 | 35.131 ± 5.486 | 44.920 ± 7.277 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 17.097 ± 11.417 | - | 16.238 ± 6.050 | 13.683 ± 4.006 | 18.856 ± 4.953 | 38.073 ± 2.735 | 20.746 ± 2.761 |
| cpu/elementwise_reduction | `expm1` | f64 | 1 | `4194304` | 30.048 ± 2.588 | - | 31.921 ± 3.510 | 33.492 ± 5.205 | 18.968 ± 3.037 | 27.807 ± 2.054 | 35.039 ± 9.722 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 12.473 ± 5.647 | - | 14.754 ± 2.750 | 15.768 ± 4.623 | 10.287 ± 4.948 | 41.385 ± 7.266 | 23.075 ± 18.233 |
| cpu/elementwise_reduction | `log` | f64 | 1 | `8388608` | 34.166 ± 3.783 | - | 33.304 ± 3.772 | 48.963 ± 12.758 | 32.674 ± 3.074 | 57.675 ± 17.789 | 53.100 ± 8.662 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 24.210 ± 6.768 | - | 21.219 ± 4.818 | 14.927 ± 2.098 | 19.951 ± 5.392 | 65.252 ± 17.049 | 32.699 ± 13.682 |
| cpu/elementwise_reduction | `log1p` | f64 | 1 | `4194304` | 18.288 ± 2.156 | - | 17.706 ± 0.765 | 40.456 ± 10.733 | 18.971 ± 0.976 | 29.569 ± 9.197 | 39.227 ± 8.170 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 8.977 ± 0.107 | - | 8.612 ± 1.951 | 11.573 ± 3.342 | 10.712 ± 4.896 | 37.422 ± 22.679 | 20.841 ± 2.359 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 1 | `1024x64` | 0.238 ± 0.013 | 0.259 ± 0.037 | unsupported | unsupported | 0.329 ± 0.055 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.433 ± 0.285 | 0.470 ± 0.224 | unsupported | unsupported | 0.364 ± 0.141 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 1 | `33554432` | 27.935 ± 8.546 | - | 22.916 ± 3.333 | 15.793 ± 2.503 | 25.764 ± 2.022 | 30.971 ± 22.469 | 27.677 ± 4.236 |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 25.729 ± 8.034 | - | 22.084 ± 3.982 | 16.784 ± 1.579 | 31.485 ± 4.891 | 16.463 ± 0.680 | 19.906 ± 2.298 |
| cpu/elementwise_reduction | `minimum` | f64 | 1 | `33554432` | 20.995 ± 3.738 | - | 21.983 ± 4.703 | 17.579 ± 1.022 | 30.784 ± 1.862 | 23.152 ± 1.755 | 23.759 ± 7.130 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 28.341 ± 2.136 | - | 31.931 ± 5.900 | 20.639 ± 1.318 | 30.360 ± 2.203 | 17.253 ± 3.095 | 15.918 ± 2.372 |
| cpu/elementwise_reduction | `mul` | f64 | 1 | `33554432` | 30.593 ± 10.756 | - | 27.841 ± 15.059 | 18.124 ± 1.963 | 31.444 ± 4.905 | 24.294 ± 10.137 | 26.016 ± 2.904 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 23.978 ± 4.841 | - | 22.032 ± 3.667 | 16.899 ± 2.930 | 31.917 ± 6.997 | 16.920 ± 2.628 | 16.200 ± 0.653 |
| cpu/elementwise_reduction | `neg` | f64 | 1 | `33554432` | 14.666 ± 5.823 | - | 19.589 ± 5.809 | 13.526 ± 5.544 | 22.941 ± 6.791 | 15.171 ± 7.391 | 16.697 ± 2.471 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 17.764 ± 5.729 | - | 12.138 ± 1.935 | 10.093 ± 0.895 | 16.637 ± 5.557 | 12.240 ± 0.560 | 12.136 ± 0.666 |
| cpu/elementwise_reduction | `pow` | f64 | 1 | `4194304` | 36.714 ± 1.608 | - | 36.784 ± 3.997 | 83.164 ± 4.520 | 47.756 ± 4.512 | 105.299 ± 28.764 | 84.537 ± 9.536 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 22.751 ± 4.101 | - | 18.665 ± 0.929 | 31.564 ± 9.380 | 24.471 ± 4.879 | 145.782 ± 54.551 | 55.027 ± 14.273 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 1 | `8192x4096` | 7.214 ± 0.318 | - | 7.727 ± 0.247 | 18.036 ± 4.024 | 24.630 ± 2.134 | 7.003 ± 1.740 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 7.322 ± 1.838 | - | 7.692 ± 1.280 | 6.492 ± 0.368 | 12.608 ± 4.115 | 10.520 ± 3.787 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 1 | `2048x2048` | 0.871 ± 0.044 | - | 0.887 ± 0.091 | 26.127 ± 3.605 | 2.883 ± 0.736 | 1.165 ± 0.594 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 0.873 ± 1.096 | - | 1.209 ± 0.437 | 12.021 ± 2.396 | 3.048 ± 1.255 | 0.934 ± 0.135 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 1 | `2048x2048` | 0.868 ± 0.041 | - | 0.940 ± 0.143 | 1.742 ± 0.144 | 1.099 ± 0.123 | 2.368 ± 0.919 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 2.355 ± 0.487 | - | 2.676 ± 2.108 | 1.127 ± 0.166 | 1.882 ± 0.506 | 1.076 ± 0.234 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 1 | `8192x4096` | 7.013 ± 0.365 | - | 6.960 ± 0.238 | 14.692 ± 3.141 | 27.223 ± 2.772 | 7.602 ± 1.399 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 8.551 ± 5.313 | - | 11.741 ± 4.566 | 6.807 ± 0.473 | 14.035 ± 3.891 | 9.401 ± 5.367 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 1 | `2048x2048` | 0.899 ± 0.043 | - | 0.884 ± 0.042 | 22.472 ± 4.733 | 3.813 ± 1.418 | 0.958 ± 0.185 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 1.164 ± 0.550 | - | 1.672 ± 0.254 | 13.260 ± 2.113 | 2.786 ± 2.321 | 0.841 ± 0.107 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 1 | `4096x4096` | 3.568 ± 0.192 | - | 3.479 ± 0.377 | 7.341 ± 1.060 | 3.410 ± 0.313 | 5.005 ± 1.898 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 9.677 ± 2.224 | - | 9.425 ± 3.560 | 3.782 ± 0.761 | 4.181 ± 0.974 | 4.121 ± 1.126 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 1 | `8192x4096` | 7.006 ± 0.151 | - | 8.857 ± 0.184 | 8.049 ± 3.028 | 45.491 ± 2.814 | 8.649 ± 4.152 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 9.001 ± 4.886 | - | 8.388 ± 1.766 | 6.243 ± 0.207 | 24.434 ± 5.639 | 8.825 ± 4.873 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 1 | `2048x2048` | 0.764 ± 0.076 | - | 0.797 ± 0.094 | 5.274 ± 0.515 | 2.601 ± 0.069 | 1.091 ± 0.559 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.915 ± 0.092 | - | 0.982 ± 0.710 | 3.059 ± 0.504 | 5.816 ± 5.186 | 0.835 ± 0.086 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 1 | `2048x2048` | 0.761 ± 0.029 | - | 0.869 ± 0.050 | 0.861 ± 0.206 | 1.124 ± 0.042 | 0.928 ± 0.220 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 2.178 ± 0.667 | - | 2.644 ± 0.514 | 0.862 ± 0.102 | 1.862 ± 0.582 | 0.910 ± 0.116 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 1 | `8192x4096` | 6.761 ± 0.628 | - | 6.537 ± 0.452 | 14.020 ± 5.223 | 34.842 ± 3.900 | 7.309 ± 0.281 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 7.548 ± 2.331 | - | 6.477 ± 1.535 | 6.328 ± 0.421 | 18.052 ± 2.738 | 7.516 ± 4.087 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 1 | `2048x2048` | 0.670 ± 0.044 | - | 0.683 ± 0.026 | 6.505 ± 4.668 | 2.348 ± 0.118 | 1.048 ± 1.057 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 1.199 ± 0.501 | - | 1.548 ± 0.293 | 3.738 ± 1.743 | 2.940 ± 1.179 | 1.087 ± 0.122 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 1 | `2048x2048` | 0.875 ± 0.049 | - | 0.777 ± 0.040 | 0.905 ± 0.119 | 0.980 ± 0.027 | 1.409 ± 1.177 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 3.376 ± 0.447 | - | 2.661 ± 0.473 | 0.804 ± 0.048 | 1.469 ± 0.569 | 0.906 ± 0.050 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 1 | `2048x2048` | 0.671 ± 0.109 | 0.741 ± 0.048 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 1.077 ± 0.210 | 1.647 ± 1.120 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 1 | `8388608` | 39.731 ± 7.761 | - | 28.285 ± 2.575 | 36.946 ± 1.720 | 41.162 ± 4.407 | 89.527 ± 39.970 | 40.417 ± 14.361 |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 14.640 ± 2.269 | - | 16.245 ± 1.826 | 13.581 ± 2.259 | 30.124 ± 3.935 | 33.270 ± 10.318 | 16.715 ± 3.814 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 1 | `33554432` | 20.358 ± 2.318 | - | 22.506 ± 4.133 | 24.175 ± 5.516 | 42.650 ± 13.146 | 50.233 ± 1.934 | 50.791 ± 88.654 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 15.675 ± 3.310 | - | 12.953 ± 0.858 | 13.416 ± 2.237 | 21.764 ± 1.387 | 44.891 ± 1.326 | 17.702 ± 4.951 |
| cpu/elementwise_reduction | `select` | f64 | 1 | `33554432` | 27.319 ± 1.209 | - | 30.034 ± 2.130 | 16.422 ± 1.035 | 30.687 ± 7.692 | 97.144 ± 292.294 | - |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 26.027 ± 2.445 | - | 25.444 ± 0.876 | 21.300 ± 2.008 | 25.546 ± 0.643 | 23.751 ± 2.026 | - |
| cpu/elementwise_reduction | `sign` | f64 | 1 | `33554432` | 12.199 ± 8.898 | - | 13.438 ± 4.731 | 13.904 ± 4.259 | 22.836 ± 17.864 | 69.373 ± 104.873 | 22.950 ± 6.449 |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 20.127 ± 5.772 | - | 16.436 ± 2.835 | 10.121 ± 0.878 | 17.630 ± 5.432 | 10.852 ± 1.197 | 10.506 ± 1.464 |
| cpu/elementwise_reduction | `sin` | f64 | 1 | `8388608` | 25.447 ± 3.830 | - | 24.777 ± 2.010 | 40.044 ± 9.484 | 30.181 ± 4.115 | 34.384 ± 7.466 | 33.069 ± 1.355 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 17.376 ± 4.045 | - | 17.761 ± 6.387 | 11.536 ± 0.191 | 21.235 ± 5.142 | 40.340 ± 13.949 | 19.007 ± 4.574 |
| cpu/elementwise_reduction | `sqrt` | f64 | 1 | `33554432` | 18.888 ± 3.727 | - | 15.893 ± 9.527 | 16.377 ± 2.969 | 22.187 ± 2.776 | 35.594 ± 12.406 | 41.196 ± 34.356 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 14.056 ± 1.234 | - | 14.424 ± 4.340 | 14.236 ± 2.465 | 17.113 ± 5.129 | 25.256 ± 0.536 | 11.403 ± 8.310 |
| cpu/elementwise_reduction | `sub` | f64 | 1 | `33554432` | 19.855 ± 3.137 | - | 27.308 ± 5.140 | 20.933 ± 3.579 | 26.450 ± 5.480 | 26.108 ± 46.980 | 21.772 ± 5.108 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 27.374 ± 5.268 | - | 21.912 ± 4.207 | 17.687 ± 1.672 | 30.051 ± 10.670 | 17.314 ± 0.523 | 16.788 ± 0.408 |
| cpu/elementwise_reduction | `tanh` | f64 | 1 | `8388608` | 79.884 ± 14.000 | - | 95.264 ± 17.779 | 78.862 ± 36.405 | 16.304 ± 6.102 | 56.209 ± 6.376 | 59.692 ± 9.640 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 33.423 ± 4.869 | - | 38.068 ± 10.669 | 45.062 ± 10.157 | 9.237 ± 5.305 | 52.988 ± 11.781 | 26.257 ± 7.030 |
| cpu/elementwise_reduction | `where_select` | f64 | 1 | `33554432` | 30.291 ± 1.611 | 27.553 ± 2.920 | unsupported | 20.605 ± 4.226 | 25.822 ± 6.842 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 26.699 ± 1.310 | 26.285 ± 1.380 | unsupported | 21.235 ± 1.779 | 28.078 ± 5.463 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 1 | `1048576+1048576` | 0.828 ± 0.064 | - | 0.735 ± 0.039 | 1.256 ± 0.382 | 0.827 ± 0.054 | 1.009 ± 0.190 | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 1.425 ± 0.483 | - | 1.511 ± 0.434 | 0.992 ± 0.048 | 0.711 ± 0.085 | 0.840 ± 0.059 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 1 | `4194304 -> 2097152` | 0.703 ± 0.040 | - | 0.713 ± 0.033 | 1.154 ± 1.724 | 1.211 ± 0.828 | 0.956 ± 0.140 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 0.895 ± 0.245 | - | 1.040 ± 0.338 | 1.052 ± 0.186 | 0.968 ± 0.102 | 1.140 ± 0.598 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 1 | `2097152` | 1.019 ± 0.070 | - | unsupported | 1.550 ± 0.274 | 1.392 ± 0.117 | 1.591 ± 6.367 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 1.668 ± 0.974 | - | unsupported | 1.502 ± 0.213 | 1.320 ± 0.229 | 1.359 ± 3.323 | - |
| cpu/indexing_layout | `gather` | f64 | 1 | `262144` | 0.352 ± 0.010 | - | 0.399 ± 0.016 | 0.339 ± 0.041 | 0.367 ± 0.086 | 1.239 ± 0.292 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.966 ± 0.719 | - | 1.072 ± 0.869 | 0.291 ± 0.007 | 0.210 ± 0.046 | 1.084 ± 0.049 | - |
| cpu/indexing_layout | `pad` | f64 | 1 | `2097152` | 0.699 ± 0.053 | - | 0.748 ± 0.047 | 1.186 ± 0.254 | 0.851 ± 0.046 | - | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 1.094 ± 0.541 | - | 1.148 ± 0.348 | 1.173 ± 0.301 | 1.650 ± 0.109 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 1 | `2097152` | 0.768 ± 0.050 | - | 0.818 ± 0.069 | 2.097 ± 0.419 | 0.758 ± 0.032 | 1.770 ± 5.642 | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 1.174 ± 0.305 | - | 1.654 ± 0.648 | 1.048 ± 0.062 | 0.901 ± 0.023 | 1.462 ± 3.675 | - |
| cpu/indexing_layout | `scatter` | f64 | 1 | `262144` | 0.548 ± 0.007 | - | 0.645 ± 0.057 | 0.671 ± 0.489 | 0.457 ± 0.121 | 1.402 ± 1.278 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 1.843 ± 2.117 | - | 1.452 ± 1.206 | 0.516 ± 0.030 | 0.446 ± 0.072 | 0.342 ± 0.835 | - |
| cpu/indexing_layout | `slice` | f64 | 1 | `4194304 -> 2096128` | 1.280 ± 0.180 | - | 0.001 ± 0.000 | 1.730 ± 0.227 | 1.551 ± 0.228 | 2.052 ± 12.165 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 1.447 ± 0.256 | - | 0.001 ± 0.000 | 1.546 ± 0.068 | 1.490 ± 0.467 | 1.536 ± 0.708 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x2x2` | 0.130 ± 0.004 | - | 0.133 ± 0.005 | 0.119 ± 0.006 | 0.086 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x4x4` | 0.216 ± 0.001 | - | 0.218 ± 0.101 | 0.188 ± 0.353 | 0.229 ± 0.112 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x8x8` | 0.231 ± 0.028 | - | 0.522 ± 0.260 | 0.431 ± 0.209 | 0.426 ± 0.144 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x128x128` | 0.148 ± 0.103 | - | 0.154 ± 0.005 | 0.040 ± 0.002 | 0.080 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x32x32` | 0.004 ± 0.000 | - | 0.004 ± 0.001 | 0.006 ± 0.016 | 0.049 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.004 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.003 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.004 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x8x8` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.007 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.004 ± 0.000 | 0.025 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.007 ± 0.001 | 0.004 ± 0.000 | 0.011 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x8x8` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.054 ± 0.077 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x128x128` | 0.841 ± 0.364 | - | 0.692 ± 0.689 | 0.261 ± 0.006 | 0.503 ± 0.601 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x32x32` | 0.019 ± 0.003 | - | 0.020 ± 0.000 | 0.038 ± 0.016 | 0.058 ± 0.122 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.001 | 0.012 ± 0.006 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.068 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.127 ± 0.076 | - | 0.130 ± 0.003 | 0.211 ± 0.079 | 0.137 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.100 ± 0.009 | - | 0.107 ± 0.010 | 0.264 ± 0.098 | 0.230 ± 0.118 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.247 ± 0.027 | - | 0.248 ± 0.039 | 0.375 ± 0.095 | 0.245 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.149 ± 0.002 | - | 0.056 ± 0.007 | 0.077 ± 0.022 | 0.188 ± 0.261 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.150 ± 0.014 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.023 ± 0.128 | 0.070 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.020 ± 0.009 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.039 ± 0.009 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.001 ± 0.000 | - | 0.006 ± 0.000 | 0.020 ± 0.025 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.001 | 0.040 ± 0.070 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.069 ± 0.046 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.048 ± 0.061 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.023 ± 0.012 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.008 ± 0.000 | 0.041 ± 0.021 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.370 ± 0.082 | - | 0.397 ± 0.059 | 0.327 ± 0.122 | 0.540 ± 0.205 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.029 ± 0.016 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.020 ± 0.005 | - | 0.020 ± 0.003 | 0.059 ± 0.012 | 0.130 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.021 ± 0.007 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.032 ± 0.040 | 0.009 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x2x2` | 0.319 ± 0.017 | - | 0.349 ± 0.064 | 0.432 ± 0.049 | 0.896 ± 0.129 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x4x4` | 2.522 ± 0.948 | - | 1.823 ± 0.664 | 1.860 ± 0.176 | 2.748 ± 0.846 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x8x8` | 6.606 ± 2.336 | - | 6.425 ± 3.785 | 6.843 ± 1.855 | 11.125 ± 9.889 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x128x128` | 3.342 ± 1.908 | - | 3.253 ± 2.621 | 4.179 ± 1.622 | 4.713 ± 2.472 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.003 | 0.005 ± 0.001 | 0.040 ± 0.097 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x32x32` | 0.099 ± 0.029 | - | 0.105 ± 0.055 | 0.093 ± 0.002 | 0.435 ± 0.240 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x4x4` | 0.003 ± 0.001 | - | 0.005 ± 0.001 | 0.006 ± 0.000 | 0.014 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.047 | 0.011 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x2x2` | 0.002 ± 0.004 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.015 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.002 | 0.009 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x8x8` | 0.016 ± 0.004 | - | 0.020 ± 0.004 | 0.023 ± 0.001 | 0.082 ± 0.089 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x8x8` | 0.020 ± 0.004 | - | 0.024 ± 0.005 | 0.029 ± 0.004 | 0.060 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x128x128` | 26.030 ± 0.731 | - | 25.081 ± 6.808 | 27.448 ± 2.997 | 33.566 ± 7.263 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x32x32` | 0.860 ± 0.340 | - | 0.901 ± 0.527 | 0.728 ± 0.017 | 0.894 ± 0.073 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x4x4` | 0.014 ± 0.003 | - | 0.014 ± 0.000 | 0.017 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x8x8` | 0.042 ± 0.007 | - | 0.097 ± 0.006 | 0.054 ± 0.001 | 0.107 ± 0.158 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.331 ± 0.022 | - | 0.334 ± 0.334 | 0.437 ± 0.019 | 1.048 ± 0.229 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 0.919 ± 0.225 | - | 1.253 ± 0.772 | 1.834 ± 0.606 | 1.242 ± 0.379 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 3.104 ± 0.999 | - | 3.379 ± 2.087 | 7.225 ± 0.320 | 5.940 ± 4.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 2.704 ± 0.180 | - | 2.724 ± 0.147 | 3.560 ± 0.064 | 3.743 ± 0.466 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.005 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.214 ± 0.121 | - | 0.096 ± 0.020 | 0.106 ± 0.017 | 0.376 ± 0.079 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.006 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.003 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.017 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.016 ± 0.004 | - | 0.017 ± 0.004 | 0.023 ± 0.001 | 0.102 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.001 | 0.007 ± 0.000 | 0.035 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.003 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.020 ± 0.000 | - | 0.021 ± 0.005 | 0.029 ± 0.006 | 0.126 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 12.903 ± 1.543 | - | 15.163 ± 2.608 | 27.367 ± 0.925 | 15.879 ± 1.618 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.010 ± 0.000 | - | 0.014 ± 0.000 | 0.010 ± 0.002 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.503 ± 0.081 | - | 0.514 ± 0.053 | 0.847 ± 0.459 | 0.927 ± 0.699 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.013 ± 0.002 | - | 0.014 ± 0.003 | 0.022 ± 0.005 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.039 ± 0.003 | - | 0.096 ± 0.001 | 0.058 ± 0.008 | 0.077 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x2x2` | 0.318 ± 0.029 | - | 0.313 ± 0.036 | 0.304 ± 0.181 | 0.627 ± 0.097 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x4x4` | 2.334 ± 0.736 | - | 1.449 ± 0.515 | 1.426 ± 0.203 | 1.991 ± 0.259 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x8x8` | 5.025 ± 1.236 | - | 6.197 ± 1.750 | 5.338 ± 0.554 | 6.476 ± 2.160 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x128x128` | 1.597 ± 0.059 | - | 2.120 ± 0.871 | 1.005 ± 0.068 | 1.534 ± 1.272 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x32x32` | 0.071 ± 0.002 | - | 0.072 ± 0.006 | 0.071 ± 0.003 | 0.257 ± 0.096 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.018 ± 0.003 | 0.008 ± 0.000 | 0.048 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.001 | 0.009 ± 0.002 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x8x8` | 0.024 ± 0.015 | - | 0.016 ± 0.004 | 0.018 ± 0.000 | 0.029 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x8x8` | 0.018 ± 0.005 | - | 0.020 ± 0.004 | 0.023 ± 0.000 | 0.036 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x128x128` | 16.336 ± 3.002 | - | 17.169 ± 10.853 | 8.105 ± 0.625 | 11.622 ± 2.993 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x2x2` | 0.004 ± 0.001 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x32x32` | 0.620 ± 0.159 | - | 0.712 ± 0.266 | 0.524 ± 0.025 | 0.700 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x4x4` | 0.011 ± 0.000 | - | 0.013 ± 0.003 | 0.014 ± 0.002 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x8x8` | 0.042 ± 0.044 | - | 0.037 ± 0.001 | 0.042 ± 0.004 | 0.097 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.318 ± 0.020 | - | 0.309 ± 0.034 | 0.287 ± 0.027 | 0.657 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 1.303 ± 0.025 | - | 1.412 ± 0.510 | 1.474 ± 0.203 | 1.067 ± 0.489 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 2.950 ± 1.543 | - | 2.444 ± 0.319 | 5.733 ± 0.571 | 3.397 ± 0.818 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 1.765 ± 0.164 | - | 1.654 ± 0.070 | 1.085 ± 0.580 | 1.294 ± 0.197 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.069 ± 0.001 | - | 0.071 ± 0.009 | 0.072 ± 0.005 | 0.209 ± 0.079 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.005 ± 0.001 | - | 0.007 ± 0.000 | 0.010 ± 0.002 | 0.018 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.006 ± 0.001 | - | 0.016 ± 0.000 | 0.008 ± 0.002 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.014 ± 0.000 | - | 0.035 ± 0.001 | 0.021 ± 0.002 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.003 ± 0.001 | - | 0.010 ± 0.001 | 0.006 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.002 | 0.011 ± 0.003 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.040 ± 0.000 | - | 0.044 ± 0.025 | 0.024 ± 0.006 | 0.032 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 6.995 ± 1.006 | - | 8.594 ± 0.404 | 8.939 ± 0.452 | 5.500 ± 0.653 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.424 ± 0.088 | - | 0.385 ± 0.094 | 0.544 ± 0.028 | 0.971 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.011 ± 0.003 | - | 0.012 ± 0.000 | 0.015 ± 0.003 | 0.029 ± 0.097 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.037 ± 0.006 | - | 0.043 ± 0.005 | 0.051 ± 0.005 | 0.067 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x2x2` | 0.295 ± 0.197 | - | 0.229 ± 0.017 | 0.135 ± 0.020 | 0.796 ± 0.077 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x4x4` | 1.444 ± 0.436 | - | 2.229 ± 1.001 | 0.817 ± 0.048 | 1.947 ± 1.296 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x8x8` | 5.990 ± 0.670 | - | 4.639 ± 1.220 | 2.590 ± 0.155 | 6.930 ± 0.723 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x128x128` | 1.175 ± 0.119 | - | 1.144 ± 0.166 | 0.509 ± 0.072 | 1.157 ± 0.284 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x2x2` | 0.005 ± 0.004 | - | 0.002 ± 0.001 | 0.006 ± 0.002 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x32x32` | 0.048 ± 0.005 | - | 0.055 ± 0.007 | 0.029 ± 0.001 | 0.290 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | 0.005 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x8x8` | 0.010 ± 0.000 | - | 0.015 ± 0.002 | 0.007 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x2x2` | 0.002 ± 0.002 | - | 0.007 ± 0.005 | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.001 | 0.007 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x8x8` | 0.024 ± 0.000 | - | 0.029 ± 0.003 | 0.012 ± 0.000 | 0.072 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.007 ± 0.005 | 0.005 ± 0.000 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.002 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x8x8` | 0.030 ± 0.001 | - | 0.021 ± 0.101 | 0.014 ± 0.000 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x128x128` | 8.898 ± 2.161 | - | 7.498 ± 3.169 | 3.905 ± 1.347 | 10.566 ± 2.371 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.011 ± 0.007 | 0.005 ± 0.000 | 0.015 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x32x32` | 0.377 ± 0.010 | - | 0.665 ± 0.198 | 0.200 ± 0.009 | 0.694 ± 0.615 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.013 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x8x8` | 0.030 ± 0.002 | - | 0.044 ± 0.008 | 0.023 ± 0.000 | 0.086 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.248 ± 0.348 | - | 0.472 ± 0.447 | 0.140 ± 0.007 | 0.613 ± 0.085 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 1.282 ± 0.193 | - | 1.194 ± 0.016 | 0.820 ± 0.185 | 1.001 ± 0.094 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 2.131 ± 1.828 | - | 2.190 ± 0.464 | 2.629 ± 0.093 | 2.955 ± 0.140 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 0.771 ± 0.055 | - | 1.580 ± 0.896 | 0.509 ± 0.022 | 1.143 ± 0.142 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.005 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.089 ± 0.067 | - | 0.105 ± 0.004 | 0.032 ± 0.002 | 0.154 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.010 ± 0.000 | - | 0.014 ± 0.000 | 0.009 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.023 ± 0.000 | - | 0.028 ± 0.000 | 0.012 ± 0.003 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.007 ± 0.001 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.030 ± 0.000 | - | 0.035 ± 0.000 | 0.015 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 3.561 ± 0.906 | - | 3.852 ± 3.072 | 4.073 ± 0.132 | 4.636 ± 0.073 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.414 ± 0.135 | - | 0.493 ± 0.168 | 0.235 ± 0.008 | 0.353 ± 0.058 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.010 ± 0.000 | - | 0.013 ± 0.003 | 0.011 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.058 ± 0.001 | - | 0.062 ± 0.000 | 0.026 ± 0.006 | 0.102 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x2x2` | 0.078 ± 0.019 | - | 0.081 ± 0.009 | 0.150 ± 0.001 | 0.156 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x4x4` | 0.163 ± 0.021 | - | 0.161 ± 0.010 | 0.246 ± 0.034 | 0.305 ± 0.068 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x8x8` | 0.588 ± 0.087 | - | 0.498 ± 0.077 | 0.511 ± 0.069 | 0.838 ± 0.624 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x128x128` | 0.150 ± 0.018 | - | 0.134 ± 0.011 | 0.068 ± 0.001 | 0.134 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | 0.007 ± 0.001 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x32x32` | 0.009 ± 0.002 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | 0.049 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x4x4` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.038 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x64x24` | 0.011 ± 0.001 | - | 0.015 ± 0.003 | 0.014 ± 0.001 | 0.050 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | 0.007 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.001 | 0.008 ± 0.000 | 0.042 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.024 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | 0.008 ± 0.000 | 0.012 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x8x8` | 0.004 ± 0.001 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.105 ± 0.084 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x128x128` | 1.103 ± 0.060 | - | 1.162 ± 0.134 | 0.703 ± 0.183 | 1.001 ± 0.963 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x32x32` | 0.061 ± 0.009 | - | 0.059 ± 0.010 | 0.047 ± 0.003 | 0.093 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.001 | 0.010 ± 0.015 | 0.059 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x8x8` | 0.007 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.002 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.080 ± 0.006 | - | 0.072 ± 0.010 | 0.487 ± 0.225 | 0.184 ± 0.057 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.162 ± 0.009 | - | 0.163 ± 0.002 | 0.312 ± 0.076 | 0.237 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.475 ± 0.028 | - | 0.504 ± 0.033 | 0.906 ± 0.361 | 0.662 ± 0.076 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.315 ± 0.182 | - | 0.322 ± 0.186 | 0.107 ± 0.228 | 0.174 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.113 ± 0.118 | 0.014 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.011 ± 0.002 | - | 0.009 ± 0.000 | 0.096 ± 0.099 | 0.090 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.008 ± 0.000 | 0.152 ± 0.113 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.013 ± 0.002 | - | 0.012 ± 0.002 | 0.028 ± 0.179 | 0.071 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.128 ± 0.128 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | 0.073 ± 0.102 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.048 ± 0.111 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.028 ± 0.008 | 0.010 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.002 ± 0.001 | - | 0.009 ± 0.000 | 0.090 ± 0.091 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | 0.029 ± 0.009 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.023 ± 0.012 | 0.081 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.804 ± 0.029 | - | 0.779 ± 0.046 | 1.267 ± 1.093 | 0.822 ± 0.161 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | 0.004 ± 0.000 | 0.089 ± 0.042 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.063 ± 0.009 | - | 0.064 ± 0.113 | 0.229 ± 0.115 | 0.280 ± 0.342 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.003 ± 0.002 | - | 0.004 ± 0.000 | 0.103 ± 0.144 | 0.035 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.013 ± 0.001 | - | 0.006 ± 0.001 | 0.034 ± 0.007 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x2x2` | 0.206 ± 0.096 | - | 0.173 ± 0.020 | 0.327 ± 0.202 | 0.646 ± 0.286 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x4x4` | 0.380 ± 0.012 | - | 0.407 ± 0.016 | 0.556 ± 0.240 | 1.413 ± 0.651 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x8x8` | 1.481 ± 0.576 | - | 1.478 ± 0.445 | 2.296 ± 0.953 | 1.903 ± 0.710 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x128x128` | 0.400 ± 0.072 | - | 0.975 ± 0.590 | 0.362 ± 0.261 | 0.512 ± 0.149 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.003 ± 0.000 | 0.129 ± 0.153 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x32x32` | 0.021 ± 0.001 | - | 0.021 ± 0.000 | 0.020 ± 0.004 | 0.061 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x4x4` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x64x24` | 0.022 ± 0.001 | - | 0.023 ± 0.000 | 0.017 ± 0.001 | 0.061 ± 0.062 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.008 ± 0.001 | 0.005 ± 0.000 | 0.013 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x4x4` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.014 ± 0.083 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.002 | 0.016 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x2x2` | 0.005 ± 0.001 | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x128x128` | 4.398 ± 3.910 | - | 4.349 ± 0.804 | 3.467 ± 0.568 | 4.322 ± 1.684 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.001 | 0.005 ± 0.000 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x32x32` | 0.155 ± 0.013 | - | 0.155 ± 0.025 | 0.151 ± 0.015 | 0.228 ± 0.063 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x4x4` | 0.005 ± 0.001 | - | 0.005 ± 0.001 | 0.008 ± 0.002 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x8x8` | 0.009 ± 0.002 | - | 0.010 ± 0.000 | 0.012 ± 0.000 | 0.031 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.159 ± 0.013 | - | 0.150 ± 0.001 | 0.396 ± 0.058 | 0.426 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.417 ± 0.123 | - | 0.370 ± 0.174 | 1.062 ± 0.241 | 0.744 ± 0.167 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.853 ± 0.052 | - | 0.839 ± 0.092 | 1.986 ± 0.717 | 1.320 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.428 ± 0.025 | - | 0.420 ± 0.010 | 0.427 ± 0.141 | 0.402 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.009 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.025 ± 0.002 | - | 0.024 ± 0.004 | 0.045 ± 0.050 | 0.098 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.014 ± 0.016 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.023 ± 0.003 | - | 0.028 ± 0.005 | 0.050 ± 0.016 | 0.073 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.029 ± 0.017 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.021 ± 0.010 | 0.034 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.002 ± 0.001 | - | 0.004 ± 0.000 | 0.029 ± 0.043 | 0.014 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.005 ± 0.001 | - | 0.005 ± 0.001 | 0.060 ± 0.048 | 0.017 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.028 ± 0.017 | 0.036 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.003 ± 0.019 | - | 0.004 ± 0.000 | 0.028 ± 0.038 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.005 ± 0.001 | - | 0.006 ± 0.000 | 0.077 ± 0.053 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 1.725 ± 1.429 | - | 3.076 ± 0.458 | 3.455 ± 0.702 | 1.630 ± 0.071 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | 0.025 ± 0.001 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.169 ± 0.025 | - | 0.170 ± 0.019 | 0.162 ± 0.049 | 0.223 ± 0.123 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.011 ± 0.000 | - | 0.005 ± 0.000 | 0.036 ± 0.039 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.009 ± 0.000 | - | 0.012 ± 0.001 | 0.030 ± 0.003 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.104 ± 0.017 | - | 0.077 ± 0.010 | 0.108 ± 0.007 | 0.171 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.188 ± 0.085 | - | 0.201 ± 0.225 | 0.343 ± 0.567 | 0.383 ± 0.451 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.440 ± 0.145 | - | 0.407 ± 0.044 | 0.522 ± 0.391 | 0.490 ± 0.112 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x128x128,rhs=1` | 0.094 ± 0.010 | - | 0.088 ± 0.001 | 0.066 ± 0.053 | 0.124 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.003 | - | 0.016 ± 0.016 | 0.010 ± 0.001 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x32x32,rhs=1` | 0.006 ± 0.001 | - | 0.009 ± 0.001 | 0.017 ± 0.005 | 0.044 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x4x4,rhs=1` | 0.001 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.001 | - | 0.006 ± 0.009 | 0.011 ± 0.002 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.001 | 0.009 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.010 ± 0.006 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x8x8,rhs=1` | 0.006 ± 0.001 | - | 0.006 ± 0.000 | 0.011 ± 0.002 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.012 ± 0.011 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.014 ± 0.001 | 0.010 ± 0.000 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.003 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x128x128,rhs=1` | 2.045 ± 0.571 | - | 1.796 ± 0.879 | 0.462 ± 0.382 | 0.581 ± 1.249 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.003 | 0.013 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x32x32,rhs=1` | 0.035 ± 0.005 | - | 0.040 ± 0.001 | 0.106 ± 0.032 | 0.245 ± 0.104 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x4x4,rhs=1` | 0.007 ± 0.003 | - | 0.015 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.002 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.110 ± 0.012 | - | 0.087 ± 0.004 | 0.148 ± 0.024 | 0.146 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.166 ± 0.016 | - | 0.159 ± 0.123 | 0.463 ± 0.072 | 0.315 ± 0.112 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.294 ± 0.054 | - | 0.346 ± 0.068 | 0.578 ± 0.301 | 0.700 ± 0.569 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.143 ± 0.049 | - | 0.166 ± 0.120 | 0.074 ± 0.013 | 0.232 ± 0.180 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.008 | 0.013 ± 0.001 | 0.010 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.020 ± 0.001 | 0.080 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.001 ± 0.000 | - | 0.006 ± 0.000 | 0.014 ± 0.003 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.006 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.015 ± 0.004 | 0.013 ± 0.007 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.014 ± 0.007 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.016 ± 0.000 | 0.015 ± 0.006 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.002 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.004 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.004 ± 0.001 | - | 0.006 ± 0.001 | 0.034 ± 0.041 | 0.029 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.653 ± 0.052 | - | 0.623 ± 0.160 | 0.398 ± 0.259 | 0.783 ± 0.232 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.031 ± 0.004 | 0.011 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.038 ± 0.006 | - | 0.043 ± 0.008 | 0.072 ± 0.019 | 0.206 ± 0.083 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.025 ± 0.010 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.005 ± 0.001 | - | 0.007 ± 0.000 | 0.148 ± 0.160 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x2x2` | 0.845 ± 0.187 | - | 0.738 ± 0.062 | 1.271 ± 0.037 | 3.197 ± 0.137 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x4x4` | 3.180 ± 0.464 | - | 2.986 ± 0.368 | 4.871 ± 0.871 | 8.640 ± 4.468 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x8x8` | 11.912 ± 1.108 | - | 10.848 ± 2.266 | 19.108 ± 7.902 | 24.911 ± 3.582 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x128x128` | 5.887 ± 1.018 | - | 5.218 ± 0.936 | 4.891 ± 0.800 | 5.538 ± 0.060 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x2x2` | 0.002 ± 0.026 | - | 0.003 ± 0.000 | 0.025 ± 0.001 | 0.021 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x32x32` | 0.160 ± 0.022 | - | 0.157 ± 0.013 | 0.205 ± 0.019 | 0.611 ± 0.104 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.001 | 0.010 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x64x24` | 0.352 ± 0.194 | - | 0.136 ± 0.017 | 0.183 ± 0.139 | 0.222 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x8x8` | 0.024 ± 0.000 | - | 0.028 ± 0.001 | 0.023 ± 0.004 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x2x2` | 0.005 ± 0.001 | - | 0.005 ± 0.001 | 0.031 ± 0.014 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x4x4` | 0.012 ± 0.001 | - | 0.010 ± 0.000 | 0.018 ± 0.003 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x8x8` | 0.062 ± 0.000 | - | 0.065 ± 0.001 | 0.058 ± 0.011 | 0.064 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.001 | 0.032 ± 0.001 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x4x4` | 0.012 ± 0.001 | - | 0.014 ± 0.003 | 0.023 ± 0.005 | 0.038 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x8x8` | 0.082 ± 0.002 | - | 0.084 ± 0.002 | 0.076 ± 0.011 | 0.088 ± 0.071 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x128x128` | 42.505 ± 2.515 | - | 48.084 ± 6.774 | 43.767 ± 6.766 | 45.976 ± 2.976 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x2x2` | 0.010 ± 0.002 | - | 0.010 ± 0.002 | 0.046 ± 0.003 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x32x32` | 1.528 ± 0.972 | - | 1.290 ± 0.266 | 2.006 ± 0.976 | 2.225 ± 0.514 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x4x4` | 0.024 ± 0.004 | - | 0.028 ± 0.001 | 0.044 ± 0.011 | 0.065 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x8x8` | 0.159 ± 0.003 | - | 0.160 ± 0.002 | 0.165 ± 0.055 | 0.188 ± 0.106 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 0.817 ± 0.080 | - | 0.792 ± 0.035 | 1.320 ± 0.178 | 3.137 ± 0.253 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 1.501 ± 0.038 | - | 1.575 ± 0.266 | 4.563 ± 0.134 | 5.027 ± 0.314 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 5.216 ± 0.456 | - | 5.258 ± 0.618 | 16.772 ± 1.249 | 11.128 ± 3.297 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 4.911 ± 1.307 | - | 4.977 ± 0.286 | 4.545 ± 0.419 | 5.478 ± 0.731 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.002 | 0.054 ± 0.134 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.155 ± 0.016 | - | 0.167 ± 0.011 | 0.177 ± 0.006 | 0.242 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.005 ± 0.001 | - | 0.006 ± 0.000 | 0.013 ± 0.003 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.352 ± 0.225 | - | 0.138 ± 0.006 | 0.246 ± 0.037 | 0.273 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.013 ± 0.016 | - | 0.014 ± 0.001 | 0.021 ± 0.001 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.001 | 0.010 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.010 ± 0.000 | - | 0.010 ± 0.003 | 0.019 ± 0.002 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.027 ± 0.000 | - | 0.033 ± 0.003 | 0.056 ± 0.007 | 0.065 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.006 ± 0.001 | - | 0.006 ± 0.001 | 0.012 ± 0.003 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.015 ± 0.001 | - | 0.016 ± 0.001 | 0.028 ± 0.002 | 0.036 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.045 ± 0.045 | - | 0.039 ± 0.007 | 0.070 ± 0.010 | 0.081 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 19.703 ± 2.170 | - | 21.106 ± 3.880 | 47.121 ± 4.993 | 22.866 ± 1.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.009 ± 0.001 | - | 0.008 ± 0.002 | 0.019 ± 0.002 | 0.036 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 0.801 ± 0.042 | - | 0.850 ± 0.097 | 1.433 ± 0.053 | 1.308 ± 0.107 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.027 ± 0.006 | - | 0.023 ± 0.003 | 0.048 ± 0.007 | 0.166 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.078 ± 0.006 | - | 0.076 ± 0.009 | 0.121 ± 0.005 | 0.426 ± 0.126 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x2x2` | 0.581 ± 0.092 | - | 0.574 ± 0.065 | 0.822 ± 0.754 | 4.040 ± 2.329 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x4x4` | 2.861 ± 0.505 | - | 2.402 ± 1.155 | 2.931 ± 0.239 | 8.197 ± 4.852 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x8x8` | 8.931 ± 0.889 | - | 10.248 ± 2.035 | 11.217 ± 1.142 | 15.557 ± 9.428 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x128x128` | 3.628 ± 2.129 | - | 2.250 ± 0.274 | 1.677 ± 0.981 | 2.231 ± 0.600 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x2x2` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x32x32` | 0.122 ± 0.046 | - | 0.116 ± 0.012 | 0.131 ± 0.005 | 0.400 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.007 | 0.027 ± 0.001 | 0.050 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x64x24` | 0.090 ± 0.012 | - | 0.080 ± 0.007 | 0.108 ± 0.008 | 0.143 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x8x8` | 0.010 ± 0.001 | - | 0.011 ± 0.002 | 0.021 ± 0.001 | 0.034 ± 0.150 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.044 ± 0.003 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x8x8` | 0.024 ± 0.004 | - | 0.026 ± 0.005 | 0.040 ± 0.002 | 0.046 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.003 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x4x4` | 0.011 ± 0.003 | - | 0.011 ± 0.000 | 0.054 ± 0.001 | 0.081 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x8x8` | 0.029 ± 0.004 | - | 0.033 ± 0.006 | 0.045 ± 0.004 | 0.153 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x128x128` | 18.513 ± 1.283 | - | 17.160 ± 1.362 | 13.750 ± 1.770 | 16.372 ± 4.879 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.002 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x32x32` | 2.202 ± 0.219 | - | 1.167 ± 0.473 | 0.960 ± 0.032 | 2.675 ± 0.550 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x4x4` | 0.018 ± 0.000 | - | 0.019 ± 0.000 | 0.080 ± 0.003 | 0.061 ± 0.152 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x8x8` | 0.134 ± 0.007 | - | 0.067 ± 0.018 | 0.092 ± 0.006 | 0.336 ± 0.071 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.496 ± 0.012 | - | 0.550 ± 0.062 | 0.630 ± 0.021 | 2.661 ± 0.503 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 2.276 ± 0.049 | - | 2.350 ± 1.940 | 3.066 ± 0.158 | 2.683 ± 1.146 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 4.186 ± 0.374 | - | 4.126 ± 0.544 | 11.131 ± 0.797 | 7.296 ± 0.994 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 2.252 ± 0.326 | - | 2.179 ± 0.162 | 1.564 ± 0.058 | 1.908 ± 0.213 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.105 ± 0.011 | - | 0.108 ± 0.010 | 0.123 ± 0.005 | 0.222 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.004 ± 0.001 | - | 0.006 ± 0.000 | 0.011 ± 0.002 | 0.050 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.083 ± 0.012 | - | 0.083 ± 0.014 | 0.105 ± 0.014 | 0.183 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.002 | 0.021 ± 0.005 | 0.029 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.051 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.008 ± 0.002 | - | 0.009 ± 0.000 | 0.014 ± 0.001 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.025 ± 0.005 | - | 0.028 ± 0.003 | 0.038 ± 0.008 | 0.047 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | 0.020 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.021 ± 0.003 | 0.032 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.029 ± 0.004 | - | 0.030 ± 0.003 | 0.050 ± 0.007 | 0.064 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 10.895 ± 1.632 | - | 8.704 ± 2.111 | 12.723 ± 2.017 | 8.687 ± 1.995 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.003 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 0.488 ± 0.162 | - | 0.605 ± 0.031 | 0.969 ± 0.033 | 1.650 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.018 ± 0.000 | - | 0.045 ± 0.000 | 0.030 ± 0.001 | 0.044 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.062 ± 0.008 | - | 0.066 ± 0.010 | 0.096 ± 0.010 | 0.232 ± 0.071 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x2x2` | 0.329 ± 0.024 | - | unsupported | 0.238 ± 0.016 | 3.020 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x4x4` | 1.594 ± 0.035 | - | unsupported | 1.943 ± 0.471 | 3.921 ± 3.084 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x8x8` | 5.472 ± 2.218 | - | unsupported | 4.559 ± 1.043 | 6.598 ± 3.288 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x128x128` | 1.259 ± 0.161 | - | unsupported | 0.921 ± 0.332 | 0.818 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | unsupported | 0.006 ± 0.002 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x32x32` | 0.046 ± 0.001 | - | unsupported | 0.049 ± 0.013 | 0.048 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | unsupported | 0.007 ± 0.002 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x64x24` | 0.042 ± 0.010 | - | unsupported | 0.040 ± 0.004 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x8x8` | 0.005 ± 0.035 | - | unsupported | 0.011 ± 0.003 | 0.042 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | 0.006 ± 0.003 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x8x8` | 0.028 ± 0.010 | - | unsupported | 0.017 ± 0.005 | 0.063 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.040 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | unsupported | 0.010 ± 0.003 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x8x8` | 0.037 ± 0.007 | - | unsupported | 0.025 ± 0.005 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x128x128` | 10.867 ± 2.166 | - | unsupported | 7.091 ± 0.697 | 6.845 ± 6.319 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.051 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x32x32` | 0.425 ± 0.485 | - | unsupported | 0.357 ± 0.118 | 0.717 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | unsupported | 0.017 ± 0.004 | 0.075 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x8x8` | 0.035 ± 0.003 | - | unsupported | 0.183 ± 0.283 | 0.123 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.387 ± 0.003 | - | unsupported | 0.274 ± 0.130 | 1.473 ± 0.066 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 1.647 ± 0.063 | - | unsupported | 2.077 ± 0.423 | 1.821 ± 0.305 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 2.350 ± 0.029 | - | unsupported | 5.918 ± 1.117 | 2.822 ± 0.305 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 1.283 ± 0.041 | - | unsupported | 1.069 ± 0.174 | 0.969 ± 0.133 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | 0.008 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.047 ± 0.009 | - | unsupported | 0.052 ± 0.008 | 0.050 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | unsupported | 0.007 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.044 ± 0.006 | - | unsupported | 0.090 ± 0.061 | 0.040 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | unsupported | 0.013 ± 0.017 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | 0.009 ± 0.022 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | unsupported | 0.011 ± 0.008 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.013 ± 0.000 | - | unsupported | 0.021 ± 0.002 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | 0.008 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | unsupported | 0.011 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.018 ± 0.000 | - | unsupported | 0.022 ± 0.017 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 5.452 ± 0.660 | - | unsupported | 10.360 ± 2.210 | 3.293 ± 0.695 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.004 ± 0.001 | - | unsupported | 0.010 ± 0.005 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.222 ± 0.045 | - | unsupported | 0.358 ± 0.082 | 0.227 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.015 ± 0.001 | - | unsupported | 0.016 ± 0.007 | 0.031 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.034 ± 0.000 | - | unsupported | 0.045 ± 0.016 | 0.055 ± 0.010 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x16x16,rhs=1` | 1.050 ± 0.429 | - | unsupported | 0.880 ± 0.122 | 2.922 ± 0.243 | 3.657 ± 1.269 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x2x2,rhs=1` | 0.060 ± 0.012 | - | unsupported | 0.086 ± 0.012 | 0.141 ± 0.005 | 0.060 ± 0.014 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x4x4,rhs=1` | 0.100 ± 0.010 | - | unsupported | 0.144 ± 0.037 | 0.198 ± 0.036 | 0.218 ± 0.185 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x8x8,rhs=1` | 0.244 ± 0.421 | - | unsupported | 0.285 ± 0.017 | 0.403 ± 0.073 | 0.704 ± 0.108 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.787 ± 0.511 | - | unsupported | 0.931 ± 0.245 | 0.625 ± 0.087 | 6.211 ± 2.168 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.150 ± 0.002 | - | unsupported | 0.233 ± 0.100 | 0.191 ± 0.021 | 0.154 ± 0.075 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.251 ± 0.006 | - | unsupported | 0.145 ± 0.014 | 0.243 ± 0.010 | 0.220 ± 0.012 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.562 ± 0.005 | - | unsupported | 0.370 ± 0.121 | 0.542 ± 0.411 | 1.484 ± 0.569 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.479 ± 0.445 | - | unsupported | 0.204 ± 0.048 | 0.485 ± 0.153 | 0.615 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.096 ± 0.110 | - | unsupported | 0.046 ± 0.009 | 0.087 ± 0.012 | 0.061 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.048 ± 0.021 | - | unsupported | 0.050 ± 0.000 | 0.111 ± 0.074 | 0.165 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.164 ± 0.244 | - | unsupported | 0.097 ± 0.048 | 0.166 ± 0.004 | 0.257 ± 0.126 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.632 ± 0.262 | - | unsupported | 0.265 ± 0.031 | 0.499 ± 0.027 | 0.474 ± 0.020 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.097 ± 0.002 | - | unsupported | 0.090 ± 0.069 | 0.096 ± 0.013 | 0.065 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.127 ± 0.007 | - | unsupported | 0.054 ± 0.013 | 0.159 ± 0.038 | 0.101 ± 0.006 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.146 ± 0.014 | - | unsupported | 0.099 ± 0.025 | 0.190 ± 0.024 | 0.242 ± 0.019 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.230 ± 0.153 | - | 0.227 ± 0.067 | 0.121 ± 0.036 | 0.215 ± 0.094 | 0.258 ± 0.038 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.024 ± 0.008 | - | 0.024 ± 0.002 | 0.032 ± 0.040 | 0.025 ± 0.006 | 0.029 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.027 ± 0.000 | - | 0.030 ± 0.008 | 0.028 ± 0.007 | 0.103 ± 0.016 | 0.044 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.065 ± 0.009 | - | 0.073 ± 0.009 | 0.043 ± 0.003 | 0.188 ± 0.183 | 0.111 ± 0.026 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.204 ± 0.010 | - | 0.201 ± 0.010 | 0.093 ± 0.016 | 0.237 ± 0.075 | 0.241 ± 0.017 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.068 ± 0.000 | - | 0.077 ± 0.001 | 0.028 ± 0.006 | 0.025 ± 0.002 | 0.029 ± 0.007 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.026 ± 0.008 | - | 0.028 ± 0.007 | 0.031 ± 0.011 | 0.033 ± 0.005 | 0.044 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.073 ± 0.013 | - | 0.069 ± 0.015 | 0.043 ± 0.002 | 0.077 ± 0.002 | 0.110 ± 0.013 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 1 | `1536x1536` | 37.174 ± 3.523 | - | 43.013 ± 3.028 | 25.862 ± 2.000 | 19.984 ± 2.735 | 39.798 ± 4.251 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 42.564 ± 10.788 | - | 38.454 ± 9.997 | 22.554 ± 9.457 | 12.098 ± 1.883 | 361.928 ± 46.029 | - |
| cpu/linalg_uncovered | `det` | f64 | 1 | `1024x1024` | 26.308 ± 0.737 | - | 22.914 ± 0.892 | 10.900 ± 3.229 | 9.939 ± 11.274 | 22.464 ± 1.595 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 28.038 ± 8.317 | - | 23.189 ± 14.910 | 11.563 ± 2.929 | 9.764 ± 0.358 | 538.046 ± 288.851 | - |
| cpu/linalg_uncovered | `eig` | f64 | 1 | `160x160` | 7.578 ± 0.490 | - | 7.314 ± 0.498 | 8.209 ± 0.869 | 9.594 ± 0.662 | 6.277 ± 0.124 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 8.770 ± 0.645 | - | 11.117 ± 3.015 | 8.399 ± 1.850 | 9.306 ± 3.803 | 321.191 ± 33.383 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 1 | `192x192` | 8.696 ± 1.602 | - | 8.350 ± 0.397 | 9.335 ± 0.779 | 8.363 ± 1.711 | 8.422 ± 0.335 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 16.418 ± 5.526 | - | 16.043 ± 2.264 | 9.552 ± 6.005 | 7.526 ± 0.301 | 272.804 ± 268.321 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 1 | `512x512` | 20.927 ± 3.085 | - | 21.011 ± 1.581 | 24.129 ± 0.886 | 32.647 ± 1.484 | 14.225 ± 2.347 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 26.206 ± 6.129 | - | 22.857 ± 6.405 | 23.697 ± 2.337 | 28.634 ± 1.278 | 703.872 ± 721.580 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `256x128` | 0.348 ± 0.024 | 0.399 ± 0.030 | unsupported | 0.321 ± 0.006 | 0.557 ± 0.183 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `768x384` | 7.787 ± 0.836 | 9.370 ± 1.841 | unsupported | 4.938 ± 1.084 | 6.066 ± 1.639 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.791 ± 0.126 | 0.809 ± 0.279 | unsupported | 0.325 ± 0.024 | 0.463 ± 0.012 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 8.828 ± 1.141 | 11.062 ± 1.561 | unsupported | 3.632 ± 0.703 | 4.248 ± 0.314 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 1 | `768x768` | 39.695 ± 2.059 | - | 50.142 ± 6.282 | 10.334 ± 1.394 | 17.085 ± 7.598 | 35.490 ± 3.879 | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 31.746 ± 5.618 | - | 36.346 ± 5.503 | 10.825 ± 1.400 | 12.656 ± 7.080 | 401.150 ± 73.125 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 1 | `768x384,rhs=16` | - | 20.115 ± 1.690 | 19.638 ± 3.462 | 5.670 ± 1.087 | 34.978 ± 1.916 | 11.889 ± 5.913 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 20.039 ± 1.098 | 27.050 ± 8.822 | 5.831 ± 0.616 | 43.174 ± 9.077 | 291.069 ± 75.609 | - |
| cpu/linalg_uncovered | `lu` | f64 | 1 | `1024x1024` | 28.319 ± 6.438 | - | 27.232 ± 1.733 | 13.166 ± 2.636 | 15.888 ± 0.956 | 27.639 ± 7.767 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 27.525 ± 3.833 | - | 27.739 ± 3.462 | 13.391 ± 1.735 | 20.624 ± 9.808 | 249.290 ± 52.427 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 1 | `2048x2048` | 0.911 ± 0.291 | - | 0.793 ± 0.256 | 2.338 ± 0.185 | 11.063 ± 6.016 | 5.963 ± 0.577 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 0.799 ± 0.052 | - | 0.847 ± 0.103 | 2.306 ± 0.049 | 4.561 ± 0.566 | 9.141 ± 2.356 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 1 | `512x256` | 26.868 ± 11.474 | - | 22.512 ± 2.982 | 13.170 ± 2.862 | 18.220 ± 4.049 | 23.475 ± 5.647 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 21.928 ± 4.966 | - | 21.261 ± 2.807 | 18.826 ± 11.549 | 16.015 ± 28.894 | 1002.114 ± 72.528 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 1 | `512x256` | 25.919 ± 12.311 | - | 25.377 ± 10.927 | 12.020 ± 1.061 | 15.291 ± 2.946 | 25.660 ± 7.055 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 24.280 ± 2.618 | - | 20.205 ± 1.430 | 15.080 ± 6.579 | 28.133 ± 5.754 | 976.816 ± 66.058 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `256x128` | 1.265 ± 0.080 | 1.250 ± 0.124 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `768x384` | 45.724 ± 3.888 | 38.820 ± 14.615 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 1.325 ± 0.160 | 1.263 ± 0.378 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 26.532 ± 2.079 | 24.919 ± 2.485 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `256x128` | 1.205 ± 0.122 | 1.226 ± 0.055 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `768x384` | 36.838 ± 2.974 | 47.301 ± 12.001 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 1.180 ± 0.093 | 1.271 ± 0.078 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 25.651 ± 2.854 | 29.285 ± 6.518 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 1 | `1024x1024` | 26.353 ± 1.634 | - | 22.969 ± 0.716 | 9.423 ± 1.627 | 13.705 ± 6.722 | 22.743 ± 13.400 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 25.514 ± 3.506 | - | 24.295 ± 4.219 | 13.933 ± 4.029 | 11.065 ± 3.253 | 247.090 ± 49.359 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 1 | `768x384` | - | 65.624 ± 3.434 | 66.399 ± 3.024 | 41.931 ± 4.796 | 43.029 ± 3.557 | 78.722 ± 6.288 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 66.908 ± 7.177 | 71.433 ± 7.305 | 44.579 ± 6.408 | 45.539 ± 10.816 | 1812.826 ± 208.035 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 1 | `4096x4096,rhs=64` | 38.944 ± 1.934 | - | 40.939 ± 2.189 | 20.575 ± 9.700 | 100.717 ± 10.257 | 34.414 ± 14.138 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 40.883 ± 7.095 | - | 32.816 ± 4.418 | 14.933 ± 1.228 | 45.822 ± 6.421 | 33.286 ± 14.610 | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | 0.348 ± 0.108 | 0.262 ± 0.077 | unsupported | 0.060 ± 0.012 | 0.046 ± 0.040 | - | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | 4.509 ± 2.235 | 4.753 ± 1.646 | unsupported | 1.576 ± 2.900 | 0.612 ± 0.242 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.192 ± 0.017 | 0.201 ± 0.020 | unsupported | 0.086 ± 0.027 | 0.049 ± 0.028 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 2.388 ± 1.344 | 2.349 ± 0.518 | unsupported | 0.756 ± 0.209 | 0.726 ± 0.525 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | 0.095 ± 0.022 | 0.116 ± 0.069 | unsupported | 0.111 ± 0.026 | 0.208 ± 0.039 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | 1.955 ± 1.817 | 1.393 ± 0.505 | unsupported | 2.110 ± 1.202 | 4.345 ± 2.121 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.084 ± 0.110 | 0.107 ± 0.085 | unsupported | 0.084 ± 0.004 | 0.328 ± 0.230 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 1.129 ± 0.383 | 1.228 ± 0.186 | unsupported | 1.189 ± 0.339 | 1.832 ± 0.518 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | 0.394 ± 0.078 | 0.398 ± 0.169 | unsupported | 0.369 ± 0.086 | 0.112 ± 0.034 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | 6.294 ± 2.001 | 5.626 ± 1.071 | unsupported | 5.162 ± 0.187 | 1.318 ± 0.435 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.306 ± 0.150 | 0.321 ± 0.041 | unsupported | 0.246 ± 0.036 | 0.240 ± 0.029 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 3.260 ± 0.638 | 3.068 ± 0.808 | unsupported | 3.050 ± 0.941 | 0.802 ± 0.405 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `1024x64` | 0.052 ± 0.003 | 0.065 ± 0.005 | unsupported | 0.062 ± 0.037 | 0.107 ± 0.028 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `4096x256` | 0.622 ± 0.029 | 0.702 ± 0.060 | unsupported | 0.568 ± 0.039 | 1.704 ± 1.275 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.054 ± 0.001 | 0.074 ± 0.036 | unsupported | 0.103 ± 0.021 | 0.183 ± 0.017 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 1.847 ± 0.915 | 1.830 ± 1.090 | unsupported | 0.520 ± 0.150 | 0.968 ± 0.117 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `1024x64` | 0.100 ± 0.035 | 0.106 ± 0.007 | unsupported | 0.129 ± 0.036 | 0.141 ± 0.034 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `4096x256` | 1.449 ± 0.128 | 1.592 ± 0.228 | unsupported | 1.567 ± 0.036 | 1.735 ± 0.358 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.104 ± 0.039 | 0.115 ± 0.022 | unsupported | 0.081 ± 0.016 | 0.288 ± 0.027 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 2.470 ± 0.387 | 2.390 ± 0.342 | unsupported | 0.884 ± 0.227 | 1.746 ± 0.358 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `1024x64` | 0.113 ± 0.007 | 0.125 ± 0.009 | unsupported | unsupported | 0.150 ± 0.017 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `4096x256` | 1.793 ± 0.101 | 1.735 ± 0.214 | unsupported | unsupported | 2.914 ± 0.973 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.137 ± 0.035 | 0.135 ± 0.030 | unsupported | unsupported | 0.330 ± 0.073 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 2.633 ± 0.091 | 2.818 ± 0.758 | unsupported | unsupported | 2.180 ± 0.402 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `1024x64` | 0.029 ± 0.001 | 0.022 ± 0.027 | unsupported | 0.008 ± 0.001 | 0.058 ± 0.014 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `4096x256` | 0.126 ± 0.052 | 0.115 ± 0.022 | unsupported | 0.063 ± 0.012 | 0.850 ± 0.472 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.012 ± 0.001 | 0.016 ± 0.005 | unsupported | 0.031 ± 0.008 | 0.076 ± 0.045 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.289 ± 0.094 | 0.267 ± 0.032 | unsupported | 0.093 ± 0.020 | 0.149 ± 0.180 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `1024x64` | 0.027 ± 0.001 | 0.035 ± 0.004 | unsupported | 0.028 ± 0.003 | 0.092 ± 0.032 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `4096x256` | 0.332 ± 0.024 | 0.352 ± 0.337 | unsupported | 0.353 ± 0.017 | 1.114 ± 1.158 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.029 ± 0.003 | 0.037 ± 0.003 | unsupported | 0.126 ± 0.019 | 0.167 ± 0.074 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 1.254 ± 1.316 | 0.747 ± 0.219 | unsupported | 0.623 ± 0.411 | 0.842 ± 0.208 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | 0.079 ± 0.047 | 0.061 ± 0.008 | unsupported | 0.086 ± 0.011 | 0.113 ± 0.012 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | 1.333 ± 0.799 | 1.426 ± 0.855 | unsupported | 1.708 ± 0.912 | 1.735 ± 1.099 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.068 ± 0.019 | 0.062 ± 0.026 | unsupported | 0.085 ± 0.024 | 0.094 ± 0.054 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.558 ± 0.148 | 0.636 ± 0.264 | unsupported | 0.958 ± 0.112 | 0.672 ± 0.227 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | 0.080 ± 0.039 | 0.057 ± 0.014 | unsupported | 0.148 ± 0.132 | 0.113 ± 0.009 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | 1.171 ± 1.388 | 1.511 ± 0.384 | unsupported | 2.762 ± 1.399 | 1.273 ± 1.451 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.059 ± 0.078 | 0.041 ± 0.032 | unsupported | 0.101 ± 0.023 | 0.115 ± 0.053 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 0.861 ± 0.199 | 0.952 ± 0.419 | unsupported | 1.066 ± 0.054 | 0.614 ± 0.175 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `1024x64` | 0.098 ± 0.015 | 0.102 ± 0.002 | unsupported | 0.107 ± 0.004 | 0.167 ± 0.049 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `4096x256` | 1.286 ± 0.147 | 1.506 ± 0.178 | unsupported | 1.817 ± 0.210 | 1.666 ± 1.006 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.126 ± 0.062 | 0.116 ± 0.009 | unsupported | 0.081 ± 0.007 | 0.299 ± 0.014 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 2.142 ± 0.356 | 2.305 ± 0.427 | unsupported | 1.137 ± 0.211 | 1.442 ± 0.335 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | 0.244 ± 0.015 | 0.249 ± 0.025 | unsupported | 0.365 ± 0.080 | 0.421 ± 0.076 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | 6.672 ± 1.562 | 5.877 ± 1.777 | unsupported | 9.094 ± 4.451 | 6.194 ± 1.332 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.287 ± 0.030 | 0.293 ± 0.267 | unsupported | 0.237 ± 0.051 | 0.238 ± 0.055 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 2.840 ± 0.322 | 3.172 ± 0.202 | unsupported | 3.499 ± 1.196 | 3.289 ± 0.680 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `1024x64` | 0.567 ± 0.099 | 0.796 ± 0.193 | unsupported | 0.142 ± 0.017 | 0.145 ± 0.061 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `4096x256` | 12.203 ± 1.573 | 14.811 ± 2.478 | unsupported | 2.393 ± 0.424 | 2.276 ± 1.255 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 1.194 ± 0.325 | 1.177 ± 0.485 | unsupported | 0.282 ± 0.083 | 0.161 ± 0.065 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 13.073 ± 4.510 | 14.152 ± 3.682 | unsupported | 1.692 ± 0.530 | 1.260 ± 0.128 | - | - |
| cpu/output_reuse | `add_into` | f64 | 1 | `33554432` | 14.594 ± 1.193 | - | unsupported | 23.809 ± 6.457 | - | 24.608 ± 4.213 | 25.948 ± 3.025 |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 22.993 ± 3.936 | - | unsupported | 20.097 ± 2.578 | - | 21.890 ± 4.149 | 21.790 ± 1.661 |
| cpu/output_reuse | `conj_into` | c64 | 1 | `16777216` | 10.048 ± 2.993 | - | unsupported | 14.648 ± 1.647 | - | 15.916 ± 6.013 | 15.673 ± 2.462 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 15.206 ± 3.694 | - | unsupported | 12.935 ± 1.174 | - | 10.942 ± 0.909 | 11.341 ± 0.630 |
| cpu/output_reuse | `copy_read_into` | f64 | 1 | `33554432` | 9.084 ± 0.332 | - | unsupported | 12.185 ± 0.848 | - | 15.263 ± 3.550 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 14.164 ± 2.467 | - | unsupported | 12.592 ± 1.641 | - | 10.616 ± 1.356 | - |
| cpu/output_reuse | `div_into` | f64 | 1 | `33554432` | 17.885 ± 0.610 | - | unsupported | 21.444 ± 6.323 | - | 34.282 ± 5.712 | 33.214 ± 8.087 |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 24.909 ± 2.683 | - | unsupported | 20.795 ± 2.297 | - | 17.871 ± 1.374 | 18.665 ± 2.437 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 1 | `1024x1024` | 50.899 ± 1.602 | - | unsupported | 14.625 ± 8.568 | - | 69.665 ± 10.039 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 31.743 ± 2.522 | - | unsupported | 14.850 ± 8.627 | - | 26.500 ± 3.478 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 1 | `1024x1024` | 48.071 ± 2.874 | - | unsupported | 15.780 ± 2.838 | - | 73.828 ± 11.658 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 28.883 ± 5.487 | - | unsupported | 13.404 ± 0.375 | - | 24.135 ± 4.524 | - |
| cpu/output_reuse | `mul_into` | f64 | 1 | `33554432` | 15.576 ± 0.126 | - | unsupported | 25.935 ± 4.311 | - | 34.395 ± 7.314 | 35.783 ± 11.249 |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 23.949 ± 4.043 | - | unsupported | 20.839 ± 2.722 | - | 18.891 ± 3.008 | 20.841 ± 1.175 |
| cpu/output_reuse | `neg_into` | f64 | 1 | `33554432` | 11.887 ± 0.646 | - | unsupported | 12.808 ± 0.635 | - | 20.188 ± 6.404 | 25.848 ± 18.913 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 15.010 ± 2.176 | - | unsupported | 13.182 ± 0.806 | - | 10.226 ± 0.957 | 10.306 ± 0.572 |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `256x256,rhs=16` | 0.519 ± 0.069 | unsupported | unsupported | 0.304 ± 0.049 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `768x768,rhs=16` | 10.334 ± 0.281 | unsupported | unsupported | 4.393 ± 0.463 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 1.053 ± 0.311 | unsupported | unsupported | 0.283 ± 0.012 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 12.510 ± 2.178 | unsupported | unsupported | 2.876 ± 0.117 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 1 | `33554432` | 15.325 ± 1.375 | - | unsupported | 22.315 ± 6.257 | - | 25.105 ± 2.915 | 33.147 ± 9.088 |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 22.057 ± 3.582 | - | unsupported | 18.308 ± 2.109 | - | 19.877 ± 3.220 | 21.830 ± 3.919 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 1 | `8192x1 -> 8192x4096` | 7.650 ± 0.402 | - | 0.002 ± 0.000 | 7.193 ± 2.239 | 6.791 ± 1.510 | 13.338 ± 0.379 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 19.091 ± 6.008 | - | 0.001 ± 0.000 | 6.302 ± 1.367 | 6.159 ± 0.775 | 15.017 ± 0.542 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 1 | `33554432` | 8.529 ± 0.832 | - | 8.768 ± 1.335 | 12.094 ± 3.603 | 15.568 ± 5.256 | 8.669 ± 1.024 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 12.862 ± 5.332 | - | 12.400 ± 2.275 | 10.930 ± 4.080 | 9.535 ± 1.893 | 9.661 ± 0.394 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 1 | `8192 -> 8192x8192` | 9.669 ± 0.826 | - | 10.428 ± 0.316 | 12.886 ± 5.017 | 28.161 ± 6.659 | 9.932 ± 1.972 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 11.393 ± 1.433 | - | 11.007 ± 3.779 | 13.064 ± 1.178 | 14.331 ± 3.863 | 12.620 ± 1.376 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 1 | `8388608x2x2 -> 8388608x2` | 5.978 ± 0.280 | - | 5.717 ± 1.609 | 16.442 ± 4.591 | 12.018 ± 3.939 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 8.046 ± 1.286 | - | 5.951 ± 0.247 | 10.037 ± 1.024 | 9.403 ± 0.637 | - | - |
| cpu/structural_shape | `reshape` | f64 | 1 | `33554432 -> 8192x4096` | 10.626 ± 0.739 | - | 0.001 ± 0.000 | 17.253 ± 3.512 | 14.077 ± 0.958 | 10.631 ± 1.133 | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 14.134 ± 1.813 | - | 0.003 ± 0.000 | 13.978 ± 2.493 | 11.072 ± 0.281 | 14.083 ± 5.838 | - |
| cpu/structural_shape | `transpose` | f64 | 1 | `4096x4096` | 34.329 ± 0.759 | - | 0.001 ± 0.000 | 67.810 ± 14.933 | 65.718 ± 14.748 | 241.790 ± 17.480 | 32.668 ± 7.898 |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 26.451 ± 2.132 | - | 0.001 ± 0.000 | 46.896 ± 2.981 | 42.245 ± 4.748 | 205.817 ± 16.528 | 18.094 ± 4.268 |
| cpu/structural_shape | `tril` | f64 | 1 | `4096x4096` | 7.637 ± 0.401 | - | 7.887 ± 0.688 | 16.404 ± 7.371 | 10.369 ± 4.078 | 8.508 ± 0.117 | - |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 5.966 ± 0.765 | - | 5.476 ± 0.964 | 6.744 ± 0.992 | 6.982 ± 1.308 | 9.579 ± 1.654 | - |
| cpu/structural_shape | `triu` | f64 | 1 | `4096x4096` | 7.598 ± 0.096 | - | 7.673 ± 0.791 | 8.139 ± 0.622 | 9.392 ± 2.493 | 8.389 ± 0.081 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 5.894 ± 0.613 | - | 6.040 ± 0.307 | 7.107 ± 0.966 | 6.838 ± 0.947 | 9.698 ± 2.556 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | f64 | 1 | `33554432 -> 8192x4096` | 0.002 ± 0.008 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | f64 | 4 | `33554432 -> 8192x4096` | 0.004 ± 0.003 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 5.271416 | 329463.50 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 3.809334 | 238083.38 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 4.145042 | 259065.12 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 5.820375 | 363773.44 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 6.934167 | 433385.44 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 7.523625 | 470226.56 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 10.737291 | 671080.69 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 11.855250 | 740953.12 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 17.232125 | 1077007.81 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 26.346208 | 1646638.00 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.919625 | 557476.56 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 5.135500 | 320968.75 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 5.575250 | 348453.12 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 6.387458 | 399216.12 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 97.053209 | 6065825.56 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 79.009500 | 4938093.75 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 124.589333 | 7786833.31 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 149.922625 | 9370164.06 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 7.409250 | 463078.12 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 5.207583 | 325473.94 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 12.649834 | 790614.62 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 12.942667 | 808916.69 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 67.967875 | 4247992.19 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 58.118833 | 3632427.06 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 141.253375 | 8828335.94 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 176.991042 | 11061940.12 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 20.243625 | 1265226.56 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 20.003791 | 1250236.94 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 731.585292 | 45724080.75 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 621.123792 | 38820237.00 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 21.196625 | 1324789.06 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 20.201208 | 1262575.50 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 424.513250 | 26532078.12 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 398.703666 | 24918979.12 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 19.274417 | 1204651.06 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 19.610375 | 1225648.44 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 589.410541 | 36838158.81 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 756.811000 | 47300687.50 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 18.882541 | 1180158.81 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 20.336625 | 1271039.06 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 410.420958 | 25651309.88 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 468.562250 | 29285140.62 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.975417 | 46490.89 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.833917 | 59904.95 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 22.246166 | 347596.34 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 16.793583 | 262399.73 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 4.896000 | 612000.00 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.607084 | 1575885.50 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 36.070000 | 4508750.00 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 38.025209 | 4753151.12 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.128458 | 48882.16 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.485583 | 85712.23 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 12.311458 | 192366.53 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 12.891458 | 201429.03 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.807709 | 725963.62 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.045959 | 755744.88 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 19.102750 | 2387843.75 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 18.789709 | 2348713.62 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.333667 | 208338.55 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.098125 | 110908.20 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.076084 | 94938.81 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 7.429000 | 116078.12 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 34.759916 | 4344989.50 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 16.883917 | 2110489.62 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 15.637292 | 1954661.50 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 11.147458 | 1393432.25 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 20.973500 | 327710.94 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.405959 | 84468.11 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.371333 | 83927.08 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.878459 | 107475.92 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.652500 | 1831562.50 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 9.510000 | 1188750.00 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.028375 | 1128546.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.822291 | 1227786.38 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.199583 | 112493.48 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 23.588000 | 368562.50 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 25.205333 | 393833.33 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 25.468333 | 397942.70 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.546250 | 1318281.25 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 41.299291 | 5162411.38 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 50.349000 | 6293625.00 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 45.006458 | 5625807.25 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.370542 | 240164.72 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 15.731708 | 245807.94 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 19.571125 | 305798.83 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 20.560958 | 321264.97 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.416292 | 802036.50 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 24.403209 | 3050401.12 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 26.081584 | 3260198.00 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 24.544833 | 3068104.12 |
| layer_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.846834 | 106981.78 |
| layer_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.946000 | 61656.25 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.341000 | 52203.12 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.135125 | 64611.33 |
| layer_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.628916 | 1703614.50 |
| layer_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.545166 | 568145.75 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.978875 | 622359.38 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.614333 | 701791.62 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.684458 | 182569.66 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.621208 | 103456.38 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.480083 | 54376.30 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.726750 | 73855.47 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.741458 | 967682.25 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.159958 | 519994.75 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 14.779041 | 1847380.12 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 14.638708 | 1829838.50 |
| log_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.007583 | 140743.48 |
| log_softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.224583 | 128509.11 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.416292 | 100254.56 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.771583 | 105805.98 |
| log_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.877917 | 1734739.62 |
| log_softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.538708 | 1567338.50 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 11.590292 | 1448786.50 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 12.734458 | 1591807.25 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 18.430666 | 287979.16 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.164666 | 80697.91 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.641208 | 103768.88 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.352875 | 114888.67 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 13.971083 | 1746385.38 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.073625 | 884203.12 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 19.763667 | 2470458.38 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 19.117125 | 2389640.62 |
| masked_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.596250 | 149941.41 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 7.214166 | 112721.34 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 7.970458 | 124538.41 |
| masked_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 23.314708 | 2914338.50 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 14.346917 | 1793364.62 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.883750 | 1735468.75 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 21.106792 | 329793.62 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 8.793667 | 137401.05 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 8.666916 | 135420.56 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 17.443292 | 2180411.50 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 21.062792 | 2632849.00 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 22.546792 | 2818349.00 |
| reduce_mean | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 3.735250 | 58363.28 |
| reduce_mean | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.509833 | 7966.14 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.826500 | 28539.06 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.387333 | 21677.08 |
| reduce_mean | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 6.800958 | 850119.75 |
| reduce_mean | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.507458 | 63432.25 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.006584 | 125823.00 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.921750 | 115218.75 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.845125 | 75705.08 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.000291 | 31254.55 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.770333 | 12036.45 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.997250 | 15582.03 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.191375 | 148921.88 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.744583 | 93072.88 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.309084 | 288635.50 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.138375 | 267296.88 |
| rms_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 5.903166 | 92236.97 |
| rms_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.822625 | 28478.52 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.728334 | 27005.22 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.224125 | 34751.95 |
| rms_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 8.913000 | 1114125.00 |
| rms_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 2.820208 | 352526.00 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.657542 | 332192.75 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.815833 | 351979.12 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.662584 | 166602.88 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 8.034291 | 125535.80 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.869875 | 29216.80 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.350042 | 36719.41 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.735583 | 841947.88 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.987166 | 623395.75 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 10.032250 | 1254031.25 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.976209 | 747026.12 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.236625 | 113072.27 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.485500 | 85710.94 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.060125 | 79064.45 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.928875 | 61388.67 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.881417 | 1735177.12 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 13.663500 | 1707937.50 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.661292 | 1332661.50 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 11.406417 | 1425802.12 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.024958 | 94139.97 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.460584 | 85321.62 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.334000 | 67718.75 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.975958 | 62124.34 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.375709 | 671963.62 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.662208 | 957776.00 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.464834 | 558104.25 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.084083 | 635510.38 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.261417 | 113459.64 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.486791 | 148231.11 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.111834 | 79872.41 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.620958 | 56577.47 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.183042 | 1272880.25 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 22.095791 | 2761973.88 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.370083 | 1171260.38 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 12.091750 | 1511468.75 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.367834 | 115122.41 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.445250 | 100707.03 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.804833 | 59450.52 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.603750 | 40683.59 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.908375 | 613546.88 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.525958 | 1065744.75 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.887458 | 860932.25 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.618750 | 952343.75 |
| softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.666833 | 166669.27 |
| softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.838583 | 106852.86 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.254917 | 97733.08 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.559000 | 102484.38 |
| softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.327333 | 1665916.62 |
| softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.534291 | 1816786.38 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.286250 | 1285781.25 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 12.045166 | 1505645.75 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 19.145291 | 299145.17 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.199708 | 81245.44 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 8.072542 | 126133.47 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.422542 | 115977.22 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.534000 | 1441750.00 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 9.098250 | 1137281.25 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 17.138000 | 2142250.00 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 18.437334 | 2304666.75 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 26.953625 | 421150.39 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 23.369750 | 365152.34 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 15.611875 | 243935.55 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 15.939750 | 249058.59 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 49.555083 | 6194385.38 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 72.749834 | 9093729.25 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 53.375459 | 6671932.38 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 47.014833 | 5876854.12 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.251333 | 238302.08 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 15.180792 | 237199.88 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 18.355417 | 286803.39 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 18.720458 | 292507.16 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 26.315542 | 3289442.75 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 27.992042 | 3499005.25 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 22.716709 | 2839588.62 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 25.374334 | 3171791.75 |
| take_along_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.281291 | 145020.17 |
| take_along_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.100708 | 142198.56 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 36.294708 | 567104.81 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 50.922916 | 795670.56 |
| take_along_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.208958 | 2276119.75 |
| take_along_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 19.147458 | 2393432.25 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 97.620167 | 12202520.88 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 118.491958 | 14811494.75 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.304084 | 161001.31 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 18.072625 | 282384.77 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 76.405917 | 1193842.45 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 75.340500 | 1177195.31 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.078208 | 1259776.00 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 13.534750 | 1691843.75 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 104.581084 | 13072635.50 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 113.214792 | 14151849.00 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 4.857167 | 303572.94 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 8.309666 | 519354.12 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 70.283583 | 4392723.94 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 165.351250 | 10334453.12 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 4.527042 | 282940.12 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 16.852875 | 1053304.69 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 46.016375 | 2876023.44 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 200.165625 | 12510351.56 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.014791 | 924.44 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001375 | 85.94 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.014667 | 916.69 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001334 | 83.38 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000083 | 5.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.015125 | 945.31 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.033541 | 2096.31 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000125 | 7.81 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.016459 | 1028.69 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.071542 | 4471.38 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000125 | 7.81 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.009833 | 614.56 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.003125 | 195.31 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000125 | 7.81 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.011792 | 737.00 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.006583 | 411.44 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000125 | 7.81 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.013125 | 820.31 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002708 | 169.25 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000083 | 5.19 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.014334 | 895.88 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003375 | 210.94 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `jax-cpu` is 38.9x faster than the slowest successful cell (`julia-base`, 84.946 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `pytorch-cpu` is 19.6x faster than the slowest successful cell (`julia-base`, 84.946 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `tenferro-direct` is 16.4x faster than the slowest successful cell (`julia-base`, 84.946 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `tenferro-trace` is 24.1x faster than the slowest successful cell (`julia-base`, 84.946 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `jax-cpu` is 21.9x faster than the slowest successful cell (`julia-base`, 483.779 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `pytorch-cpu` is 39.9x faster than the slowest successful cell (`julia-base`, 483.779 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `tenferro-direct` is 37.4x faster than the slowest successful cell (`julia-base`, 483.779 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `tenferro-trace` is 34.0x faster than the slowest successful cell (`julia-base`, 483.779 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/norm_fro` (c64, threads=4, shape=`2048x1536`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`julia-base`, 12.014 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `jax-cpu` is 46.0x faster than the slowest successful cell (`julia-base`, 330.437 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `pytorch-cpu` is 41.5x faster than the slowest successful cell (`julia-base`, 330.437 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `tenferro-direct` is 39.3x faster than the slowest successful cell (`julia-base`, 330.437 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `tenferro-trace` is 43.0x faster than the slowest successful cell (`julia-base`, 330.437 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `jax-cpu` is 61.7x faster than the slowest successful cell (`julia-base`, 159.443 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `pytorch-cpu` is 24.9x faster than the slowest successful cell (`julia-base`, 159.443 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `tenferro-direct` is 24.6x faster than the slowest successful cell (`julia-base`, 159.443 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `tenferro-trace` is 24.4x faster than the slowest successful cell (`julia-base`, 159.443 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `jax-cpu` is 93.9x faster than the slowest successful cell (`julia-base`, 623.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `pytorch-cpu` is 80.2x faster than the slowest successful cell (`julia-base`, 623.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `tenferro-direct` is 73.8x faster than the slowest successful cell (`julia-base`, 623.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `tenferro-trace` is 66.7x faster than the slowest successful cell (`julia-base`, 623.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 22.4x faster than the slowest successful cell (`pytorch-cpu`, 26.127 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 30.0x faster than the slowest successful cell (`pytorch-cpu`, 26.127 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 29.5x faster than the slowest successful cell (`pytorch-cpu`, 26.127 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `julia-base` is 12.9x faster than the slowest successful cell (`pytorch-cpu`, 12.021 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 13.8x faster than the slowest successful cell (`pytorch-cpu`, 12.021 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 23.5x faster than the slowest successful cell (`pytorch-cpu`, 22.472 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 25.0x faster than the slowest successful cell (`pytorch-cpu`, 22.472 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 25.4x faster than the slowest successful cell (`pytorch-cpu`, 22.472 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `julia-base` is 15.8x faster than the slowest successful cell (`pytorch-cpu`, 13.260 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 11.4x faster than the slowest successful cell (`pytorch-cpu`, 13.260 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 1589.4x faster than the slowest successful cell (`julia-base`, 2.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 1196.7x faster than the slowest successful cell (`pytorch-cpu`, 1.546 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x2x2`): `tenferro-direct` is 10.8x faster than the slowest successful cell (`jax-cpu`, 0.023 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 12.9x faster than the slowest successful cell (`jax-cpu`, 0.049 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-trace` is 11.1x faster than the slowest successful cell (`jax-cpu`, 0.049 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x4x4`): `tenferro-direct` is 11.4x faster than the slowest successful cell (`jax-cpu`, 0.025 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`3x2x2`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.023 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x2x2`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.025 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 13.7x faster than the slowest successful cell (`jax-cpu`, 0.054 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 11.5x faster than the slowest successful cell (`jax-cpu`, 0.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x2x2`): `jax-cpu` is 17.5x faster than the slowest successful cell (`pytorch-cpu`, 0.150 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 156.9x faster than the slowest successful cell (`pytorch-cpu`, 0.150 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x2x2`): `tenferro-trace` is 73.6x faster than the slowest successful cell (`pytorch-cpu`, 0.150 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x32x32`): `tenferro-direct` is 18.6x faster than the slowest successful cell (`jax-cpu`, 0.070 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x8x8`): `tenferro-direct` is 28.3x faster than the slowest successful cell (`pytorch-cpu`, 0.039 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x8x8`): `tenferro-trace` is 17.3x faster than the slowest successful cell (`pytorch-cpu`, 0.039 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 15.5x faster than the slowest successful cell (`pytorch-cpu`, 0.020 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x4x4`): `tenferro-direct` is 30.8x faster than the slowest successful cell (`pytorch-cpu`, 0.040 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x4x4`): `tenferro-trace` is 17.7x faster than the slowest successful cell (`pytorch-cpu`, 0.040 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x8x8`): `tenferro-direct` is 45.7x faster than the slowest successful cell (`pytorch-cpu`, 0.069 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x8x8`): `tenferro-trace` is 25.7x faster than the slowest successful cell (`pytorch-cpu`, 0.069 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x2x2`): `tenferro-direct` is 34.8x faster than the slowest successful cell (`pytorch-cpu`, 0.048 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x2x2`): `tenferro-trace` is 21.3x faster than the slowest successful cell (`pytorch-cpu`, 0.048 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x4x4`): `tenferro-direct` is 14.3x faster than the slowest successful cell (`pytorch-cpu`, 0.023 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x8x8`): `tenferro-direct` is 18.3x faster than the slowest successful cell (`pytorch-cpu`, 0.041 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x2x2`): `tenferro-direct` is 22.2x faster than the slowest successful cell (`pytorch-cpu`, 0.029 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x2x2`): `tenferro-trace` is 12.1x faster than the slowest successful cell (`pytorch-cpu`, 0.029 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x8x8`): `tenferro-direct` is 12.7x faster than the slowest successful cell (`pytorch-cpu`, 0.032 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=1, shape=`1x2x2`): `tenferro-direct` is 26.9x faster than the slowest successful cell (`jax-cpu`, 0.040 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=1, shape=`1x2x2`): `tenferro-trace` is 15.1x faster than the slowest successful cell (`jax-cpu`, 0.040 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=4, shape=`4x2x2`): `tenferro-direct` is 11.0x faster than the slowest successful cell (`jax-cpu`, 0.035 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigvalsh` (f64, threads=1, shape=`4x2x2`): `tenferro-direct` is 13.6x faster than the slowest successful cell (`jax-cpu`, 0.030 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`1x4x4`): `tenferro-direct` is 20.8x faster than the slowest successful cell (`jax-cpu`, 0.038 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`1x4x4`): `tenferro-trace` is 13.9x faster than the slowest successful cell (`jax-cpu`, 0.038 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x8x8`): `tenferro-direct` is 13.8x faster than the slowest successful cell (`jax-cpu`, 0.042 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x8x8`): `tenferro-trace` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.042 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x2x2`): `tenferro-direct` is 11.2x faster than the slowest successful cell (`jax-cpu`, 0.024 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x8x8`): `pytorch-cpu` is 12.1x faster than the slowest successful cell (`jax-cpu`, 0.105 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 29.3x faster than the slowest successful cell (`jax-cpu`, 0.105 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 23.7x faster than the slowest successful cell (`jax-cpu`, 0.105 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x4x4`): `tenferro-direct` is 20.0x faster than the slowest successful cell (`jax-cpu`, 0.059 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x4x4`): `tenferro-trace` is 15.1x faster than the slowest successful cell (`jax-cpu`, 0.059 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 60.0x faster than the slowest successful cell (`pytorch-cpu`, 0.113 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x2x2`): `tenferro-trace` is 39.7x faster than the slowest successful cell (`pytorch-cpu`, 0.113 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x32x32`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x4x4`): `jax-cpu` is 15.0x faster than the slowest successful cell (`pytorch-cpu`, 0.152 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x4x4`): `tenferro-direct` is 72.8x faster than the slowest successful cell (`pytorch-cpu`, 0.152 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x4x4`): `tenferro-trace` is 18.7x faster than the slowest successful cell (`pytorch-cpu`, 0.152 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x8x8`): `jax-cpu` is 10.0x faster than the slowest successful cell (`pytorch-cpu`, 0.128 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x8x8`): `tenferro-direct` is 54.7x faster than the slowest successful cell (`pytorch-cpu`, 0.128 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x8x8`): `tenferro-trace` is 39.2x faster than the slowest successful cell (`pytorch-cpu`, 0.128 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 33.9x faster than the slowest successful cell (`pytorch-cpu`, 0.073 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x2x2`): `tenferro-trace` is 23.8x faster than the slowest successful cell (`pytorch-cpu`, 0.073 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x4x4`): `tenferro-direct` is 20.0x faster than the slowest successful cell (`pytorch-cpu`, 0.048 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x4x4`): `tenferro-trace` is 14.7x faster than the slowest successful cell (`pytorch-cpu`, 0.048 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x2x2`): `tenferro-direct` is 39.2x faster than the slowest successful cell (`pytorch-cpu`, 0.090 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x2x2`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.090 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x4x4`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`pytorch-cpu`, 0.029 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x8x8`): `tenferro-direct` is 22.3x faster than the slowest successful cell (`jax-cpu`, 0.081 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x8x8`): `tenferro-trace` is 17.3x faster than the slowest successful cell (`jax-cpu`, 0.081 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x2x2`): `tenferro-direct` is 13.2x faster than the slowest successful cell (`pytorch-cpu`, 0.089 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x2x2`): `tenferro-trace` is 20.5x faster than the slowest successful cell (`pytorch-cpu`, 0.089 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x4x4`): `tenferro-direct` is 33.1x faster than the slowest successful cell (`pytorch-cpu`, 0.103 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x4x4`): `tenferro-trace` is 24.8x faster than the slowest successful cell (`pytorch-cpu`, 0.103 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=1, shape=`1x2x2`): `pytorch-cpu` is 40.9x faster than the slowest successful cell (`jax-cpu`, 0.129 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=1, shape=`1x2x2`): `tenferro-direct` is 75.8x faster than the slowest successful cell (`jax-cpu`, 0.129 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=1, shape=`1x2x2`): `tenferro-trace` is 19.3x faster than the slowest successful cell (`jax-cpu`, 0.129 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 19.2x faster than the slowest successful cell (`jax-cpu`, 0.034 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x2x2`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.034 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x4x4`): `tenferro-direct` is 12.2x faster than the slowest successful cell (`pytorch-cpu`, 0.029 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x8x8`): `tenferro-direct` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 0.060 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x8x8`): `tenferro-trace` is 11.5x faster than the slowest successful cell (`pytorch-cpu`, 0.060 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`4x2x2`): `tenferro-direct` is 15.4x faster than the slowest successful cell (`jax-cpu`, 0.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`4x4x4`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.028 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`4x8x8`): `tenferro-direct` is 14.9x faster than the slowest successful cell (`pytorch-cpu`, 0.077 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`4x8x8`): `tenferro-trace` is 12.5x faster than the slowest successful cell (`pytorch-cpu`, 0.077 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x2x2`): `tenferro-direct` is 14.6x faster than the slowest successful cell (`jax-cpu`, 0.038 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x2x2`): `tenferro-trace` is 10.9x faster than the slowest successful cell (`jax-cpu`, 0.038 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=1, shape=`4x4x4,rhs=1`): `tenferro-direct` is 17.6x faster than the slowest successful cell (`jax-cpu`, 0.033 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`1x32x32,rhs=1`): `tenferro-direct` is 14.4x faster than the slowest successful cell (`jax-cpu`, 0.080 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`8x2x2,rhs=1`): `tenferro-direct` is 14.2x faster than the slowest successful cell (`pytorch-cpu`, 0.031 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`8x8x8,rhs=1`): `tenferro-direct` is 28.5x faster than the slowest successful cell (`pytorch-cpu`, 0.148 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`8x8x8,rhs=1`): `tenferro-trace` is 20.4x faster than the slowest successful cell (`pytorch-cpu`, 0.148 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=1, shape=`1x2x2`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.025 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=4, shape=`1x2x2`): `tenferro-direct` is 21.5x faster than the slowest successful cell (`jax-cpu`, 0.054 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=1, shape=`1x4x4`): `tenferro-direct` is 14.0x faster than the slowest successful cell (`jax-cpu`, 0.050 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=4, shape=`1x4x4`): `tenferro-direct` is 13.2x faster than the slowest successful cell (`jax-cpu`, 0.050 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 15.9x faster than the slowest successful cell (`jax-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=4, shape=`3x2x2`): `tenferro-trace` is 12.0x faster than the slowest successful cell (`jax-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svdvals` (f64, threads=1, shape=`1024x2x2`): `pytorch-cpu` is 12.7x faster than the slowest successful cell (`jax-cpu`, 3.020 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svdvals` (f64, threads=1, shape=`1x2x2`): `tenferro-direct` is 26.6x faster than the slowest successful cell (`jax-cpu`, 0.032 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svdvals` (f64, threads=1, shape=`4x2x2`): `tenferro-direct` is 18.7x faster than the slowest successful cell (`jax-cpu`, 0.040 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svdvals` (f64, threads=1, shape=`8x2x2`): `tenferro-direct` is 15.5x faster than the slowest successful cell (`jax-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `jax-cpu` is 29.9x faster than the slowest successful cell (`julia-base`, 361.928 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `pytorch-cpu` is 16.0x faster than the slowest successful cell (`julia-base`, 361.928 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `jax-cpu` is 55.1x faster than the slowest successful cell (`julia-base`, 538.046 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `pytorch-cpu` is 46.5x faster than the slowest successful cell (`julia-base`, 538.046 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `tenferro-direct` is 19.2x faster than the slowest successful cell (`julia-base`, 538.046 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `tenferro-trace` is 23.2x faster than the slowest successful cell (`julia-base`, 538.046 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `jax-cpu` is 34.5x faster than the slowest successful cell (`julia-base`, 321.191 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `pytorch-cpu` is 38.2x faster than the slowest successful cell (`julia-base`, 321.191 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `tenferro-direct` is 36.6x faster than the slowest successful cell (`julia-base`, 321.191 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `tenferro-trace` is 28.9x faster than the slowest successful cell (`julia-base`, 321.191 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `jax-cpu` is 36.2x faster than the slowest successful cell (`julia-base`, 272.804 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `pytorch-cpu` is 28.6x faster than the slowest successful cell (`julia-base`, 272.804 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `tenferro-direct` is 16.6x faster than the slowest successful cell (`julia-base`, 272.804 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `tenferro-trace` is 17.0x faster than the slowest successful cell (`julia-base`, 272.804 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `jax-cpu` is 24.6x faster than the slowest successful cell (`julia-base`, 703.872 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `pytorch-cpu` is 29.7x faster than the slowest successful cell (`julia-base`, 703.872 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `tenferro-direct` is 26.9x faster than the slowest successful cell (`julia-base`, 703.872 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `tenferro-trace` is 30.8x faster than the slowest successful cell (`julia-base`, 703.872 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `jax-cpu` is 31.7x faster than the slowest successful cell (`julia-base`, 401.150 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `pytorch-cpu` is 37.1x faster than the slowest successful cell (`julia-base`, 401.150 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `tenferro-direct` is 12.6x faster than the slowest successful cell (`julia-base`, 401.150 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`julia-base`, 401.150 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `pytorch-cpu` is 49.9x faster than the slowest successful cell (`julia-base`, 291.069 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `tenferro-eager` is 14.5x faster than the slowest successful cell (`julia-base`, 291.069 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `tenferro-trace` is 10.8x faster than the slowest successful cell (`julia-base`, 291.069 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lu` (f64, threads=4, shape=`1024x1024`): `jax-cpu` is 12.1x faster than the slowest successful cell (`julia-base`, 249.290 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lu` (f64, threads=4, shape=`1024x1024`): `pytorch-cpu` is 18.6x faster than the slowest successful cell (`julia-base`, 249.290 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 12.1x faster than the slowest successful cell (`jax-cpu`, 11.063 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 14.0x faster than the slowest successful cell (`jax-cpu`, 11.063 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 11.4x faster than the slowest successful cell (`julia-base`, 9.141 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 10.8x faster than the slowest successful cell (`julia-base`, 9.141 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `jax-cpu` is 62.6x faster than the slowest successful cell (`julia-base`, 1002.114 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `pytorch-cpu` is 53.2x faster than the slowest successful cell (`julia-base`, 1002.114 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `tenferro-direct` is 45.7x faster than the slowest successful cell (`julia-base`, 1002.114 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `tenferro-trace` is 47.1x faster than the slowest successful cell (`julia-base`, 1002.114 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `jax-cpu` is 34.7x faster than the slowest successful cell (`julia-base`, 976.816 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `pytorch-cpu` is 64.8x faster than the slowest successful cell (`julia-base`, 976.816 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `tenferro-direct` is 40.2x faster than the slowest successful cell (`julia-base`, 976.816 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `tenferro-trace` is 48.3x faster than the slowest successful cell (`julia-base`, 976.816 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `jax-cpu` is 22.3x faster than the slowest successful cell (`julia-base`, 247.090 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `pytorch-cpu` is 17.7x faster than the slowest successful cell (`julia-base`, 247.090 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`julia-base`, 247.090 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `jax-cpu` is 39.8x faster than the slowest successful cell (`julia-base`, 1812.826 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `pytorch-cpu` is 40.7x faster than the slowest successful cell (`julia-base`, 1812.826 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `tenferro-eager` is 27.1x faster than the slowest successful cell (`julia-base`, 1812.826 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `tenferro-trace` is 25.4x faster than the slowest successful cell (`julia-base`, 1812.826 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/reduce_mean` (f32, threads=1, shape=`4096x256`): `pytorch-cpu` is 13.4x faster than the slowest successful cell (`jax-cpu`, 0.850 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 11.2x faster than the slowest successful cell (`tenferro-eager`, 14.152 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 8001.1x faster than the slowest successful cell (`julia-base`, 13.338 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 15272.6x faster than the slowest successful cell (`tenferro-direct`, 19.091 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 13802.7x faster than the slowest successful cell (`pytorch-cpu`, 17.253 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 4293.5x faster than the slowest successful cell (`tenferro-direct`, 14.134 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 207189.2x faster than the slowest successful cell (`julia-base`, 241.790 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `strided-jl` is 11.4x faster than the slowest successful cell (`julia-base`, 205.817 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 176515.8x faster than the slowest successful cell (`julia-base`, 205.817 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 11.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 419.2x faster than the slowest successful cell (`tenferro-direct`, 0.002 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 558.9x faster than the slowest successful cell (`tenferro-direct`, 0.004 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 76.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 92.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 102.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 179.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 12989.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 129.9x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 12979.1 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 32.4x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 161029.1 GB/s at 0.002 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1610.3x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 214748.4 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 536.9x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 214748.4 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2147.5x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 81541.8 GB/s at 0.003 ms. The conservative physical lower bound is 0.671 ms, so the cell is 203.9x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 115010.9 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1150.1x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 115109.5 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 287.8x faster than the bound.
