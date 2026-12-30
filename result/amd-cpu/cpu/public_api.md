# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261230_183909/run.yaml`
- Timestamp: `2026-12-30T18:39:09.884268+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261230_183909`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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

- CSV: `data/results/amd-cpu/cpu/public_api/20261230_183909/cpu_public_api_t1_20261230_183909.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261230_183909/cpu_public_api_t4_20261230_183909.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 1 | `448x448` | 2.226 ± 0.095 | - | 2.226 ± 0.025 | - | 2.420 ± 0.098 | 3.111 ± 0.091 | 3.047 ± 1.040 | - |
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 1.748 ± 0.092 | - | 2.054 ± 0.103 | - | 1.396 ± 0.042 | 2.992 ± 1.448 | 2.301 ± 0.113 | - |
| cpu/complex | `conj` | - | c64 | 1 | `16777216` | 87.088 ± 0.563 | - | 85.789 ± 1.010 | - | 86.437 ± 1.271 | 86.801 ± 2.305 | 94.686 ± 4.322 | 108.614 ± 2.384 |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 33.576 ± 0.315 | - | 33.387 ± 0.341 | - | 33.899 ± 0.483 | 49.444 ± 0.878 | 89.824 ± 0.981 | 46.577 ± 1.150 |
| cpu/complex | `div` | - | c64 | 1 | `8388608` | 111.979 ± 2.580 | - | 109.953 ± 4.644 | - | 112.730 ± 1.900 | 119.720 ± 1.827 | 128.752 ± 5.609 | 119.141 ± 1.436 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 30.519 ± 0.952 | - | 30.445 ± 0.663 | - | 24.499 ± 0.388 | 62.894 ± 1.029 | 121.932 ± 0.518 | 39.994 ± 0.249 |
| cpu/complex | `dot_general` | - | c64 | 1 | `640x640` | 22.427 ± 0.190 | - | 22.352 ± 0.290 | - | 19.233 ± 0.088 | 57.866 ± 0.148 | 22.507 ± 0.199 | - |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 11.506 ± 0.374 | - | 11.561 ± 0.122 | - | 10.177 ± 0.103 | 33.269 ± 0.839 | 12.652 ± 0.232 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 1 | `640x640` | 22.197 ± 0.063 | - | unsupported | - | 19.747 ± 0.075 | 64.008 ± 0.267 | 24.607 ± 2.987 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 11.674 ± 0.141 | - | unsupported | - | 10.454 ± 0.239 | 33.908 ± 0.509 | 15.264 ± 0.167 | - |
| cpu/complex | `eig` | - | c64 | 1 | `112x112` | 5.114 ± 0.073 | - | 5.134 ± 0.093 | - | 8.196 ± 0.141 | 8.855 ± 0.033 | 8.679 ± 0.152 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 7.696 ± 0.086 | - | 10.801 ± 0.336 | - | 8.131 ± 0.140 | 12.478 ± 0.525 | 12.482 ± 0.139 | - |
| cpu/complex | `exp` | - | c64 | 1 | `4194304` | 40.461 ± 0.155 | - | 40.427 ± 0.174 | - | 85.548 ± 0.274 | 78.867 ± 0.565 | 60.043 ± 10.696 | 60.665 ± 0.139 |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 19.295 ± 0.100 | - | 19.410 ± 0.298 | - | 34.214 ± 0.328 | 39.722 ± 0.743 | 64.912 ± 7.795 | 26.393 ± 1.081 |
| cpu/complex | `log` | - | c64 | 1 | `4194304` | 73.992 ± 0.961 | - | 74.305 ± 0.440 | - | 115.832 ± 0.680 | 156.501 ± 0.828 | 87.444 ± 2.300 | 90.579 ± 9.979 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 32.102 ± 0.087 | - | 32.226 ± 0.186 | - | 42.926 ± 0.397 | 61.826 ± 0.694 | 91.590 ± 1.126 | 42.753 ± 8.646 |
| cpu/complex | `mul` | - | c64 | 1 | `8388608` | 51.262 ± 0.361 | - | 49.708 ± 0.184 | - | 52.114 ± 0.234 | 53.464 ± 2.157 | 53.811 ± 0.421 | 53.106 ± 0.514 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 20.017 ± 0.381 | - | 20.207 ± 0.246 | - | 20.116 ± 0.165 | 29.179 ± 0.422 | 55.093 ± 0.103 | 25.680 ± 1.814 |
| cpu/complex | `norm_fro` | - | c64 | 1 | `2048x1536` | 1.730 ± 0.038 | - | 26.500 ± 0.739 | - | 20.571 ± 1.094 | 12.332 ± 0.811 | 2.542 ± 0.874 | - |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.881 ± 0.016 | - | 7.091 ± 0.593 | - | 6.115 ± 0.190 | 2.383 ± 0.364 | 3.753 ± 1.923 | - |
| cpu/complex | `qr` | - | c64 | 1 | `256x256` | 3.333 ± 0.092 | - | 3.336 ± 0.027 | - | 3.707 ± 0.015 | 4.739 ± 0.118 | 5.126 ± 0.176 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 2.290 ± 0.065 | - | 2.947 ± 0.163 | - | 2.571 ± 0.111 | 5.887 ± 0.138 | 4.852 ± 0.171 | - |
| cpu/complex | `solve` | - | c64 | 1 | `384x384,rhs=8` | 2.699 ± 0.045 | - | 2.614 ± 0.029 | - | 2.565 ± 0.058 | 3.590 ± 0.058 | 3.235 ± 0.089 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 2.350 ± 0.033 | - | 2.851 ± 0.257 | - | 1.819 ± 0.080 | 2.915 ± 0.066 | 2.625 ± 0.071 | - |
| cpu/complex | `svd` | - | c64 | 1 | `160x160` | 3.920 ± 0.072 | - | 3.914 ± 0.059 | - | 2.915 ± 0.048 | 4.011 ± 0.033 | 3.841 ± 0.081 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 3.922 ± 0.109 | - | 3.995 ± 0.051 | - | 3.065 ± 0.039 | 5.917 ± 0.028 | 5.451 ± 0.267 | - |
| cpu/complex | `tensordot` | - | c64 | 1 | `640x640` | 22.195 ± 0.153 | - | 22.362 ± 0.277 | - | 19.301 ± 0.074 | 57.874 ± 0.234 | 21.141 ± 0.114 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 11.443 ± 0.066 | - | 11.533 ± 0.116 | - | 10.055 ± 0.092 | 33.604 ± 0.504 | 11.752 ± 0.166 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 1 | `1024x1024` | 22.912 ± 0.148 | - | unsupported | - | 20.837 ± 0.067 | 52.704 ± 0.127 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 13.507 ± 0.085 | - | unsupported | - | 10.614 ± 0.094 | 26.500 ± 0.180 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 1 | `33554432` | 84.269 ± 0.427 | - | 85.946 ± 0.949 | - | 86.486 ± 0.211 | 90.011 ± 2.863 | 89.976 ± 1.421 | 107.928 ± 1.014 |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 33.058 ± 0.466 | - | 32.930 ± 0.326 | - | 33.123 ± 0.406 | 50.102 ± 1.113 | 90.525 ± 4.086 | 44.910 ± 1.438 |
| cpu/elementwise_reduction | `add` | - | f64 | 1 | `33554432` | 94.457 ± 1.888 | - | 93.599 ± 2.380 | - | 97.773 ± 0.950 | 111.825 ± 0.367 | 100.058 ± 7.658 | 115.516 ± 1.492 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 38.541 ± 0.439 | - | 38.609 ± 0.507 | - | 39.299 ± 0.176 | 61.466 ± 1.294 | 98.107 ± 3.133 | 51.456 ± 0.774 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 1 | `4194304` | 37.359 ± 2.187 | - | 23.838 ± 0.397 | - | 50.328 ± 0.621 | 44.436 ± 0.794 | 48.466 ± 3.316 | 53.662 ± 8.379 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 6.801 ± 0.094 | - | 5.711 ± 0.269 | - | 19.246 ± 1.118 | 22.552 ± 0.499 | 48.864 ± 4.891 | 21.584 ± 4.405 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 1 | `8388608` | 14.600 ± 0.209 | - | 14.821 ± 0.334 | - | 29.666 ± 0.274 | 32.203 ± 0.899 | 29.665 ± 3.323 | 34.173 ± 5.193 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 7.002 ± 0.298 | - | 7.195 ± 0.430 | - | 11.495 ± 0.109 | 17.162 ± 0.242 | 30.512 ± 4.870 | 11.642 ± 5.587 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 1 | `33554432` | 32.004 ± 0.448 | - | 31.852 ± 0.356 | - | 50.977 ± 2.014 | 40.334 ± 1.005 | 28.932 ± 0.190 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 15.776 ± 0.255 | - | 16.058 ± 0.059 | - | 19.745 ± 0.421 | 21.216 ± 0.424 | 29.485 ± 0.047 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 1 | `8388608` | 17.425 ± 0.623 | - | 17.194 ± 0.276 | - | 26.549 ± 0.219 | 65.288 ± 0.462 | 50.790 ± 3.839 | 52.881 ± 3.378 |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 5.681 ± 0.053 | - | 5.657 ± 0.068 | - | 9.957 ± 0.249 | 33.177 ± 0.065 | 51.426 ± 3.724 | 20.024 ± 6.441 |
| cpu/elementwise_reduction | `div` | - | f64 | 1 | `33554432` | 96.601 ± 2.381 | - | 95.354 ± 2.022 | - | 96.677 ± 0.379 | 134.067 ± 0.542 | 102.329 ± 1.259 | 121.106 ± 0.948 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 37.872 ± 0.419 | - | 37.778 ± 0.998 | - | 38.584 ± 0.196 | 70.204 ± 1.120 | 101.721 ± 7.785 | 50.301 ± 0.697 |
| cpu/elementwise_reduction | `exp` | - | f64 | 1 | `8388608` | 12.660 ± 1.017 | - | 13.373 ± 1.614 | - | 24.796 ± 0.150 | 36.268 ± 2.035 | 47.636 ± 4.682 | 46.449 ± 4.390 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 3.864 ± 0.092 | - | 3.979 ± 0.089 | - | 9.265 ± 0.115 | 20.118 ± 1.077 | 44.369 ± 4.766 | 19.415 ± 6.224 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 1 | `4194304` | 26.815 ± 0.217 | - | 26.721 ± 0.748 | - | 28.562 ± 0.343 | 24.863 ± 0.848 | 26.568 ± 3.562 | 28.311 ± 5.836 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 4.242 ± 0.128 | - | 4.192 ± 0.045 | - | 9.307 ± 0.322 | 13.405 ± 0.611 | 27.218 ± 5.118 | 11.039 ± 5.459 |
| cpu/elementwise_reduction | `log` | - | f64 | 1 | `8388608` | 45.130 ± 1.916 | - | 46.588 ± 2.651 | - | 26.492 ± 0.213 | 64.167 ± 0.308 | 56.829 ± 4.710 | 62.637 ± 5.099 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 6.033 ± 0.138 | - | 6.199 ± 0.209 | - | 9.757 ± 0.046 | 30.906 ± 0.273 | 57.975 ± 5.380 | 23.949 ± 8.971 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 1 | `4194304` | 23.389 ± 0.660 | - | 23.815 ± 0.633 | - | 24.255 ± 0.411 | 35.672 ± 0.086 | 30.814 ± 3.419 | 32.449 ± 4.903 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 2.721 ± 0.042 | - | 2.792 ± 0.062 | - | 7.598 ± 0.184 | 19.820 ± 0.108 | 31.536 ± 4.927 | 13.152 ± 4.490 |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 1 | `1024x64` | 0.109 ± 0.002 | 0.112 ± 0.002 | unsupported | - | unsupported | 0.380 ± 0.011 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.072 ± 0.002 | 0.104 ± 0.008 | unsupported | - | unsupported | 0.286 ± 0.056 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 1 | `1024x64` | 0.120 ± 0.004 | 0.116 ± 0.006 | unsupported | - | unsupported | 0.326 ± 0.007 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.088 ± 0.004 | 0.131 ± 0.006 | unsupported | - | unsupported | 0.277 ± 0.017 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 1 | `33554432` | 95.850 ± 0.784 | - | 95.914 ± 0.259 | - | 101.031 ± 0.579 | 117.225 ± 2.132 | 104.139 ± 1.126 | 121.805 ± 1.375 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 38.581 ± 0.282 | - | 38.337 ± 0.470 | - | 39.285 ± 0.137 | 62.832 ± 0.428 | 108.451 ± 1.446 | 49.248 ± 3.350 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 1 | `33554432` | 96.765 ± 0.460 | - | 95.925 ± 0.915 | - | 100.897 ± 0.447 | 118.441 ± 1.814 | 106.550 ± 1.445 | 117.699 ± 2.582 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 38.647 ± 0.307 | - | 38.694 ± 0.672 | - | 39.152 ± 0.375 | 62.287 ± 1.029 | 106.285 ± 7.410 | 49.867 ± 0.951 |
| cpu/elementwise_reduction | `mul` | - | f64 | 1 | `33554432` | 95.264 ± 2.222 | - | 94.816 ± 2.325 | - | 95.910 ± 0.287 | 113.544 ± 0.597 | 101.797 ± 12.026 | 116.048 ± 1.730 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 38.117 ± 0.369 | - | 38.048 ± 0.362 | - | 38.865 ± 0.360 | 60.275 ± 1.620 | 102.056 ± 12.528 | 49.987 ± 2.091 |
| cpu/elementwise_reduction | `neg` | - | f64 | 1 | `33554432` | 83.376 ± 0.206 | - | 85.327 ± 0.325 | - | 86.439 ± 0.735 | 86.755 ± 4.016 | 94.013 ± 1.203 | 103.119 ± 0.800 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 33.221 ± 0.716 | - | 33.224 ± 0.691 | - | 32.927 ± 0.174 | 49.717 ± 0.768 | 91.232 ± 0.679 | 43.925 ± 0.502 |
| cpu/elementwise_reduction | `pow` | - | f64 | 1 | `4194304` | 52.793 ± 0.226 | - | 52.715 ± 0.210 | - | 28.506 ± 0.173 | 62.372 ± 0.233 | 95.023 ± 0.066 | 69.322 ± 9.096 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 25.169 ± 0.612 | - | 24.763 ± 0.512 | - | 11.195 ± 0.237 | 31.165 ± 0.263 | 96.081 ± 0.339 | 30.933 ± 10.146 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 1 | `8192x4096` | 23.560 ± 0.835 | - | 24.111 ± 0.429 | - | 14.653 ± 0.137 | 74.226 ± 0.472 | 26.646 ± 0.080 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 8.465 ± 0.152 | - | 8.542 ± 0.368 | - | 6.159 ± 0.190 | 37.663 ± 0.618 | 26.571 ± 0.499 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.196 ± 0.103 | - | 1.196 ± 0.112 | - | 1.177 ± 0.021 | 4.412 ± 0.483 | 1.401 ± 0.071 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.600 ± 0.021 | - | 0.619 ± 0.029 | - | 0.606 ± 0.029 | 3.444 ± 0.940 | 1.406 ± 0.078 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.221 ± 0.025 | - | 1.211 ± 0.052 | - | 2.243 ± 0.038 | 1.666 ± 0.156 | 1.172 ± 0.017 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.605 ± 0.021 | - | 0.664 ± 0.026 | - | 0.869 ± 0.008 | 0.812 ± 0.077 | 1.169 ± 0.043 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 1 | `8192x4096` | 24.355 ± 0.579 | - | 23.832 ± 0.225 | - | 14.569 ± 0.098 | 74.496 ± 0.640 | 22.815 ± 1.988 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 8.494 ± 0.093 | - | 8.522 ± 0.227 | - | 5.965 ± 0.009 | 37.422 ± 0.619 | 22.182 ± 0.899 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.165 ± 0.031 | - | 1.203 ± 0.015 | - | 1.171 ± 0.018 | 4.879 ± 0.895 | 1.451 ± 0.117 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.488 ± 0.026 | - | 0.619 ± 0.026 | - | 0.604 ± 0.021 | 3.378 ± 0.679 | 1.383 ± 0.031 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.212 ± 0.044 | - | 1.249 ± 0.031 | - | 2.203 ± 0.032 | 1.627 ± 0.137 | 1.201 ± 0.052 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.605 ± 0.015 | - | 0.672 ± 0.031 | - | 0.865 ± 0.006 | 0.846 ± 0.109 | 1.180 ± 0.009 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 1 | `8192x4096` | 16.466 ± 0.238 | - | 16.187 ± 0.108 | - | 15.277 ± 0.350 | 28.774 ± 0.114 | 15.123 ± 0.592 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 7.376 ± 0.323 | - | 7.640 ± 0.317 | - | 7.167 ± 0.204 | 14.569 ± 0.051 | 16.063 ± 0.100 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.149 ± 0.005 | - | 1.158 ± 0.017 | - | 1.174 ± 0.035 | 1.263 ± 0.029 | 1.138 ± 0.010 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.596 ± 0.024 | - | 0.630 ± 0.036 | - | 0.606 ± 0.015 | 0.763 ± 0.604 | 1.137 ± 0.013 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.169 ± 0.020 | - | 1.170 ± 0.026 | - | 1.735 ± 0.025 | 1.266 ± 0.034 | 1.138 ± 0.015 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.557 ± 0.019 | - | 0.604 ± 0.025 | - | 0.853 ± 0.008 | 0.720 ± 0.052 | 1.147 ± 0.026 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 1 | `8192x4096` | 16.359 ± 0.283 | - | 16.444 ± 0.393 | - | 15.249 ± 0.315 | 20.814 ± 0.113 | 15.251 ± 0.352 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 7.475 ± 0.240 | - | 7.512 ± 0.308 | - | 7.172 ± 0.299 | 10.212 ± 0.072 | 15.944 ± 0.091 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.143 ± 0.024 | - | 1.154 ± 0.014 | - | 1.165 ± 0.013 | 1.376 ± 0.145 | 1.139 ± 0.008 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.466 ± 0.022 | - | 0.611 ± 0.023 | - | 0.606 ± 0.025 | 0.882 ± 0.600 | 1.139 ± 0.017 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.163 ± 0.018 | 1.160 ± 0.005 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.599 ± 0.001 | 0.616 ± 0.003 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.174 ± 0.005 | 1.175 ± 0.003 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.584 ± 0.009 | 0.609 ± 0.005 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.165 ± 0.020 | - | 1.173 ± 0.043 | - | 1.739 ± 0.008 | 1.265 ± 0.030 | 1.140 ± 0.008 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.568 ± 0.023 | - | 0.624 ± 0.038 | - | 0.865 ± 0.016 | 1.312 ± 0.684 | 1.144 ± 0.027 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 1 | `8388608` | 30.562 ± 0.076 | - | 30.706 ± 0.139 | - | 61.451 ± 1.242 | 55.696 ± 0.557 | 64.282 ± 27.173 | 65.044 ± 4.290 |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 11.438 ± 0.488 | - | 11.132 ± 0.119 | - | 16.978 ± 0.099 | 33.226 ± 2.092 | 69.388 ± 7.835 | 25.781 ± 4.524 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 1 | `33554432` | 117.662 ± 1.836 | - | 113.709 ± 0.339 | - | 114.453 ± 0.924 | 250.878 ± 1.077 | 183.860 ± 1.151 | 185.450 ± 4.433 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 37.690 ± 0.436 | - | 38.039 ± 0.164 | - | 36.742 ± 0.484 | 139.761 ± 7.362 | 187.494 ± 0.871 | 74.362 ± 1.893 |
| cpu/elementwise_reduction | `select` | - | f64 | 1 | `33554432` | 99.969 ± 0.490 | - | 98.125 ± 0.704 | - | 112.494 ± 0.383 | 105.186 ± 1.204 | 102.147 ± 6.655 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 41.527 ± 0.747 | - | 41.271 ± 0.622 | - | 42.106 ± 0.790 | 56.891 ± 1.111 | 105.427 ± 1.837 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 1 | `33554432` | 86.108 ± 0.439 | - | 89.247 ± 1.328 | - | 92.620 ± 0.506 | 98.480 ± 2.910 | 95.663 ± 1.207 | 106.165 ± 0.674 |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 33.835 ± 0.295 | - | 33.685 ± 0.470 | - | 34.001 ± 0.294 | 53.952 ± 0.247 | 91.474 ± 0.939 | 46.973 ± 0.771 |
| cpu/elementwise_reduction | `sin` | - | f64 | 1 | `8388608` | 22.920 ± 1.076 | - | 23.033 ± 0.225 | - | 27.506 ± 0.101 | 65.758 ± 0.175 | 47.027 ± 10.197 | 52.502 ± 3.922 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 4.797 ± 0.090 | - | 4.783 ± 0.038 | - | 10.038 ± 0.132 | 33.286 ± 0.341 | 47.745 ± 4.367 | 21.637 ± 5.933 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 1 | `33554432` | 96.490 ± 1.480 | - | 96.778 ± 0.971 | - | 97.399 ± 0.770 | 98.900 ± 1.235 | 158.538 ± 1.617 | 156.233 ± 1.060 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 34.751 ± 0.175 | - | 34.814 ± 0.272 | - | 35.105 ± 0.536 | 54.449 ± 0.915 | 159.461 ± 1.849 | 59.048 ± 1.463 |
| cpu/elementwise_reduction | `sub` | - | f64 | 1 | `33554432` | 93.161 ± 2.222 | - | 93.190 ± 2.062 | - | 98.625 ± 0.727 | 112.730 ± 1.102 | 99.092 ± 1.508 | 114.484 ± 1.199 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 39.171 ± 0.291 | - | 38.305 ± 0.545 | - | 39.256 ± 0.415 | 60.788 ± 1.394 | 98.914 ± 0.975 | 49.458 ± 0.483 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 1 | `8388608` | 52.670 ± 0.727 | - | 52.131 ± 1.201 | - | 28.943 ± 0.348 | 28.570 ± 0.155 | 53.766 ± 4.708 | 60.586 ± 4.824 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 11.909 ± 0.252 | - | 11.888 ± 0.329 | - | 11.414 ± 0.177 | 16.088 ± 0.320 | 56.692 ± 5.118 | 22.685 ± 6.319 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 1 | `33554432` | 99.375 ± 1.147 | 97.565 ± 0.625 | unsupported | - | 113.001 ± 1.717 | 105.175 ± 1.080 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 40.849 ± 0.331 | 41.069 ± 0.472 | unsupported | - | 41.721 ± 0.149 | 57.488 ± 0.454 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 1 | `1048576+1048576` | 1.147 ± 0.012 | - | 1.163 ± 0.015 | - | 1.166 ± 0.022 | 1.159 ± 0.009 | 5.441 ± 4.012 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.593 ± 0.022 | - | 0.621 ± 0.016 | - | 0.609 ± 0.021 | 1.164 ± 0.010 | 6.058 ± 2.743 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 1 | `4194304 -> 2097152` | 1.140 ± 0.008 | - | 1.157 ± 0.016 | - | 1.158 ± 0.010 | 1.182 ± 0.008 | 1.346 ± 0.662 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.588 ± 0.021 | - | 0.622 ± 0.037 | - | 0.598 ± 0.018 | 1.182 ± 0.015 | 6.407 ± 3.327 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 1 | `2097152` | 1.735 ± 0.018 | - | unsupported | - | 1.760 ± 0.008 | 1.776 ± 0.033 | 6.013 ± 5.182 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.878 ± 0.007 | - | unsupported | - | 0.921 ± 0.015 | 1.337 ± 0.081 | 6.684 ± 3.687 | - |
| cpu/indexing_layout | `gather` | - | f64 | 1 | `262144` | 0.490 ± 0.019 | - | 0.495 ± 0.023 | - | 0.778 ± 0.017 | 0.366 ± 0.057 | 0.895 ± 0.086 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.349 ± 0.027 | - | 0.384 ± 0.028 | - | 0.415 ± 0.028 | 0.254 ± 0.033 | 0.922 ± 0.105 | - |
| cpu/indexing_layout | `pad` | - | f64 | 1 | `2097152` | 1.151 ± 0.050 | - | 1.241 ± 0.110 | - | 1.767 ± 0.017 | 1.174 ± 0.025 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.593 ± 0.022 | - | 0.610 ± 0.028 | - | 0.909 ± 0.013 | 0.657 ± 0.023 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 1 | `2097152` | 1.145 ± 0.017 | - | 1.146 ± 0.030 | - | 1.161 ± 0.009 | 1.171 ± 0.012 | 1.668 ± 11.091 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.591 ± 0.018 | - | 0.611 ± 0.035 | - | 0.604 ± 0.020 | 0.656 ± 0.023 | 5.557 ± 7.972 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 1 | `262144` | 0.843 ± 0.133 | - | 0.856 ± 0.014 | - | 0.835 ± 0.011 | 0.616 ± 0.022 | 1.309 ± 0.101 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 0.897 ± 0.017 | - | 0.889 ± 0.025 | - | 0.684 ± 0.025 | 0.796 ± 0.260 | 1.345 ± 0.047 | - |
| cpu/indexing_layout | `slice` | - | f64 | 1 | `4194304 -> 2096128` | 1.825 ± 0.240 | - | 0.001 ± 0.000 | - | 1.758 ± 0.360 | 1.746 ± 0.028 | 5.817 ± 3.428 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.875 ± 0.008 | - | 0.001 ± 0.000 | - | 0.889 ± 0.005 | 1.744 ± 0.013 | 7.189 ± 2.660 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x2x2` | 0.067 ± 0.002 | - | 0.069 ± 0.000 | - | 0.054 ± 0.001 | 0.056 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x4x4` | 0.111 ± 0.008 | - | 0.109 ± 0.003 | - | 0.069 ± 0.008 | 0.090 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x8x8` | 0.210 ± 0.011 | - | 0.218 ± 0.013 | - | 0.256 ± 0.018 | 0.219 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x128x128` | 0.033 ± 0.001 | - | 0.035 ± 0.001 | - | 0.117 ± 0.001 | 0.109 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.001 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x32x32` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.049 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x128x128` | 0.270 ± 0.028 | - | 0.250 ± 0.033 | - | 0.951 ± 0.010 | 0.557 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x32x32` | 0.014 ± 0.000 | - | 0.020 ± 0.005 | - | 0.024 ± 0.000 | 0.059 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.023 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.069 ± 0.001 | - | 0.069 ± 0.001 | - | 0.046 ± 0.011 | 0.056 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.113 ± 0.005 | - | 0.109 ± 0.002 | - | 0.089 ± 0.001 | 0.084 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.090 ± 0.008 | - | 0.124 ± 0.016 | - | 0.252 ± 0.016 | 0.289 ± 0.066 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.049 ± 0.001 | - | 0.111 ± 0.025 | - | 0.091 ± 0.002 | 0.100 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.001 | 0.033 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.003 | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.004 | - | 0.008 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.128 ± 0.022 | - | 0.165 ± 0.027 | - | 0.617 ± 0.024 | 0.997 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.012 ± 0.000 | - | 0.054 ± 0.010 | - | 0.036 ± 0.001 | 0.039 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.022 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x2x2` | 0.408 ± 0.141 | - | 0.373 ± 0.014 | - | 0.501 ± 0.021 | 0.563 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x4x4` | 1.485 ± 0.041 | - | 1.507 ± 0.016 | - | 1.669 ± 0.023 | 1.902 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x8x8` | 4.891 ± 0.035 | - | 4.887 ± 0.091 | - | 5.354 ± 0.044 | 6.790 ± 0.187 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x128x128` | 1.065 ± 0.038 | - | 1.041 ± 0.064 | - | 1.322 ± 0.040 | 2.127 ± 0.094 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x32x32` | 0.063 ± 0.003 | - | 0.063 ± 0.000 | - | 0.078 ± 0.003 | 0.122 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.012 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.001 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x8x8` | 0.016 ± 0.000 | - | 0.019 ± 0.000 | - | 0.022 ± 0.001 | 0.040 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.002 | - | 0.013 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x8x8` | 0.020 ± 0.000 | - | 0.022 ± 0.000 | - | 0.026 ± 0.001 | 0.040 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x128x128` | 8.370 ± 0.100 | - | 8.423 ± 0.137 | - | 10.314 ± 0.016 | 15.698 ± 0.138 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x32x32` | 0.480 ± 0.012 | - | 0.481 ± 0.011 | - | 0.563 ± 0.008 | 0.697 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.019 ± 0.002 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x8x8` | 0.039 ± 0.000 | - | 0.041 ± 0.002 | - | 0.046 ± 0.001 | 0.070 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.170 ± 0.007 | - | 0.203 ± 0.013 | - | 0.495 ± 0.120 | 0.588 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.578 ± 0.049 | - | 0.593 ± 0.008 | - | 1.694 ± 0.021 | 2.255 ± 0.279 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 1.737 ± 0.028 | - | 1.769 ± 0.038 | - | 6.180 ± 0.016 | 5.374 ± 0.422 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 1.060 ± 0.047 | - | 1.074 ± 0.157 | - | 1.192 ± 0.018 | 2.887 ± 0.108 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.004 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.060 ± 0.001 | - | 0.062 ± 0.002 | - | 0.094 ± 0.002 | 0.118 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.013 ± 0.002 | 0.016 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.006 ± 0.002 | - | 0.007 ± 0.000 | - | 0.010 ± 0.002 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | - | 0.023 ± 0.000 | 0.042 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.020 ± 0.001 | - | 0.022 ± 0.000 | - | 0.028 ± 0.001 | 0.037 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 3.860 ± 0.038 | - | 3.894 ± 0.048 | - | 9.169 ± 0.070 | 24.980 ± 5.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.196 ± 0.004 | - | 0.228 ± 0.020 | - | 0.689 ± 0.021 | 0.709 ± 0.053 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.013 ± 0.000 | - | 0.014 ± 0.002 | - | 0.020 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.040 ± 0.000 | - | 0.041 ± 0.000 | - | 0.050 ± 0.001 | 0.063 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x2x2` | 0.356 ± 0.015 | - | 0.357 ± 0.016 | - | 0.326 ± 0.025 | 0.269 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x4x4` | 1.345 ± 0.012 | - | 1.325 ± 0.024 | - | 1.318 ± 0.012 | 1.315 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x8x8` | 4.183 ± 0.043 | - | 4.127 ± 0.054 | - | 3.899 ± 0.005 | 4.696 ± 0.147 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x128x128` | 0.632 ± 0.023 | - | 0.650 ± 0.023 | - | 0.728 ± 0.030 | 1.038 ± 0.105 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x32x32` | 0.053 ± 0.003 | - | 0.058 ± 0.017 | - | 0.052 ± 0.002 | 0.111 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.002 | - | 0.010 ± 0.000 | 0.013 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x8x8` | 0.014 ± 0.000 | - | 0.017 ± 0.000 | - | 0.016 ± 0.000 | 0.023 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.003 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x8x8` | 0.018 ± 0.000 | - | 0.019 ± 0.000 | - | 0.020 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x128x128` | 5.064 ± 0.148 | - | 5.122 ± 0.051 | - | 5.751 ± 0.049 | 7.809 ± 0.106 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x32x32` | 0.409 ± 0.014 | - | 0.414 ± 0.029 | - | 0.359 ± 0.019 | 0.538 ± 0.120 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x4x4` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x8x8` | 0.034 ± 0.000 | - | 0.035 ± 0.001 | - | 0.034 ± 0.001 | 0.079 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.367 ± 0.017 | - | 0.368 ± 0.021 | - | 0.429 ± 0.082 | 0.267 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 0.514 ± 0.024 | - | 0.541 ± 0.022 | - | 1.346 ± 0.027 | 0.924 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 1.485 ± 0.011 | - | 1.525 ± 0.036 | - | 4.646 ± 0.009 | 3.014 ± 0.098 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 0.649 ± 0.031 | - | 0.649 ± 0.029 | - | 0.757 ± 0.020 | 1.260 ± 0.778 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.053 ± 0.001 | - | 0.054 ± 0.001 | - | 0.063 ± 0.012 | 0.108 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.001 | - | 0.007 ± 0.001 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.018 ± 0.002 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | - | 0.022 ± 0.000 | 0.033 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 2.258 ± 0.037 | - | 2.266 ± 0.035 | - | 5.832 ± 0.082 | 10.994 ± 5.979 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.170 ± 0.004 | - | 0.208 ± 0.008 | - | 0.439 ± 0.014 | 0.324 ± 0.064 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.017 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.035 ± 0.006 | - | 0.035 ± 0.000 | - | 0.037 ± 0.000 | 0.098 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x2x2` | 0.295 ± 0.017 | - | 0.290 ± 0.007 | - | 0.148 ± 0.026 | 0.271 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x4x4` | 0.933 ± 0.027 | - | 0.931 ± 0.010 | - | 0.734 ± 0.011 | 1.304 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x8x8` | 2.630 ± 0.042 | - | 2.642 ± 0.070 | - | 2.242 ± 0.019 | 4.518 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x128x128` | 0.431 ± 0.008 | - | 0.426 ± 0.017 | - | 0.358 ± 0.014 | 0.959 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.001 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x32x32` | 0.030 ± 0.000 | - | 0.031 ± 0.002 | - | 0.030 ± 0.002 | 0.079 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.004 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.013 ± 0.001 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x4x4` | 0.005 ± 0.001 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.025 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x128x128` | 3.407 ± 0.009 | - | 3.403 ± 0.036 | - | 2.839 ± 0.041 | 7.497 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x32x32` | 0.234 ± 0.010 | - | 0.231 ± 0.011 | - | 0.176 ± 0.007 | 0.502 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x4x4` | 0.008 ± 0.001 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x8x8` | 0.022 ± 0.001 | - | 0.023 ± 0.000 | - | 0.023 ± 0.000 | 0.052 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.287 ± 0.015 | - | 0.281 ± 0.011 | - | 0.215 ± 0.011 | 0.266 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 0.348 ± 0.011 | - | 0.392 ± 0.028 | - | 0.759 ± 0.021 | 0.865 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 0.909 ± 0.010 | - | 0.966 ± 0.016 | - | 2.510 ± 0.018 | 2.928 ± 0.087 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.428 ± 0.013 | - | 0.426 ± 0.013 | - | 0.518 ± 0.033 | 1.211 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.030 ± 0.001 | - | 0.031 ± 0.000 | - | 0.034 ± 0.001 | 0.084 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.002 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.002 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.016 ± 0.001 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.250 ± 0.021 | - | 1.278 ± 0.024 | - | 3.947 ± 0.028 | 9.995 ± 0.557 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.089 ± 0.001 | - | 0.131 ± 0.029 | - | 0.211 ± 0.029 | 0.329 ± 0.083 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.001 | - | 0.014 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.022 ± 0.000 | - | 0.022 ± 0.000 | - | 0.025 ± 0.000 | 0.082 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x2x2` | 0.099 ± 0.013 | - | 0.100 ± 0.001 | - | 0.123 ± 0.003 | 0.085 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x4x4` | 0.186 ± 0.006 | - | 0.188 ± 0.006 | - | 0.163 ± 0.005 | 0.145 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x8x8` | 0.495 ± 0.021 | - | 0.489 ± 0.029 | - | 0.590 ± 0.038 | 0.491 ± 0.112 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x128x128` | 0.090 ± 0.008 | - | 0.094 ± 0.001 | - | 0.100 ± 0.001 | 0.159 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.001 | - | 0.004 ± 0.001 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x32x32` | 0.010 ± 0.000 | - | 0.011 ± 0.002 | - | 0.014 ± 0.001 | 0.031 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x64x24` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.017 ± 0.001 | 0.055 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.023 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.023 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x128x128` | 0.715 ± 0.034 | - | 0.728 ± 0.032 | - | 0.915 ± 0.030 | 0.988 ± 0.141 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x32x32` | 0.048 ± 0.001 | - | 0.047 ± 0.001 | - | 0.052 ± 0.000 | 0.097 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.022 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.001 | - | 0.012 ± 0.000 | 0.056 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.095 ± 0.001 | - | 0.102 ± 0.012 | - | 0.100 ± 0.003 | 0.117 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.179 ± 0.006 | - | 0.181 ± 0.004 | - | 0.124 ± 0.005 | 0.174 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.237 ± 0.010 | - | 0.269 ± 0.030 | - | 0.349 ± 0.026 | 0.674 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.170 ± 0.028 | - | 0.248 ± 0.065 | - | 0.113 ± 0.015 | 0.131 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.008 ± 0.000 | - | 0.010 ± 0.001 | - | 0.019 ± 0.002 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.009 ± 0.000 | - | 0.010 ± 0.002 | - | 0.023 ± 0.001 | 0.055 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.014 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.332 ± 0.024 | - | 0.366 ± 0.028 | - | 0.477 ± 0.051 | 0.780 ± 0.156 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.014 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.028 ± 0.003 | - | 0.048 ± 0.025 | - | 0.050 ± 0.005 | 0.111 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.015 ± 0.000 | 0.056 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.020 ± 0.001 | 0.054 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x2x2` | 0.213 ± 0.016 | - | 0.208 ± 0.028 | - | 0.142 ± 0.014 | 0.217 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x4x4` | 0.463 ± 0.009 | - | 0.466 ± 0.013 | - | 0.508 ± 0.014 | 0.575 ± 0.190 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x8x8` | 1.122 ± 0.020 | - | 1.134 ± 0.031 | - | 1.230 ± 0.017 | 1.612 ± 0.192 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x128x128` | 0.200 ± 0.018 | - | 0.199 ± 0.009 | - | 0.294 ± 0.015 | 0.453 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x32x32` | 0.013 ± 0.001 | - | 0.017 ± 0.003 | - | 0.012 ± 0.001 | 0.037 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.002 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x64x24` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.013 ± 0.001 | 0.073 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x128x128` | 1.554 ± 0.052 | - | 1.575 ± 0.087 | - | 2.394 ± 0.058 | 3.748 ± 0.129 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x32x32` | 0.091 ± 0.010 | - | 0.094 ± 0.005 | - | 0.072 ± 0.001 | 0.130 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.001 | - | 0.007 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x8x8` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.024 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.203 ± 0.004 | - | 0.210 ± 0.020 | - | 0.199 ± 0.003 | 0.198 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.175 ± 0.005 | - | 0.210 ± 0.016 | - | 0.664 ± 0.072 | 0.532 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.404 ± 0.015 | - | 0.423 ± 0.017 | - | 1.400 ± 0.030 | 1.028 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.194 ± 0.012 | - | 0.205 ± 0.016 | - | 0.277 ± 0.040 | 1.995 ± 0.802 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.014 ± 0.001 | - | 0.016 ± 0.001 | - | 0.020 ± 0.004 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.010 ± 0.002 | - | 0.012 ± 0.001 | - | 0.021 ± 0.003 | 0.032 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.003 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.002 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.006 ± 0.002 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 0.765 ± 0.018 | - | 0.800 ± 0.014 | - | 2.104 ± 0.235 | 10.052 ± 1.833 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.053 ± 0.000 | - | 0.090 ± 0.027 | - | 0.103 ± 0.004 | 0.227 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.013 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.126 ± 0.006 | - | 0.103 ± 0.015 | - | 0.059 ± 0.001 | 0.338 ± 0.166 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.185 ± 0.015 | - | 0.172 ± 0.016 | - | 0.077 ± 0.002 | 0.251 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.502 ± 0.020 | - | 0.486 ± 0.016 | - | 0.559 ± 0.031 | 0.564 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x128x128,rhs=1` | 0.065 ± 0.003 | - | 0.064 ± 0.004 | - | 0.085 ± 0.015 | 0.145 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x2x2,rhs=1` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x32x32,rhs=1` | 0.006 ± 0.000 | - | 0.008 ± 0.002 | - | 0.016 ± 0.001 | 0.045 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x4x4,rhs=1` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.001 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.009 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x128x128,rhs=1` | 0.474 ± 0.047 | - | 0.501 ± 0.024 | - | 0.619 ± 0.039 | 0.810 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x32x32,rhs=1` | 0.033 ± 0.001 | - | 0.038 ± 0.001 | - | 0.050 ± 0.006 | 0.096 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.014 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.122 ± 0.006 | - | 0.101 ± 0.002 | - | 0.088 ± 0.010 | 0.214 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.122 ± 0.003 | - | 0.170 ± 0.029 | - | 0.136 ± 0.021 | 0.251 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.223 ± 0.012 | - | 0.339 ± 0.014 | - | 0.403 ± 0.023 | 0.804 ± 0.108 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.126 ± 0.003 | - | 0.174 ± 0.110 | - | 0.089 ± 0.002 | 0.114 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.006 ± 0.001 | - | 0.008 ± 0.001 | - | 0.020 ± 0.004 | 0.025 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.015 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.018 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.019 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.219 ± 0.003 | - | 0.384 ± 0.026 | - | 0.329 ± 0.030 | 0.696 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.002 | - | 0.014 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.022 ± 0.001 | - | 0.034 ± 0.004 | - | 0.045 ± 0.001 | 0.111 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.014 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.022 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x2x2` | 0.785 ± 0.017 | - | 0.787 ± 0.022 | - | 0.985 ± 0.005 | 1.347 ± 0.300 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x4x4` | 2.607 ± 0.045 | - | 2.542 ± 0.034 | - | 3.762 ± 0.051 | 3.647 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x8x8` | 7.825 ± 0.055 | - | 7.825 ± 0.042 | - | 12.545 ± 0.082 | 10.532 ± 0.139 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x128x128` | 2.712 ± 0.031 | - | 2.734 ± 0.022 | - | 2.253 ± 0.056 | 2.999 ± 0.116 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x32x32` | 0.121 ± 0.015 | - | 0.117 ± 0.002 | - | 0.140 ± 0.017 | 0.181 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x64x24` | 0.093 ± 0.009 | - | 0.091 ± 0.016 | - | 0.120 ± 0.008 | 0.169 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x8x8` | 0.010 ± 0.001 | - | 0.011 ± 0.000 | - | 0.019 ± 0.001 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.017 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x8x8` | 0.025 ± 0.002 | - | 0.026 ± 0.001 | - | 0.043 ± 0.001 | 0.041 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.022 ± 0.014 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x8x8` | 0.032 ± 0.000 | - | 0.034 ± 0.000 | - | 0.057 ± 0.013 | 0.052 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x128x128` | 21.755 ± 0.106 | - | 21.707 ± 0.081 | - | 17.815 ± 0.050 | 23.939 ± 0.088 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x2x2` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.013 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x32x32` | 0.895 ± 0.021 | - | 0.892 ± 0.022 | - | 1.073 ± 0.044 | 1.078 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x4x4` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | - | 0.036 ± 0.001 | 0.038 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x8x8` | 0.061 ± 0.000 | - | 0.063 ± 0.000 | - | 0.101 ± 0.006 | 0.118 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 0.338 ± 0.014 | - | 0.357 ± 0.019 | - | 1.002 ± 0.013 | 1.290 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 0.934 ± 0.010 | - | 0.973 ± 0.022 | - | 3.882 ± 0.035 | 1.846 ± 0.539 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 2.676 ± 0.029 | - | 2.692 ± 0.015 | - | 13.662 ± 0.052 | 5.711 ± 0.256 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 2.680 ± 0.034 | - | 2.674 ± 0.134 | - | 2.615 ± 0.050 | 4.649 ± 0.102 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.013 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.115 ± 0.006 | - | 0.114 ± 0.001 | - | 0.147 ± 0.016 | 0.153 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.087 ± 0.003 | - | 0.088 ± 0.004 | - | 0.142 ± 0.007 | 0.183 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.019 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.002 | - | 0.019 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.024 ± 0.000 | - | 0.026 ± 0.001 | - | 0.043 ± 0.000 | 0.041 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.001 | - | 0.023 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.031 ± 0.000 | - | 0.033 ± 0.006 | - | 0.058 ± 0.001 | 0.052 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 9.884 ± 0.163 | - | 9.870 ± 0.127 | - | 20.660 ± 0.182 | 62.103 ± 78.960 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.017 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.349 ± 0.015 | - | 0.397 ± 0.012 | - | 1.075 ± 0.127 | 0.617 ± 0.088 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | - | 0.036 ± 0.001 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.060 ± 0.002 | - | 0.061 ± 0.000 | - | 0.105 ± 0.014 | 0.107 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x2x2` | 0.644 ± 0.015 | - | 0.640 ± 0.021 | - | 0.764 ± 0.020 | 0.840 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x4x4` | 2.067 ± 0.014 | - | 2.049 ± 0.025 | - | 3.088 ± 0.031 | 2.691 ± 0.057 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x8x8` | 6.788 ± 0.052 | - | 6.248 ± 0.052 | - | 9.129 ± 0.054 | 8.730 ± 0.151 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x128x128` | 1.480 ± 0.059 | - | 1.479 ± 0.048 | - | 1.354 ± 0.035 | 1.589 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x32x32` | 0.083 ± 0.001 | - | 0.085 ± 0.003 | - | 0.097 ± 0.010 | 0.147 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.001 | - | 0.009 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x64x24` | 0.059 ± 0.001 | - | 0.063 ± 0.006 | - | 0.068 ± 0.013 | 0.134 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x8x8` | 0.008 ± 0.003 | - | 0.010 ± 0.000 | - | 0.015 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.016 ± 0.001 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x8x8` | 0.020 ± 0.000 | - | 0.021 ± 0.000 | - | 0.030 ± 0.002 | 0.035 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.002 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x4x4` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x8x8` | 0.026 ± 0.000 | - | 0.028 ± 0.000 | - | 0.038 ± 0.000 | 0.043 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x128x128` | 11.675 ± 0.141 | - | 11.656 ± 0.133 | - | 10.650 ± 0.113 | 14.054 ± 0.086 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x32x32` | 0.631 ± 0.009 | - | 0.636 ± 0.012 | - | 0.681 ± 0.005 | 0.800 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x4x4` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | - | 0.030 ± 0.001 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x8x8` | 0.050 ± 0.000 | - | 0.052 ± 0.000 | - | 0.076 ± 0.005 | 0.108 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.621 ± 0.004 | - | 0.626 ± 0.008 | - | 0.736 ± 0.012 | 0.826 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 0.746 ± 0.007 | - | 0.773 ± 0.027 | - | 3.143 ± 0.011 | 1.397 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 2.116 ± 0.022 | - | 2.110 ± 0.066 | - | 10.168 ± 0.095 | 4.602 ± 0.075 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 1.450 ± 0.039 | - | 1.458 ± 0.045 | - | 1.482 ± 0.035 | 2.994 ± 0.446 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.002 | - | 0.006 ± 0.001 | - | 0.008 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.080 ± 0.005 | - | 0.082 ± 0.006 | - | 0.094 ± 0.017 | 0.112 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.065 ± 0.012 | - | 0.062 ± 0.006 | - | 0.078 ± 0.009 | 0.128 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.018 ± 0.006 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.002 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.016 ± 0.002 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.020 ± 0.000 | - | 0.021 ± 0.000 | - | 0.034 ± 0.001 | 0.034 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.002 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.019 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.025 ± 0.000 | - | 0.027 ± 0.000 | - | 0.041 ± 0.003 | 0.043 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 5.089 ± 0.087 | - | 5.180 ± 0.043 | - | 11.694 ± 0.041 | 24.079 ± 10.548 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.015 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.234 ± 0.012 | - | 0.271 ± 0.035 | - | 0.703 ± 0.012 | 0.473 ± 0.071 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.018 ± 0.000 | - | 0.020 ± 0.003 | - | 0.031 ± 0.001 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.049 ± 0.002 | - | 0.051 ± 0.001 | - | 0.076 ± 0.001 | 0.099 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x2x2` | 0.383 ± 0.016 | - | unsupported | - | 0.219 ± 0.012 | 0.479 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x4x4` | 1.519 ± 0.015 | - | unsupported | - | 1.272 ± 0.014 | 1.688 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x8x8` | 4.424 ± 0.102 | - | unsupported | - | 3.360 ± 0.047 | 4.369 ± 0.074 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x128x128` | 0.946 ± 0.011 | - | unsupported | - | 0.716 ± 0.018 | 0.826 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | unsupported | - | 0.005 ± 0.001 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x32x32` | 0.043 ± 0.000 | - | unsupported | - | 0.039 ± 0.003 | 0.046 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x64x24` | 0.033 ± 0.001 | - | unsupported | - | 0.031 ± 0.001 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.001 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x8x8` | 0.019 ± 0.000 | - | unsupported | - | 0.016 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x8x8` | 0.025 ± 0.001 | - | unsupported | - | 0.018 ± 0.001 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x128x128` | 7.535 ± 0.037 | - | unsupported | - | 5.621 ± 0.026 | 6.719 ± 0.125 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x32x32` | 0.319 ± 0.011 | - | unsupported | - | 0.248 ± 0.009 | 0.338 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | unsupported | - | 0.015 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x8x8` | 0.050 ± 0.005 | - | unsupported | - | 0.031 ± 0.000 | 0.040 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.369 ± 0.013 | - | unsupported | - | 0.324 ± 0.014 | 0.487 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 0.512 ± 0.021 | - | unsupported | - | 1.310 ± 0.022 | 0.929 ± 0.153 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.372 ± 0.055 | - | unsupported | - | 4.445 ± 0.215 | 2.317 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 0.947 ± 0.073 | - | unsupported | - | 0.811 ± 0.009 | 1.526 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | unsupported | - | 0.007 ± 0.005 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.045 ± 0.001 | - | unsupported | - | 0.039 ± 0.002 | 0.049 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.038 ± 0.002 | - | unsupported | - | 0.036 ± 0.004 | 0.053 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | unsupported | - | 0.013 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.015 ± 0.001 | - | unsupported | - | 0.017 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.012 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.020 ± 0.000 | - | unsupported | - | 0.020 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 2.379 ± 0.046 | - | unsupported | - | 6.301 ± 0.034 | 15.140 ± 2.888 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.111 ± 0.006 | - | unsupported | - | 0.261 ± 0.010 | 0.206 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.012 ± 0.000 | - | unsupported | - | 0.017 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.038 ± 0.000 | - | unsupported | - | 0.033 ± 0.000 | 0.040 ± 0.001 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x16x16,rhs=1` | 1.048 ± 0.024 | - | unsupported | - | 1.232 ± 0.031 | 2.556 ± 0.066 | 1.936 ± 0.097 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.081 ± 0.001 | - | unsupported | - | 0.038 ± 0.001 | 0.098 ± 0.006 | 0.087 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.135 ± 0.005 | - | unsupported | - | 0.047 ± 0.001 | 0.145 ± 0.005 | 0.145 ± 0.081 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.321 ± 0.022 | - | unsupported | - | 0.339 ± 0.025 | 0.342 ± 0.022 | 0.504 ± 0.016 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.502 ± 0.013 | - | unsupported | - | 0.481 ± 0.062 | 1.191 ± 0.108 | 2.055 ± 0.118 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.107 ± 0.001 | - | unsupported | - | 0.036 ± 0.006 | 0.065 ± 0.005 | 0.076 ± 0.006 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.165 ± 0.005 | - | unsupported | - | 0.058 ± 0.011 | 0.121 ± 0.008 | 0.116 ± 0.018 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.186 ± 0.010 | - | unsupported | - | 0.149 ± 0.004 | 0.552 ± 0.026 | 0.516 ± 0.030 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.454 ± 0.021 | - | unsupported | - | 0.444 ± 0.022 | 0.710 ± 0.040 | 0.252 ± 0.021 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.041 ± 0.005 | - | unsupported | - | 0.026 ± 0.000 | 0.127 ± 0.010 | 0.043 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.051 ± 0.002 | - | unsupported | - | 0.032 ± 0.000 | 0.156 ± 0.010 | 0.067 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.173 ± 0.005 | - | unsupported | - | 0.218 ± 0.009 | 0.273 ± 0.016 | 0.115 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.229 ± 0.029 | - | unsupported | - | 0.490 ± 0.055 | 0.995 ± 0.307 | 0.258 ± 0.021 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.056 ± 0.002 | - | unsupported | - | 0.037 ± 0.007 | 0.119 ± 0.014 | 0.043 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.073 ± 0.007 | - | unsupported | - | 0.051 ± 0.001 | 0.155 ± 0.012 | 0.064 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.096 ± 0.005 | - | unsupported | - | 0.251 ± 0.013 | 0.311 ± 0.042 | 0.117 ± 0.005 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.225 ± 0.013 | - | 0.235 ± 0.027 | - | 0.211 ± 0.003 | 0.381 ± 0.030 | 0.188 ± 0.019 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.031 ± 0.000 | - | 0.032 ± 0.001 | - | 0.048 ± 0.004 | 0.056 ± 0.001 | 0.037 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.037 ± 0.000 | - | 0.039 ± 0.005 | - | 0.062 ± 0.003 | 0.065 ± 0.001 | 0.053 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.106 ± 0.002 | - | 0.101 ± 0.002 | - | 0.110 ± 0.004 | 0.114 ± 0.010 | 0.082 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.098 ± 0.003 | - | 0.137 ± 0.060 | - | 0.256 ± 0.025 | 0.525 ± 0.046 | 0.154 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.046 ± 0.000 | - | 0.032 ± 0.000 | - | 0.062 ± 0.005 | 0.056 ± 0.001 | 0.036 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.036 ± 0.000 | - | 0.038 ± 0.000 | - | 0.090 ± 0.002 | 0.070 ± 0.009 | 0.051 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.048 ± 0.001 | - | 0.057 ± 0.004 | - | 0.138 ± 0.013 | 0.179 ± 0.009 | 0.082 ± 0.002 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 1 | `1536x1536` | 20.436 ± 0.259 | - | 20.561 ± 0.138 | - | 43.785 ± 0.433 | 64.793 ± 1.421 | 39.749 ± 7.058 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 13.260 ± 0.223 | - | 14.783 ± 0.352 | - | 15.414 ± 0.127 | 51.976 ± 9.473 | 33.214 ± 7.153 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 1 | `1024x1024` | 13.482 ± 0.152 | - | 11.061 ± 0.106 | - | 11.907 ± 0.046 | 15.396 ± 0.154 | 14.190 ± 2.438 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 10.366 ± 0.176 | - | 8.781 ± 0.429 | - | 6.059 ± 0.169 | 12.979 ± 0.990 | 9.114 ± 0.158 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 1 | `160x160` | 5.125 ± 0.089 | - | 5.160 ± 0.081 | - | 4.696 ± 0.036 | 5.615 ± 0.142 | 5.485 ± 0.097 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 7.123 ± 0.097 | - | 8.825 ± 0.355 | - | 6.495 ± 0.078 | 8.037 ± 0.183 | 7.841 ± 0.133 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 1 | `192x192` | 6.226 ± 0.156 | - | 6.275 ± 0.080 | - | 5.876 ± 0.081 | 6.631 ± 0.042 | 6.447 ± 0.095 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 7.881 ± 0.251 | - | 8.934 ± 0.441 | - | 7.401 ± 0.066 | 9.358 ± 0.132 | 9.120 ± 0.130 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 1 | `512x512` | 8.860 ± 0.113 | - | 8.916 ± 0.054 | - | 9.488 ± 0.052 | 22.717 ± 0.179 | 9.767 ± 0.631 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 9.640 ± 0.157 | - | 10.152 ± 1.098 | - | 9.326 ± 0.061 | 21.975 ± 1.994 | 8.689 ± 0.200 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `256x128` | 0.181 ± 0.011 | 0.178 ± 0.010 | unsupported | - | 0.231 ± 0.003 | 0.552 ± 0.005 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `768x384` | 3.387 ± 0.048 | 3.447 ± 0.061 | unsupported | - | 4.617 ± 0.023 | 6.247 ± 0.100 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.237 ± 0.008 | 0.463 ± 0.044 | unsupported | - | 0.187 ± 0.001 | 1.593 ± 0.008 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 3.046 ± 0.019 | 3.184 ± 0.084 | unsupported | - | 2.650 ± 0.029 | 9.027 ± 0.184 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 1 | `768x768` | 18.952 ± 0.382 | - | 18.606 ± 0.228 | - | 15.961 ± 0.207 | 30.811 ± 0.263 | 19.939 ± 1.771 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 14.234 ± 0.239 | - | 14.673 ± 0.378 | - | 8.755 ± 0.118 | 18.469 ± 0.332 | 13.228 ± 0.039 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 1 | `768x384,rhs=16` | - | 7.266 ± 0.073 | 7.062 ± 0.055 | - | 4.294 ± 0.052 | 35.871 ± 0.044 | 4.520 ± 0.069 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 4.882 ± 0.057 | 5.495 ± 0.148 | - | 3.018 ± 0.030 | 41.261 ± 1.251 | 4.182 ± 0.148 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 1 | `1024x1024` | 13.658 ± 0.295 | - | 13.814 ± 0.127 | - | 22.446 ± 0.236 | 28.538 ± 0.283 | 19.591 ± 11.545 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 10.398 ± 0.071 | - | 11.675 ± 0.366 | - | 11.506 ± 0.403 | 22.765 ± 1.617 | 23.248 ± 9.017 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 1 | `2048x2048` | 1.151 ± 0.018 | - | 1.160 ± 0.029 | - | 1.169 ± 0.005 | 5.187 ± 0.252 | 1.612 ± 0.070 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.596 ± 0.025 | - | 0.632 ± 0.039 | - | 1.171 ± 0.018 | 8.324 ± 0.275 | 1.461 ± 0.354 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 1 | `512x256` | 10.584 ± 0.108 | - | 10.577 ± 0.089 | - | 15.955 ± 0.154 | 11.345 ± 0.091 | 12.876 ± 0.821 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 11.192 ± 0.204 | - | 10.567 ± 0.057 | - | 42.529 ± 0.174 | 15.908 ± 0.581 | 16.621 ± 0.717 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 1 | `512x256` | 10.680 ± 0.230 | - | 10.603 ± 0.083 | - | 15.946 ± 0.095 | 11.349 ± 0.070 | 12.869 ± 0.143 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 11.175 ± 0.269 | - | 10.579 ± 0.212 | - | 42.420 ± 0.249 | 15.974 ± 1.575 | 16.526 ± 1.992 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `256x128` | 0.565 ± 0.004 | 0.583 ± 0.017 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `768x384` | 13.298 ± 0.521 | 13.498 ± 0.111 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.826 ± 0.062 | 0.970 ± 0.045 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 8.835 ± 0.360 | 9.042 ± 0.130 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `256x128` | 0.567 ± 0.015 | 0.587 ± 0.015 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `768x384` | 13.092 ± 0.148 | 13.508 ± 0.070 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.800 ± 0.036 | 0.954 ± 0.034 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 8.534 ± 0.072 | 9.097 ± 0.306 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 1 | `1024x1024` | 13.316 ± 0.179 | - | 10.974 ± 0.174 | - | 11.931 ± 0.066 | 15.580 ± 0.243 | 14.420 ± 0.405 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 10.428 ± 0.332 | - | 8.697 ± 0.558 | - | 6.009 ± 0.129 | 12.843 ± 2.202 | 9.073 ± 0.711 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 1 | `768x384` | - | 32.433 ± 0.635 | 31.775 ± 0.204 | - | 68.052 ± 0.491 | 38.317 ± 0.256 | 42.625 ± 8.604 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 24.073 ± 0.252 | 27.348 ± 1.447 | - | 155.059 ± 2.162 | 46.034 ± 2.062 | 47.786 ± 6.257 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 1 | `4096x4096,rhs=64` | 20.439 ± 0.543 | - | 21.573 ± 0.359 | - | 14.944 ± 0.374 | 107.803 ± 2.505 | 19.055 ± 0.234 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 13.494 ± 0.122 | - | 16.248 ± 0.477 | - | 8.064 ± 0.331 | 111.386 ± 19.394 | 13.715 ± 0.343 | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `1024x64` | 0.068 ± 0.004 | 0.064 ± 0.001 | 0.067 ± 0.001 | 1 | 0.070 ± 0.016 | 0.080 ± 0.019 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `4096x256` | 1.092 ± 0.025 | 1.083 ± 0.016 | 1.090 ± 0.034 | 1 | 0.497 ± 0.024 | 0.810 ± 0.117 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.036 ± 0.001 | 0.038 ± 0.028 | 0.067 ± 0.009 | 1 | 0.040 ± 0.050 | 0.088 ± 0.019 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.491 ± 0.003 | 0.513 ± 0.007 | 0.507 ± 0.004 | 1 | 0.486 ± 0.043 | 0.567 ± 0.182 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `1024x64` | 0.032 ± 0.001 | 0.032 ± 0.001 | 0.033 ± 0.001 | 1 | 0.057 ± 0.019 | 0.149 ± 0.001 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `4096x256` | 0.555 ± 0.046 | 0.540 ± 0.031 | 0.501 ± 0.013 | 1 | 1.015 ± 0.082 | 1.927 ± 0.016 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.019 ± 0.000 | 0.020 ± 0.001 | 0.022 ± 0.002 | 1 | 0.058 ± 0.007 | 0.098 ± 0.007 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.260 ± 0.003 | 0.290 ± 0.010 | 0.292 ± 0.007 | 1 | 0.451 ± 0.011 | 0.819 ± 0.028 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `1024x64` | 0.106 ± 0.001 | 0.106 ± 0.001 | 0.108 ± 0.001 | 1 | 0.136 ± 0.004 | 0.111 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `4096x256` | 1.702 ± 0.023 | 1.819 ± 0.032 | 1.641 ± 0.017 | 1 | 2.452 ± 0.026 | 1.416 ± 0.051 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.047 ± 0.001 | 0.048 ± 0.001 | 0.050 ± 0.001 | 1 | 0.065 ± 0.003 | 0.095 ± 0.007 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 0.736 ± 0.008 | 0.755 ± 0.015 | 0.746 ± 0.014 | 1 | 0.956 ± 0.020 | 0.765 ± 0.024 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.044 ± 0.001 | 0.043 ± 0.001 | 0.043 ± 0.000 | 1 | 0.108 ± 0.001 | 0.143 ± 0.040 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.417 ± 0.071 | 0.445 ± 0.020 | 0.410 ± 0.046 | 1 | 0.687 ± 0.006 | 1.778 ± 0.025 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.025 ± 0.000 | 0.055 ± 0.001 | 0.056 ± 0.001 | 1 | 0.050 ± 0.001 | 0.123 ± 0.034 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.177 ± 0.022 | 0.200 ± 0.028 | 0.199 ± 0.025 | 1 | 0.504 ± 0.037 | 1.332 ± 0.128 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.027 ± 0.008 | 0.024 ± 0.002 | 0.025 ± 0.001 | 1 | 0.143 ± 0.001 | 0.102 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.597 ± 0.088 | 0.635 ± 0.073 | 0.574 ± 0.061 | 1 | 2.131 ± 0.027 | 1.584 ± 0.037 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.038 ± 0.001 | 0.056 ± 0.025 | 0.056 ± 0.003 | 1 | 0.097 ± 0.001 | 0.091 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.363 ± 0.042 | 0.418 ± 0.025 | 0.421 ± 0.025 | 1 | 1.436 ± 0.017 | 1.042 ± 0.218 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.051 ± 0.005 | 0.053 ± 0.004 | 0.052 ± 0.001 | 1 | 0.069 ± 0.001 | 0.238 ± 0.020 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.614 ± 0.104 | 0.632 ± 0.097 | 0.596 ± 0.090 | 1 | 0.717 ± 0.009 | 2.837 ± 0.096 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.052 ± 0.001 | 0.081 ± 0.003 | 0.081 ± 0.005 | 1 | 0.041 ± 0.002 | 0.221 ± 0.024 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.309 ± 0.018 | 0.344 ± 0.017 | 0.349 ± 0.017 | 1 | 0.528 ± 0.020 | 1.854 ± 0.074 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.052 ± 0.005 | 0.045 ± 0.003 | 0.046 ± 0.001 | 1 | 0.069 ± 0.002 | 0.176 ± 0.011 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.018 ± 0.063 | 0.952 ± 0.058 | 0.942 ± 0.083 | 1 | 1.720 ± 0.018 | 1.958 ± 0.012 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.057 ± 0.001 | 0.077 ± 0.002 | 0.070 ± 0.004 | 1 | 0.082 ± 0.001 | 0.152 ± 0.036 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.566 ± 0.021 | 0.668 ± 0.022 | 0.675 ± 0.008 | 1 | 0.773 ± 0.018 | 1.215 ± 0.035 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.064 ± 0.004 | 0.065 ± 0.026 | 0.062 ± 0.001 | 1 | unsupported | 0.230 ± 0.001 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.778 ± 0.084 | 0.727 ± 0.079 | 0.712 ± 0.082 | 1 | unsupported | 4.302 ± 0.148 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.055 ± 0.001 | 0.081 ± 0.007 | 0.080 ± 0.004 | 1 | unsupported | 0.267 ± 0.010 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.356 ± 0.019 | 0.399 ± 0.015 | 0.399 ± 0.019 | 1 | unsupported | 2.491 ± 0.365 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.051 ± 0.001 | 0.049 ± 0.001 | 0.050 ± 0.001 | 1 | unsupported | 0.166 ± 0.015 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.995 ± 0.005 | 0.936 ± 0.040 | 0.942 ± 0.026 | 1 | unsupported | 2.664 ± 0.101 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.052 ± 0.000 | 0.066 ± 0.015 | 0.067 ± 0.003 | 1 | unsupported | 0.191 ± 0.009 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.563 ± 0.007 | 0.669 ± 0.013 | 0.662 ± 0.009 | 1 | unsupported | 1.776 ± 0.019 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.000 | 3 | 0.009 ± 0.000 | 0.019 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.149 ± 0.002 | 0.153 ± 0.002 | 0.153 ± 0.003 | 3 | 0.155 ± 0.005 | 0.228 ± 0.004 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.012 ± 0.001 | 0.017 ± 0.005 | 0.042 ± 0.002 | 3 | 0.010 ± 0.001 | 0.040 ± 0.005 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.054 ± 0.006 | 0.083 ± 0.005 | 0.080 ± 0.007 | 3 | 0.052 ± 0.006 | 0.167 ± 0.017 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.001 | 3 | 0.006 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.160 ± 0.004 | 0.160 ± 0.003 | 0.163 ± 0.003 | 3 | 0.216 ± 0.005 | 0.189 ± 0.005 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.012 ± 0.000 | 0.017 ± 0.004 | 0.040 ± 0.005 | 3 | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.077 ± 0.005 | 0.116 ± 0.004 | 0.104 ± 0.012 | 3 | 0.096 ± 0.011 | 0.109 ± 0.018 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.022 ± 0.002 | 0.021 ± 0.001 | 0.021 ± 0.001 | 1 | 0.057 ± 0.002 | 0.125 ± 0.026 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.297 ± 0.097 | 0.296 ± 0.089 | 0.300 ± 0.089 | 1 | 0.789 ± 0.005 | 1.624 ± 0.079 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.016 ± 0.001 | 0.031 ± 0.028 | 0.048 ± 0.002 | 1 | 0.065 ± 0.002 | 0.100 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.159 ± 0.023 | 0.187 ± 0.023 | 0.186 ± 0.026 | 1 | 0.610 ± 0.013 | 1.222 ± 0.032 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.019 ± 0.003 | 0.017 ± 0.001 | 0.019 ± 0.001 | 1 | 0.091 ± 0.002 | 0.097 ± 0.029 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.475 ± 0.084 | 0.490 ± 0.071 | 0.459 ± 0.060 | 1 | 2.385 ± 0.023 | 1.451 ± 0.024 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.029 ± 0.000 | 0.027 ± 0.024 | 0.048 ± 0.020 | 1 | 0.138 ± 0.003 | 0.096 ± 0.043 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.272 ± 0.072 | 0.306 ± 0.046 | 0.305 ± 0.037 | 1 | 2.112 ± 0.140 | 1.111 ± 0.034 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `1024x64` | 0.024 ± 0.002 | 0.024 ± 0.001 | 0.025 ± 0.001 | 1 | 0.054 ± 0.001 | 0.111 ± 0.002 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `4096x256` | 0.423 ± 0.014 | 0.412 ± 0.035 | 0.378 ± 0.043 | 1 | 1.006 ± 0.090 | 1.319 ± 0.029 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.015 ± 0.000 | 0.017 ± 0.004 | 0.018 ± 0.001 | 1 | 0.050 ± 0.003 | 0.096 ± 0.004 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.200 ± 0.007 | 0.231 ± 0.091 | 0.224 ± 0.007 | 1 | 0.456 ± 0.032 | 0.794 ± 0.043 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `1024x64` | 0.025 ± 0.001 | 0.025 ± 0.000 | 0.026 ± 0.001 | 1 | 0.054 ± 0.001 | 0.139 ± 0.003 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `4096x256` | 0.451 ± 0.009 | 0.431 ± 0.033 | 0.401 ± 0.023 | 1 | 1.055 ± 0.074 | 1.329 ± 0.019 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.016 ± 0.000 | 0.017 ± 0.002 | 0.018 ± 0.001 | 1 | 0.050 ± 0.001 | 0.082 ± 0.007 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.212 ± 0.028 | 0.214 ± 0.036 | 0.233 ± 0.006 | 1 | 0.444 ± 0.010 | 0.799 ± 0.043 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.044 ± 0.006 | 0.044 ± 0.005 | 0.043 ± 0.001 | 1 | 0.074 ± 0.004 | 0.216 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.645 ± 0.086 | 0.615 ± 0.102 | 0.635 ± 0.106 | 1 | 0.810 ± 0.008 | 2.756 ± 0.082 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.049 ± 0.000 | 0.081 ± 0.001 | 0.084 ± 0.004 | 1 | 0.040 ± 0.001 | 0.224 ± 0.023 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.299 ± 0.013 | 0.332 ± 0.016 | 0.332 ± 0.017 | 1 | 0.339 ± 0.015 | 1.917 ± 0.068 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.044 ± 0.003 | 0.043 ± 0.001 | 0.044 ± 0.001 | 1 | 0.090 ± 0.005 | 0.156 ± 0.001 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.824 ± 0.027 | 0.807 ± 0.038 | 0.792 ± 0.041 | 1 | 1.604 ± 0.044 | 1.912 ± 0.035 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.040 ± 0.001 | 0.047 ± 0.002 | 0.057 ± 0.004 | 1 | 0.080 ± 0.002 | 0.151 ± 0.021 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.463 ± 0.035 | 0.542 ± 0.021 | 0.529 ± 0.017 | 1 | 0.518 ± 0.019 | 1.276 ± 0.034 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `1024x64` | 0.076 ± 0.002 | 0.077 ± 0.001 | 0.078 ± 0.001 | 1 | 0.122 ± 0.002 | 0.203 ± 0.002 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `4096x256` | 1.268 ± 0.043 | 1.304 ± 0.026 | 1.229 ± 0.049 | 1 | 2.130 ± 0.032 | 2.755 ± 0.018 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.037 ± 0.001 | 0.039 ± 0.001 | 0.040 ± 0.001 | 1 | 0.087 ± 0.003 | 0.188 ± 0.022 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 0.556 ± 0.006 | 0.584 ± 0.012 | 0.572 ± 0.005 | 1 | 0.847 ± 0.018 | 1.481 ± 0.018 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.623 ± 0.001 | 0.655 ± 0.003 | 0.654 ± 0.006 | 43 | 0.261 ± 0.001 | 0.116 ± 0.008 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 9.939 ± 0.107 | 12.711 ± 2.164 | 11.146 ± 0.879 | 49 | 6.291 ± 0.231 | 1.391 ± 0.070 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.402 ± 0.005 | 0.552 ± 0.009 | 0.543 ± 0.032 | 43 | 0.189 ± 0.003 | 0.101 ± 0.006 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 5.378 ± 0.085 | 6.691 ± 0.383 | 5.958 ± 0.208 | 49 | 2.422 ± 0.072 | 0.808 ± 0.046 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.631 ± 0.004 | 0.648 ± 0.006 | 0.646 ± 0.006 | 43 | 0.314 ± 0.001 | 0.134 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 10.155 ± 0.185 | 11.749 ± 1.566 | 11.226 ± 0.683 | 49 | 4.812 ± 0.027 | 1.688 ± 0.071 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.430 ± 0.006 | 0.573 ± 0.023 | 0.567 ± 0.012 | 43 | 0.220 ± 0.010 | 0.117 ± 0.015 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 5.608 ± 0.040 | 6.626 ± 0.752 | 6.156 ± 0.619 | 49 | 2.397 ± 0.013 | 0.898 ± 0.016 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 1 | `33554432` | 43.945 ± 0.125 | - | unsupported | - | 45.133 ± 0.408 | - | 41.022 ± 0.567 | 42.487 ± 2.408 |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 22.593 ± 0.328 | - | unsupported | - | 23.220 ± 0.163 | - | 42.416 ± 0.294 | 23.165 ± 0.176 |
| cpu/output_reuse | `conj_into` | - | c64 | 1 | `16777216` | 32.517 ± 0.125 | - | unsupported | - | 29.053 ± 0.221 | - | 31.162 ± 0.288 | 30.037 ± 0.231 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 15.375 ± 0.364 | - | unsupported | - | 15.791 ± 4.609 | - | 30.497 ± 0.356 | 16.123 ± 0.336 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 1 | `33554432` | 20.332 ± 0.053 | - | unsupported | - | 29.560 ± 0.229 | - | 19.853 ± 0.191 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 15.433 ± 0.333 | - | unsupported | - | 15.684 ± 0.136 | - | 19.913 ± 0.125 | - |
| cpu/output_reuse | `div_into` | - | f64 | 1 | `33554432` | 44.347 ± 0.368 | - | unsupported | - | 43.889 ± 0.352 | - | 43.079 ± 0.356 | 43.288 ± 0.439 |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 22.458 ± 0.277 | - | unsupported | - | 22.895 ± 0.144 | - | 43.465 ± 0.240 | 23.193 ± 0.137 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 1 | `1024x1024` | 23.233 ± 0.094 | - | unsupported | - | 20.673 ± 0.079 | - | 22.518 ± 0.116 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 13.272 ± 0.145 | - | unsupported | - | 10.543 ± 0.271 | - | 12.241 ± 0.122 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 1 | `1024x1024` | 23.440 ± 0.063 | - | unsupported | - | 20.683 ± 0.097 | - | 22.341 ± 0.090 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 13.301 ± 0.089 | - | unsupported | - | 10.571 ± 0.117 | - | 11.897 ± 0.111 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 1 | `33554432` | 43.754 ± 0.525 | - | unsupported | - | 44.704 ± 0.296 | - | 40.894 ± 0.266 | 43.544 ± 3.626 |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 22.685 ± 0.144 | - | unsupported | - | 23.128 ± 1.285 | - | 44.054 ± 0.095 | 23.242 ± 0.180 |
| cpu/output_reuse | `neg_into` | - | f64 | 1 | `33554432` | 31.612 ± 0.171 | - | unsupported | - | 29.167 ± 0.131 | - | 27.903 ± 0.469 | 29.194 ± 0.441 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 14.979 ± 0.246 | - | unsupported | - | 15.748 ± 0.075 | - | 27.682 ± 0.108 | 15.032 ± 0.075 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `256x256,rhs=16` | 0.315 ± 0.005 | unsupported | unsupported | - | 0.363 ± 0.010 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `768x768,rhs=16` | 5.481 ± 0.031 | unsupported | unsupported | - | 6.349 ± 0.019 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.440 ± 0.004 | unsupported | unsupported | - | 0.361 ± 0.004 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 4.278 ± 0.103 | unsupported | unsupported | - | 3.391 ± 0.051 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 1 | `33554432` | 43.990 ± 0.302 | - | unsupported | - | 45.051 ± 0.361 | - | 43.434 ± 0.382 | 43.408 ± 2.858 |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 22.711 ± 0.431 | - | unsupported | - | 23.108 ± 0.149 | - | 44.106 ± 0.243 | 23.443 ± 0.104 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 1 | `8192x1 -> 8192x4096` | 75.783 ± 0.490 | - | 0.001 ± 0.000 | - | 81.014 ± 6.870 | 74.594 ± 0.242 | 84.644 ± 0.191 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 33.502 ± 0.806 | - | 0.001 ± 0.000 | - | 27.332 ± 0.902 | 43.293 ± 0.785 | 88.528 ± 1.421 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 1 | `33554432` | 50.975 ± 0.322 | - | 50.233 ± 0.869 | - | 55.352 ± 1.672 | 53.844 ± 1.126 | 56.527 ± 0.398 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 20.599 ± 0.492 | - | 20.511 ± 0.201 | - | 21.255 ± 0.362 | 30.407 ± 0.429 | 61.119 ± 0.597 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 1 | `8192 -> 8192x8192` | 150.628 ± 2.098 | - | 150.502 ± 0.995 | - | 151.465 ± 1.027 | 153.937 ± 2.817 | 165.575 ± 3.012 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 54.364 ± 1.155 | - | 54.892 ± 0.478 | - | 54.425 ± 0.160 | 84.757 ± 0.718 | 171.389 ± 4.115 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 1 | `8388608x2x2 -> 8388608x2` | 41.892 ± 0.390 | - | 41.530 ± 0.110 | - | 54.863 ± 0.716 | 47.373 ± 0.288 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 16.546 ± 0.192 | - | 16.493 ± 0.268 | - | 22.461 ± 0.589 | 26.830 ± 0.871 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 1 | `33554432 -> 8192x4096` | 141.584 ± 0.378 | - | 0.001 ± 0.000 | - | 88.022 ± 1.603 | 95.355 ± 0.973 | 150.041 ± 0.715 | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 33.686 ± 0.419 | - | 0.001 ± 0.000 | - | 33.106 ± 0.399 | 38.787 ± 1.033 | 156.895 ± 1.746 | - |
| cpu/structural_shape | `transpose` | - | f64 | 1 | `4096x4096` | 84.411 ± 3.085 | - | 0.001 ± 0.000 | - | 60.737 ± 0.298 | 75.171 ± 0.281 | 193.778 ± 8.769 | 73.105 ± 1.090 |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 38.478 ± 0.512 | - | 0.001 ± 0.000 | - | 61.001 ± 0.500 | 41.027 ± 0.540 | 195.262 ± 1.523 | 36.687 ± 1.948 |
| cpu/structural_shape | `tril` | - | f64 | 1 | `4096x4096` | 41.658 ± 0.206 | - | 41.530 ± 0.512 | - | 50.052 ± 0.280 | 44.917 ± 1.591 | 62.185 ± 0.233 | - |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 17.923 ± 0.281 | - | 17.731 ± 0.133 | - | 19.505 ± 0.078 | 24.632 ± 0.229 | 63.561 ± 0.475 | - |
| cpu/structural_shape | `triu` | - | f64 | 1 | `4096x4096` | 41.193 ± 0.181 | - | 41.397 ± 0.833 | - | 45.591 ± 0.512 | 42.625 ± 2.062 | 60.836 ± 0.931 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 17.676 ± 0.541 | - | 17.518 ± 0.077 | - | 16.998 ± 0.073 | 24.598 ± 0.706 | 63.414 ± 0.422 | - |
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
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 6.078848 | 379928.00 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 1.751990 | 109499.38 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 1.791484 | 111967.75 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 4.579997 | 286249.81 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 1.144065 | 71504.06 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 1.661986 | 103874.12 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 5.221269 | 326329.31 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 1.922712 | 120169.50 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 1.854199 | 115887.44 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 4.428943 | 276808.94 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 1.405206 | 87825.38 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.090077 | 130629.81 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 18.600256 | 1162516.00 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 18.554180 | 1159636.25 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 9.585368 | 599085.50 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 9.862972 | 616435.75 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 18.791740 | 1174483.75 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 18.795138 | 1174696.12 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 9.348412 | 584275.75 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 9.748514 | 609282.12 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.838233 | 552389.56 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 3.702014 | 231375.88 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 2.889336 | 180583.50 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 2.850667 | 178166.69 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 99.945270 | 6246579.38 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 73.869027 | 4616814.19 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 54.190927 | 3386932.94 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 55.158859 | 3447428.69 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 25.488483 | 1593030.19 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 2.986314 | 186644.62 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 3.792869 | 237054.31 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 7.404275 | 462767.19 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 144.424836 | 9026552.25 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 42.399568 | 2649973.00 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 48.739756 | 3046234.75 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 50.944698 | 3184043.62 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 9.036771 | 564798.19 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 9.329889 | 583118.06 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 212.771048 | 13298190.50 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 215.962965 | 13497685.31 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 13.220836 | 826302.25 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 15.525324 | 970332.75 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 141.366948 | 8835434.25 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 144.678341 | 9042396.31 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 9.065317 | 566582.31 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 9.390658 | 586916.12 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 209.471443 | 13091965.19 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 216.132900 | 13508306.25 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 12.805554 | 800347.12 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 15.262893 | 953930.81 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 136.548791 | 8534299.44 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 145.558467 | 9097404.19 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 5.102235 | 79722.42 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.464817 | 69762.77 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.355635 | 68056.80 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.091446 | 63928.84 |
| erf | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.262603 | 66603.17 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 6.479265 | 809908.12 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 3.979454 | 497431.75 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.739242 | 1092405.25 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.663596 | 1082949.50 |
| erf | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 8.721423 | 1090177.88 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.626047 | 87906.98 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.568017 | 40125.27 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.298853 | 35919.58 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.458912 | 38420.50 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.308568 | 67321.38 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.535779 | 566972.38 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.888748 | 486093.50 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.930300 | 491287.50 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.104142 | 513017.75 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.057416 | 507177.00 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.538086 | 149032.59 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.643168 | 56924.50 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.073999 | 32406.23 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.020995 | 31578.05 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.084189 | 32565.45 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.416371 | 1927046.38 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.120212 | 1015026.50 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.437704 | 554713.00 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.322978 | 540372.25 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.009881 | 501235.12 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.264654 | 97885.22 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.713464 | 58022.88 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.233527 | 19273.86 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.285160 | 20080.62 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.376398 | 21506.22 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.550628 | 818828.50 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.607542 | 450942.75 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.081991 | 260248.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.322457 | 290307.12 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.337821 | 292227.62 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.125801 | 111340.64 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.735779 | 136496.55 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.792980 | 106140.31 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.801140 | 106267.81 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 6.910190 | 107971.72 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.326092 | 1415761.50 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 19.616209 | 2452026.12 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.612277 | 1701534.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 14.550397 | 1818799.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.128235 | 1641029.38 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.111580 | 95493.44 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.150976 | 64859.00 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.002836 | 46919.31 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.089665 | 48276.02 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.217554 | 50274.28 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.123295 | 765411.88 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.650849 | 956356.12 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.891891 | 736486.38 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.041787 | 755223.38 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.967441 | 745930.12 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.145652 | 142900.81 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.889385 | 107646.64 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.792011 | 43625.17 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.722908 | 42545.44 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.760685 | 43135.70 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.220837 | 1777604.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.496718 | 687089.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.337693 | 417211.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.558547 | 444818.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.278081 | 409760.12 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.878162 | 123096.28 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.176892 | 49638.94 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.615717 | 25245.58 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.532814 | 55200.22 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.577241 | 55894.39 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.657198 | 1332149.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.033565 | 504195.63 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.412934 | 176616.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.601377 | 200172.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.592734 | 199091.75 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.505960 | 101655.62 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.157544 | 143086.62 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.752563 | 27383.80 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.560064 | 24376.00 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.580644 | 24697.56 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.675280 | 1584410.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 17.046166 | 2130770.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.775899 | 596987.38 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.077226 | 634653.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.593357 | 574169.62 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.792352 | 90505.50 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.232390 | 97381.09 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.457240 | 38394.38 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.601906 | 56279.78 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.589138 | 56080.28 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.336914 | 1042114.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 11.487040 | 1435880.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.904286 | 363035.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.342414 | 417801.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.366108 | 420763.50 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.245156 | 238205.56 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.414970 | 68983.91 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.295991 | 51499.86 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.365300 | 52582.81 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.347529 | 52305.14 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 22.699646 | 2837455.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.739455 | 717431.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.908956 | 613619.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.053066 | 631633.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.766635 | 595829.38 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.129425 | 220772.27 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.622246 | 40972.59 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.350817 | 52356.52 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.209638 | 81400.59 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.158502 | 80601.59 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.832191 | 1854023.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.226994 | 528374.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.475641 | 309455.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.752673 | 344084.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.789274 | 348659.25 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.252525 | 175820.70 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.423975 | 69124.61 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.358088 | 52470.12 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.866875 | 44794.92 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.916719 | 45573.73 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.662132 | 1957766.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 13.763390 | 1720423.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.141701 | 1017712.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.614695 | 951836.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.538446 | 942305.75 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.709140 | 151705.31 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.271313 | 82364.27 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.637596 | 56837.44 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.913772 | 76777.69 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.460653 | 69697.70 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.716337 | 1214542.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.184845 | 773105.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.525536 | 565692.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.346732 | 668341.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.397498 | 674687.25 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.722069 | 230032.33 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.083537 | 63805.27 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.152108 | 64876.69 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.949768 | 61715.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 34.418832 | 4302354.00 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.227328 | 778416.00 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.816351 | 727043.88 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 5.698037 | 712254.62 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 17.074696 | 266792.12 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.550164 | 55471.31 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.190944 | 81108.50 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.088072 | 79501.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 19.924730 | 2490591.25 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.848355 | 356044.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.188504 | 398563.00 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.191730 | 398966.25 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.648650 | 166385.16 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.255826 | 50872.28 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.143303 | 49114.11 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.208727 | 50136.36 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 21.308213 | 2663526.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.959217 | 994902.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.488831 | 936103.88 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.536950 | 942118.75 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.224296 | 191004.62 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.313428 | 51772.31 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.238115 | 66220.55 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.307693 | 67307.70 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.211544 | 1776443.00 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.501698 | 562712.25 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.355876 | 669484.50 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.294646 | 661830.75 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.231175 | 19237.11 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.582217 | 9097.14 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.645766 | 10090.09 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.661254 | 10332.09 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.712574 | 11133.97 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.822482 | 227810.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.239692 | 154961.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.195097 | 149387.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.220145 | 152518.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 1.225792 | 153224.00 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.540263 | 39691.61 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.640591 | 10009.23 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.780657 | 12197.77 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.106165 | 17283.83 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.693267 | 42082.30 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.335472 | 166934.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.417912 | 52239.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.430860 | 53857.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.664019 | 83002.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.643480 | 80435.00 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 0.704214 | 11003.34 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.382190 | 5971.72 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.584004 | 9125.06 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.621005 | 9703.20 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.671927 | 10498.86 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.508699 | 188587.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.726403 | 215800.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.277405 | 159675.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.279085 | 159885.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 1.303411 | 162926.38 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 0.739617 | 11556.52 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.550108 | 8595.44 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.751665 | 11744.77 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.061930 | 16592.66 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.565796 | 40090.56 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.870318 | 108789.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.768765 | 96095.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.616938 | 77117.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.926030 | 115753.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.835278 | 104409.75 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.016813 | 125262.70 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.678033 | 57469.27 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.420787 | 22199.80 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.345845 | 21028.83 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.366676 | 21354.31 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.991288 | 1623911.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.315037 | 789379.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.374790 | 296848.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.370006 | 296250.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.396217 | 299527.12 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.415458 | 100241.53 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.182100 | 65345.31 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.036693 | 16198.33 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.979335 | 30927.11 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.094381 | 48349.70 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.777692 | 1222211.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.880272 | 610034.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.269761 | 158720.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.495004 | 186875.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.486407 | 185800.88 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.200047 | 96875.73 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.840849 | 91263.27 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.197514 | 18711.16 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.087833 | 16997.39 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.189207 | 18581.36 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.608521 | 1451065.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 19.079663 | 2384957.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.803859 | 475482.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.919726 | 489965.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.673301 | 459162.62 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.168157 | 96377.45 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 8.816202 | 137753.16 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.850508 | 28914.19 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.745428 | 27272.31 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.097957 | 48405.58 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.889732 | 1111216.50 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 16.892480 | 2111560.00 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.177825 | 272228.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.444788 | 305598.50 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.442389 | 305298.62 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.090759 | 110793.11 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.450472 | 53913.62 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.539197 | 24049.95 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.542930 | 24108.28 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.601158 | 25018.09 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.549610 | 1318701.25 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.044525 | 1005565.62 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.382102 | 422762.75 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.296212 | 412026.50 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.026058 | 378257.25 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.165751 | 96339.86 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.218626 | 50291.03 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.983387 | 15365.42 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.058787 | 16543.55 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.135304 | 17739.12 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.348894 | 793611.75 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.649458 | 456182.25 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.603989 | 200498.62 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.844198 | 230524.75 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.792392 | 224049.00 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.912573 | 139258.95 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.473736 | 54277.12 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.618309 | 25286.08 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.608934 | 25139.59 |
| silu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.638399 | 25599.98 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.632453 | 1329056.62 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.436637 | 1054579.62 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.610563 | 451320.38 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.450986 | 431373.25 |
| silu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.204511 | 400563.88 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.259701 | 82182.83 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.186894 | 49795.22 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.009721 | 15776.89 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.104427 | 17256.67 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.174016 | 18344.00 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.394017 | 799252.12 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.555233 | 444404.12 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.699779 | 212472.38 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.713576 | 214197.00 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.863184 | 232898.00 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.811099 | 215798.42 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.705885 | 73529.45 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.807070 | 43860.47 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.808547 | 43883.55 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.758484 | 43101.31 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 22.049306 | 2756163.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.482738 | 810342.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.162467 | 645308.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.916616 | 614577.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 5.077740 | 634717.50 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.315337 | 223677.14 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.548720 | 39823.75 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.150052 | 49219.56 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.193410 | 81147.03 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.395373 | 84302.70 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.336745 | 1917093.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.714950 | 339368.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.392993 | 299124.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.659946 | 332493.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.654940 | 331867.50 |
| softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.987228 | 156050.44 |
| softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.728991 | 89515.48 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.844822 | 44450.34 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.748257 | 42941.52 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.819521 | 44055.02 |
| softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.299646 | 1912455.75 |
| softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.831165 | 1603895.62 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.588392 | 823549.00 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.457479 | 807184.88 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 6.333470 | 791683.75 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.646597 | 150728.08 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.141283 | 80332.55 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.589598 | 40462.47 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.987817 | 46684.64 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.662267 | 57222.92 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.211672 | 1276459.00 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.144117 | 518014.62 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.701436 | 462679.50 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.336671 | 542083.88 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.230682 | 528835.25 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.000249 | 203128.89 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.810814 | 122043.97 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.881511 | 76273.61 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.909829 | 76716.08 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.983778 | 77871.53 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 22.041489 | 2755186.12 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 17.037661 | 2129707.62 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.142658 | 1267832.25 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.435752 | 1304469.00 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.830419 | 1228802.38 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.062320 | 188473.75 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.543308 | 86614.19 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.381493 | 37210.83 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.490468 | 38913.56 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.540689 | 39698.27 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.846817 | 1480852.12 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.772436 | 846554.50 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.449239 | 556154.88 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.674632 | 584329.00 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.575200 | 571900.00 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.430606 | 116103.22 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 16.677840 | 260591.25 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 39.879064 | 623110.38 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 41.892290 | 654567.03 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 41.870801 | 654231.27 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.125043 | 1390630.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 50.325704 | 6290713.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 79.511784 | 9938973.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 101.689855 | 12711231.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 89.166184 | 11145773.00 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.469450 | 101085.16 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 12.086930 | 188858.28 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 25.698387 | 401537.30 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 35.346571 | 552290.17 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 34.775024 | 543359.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.461178 | 807647.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 19.373465 | 2421683.12 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 43.022983 | 5377872.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 53.527502 | 6690937.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 47.664780 | 5958097.50 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.576387 | 134006.05 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 20.077087 | 313704.48 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 40.407074 | 631360.53 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 41.455340 | 647739.69 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 41.360041 | 646250.64 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.503163 | 1687895.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 38.493298 | 4811662.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 81.240909 | 10155113.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 93.993944 | 11749243.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 89.805935 | 11225741.88 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.482612 | 116915.81 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 14.090751 | 220167.98 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 27.492845 | 429575.70 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 36.665134 | 572892.72 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 36.268639 | 566697.48 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.181402 | 897675.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 19.178221 | 2397277.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 44.862880 | 5607860.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 53.008419 | 6626052.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 49.250367 | 6156295.88 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 5.811768 | 363235.50 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 5.040558 | 315034.88 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 101.578020 | 6348626.25 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 87.688039 | 5480502.44 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 5.778569 | 361160.56 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 7.038375 | 439898.44 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 54.252754 | 3390797.12 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 68.454505 | 4278406.56 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.013535 | 845.94 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001620 | 101.25 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.013733 | 858.31 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001729 | 108.06 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000124 | 7.75 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.012633 | 789.56 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.006472 | 404.50 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000877 | 54.81 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.012508 | 781.75 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.005900 | 368.75 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000140 | 8.75 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.013478 | 842.38 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.005816 | 363.50 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000555 | 34.69 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.013694 | 855.88 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.005201 | 325.06 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000076 | 4.75 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.012217 | 763.56 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003470 | 216.88 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000240 | 15.00 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.012024 | 751.50 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003263 | 203.94 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `julia-base` is 10.4x faster than the slowest successful cell (`tenferro-trace`, 26.500 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `tenferro-direct` is 15.3x faster than the slowest successful cell (`tenferro-trace`, 26.500 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 11.5x faster than the slowest successful cell (`julia-base`, 44.369 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 11.2x faster than the slowest successful cell (`julia-base`, 44.369 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 11.6x faster than the slowest successful cell (`julia-base`, 31.536 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 11.3x faster than the slowest successful cell (`julia-base`, 31.536 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`julia-base`, 6.058 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `pytorch-cpu` is 10.7x faster than the slowest successful cell (`julia-base`, 6.407 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`julia-base`, 6.407 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`julia-base`, 6.407 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 6195.4x faster than the slowest successful cell (`julia-base`, 5.817 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 7771.5x faster than the slowest successful cell (`julia-base`, 7.189 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 19.9x faster than the slowest successful cell (`jax-cpu`, 0.049 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-trace` is 11.9x faster than the slowest successful cell (`jax-cpu`, 0.049 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x32x32`): `tenferro-direct` is 12.3x faster than the slowest successful cell (`jax-cpu`, 0.033 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x4x4`): `tenferro-direct` is 15.4x faster than the slowest successful cell (`jax-cpu`, 0.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x4x4`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`jax-cpu`, 0.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x128x128`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`jax-cpu`, 1.995 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x128x128`): `tenferro-direct` is 13.1x faster than the slowest successful cell (`jax-cpu`, 10.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x128x128`): `tenferro-trace` is 12.6x faster than the slowest successful cell (`jax-cpu`, 10.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `pytorch-cpu` is 13.7x faster than the slowest successful cell (`jax-cpu`, 41.261 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 14.0x faster than the slowest successful cell (`jax-cpu`, 8.324 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 13.2x faster than the slowest successful cell (`jax-cpu`, 8.324 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `pytorch-cpu` is 13.8x faster than the slowest successful cell (`jax-cpu`, 111.386 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 91112.9x faster than the slowest successful cell (`julia-base`, 84.644 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 95602.7x faster than the slowest successful cell (`julia-base`, 88.528 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 153730.4x faster than the slowest successful cell (`julia-base`, 150.041 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 165326.2x faster than the slowest successful cell (`julia-base`, 156.895 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 234598.6x faster than the slowest successful cell (`julia-base`, 193.778 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 223924.1x faster than the slowest successful cell (`julia-base`, 195.262 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 98.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 14.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 93.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 24.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 152.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 50.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 17858.4 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 178.6x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 18128.7 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 45.3x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 288951.0 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2889.5x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 289887.1 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 724.7x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 275036.3 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2750.4x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 282861.4 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 707.2x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 162491.2 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1624.9x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 153919.4 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 384.8x faster than the bound.
