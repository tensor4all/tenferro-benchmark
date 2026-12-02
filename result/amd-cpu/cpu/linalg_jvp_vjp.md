# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `729ddec36c8e80061c0eef1d83e03ce1d6040985`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261202_175314/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261202_175314/run.yaml`
- Timestamp: `2026-12-02T17:53:14.977015+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261202_175314`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `Intel(R) Xeon(R) 6973P-C`
- Vendor: `GenuineIntel`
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

### Thread Environment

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

### Tenferro CPU BLAS Backend

- tenferro-rs features: `native`

### Python Backend Providers

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/workspaces/tenferro-benchmark/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/amd-cpu/cpu/einsum/20261202_175314/cpu_ops_t1_20261202_175314.csv`

### Linalg JVP/VJP Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

tenferro-rs measures both arms: eager `EagerRuntime::jvp` / `vjp`, and trace-mode
`AdContext`. PyTorch uses `torch.func.jvp` / `vjp`; JAX uses `jax.jvp` / `jax.vjp`.

Both tenferro arms return the same requested outputs -- the primal and the
declared derivative -- with fixtures and wrapping outside the clock. They are
not the same execution: the eager sample runs the forward pass in a borrowed
session and then the derivative call, which carries the eager API's own AD
preparation on every call (its VJP reuses a prepared derivative when the cache
holds one, its JVP re-prepares), because that API exposes no separate prepare
step. The trace arm compiles and prepares the program before sampling. So the
trace number is a prepared-program steady state and the eager number is the
per-call cost of the public API, not a like-for-like difference in one
operation.

| suite | benchmark | dtype | threads | shape | tenferro-rs eager per call, incl. AD prepare (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 11.761 ± 0.137 | 11.686 ± 0.525 | 5.402 ± 0.038 | 6.179 ± 0.055 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 60.065 ± 2.216 | 45.179 ± 1.375 | 29.435 ± 0.976 | 39.748 ± 2.429 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 6.558 ± 0.042 | 12.705 ± 0.208 | 4.257 ± 0.058 | 6.146 ± 0.068 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 35.974 ± 0.527 | 44.462 ± 1.266 | 23.680 ± 4.388 | 43.366 ± 3.304 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 6.136 ± 0.078 | 3.326 ± 0.061 | 4.333 ± 0.099 | 4.394 ± 0.107 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 42.868 ± 2.094 | 21.915 ± 0.953 | 34.853 ± 2.207 | 28.942 ± 0.307 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 5.743 ± 0.103 | 3.526 ± 0.212 | 2.601 ± 0.079 | 4.754 ± 0.188 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 40.054 ± 0.165 | 23.435 ± 0.657 | 20.408 ± 0.550 | 30.923 ± 0.583 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 8.829 ± 0.118 | 6.208 ± 0.918 | 3.940 ± 0.090 | 5.811 ± 0.102 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 70.354 ± 4.309 | 37.303 ± 1.048 | 24.193 ± 0.837 | 36.386 ± 0.568 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 7.209 ± 0.204 | 5.759 ± 0.157 | 3.774 ± 0.047 | 5.689 ± 0.124 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 58.404 ± 1.375 | 37.495 ± 1.071 | 22.947 ± 0.404 | 40.259 ± 0.924 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 1.035 ± 0.010 | 0.842 ± 0.010 | 0.777 ± 0.020 | 0.603 ± 0.020 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 4.740 ± 0.053 | 4.436 ± 0.102 | 3.075 ± 0.063 | 3.360 ± 0.139 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.591 ± 0.007 | 0.815 ± 0.045 | 0.950 ± 0.015 | 0.606 ± 0.058 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 2.716 ± 0.024 | 4.509 ± 0.034 | 4.948 ± 0.145 | 3.110 ± 0.089 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 23.711 ± 1.758 | 18.873 ± 0.392 | 10.161 ± 0.329 | 10.310 ± 0.171 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 142.945 ± 6.098 | 105.244 ± 0.801 | 60.569 ± 2.089 | 70.812 ± 2.229 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 11.767 ± 0.148 | 18.301 ± 0.061 | 8.075 ± 0.164 | 10.424 ± 0.118 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 71.813 ± 0.699 | 98.774 ± 3.987 | 43.759 ± 1.104 | 74.895 ± 1.252 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.077 ± 0.003 | 0.016 ± 0.000 | 0.085 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.082 ± 0.002 | 0.018 ± 0.000 | 0.091 ± 0.004 | 0.010 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.096 ± 0.000 | 0.026 ± 0.001 | 0.097 ± 0.004 | 0.019 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.033 ± 0.001 | 0.015 ± 0.001 | 0.079 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.035 ± 0.001 | 0.017 ± 0.000 | 0.085 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.044 ± 0.002 | 0.025 ± 0.000 | 0.090 ± 0.003 | 0.020 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.199 ± 0.003 | 0.019 ± 0.000 | 0.129 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.207 ± 0.006 | 0.020 ± 0.000 | 0.149 ± 0.020 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.234 ± 0.007 | 0.024 ± 0.000 | 0.133 ± 0.003 | 0.023 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.082 ± 0.003 | 0.018 ± 0.000 | 0.110 ± 0.002 | 0.009 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.080 ± 0.001 | 0.018 ± 0.000 | 0.135 ± 0.015 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.097 ± 0.001 | 0.023 ± 0.001 | 0.114 ± 0.002 | 0.023 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.223 ± 0.002 | 0.024 ± 0.001 | 0.102 ± 0.002 | 0.009 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.230 ± 0.004 | 0.026 ± 0.000 | 0.098 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.253 ± 0.006 | 0.032 ± 0.000 | 0.102 ± 0.006 | 0.023 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.073 ± 0.000 | 0.025 ± 0.000 | 0.105 ± 0.003 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.075 ± 0.002 | 0.025 ± 0.000 | 0.108 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.091 ± 0.001 | 0.029 ± 0.002 | 0.108 ± 0.002 | 0.019 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.067 ± 0.002 | 0.017 ± 0.000 | 0.208 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.077 ± 0.001 | 0.017 ± 0.000 | 0.231 ± 0.007 | 0.008 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.069 ± 0.004 | 0.018 ± 0.000 | 0.209 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.040 ± 0.000 | 0.018 ± 0.000 | 0.100 ± 0.001 | 0.009 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.042 ± 0.002 | 0.016 ± 0.000 | 0.104 ± 0.006 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.042 ± 0.001 | 0.020 ± 0.000 | 0.107 ± 0.001 | 0.011 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.064 ± 0.002 | 0.011 ± 0.000 | 0.125 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.071 ± 0.001 | 0.015 ± 0.000 | 0.132 ± 0.004 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.092 ± 0.002 | 0.027 ± 0.001 | 0.135 ± 0.002 | 0.021 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.032 ± 0.002 | 0.011 ± 0.000 | 0.094 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.035 ± 0.001 | 0.014 ± 0.000 | 0.091 ± 0.003 | 0.012 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.050 ± 0.004 | 0.030 ± 0.002 | 0.097 ± 0.002 | 0.023 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261202_182332/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261202_182332/run.yaml`
- Timestamp: `2026-12-02T18:23:32.129531+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261202_182332`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `Intel(R) Xeon(R) 6973P-C`
- Vendor: `GenuineIntel`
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

### Thread Environment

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

### Tenferro CPU BLAS Backend

- tenferro-rs features: `native`

### Python Backend Providers

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/workspaces/tenferro-benchmark/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/amd-cpu/cpu/einsum/20261202_182332/cpu_ops_t4_20261202_182332.csv`

### Linalg JVP/VJP Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

tenferro-rs measures both arms: eager `EagerRuntime::jvp` / `vjp`, and trace-mode
`AdContext`. PyTorch uses `torch.func.jvp` / `vjp`; JAX uses `jax.jvp` / `jax.vjp`.

Both tenferro arms return the same requested outputs -- the primal and the
declared derivative -- with fixtures and wrapping outside the clock. They are
not the same execution: the eager sample runs the forward pass in a borrowed
session and then the derivative call, which carries the eager API's own AD
preparation on every call (its VJP reuses a prepared derivative when the cache
holds one, its JVP re-prepares), because that API exposes no separate prepare
step. The trace arm compiles and prepares the program before sampling. So the
trace number is a prepared-program steady state and the eager number is the
per-call cost of the public API, not a like-for-like difference in one
operation.

| suite | benchmark | dtype | threads | shape | tenferro-rs eager per call, incl. AD prepare (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 13.780 ± 0.285 | 9.444 ± 0.196 | 7.453 ± 3.152 | 7.612 ± 0.486 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 44.166 ± 1.174 | 33.181 ± 0.986 | 22.427 ± 0.493 | 41.853 ± 2.235 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 7.414 ± 0.135 | 9.447 ± 0.209 | 3.819 ± 0.062 | 8.125 ± 0.391 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 23.394 ± 0.684 | 33.685 ± 0.699 | 16.114 ± 0.088 | 41.498 ± 2.564 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 5.148 ± 0.480 | 2.777 ± 0.056 | 3.172 ± 0.161 | 5.489 ± 1.023 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 26.396 ± 0.536 | 14.451 ± 0.434 | 21.739 ± 0.577 | 24.975 ± 6.641 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 4.257 ± 0.032 | 2.994 ± 0.085 | 2.356 ± 0.059 | 5.049 ± 0.648 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 24.703 ± 0.317 | 15.421 ± 0.559 | 12.064 ± 0.262 | 31.625 ± 2.465 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 6.781 ± 0.211 | 4.274 ± 0.079 | 2.835 ± 0.052 | 7.984 ± 1.040 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 39.797 ± 1.445 | 22.809 ± 0.360 | 14.721 ± 0.291 | 42.838 ± 4.188 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 5.471 ± 0.087 | 4.242 ± 0.142 | 2.753 ± 0.042 | 7.677 ± 0.714 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 32.515 ± 0.422 | 22.009 ± 0.406 | 13.758 ± 0.287 | 39.470 ± 7.468 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.162 ± 0.038 | 0.946 ± 0.022 | 1.462 ± 0.094 | 0.751 ± 0.129 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 4.416 ± 0.050 | 3.870 ± 0.157 | 2.071 ± 0.133 | 3.203 ± 0.057 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.676 ± 0.012 | 0.958 ± 0.037 | 0.867 ± 0.741 | 0.802 ± 0.014 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 2.358 ± 0.008 | 3.726 ± 0.087 | 3.029 ± 0.216 | 3.137 ± 0.089 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 22.661 ± 0.419 | 17.074 ± 0.440 | 14.076 ± 4.043 | 13.341 ± 1.859 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 93.885 ± 2.741 | 77.180 ± 2.206 | 46.945 ± 1.396 | 78.847 ± 7.665 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 12.422 ± 0.214 | 16.844 ± 0.632 | 13.959 ± 2.605 | 13.017 ± 0.771 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 47.816 ± 0.669 | 74.232 ± 1.826 | 37.152 ± 1.964 | 81.489 ± 4.765 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.085 ± 0.000 | 0.020 ± 0.000 | 0.090 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.088 ± 0.003 | 0.021 ± 0.000 | 0.090 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.098 ± 0.002 | 0.031 ± 0.001 | 0.093 ± 0.002 | 0.017 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.037 ± 0.002 | 0.019 ± 0.001 | 0.084 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.041 ± 0.002 | 0.020 ± 0.000 | 0.090 ± 0.009 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.046 ± 0.000 | 0.029 ± 0.001 | 0.086 ± 0.002 | 0.018 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.211 ± 0.004 | 0.025 ± 0.000 | 0.177 ± 0.006 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.217 ± 0.008 | 0.025 ± 0.001 | 0.216 ± 0.014 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.235 ± 0.004 | 0.027 ± 0.000 | 0.175 ± 0.004 | 0.017 ± 0.005 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.092 ± 0.002 | 0.024 ± 0.001 | 0.141 ± 0.002 | 0.009 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.093 ± 0.001 | 0.024 ± 0.000 | 0.155 ± 0.011 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.121 ± 0.002 | 0.025 ± 0.000 | 0.142 ± 0.002 | 0.015 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.241 ± 0.007 | 0.030 ± 0.000 | 0.131 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.245 ± 0.002 | 0.031 ± 0.001 | 0.128 ± 0.003 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.253 ± 0.006 | 0.039 ± 0.001 | 0.125 ± 0.002 | 0.018 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.092 ± 0.001 | 0.030 ± 0.001 | 0.134 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.090 ± 0.002 | 0.031 ± 0.000 | 0.129 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.098 ± 0.003 | 0.036 ± 0.000 | 0.134 ± 0.015 | 0.017 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.083 ± 0.003 | 0.022 ± 0.001 | 0.223 ± 0.005 | 0.008 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.070 ± 0.001 | 0.021 ± 0.001 | 0.233 ± 0.006 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.078 ± 0.003 | 0.020 ± 0.001 | 0.226 ± 0.015 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.048 ± 0.001 | 0.021 ± 0.000 | 0.111 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.044 ± 0.001 | 0.019 ± 0.001 | 0.108 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.047 ± 0.001 | 0.020 ± 0.001 | 0.105 ± 0.003 | 0.011 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.066 ± 0.003 | 0.014 ± 0.000 | 0.124 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.080 ± 0.002 | 0.017 ± 0.000 | 0.130 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.094 ± 0.004 | 0.029 ± 0.001 | 0.135 ± 0.006 | 0.021 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.036 ± 0.000 | 0.013 ± 0.000 | 0.097 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.040 ± 0.001 | 0.017 ± 0.000 | 0.095 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.050 ± 0.001 | 0.029 ± 0.001 | 0.097 ± 0.002 | 0.023 ± 0.002 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
