# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `1f535e1fbaf9c29d77b73435cefd6fab66887ddc`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261220_175322/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261220_175322/run.yaml`
- Timestamp: `2026-12-20T17:53:22.485619+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261220_175322`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `AMD EPYC 9V74 80-Core Processor`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261220_175322/cpu_ops_t1_20261220_175322.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 10.623 ± 0.205 | 7.534 ± 0.211 | 8.699 ± 0.043 | 7.062 ± 0.037 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 59.836 ± 0.250 | 43.642 ± 0.291 | 57.022 ± 0.476 | 44.383 ± 0.256 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 5.875 ± 0.138 | 7.509 ± 0.035 | 7.145 ± 0.046 | 7.011 ± 0.041 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 34.998 ± 0.488 | 43.301 ± 0.205 | 44.167 ± 0.247 | 44.042 ± 0.070 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 7.234 ± 0.031 | 3.905 ± 0.015 | 10.153 ± 0.099 | 4.103 ± 0.011 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 52.860 ± 0.372 | 27.265 ± 0.317 | 68.394 ± 0.786 | 27.150 ± 1.330 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 6.800 ± 0.064 | 3.982 ± 0.011 | 4.544 ± 0.054 | 3.983 ± 0.024 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 50.782 ± 0.464 | 28.649 ± 0.208 | 32.824 ± 0.774 | 26.616 ± 0.240 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 10.293 ± 0.019 | 6.352 ± 0.038 | 6.348 ± 0.046 | 5.566 ± 0.029 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 74.502 ± 0.536 | 43.640 ± 0.248 | 45.176 ± 0.654 | 39.607 ± 0.201 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 8.277 ± 0.037 | 6.291 ± 0.019 | 6.224 ± 0.114 | 5.575 ± 0.028 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 62.050 ± 0.932 | 42.982 ± 0.170 | 44.924 ± 0.483 | 40.804 ± 0.629 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.870 ± 0.007 | 0.787 ± 0.006 | 1.016 ± 0.016 | 0.574 ± 0.003 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 4.833 ± 0.009 | 4.728 ± 0.056 | 4.634 ± 0.103 | 3.489 ± 0.018 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.474 ± 0.011 | 0.795 ± 0.004 | 1.408 ± 0.035 | 0.595 ± 0.008 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 2.485 ± 0.024 | 4.700 ± 0.011 | 7.891 ± 0.066 | 3.614 ± 0.045 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 20.792 ± 0.192 | 15.651 ± 0.247 | 16.099 ± 0.134 | 12.356 ± 0.068 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 131.218 ± 5.703 | 96.622 ± 0.765 | 117.308 ± 0.326 | 88.132 ± 0.572 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 11.034 ± 0.065 | 15.630 ± 0.080 | 13.757 ± 0.323 | 12.353 ± 0.029 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 69.945 ± 0.254 | 95.831 ± 0.682 | 93.792 ± 1.655 | 92.622 ± 0.592 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.036 ± 0.001 | 0.018 ± 0.001 | 0.117 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.041 ± 0.000 | 0.020 ± 0.000 | 0.123 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.050 ± 0.001 | 0.026 ± 0.000 | 0.130 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.030 ± 0.000 | 0.016 ± 0.000 | 0.115 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.034 ± 0.000 | 0.018 ± 0.000 | 0.120 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.041 ± 0.001 | 0.024 ± 0.006 | 0.125 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.082 ± 0.000 | 0.021 ± 0.000 | 0.180 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.085 ± 0.001 | 0.022 ± 0.000 | 0.177 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.091 ± 0.000 | 0.024 ± 0.000 | 0.182 ± 0.007 | 0.013 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.070 ± 0.000 | 0.020 ± 0.000 | 0.171 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.072 ± 0.003 | 0.021 ± 0.000 | 0.170 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.079 ± 0.000 | 0.023 ± 0.000 | 0.170 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.085 ± 0.001 | 0.028 ± 0.000 | 0.135 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.089 ± 0.001 | 0.029 ± 0.000 | 0.136 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.098 ± 0.001 | 0.033 ± 0.000 | 0.140 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.081 ± 0.000 | 0.029 ± 0.000 | 0.158 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.083 ± 0.001 | 0.031 ± 0.000 | 0.164 ± 0.006 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.092 ± 0.000 | 0.034 ± 0.000 | 0.164 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.033 ± 0.000 | 0.014 ± 0.000 | 0.276 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.033 ± 0.000 | 0.014 ± 0.000 | 0.275 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.036 ± 0.001 | 0.015 ± 0.000 | 0.277 ± 0.007 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.031 ± 0.000 | 0.014 ± 0.004 | 0.153 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.031 ± 0.000 | 0.015 ± 0.000 | 0.152 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.034 ± 0.000 | 0.016 ± 0.000 | 0.153 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.029 ± 0.000 | 0.013 ± 0.000 | 0.177 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.035 ± 0.001 | 0.016 ± 0.000 | 0.183 ± 0.003 | 0.011 ± 0.003 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.048 ± 0.001 | 0.025 ± 0.001 | 0.194 ± 0.001 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.024 ± 0.000 | 0.012 ± 0.000 | 0.132 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.027 ± 0.000 | 0.015 ± 0.000 | 0.140 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.034 ± 0.001 | 0.024 ± 0.000 | 0.150 ± 0.003 | 0.016 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261220_182855/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261220_182855/run.yaml`
- Timestamp: `2026-12-20T18:28:55.778867+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261220_182855`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `AMD EPYC 9V74 80-Core Processor`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261220_182855/cpu_ops_t4_20261220_182855.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 11.725 ± 0.052 | 8.978 ± 0.033 | 6.051 ± 6.069 | 8.197 ± 1.214 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 30.413 ± 0.173 | 25.636 ± 0.090 | 34.825 ± 0.652 | 45.049 ± 2.034 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 6.339 ± 0.160 | 8.720 ± 0.025 | 5.008 ± 0.096 | 8.743 ± 0.565 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 18.002 ± 0.230 | 25.545 ± 0.241 | 24.997 ± 0.899 | 45.068 ± 4.574 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 4.985 ± 0.009 | 3.104 ± 0.003 | 7.764 ± 0.244 | 5.048 ± 1.404 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 30.290 ± 0.173 | 16.972 ± 0.018 | 39.762 ± 0.527 | 28.510 ± 2.036 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 4.449 ± 0.033 | 3.148 ± 0.009 | 3.038 ± 0.038 | 5.429 ± 0.429 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 27.728 ± 0.185 | 17.543 ± 0.168 | 20.525 ± 0.273 | 26.943 ± 2.980 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 6.756 ± 0.028 | 4.518 ± 0.023 | 4.069 ± 0.066 | 7.993 ± 1.979 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 41.445 ± 1.046 | 26.019 ± 1.089 | 28.561 ± 0.474 | 45.344 ± 5.256 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 5.333 ± 0.013 | 4.518 ± 0.032 | 4.510 ± 0.087 | 9.983 ± 3.962 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 33.672 ± 0.113 | 25.726 ± 0.320 | 27.431 ± 4.566 | 46.215 ± 8.005 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.109 ± 0.008 | 0.777 ± 0.007 | 1.495 ± 0.037 | 0.694 ± 0.058 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 3.528 ± 0.177 | 3.351 ± 0.027 | 2.495 ± 0.032 | 3.024 ± 0.324 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.481 ± 0.004 | 0.778 ± 0.002 | 1.001 ± 0.715 | 0.800 ± 0.026 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 1.777 ± 0.037 | 3.306 ± 0.415 | 4.013 ± 0.058 | 3.114 ± 0.029 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 21.662 ± 0.069 | 16.642 ± 0.031 | 13.976 ± 0.139 | 14.681 ± 1.617 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 83.263 ± 0.842 | 64.105 ± 0.156 | 81.740 ± 2.022 | 85.816 ± 5.993 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 11.897 ± 0.034 | 16.739 ± 0.043 | 12.821 ± 0.083 | 13.845 ± 0.679 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 44.437 ± 0.444 | 64.648 ± 1.359 | 70.743 ± 0.757 | 82.454 ± 2.908 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.041 ± 0.000 | 0.020 ± 0.000 | 0.118 ± 0.003 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.047 ± 0.001 | 0.038 ± 0.001 | 0.123 ± 0.003 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.056 ± 0.001 | 0.028 ± 0.000 | 0.130 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.034 ± 0.000 | 0.018 ± 0.000 | 0.116 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.038 ± 0.000 | 0.023 ± 0.000 | 0.122 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.044 ± 0.000 | 0.026 ± 0.000 | 0.125 ± 0.002 | 0.013 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.096 ± 0.000 | 0.026 ± 0.000 | 0.248 ± 0.008 | 0.009 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.099 ± 0.001 | 0.027 ± 0.000 | 0.242 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.104 ± 0.001 | 0.029 ± 0.000 | 0.248 ± 0.005 | 0.016 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.084 ± 0.001 | 0.025 ± 0.000 | 0.213 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.085 ± 0.001 | 0.025 ± 0.000 | 0.215 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.091 ± 0.000 | 0.028 ± 0.000 | 0.217 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.099 ± 0.000 | 0.033 ± 0.000 | 0.180 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.104 ± 0.000 | 0.037 ± 0.000 | 0.177 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.112 ± 0.001 | 0.037 ± 0.000 | 0.182 ± 0.004 | 0.016 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.092 ± 0.001 | 0.034 ± 0.000 | 0.203 ± 0.007 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.096 ± 0.001 | 0.060 ± 0.008 | 0.199 ± 0.005 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.102 ± 0.002 | 0.038 ± 0.000 | 0.200 ± 0.005 | 0.014 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.036 ± 0.000 | 0.017 ± 0.000 | 0.277 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.037 ± 0.000 | 0.017 ± 0.000 | 0.278 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.039 ± 0.000 | 0.018 ± 0.000 | 0.279 ± 0.003 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.034 ± 0.000 | 0.018 ± 0.000 | 0.152 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.035 ± 0.000 | 0.019 ± 0.001 | 0.153 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.037 ± 0.001 | 0.019 ± 0.000 | 0.153 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.035 ± 0.000 | 0.016 ± 0.000 | 0.180 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.039 ± 0.000 | 0.019 ± 0.000 | 0.195 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.052 ± 0.001 | 0.028 ± 0.000 | 0.197 ± 0.005 | 0.018 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.028 ± 0.001 | 0.015 ± 0.000 | 0.136 ± 0.006 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.031 ± 0.000 | 0.018 ± 0.000 | 0.141 ± 0.005 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.038 ± 0.000 | 0.027 ± 0.000 | 0.149 ± 0.001 | 0.019 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
