# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `5111742804401c349312bcda4803c814560ea14e`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261226_175248/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261226_175248/run.yaml`
- Timestamp: `2026-12-26T17:52:48.699092+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261226_175248`.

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261226_175248/cpu_ops_t1_20261226_175248.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 10.632 ± 0.198 | 7.720 ± 0.152 | 8.690 ± 0.175 | 7.032 ± 0.033 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 60.489 ± 0.751 | 43.958 ± 0.874 | 57.223 ± 1.015 | 44.605 ± 0.157 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 5.923 ± 0.188 | 7.612 ± 0.042 | 7.395 ± 0.074 | 7.033 ± 0.060 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 35.290 ± 0.564 | 43.544 ± 0.105 | 45.425 ± 0.648 | 44.296 ± 0.089 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 7.429 ± 0.096 | 3.937 ± 0.018 | 10.455 ± 0.273 | 4.112 ± 0.029 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 53.146 ± 0.200 | 27.391 ± 0.748 | 70.235 ± 1.132 | 26.978 ± 0.336 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 6.804 ± 0.024 | 3.995 ± 0.014 | 4.731 ± 0.072 | 3.987 ± 0.018 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 50.806 ± 0.241 | 28.784 ± 0.330 | 37.454 ± 0.469 | 27.109 ± 0.120 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 10.335 ± 0.048 | 6.382 ± 0.036 | 6.458 ± 0.105 | 5.610 ± 0.029 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 75.439 ± 0.130 | 43.689 ± 0.452 | 45.786 ± 0.468 | 37.014 ± 0.419 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 8.300 ± 0.021 | 6.325 ± 0.006 | 6.250 ± 0.209 | 5.611 ± 0.022 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 62.805 ± 0.776 | 43.121 ± 0.449 | 45.099 ± 0.040 | 40.757 ± 0.392 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.971 ± 0.004 | 0.808 ± 0.002 | 1.037 ± 0.028 | 0.573 ± 0.058 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 4.901 ± 0.061 | 4.816 ± 0.025 | 5.015 ± 0.067 | 3.521 ± 0.029 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.535 ± 0.004 | 0.811 ± 0.003 | 1.419 ± 0.030 | 0.583 ± 0.005 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 2.495 ± 0.010 | 4.744 ± 0.018 | 8.060 ± 0.175 | 3.590 ± 0.020 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 20.867 ± 0.082 | 15.525 ± 0.065 | 15.692 ± 0.108 | 12.315 ± 0.055 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 129.602 ± 0.149 | 95.225 ± 0.120 | 119.830 ± 0.771 | 87.580 ± 0.107 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 11.028 ± 0.031 | 15.577 ± 0.060 | 13.616 ± 0.106 | 12.213 ± 0.035 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 69.427 ± 0.089 | 94.895 ± 0.094 | 96.171 ± 0.698 | 91.918 ± 0.153 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.036 ± 0.000 | 0.017 ± 0.000 | 0.118 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.042 ± 0.001 | 0.020 ± 0.000 | 0.126 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.051 ± 0.001 | 0.025 ± 0.000 | 0.131 ± 0.001 | 0.012 ± 0.003 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.031 ± 0.000 | 0.016 ± 0.000 | 0.113 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.035 ± 0.000 | 0.018 ± 0.000 | 0.121 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.041 ± 0.000 | 0.024 ± 0.000 | 0.124 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.083 ± 0.001 | 0.021 ± 0.000 | 0.183 ± 0.003 | 0.009 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.086 ± 0.004 | 0.022 ± 0.000 | 0.182 ± 0.005 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.092 ± 0.000 | 0.024 ± 0.000 | 0.185 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.071 ± 0.001 | 0.020 ± 0.000 | 0.171 ± 0.006 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.073 ± 0.001 | 0.020 ± 0.000 | 0.173 ± 0.005 | 0.010 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.078 ± 0.000 | 0.023 ± 0.000 | 0.173 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.087 ± 0.000 | 0.028 ± 0.000 | 0.139 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.091 ± 0.000 | 0.030 ± 0.000 | 0.140 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.098 ± 0.001 | 0.033 ± 0.001 | 0.143 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.082 ± 0.001 | 0.030 ± 0.000 | 0.159 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.085 ± 0.001 | 0.031 ± 0.000 | 0.161 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.091 ± 0.000 | 0.035 ± 0.000 | 0.162 ± 0.003 | 0.012 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.034 ± 0.000 | 0.014 ± 0.000 | 0.276 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.034 ± 0.001 | 0.014 ± 0.000 | 0.278 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.036 ± 0.001 | 0.015 ± 0.000 | 0.276 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.031 ± 0.000 | 0.014 ± 0.000 | 0.152 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.031 ± 0.000 | 0.014 ± 0.000 | 0.152 ± 0.003 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.033 ± 0.000 | 0.016 ± 0.000 | 0.152 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.031 ± 0.000 | 0.013 ± 0.000 | 0.179 ± 0.005 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.037 ± 0.001 | 0.016 ± 0.000 | 0.187 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.050 ± 0.001 | 0.025 ± 0.000 | 0.198 ± 0.003 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.025 ± 0.000 | 0.012 ± 0.000 | 0.134 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.029 ± 0.000 | 0.015 ± 0.000 | 0.140 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.036 ± 0.000 | 0.024 ± 0.000 | 0.150 ± 0.003 | 0.016 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261226_183015/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261226_183015/run.yaml`
- Timestamp: `2026-12-26T18:30:15.059464+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261226_183015`.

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261226_183015/cpu_ops_t4_20261226_183015.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 11.755 ± 0.180 | 8.843 ± 0.139 | 8.922 ± 4.270 | 8.984 ± 0.077 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 30.983 ± 0.208 | 25.998 ± 0.184 | 35.884 ± 1.133 | 42.050 ± 7.187 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 6.472 ± 0.167 | 8.888 ± 0.019 | 5.156 ± 0.152 | 9.040 ± 0.353 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 18.245 ± 0.064 | 25.928 ± 0.321 | 26.717 ± 6.666 | 43.977 ± 4.004 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 5.042 ± 0.004 | 3.074 ± 0.008 | 7.942 ± 0.282 | 4.887 ± 1.086 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 30.142 ± 0.073 | 16.842 ± 0.174 | 40.364 ± 3.562 | 25.702 ± 6.974 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 4.484 ± 0.022 | 3.099 ± 0.011 | 3.157 ± 0.034 | 5.283 ± 1.204 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 27.820 ± 0.099 | 17.481 ± 0.157 | 21.476 ± 0.182 | 24.773 ± 7.905 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 6.777 ± 0.013 | 4.406 ± 0.020 | 4.091 ± 0.135 | 6.830 ± 1.776 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 41.540 ± 1.155 | 25.565 ± 0.099 | 28.924 ± 0.371 | 39.066 ± 6.382 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 5.329 ± 0.024 | 4.409 ± 0.100 | 4.661 ± 0.173 | 8.876 ± 1.356 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 33.299 ± 0.164 | 25.697 ± 0.144 | 27.751 ± 0.222 | 44.703 ± 9.955 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.137 ± 0.014 | 0.782 ± 0.005 | 1.533 ± 1.611 | 0.730 ± 0.129 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 3.553 ± 0.042 | 3.320 ± 0.006 | 2.519 ± 0.062 | 2.983 ± 0.047 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.473 ± 0.003 | 0.766 ± 0.017 | 1.040 ± 0.031 | 0.788 ± 0.047 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 1.785 ± 0.025 | 3.288 ± 0.063 | 4.022 ± 0.056 | 3.156 ± 0.052 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 21.677 ± 0.064 | 17.376 ± 0.090 | 14.248 ± 0.107 | 12.454 ± 1.060 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 82.024 ± 0.195 | 63.612 ± 0.158 | 81.477 ± 0.677 | 81.994 ± 5.002 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 11.851 ± 0.046 | 17.036 ± 0.502 | 12.989 ± 0.260 | 14.989 ± 2.994 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 43.710 ± 0.075 | 63.564 ± 1.534 | 72.450 ± 0.752 | 87.152 ± 4.395 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.041 ± 0.000 | 0.020 ± 0.000 | 0.117 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.046 ± 0.004 | 0.023 ± 0.000 | 0.123 ± 0.003 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.055 ± 0.000 | 0.028 ± 0.000 | 0.129 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.035 ± 0.000 | 0.019 ± 0.000 | 0.114 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.038 ± 0.000 | 0.021 ± 0.000 | 0.120 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.044 ± 0.001 | 0.026 ± 0.000 | 0.124 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.097 ± 0.001 | 0.026 ± 0.000 | 0.245 ± 0.005 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.098 ± 0.001 | 0.027 ± 0.000 | 0.242 ± 0.005 | 0.010 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.104 ± 0.000 | 0.029 ± 0.000 | 0.247 ± 0.002 | 0.016 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.083 ± 0.001 | 0.025 ± 0.000 | 0.207 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.084 ± 0.001 | 0.025 ± 0.000 | 0.208 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.089 ± 0.000 | 0.028 ± 0.000 | 0.209 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.100 ± 0.000 | 0.034 ± 0.000 | 0.177 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.104 ± 0.000 | 0.035 ± 0.000 | 0.175 ± 0.003 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.112 ± 0.001 | 0.038 ± 0.000 | 0.179 ± 0.004 | 0.016 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.092 ± 0.001 | 0.034 ± 0.000 | 0.194 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.095 ± 0.001 | 0.036 ± 0.000 | 0.200 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.102 ± 0.001 | 0.039 ± 0.000 | 0.199 ± 0.110 | 0.014 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.036 ± 0.000 | 0.017 ± 0.000 | 0.273 ± 0.005 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.038 ± 0.000 | 0.017 ± 0.000 | 0.276 ± 0.007 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.039 ± 0.001 | 0.018 ± 0.000 | 0.274 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.034 ± 0.000 | 0.018 ± 0.000 | 0.151 ± 0.015 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.035 ± 0.001 | 0.018 ± 0.000 | 0.151 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.036 ± 0.001 | 0.019 ± 0.000 | 0.151 ± 0.000 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.033 ± 0.000 | 0.016 ± 0.000 | 0.179 ± 0.007 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.039 ± 0.000 | 0.019 ± 0.000 | 0.184 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.051 ± 0.000 | 0.028 ± 0.000 | 0.198 ± 0.015 | 0.017 ± 0.002 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.028 ± 0.000 | 0.015 ± 0.000 | 0.134 ± 0.005 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.031 ± 0.000 | 0.019 ± 0.000 | 0.138 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.037 ± 0.000 | 0.027 ± 0.000 | 0.147 ± 0.000 | 0.019 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
