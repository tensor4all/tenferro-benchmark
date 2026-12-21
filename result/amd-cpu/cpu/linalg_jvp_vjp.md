# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `b62bce6cd566bb446e35f6fb3158c8216f58cb3e`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261221_175255/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261221_175255/run.yaml`
- Timestamp: `2026-12-21T17:52:55.128914+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261221_175255`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261221_175255/cpu_ops_t1_20261221_175255.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 9.084 ± 0.173 | 6.940 ± 0.198 | 9.436 ± 0.200 | 7.392 ± 0.145 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 43.496 ± 0.274 | 33.752 ± 0.067 | 63.246 ± 1.899 | 44.032 ± 0.274 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 4.969 ± 0.045 | 6.822 ± 0.363 | 8.069 ± 0.249 | 7.425 ± 0.110 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 26.164 ± 0.125 | 32.787 ± 0.682 | 47.579 ± 1.007 | 43.546 ± 0.984 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 5.633 ± 0.202 | 2.902 ± 0.036 | 12.081 ± 0.158 | 4.222 ± 0.138 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 36.471 ± 0.839 | 19.661 ± 0.552 | 82.085 ± 1.753 | 26.894 ± 0.424 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 5.128 ± 0.173 | 3.022 ± 0.054 | 5.144 ± 0.052 | 4.240 ± 0.092 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 34.877 ± 0.736 | 22.298 ± 0.245 | 44.648 ± 0.699 | 27.493 ± 0.373 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 7.554 ± 0.113 | 4.869 ± 0.027 | 7.505 ± 0.299 | 5.549 ± 0.067 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 54.915 ± 1.890 | 30.970 ± 0.544 | 51.694 ± 0.729 | 35.989 ± 0.502 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 6.045 ± 0.047 | 4.835 ± 0.123 | 7.356 ± 0.198 | 5.461 ± 0.146 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 44.933 ± 2.861 | 31.442 ± 0.497 | 51.588 ± 0.538 | 40.132 ± 0.516 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.672 ± 0.011 | 0.622 ± 0.006 | 0.948 ± 0.019 | 0.541 ± 0.006 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 3.410 ± 0.033 | 3.576 ± 0.037 | 5.026 ± 0.187 | 3.360 ± 0.024 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.358 ± 0.004 | 0.611 ± 0.002 | 1.335 ± 0.050 | 0.563 ± 0.012 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 1.790 ± 0.068 | 3.501 ± 0.021 | 8.584 ± 0.089 | 3.446 ± 0.035 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 19.368 ± 0.160 | 14.630 ± 0.189 | 19.933 ± 0.251 | 12.775 ± 0.181 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 112.316 ± 1.577 | 84.912 ± 0.997 | 127.663 ± 1.876 | 89.933 ± 0.770 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 10.122 ± 0.106 | 14.895 ± 0.202 | 14.959 ± 0.354 | 12.569 ± 0.272 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 59.401 ± 0.400 | 83.820 ± 1.738 | 97.536 ± 2.258 | 94.818 ± 3.019 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.027 ± 0.001 | 0.017 ± 0.000 | 0.086 ± 0.003 | 0.008 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.034 ± 0.003 | 0.019 ± 0.000 | 0.085 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.040 ± 0.001 | 0.026 ± 0.000 | 0.092 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.024 ± 0.002 | 0.015 ± 0.000 | 0.073 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.027 ± 0.001 | 0.017 ± 0.000 | 0.071 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.032 ± 0.000 | 0.024 ± 0.000 | 0.075 ± 0.003 | 0.014 ± 0.003 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.066 ± 0.001 | 0.020 ± 0.000 | 0.148 ± 0.006 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.070 ± 0.001 | 0.021 ± 0.000 | 0.137 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.073 ± 0.001 | 0.023 ± 0.000 | 0.137 ± 0.004 | 0.017 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.057 ± 0.003 | 0.019 ± 0.000 | 0.111 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.058 ± 0.003 | 0.019 ± 0.000 | 0.106 ± 0.003 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.063 ± 0.002 | 0.023 ± 0.000 | 0.110 ± 0.005 | 0.016 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.060 ± 0.001 | 0.027 ± 0.000 | 0.101 ± 0.010 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.065 ± 0.000 | 0.028 ± 0.000 | 0.095 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.070 ± 0.002 | 0.030 ± 0.000 | 0.100 ± 0.006 | 0.015 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.055 ± 0.001 | 0.027 ± 0.000 | 0.104 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.059 ± 0.001 | 0.029 ± 0.000 | 0.100 ± 0.005 | 0.010 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.063 ± 0.000 | 0.032 ± 0.000 | 0.101 ± 0.002 | 0.012 ± 0.002 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.028 ± 0.002 | 0.013 ± 0.000 | 0.225 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.030 ± 0.000 | 0.013 ± 0.000 | 0.216 ± 0.006 | 0.010 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.032 ± 0.001 | 0.015 ± 0.000 | 0.222 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.024 ± 0.000 | 0.014 ± 0.000 | 0.097 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.027 ± 0.002 | 0.014 ± 0.000 | 0.093 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.029 ± 0.001 | 0.015 ± 0.000 | 0.096 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.026 ± 0.002 | 0.013 ± 0.000 | 0.130 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.032 ± 0.001 | 0.016 ± 0.000 | 0.130 ± 0.002 | 0.012 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.046 ± 0.001 | 0.026 ± 0.000 | 0.146 ± 0.004 | 0.017 ± 0.002 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.022 ± 0.001 | 0.012 ± 0.000 | 0.084 ± 0.009 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.026 ± 0.001 | 0.015 ± 0.000 | 0.082 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.033 ± 0.000 | 0.025 ± 0.000 | 0.094 ± 0.003 | 0.017 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261221_182951/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261221_182951/run.yaml`
- Timestamp: `2026-12-21T18:29:51.667931+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261221_182951`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261221_182951/cpu_ops_t4_20261221_182951.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 8.417 ± 0.239 | 6.522 ± 0.100 | 5.381 ± 0.261 | 7.002 ± 0.294 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 20.478 ± 0.535 | 18.475 ± 0.755 | 33.567 ± 2.590 | 34.480 ± 4.675 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 4.609 ± 0.074 | 6.527 ± 0.075 | 4.520 ± 0.128 | 7.298 ± 1.367 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 11.892 ± 0.175 | 18.960 ± 0.223 | 23.105 ± 0.611 | 31.971 ± 6.472 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 3.315 ± 0.070 | 1.993 ± 0.030 | 6.541 ± 0.189 | 3.038 ± 0.865 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 18.537 ± 0.243 | 10.648 ± 0.135 | 41.942 ± 0.649 | 18.291 ± 6.587 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 2.848 ± 0.008 | 2.082 ± 0.042 | 2.637 ± 0.039 | 3.706 ± 2.426 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 16.975 ± 0.694 | 11.172 ± 0.142 | 20.583 ± 1.377 | 24.955 ± 2.205 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 4.680 ± 0.092 | 3.078 ± 0.028 | 3.909 ± 0.053 | 6.991 ± 1.004 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 27.326 ± 0.575 | 17.058 ± 0.087 | 27.897 ± 2.210 | 36.740 ± 4.664 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 3.447 ± 0.026 | 3.060 ± 0.042 | 3.935 ± 0.098 | 6.440 ± 1.576 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 21.656 ± 0.085 | 17.057 ± 0.443 | 28.282 ± 0.531 | 35.263 ± 2.298 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 0.573 ± 0.005 | 0.523 ± 0.004 | 0.675 ± 0.008 | 0.608 ± 0.338 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 2.259 ± 0.045 | 2.155 ± 0.011 | 2.267 ± 0.161 | 2.352 ± 0.094 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.325 ± 0.014 | 0.523 ± 0.010 | 0.822 ± 0.018 | 0.610 ± 0.024 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 1.149 ± 0.020 | 2.168 ± 0.026 | 3.636 ± 0.414 | 2.362 ± 0.118 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 16.883 ± 0.245 | 12.599 ± 0.093 | 12.677 ± 0.996 | 12.224 ± 1.097 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 58.874 ± 1.105 | 45.620 ± 0.460 | 74.452 ± 1.535 | 83.784 ± 3.136 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 9.176 ± 0.094 | 12.631 ± 0.054 | 11.640 ± 0.357 | 14.985 ± 2.020 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 30.864 ± 0.447 | 45.494 ± 0.997 | 65.617 ± 0.641 | 80.910 ± 13.178 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.026 ± 0.000 | 0.016 ± 0.000 | 0.076 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.029 ± 0.000 | 0.018 ± 0.000 | 0.077 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.038 ± 0.001 | 0.022 ± 0.000 | 0.081 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.022 ± 0.000 | 0.015 ± 0.001 | 0.063 ± 0.002 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.024 ± 0.001 | 0.016 ± 0.000 | 0.066 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.029 ± 0.001 | 0.021 ± 0.000 | 0.067 ± 0.001 | 0.012 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.066 ± 0.001 | 0.022 ± 0.000 | 0.194 ± 0.003 | 0.008 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.064 ± 0.001 | 0.022 ± 0.001 | 0.190 ± 0.006 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.072 ± 0.001 | 0.023 ± 0.000 | 0.190 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.057 ± 0.001 | 0.021 ± 0.000 | 0.148 ± 0.025 | 0.008 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.058 ± 0.002 | 0.021 ± 0.000 | 0.145 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.065 ± 0.001 | 0.023 ± 0.000 | 0.145 ± 0.001 | 0.014 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.059 ± 0.000 | 0.026 ± 0.000 | 0.132 ± 0.118 | 0.008 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.060 ± 0.001 | 0.028 ± 0.000 | 0.129 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.069 ± 0.001 | 0.029 ± 0.000 | 0.131 ± 0.003 | 0.015 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.057 ± 0.001 | 0.027 ± 0.000 | 0.132 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.056 ± 0.001 | 0.028 ± 0.000 | 0.135 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.063 ± 0.001 | 0.029 ± 0.000 | 0.132 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.025 ± 0.001 | 0.014 ± 0.000 | 0.201 ± 0.006 | 0.008 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.025 ± 0.000 | 0.014 ± 0.000 | 0.199 ± 0.003 | 0.008 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.029 ± 0.000 | 0.015 ± 0.000 | 0.196 ± 0.001 | 0.009 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.022 ± 0.000 | 0.014 ± 0.000 | 0.087 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.021 ± 0.000 | 0.014 ± 0.000 | 0.085 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.024 ± 0.001 | 0.015 ± 0.000 | 0.085 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.024 ± 0.000 | 0.013 ± 0.000 | 0.116 ± 0.003 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.027 ± 0.001 | 0.016 ± 0.000 | 0.118 ± 0.005 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.039 ± 0.001 | 0.023 ± 0.000 | 0.127 ± 0.034 | 0.019 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.019 ± 0.000 | 0.012 ± 0.000 | 0.069 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.021 ± 0.000 | 0.015 ± 0.000 | 0.072 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.028 ± 0.000 | 0.023 ± 0.000 | 0.080 ± 0.001 | 0.019 ± 0.002 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
