# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `52861eea99e507c87c6e1d780b6b3b1df8e39ab2`
- Benchmark commit: `c219e6ad406a2768040067223aa7f25ec1c83a2c`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261219_175218/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261219_175218/run.yaml`
- Timestamp: `2026-12-19T17:52:18.271928+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261219_175218`.

- tenferro-rs commit: `52861eea99e507c87c6e1d780b6b3b1df8e39ab2`

### CPU Information

- Model: `INTEL(R) XEON(R) PLATINUM 8573C`
- Vendor: `GenuineIntel`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261219_175218/cpu_ops_t1_20261219_175218.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 8.528 ± 0.034 | 6.365 ± 0.240 | 4.964 ± 0.037 | 6.297 ± 0.652 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 41.381 ± 0.219 | 30.515 ± 0.155 | 28.398 ± 0.136 | 37.795 ± 0.126 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 4.731 ± 0.035 | 6.337 ± 0.022 | 4.141 ± 0.065 | 6.241 ± 0.044 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 26.763 ± 0.088 | 29.937 ± 0.090 | 22.364 ± 0.063 | 37.848 ± 0.763 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 5.136 ± 0.034 | 2.895 ± 0.009 | 4.243 ± 0.043 | 4.303 ± 0.021 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 36.934 ± 0.212 | 18.325 ± 0.061 | 33.003 ± 0.209 | 28.203 ± 0.148 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 4.644 ± 0.046 | 2.995 ± 0.009 | 2.533 ± 0.030 | 4.302 ± 0.025 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 35.033 ± 0.823 | 21.652 ± 0.146 | 18.247 ± 0.090 | 28.602 ± 0.063 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 7.133 ± 0.038 | 4.565 ± 0.010 | 3.516 ± 0.018 | 5.571 ± 0.025 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 58.510 ± 0.314 | 31.973 ± 0.067 | 22.420 ± 0.051 | 35.995 ± 0.116 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 5.625 ± 0.019 | 4.498 ± 0.028 | 3.414 ± 0.021 | 5.432 ± 0.026 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 50.147 ± 0.196 | 31.887 ± 0.018 | 21.580 ± 0.059 | 38.051 ± 0.513 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.703 ± 0.007 | 0.616 ± 0.003 | 0.752 ± 0.014 | 0.522 ± 0.004 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 3.765 ± 0.008 | 3.524 ± 0.034 | 2.820 ± 0.045 | 3.024 ± 0.037 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.393 ± 0.006 | 0.603 ± 0.011 | 0.918 ± 0.082 | 0.522 ± 0.005 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 1.938 ± 0.009 | 3.490 ± 0.039 | 4.467 ± 0.050 | 2.877 ± 0.014 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 17.148 ± 0.053 | 13.543 ± 0.080 | 8.959 ± 0.057 | 10.281 ± 0.020 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 112.538 ± 0.714 | 85.457 ± 1.061 | 58.942 ± 0.894 | 66.199 ± 0.201 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 8.981 ± 0.053 | 13.491 ± 0.037 | 7.346 ± 0.061 | 10.305 ± 0.055 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 56.485 ± 0.122 | 81.855 ± 0.739 | 43.210 ± 1.192 | 73.611 ± 1.414 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.027 ± 0.000 | 0.015 ± 0.000 | 0.093 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.030 ± 0.000 | 0.018 ± 0.000 | 0.095 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.038 ± 0.000 | 0.024 ± 0.000 | 0.099 ± 0.001 | 0.019 ± 0.004 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.023 ± 0.000 | 0.014 ± 0.000 | 0.085 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.024 ± 0.000 | 0.016 ± 0.000 | 0.087 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.029 ± 0.000 | 0.022 ± 0.000 | 0.089 ± 0.001 | 0.020 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.064 ± 0.000 | 0.019 ± 0.000 | 0.144 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.065 ± 0.002 | 0.020 ± 0.000 | 0.144 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.070 ± 0.000 | 0.021 ± 0.000 | 0.145 ± 0.001 | 0.024 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.054 ± 0.000 | 0.018 ± 0.000 | 0.120 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.055 ± 0.001 | 0.018 ± 0.000 | 0.121 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.059 ± 0.000 | 0.020 ± 0.000 | 0.121 ± 0.001 | 0.023 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.059 ± 0.001 | 0.025 ± 0.000 | 0.108 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.062 ± 0.000 | 0.026 ± 0.000 | 0.107 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.069 ± 0.001 | 0.028 ± 0.000 | 0.107 ± 0.003 | 0.022 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.055 ± 0.000 | 0.025 ± 0.000 | 0.113 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.056 ± 0.000 | 0.026 ± 0.000 | 0.114 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.062 ± 0.001 | 0.029 ± 0.000 | 0.116 ± 0.006 | 0.018 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.028 ± 0.000 | 0.013 ± 0.000 | 0.229 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.028 ± 0.000 | 0.013 ± 0.000 | 0.234 ± 0.006 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.029 ± 0.000 | 0.014 ± 0.000 | 0.232 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.024 ± 0.000 | 0.013 ± 0.000 | 0.108 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.024 ± 0.000 | 0.013 ± 0.000 | 0.108 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.025 ± 0.000 | 0.014 ± 0.000 | 0.109 ± 0.000 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.025 ± 0.000 | 0.011 ± 0.000 | 0.133 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.029 ± 0.000 | 0.015 ± 0.000 | 0.139 ± 0.004 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.041 ± 0.000 | 0.023 ± 0.000 | 0.149 ± 0.005 | 0.024 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.020 ± 0.000 | 0.011 ± 0.000 | 0.093 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.023 ± 0.000 | 0.014 ± 0.000 | 0.096 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.029 ± 0.000 | 0.023 ± 0.000 | 0.102 ± 0.003 | 0.024 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261219_182337/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261219_182337/run.yaml`
- Timestamp: `2026-12-19T18:23:37.324518+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261219_182337`.

- tenferro-rs commit: `52861eea99e507c87c6e1d780b6b3b1df8e39ab2`

### CPU Information

- Model: `INTEL(R) XEON(R) PLATINUM 8573C`
- Vendor: `GenuineIntel`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261219_182337/cpu_ops_t4_20261219_182337.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 9.650 ± 0.035 | 7.371 ± 0.005 | 11.885 ± 8.064 | 8.238 ± 0.517 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 25.099 ± 0.093 | 22.412 ± 0.131 | 20.066 ± 0.787 | 38.231 ± 0.785 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 5.337 ± 0.057 | 7.321 ± 0.022 | 3.529 ± 0.080 | 8.357 ± 0.953 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 15.661 ± 0.101 | 22.240 ± 0.062 | 14.471 ± 0.109 | 38.622 ± 1.682 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 3.976 ± 0.109 | 2.517 ± 0.010 | 2.847 ± 0.057 | 5.753 ± 2.720 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 23.339 ± 0.189 | 12.782 ± 0.136 | 19.299 ± 0.338 | 27.229 ± 5.451 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 3.365 ± 0.007 | 2.544 ± 0.031 | 2.167 ± 0.029 | 5.015 ± 0.793 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 21.124 ± 0.197 | 14.222 ± 0.138 | 10.602 ± 0.039 | 24.651 ± 5.535 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 5.303 ± 0.029 | 3.600 ± 0.012 | 2.460 ± 0.068 | 7.909 ± 1.802 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 34.305 ± 0.149 | 20.153 ± 0.097 | 12.689 ± 0.072 | 41.985 ± 8.001 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 3.987 ± 0.048 | 3.601 ± 0.022 | 2.726 ± 0.040 | 8.989 ± 3.322 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 28.625 ± 0.074 | 20.311 ± 0.060 | 12.346 ± 0.122 | 42.340 ± 8.172 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.040 ± 0.019 | 0.754 ± 0.007 | 1.463 ± 0.096 | 0.791 ± 0.137 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 3.213 ± 0.013 | 2.959 ± 0.023 | 1.878 ± 0.055 | 2.989 ± 0.023 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.471 ± 0.002 | 0.738 ± 0.020 | 1.534 ± 0.754 | 0.811 ± 0.070 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 1.644 ± 0.005 | 2.924 ± 0.033 | 2.661 ± 0.038 | 2.856 ± 0.114 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 17.575 ± 0.079 | 13.824 ± 0.042 | 8.258 ± 0.068 | 12.814 ± 0.731 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 76.318 ± 0.671 | 59.070 ± 1.202 | 43.795 ± 0.199 | 73.359 ± 6.182 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 9.375 ± 0.012 | 13.764 ± 0.020 | 7.281 ± 0.058 | 13.668 ± 1.431 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 38.734 ± 0.217 | 58.286 ± 0.569 | 33.945 ± 1.438 | 77.646 ± 5.031 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.028 ± 0.000 | 0.017 ± 0.000 | 0.091 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.032 ± 0.000 | 0.019 ± 0.000 | 0.094 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.039 ± 0.000 | 0.025 ± 0.000 | 0.098 ± 0.001 | 0.018 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.024 ± 0.000 | 0.015 ± 0.000 | 0.083 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.025 ± 0.000 | 0.017 ± 0.000 | 0.087 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.030 ± 0.000 | 0.023 ± 0.000 | 0.089 ± 0.003 | 0.018 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.069 ± 0.000 | 0.021 ± 0.000 | 0.201 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.071 ± 0.001 | 0.022 ± 0.000 | 0.200 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.076 ± 0.000 | 0.024 ± 0.000 | 0.203 ± 0.004 | 0.018 ± 0.003 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.059 ± 0.001 | 0.020 ± 0.000 | 0.155 ± 0.002 | 0.016 ± 0.007 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.061 ± 0.000 | 0.021 ± 0.000 | 0.160 ± 0.017 | 0.010 ± 0.005 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.064 ± 0.000 | 0.023 ± 0.000 | 0.156 ± 0.003 | 0.017 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.065 ± 0.000 | 0.027 ± 0.000 | 0.142 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.067 ± 0.000 | 0.028 ± 0.000 | 0.141 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.075 ± 0.003 | 0.031 ± 0.000 | 0.145 ± 0.008 | 0.020 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.059 ± 0.001 | 0.027 ± 0.000 | 0.144 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.061 ± 0.001 | 0.028 ± 0.000 | 0.146 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.067 ± 0.000 | 0.031 ± 0.000 | 0.146 ± 0.000 | 0.019 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.029 ± 0.000 | 0.014 ± 0.000 | 0.228 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.029 ± 0.000 | 0.014 ± 0.000 | 0.231 ± 0.042 | 0.010 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.031 ± 0.000 | 0.015 ± 0.000 | 0.231 ± 0.003 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.025 ± 0.000 | 0.014 ± 0.000 | 0.107 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.025 ± 0.000 | 0.014 ± 0.000 | 0.109 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.026 ± 0.001 | 0.016 ± 0.000 | 0.109 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.026 ± 0.000 | 0.013 ± 0.000 | 0.130 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.031 ± 0.000 | 0.016 ± 0.000 | 0.136 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.043 ± 0.001 | 0.025 ± 0.000 | 0.146 ± 0.002 | 0.022 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.022 ± 0.000 | 0.013 ± 0.000 | 0.093 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.024 ± 0.001 | 0.016 ± 0.000 | 0.095 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.030 ± 0.000 | 0.025 ± 0.000 | 0.102 ± 0.001 | 0.022 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
