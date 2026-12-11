# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `51cb06cb13b0f3489c866e5c6c1e9ca2ffa3f03b`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261211_175307/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261211_175307/run.yaml`
- Timestamp: `2026-12-11T17:53:07.481764+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261211_175307`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261211_175307/cpu_ops_t1_20261211_175307.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 17.637 ± 0.057 | 13.151 ± 0.015 | 11.088 ± 0.038 | 9.375 ± 0.072 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 93.045 ± 0.488 | 67.380 ± 0.411 | 72.475 ± 0.297 | 59.442 ± 0.048 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 9.794 ± 0.063 | 13.126 ± 0.131 | 9.045 ± 0.050 | 9.405 ± 0.067 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 56.784 ± 1.120 | 66.951 ± 0.145 | 56.780 ± 0.882 | 58.846 ± 0.204 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 9.978 ± 0.118 | 5.219 ± 0.031 | 13.411 ± 0.027 | 4.352 ± 0.027 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 73.630 ± 0.540 | 36.222 ± 0.133 | 87.259 ± 2.016 | 31.110 ± 0.079 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 9.250 ± 0.070 | 5.454 ± 0.057 | 5.805 ± 0.047 | 4.447 ± 0.015 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 72.390 ± 0.656 | 41.744 ± 2.343 | 45.681 ± 0.923 | 31.997 ± 0.077 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 14.439 ± 0.103 | 8.693 ± 0.038 | 8.280 ± 0.033 | 6.876 ± 0.065 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 110.156 ± 2.253 | 60.497 ± 1.526 | 57.179 ± 0.165 | 46.192 ± 0.197 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 11.704 ± 0.045 | 8.662 ± 0.050 | 8.248 ± 0.122 | 7.090 ± 0.022 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 94.027 ± 1.531 | 59.123 ± 1.143 | 56.943 ± 0.190 | 51.619 ± 6.723 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 1.275 ± 0.020 | 1.106 ± 0.005 | 1.342 ± 0.155 | 0.684 ± 0.003 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 6.916 ± 0.047 | 6.722 ± 0.054 | 5.954 ± 0.059 | 4.323 ± 0.056 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.729 ± 0.020 | 1.121 ± 0.014 | 1.803 ± 0.030 | 0.692 ± 0.011 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 3.576 ± 0.085 | 6.713 ± 0.130 | 10.130 ± 0.097 | 4.306 ± 0.019 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 28.989 ± 0.152 | 21.728 ± 0.143 | 23.017 ± 0.476 | 16.335 ± 0.091 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 189.725 ± 0.426 | 138.689 ± 0.449 | 149.992 ± 0.912 | 116.768 ± 0.322 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 15.289 ± 0.296 | 21.643 ± 0.065 | 17.194 ± 0.063 | 16.221 ± 0.051 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 99.219 ± 0.227 | 134.541 ± 1.052 | 120.713 ± 0.673 | 122.338 ± 0.473 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.146 ± 0.003 | 0.025 ± 0.000 | 0.157 ± 0.005 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.156 ± 0.002 | 0.029 ± 0.000 | 0.162 ± 0.004 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.171 ± 0.005 | 0.039 ± 0.000 | 0.169 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.072 ± 0.002 | 0.025 ± 0.000 | 0.147 ± 0.003 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.078 ± 0.001 | 0.028 ± 0.001 | 0.156 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.087 ± 0.005 | 0.037 ± 0.000 | 0.159 ± 0.004 | 0.016 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.312 ± 0.005 | 0.031 ± 0.000 | 0.237 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.315 ± 0.001 | 0.032 ± 0.000 | 0.236 ± 0.007 | 0.012 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.324 ± 0.007 | 0.034 ± 0.000 | 0.239 ± 0.004 | 0.018 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.160 ± 0.001 | 0.029 ± 0.000 | 0.219 ± 0.009 | 0.011 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.160 ± 0.001 | 0.029 ± 0.000 | 0.223 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.170 ± 0.005 | 0.032 ± 0.000 | 0.222 ± 0.005 | 0.019 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.348 ± 0.001 | 0.041 ± 0.000 | 0.179 ± 0.004 | 0.012 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.351 ± 0.001 | 0.042 ± 0.000 | 0.180 ± 0.006 | 0.012 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.363 ± 0.001 | 0.047 ± 0.000 | 0.183 ± 0.007 | 0.018 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.158 ± 0.001 | 0.042 ± 0.001 | 0.205 ± 0.006 | 0.011 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.158 ± 0.001 | 0.043 ± 0.000 | 0.207 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.167 ± 0.002 | 0.048 ± 0.001 | 0.213 ± 0.002 | 0.015 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.126 ± 0.002 | 0.025 ± 0.000 | 0.354 ± 0.004 | 0.011 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.127 ± 0.001 | 0.025 ± 0.000 | 0.354 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.131 ± 0.003 | 0.027 ± 0.000 | 0.358 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.079 ± 0.000 | 0.025 ± 0.001 | 0.195 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.081 ± 0.001 | 0.025 ± 0.000 | 0.199 ± 0.025 | 0.013 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.082 ± 0.001 | 0.026 ± 0.000 | 0.198 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.118 ± 0.005 | 0.018 ± 0.000 | 0.230 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.126 ± 0.003 | 0.022 ± 0.000 | 0.240 ± 0.006 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.146 ± 0.002 | 0.034 ± 0.000 | 0.256 ± 0.004 | 0.019 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.064 ± 0.002 | 0.017 ± 0.000 | 0.174 ± 0.009 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.069 ± 0.002 | 0.021 ± 0.000 | 0.178 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.079 ± 0.001 | 0.034 ± 0.000 | 0.195 ± 0.005 | 0.030 ± 0.009 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261211_183601/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261211_183601/run.yaml`
- Timestamp: `2026-12-11T18:36:01.957821+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261211_183601`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261211_183601/cpu_ops_t4_20261211_183601.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 19.606 ± 0.174 | 15.094 ± 0.182 | 7.465 ± 0.075 | 11.564 ± 1.512 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 94.763 ± 1.076 | 67.232 ± 0.081 | 42.875 ± 1.026 | 55.031 ± 4.059 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 11.111 ± 0.019 | 15.021 ± 0.037 | 6.333 ± 0.135 | 12.116 ± 1.058 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 51.842 ± 0.240 | 67.726 ± 3.389 | 31.088 ± 0.900 | 57.392 ± 4.495 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 7.425 ± 0.019 | 4.244 ± 0.032 | 9.746 ± 0.236 | 5.854 ± 0.864 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 41.613 ± 0.356 | 25.024 ± 0.366 | 49.888 ± 0.866 | 35.954 ± 7.334 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 6.389 ± 0.037 | 4.302 ± 0.022 | 3.851 ± 3.994 | 6.204 ± 1.517 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 37.998 ± 0.178 | 24.750 ± 0.345 | 25.484 ± 0.181 | 27.794 ± 2.755 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 12.942 ± 0.049 | 9.186 ± 0.047 | 5.150 ± 0.071 | 8.929 ± 2.006 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 57.055 ± 0.156 | 34.201 ± 0.301 | 35.259 ± 0.375 | 53.791 ± 9.703 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 9.145 ± 0.082 | 9.365 ± 0.007 | 5.935 ± 0.345 | 9.986 ± 1.997 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 47.455 ± 0.641 | 34.946 ± 0.321 | 33.892 ± 0.282 | 57.058 ± 8.362 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.454 ± 0.012 | 1.256 ± 0.020 | 2.530 ± 1.544 | 1.997 ± 0.723 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 5.559 ± 0.096 | 5.254 ± 0.116 | 3.102 ± 0.052 | 4.032 ± 0.029 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.856 ± 0.008 | 1.302 ± 0.009 | 1.285 ± 1.420 | 0.915 ± 0.108 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 3.042 ± 0.139 | 5.417 ± 0.019 | 4.958 ± 0.113 | 3.895 ± 0.044 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 30.278 ± 0.081 | 23.356 ± 0.450 | 17.615 ± 0.169 | 18.425 ± 0.782 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 182.546 ± 2.505 | 131.187 ± 0.315 | 98.726 ± 0.268 | 111.848 ± 2.648 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 16.616 ± 0.111 | 23.358 ± 0.150 | 16.138 ± 0.158 | 18.116 ± 1.455 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 93.765 ± 0.044 | 130.719 ± 1.087 | 87.940 ± 15.301 | 107.946 ± 7.349 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.162 ± 0.001 | 0.038 ± 0.000 | 0.157 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.175 ± 0.004 | 0.042 ± 0.001 | 0.162 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.188 ± 0.002 | 0.052 ± 0.001 | 0.176 ± 0.013 | 0.017 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.086 ± 0.001 | 0.036 ± 0.000 | 0.151 ± 0.004 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.093 ± 0.001 | 0.040 ± 0.000 | 0.161 ± 0.044 | 0.013 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.103 ± 0.000 | 0.050 ± 0.000 | 0.163 ± 0.003 | 0.018 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.353 ± 0.010 | 0.046 ± 0.000 | 0.322 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.363 ± 0.003 | 0.046 ± 0.000 | 0.320 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.367 ± 0.002 | 0.049 ± 0.002 | 0.324 ± 0.001 | 0.020 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.204 ± 0.007 | 0.041 ± 0.000 | 0.273 ± 0.005 | 0.012 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.206 ± 0.002 | 0.042 ± 0.000 | 0.278 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.214 ± 0.002 | 0.045 ± 0.001 | 0.279 ± 0.003 | 0.019 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.389 ± 0.013 | 0.061 ± 0.000 | 0.231 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.396 ± 0.003 | 0.062 ± 0.000 | 0.232 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.407 ± 0.005 | 0.068 ± 0.000 | 0.236 ± 0.003 | 0.020 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.201 ± 0.001 | 0.062 ± 0.001 | 0.255 ± 0.003 | 0.011 ± 0.005 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.203 ± 0.003 | 0.063 ± 0.008 | 0.260 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.211 ± 0.006 | 0.068 ± 0.000 | 0.257 ± 0.005 | 0.018 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.139 ± 0.002 | 0.037 ± 0.000 | 0.353 ± 0.011 | 0.011 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.140 ± 0.001 | 0.037 ± 0.000 | 0.358 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.147 ± 0.004 | 0.039 ± 0.000 | 0.355 ± 0.004 | 0.012 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.094 ± 0.001 | 0.036 ± 0.000 | 0.196 ± 0.004 | 0.012 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.094 ± 0.002 | 0.036 ± 0.000 | 0.199 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.097 ± 0.002 | 0.038 ± 0.000 | 0.199 ± 0.005 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.131 ± 0.002 | 0.025 ± 0.000 | 0.233 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.140 ± 0.003 | 0.030 ± 0.000 | 0.241 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.163 ± 0.003 | 0.042 ± 0.001 | 0.257 ± 0.004 | 0.022 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.075 ± 0.002 | 0.023 ± 0.000 | 0.175 ± 0.004 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.079 ± 0.002 | 0.028 ± 0.000 | 0.182 ± 0.006 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.091 ± 0.000 | 0.040 ± 0.000 | 0.196 ± 0.006 | 0.025 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
