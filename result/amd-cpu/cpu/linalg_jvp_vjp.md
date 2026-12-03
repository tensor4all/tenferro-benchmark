# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `cfae71f79bbca9afe271c243ee961b49200c878b`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261203_175428/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261203_175428/run.yaml`
- Timestamp: `2026-12-03T17:54:28.853115+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261203_175428`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `AMD EPYC 7763 64-Core Processor`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261203_175428/cpu_ops_t1_20261203_175428.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 17.137 ± 0.118 | 12.362 ± 0.127 | 10.400 ± 0.180 | 8.945 ± 0.037 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 89.936 ± 0.761 | 65.977 ± 0.393 | 66.410 ± 0.642 | 57.834 ± 0.256 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 9.258 ± 0.106 | 12.304 ± 0.231 | 8.460 ± 0.046 | 9.061 ± 0.143 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 55.052 ± 0.637 | 65.700 ± 0.430 | 52.106 ± 0.480 | 57.584 ± 0.401 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 9.337 ± 0.083 | 4.811 ± 0.040 | 12.583 ± 0.243 | 4.355 ± 0.122 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 71.359 ± 1.220 | 34.091 ± 0.086 | 82.758 ± 1.842 | 31.270 ± 1.527 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 8.663 ± 0.029 | 5.047 ± 0.049 | 5.490 ± 0.196 | 4.414 ± 0.150 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 68.663 ± 0.549 | 38.546 ± 1.026 | 43.813 ± 1.979 | 33.294 ± 1.450 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 14.620 ± 0.226 | 8.360 ± 0.124 | 7.329 ± 0.084 | 7.260 ± 0.106 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 106.919 ± 1.342 | 58.174 ± 0.155 | 53.506 ± 0.899 | 48.135 ± 0.426 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 11.599 ± 0.129 | 8.158 ± 0.049 | 7.411 ± 0.254 | 7.312 ± 0.085 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 92.089 ± 2.459 | 57.652 ± 0.742 | 52.765 ± 0.462 | 53.060 ± 0.296 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 1.256 ± 0.028 | 1.087 ± 0.011 | 1.249 ± 0.036 | 0.698 ± 0.017 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 6.703 ± 0.094 | 6.375 ± 0.159 | 5.592 ± 0.115 | 4.249 ± 0.069 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.725 ± 0.016 | 1.105 ± 0.003 | 1.743 ± 0.027 | 0.669 ± 0.010 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 3.529 ± 0.173 | 6.513 ± 0.131 | 9.520 ± 0.090 | 4.143 ± 0.059 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 29.089 ± 0.174 | 21.149 ± 0.273 | 21.278 ± 0.308 | 15.752 ± 0.219 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 180.200 ± 0.196 | 132.973 ± 0.408 | 136.685 ± 1.118 | 110.435 ± 0.304 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 15.146 ± 0.134 | 21.076 ± 0.255 | 16.047 ± 0.308 | 15.716 ± 0.214 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 94.650 ± 0.331 | 130.513 ± 0.691 | 108.810 ± 0.275 | 117.312 ± 1.284 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.166 ± 0.010 | 0.032 ± 0.000 | 0.196 ± 0.005 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.167 ± 0.001 | 0.038 ± 0.000 | 0.201 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.183 ± 0.005 | 0.049 ± 0.000 | 0.208 ± 0.006 | 0.013 ± 0.002 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.092 ± 0.002 | 0.033 ± 0.000 | 0.197 ± 0.003 | 0.012 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.096 ± 0.002 | 0.038 ± 0.000 | 0.205 ± 0.007 | 0.016 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.105 ± 0.003 | 0.050 ± 0.001 | 0.207 ± 0.004 | 0.015 ± 0.005 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.311 ± 0.003 | 0.031 ± 0.000 | 0.290 ± 0.017 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.324 ± 0.017 | 0.032 ± 0.000 | 0.278 ± 0.008 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.325 ± 0.004 | 0.036 ± 0.000 | 0.279 ± 0.009 | 0.016 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.172 ± 0.004 | 0.030 ± 0.000 | 0.261 ± 0.007 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.172 ± 0.001 | 0.030 ± 0.001 | 0.264 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.181 ± 0.006 | 0.035 ± 0.000 | 0.263 ± 0.002 | 0.016 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.342 ± 0.009 | 0.049 ± 0.001 | 0.219 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.350 ± 0.003 | 0.050 ± 0.000 | 0.217 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.359 ± 0.005 | 0.059 ± 0.002 | 0.223 ± 0.003 | 0.017 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.167 ± 0.001 | 0.053 ± 0.003 | 0.247 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.168 ± 0.002 | 0.055 ± 0.000 | 0.246 ± 0.003 | 0.015 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.177 ± 0.001 | 0.063 ± 0.000 | 0.251 ± 0.002 | 0.021 ± 0.004 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.144 ± 0.003 | 0.028 ± 0.000 | 0.407 ± 0.004 | 0.014 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.140 ± 0.001 | 0.028 ± 0.000 | 0.416 ± 0.006 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.147 ± 0.004 | 0.031 ± 0.000 | 0.413 ± 0.010 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.099 ± 0.004 | 0.029 ± 0.000 | 0.245 ± 0.006 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.099 ± 0.001 | 0.029 ± 0.000 | 0.248 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.102 ± 0.001 | 0.031 ± 0.000 | 0.250 ± 0.007 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.138 ± 0.003 | 0.021 ± 0.000 | 0.265 ± 0.007 | 0.013 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.144 ± 0.006 | 0.025 ± 0.000 | 0.276 ± 0.007 | 0.017 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.162 ± 0.002 | 0.039 ± 0.000 | 0.285 ± 0.004 | 0.019 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.083 ± 0.002 | 0.020 ± 0.000 | 0.220 ± 0.014 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.086 ± 0.000 | 0.024 ± 0.000 | 0.220 ± 0.002 | 0.018 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.098 ± 0.001 | 0.038 ± 0.000 | 0.236 ± 0.014 | 0.020 ± 0.002 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261203_183717/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261203_183717/run.yaml`
- Timestamp: `2026-12-03T18:37:17.174632+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261203_183717`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `AMD EPYC 7763 64-Core Processor`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261203_183717/cpu_ops_t4_20261203_183717.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 18.790 ± 0.071 | 14.779 ± 0.184 | 7.426 ± 0.294 | 12.010 ± 1.683 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 90.397 ± 0.224 | 65.480 ± 0.567 | 43.193 ± 0.586 | 58.750 ± 4.120 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 11.522 ± 0.088 | 14.807 ± 0.136 | 6.222 ± 0.377 | 11.971 ± 1.752 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 50.310 ± 0.695 | 65.275 ± 0.215 | 31.330 ± 1.048 | 55.656 ± 3.246 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 7.131 ± 0.138 | 3.912 ± 0.085 | 9.295 ± 0.428 | 6.878 ± 3.498 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 39.930 ± 0.177 | 21.058 ± 0.102 | 48.086 ± 1.062 | 35.688 ± 4.329 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 6.112 ± 0.031 | 3.941 ± 0.033 | 3.833 ± 0.142 | 5.982 ± 2.056 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 36.611 ± 0.244 | 23.193 ± 0.226 | 25.065 ± 0.196 | 29.164 ± 9.955 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 13.154 ± 0.264 | 9.378 ± 0.115 | 5.266 ± 0.269 | 10.206 ± 1.384 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 65.669 ± 61.124 | 34.071 ± 0.314 | 34.337 ± 0.405 | 46.409 ± 8.465 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 9.310 ± 0.075 | 9.497 ± 0.057 | 5.475 ± 0.088 | 10.121 ± 1.264 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 89.885 ± 1.070 | 33.906 ± 0.595 | 33.241 ± 0.303 | 56.995 ± 7.104 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.449 ± 0.020 | 1.223 ± 0.019 | 2.328 ± 3.424 | 0.946 ± 0.028 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 5.321 ± 0.140 | 5.000 ± 0.072 | 3.099 ± 0.071 | 3.976 ± 1.072 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.883 ± 0.047 | 1.259 ± 0.012 | 1.295 ± 0.054 | 0.999 ± 0.013 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 2.993 ± 0.084 | 5.020 ± 0.131 | 5.337 ± 0.958 | 3.782 ± 0.054 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 30.749 ± 0.452 | 23.081 ± 0.410 | 17.464 ± 0.246 | 16.944 ± 1.140 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 177.945 ± 1.578 | 126.932 ± 1.601 | 95.232 ± 1.690 | 103.821 ± 9.657 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 16.989 ± 0.037 | 22.825 ± 0.627 | 15.580 ± 6.102 | 19.953 ± 2.381 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 90.932 ± 1.137 | 126.364 ± 1.577 | 83.105 ± 0.461 | 105.981 ± 5.768 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.182 ± 0.002 | 0.046 ± 0.001 | 0.196 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.196 ± 0.005 | 0.051 ± 0.000 | 0.205 ± 0.017 | 0.015 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.209 ± 0.004 | 0.063 ± 0.001 | 0.210 ± 0.007 | 0.020 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.114 ± 0.002 | 0.046 ± 0.001 | 0.196 ± 0.004 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.119 ± 0.003 | 0.051 ± 0.000 | 0.204 ± 0.003 | 0.016 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.129 ± 0.002 | 0.061 ± 0.000 | 0.206 ± 0.004 | 0.018 ± 0.003 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.359 ± 0.009 | 0.045 ± 0.000 | 0.381 ± 0.007 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.365 ± 0.004 | 0.046 ± 0.000 | 0.378 ± 0.004 | 0.015 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.387 ± 0.006 | 0.050 ± 0.001 | 0.383 ± 0.004 | 0.023 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.216 ± 0.002 | 0.043 ± 0.001 | 0.337 ± 0.018 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.218 ± 0.001 | 0.043 ± 0.000 | 0.335 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.230 ± 0.004 | 0.049 ± 0.000 | 0.336 ± 0.024 | 0.023 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.386 ± 0.007 | 0.070 ± 0.001 | 0.285 ± 0.009 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.399 ± 0.006 | 0.071 ± 0.001 | 0.284 ± 0.004 | 0.016 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.410 ± 0.004 | 0.078 ± 0.001 | 0.286 ± 0.005 | 0.022 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.208 ± 0.003 | 0.074 ± 0.001 | 0.312 ± 0.008 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.211 ± 0.001 | 0.074 ± 0.000 | 0.320 ± 0.006 | 0.016 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.220 ± 0.003 | 0.081 ± 0.001 | 0.321 ± 0.016 | 0.019 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.163 ± 0.004 | 0.039 ± 0.001 | 0.421 ± 0.012 | 0.014 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.163 ± 0.001 | 0.039 ± 0.000 | 0.416 ± 0.006 | 0.014 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.167 ± 0.005 | 0.041 ± 0.005 | 0.410 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.118 ± 0.002 | 0.040 ± 0.000 | 0.252 ± 0.008 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.118 ± 0.003 | 0.039 ± 0.000 | 0.251 ± 0.002 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.120 ± 0.003 | 0.042 ± 0.000 | 0.247 ± 0.003 | 0.017 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.154 ± 0.003 | 0.029 ± 0.000 | 0.267 ± 0.005 | 0.014 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.164 ± 0.003 | 0.034 ± 0.001 | 0.272 ± 0.012 | 0.019 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.184 ± 0.001 | 0.046 ± 0.000 | 0.287 ± 0.003 | 0.026 ± 0.007 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.099 ± 0.002 | 0.028 ± 0.001 | 0.217 ± 0.004 | 0.015 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.104 ± 0.001 | 0.032 ± 0.000 | 0.220 ± 0.004 | 0.019 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.115 ± 0.003 | 0.045 ± 0.001 | 0.234 ± 0.004 | 0.026 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
