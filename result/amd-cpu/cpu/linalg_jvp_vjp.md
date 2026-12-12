# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `1a7640c379b12907d848f289271e0f299ee4643e`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261212_175256/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261212_175256/run.yaml`
- Timestamp: `2026-12-12T17:52:56.041847+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261212_175256`.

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261212_175256/cpu_ops_t1_20261212_175256.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 13.556 ± 0.030 | 10.357 ± 0.173 | 8.787 ± 0.199 | 6.960 ± 0.057 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 74.810 ± 0.195 | 56.029 ± 0.481 | 57.624 ± 0.259 | 44.810 ± 0.404 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 7.456 ± 0.014 | 10.173 ± 0.026 | 7.168 ± 0.038 | 6.979 ± 0.035 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 43.339 ± 0.214 | 55.702 ± 0.059 | 44.820 ± 0.127 | 44.374 ± 0.336 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 7.684 ± 0.013 | 3.931 ± 0.019 | 10.689 ± 0.119 | 4.128 ± 0.042 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 54.267 ± 0.155 | 27.373 ± 0.190 | 69.509 ± 0.939 | 27.558 ± 0.221 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 7.099 ± 0.040 | 4.028 ± 0.040 | 4.557 ± 0.027 | 3.988 ± 0.046 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 52.289 ± 0.231 | 29.073 ± 0.127 | 37.007 ± 0.277 | 27.157 ± 0.087 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 10.722 ± 0.036 | 6.383 ± 0.017 | 6.428 ± 0.047 | 5.630 ± 0.039 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 76.284 ± 0.389 | 43.902 ± 0.191 | 46.124 ± 0.658 | 37.204 ± 0.200 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 8.696 ± 0.024 | 6.313 ± 0.056 | 6.160 ± 0.052 | 5.569 ± 0.026 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 65.724 ± 1.747 | 43.703 ± 0.659 | 44.876 ± 0.239 | 41.468 ± 0.288 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 1.009 ± 0.005 | 0.850 ± 0.004 | 1.009 ± 0.023 | 0.566 ± 0.003 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 5.563 ± 0.030 | 4.953 ± 0.021 | 4.761 ± 0.089 | 3.536 ± 0.052 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.581 ± 0.009 | 0.903 ± 0.020 | 1.403 ± 0.031 | 0.578 ± 0.020 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 2.842 ± 0.031 | 4.926 ± 0.028 | 8.006 ± 0.035 | 3.585 ± 0.018 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 22.090 ± 0.097 | 16.945 ± 0.188 | 16.234 ± 0.193 | 12.251 ± 0.034 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 137.579 ± 0.106 | 102.410 ± 0.661 | 119.354 ± 1.171 | 87.416 ± 0.499 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 11.741 ± 0.031 | 17.065 ± 0.307 | 13.730 ± 0.149 | 13.664 ± 0.109 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 73.556 ± 0.207 | 102.327 ± 0.307 | 95.655 ± 0.556 | 92.404 ± 0.357 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.114 ± 0.002 | 0.021 ± 0.000 | 0.118 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.123 ± 0.000 | 0.024 ± 0.000 | 0.125 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.133 ± 0.003 | 0.031 ± 0.000 | 0.130 ± 0.003 | 0.014 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.056 ± 0.001 | 0.021 ± 0.000 | 0.115 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.061 ± 0.001 | 0.023 ± 0.000 | 0.121 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.068 ± 0.000 | 0.031 ± 0.000 | 0.126 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.244 ± 0.003 | 0.026 ± 0.000 | 0.183 ± 0.005 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.247 ± 0.001 | 0.026 ± 0.000 | 0.182 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.252 ± 0.002 | 0.028 ± 0.000 | 0.183 ± 0.003 | 0.013 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.124 ± 0.001 | 0.024 ± 0.000 | 0.168 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.126 ± 0.001 | 0.024 ± 0.000 | 0.171 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.132 ± 0.000 | 0.026 ± 0.000 | 0.171 ± 0.003 | 0.015 ± 0.002 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.273 ± 0.002 | 0.034 ± 0.000 | 0.138 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.278 ± 0.001 | 0.035 ± 0.000 | 0.137 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.281 ± 0.004 | 0.039 ± 0.000 | 0.142 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.122 ± 0.002 | 0.034 ± 0.000 | 0.158 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.125 ± 0.001 | 0.035 ± 0.009 | 0.160 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.130 ± 0.002 | 0.039 ± 0.000 | 0.163 ± 0.004 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.096 ± 0.001 | 0.021 ± 0.000 | 0.272 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.099 ± 0.000 | 0.021 ± 0.000 | 0.277 ± 0.007 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.103 ± 0.001 | 0.022 ± 0.000 | 0.275 ± 0.007 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.060 ± 0.003 | 0.020 ± 0.000 | 0.153 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.062 ± 0.000 | 0.020 ± 0.000 | 0.152 ± 0.003 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.065 ± 0.011 | 0.022 ± 0.000 | 0.153 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.091 ± 0.001 | 0.015 ± 0.000 | 0.178 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.100 ± 0.001 | 0.018 ± 0.000 | 0.186 ± 0.003 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.114 ± 0.001 | 0.028 ± 0.000 | 0.199 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.049 ± 0.001 | 0.014 ± 0.000 | 0.136 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.053 ± 0.001 | 0.017 ± 0.000 | 0.140 ± 0.003 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.061 ± 0.001 | 0.028 ± 0.000 | 0.152 ± 0.001 | 0.015 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261212_182751/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261212_182751/run.yaml`
- Timestamp: `2026-12-12T18:27:51.559585+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261212_182751`.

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261212_182751/cpu_ops_t4_20261212_182751.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 15.422 ± 0.040 | 11.677 ± 0.363 | 6.323 ± 6.132 | 9.312 ± 0.739 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 47.031 ± 0.422 | 38.417 ± 0.134 | 35.143 ± 1.377 | 44.122 ± 3.320 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 8.165 ± 0.007 | 11.809 ± 0.016 | 5.212 ± 0.241 | 9.206 ± 0.947 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 26.515 ± 0.042 | 38.393 ± 0.301 | 25.454 ± 0.771 | 46.301 ± 3.023 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 5.740 ± 0.233 | 3.296 ± 0.056 | 8.568 ± 0.324 | 4.657 ± 1.035 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 31.297 ± 0.658 | 17.105 ± 0.108 | 41.488 ± 0.459 | 24.959 ± 7.535 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 4.804 ± 0.037 | 3.255 ± 0.030 | 3.115 ± 0.088 | 5.348 ± 1.034 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 28.334 ± 0.203 | 17.799 ± 0.023 | 21.481 ± 0.223 | 27.933 ± 0.698 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 7.181 ± 0.017 | 4.462 ± 0.028 | 4.223 ± 0.065 | 8.856 ± 0.733 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 41.959 ± 1.032 | 25.594 ± 0.184 | 29.657 ± 0.370 | 44.487 ± 7.006 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 5.523 ± 0.081 | 4.549 ± 0.034 | 5.064 ± 0.381 | 8.985 ± 4.015 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 34.271 ± 0.319 | 25.753 ± 4.381 | 28.352 ± 0.130 | 47.962 ± 3.361 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.102 ± 0.019 | 0.930 ± 0.003 | 0.819 ± 0.104 | 0.715 ± 0.074 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 4.074 ± 0.046 | 3.779 ± 0.099 | 2.600 ± 0.208 | 3.224 ± 0.039 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.638 ± 0.028 | 0.923 ± 0.007 | 1.026 ± 0.023 | 0.839 ± 0.037 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 2.156 ± 0.047 | 3.743 ± 0.092 | 4.066 ± 0.054 | 3.225 ± 0.063 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 24.230 ± 0.151 | 17.912 ± 0.033 | 14.653 ± 0.066 | 13.494 ± 1.607 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 88.290 ± 0.788 | 69.797 ± 0.927 | 82.256 ± 0.464 | 88.954 ± 1.007 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 12.466 ± 0.030 | 17.922 ± 0.018 | 13.225 ± 0.281 | 14.136 ± 0.990 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 46.641 ± 0.378 | 69.366 ± 0.244 | 72.782 ± 0.599 | 84.939 ± 4.231 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.126 ± 0.002 | 0.029 ± 0.000 | 0.119 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.134 ± 0.002 | 0.032 ± 0.000 | 0.125 ± 0.003 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.161 ± 0.031 | 0.040 ± 0.000 | 0.129 ± 0.001 | 0.013 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.069 ± 0.000 | 0.028 ± 0.000 | 0.114 ± 0.001 | 0.008 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.074 ± 0.000 | 0.031 ± 0.000 | 0.119 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.101 ± 0.013 | 0.039 ± 0.000 | 0.124 ± 0.004 | 0.013 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.279 ± 0.004 | 0.036 ± 0.000 | 0.246 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.283 ± 0.001 | 0.036 ± 0.000 | 0.244 ± 0.005 | 0.010 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.288 ± 0.003 | 0.038 ± 0.000 | 0.248 ± 0.005 | 0.017 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.157 ± 0.001 | 0.032 ± 0.000 | 0.212 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.161 ± 0.000 | 0.033 ± 0.000 | 0.213 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.165 ± 0.003 | 0.035 ± 0.000 | 0.214 ± 0.006 | 0.015 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.307 ± 0.009 | 0.047 ± 0.000 | 0.179 ± 0.005 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.307 ± 0.002 | 0.048 ± 0.000 | 0.178 ± 0.003 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.318 ± 0.008 | 0.053 ± 0.000 | 0.180 ± 0.003 | 0.016 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.155 ± 0.001 | 0.047 ± 0.000 | 0.203 ± 0.040 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.157 ± 0.004 | 0.048 ± 0.000 | 0.199 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.164 ± 0.003 | 0.053 ± 0.000 | 0.202 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.110 ± 0.001 | 0.028 ± 0.000 | 0.268 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.111 ± 0.000 | 0.028 ± 0.000 | 0.271 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.114 ± 0.000 | 0.030 ± 0.000 | 0.271 ± 0.005 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.073 ± 0.002 | 0.028 ± 0.000 | 0.151 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.074 ± 0.001 | 0.028 ± 0.000 | 0.153 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.076 ± 0.001 | 0.030 ± 0.000 | 0.153 ± 0.005 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.102 ± 0.001 | 0.020 ± 0.000 | 0.177 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.109 ± 0.003 | 0.023 ± 0.000 | 0.186 ± 0.007 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.128 ± 0.001 | 0.034 ± 0.000 | 0.196 ± 0.006 | 0.018 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.060 ± 0.001 | 0.018 ± 0.000 | 0.134 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.063 ± 0.001 | 0.022 ± 0.000 | 0.139 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.072 ± 0.000 | 0.032 ± 0.000 | 0.148 ± 0.002 | 0.019 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
