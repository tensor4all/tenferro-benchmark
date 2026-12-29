# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`
- Benchmark commit: `47a648279caf9c738c193844efb8768bdf691d92`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261229_175244/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261229_175244/run.yaml`
- Timestamp: `2026-12-29T17:52:44.338818+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261229_175244`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261229_175244/cpu_ops_t1_20261229_175244.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 5.317 ± 0.067 | 7.950 ± 0.103 | 10.256 ± 0.039 | 8.928 ± 0.030 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 34.081 ± 0.295 | 48.751 ± 1.523 | 66.972 ± 0.460 | 57.091 ± 0.531 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 5.304 ± 0.027 | 7.891 ± 0.056 | 8.580 ± 0.063 | 8.928 ± 0.034 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 33.738 ± 0.190 | 48.877 ± 0.248 | 52.258 ± 0.370 | 56.200 ± 0.289 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 8.527 ± 0.016 | 4.744 ± 0.036 | 11.947 ± 0.081 | 4.336 ± 0.018 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 67.252 ± 0.588 | 33.311 ± 0.190 | 81.418 ± 2.096 | 31.137 ± 0.354 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 8.577 ± 0.045 | 5.050 ± 0.008 | 5.335 ± 0.039 | 4.356 ± 0.049 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 66.656 ± 0.776 | 38.023 ± 0.649 | 43.112 ± 0.395 | 31.750 ± 0.130 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 10.793 ± 0.199 | 7.313 ± 0.041 | 7.309 ± 0.047 | 7.081 ± 0.068 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 89.916 ± 1.953 | 51.886 ± 0.470 | 53.212 ± 0.158 | 45.625 ± 2.247 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 10.628 ± 0.086 | 7.292 ± 0.024 | 7.364 ± 0.064 | 7.213 ± 0.023 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 90.560 ± 5.154 | 50.758 ± 0.859 | 51.886 ± 0.466 | 50.115 ± 0.759 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.576 ± 0.004 | 1.015 ± 0.008 | 1.239 ± 0.012 | 0.664 ± 0.009 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 3.182 ± 0.024 | 6.015 ± 0.015 | 5.495 ± 0.026 | 4.194 ± 0.013 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.592 ± 0.003 | 1.030 ± 0.003 | 1.722 ± 0.015 | 0.657 ± 0.007 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 3.210 ± 0.015 | 6.026 ± 0.013 | 9.502 ± 0.057 | 4.095 ± 0.048 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 12.834 ± 0.052 | 17.881 ± 0.089 | 18.643 ± 0.152 | 15.462 ± 0.027 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 87.285 ± 1.104 | 114.754 ± 1.716 | 134.720 ± 1.954 | 106.332 ± 0.489 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 12.633 ± 0.053 | 17.725 ± 0.115 | 15.936 ± 0.244 | 15.518 ± 0.155 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 84.240 ± 0.265 | 113.143 ± 1.169 | 107.884 ± 1.999 | 112.502 ± 1.308 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.099 ± 0.009 | 0.042 ± 0.000 | 0.196 ± 0.004 | 0.012 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.101 ± 0.001 | 0.048 ± 0.001 | 0.200 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.096 ± 0.000 | 0.057 ± 0.001 | 0.213 ± 0.095 | 0.017 ± 0.006 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.104 ± 0.001 | 0.043 ± 0.001 | 0.193 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.097 ± 0.002 | 0.048 ± 0.000 | 0.202 ± 0.005 | 0.016 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.092 ± 0.000 | 0.058 ± 0.000 | 0.206 ± 0.006 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.302 ± 0.002 | 0.039 ± 0.000 | 0.275 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.305 ± 0.002 | 0.040 ± 0.000 | 0.271 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.270 ± 0.005 | 0.043 ± 0.000 | 0.275 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.282 ± 0.022 | 0.037 ± 0.000 | 0.255 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.285 ± 0.010 | 0.038 ± 0.000 | 0.256 ± 0.006 | 0.015 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.263 ± 0.002 | 0.043 ± 0.000 | 0.257 ± 0.004 | 0.016 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.302 ± 0.004 | 0.061 ± 0.000 | 0.216 ± 0.006 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.285 ± 0.002 | 0.064 ± 0.001 | 0.215 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.277 ± 0.004 | 0.071 ± 0.001 | 0.219 ± 0.004 | 0.018 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.314 ± 0.009 | 0.067 ± 0.000 | 0.246 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.288 ± 0.001 | 0.070 ± 0.000 | 0.247 ± 0.003 | 0.015 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.286 ± 0.004 | 0.078 ± 0.001 | 0.249 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.060 ± 0.001 | 0.028 ± 0.000 | 0.410 ± 0.007 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.064 ± 0.000 | 0.028 ± 0.000 | 0.410 ± 0.006 | 0.014 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.064 ± 0.000 | 0.030 ± 0.000 | 0.410 ± 0.005 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.073 ± 0.000 | 0.030 ± 0.000 | 0.246 ± 0.005 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.076 ± 0.000 | 0.031 ± 0.004 | 0.246 ± 0.003 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.079 ± 0.001 | 0.033 ± 0.000 | 0.246 ± 0.004 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.077 ± 0.001 | 0.026 ± 0.000 | 0.265 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.079 ± 0.000 | 0.030 ± 0.000 | 0.270 ± 0.005 | 0.017 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.088 ± 0.001 | 0.042 ± 0.000 | 0.285 ± 0.003 | 0.019 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.055 ± 0.001 | 0.025 ± 0.001 | 0.213 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.056 ± 0.000 | 0.029 ± 0.001 | 0.216 ± 0.005 | 0.018 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.058 ± 0.000 | 0.041 ± 0.001 | 0.228 ± 0.002 | 0.020 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261229_183658/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261229_183658/run.yaml`
- Timestamp: `2026-12-29T18:36:58.134532+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261229_183658`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261229_183658/cpu_ops_t4_20261229_183658.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 6.838 ± 0.036 | 10.595 ± 0.054 | 7.181 ± 0.215 | 11.379 ± 0.382 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 33.143 ± 4.275 | 48.256 ± 0.185 | 41.512 ± 1.691 | 142.162 ± 60.387 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 6.799 ± 0.033 | 10.577 ± 0.049 | 5.975 ± 0.119 | 10.943 ± 1.093 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 33.296 ± 0.887 | 48.203 ± 0.497 | 30.722 ± 0.819 | 56.524 ± 5.641 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 5.738 ± 0.036 | 3.787 ± 0.041 | 7.137 ± 0.067 | 5.735 ± 1.791 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 36.862 ± 0.833 | 21.298 ± 0.108 | 47.331 ± 0.316 | 30.959 ± 6.054 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 5.749 ± 0.053 | 3.939 ± 0.023 | 3.588 ± 0.055 | 3.842 ± 0.720 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 36.964 ± 0.582 | 23.383 ± 0.670 | 24.362 ± 0.294 | 36.539 ± 1.115 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 8.740 ± 0.290 | 8.266 ± 0.051 | 4.792 ± 0.133 | 10.635 ± 1.016 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 48.567 ± 0.663 | 31.524 ± 0.186 | 33.593 ± 0.588 | 54.433 ± 11.850 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 8.496 ± 0.186 | 8.179 ± 0.069 | 5.150 ± 0.034 | 10.045 ± 0.715 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 48.557 ± 0.890 | 31.333 ± 0.237 | 32.797 ± 0.489 | 56.246 ± 24.115 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 0.587 ± 0.006 | 1.009 ± 0.002 | 5.983 ± 2.085 | 0.901 ± 0.394 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 2.320 ± 0.009 | 4.409 ± 5.075 | 2.952 ± 0.022 | 3.801 ± 0.059 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.627 ± 0.012 | 1.062 ± 0.020 | 1.230 ± 0.010 | 0.965 ± 0.035 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 2.330 ± 0.011 | 4.417 ± 0.044 | 4.744 ± 0.093 | 3.752 ± 0.133 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 14.385 ± 0.065 | 19.668 ± 0.469 | 16.499 ± 0.205 | 18.321 ± 1.881 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 82.235 ± 0.755 | 109.387 ± 0.361 | 93.218 ± 8.219 | 105.068 ± 7.553 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 14.318 ± 0.132 | 19.500 ± 0.176 | 14.674 ± 1.079 | 19.079 ± 2.010 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 80.495 ± 0.362 | 108.227 ± 2.148 | 81.278 ± 1.067 | 103.433 ± 12.032 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.089 ± 0.003 | 0.041 ± 0.000 | 0.195 ± 0.004 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.096 ± 0.000 | 0.047 ± 0.000 | 0.201 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.098 ± 0.000 | 0.056 ± 0.000 | 0.207 ± 0.004 | 0.018 ± 0.002 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.089 ± 0.000 | 0.043 ± 0.000 | 0.193 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.093 ± 0.000 | 0.048 ± 0.001 | 0.199 ± 0.004 | 0.016 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.095 ± 0.001 | 0.058 ± 0.001 | 0.203 ± 0.004 | 0.019 ± 0.002 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.276 ± 0.013 | 0.038 ± 0.000 | 0.379 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.289 ± 0.002 | 0.040 ± 0.000 | 0.374 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.231 ± 0.001 | 0.044 ± 0.003 | 0.378 ± 0.004 | 0.020 ± 0.002 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.274 ± 0.001 | 0.037 ± 0.000 | 0.333 ± 0.008 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.285 ± 0.003 | 0.037 ± 0.000 | 0.332 ± 0.008 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.242 ± 0.006 | 0.043 ± 0.000 | 0.336 ± 0.008 | 0.018 ± 0.003 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.292 ± 0.001 | 0.061 ± 0.000 | 0.287 ± 0.004 | 0.013 ± 0.003 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.280 ± 0.001 | 0.064 ± 0.000 | 0.283 ± 0.004 | 0.016 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.251 ± 0.001 | 0.071 ± 0.000 | 0.287 ± 0.007 | 0.021 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.302 ± 0.001 | 0.067 ± 0.000 | 0.314 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.322 ± 0.002 | 0.070 ± 0.000 | 0.315 ± 0.009 | 0.016 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.274 ± 0.002 | 0.079 ± 0.001 | 0.318 ± 0.008 | 0.018 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.052 ± 0.000 | 0.029 ± 0.000 | 0.411 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.062 ± 0.000 | 0.029 ± 0.000 | 0.412 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.061 ± 0.002 | 0.031 ± 0.000 | 0.409 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.065 ± 0.000 | 0.031 ± 0.000 | 0.245 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.075 ± 0.001 | 0.031 ± 0.001 | 0.248 ± 0.006 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.073 ± 0.000 | 0.033 ± 0.000 | 0.246 ± 0.004 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.066 ± 0.001 | 0.026 ± 0.000 | 0.262 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.074 ± 0.002 | 0.031 ± 0.000 | 0.270 ± 0.002 | 0.019 ± 0.002 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.078 ± 0.004 | 0.042 ± 0.000 | 0.283 ± 0.005 | 0.026 ± 0.006 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.048 ± 0.000 | 0.024 ± 0.000 | 0.214 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.053 ± 0.000 | 0.029 ± 0.000 | 0.219 ± 0.003 | 0.019 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.061 ± 0.001 | 0.041 ± 0.000 | 0.227 ± 0.004 | 0.026 ± 0.006 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
