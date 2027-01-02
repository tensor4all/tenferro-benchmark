# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`
- Benchmark commit: `5801b6a7516d4afaa3a56efd90d3704561a2b885`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20270102_175231/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20270102_175231/run.yaml`
- Timestamp: `2027-01-02T17:52:31.209319+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20270102_175231`.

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


- CSV: `data/results/amd-cpu/cpu/einsum/20270102_175231/cpu_ops_t1_20270102_175231.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 5.340 ± 0.049 | 8.104 ± 0.231 | 10.340 ± 0.117 | 8.978 ± 0.056 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 35.088 ± 0.353 | 49.522 ± 0.289 | 66.109 ± 0.298 | 56.899 ± 1.118 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 5.317 ± 0.043 | 8.047 ± 0.270 | 8.508 ± 0.130 | 9.059 ± 0.161 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 34.335 ± 0.088 | 49.528 ± 0.061 | 52.049 ± 0.440 | 56.824 ± 0.559 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 8.737 ± 0.061 | 4.839 ± 0.040 | 12.500 ± 0.349 | 4.453 ± 0.090 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 67.104 ± 0.578 | 34.379 ± 0.120 | 79.668 ± 0.253 | 31.481 ± 0.160 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 8.836 ± 0.151 | 5.099 ± 0.048 | 5.458 ± 0.046 | 4.393 ± 0.026 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 67.594 ± 0.694 | 38.339 ± 0.586 | 42.513 ± 0.570 | 32.553 ± 0.623 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 10.968 ± 0.201 | 7.367 ± 0.109 | 7.354 ± 0.071 | 7.138 ± 0.080 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 89.172 ± 1.736 | 52.020 ± 0.299 | 51.618 ± 0.426 | 48.076 ± 2.121 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 10.892 ± 0.097 | 7.373 ± 0.081 | 7.409 ± 0.057 | 7.296 ± 0.053 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 88.525 ± 1.419 | 51.433 ± 0.188 | 51.382 ± 0.514 | 53.944 ± 0.353 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.580 ± 0.010 | 1.016 ± 0.004 | 1.246 ± 0.022 | 0.673 ± 0.018 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 3.170 ± 0.007 | 6.085 ± 0.109 | 5.462 ± 0.032 | 4.226 ± 0.055 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.602 ± 0.006 | 1.042 ± 0.016 | 1.719 ± 0.031 | 0.668 ± 0.005 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 3.140 ± 0.056 | 5.994 ± 0.059 | 9.392 ± 0.220 | 4.162 ± 0.100 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 13.148 ± 0.210 | 18.517 ± 0.214 | 20.954 ± 0.191 | 15.642 ± 0.220 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 88.346 ± 0.178 | 116.787 ± 2.459 | 134.964 ± 0.456 | 106.418 ± 0.429 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 12.536 ± 0.190 | 18.334 ± 0.023 | 15.982 ± 0.273 | 15.816 ± 0.351 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 85.239 ± 0.684 | 113.387 ± 0.597 | 107.726 ± 0.399 | 113.524 ± 1.109 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.087 ± 0.003 | 0.043 ± 0.001 | 0.196 ± 0.004 | 0.012 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.099 ± 0.001 | 0.047 ± 0.001 | 0.201 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.093 ± 0.001 | 0.056 ± 0.001 | 0.207 ± 0.004 | 0.018 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.084 ± 0.001 | 0.045 ± 0.001 | 0.195 ± 0.006 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.095 ± 0.002 | 0.048 ± 0.002 | 0.199 ± 0.006 | 0.015 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.090 ± 0.001 | 0.058 ± 0.002 | 0.204 ± 0.003 | 0.019 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.252 ± 0.005 | 0.041 ± 0.000 | 0.276 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.257 ± 0.002 | 0.039 ± 0.000 | 0.275 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.237 ± 0.003 | 0.043 ± 0.000 | 0.276 ± 0.005 | 0.023 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.252 ± 0.002 | 0.039 ± 0.001 | 0.258 ± 0.007 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.260 ± 0.007 | 0.038 ± 0.000 | 0.258 ± 0.006 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.233 ± 0.003 | 0.043 ± 0.001 | 0.257 ± 0.003 | 0.023 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.272 ± 0.004 | 0.060 ± 0.000 | 0.218 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.283 ± 0.002 | 0.063 ± 0.001 | 0.219 ± 0.009 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.261 ± 0.003 | 0.071 ± 0.001 | 0.221 ± 0.005 | 0.018 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.278 ± 0.000 | 0.072 ± 0.001 | 0.244 ± 0.006 | 0.012 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.295 ± 0.005 | 0.070 ± 0.001 | 0.245 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.260 ± 0.005 | 0.078 ± 0.001 | 0.251 ± 0.007 | 0.016 ± 0.002 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.054 ± 0.001 | 0.029 ± 0.001 | 0.408 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.064 ± 0.002 | 0.028 ± 0.001 | 0.411 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.063 ± 0.001 | 0.030 ± 0.000 | 0.411 ± 0.006 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.067 ± 0.000 | 0.031 ± 0.000 | 0.244 ± 0.005 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.079 ± 0.002 | 0.029 ± 0.001 | 0.247 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.077 ± 0.001 | 0.032 ± 0.000 | 0.247 ± 0.003 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.067 ± 0.001 | 0.025 ± 0.000 | 0.264 ± 0.009 | 0.013 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.076 ± 0.001 | 0.030 ± 0.000 | 0.270 ± 0.003 | 0.017 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.080 ± 0.002 | 0.041 ± 0.000 | 0.289 ± 0.011 | 0.019 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.050 ± 0.001 | 0.024 ± 0.000 | 0.211 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.055 ± 0.001 | 0.029 ± 0.000 | 0.217 ± 0.001 | 0.017 ± 0.003 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.059 ± 0.000 | 0.041 ± 0.001 | 0.230 ± 0.005 | 0.019 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20270102_183636/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20270102_183636/run.yaml`
- Timestamp: `2027-01-02T18:36:36.410434+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20270102_183636`.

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


- CSV: `data/results/amd-cpu/cpu/einsum/20270102_183636/cpu_ops_t4_20270102_183636.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 6.893 ± 0.084 | 10.482 ± 0.012 | 7.202 ± 0.188 | 11.279 ± 0.085 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 33.797 ± 0.155 | 48.683 ± 0.342 | 41.825 ± 1.897 | 50.756 ± 7.834 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 6.850 ± 0.076 | 10.501 ± 0.019 | 6.110 ± 0.035 | 9.931 ± 1.512 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 33.520 ± 0.229 | 48.838 ± 0.334 | 30.265 ± 1.175 | 49.026 ± 10.398 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 5.845 ± 0.056 | 3.762 ± 0.046 | 7.378 ± 0.257 | 6.986 ± 3.665 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 37.861 ± 0.708 | 21.471 ± 0.353 | 49.988 ± 1.509 | 35.444 ± 2.356 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 5.804 ± 0.038 | 3.929 ± 0.032 | 3.717 ± 0.059 | 3.942 ± 4.784 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 37.727 ± 0.599 | 23.514 ± 0.520 | 24.067 ± 0.297 | 37.157 ± 3.424 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 8.436 ± 0.177 | 8.217 ± 0.058 | 4.925 ± 0.136 | 8.031 ± 1.014 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 48.459 ± 1.845 | 31.398 ± 0.464 | 33.431 ± 0.063 | 52.953 ± 13.333 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 8.568 ± 0.045 | 8.100 ± 0.091 | 5.377 ± 0.066 | 10.419 ± 2.542 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 48.411 ± 1.834 | 30.921 ± 0.717 | 33.416 ± 0.812 | 54.163 ± 5.296 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 0.614 ± 0.009 | 1.008 ± 0.006 | 1.082 ± 0.045 | 0.899 ± 0.119 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 2.435 ± 0.008 | 4.436 ± 0.032 | 3.007 ± 0.090 | 3.799 ± 0.054 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.648 ± 0.057 | 1.051 ± 0.003 | 1.268 ± 0.009 | 0.957 ± 0.030 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 2.421 ± 0.083 | 4.481 ± 0.025 | 4.731 ± 0.022 | 3.696 ± 0.029 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 14.736 ± 0.079 | 19.511 ± 0.064 | 16.368 ± 0.040 | 16.351 ± 2.513 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 83.639 ± 0.700 | 112.140 ± 0.329 | 93.126 ± 1.208 | 105.979 ± 8.683 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 14.502 ± 0.122 | 19.444 ± 0.106 | 14.573 ± 0.078 | 16.517 ± 0.811 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 82.222 ± 0.307 | 110.343 ± 0.255 | 235.180 ± 55.003 | 110.024 ± 7.586 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.097 ± 0.001 | 0.043 ± 0.001 | 0.194 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.087 ± 0.002 | 0.049 ± 0.001 | 0.197 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.091 ± 0.001 | 0.058 ± 0.000 | 0.205 ± 0.002 | 0.016 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.091 ± 0.002 | 0.061 ± 0.014 | 0.191 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.083 ± 0.000 | 0.050 ± 0.000 | 0.196 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.087 ± 0.002 | 0.058 ± 0.001 | 0.201 ± 0.004 | 0.018 ± 0.002 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.275 ± 0.006 | 0.041 ± 0.000 | 0.382 ± 0.012 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.220 ± 0.002 | 0.042 ± 0.001 | 0.371 ± 0.007 | 0.015 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.233 ± 0.002 | 0.045 ± 0.000 | 0.376 ± 0.003 | 0.021 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.274 ± 0.001 | 0.040 ± 0.000 | 0.332 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.216 ± 0.005 | 0.040 ± 0.000 | 0.327 ± 0.006 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.229 ± 0.001 | 0.045 ± 0.000 | 0.331 ± 0.002 | 0.019 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.296 ± 0.001 | 0.062 ± 0.001 | 0.286 ± 0.009 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.241 ± 0.002 | 0.065 ± 0.001 | 0.279 ± 0.006 | 0.015 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.252 ± 0.003 | 0.073 ± 0.000 | 0.279 ± 0.004 | 0.021 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.311 ± 0.004 | 0.069 ± 0.002 | 0.313 ± 0.008 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.246 ± 0.004 | 0.072 ± 0.001 | 0.312 ± 0.002 | 0.015 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.252 ± 0.005 | 0.080 ± 0.001 | 0.312 ± 0.010 | 0.019 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.060 ± 0.001 | 0.028 ± 0.000 | 0.408 ± 0.007 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.057 ± 0.000 | 0.029 ± 0.000 | 0.406 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.058 ± 0.001 | 0.031 ± 0.000 | 0.405 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.073 ± 0.001 | 0.031 ± 0.000 | 0.241 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.069 ± 0.000 | 0.031 ± 0.000 | 0.243 ± 0.003 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.071 ± 0.001 | 0.033 ± 0.000 | 0.242 ± 0.004 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.069 ± 0.002 | 0.027 ± 0.000 | 0.259 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.071 ± 0.000 | 0.032 ± 0.001 | 0.265 ± 0.003 | 0.018 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.076 ± 0.002 | 0.043 ± 0.001 | 0.279 ± 0.003 | 0.032 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.055 ± 0.001 | 0.025 ± 0.000 | 0.208 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.051 ± 0.000 | 0.030 ± 0.001 | 0.214 ± 0.003 | 0.018 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.058 ± 0.001 | 0.042 ± 0.000 | 0.224 ± 0.004 | 0.031 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
