# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`
- Benchmark commit: `6e6851d0da6a3e7654af4a07ca83da778bb94ee8`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20270101_175208/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20270101_175208/run.yaml`
- Timestamp: `2027-01-01T17:52:08.588631+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20270101_175208`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20270101_175208/cpu_ops_t1_20270101_175208.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 2.206 ± 0.014 | 3.693 ± 0.058 | 6.224 ± 0.026 | 4.684 ± 0.086 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 13.308 ± 0.112 | 19.999 ± 0.119 | 40.692 ± 0.515 | 29.276 ± 0.863 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 2.799 ± 0.756 | 3.738 ± 0.007 | 5.054 ± 0.012 | 4.877 ± 0.020 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 13.097 ± 0.081 | 19.754 ± 0.074 | 31.836 ± 1.415 | 28.798 ± 0.656 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 3.266 ± 1.567 | 1.932 ± 0.014 | 7.866 ± 0.018 | 2.668 ± 0.013 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 23.207 ± 0.061 | 12.234 ± 0.127 | 52.273 ± 0.779 | 18.181 ± 0.063 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 3.251 ± 0.009 | 2.318 ± 0.613 | 3.283 ± 0.012 | 2.573 ± 0.020 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 23.219 ± 0.505 | 12.946 ± 0.132 | 24.712 ± 0.124 | 17.627 ± 0.045 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 3.777 ± 0.039 | 2.786 ± 0.022 | 4.825 ± 0.038 | 3.593 ± 0.014 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 28.371 ± 0.551 | 17.608 ± 0.076 | 33.910 ± 1.255 | 24.431 ± 0.042 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 3.765 ± 0.007 | 2.713 ± 0.027 | 4.677 ± 0.031 | 3.612 ± 0.014 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 27.945 ± 0.125 | 17.326 ± 0.246 | 33.840 ± 0.429 | 26.302 ± 0.447 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.234 ± 0.001 | 0.575 ± 0.008 | 0.625 ± 0.012 | 0.339 ± 0.001 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 1.178 ± 0.002 | 2.256 ± 0.005 | 3.236 ± 0.021 | 2.360 ± 0.051 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.232 ± 0.004 | 0.561 ± 0.006 | 0.891 ± 0.025 | 0.357 ± 0.017 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 1.180 ± 0.012 | 2.239 ± 0.021 | 5.584 ± 0.017 | 2.363 ± 0.016 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 5.181 ± 0.015 | 8.622 ± 0.105 | 13.739 ± 0.061 | 8.593 ± 0.015 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 34.376 ± 0.352 | 50.187 ± 0.291 | 83.492 ± 2.049 | 56.389 ± 1.102 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 5.175 ± 0.024 | 8.319 ± 0.161 | 9.881 ± 0.076 | 8.634 ± 0.081 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 33.819 ± 0.199 | 49.402 ± 0.563 | 63.974 ± 0.947 | 62.204 ± 1.999 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.031 ± 0.000 | 0.014 ± 0.000 | 0.058 ± 0.001 | 0.005 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.031 ± 0.000 | 0.017 ± 0.000 | 0.061 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.035 ± 0.001 | 0.020 ± 0.000 | 0.064 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.029 ± 0.000 | 0.013 ± 0.000 | 0.049 ± 0.001 | 0.006 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.031 ± 0.001 | 0.015 ± 0.000 | 0.051 ± 0.001 | 0.007 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.033 ± 0.000 | 0.020 ± 0.000 | 0.055 ± 0.003 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.101 ± 0.000 | 0.018 ± 0.000 | 0.096 ± 0.003 | 0.006 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.101 ± 0.001 | 0.018 ± 0.000 | 0.101 ± 0.013 | 0.006 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.101 ± 0.001 | 0.020 ± 0.000 | 0.100 ± 0.003 | 0.011 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.104 ± 0.001 | 0.016 ± 0.000 | 0.074 ± 0.000 | 0.006 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.099 ± 0.001 | 0.017 ± 0.000 | 0.077 ± 0.002 | 0.007 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.101 ± 0.000 | 0.018 ± 0.000 | 0.081 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.109 ± 0.000 | 0.022 ± 0.000 | 0.068 ± 0.001 | 0.006 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.106 ± 0.001 | 0.024 ± 0.000 | 0.067 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.112 ± 0.001 | 0.025 ± 0.000 | 0.068 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.110 ± 0.000 | 0.022 ± 0.000 | 0.070 ± 0.002 | 0.006 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.107 ± 0.001 | 0.023 ± 0.000 | 0.069 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.110 ± 0.001 | 0.025 ± 0.000 | 0.071 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.020 ± 0.000 | 0.012 ± 0.000 | 0.155 ± 0.002 | 0.006 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.022 ± 0.000 | 0.012 ± 0.000 | 0.157 ± 0.002 | 0.006 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.025 ± 0.000 | 0.013 ± 0.000 | 0.161 ± 0.004 | 0.006 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.023 ± 0.000 | 0.011 ± 0.000 | 0.065 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.024 ± 0.000 | 0.011 ± 0.000 | 0.067 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.027 ± 0.000 | 0.012 ± 0.000 | 0.068 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.023 ± 0.000 | 0.011 ± 0.000 | 0.089 ± 0.005 | 0.006 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.024 ± 0.000 | 0.013 ± 0.000 | 0.093 ± 0.019 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.030 ± 0.001 | 0.019 ± 0.000 | 0.101 ± 0.003 | 0.011 ± 0.005 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.017 ± 0.000 | 0.009 ± 0.000 | 0.054 ± 0.001 | 0.006 ± 0.003 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.017 ± 0.000 | 0.012 ± 0.000 | 0.057 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.023 ± 0.000 | 0.018 ± 0.000 | 0.061 ± 0.001 | 0.012 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20270101_182026/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20270101_182026/run.yaml`
- Timestamp: `2027-01-01T18:20:26.582352+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20270101_182026`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20270101_182026/cpu_ops_t4_20270101_182026.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 2.533 ± 0.007 | 4.302 ± 0.012 | 4.182 ± 0.036 | 6.036 ± 0.111 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 8.594 ± 0.053 | 15.014 ± 0.053 | 25.339 ± 0.398 | 25.227 ± 1.416 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 2.517 ± 0.023 | 4.290 ± 0.022 | 3.393 ± 0.024 | 6.010 ± 0.164 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 8.524 ± 0.050 | 14.885 ± 0.347 | 17.269 ± 0.529 | 24.416 ± 5.756 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 2.357 ± 0.149 | 1.520 ± 0.017 | 5.205 ± 0.083 | 3.345 ± 0.507 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 14.410 ± 0.126 | 8.343 ± 0.033 | 35.798 ± 14.088 | 18.547 ± 0.652 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 2.439 ± 0.064 | 1.565 ± 0.007 | 2.591 ± 0.042 | 2.694 ± 0.444 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 14.284 ± 0.095 | 8.675 ± 0.221 | 14.867 ± 0.157 | 13.989 ± 6.005 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 2.809 ± 0.027 | 2.270 ± 0.147 | 2.892 ± 0.061 | 5.987 ± 1.072 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 17.745 ± 0.178 | 12.319 ± 0.087 | 20.988 ± 0.227 | 25.667 ± 1.899 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 2.697 ± 0.037 | 2.426 ± 0.098 | 3.383 ± 0.244 | 5.366 ± 1.991 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 17.574 ± 0.130 | 12.091 ± 0.062 | 20.429 ± 0.178 | 26.139 ± 3.709 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 0.255 ± 0.004 | 0.417 ± 0.005 | 0.532 ± 2.970 | 0.432 ± 0.012 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 0.929 ± 0.011 | 1.683 ± 0.013 | 4.441 ± 2.990 | 1.591 ± 0.043 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.263 ± 0.015 | 0.429 ± 0.002 | 0.764 ± 0.131 | 0.468 ± 0.007 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 0.921 ± 0.025 | 1.676 ± 0.010 | 2.666 ± 0.037 | 1.753 ± 0.025 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 5.702 ± 0.029 | 8.935 ± 0.006 | 9.937 ± 0.187 | 9.722 ± 0.247 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 22.318 ± 0.122 | 37.685 ± 0.191 | 57.529 ± 0.710 | 61.896 ± 3.791 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 5.665 ± 0.051 | 8.921 ± 0.086 | 8.939 ± 0.149 | 9.986 ± 4.046 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 22.066 ± 0.676 | 36.386 ± 0.240 | 49.334 ± 0.573 | 55.790 ± 3.987 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.031 ± 0.000 | 0.014 ± 0.000 | 0.060 ± 0.002 | 0.005 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.031 ± 0.000 | 0.017 ± 0.000 | 0.059 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.034 ± 0.000 | 0.020 ± 0.000 | 0.061 ± 0.001 | 0.008 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.029 ± 0.000 | 0.013 ± 0.000 | 0.048 ± 0.001 | 0.006 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.029 ± 0.000 | 0.015 ± 0.000 | 0.049 ± 0.014 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.032 ± 0.000 | 0.019 ± 0.000 | 0.052 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.102 ± 0.000 | 0.018 ± 0.000 | 0.145 ± 0.002 | 0.006 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.096 ± 0.000 | 0.018 ± 0.000 | 0.145 ± 0.005 | 0.007 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.102 ± 0.001 | 0.019 ± 0.000 | 0.147 ± 0.002 | 0.012 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.104 ± 0.005 | 0.016 ± 0.000 | 0.111 ± 0.001 | 0.006 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.096 ± 0.000 | 0.017 ± 0.000 | 0.117 ± 0.002 | 0.007 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.101 ± 0.001 | 0.018 ± 0.000 | 0.112 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.109 ± 0.000 | 0.022 ± 0.001 | 0.098 ± 0.001 | 0.006 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.103 ± 0.001 | 0.023 ± 0.000 | 0.098 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.109 ± 0.002 | 0.025 ± 0.000 | 0.102 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.110 ± 0.000 | 0.022 ± 0.000 | 0.105 ± 0.001 | 0.006 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.104 ± 0.000 | 0.023 ± 0.000 | 0.100 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.108 ± 0.002 | 0.025 ± 0.000 | 0.102 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.027 ± 0.009 | 0.012 ± 0.000 | 0.150 ± 0.001 | 0.006 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.023 ± 0.000 | 0.012 ± 0.000 | 0.154 ± 0.002 | 0.006 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.025 ± 0.000 | 0.013 ± 0.000 | 0.151 ± 0.018 | 0.006 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.023 ± 0.004 | 0.012 ± 0.000 | 0.064 ± 0.001 | 0.007 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.025 ± 0.000 | 0.011 ± 0.000 | 0.065 ± 0.000 | 0.007 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.027 ± 0.000 | 0.012 ± 0.000 | 0.065 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.023 ± 0.000 | 0.011 ± 0.000 | 0.089 ± 0.003 | 0.006 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.024 ± 0.000 | 0.013 ± 0.000 | 0.090 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.029 ± 0.000 | 0.019 ± 0.000 | 0.098 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.017 ± 0.000 | 0.009 ± 0.000 | 0.054 ± 0.001 | 0.006 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.017 ± 0.000 | 0.012 ± 0.000 | 0.056 ± 0.005 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.022 ± 0.000 | 0.018 ± 0.000 | 0.065 ± 0.001 | 0.014 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
