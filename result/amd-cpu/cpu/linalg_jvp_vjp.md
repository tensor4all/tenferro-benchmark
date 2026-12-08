# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `e10c636d662fe57c4b0cb80a6a6b269401a478d2`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261208_175212/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261208_175212/run.yaml`
- Timestamp: `2026-12-08T17:52:12.103845+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261208_175212`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `Intel(R) Xeon(R) 6975P-C`
- Vendor: `GenuineIntel`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1018-aws-x86_64-with-glibc2.39`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261208_175212/cpu_ops_t1_20261208_175212.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 10.950 ± 0.129 | 8.387 ± 0.085 | 4.868 ± 0.059 | 6.095 ± 0.067 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 56.596 ± 0.393 | 41.990 ± 0.360 | 28.443 ± 0.374 | 37.457 ± 0.256 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 5.953 ± 0.057 | 8.260 ± 0.035 | 4.017 ± 0.033 | 5.955 ± 0.055 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 35.925 ± 0.141 | 41.936 ± 0.107 | 22.128 ± 0.231 | 37.413 ± 0.413 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 5.543 ± 0.052 | 2.971 ± 0.035 | 4.181 ± 0.033 | 4.114 ± 0.020 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 39.692 ± 0.323 | 18.842 ± 0.041 | 34.544 ± 0.453 | 28.032 ± 0.160 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 5.031 ± 0.116 | 2.990 ± 0.036 | 2.813 ± 0.068 | 4.145 ± 0.063 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 38.057 ± 0.284 | 22.613 ± 0.248 | 18.506 ± 0.047 | 29.376 ± 0.357 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 8.063 ± 0.111 | 4.989 ± 0.060 | 3.412 ± 0.030 | 5.522 ± 0.125 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 66.788 ± 0.429 | 35.361 ± 0.507 | 24.630 ± 0.155 | 33.689 ± 0.102 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 6.238 ± 0.081 | 4.891 ± 0.049 | 3.334 ± 0.041 | 5.326 ± 0.186 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 56.486 ± 0.981 | 34.623 ± 1.765 | 23.071 ± 0.553 | 38.841 ± 0.286 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.930 ± 0.019 | 0.726 ± 0.007 | 0.733 ± 0.009 | 0.531 ± 0.009 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 4.543 ± 0.043 | 4.149 ± 0.057 | 2.883 ± 0.024 | 3.069 ± 0.036 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.530 ± 0.008 | 0.708 ± 0.006 | 0.896 ± 0.032 | 0.559 ± 0.017 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 2.495 ± 0.057 | 4.090 ± 0.034 | 4.537 ± 0.042 | 3.057 ± 0.100 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 20.630 ± 0.091 | 15.601 ± 0.023 | 8.832 ± 0.104 | 10.119 ± 0.075 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 132.827 ± 1.967 | 99.491 ± 0.613 | 60.434 ± 0.628 | 68.814 ± 0.745 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 10.741 ± 0.122 | 15.513 ± 0.057 | 7.262 ± 0.161 | 10.080 ± 0.045 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 67.754 ± 0.260 | 94.759 ± 0.519 | 42.538 ± 0.233 | 74.808 ± 1.198 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.075 ± 0.001 | 0.015 ± 0.000 | 0.085 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.081 ± 0.001 | 0.017 ± 0.000 | 0.086 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.093 ± 0.001 | 0.024 ± 0.000 | 0.091 ± 0.002 | 0.015 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.032 ± 0.001 | 0.014 ± 0.000 | 0.079 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.034 ± 0.001 | 0.017 ± 0.000 | 0.081 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.041 ± 0.000 | 0.024 ± 0.000 | 0.085 ± 0.000 | 0.016 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.196 ± 0.002 | 0.019 ± 0.000 | 0.131 ± 0.003 | 0.009 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.200 ± 0.002 | 0.019 ± 0.000 | 0.128 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.220 ± 0.005 | 0.022 ± 0.000 | 0.131 ± 0.002 | 0.019 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.079 ± 0.003 | 0.017 ± 0.000 | 0.111 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.081 ± 0.004 | 0.017 ± 0.000 | 0.111 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.094 ± 0.001 | 0.021 ± 0.000 | 0.113 ± 0.002 | 0.018 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.219 ± 0.001 | 0.024 ± 0.000 | 0.098 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.225 ± 0.002 | 0.025 ± 0.000 | 0.097 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.240 ± 0.002 | 0.029 ± 0.000 | 0.099 ± 0.001 | 0.018 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.073 ± 0.000 | 0.023 ± 0.000 | 0.105 ± 0.004 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.075 ± 0.002 | 0.024 ± 0.000 | 0.105 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.085 ± 0.001 | 0.028 ± 0.000 | 0.106 ± 0.001 | 0.016 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.064 ± 0.001 | 0.016 ± 0.000 | 0.206 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.065 ± 0.001 | 0.016 ± 0.000 | 0.207 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.067 ± 0.001 | 0.016 ± 0.000 | 0.209 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.039 ± 0.001 | 0.015 ± 0.000 | 0.101 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.038 ± 0.000 | 0.016 ± 0.000 | 0.101 ± 0.000 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.039 ± 0.001 | 0.016 ± 0.000 | 0.101 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.062 ± 0.000 | 0.011 ± 0.000 | 0.121 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.068 ± 0.001 | 0.014 ± 0.000 | 0.124 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.086 ± 0.000 | 0.025 ± 0.000 | 0.135 ± 0.002 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.031 ± 0.002 | 0.010 ± 0.000 | 0.086 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.034 ± 0.002 | 0.014 ± 0.000 | 0.089 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.045 ± 0.001 | 0.024 ± 0.000 | 0.096 ± 0.002 | 0.015 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261208_182044/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261208_182044/run.yaml`
- Timestamp: `2026-12-08T18:20:44.093635+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261208_182044`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `Intel(R) Xeon(R) 6975P-C`
- Vendor: `GenuineIntel`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1018-aws-x86_64-with-glibc2.39`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261208_182044/cpu_ops_t4_20261208_182044.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 12.804 ± 0.195 | 9.294 ± 0.107 | 7.069 ± 3.222 | 7.410 ± 0.282 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 39.872 ± 0.291 | 34.508 ± 0.145 | 20.600 ± 0.425 | 37.913 ± 0.487 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 6.590 ± 0.044 | 9.150 ± 0.183 | 3.630 ± 0.144 | 8.980 ± 1.988 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 23.211 ± 0.440 | 34.456 ± 0.189 | 14.842 ± 0.424 | 37.847 ± 2.748 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 4.975 ± 0.082 | 2.863 ± 0.005 | 2.904 ± 0.062 | 4.391 ± 0.931 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 26.888 ± 0.290 | 14.672 ± 0.194 | 20.859 ± 0.199 | 29.017 ± 2.146 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 4.144 ± 0.029 | 2.891 ± 0.089 | 2.110 ± 0.041 | 4.568 ± 1.641 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 23.630 ± 0.339 | 15.758 ± 0.127 | 11.464 ± 0.237 | 28.835 ± 3.923 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 6.581 ± 0.027 | 4.290 ± 0.032 | 2.540 ± 0.072 | 7.984 ± 1.999 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 39.252 ± 0.579 | 23.611 ± 0.193 | 13.831 ± 0.272 | 40.917 ± 5.253 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 4.907 ± 0.027 | 4.274 ± 0.128 | 2.510 ± 0.104 | 7.506 ± 0.247 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 32.278 ± 0.191 | 22.822 ± 0.060 | 13.284 ± 0.234 | 41.416 ± 2.753 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.212 ± 0.006 | 0.964 ± 0.006 | 1.672 ± 0.999 | 0.749 ± 0.248 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 4.154 ± 0.034 | 4.015 ± 0.040 | 2.032 ± 0.035 | 3.037 ± 0.103 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.684 ± 0.006 | 0.995 ± 0.027 | 0.812 ± 0.021 | 0.733 ± 0.326 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 2.294 ± 0.075 | 3.978 ± 0.045 | 2.971 ± 0.045 | 2.757 ± 0.045 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 22.225 ± 0.314 | 16.183 ± 0.079 | 8.021 ± 0.067 | 11.983 ± 1.000 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 99.203 ± 5.710 | 78.664 ± 0.425 | 45.462 ± 1.132 | 71.110 ± 7.995 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 11.414 ± 0.285 | 16.390 ± 0.041 | 7.229 ± 0.177 | 11.809 ± 0.351 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 50.595 ± 0.659 | 77.992 ± 0.795 | 34.580 ± 0.313 | 71.001 ± 6.340 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.082 ± 0.001 | 0.019 ± 0.000 | 0.085 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.086 ± 0.002 | 0.021 ± 0.000 | 0.087 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.097 ± 0.000 | 0.028 ± 0.000 | 0.091 ± 0.002 | 0.015 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.037 ± 0.001 | 0.018 ± 0.000 | 0.078 ± 0.000 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.039 ± 0.000 | 0.020 ± 0.000 | 0.081 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.046 ± 0.000 | 0.028 ± 0.001 | 0.083 ± 0.002 | 0.015 ± 0.002 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.216 ± 0.003 | 0.023 ± 0.000 | 0.173 ± 0.006 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.217 ± 0.002 | 0.023 ± 0.000 | 0.170 ± 0.005 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.236 ± 0.004 | 0.027 ± 0.001 | 0.171 ± 0.003 | 0.016 ± 0.002 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.093 ± 0.001 | 0.021 ± 0.000 | 0.135 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.093 ± 0.001 | 0.021 ± 0.000 | 0.136 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.106 ± 0.001 | 0.025 ± 0.000 | 0.136 ± 0.001 | 0.016 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.234 ± 0.001 | 0.030 ± 0.000 | 0.123 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.245 ± 0.002 | 0.031 ± 0.000 | 0.121 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.254 ± 0.002 | 0.036 ± 0.000 | 0.123 ± 0.002 | 0.017 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.087 ± 0.000 | 0.029 ± 0.000 | 0.124 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.088 ± 0.001 | 0.030 ± 0.000 | 0.126 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.099 ± 0.001 | 0.035 ± 0.000 | 0.126 ± 0.002 | 0.015 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.069 ± 0.000 | 0.019 ± 0.000 | 0.207 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.070 ± 0.000 | 0.019 ± 0.000 | 0.209 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.072 ± 0.001 | 0.020 ± 0.000 | 0.210 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.043 ± 0.000 | 0.019 ± 0.000 | 0.099 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.043 ± 0.000 | 0.019 ± 0.000 | 0.101 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.044 ± 0.001 | 0.020 ± 0.000 | 0.100 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.067 ± 0.001 | 0.013 ± 0.000 | 0.120 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.073 ± 0.001 | 0.017 ± 0.000 | 0.126 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.091 ± 0.001 | 0.028 ± 0.000 | 0.136 ± 0.001 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.036 ± 0.000 | 0.013 ± 0.000 | 0.085 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.038 ± 0.001 | 0.016 ± 0.000 | 0.089 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.049 ± 0.001 | 0.027 ± 0.001 | 0.095 ± 0.001 | 0.016 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
