# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `49b6e33dc56a0fc77a55c4131e836f8be4182755`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261201_175407/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261201_175407/run.yaml`
- Timestamp: `2026-12-01T17:54:07.825379+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261201_175407`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz`
- Vendor: `GenuineIntel`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261201_175407/cpu_ops_t1_20261201_175407.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 17.203 ± 1.263 | 13.463 ± 0.266 | 7.935 ± 0.219 | 9.526 ± 0.118 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 89.201 ± 1.211 | 68.943 ± 0.301 | 46.510 ± 0.499 | 59.990 ± 0.652 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 9.599 ± 0.180 | 13.501 ± 0.350 | 6.740 ± 0.131 | 9.601 ± 0.225 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 53.937 ± 0.309 | 69.356 ± 0.726 | 38.226 ± 3.583 | 59.823 ± 0.946 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 8.325 ± 0.420 | 4.328 ± 0.090 | 6.013 ± 0.248 | 7.389 ± 0.295 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 57.091 ± 0.874 | 28.312 ± 1.154 | 50.446 ± 2.046 | 48.281 ± 0.584 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 7.834 ± 0.352 | 4.567 ± 0.049 | 3.630 ± 0.128 | 7.170 ± 0.243 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 53.685 ± 0.865 | 32.898 ± 0.344 | 28.116 ± 0.551 | 48.288 ± 1.440 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 12.415 ± 0.387 | 7.515 ± 0.086 | 5.128 ± 0.188 | 9.286 ± 0.247 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 91.473 ± 1.556 | 51.562 ± 0.229 | 34.580 ± 0.298 | 55.237 ± 0.302 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 9.647 ± 0.583 | 7.174 ± 0.215 | 4.784 ± 0.097 | 9.050 ± 0.305 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 76.810 ± 1.420 | 49.842 ± 0.625 | 33.207 ± 0.626 | 61.975 ± 0.575 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 1.459 ± 0.045 | 1.080 ± 0.010 | 1.067 ± 0.054 | 0.809 ± 0.034 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 7.093 ± 0.311 | 6.508 ± 0.186 | 4.612 ± 0.504 | 5.251 ± 0.195 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.874 ± 0.017 | 1.123 ± 0.009 | 1.370 ± 0.045 | 0.882 ± 0.058 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 3.701 ± 0.205 | 6.212 ± 0.072 | 7.367 ± 0.148 | 4.779 ± 0.104 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 32.934 ± 0.726 | 26.249 ± 0.766 | 13.767 ± 0.077 | 15.851 ± 0.386 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 203.133 ± 1.086 | 156.460 ± 2.200 | 99.367 ± 0.741 | 105.427 ± 1.227 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 17.211 ± 0.167 | 25.835 ± 0.703 | 11.535 ± 0.445 | 15.796 ± 0.266 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 103.565 ± 0.370 | 153.506 ± 0.749 | 76.537 ± 2.160 | 111.106 ± 0.995 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.146 ± 0.004 | 0.026 ± 0.000 | 0.166 ± 0.005 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.154 ± 0.002 | 0.030 ± 0.000 | 0.171 ± 0.005 | 0.014 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.193 ± 0.016 | 0.048 ± 0.002 | 0.177 ± 0.006 | 0.020 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.075 ± 0.002 | 0.027 ± 0.000 | 0.157 ± 0.005 | 0.012 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.080 ± 0.002 | 0.030 ± 0.001 | 0.161 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.101 ± 0.005 | 0.049 ± 0.001 | 0.166 ± 0.003 | 0.020 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.322 ± 0.004 | 0.028 ± 0.000 | 0.255 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.331 ± 0.003 | 0.028 ± 0.000 | 0.249 ± 0.001 | 0.014 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.401 ± 0.007 | 0.038 ± 0.000 | 0.276 ± 0.019 | 0.023 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.154 ± 0.002 | 0.026 ± 0.000 | 0.218 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.155 ± 0.001 | 0.027 ± 0.000 | 0.218 ± 0.006 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.194 ± 0.006 | 0.037 ± 0.000 | 0.221 ± 0.009 | 0.022 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.353 ± 0.005 | 0.040 ± 0.000 | 0.191 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.365 ± 0.004 | 0.041 ± 0.000 | 0.192 ± 0.008 | 0.015 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.433 ± 0.018 | 0.057 ± 0.000 | 0.193 ± 0.005 | 0.022 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.150 ± 0.009 | 0.042 ± 0.000 | 0.206 ± 0.004 | 0.013 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.152 ± 0.005 | 0.044 ± 0.000 | 0.212 ± 0.003 | 0.015 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.189 ± 0.003 | 0.062 ± 0.002 | 0.224 ± 0.009 | 0.018 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.128 ± 0.002 | 0.024 ± 0.000 | 0.360 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.130 ± 0.004 | 0.024 ± 0.000 | 0.361 ± 0.006 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.133 ± 0.001 | 0.026 ± 0.000 | 0.362 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.080 ± 0.001 | 0.025 ± 0.001 | 0.193 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.084 ± 0.001 | 0.025 ± 0.000 | 0.194 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.087 ± 0.002 | 0.026 ± 0.000 | 0.195 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.123 ± 0.003 | 0.018 ± 0.000 | 0.236 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.131 ± 0.001 | 0.022 ± 0.000 | 0.246 ± 0.005 | 0.018 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.166 ± 0.008 | 0.042 ± 0.001 | 0.275 ± 0.006 | 0.025 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.071 ± 0.002 | 0.017 ± 0.000 | 0.174 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.076 ± 0.004 | 0.022 ± 0.000 | 0.185 ± 0.005 | 0.018 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.099 ± 0.003 | 0.042 ± 0.001 | 0.192 ± 0.005 | 0.027 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261201_183057/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261201_183057/run.yaml`
- Timestamp: `2026-12-01T18:30:57.320211+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261201_183057`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz`
- Vendor: `GenuineIntel`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261201_183057/cpu_ops_t4_20261201_183057.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 19.949 ± 0.861 | 14.716 ± 0.088 | 6.380 ± 0.642 | 13.123 ± 1.081 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 65.957 ± 4.567 | 54.439 ± 2.221 | 29.522 ± 1.131 | 63.156 ± 7.286 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 10.492 ± 0.230 | 14.770 ± 0.504 | 5.590 ± 0.227 | 13.625 ± 0.398 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 36.637 ± 0.730 | 53.820 ± 0.724 | 24.909 ± 0.698 | 63.766 ± 0.483 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 6.835 ± 0.165 | 3.923 ± 0.058 | 6.702 ± 0.345 | 8.721 ± 0.649 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 35.109 ± 0.526 | 20.132 ± 1.410 | 30.366 ± 0.944 | 45.966 ± 3.702 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 5.653 ± 0.079 | 3.881 ± 0.069 | 3.784 ± 0.254 | 9.232 ± 2.082 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 32.257 ± 1.533 | 21.102 ± 0.641 | 16.389 ± 0.406 | 37.371 ± 5.132 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 9.505 ± 0.934 | 6.209 ± 0.061 | 4.049 ± 0.166 | 10.689 ± 4.324 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 52.131 ± 0.458 | 33.390 ± 1.294 | 25.094 ± 1.238 | 63.568 ± 16.590 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 7.107 ± 0.251 | 6.088 ± 0.092 | 4.567 ± 0.336 | 11.896 ± 2.705 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 41.855 ± 0.220 | 32.277 ± 1.530 | 22.963 ± 0.908 | 59.847 ± 15.149 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.570 ± 0.017 | 1.232 ± 0.012 | 2.661 ± 0.491 | 1.554 ± 0.206 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 5.493 ± 0.162 | 5.190 ± 0.072 | 2.935 ± 1.188 | 5.819 ± 0.579 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.931 ± 0.015 | 1.312 ± 0.534 | 1.599 ± 0.024 | 1.655 ± 0.235 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 3.063 ± 0.141 | 5.045 ± 0.221 | 4.913 ± 1.200 | 5.369 ± 0.381 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 35.094 ± 0.224 | 25.547 ± 0.874 | 15.927 ± 0.618 | 18.245 ± 4.026 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 139.401 ± 1.929 | 108.360 ± 5.842 | 69.765 ± 1.162 | 110.170 ± 6.611 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 18.348 ± 0.111 | 25.553 ± 0.319 | 11.946 ± 3.038 | 18.052 ± 1.412 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 71.520 ± 1.922 | 106.499 ± 1.278 | 54.881 ± 2.865 | 112.186 ± 4.358 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.154 ± 0.002 | 0.033 ± 0.000 | 0.168 ± 0.037 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.165 ± 0.001 | 0.037 ± 0.000 | 0.174 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.208 ± 0.004 | 0.055 ± 0.002 | 0.178 ± 0.006 | 0.021 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.082 ± 0.002 | 0.032 ± 0.000 | 0.157 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.089 ± 0.000 | 0.037 ± 0.001 | 0.165 ± 0.003 | 0.016 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.112 ± 0.002 | 0.056 ± 0.003 | 0.168 ± 0.005 | 0.021 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.349 ± 0.003 | 0.034 ± 0.000 | 0.329 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.357 ± 0.006 | 0.035 ± 0.000 | 0.325 ± 0.011 | 0.015 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.415 ± 0.022 | 0.045 ± 0.002 | 0.328 ± 0.007 | 0.023 ± 0.003 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.171 ± 0.003 | 0.032 ± 0.000 | 0.261 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.177 ± 0.002 | 0.033 ± 0.000 | 0.263 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.214 ± 0.006 | 0.042 ± 0.002 | 0.262 ± 0.005 | 0.022 ± 0.002 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.379 ± 0.007 | 0.049 ± 0.000 | 0.240 ± 0.046 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.386 ± 0.001 | 0.050 ± 0.000 | 0.237 ± 0.005 | 0.016 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.452 ± 0.012 | 0.067 ± 0.002 | 0.239 ± 0.005 | 0.024 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.168 ± 0.000 | 0.051 ± 0.001 | 0.247 ± 0.005 | 0.013 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.173 ± 0.002 | 0.052 ± 0.000 | 0.248 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.208 ± 0.008 | 0.071 ± 0.003 | 0.255 ± 0.007 | 0.021 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.133 ± 0.003 | 0.029 ± 0.000 | 0.358 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.136 ± 0.004 | 0.030 ± 0.000 | 0.364 ± 0.006 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.141 ± 0.001 | 0.031 ± 0.000 | 0.363 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.087 ± 0.002 | 0.029 ± 0.000 | 0.198 ± 0.006 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.089 ± 0.003 | 0.030 ± 0.000 | 0.197 ± 0.003 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.092 ± 0.005 | 0.031 ± 0.000 | 0.200 ± 0.002 | 0.016 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.127 ± 0.003 | 0.021 ± 0.000 | 0.240 ± 0.007 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.138 ± 0.004 | 0.026 ± 0.000 | 0.249 ± 0.005 | 0.018 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.176 ± 0.006 | 0.046 ± 0.001 | 0.271 ± 0.005 | 0.030 ± 0.004 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.076 ± 0.006 | 0.020 ± 0.000 | 0.178 ± 0.006 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.079 ± 0.001 | 0.025 ± 0.000 | 0.182 ± 0.004 | 0.018 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.104 ± 0.001 | 0.044 ± 0.001 | 0.192 ± 0.004 | 0.029 ± 0.004 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
