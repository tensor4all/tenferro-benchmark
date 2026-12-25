# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `465f0068bf3c6d5e659a7b5915639053cebb6cca`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261225_175224/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261225_175224/run.yaml`
- Timestamp: `2026-12-25T17:52:24.446812+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261225_175224`.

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261225_175224/cpu_ops_t1_20261225_175224.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 7.165 ± 0.060 | 5.571 ± 0.062 | 8.014 ± 0.062 | 5.928 ± 0.027 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 34.941 ± 0.438 | 27.660 ± 0.557 | 53.313 ± 1.146 | 35.510 ± 0.832 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 4.001 ± 0.029 | 5.576 ± 0.018 | 6.459 ± 0.068 | 5.843 ± 0.038 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 21.086 ± 0.218 | 28.119 ± 0.217 | 41.205 ± 0.932 | 35.771 ± 0.647 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 4.289 ± 0.027 | 2.555 ± 0.030 | 10.369 ± 0.186 | 3.242 ± 0.027 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 29.368 ± 0.241 | 16.404 ± 0.215 | 68.811 ± 1.713 | 22.103 ± 0.194 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 3.981 ± 0.041 | 2.735 ± 0.089 | 4.965 ± 0.039 | 3.174 ± 0.059 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 28.721 ± 0.404 | 18.053 ± 0.357 | 35.969 ± 0.288 | 22.627 ± 0.223 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 6.039 ± 0.039 | 3.963 ± 0.041 | 6.027 ± 0.092 | 4.522 ± 0.041 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 43.285 ± 0.612 | 26.889 ± 0.837 | 42.884 ± 0.230 | 30.445 ± 1.004 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 4.712 ± 0.078 | 3.897 ± 0.023 | 6.053 ± 0.258 | 4.411 ± 0.056 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 35.970 ± 0.602 | 26.571 ± 0.243 | 43.744 ± 0.598 | 33.369 ± 0.507 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.536 ± 0.012 | 0.517 ± 0.001 | 0.778 ± 0.030 | 0.423 ± 0.002 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 2.939 ± 0.029 | 2.847 ± 0.031 | 4.111 ± 0.150 | 2.897 ± 0.025 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.286 ± 0.002 | 0.526 ± 0.004 | 1.493 ± 0.024 | 0.440 ± 0.006 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 1.508 ± 0.051 | 2.807 ± 0.021 | 7.065 ± 0.171 | 2.837 ± 0.013 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 15.201 ± 0.116 | 11.732 ± 0.081 | 17.103 ± 0.213 | 10.338 ± 0.115 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 94.925 ± 0.512 | 74.198 ± 0.367 | 106.825 ± 1.965 | 72.037 ± 1.150 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 7.937 ± 0.095 | 11.790 ± 0.167 | 12.361 ± 0.153 | 10.197 ± 0.149 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 48.720 ± 0.214 | 73.263 ± 1.191 | 80.634 ± 1.255 | 77.163 ± 1.233 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.022 ± 0.000 | 0.014 ± 0.000 | 0.071 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.073 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.031 ± 0.000 | 0.020 ± 0.000 | 0.078 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.019 ± 0.000 | 0.012 ± 0.000 | 0.059 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.020 ± 0.000 | 0.014 ± 0.000 | 0.062 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.024 ± 0.000 | 0.019 ± 0.000 | 0.065 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.055 ± 0.000 | 0.017 ± 0.000 | 0.118 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.055 ± 0.001 | 0.018 ± 0.000 | 0.121 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.056 ± 0.001 | 0.019 ± 0.000 | 0.121 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.047 ± 0.000 | 0.016 ± 0.000 | 0.092 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.047 ± 0.000 | 0.016 ± 0.000 | 0.094 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.049 ± 0.001 | 0.018 ± 0.000 | 0.097 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.051 ± 0.000 | 0.022 ± 0.000 | 0.085 ± 0.003 | 0.008 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.052 ± 0.001 | 0.022 ± 0.000 | 0.085 ± 0.003 | 0.008 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.055 ± 0.001 | 0.025 ± 0.000 | 0.085 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.046 ± 0.000 | 0.023 ± 0.000 | 0.085 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.047 ± 0.000 | 0.022 ± 0.000 | 0.087 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.049 ± 0.002 | 0.025 ± 0.000 | 0.087 ± 0.001 | 0.009 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.024 ± 0.000 | 0.011 ± 0.000 | 0.187 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.023 ± 0.000 | 0.011 ± 0.000 | 0.191 ± 0.005 | 0.008 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.023 ± 0.000 | 0.012 ± 0.000 | 0.195 ± 0.006 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.020 ± 0.000 | 0.011 ± 0.000 | 0.081 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.019 ± 0.000 | 0.011 ± 0.000 | 0.083 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.020 ± 0.000 | 0.012 ± 0.000 | 0.083 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.021 ± 0.000 | 0.010 ± 0.000 | 0.105 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.024 ± 0.000 | 0.012 ± 0.000 | 0.113 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.035 ± 0.000 | 0.020 ± 0.000 | 0.123 ± 0.003 | 0.014 ± 0.002 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.017 ± 0.000 | 0.010 ± 0.000 | 0.067 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.019 ± 0.001 | 0.012 ± 0.000 | 0.069 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.024 ± 0.000 | 0.020 ± 0.000 | 0.078 ± 0.001 | 0.015 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261225_182430/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261225_182430/run.yaml`
- Timestamp: `2026-12-25T18:24:30.269949+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261225_182430`.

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261225_182430/cpu_ops_t4_20261225_182430.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 8.792 ± 0.072 | 6.830 ± 0.075 | 11.084 ± 6.954 | 7.474 ± 1.151 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 21.402 ± 0.255 | 19.536 ± 1.098 | 32.175 ± 1.468 | 35.676 ± 5.395 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 4.777 ± 0.056 | 6.710 ± 0.191 | 4.343 ± 0.110 | 6.941 ± 1.280 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 12.166 ± 0.316 | 19.022 ± 0.112 | 22.358 ± 1.053 | 35.930 ± 3.920 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 3.459 ± 0.016 | 2.085 ± 0.007 | 5.044 ± 0.061 | 4.127 ± 1.301 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 18.947 ± 0.170 | 10.725 ± 0.067 | 39.102 ± 8.500 | 21.974 ± 5.142 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 2.993 ± 0.049 | 2.182 ± 0.014 | 2.570 ± 0.049 | 4.471 ± 3.705 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 17.858 ± 0.310 | 11.886 ± 0.145 | 19.014 ± 0.372 | 18.661 ± 4.814 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 4.757 ± 0.084 | 3.206 ± 0.012 | 9.212 ± 3.007 | 6.568 ± 2.594 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 28.519 ± 0.538 | 17.808 ± 0.269 | 26.986 ± 1.164 | 35.970 ± 6.006 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 3.568 ± 0.033 | 3.165 ± 0.025 | 3.935 ± 0.316 | 7.991 ± 5.000 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 22.651 ± 0.329 | 17.617 ± 0.308 | 26.334 ± 0.408 | 33.631 ± 7.414 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 0.840 ± 0.034 | 0.551 ± 0.005 | 1.586 ± 0.083 | 0.596 ± 0.546 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 2.304 ± 0.003 | 2.281 ± 0.019 | 2.097 ± 0.051 | 2.128 ± 0.228 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.335 ± 0.005 | 0.545 ± 0.019 | 0.759 ± 1.582 | 0.613 ± 0.074 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 1.173 ± 0.017 | 2.233 ± 0.022 | 3.379 ± 0.086 | 2.317 ± 0.322 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 17.172 ± 0.159 | 13.335 ± 0.090 | 13.037 ± 0.078 | 12.445 ± 0.944 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 62.625 ± 1.458 | 49.454 ± 0.197 | 74.514 ± 1.534 | 73.440 ± 4.826 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 9.204 ± 0.056 | 13.241 ± 0.129 | 11.497 ± 1.037 | 12.411 ± 0.407 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 32.890 ± 0.322 | 49.455 ± 0.698 | 63.842 ± 2.219 | 79.191 ± 6.029 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.026 ± 0.000 | 0.017 ± 0.000 | 0.076 ± 0.003 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.028 ± 0.000 | 0.019 ± 0.001 | 0.079 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.035 ± 0.000 | 0.024 ± 0.000 | 0.080 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.022 ± 0.000 | 0.015 ± 0.000 | 0.064 ± 0.002 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.024 ± 0.000 | 0.017 ± 0.000 | 0.066 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.027 ± 0.001 | 0.022 ± 0.000 | 0.068 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.066 ± 0.001 | 0.023 ± 0.000 | 0.191 ± 0.003 | 0.008 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.068 ± 0.001 | 0.024 ± 0.000 | 0.192 ± 0.005 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.073 ± 0.000 | 0.024 ± 0.000 | 0.189 ± 0.021 | 0.015 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.058 ± 0.000 | 0.022 ± 0.000 | 0.144 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.059 ± 0.000 | 0.023 ± 0.000 | 0.145 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.062 ± 0.001 | 0.023 ± 0.000 | 0.143 ± 0.001 | 0.015 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.061 ± 0.001 | 0.028 ± 0.000 | 0.133 ± 0.005 | 0.008 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.063 ± 0.000 | 0.029 ± 0.000 | 0.130 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.069 ± 0.001 | 0.031 ± 0.001 | 0.128 ± 0.001 | 0.015 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.056 ± 0.001 | 0.028 ± 0.000 | 0.134 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.057 ± 0.001 | 0.029 ± 0.000 | 0.134 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.060 ± 0.000 | 0.031 ± 0.000 | 0.132 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.026 ± 0.000 | 0.014 ± 0.000 | 0.200 ± 0.006 | 0.008 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.026 ± 0.000 | 0.015 ± 0.000 | 0.198 ± 0.003 | 0.008 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.028 ± 0.000 | 0.015 ± 0.000 | 0.196 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.022 ± 0.000 | 0.015 ± 0.000 | 0.086 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.023 ± 0.000 | 0.015 ± 0.000 | 0.085 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.024 ± 0.000 | 0.016 ± 0.000 | 0.082 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.024 ± 0.000 | 0.014 ± 0.000 | 0.118 ± 0.003 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.028 ± 0.000 | 0.016 ± 0.000 | 0.119 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.040 ± 0.000 | 0.025 ± 0.000 | 0.126 ± 0.002 | 0.018 ± 0.002 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.020 ± 0.000 | 0.013 ± 0.000 | 0.070 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.022 ± 0.000 | 0.016 ± 0.000 | 0.073 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.028 ± 0.000 | 0.025 ± 0.000 | 0.079 ± 0.001 | 0.018 ± 0.002 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
