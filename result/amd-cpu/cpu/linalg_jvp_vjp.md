# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`
- Benchmark commit: `e2e5dceeba8716fff613ceea5392ebd4fa73bd31`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261129_175215/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261129_175215/run.yaml`
- Timestamp: `2026-11-29T17:52:15.773272+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261129_175215`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261129_175215/cpu_ops_t1_20261129_175215.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 16.650 ± 0.135 | 12.121 ± 0.051 | 10.754 ± 0.501 | 9.302 ± 0.048 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 91.026 ± 0.847 | 66.965 ± 0.273 | 69.400 ± 0.757 | 58.541 ± 0.502 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 9.361 ± 0.092 | 12.452 ± 0.046 | 8.877 ± 0.138 | 8.990 ± 0.030 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 55.653 ± 0.456 | 66.903 ± 0.291 | 55.090 ± 1.209 | 58.127 ± 0.219 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 9.701 ± 0.084 | 4.794 ± 0.029 | 13.219 ± 0.137 | 4.479 ± 0.152 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 72.240 ± 0.774 | 34.680 ± 0.634 | 84.045 ± 2.591 | 32.569 ± 0.759 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 8.866 ± 0.349 | 5.065 ± 0.106 | 5.810 ± 0.156 | 4.489 ± 0.073 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 70.673 ± 1.190 | 39.657 ± 0.245 | 42.925 ± 0.343 | 34.002 ± 0.788 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 15.455 ± 0.357 | 8.325 ± 0.030 | 7.572 ± 0.114 | 7.222 ± 0.046 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 109.246 ± 1.663 | 58.975 ± 0.917 | 54.404 ± 0.527 | 47.453 ± 1.761 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 11.992 ± 0.392 | 8.205 ± 0.042 | 7.614 ± 2.397 | 7.393 ± 0.322 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 92.880 ± 4.609 | 59.369 ± 0.346 | 54.535 ± 0.839 | 55.590 ± 0.825 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 1.316 ± 0.017 | 1.094 ± 0.015 | 1.276 ± 0.041 | 0.697 ± 0.013 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 7.042 ± 0.110 | 6.627 ± 0.133 | 5.851 ± 1.115 | 4.162 ± 0.032 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.725 ± 0.017 | 1.093 ± 0.009 | 1.766 ± 0.046 | 0.698 ± 0.023 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 3.683 ± 0.172 | 6.330 ± 0.127 | 9.663 ± 0.114 | 4.014 ± 0.067 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 28.327 ± 0.201 | 21.104 ± 0.606 | 19.083 ± 0.181 | 15.902 ± 0.132 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 180.115 ± 0.643 | 133.091 ± 0.819 | 142.531 ± 1.572 | 111.897 ± 0.849 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 15.123 ± 0.250 | 20.703 ± 0.341 | 16.383 ± 0.266 | 15.513 ± 0.034 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 98.259 ± 3.621 | 131.552 ± 0.314 | 115.570 ± 0.704 | 120.218 ± 1.321 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.254 ± 0.004 | 0.033 ± 0.001 | 0.194 ± 0.004 | 0.012 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.262 ± 0.001 | 0.039 ± 0.001 | 0.198 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.276 ± 0.002 | 0.048 ± 0.000 | 0.205 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.095 ± 0.001 | 0.035 ± 0.001 | 0.191 ± 0.005 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.102 ± 0.002 | 0.040 ± 0.000 | 0.197 ± 0.003 | 0.016 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.108 ± 0.003 | 0.050 ± 0.001 | 0.201 ± 0.005 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.688 ± 0.004 | 0.034 ± 0.000 | 0.272 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.690 ± 0.007 | 0.034 ± 0.005 | 0.270 ± 0.007 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.712 ± 0.006 | 0.037 ± 0.001 | 0.273 ± 0.005 | 0.015 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.178 ± 0.005 | 0.031 ± 0.000 | 0.254 ± 0.004 | 0.014 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.177 ± 0.001 | 0.033 ± 0.000 | 0.254 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.183 ± 0.004 | 0.036 ± 0.000 | 0.258 ± 0.008 | 0.015 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.809 ± 0.012 | 0.052 ± 0.001 | 0.218 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.813 ± 0.006 | 0.053 ± 0.000 | 0.213 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.822 ± 0.008 | 0.059 ± 0.000 | 0.217 ± 0.005 | 0.017 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.172 ± 0.001 | 0.056 ± 0.000 | 0.244 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.172 ± 0.002 | 0.057 ± 0.000 | 0.245 ± 0.006 | 0.015 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.178 ± 0.002 | 0.063 ± 0.001 | 0.248 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.195 ± 0.004 | 0.027 ± 0.000 | 0.409 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.200 ± 0.008 | 0.028 ± 0.000 | 0.404 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.207 ± 0.008 | 0.031 ± 0.001 | 0.414 ± 0.011 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.102 ± 0.001 | 0.028 ± 0.001 | 0.242 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.101 ± 0.001 | 0.029 ± 0.000 | 0.242 ± 0.003 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.107 ± 0.002 | 0.031 ± 0.001 | 0.244 ± 0.005 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.226 ± 0.002 | 0.021 ± 0.000 | 0.265 ± 0.011 | 0.013 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.227 ± 0.001 | 0.026 ± 0.000 | 0.267 ± 0.006 | 0.018 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.245 ± 0.003 | 0.037 ± 0.000 | 0.282 ± 0.014 | 0.019 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.090 ± 0.001 | 0.021 ± 0.001 | 0.210 ± 0.009 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.092 ± 0.001 | 0.025 ± 0.000 | 0.218 ± 0.005 | 0.018 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.099 ± 0.001 | 0.038 ± 0.000 | 0.232 ± 0.006 | 0.019 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261129_183253/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261129_183253/run.yaml`
- Timestamp: `2026-11-29T18:32:53.207142+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261129_183253`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261129_183253/cpu_ops_t4_20261129_183253.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 18.090 ± 0.076 | 14.866 ± 0.256 | 7.264 ± 0.185 | 10.375 ± 0.654 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 91.004 ± 0.555 | 66.256 ± 0.297 | 42.733 ± 2.016 | 58.081 ± 34.646 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 10.864 ± 0.078 | 15.124 ± 0.099 | 6.216 ± 0.042 | 11.766 ± 0.296 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 50.380 ± 0.663 | 66.489 ± 0.317 | 31.223 ± 0.526 | 129.064 ± 26.819 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 8.101 ± 0.072 | 3.957 ± 0.030 | 9.052 ± 0.617 | 5.979 ± 1.596 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 41.026 ± 0.189 | 21.677 ± 0.203 | 47.374 ± 0.801 | 28.027 ± 5.248 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 6.310 ± 0.033 | 4.096 ± 0.045 | 3.646 ± 0.022 | 5.268 ± 0.560 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 37.273 ± 0.257 | 23.863 ± 0.445 | 24.206 ± 0.159 | 36.302 ± 2.020 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 13.535 ± 0.105 | 9.505 ± 0.080 | 4.832 ± 0.101 | 9.711 ± 0.995 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 58.586 ± 0.510 | 34.322 ± 0.396 | 33.918 ± 0.511 | 45.030 ± 11.099 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 9.433 ± 0.323 | 9.387 ± 0.255 | 5.316 ± 0.090 | 10.821 ± 0.764 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 49.052 ± 1.353 | 34.626 ± 0.282 | 32.623 ± 0.921 | 58.962 ± 17.195 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.492 ± 0.014 | 1.231 ± 0.015 | 3.379 ± 3.024 | 0.943 ± 0.037 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 5.359 ± 0.200 | 5.110 ± 0.146 | 3.083 ± 0.084 | 3.872 ± 0.098 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.857 ± 0.006 | 1.236 ± 0.008 | 1.259 ± 0.062 | 1.015 ± 0.012 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 2.979 ± 0.082 | 5.133 ± 0.326 | 4.786 ± 0.053 | 3.805 ± 0.226 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 30.600 ± 0.218 | 23.097 ± 0.169 | 17.014 ± 0.072 | 16.672 ± 0.813 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 178.024 ± 0.314 | 128.991 ± 0.670 | 93.777 ± 2.516 | 106.082 ± 13.345 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 16.830 ± 0.390 | 23.176 ± 0.139 | 15.387 ± 0.235 | 17.230 ± 1.621 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 91.680 ± 1.089 | 128.170 ± 0.778 | 82.505 ± 1.819 | 115.783 ± 10.165 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.264 ± 0.004 | 0.045 ± 0.001 | 0.196 ± 0.004 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.272 ± 0.002 | 0.050 ± 0.000 | 0.198 ± 0.002 | 0.015 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.289 ± 0.006 | 0.060 ± 0.001 | 0.207 ± 0.003 | 0.019 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.111 ± 0.004 | 0.045 ± 0.000 | 0.191 ± 0.006 | 0.012 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.115 ± 0.003 | 0.051 ± 0.001 | 0.201 ± 0.003 | 0.017 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.122 ± 0.001 | 0.061 ± 0.000 | 0.207 ± 0.005 | 0.020 ± 0.002 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.733 ± 0.009 | 0.045 ± 0.000 | 0.384 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.724 ± 0.032 | 0.046 ± 0.000 | 0.376 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.730 ± 0.005 | 0.048 ± 0.000 | 0.381 ± 0.003 | 0.021 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.209 ± 0.009 | 0.041 ± 0.000 | 0.334 ± 0.013 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.214 ± 0.002 | 0.043 ± 0.001 | 0.337 ± 0.009 | 0.016 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.214 ± 0.004 | 0.046 ± 0.001 | 0.338 ± 0.004 | 0.019 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.826 ± 0.008 | 0.069 ± 0.001 | 0.285 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.859 ± 0.033 | 0.071 ± 0.002 | 0.282 ± 0.004 | 0.016 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.868 ± 0.002 | 0.077 ± 0.001 | 0.287 ± 0.004 | 0.022 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.205 ± 0.005 | 0.072 ± 0.001 | 0.317 ± 0.009 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.205 ± 0.002 | 0.073 ± 0.001 | 0.314 ± 0.010 | 0.016 ± 0.002 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.214 ± 0.003 | 0.081 ± 0.003 | 0.319 ± 0.006 | 0.019 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.209 ± 0.003 | 0.037 ± 0.000 | 0.402 ± 0.006 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.209 ± 0.004 | 0.037 ± 0.000 | 0.407 ± 0.006 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.212 ± 0.005 | 0.039 ± 0.001 | 0.418 ± 0.086 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.113 ± 0.003 | 0.038 ± 0.000 | 0.243 ± 0.005 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.115 ± 0.000 | 0.038 ± 0.000 | 0.247 ± 0.003 | 0.015 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.115 ± 0.002 | 0.040 ± 0.001 | 0.246 ± 0.005 | 0.016 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.229 ± 0.003 | 0.027 ± 0.001 | 0.263 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.240 ± 0.002 | 0.031 ± 0.000 | 0.267 ± 0.002 | 0.018 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.261 ± 0.007 | 0.044 ± 0.000 | 0.283 ± 0.002 | 0.032 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.096 ± 0.002 | 0.026 ± 0.001 | 0.210 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.100 ± 0.004 | 0.031 ± 0.000 | 0.219 ± 0.004 | 0.019 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.111 ± 0.001 | 0.043 ± 0.000 | 0.230 ± 0.005 | 0.032 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
