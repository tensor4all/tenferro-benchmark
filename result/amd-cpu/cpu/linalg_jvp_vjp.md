# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `5e76f604ed0b43923dbf3ee8aac410ceab682b51`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261206_175217/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261206_175217/run.yaml`
- Timestamp: `2026-12-06T17:52:17.155795+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261206_175217`.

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261206_175217/cpu_ops_t1_20261206_175217.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 16.669 ± 0.028 | 12.214 ± 0.107 | 10.294 ± 0.160 | 9.015 ± 0.073 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 88.999 ± 0.617 | 65.312 ± 0.270 | 65.900 ± 0.628 | 57.295 ± 0.372 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 9.326 ± 0.093 | 12.229 ± 0.046 | 8.441 ± 0.194 | 9.012 ± 0.068 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 54.427 ± 0.480 | 65.719 ± 0.208 | 51.888 ± 0.539 | 57.368 ± 0.566 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 9.368 ± 0.213 | 4.776 ± 0.016 | 12.405 ± 0.229 | 4.381 ± 0.025 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 70.109 ± 0.720 | 33.798 ± 0.941 | 80.913 ± 1.636 | 31.849 ± 0.433 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 8.542 ± 0.053 | 5.092 ± 0.188 | 5.413 ± 0.163 | 4.293 ± 0.043 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 68.178 ± 0.337 | 38.806 ± 0.888 | 42.380 ± 0.414 | 32.350 ± 1.343 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 14.215 ± 0.590 | 8.153 ± 0.148 | 7.263 ± 0.061 | 7.075 ± 0.029 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 105.971 ± 1.176 | 57.820 ± 0.372 | 51.722 ± 0.829 | 47.700 ± 0.401 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 11.135 ± 0.148 | 8.074 ± 0.094 | 7.343 ± 0.199 | 7.184 ± 0.047 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 91.492 ± 0.795 | 57.215 ± 0.835 | 51.337 ± 0.701 | 53.092 ± 0.266 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 1.260 ± 0.007 | 1.070 ± 0.007 | 1.230 ± 0.027 | 0.668 ± 0.006 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 6.676 ± 0.057 | 6.248 ± 0.207 | 5.509 ± 0.056 | 4.131 ± 0.035 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.723 ± 0.006 | 1.099 ± 0.008 | 1.706 ± 0.024 | 0.679 ± 0.006 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 3.495 ± 0.024 | 6.293 ± 0.071 | 9.392 ± 0.049 | 4.078 ± 0.031 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 27.574 ± 0.217 | 20.346 ± 0.101 | 20.870 ± 0.176 | 15.667 ± 0.944 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 178.106 ± 0.611 | 131.027 ± 0.584 | 133.525 ± 0.652 | 107.150 ± 0.556 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 14.425 ± 0.162 | 20.187 ± 0.071 | 16.011 ± 0.108 | 15.547 ± 0.060 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 93.463 ± 0.241 | 128.233 ± 1.688 | 105.832 ± 0.661 | 113.144 ± 1.237 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.163 ± 0.005 | 0.033 ± 0.001 | 0.190 ± 0.003 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.174 ± 0.003 | 0.039 ± 0.008 | 0.195 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.187 ± 0.002 | 0.049 ± 0.007 | 0.205 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.094 ± 0.001 | 0.033 ± 0.000 | 0.193 ± 0.002 | 0.012 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.099 ± 0.001 | 0.040 ± 0.001 | 0.195 ± 0.003 | 0.015 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.107 ± 0.001 | 0.050 ± 0.000 | 0.201 ± 0.002 | 0.014 ± 0.003 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.313 ± 0.003 | 0.031 ± 0.000 | 0.269 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.319 ± 0.006 | 0.031 ± 0.001 | 0.265 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.328 ± 0.002 | 0.035 ± 0.000 | 0.270 ± 0.003 | 0.022 ± 0.003 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.171 ± 0.001 | 0.029 ± 0.000 | 0.252 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.173 ± 0.001 | 0.030 ± 0.000 | 0.251 ± 0.005 | 0.015 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.182 ± 0.004 | 0.034 ± 0.000 | 0.254 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.348 ± 0.003 | 0.050 ± 0.000 | 0.212 ± 0.006 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.356 ± 0.005 | 0.052 ± 0.001 | 0.211 ± 0.003 | 0.014 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.366 ± 0.003 | 0.058 ± 0.000 | 0.214 ± 0.006 | 0.017 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.168 ± 0.002 | 0.054 ± 0.000 | 0.243 ± 0.007 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.172 ± 0.027 | 0.056 ± 0.000 | 0.242 ± 0.003 | 0.015 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.178 ± 0.001 | 0.062 ± 0.000 | 0.245 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.143 ± 0.001 | 0.027 ± 0.001 | 0.400 ± 0.004 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.145 ± 0.001 | 0.028 ± 0.002 | 0.399 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.149 ± 0.003 | 0.030 ± 0.000 | 0.401 ± 0.008 | 0.016 ± 0.008 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.099 ± 0.001 | 0.028 ± 0.000 | 0.241 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.101 ± 0.001 | 0.028 ± 0.001 | 0.240 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.102 ± 0.002 | 0.031 ± 0.001 | 0.241 ± 0.004 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.139 ± 0.002 | 0.020 ± 0.000 | 0.256 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.146 ± 0.001 | 0.024 ± 0.000 | 0.261 ± 0.003 | 0.017 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.165 ± 0.000 | 0.038 ± 0.000 | 0.275 ± 0.007 | 0.019 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.085 ± 0.001 | 0.019 ± 0.000 | 0.210 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.088 ± 0.001 | 0.024 ± 0.001 | 0.215 ± 0.004 | 0.017 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.100 ± 0.001 | 0.037 ± 0.000 | 0.225 ± 0.003 | 0.019 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261206_183317/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261206_183317/run.yaml`
- Timestamp: `2026-12-06T18:33:17.588474+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261206_183317`.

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261206_183317/cpu_ops_t4_20261206_183317.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 18.217 ± 0.130 | 14.552 ± 0.033 | 7.212 ± 0.193 | 9.742 ± 1.348 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 88.388 ± 0.094 | 64.093 ± 0.202 | 42.606 ± 1.012 | 57.326 ± 4.118 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 11.004 ± 0.106 | 14.541 ± 0.022 | 5.980 ± 0.132 | 9.220 ± 0.858 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 49.174 ± 0.176 | 63.523 ± 0.230 | 30.479 ± 1.962 | 54.641 ± 7.890 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 6.979 ± 0.120 | 3.845 ± 0.012 | 8.524 ± 0.089 | 5.292 ± 2.784 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 39.059 ± 0.451 | 21.096 ± 0.341 | 50.383 ± 1.123 | 35.019 ± 5.739 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 6.024 ± 0.034 | 3.936 ± 0.009 | 3.676 ± 0.034 | 4.753 ± 0.807 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 36.349 ± 0.514 | 23.142 ± 0.848 | 24.458 ± 0.216 | 33.969 ± 0.989 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 12.865 ± 0.090 | 9.106 ± 0.016 | 5.038 ± 1.554 | 9.984 ± 2.562 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 56.931 ± 0.870 | 33.195 ± 0.342 | 33.791 ± 0.318 | 51.953 ± 12.602 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 9.045 ± 0.191 | 9.108 ± 0.062 | 5.281 ± 0.059 | 10.990 ± 3.306 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 47.356 ± 0.807 | 32.910 ± 0.605 | 34.004 ± 0.699 | 51.854 ± 7.484 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.414 ± 0.009 | 1.227 ± 0.008 | 1.130 ± 4.854 | 0.996 ± 0.516 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 5.199 ± 0.039 | 4.943 ± 0.075 | 3.023 ± 0.534 | 3.837 ± 0.072 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.846 ± 0.008 | 1.247 ± 0.003 | 1.263 ± 0.038 | 0.968 ± 0.019 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 2.868 ± 0.087 | 5.015 ± 0.122 | 4.748 ± 0.046 | 3.722 ± 0.024 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 29.251 ± 0.255 | 22.119 ± 0.110 | 16.557 ± 0.122 | 16.492 ± 0.625 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 174.203 ± 0.215 | 125.289 ± 0.250 | 94.074 ± 1.817 | 104.951 ± 4.727 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 16.565 ± 0.236 | 22.062 ± 0.212 | 14.721 ± 0.091 | 19.026 ± 2.406 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 89.067 ± 0.777 | 124.177 ± 0.133 | 83.392 ± 0.481 | 104.933 ± 6.442 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.175 ± 0.001 | 0.044 ± 0.001 | 0.194 ± 0.039 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.183 ± 0.001 | 0.049 ± 0.000 | 0.196 ± 0.004 | 0.015 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.198 ± 0.005 | 0.061 ± 0.001 | 0.203 ± 0.003 | 0.019 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.106 ± 0.001 | 0.044 ± 0.000 | 0.187 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.112 ± 0.002 | 0.050 ± 0.000 | 0.194 ± 0.003 | 0.017 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.120 ± 0.001 | 0.061 ± 0.001 | 0.200 ± 0.004 | 0.020 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.346 ± 0.013 | 0.043 ± 0.001 | 0.378 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.355 ± 0.001 | 0.043 ± 0.000 | 0.375 ± 0.005 | 0.015 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.358 ± 0.001 | 0.048 ± 0.001 | 0.373 ± 0.005 | 0.021 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.204 ± 0.002 | 0.040 ± 0.000 | 0.329 ± 0.008 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.209 ± 0.010 | 0.041 ± 0.000 | 0.329 ± 0.005 | 0.016 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.216 ± 0.004 | 0.046 ± 0.000 | 0.333 ± 0.009 | 0.019 ± 0.003 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.375 ± 0.004 | 0.066 ± 0.001 | 0.285 ± 0.005 | 0.013 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.382 ± 0.001 | 0.067 ± 0.000 | 0.281 ± 0.003 | 0.016 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.393 ± 0.003 | 0.075 ± 0.000 | 0.286 ± 0.068 | 0.021 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.198 ± 0.002 | 0.070 ± 0.000 | 0.313 ± 0.007 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.200 ± 0.002 | 0.071 ± 0.000 | 0.310 ± 0.003 | 0.016 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.210 ± 0.001 | 0.078 ± 0.000 | 0.315 ± 0.008 | 0.018 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.155 ± 0.002 | 0.037 ± 0.000 | 0.402 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.155 ± 0.001 | 0.037 ± 0.000 | 0.401 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.158 ± 0.001 | 0.040 ± 0.000 | 0.402 ± 0.007 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.113 ± 0.003 | 0.037 ± 0.000 | 0.238 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.112 ± 0.001 | 0.038 ± 0.000 | 0.240 ± 0.003 | 0.016 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.117 ± 0.005 | 0.040 ± 0.001 | 0.240 ± 0.004 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.148 ± 0.003 | 0.026 ± 0.000 | 0.258 ± 0.006 | 0.013 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.155 ± 0.003 | 0.031 ± 0.001 | 0.262 ± 0.004 | 0.019 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.172 ± 0.002 | 0.044 ± 0.000 | 0.278 ± 0.003 | 0.032 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.095 ± 0.001 | 0.026 ± 0.000 | 0.207 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.099 ± 0.002 | 0.030 ± 0.001 | 0.213 ± 0.004 | 0.019 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.109 ± 0.001 | 0.043 ± 0.000 | 0.226 ± 0.003 | 0.032 ± 0.006 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
