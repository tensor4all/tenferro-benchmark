# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`
- Benchmark commit: `67ff54bf243d39d5f3ff9253ded701fd1e06d6e1`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261230_175201/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261230_175201/run.yaml`
- Timestamp: `2026-12-30T17:52:01.364930+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261230_175201`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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
- Python platform: `Linux-7.0.0-1021-aws-x86_64-with-glibc2.39`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261230_175201/cpu_ops_t1_20261230_175201.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 3.529 ± 0.019 | 5.335 ± 0.203 | 4.903 ± 0.075 | 6.008 ± 0.125 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 19.823 ± 0.432 | 29.723 ± 0.306 | 29.250 ± 0.265 | 39.140 ± 0.406 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 3.446 ± 0.034 | 5.254 ± 0.066 | 4.084 ± 0.016 | 5.978 ± 0.084 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 19.695 ± 0.120 | 29.742 ± 0.160 | 22.919 ± 0.167 | 38.597 ± 0.230 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 5.107 ± 0.027 | 2.939 ± 0.025 | 4.178 ± 0.020 | 4.198 ± 0.049 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 38.476 ± 0.331 | 19.471 ± 0.054 | 36.253 ± 0.563 | 29.017 ± 0.315 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 5.087 ± 0.035 | 3.006 ± 0.027 | 2.465 ± 0.011 | 4.091 ± 0.058 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 38.684 ± 0.408 | 23.526 ± 0.423 | 19.791 ± 0.306 | 30.670 ± 0.344 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 6.052 ± 0.066 | 4.113 ± 0.045 | 3.431 ± 0.066 | 5.413 ± 0.152 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 55.424 ± 1.101 | 32.258 ± 0.584 | 23.796 ± 0.376 | 34.056 ± 0.616 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 5.949 ± 0.059 | 4.090 ± 0.017 | 3.359 ± 0.062 | 5.358 ± 0.122 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 54.285 ± 1.006 | 31.303 ± 0.149 | 23.637 ± 0.153 | 39.425 ± 0.414 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.403 ± 0.002 | 0.636 ± 0.014 | 0.724 ± 0.023 | 0.540 ± 0.011 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 1.906 ± 0.017 | 3.711 ± 0.027 | 2.970 ± 0.135 | 3.267 ± 0.093 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.415 ± 0.006 | 0.649 ± 0.006 | 1.099 ± 0.032 | 0.563 ± 0.010 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 1.869 ± 0.072 | 3.643 ± 0.092 | 4.534 ± 0.116 | 3.079 ± 0.085 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 8.918 ± 0.085 | 13.165 ± 0.015 | 8.908 ± 0.311 | 10.080 ± 0.115 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 65.230 ± 0.655 | 87.508 ± 1.257 | 61.398 ± 1.741 | 68.453 ± 0.433 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 8.789 ± 0.066 | 13.063 ± 0.048 | 7.186 ± 0.080 | 11.332 ± 0.078 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 58.803 ± 0.486 | 84.534 ± 0.301 | 45.303 ± 0.142 | 72.177 ± 1.141 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.356 ± 0.004 | 0.018 ± 0.000 | 0.085 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.192 ± 0.002 | 0.020 ± 0.000 | 0.086 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.171 ± 0.001 | 0.025 ± 0.001 | 0.091 ± 0.001 | 0.015 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.349 ± 0.002 | 0.016 ± 0.000 | 0.079 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.190 ± 0.001 | 0.019 ± 0.000 | 0.080 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.167 ± 0.002 | 0.024 ± 0.000 | 0.083 ± 0.001 | 0.016 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 1.214 ± 0.007 | 0.021 ± 0.000 | 0.131 ± 0.004 | 0.009 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.557 ± 0.004 | 0.022 ± 0.000 | 0.129 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.582 ± 0.006 | 0.023 ± 0.000 | 0.131 ± 0.001 | 0.018 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 1.183 ± 0.009 | 0.020 ± 0.000 | 0.111 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.521 ± 0.004 | 0.020 ± 0.000 | 0.110 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.536 ± 0.009 | 0.022 ± 0.000 | 0.111 ± 0.001 | 0.017 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 1.221 ± 0.007 | 0.027 ± 0.000 | 0.098 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.587 ± 0.004 | 0.028 ± 0.000 | 0.095 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.586 ± 0.004 | 0.031 ± 0.000 | 0.098 ± 0.002 | 0.017 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 1.217 ± 0.009 | 0.028 ± 0.000 | 0.104 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.562 ± 0.004 | 0.028 ± 0.000 | 0.104 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.552 ± 0.006 | 0.031 ± 0.001 | 0.105 ± 0.001 | 0.015 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.246 ± 0.001 | 0.015 ± 0.000 | 0.209 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.222 ± 0.001 | 0.015 ± 0.000 | 0.208 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.190 ± 0.001 | 0.016 ± 0.000 | 0.209 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.282 ± 0.001 | 0.014 ± 0.000 | 0.101 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.238 ± 0.001 | 0.014 ± 0.000 | 0.100 ± 0.014 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.205 ± 0.001 | 0.015 ± 0.000 | 0.101 ± 0.001 | 0.010 ± 0.002 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.237 ± 0.000 | 0.013 ± 0.000 | 0.121 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.146 ± 0.002 | 0.016 ± 0.000 | 0.126 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.125 ± 0.001 | 0.024 ± 0.000 | 0.135 ± 0.003 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.226 ± 0.000 | 0.012 ± 0.000 | 0.085 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.114 ± 0.000 | 0.015 ± 0.000 | 0.087 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.106 ± 0.000 | 0.023 ± 0.000 | 0.095 ± 0.001 | 0.015 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261230_182310/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261230_182310/run.yaml`
- Timestamp: `2026-12-30T18:23:10.684608+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261230_182310`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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
- Python platform: `Linux-7.0.0-1021-aws-x86_64-with-glibc2.39`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261230_182310/cpu_ops_t4_20261230_182310.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 3.928 ± 0.041 | 5.995 ± 0.075 | 4.022 ± 0.159 | 7.988 ± 0.724 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 13.677 ± 0.242 | 23.134 ± 0.292 | 21.196 ± 0.360 | 37.165 ± 4.724 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 3.890 ± 0.050 | 6.007 ± 0.068 | 3.478 ± 0.099 | 7.442 ± 0.069 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 13.586 ± 0.207 | 23.140 ± 0.112 | 14.680 ± 0.449 | 38.062 ± 2.465 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 4.089 ± 0.074 | 2.707 ± 0.022 | 3.044 ± 0.100 | 4.656 ± 0.253 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 22.227 ± 0.141 | 13.653 ± 0.112 | 21.050 ± 0.361 | 27.952 ± 5.079 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 3.945 ± 0.015 | 2.695 ± 0.038 | 2.236 ± 0.046 | 4.594 ± 0.510 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 22.579 ± 0.319 | 14.754 ± 0.116 | 11.535 ± 0.551 | 29.026 ± 1.113 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 4.511 ± 0.024 | 3.533 ± 0.072 | 2.656 ± 0.018 | 7.959 ± 2.879 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 29.534 ± 0.239 | 19.218 ± 0.115 | 13.658 ± 0.186 | 40.933 ± 9.426 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 4.439 ± 0.046 | 3.467 ± 0.077 | 2.576 ± 0.022 | 7.987 ± 2.738 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 29.651 ± 0.370 | 18.928 ± 0.247 | 12.903 ± 0.200 | 42.713 ± 9.915 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 0.512 ± 0.005 | 0.843 ± 0.007 | 2.579 ± 1.847 | 0.710 ± 0.163 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 1.818 ± 0.025 | 3.346 ± 0.048 | 1.951 ± 0.066 | 2.945 ± 0.132 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.524 ± 0.014 | 0.833 ± 0.042 | 2.907 ± 2.557 | 0.739 ± 0.133 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 1.813 ± 0.033 | 3.368 ± 0.036 | 2.794 ± 0.103 | 2.699 ± 0.083 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 9.039 ± 0.021 | 13.414 ± 0.103 | 8.050 ± 0.159 | 11.238 ± 1.866 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 43.096 ± 0.208 | 66.439 ± 2.166 | 44.749 ± 0.788 | 73.947 ± 3.343 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 9.048 ± 0.255 | 13.411 ± 0.242 | 6.880 ± 0.092 | 12.009 ± 0.570 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 41.627 ± 0.365 | 65.495 ± 0.487 | 33.531 ± 0.243 | 74.774 ± 3.555 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.355 ± 0.004 | 0.018 ± 0.000 | 0.086 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.191 ± 0.002 | 0.020 ± 0.000 | 0.087 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.169 ± 0.001 | 0.025 ± 0.001 | 0.090 ± 0.001 | 0.014 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.350 ± 0.001 | 0.017 ± 0.000 | 0.078 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.189 ± 0.002 | 0.019 ± 0.000 | 0.079 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.167 ± 0.010 | 0.024 ± 0.000 | 0.082 ± 0.001 | 0.015 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 1.210 ± 0.004 | 0.022 ± 0.000 | 0.168 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.554 ± 0.002 | 0.023 ± 0.000 | 0.167 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.575 ± 0.002 | 0.024 ± 0.000 | 0.167 ± 0.005 | 0.016 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 1.176 ± 0.005 | 0.020 ± 0.000 | 0.134 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.523 ± 0.002 | 0.021 ± 0.000 | 0.134 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.532 ± 0.002 | 0.023 ± 0.000 | 0.137 ± 0.001 | 0.015 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 1.220 ± 0.008 | 0.027 ± 0.000 | 0.121 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.582 ± 0.005 | 0.028 ± 0.000 | 0.120 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.583 ± 0.004 | 0.031 ± 0.000 | 0.122 ± 0.001 | 0.017 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 1.219 ± 0.002 | 0.028 ± 0.000 | 0.123 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.557 ± 0.002 | 0.029 ± 0.000 | 0.125 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.547 ± 0.008 | 0.031 ± 0.000 | 0.125 ± 0.001 | 0.015 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.243 ± 0.001 | 0.015 ± 0.000 | 0.209 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.220 ± 0.001 | 0.015 ± 0.000 | 0.205 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.189 ± 0.000 | 0.016 ± 0.000 | 0.210 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.280 ± 0.002 | 0.014 ± 0.000 | 0.099 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.236 ± 0.002 | 0.014 ± 0.000 | 0.099 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.203 ± 0.001 | 0.015 ± 0.000 | 0.100 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.233 ± 0.001 | 0.013 ± 0.000 | 0.120 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.144 ± 0.001 | 0.016 ± 0.000 | 0.124 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.124 ± 0.001 | 0.024 ± 0.000 | 0.133 ± 0.001 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.225 ± 0.001 | 0.012 ± 0.000 | 0.085 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.112 ± 0.001 | 0.015 ± 0.000 | 0.086 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.105 ± 0.000 | 0.023 ± 0.000 | 0.094 ± 0.002 | 0.016 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
