# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`
- Benchmark commit: `d6cec71db99b06c18cedb6c1ed29639e47bfa54f`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261128_175200/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261128_175200/run.yaml`
- Timestamp: `2026-11-28T17:52:00.739376+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261128_175200`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261128_175200/cpu_ops_t1_20261128_175200.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 9.807 ± 0.100 | 7.495 ± 0.040 | 7.666 ± 0.107 | 5.453 ± 0.060 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 46.677 ± 0.131 | 35.512 ± 0.229 | 48.356 ± 0.673 | 33.288 ± 0.470 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 5.313 ± 0.073 | 7.576 ± 0.086 | 6.136 ± 0.499 | 5.524 ± 0.146 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 26.322 ± 0.208 | 35.089 ± 0.345 | 36.959 ± 0.789 | 33.670 ± 0.125 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 5.108 ± 0.042 | 2.288 ± 0.008 | 10.001 ± 0.151 | 3.002 ± 0.024 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 29.878 ± 0.964 | 14.873 ± 0.148 | 62.646 ± 1.373 | 21.430 ± 0.165 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 4.135 ± 0.036 | 2.422 ± 0.022 | 5.289 ± 0.179 | 2.962 ± 0.016 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 29.224 ± 0.343 | 16.540 ± 0.251 | 34.026 ± 0.363 | 22.127 ± 0.442 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 7.113 ± 0.047 | 3.846 ± 0.089 | 5.671 ± 0.094 | 4.333 ± 0.026 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 42.643 ± 0.307 | 24.326 ± 0.285 | 39.946 ± 0.376 | 30.387 ± 0.268 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 5.001 ± 0.131 | 3.746 ± 0.035 | 5.984 ± 0.085 | 4.134 ± 0.109 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 34.894 ± 0.688 | 24.545 ± 0.741 | 39.961 ± 0.913 | 31.372 ± 0.268 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.649 ± 0.012 | 0.524 ± 0.005 | 0.707 ± 0.023 | 0.390 ± 0.005 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 3.411 ± 0.062 | 2.811 ± 0.069 | 4.021 ± 0.202 | 2.667 ± 0.060 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.349 ± 0.038 | 0.518 ± 0.005 | 1.428 ± 0.006 | 0.398 ± 0.004 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 1.690 ± 0.044 | 2.794 ± 0.041 | 6.957 ± 0.175 | 2.700 ± 0.077 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 16.068 ± 0.209 | 12.083 ± 0.043 | 16.754 ± 0.371 | 9.700 ± 0.210 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 90.310 ± 0.446 | 69.759 ± 0.144 | 96.845 ± 5.509 | 65.677 ± 0.446 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 8.365 ± 0.085 | 12.284 ± 0.135 | 11.877 ± 0.178 | 9.695 ± 0.123 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 46.989 ± 0.307 | 67.675 ± 0.330 | 74.388 ± 1.373 | 71.242 ± 1.647 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.117 ± 0.003 | 0.014 ± 0.000 | 0.066 ± 0.002 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.126 ± 0.006 | 0.017 ± 0.000 | 0.065 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.134 ± 0.002 | 0.023 ± 0.000 | 0.071 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.031 ± 0.001 | 0.014 ± 0.000 | 0.055 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.035 ± 0.004 | 0.016 ± 0.000 | 0.056 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.038 ± 0.002 | 0.022 ± 0.000 | 0.059 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.447 ± 0.004 | 0.019 ± 0.000 | 0.112 ± 0.006 | 0.008 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.471 ± 0.007 | 0.019 ± 0.000 | 0.106 ± 0.000 | 0.008 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.449 ± 0.015 | 0.020 ± 0.000 | 0.111 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.076 ± 0.003 | 0.017 ± 0.000 | 0.086 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.079 ± 0.001 | 0.018 ± 0.000 | 0.082 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.077 ± 0.001 | 0.019 ± 0.001 | 0.085 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.548 ± 0.018 | 0.023 ± 0.001 | 0.076 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.565 ± 0.007 | 0.024 ± 0.001 | 0.075 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.565 ± 0.018 | 0.027 ± 0.001 | 0.077 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.069 ± 0.001 | 0.023 ± 0.000 | 0.078 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.070 ± 0.002 | 0.023 ± 0.000 | 0.077 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.075 ± 0.001 | 0.026 ± 0.000 | 0.080 ± 0.002 | 0.009 ± 0.002 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.083 ± 0.001 | 0.014 ± 0.000 | 0.171 ± 0.001 | 0.008 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.081 ± 0.001 | 0.014 ± 0.000 | 0.169 ± 0.003 | 0.008 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.082 ± 0.002 | 0.015 ± 0.000 | 0.171 ± 0.006 | 0.008 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.037 ± 0.002 | 0.014 ± 0.000 | 0.074 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.037 ± 0.001 | 0.014 ± 0.000 | 0.073 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.038 ± 0.001 | 0.015 ± 0.000 | 0.074 ± 0.002 | 0.009 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.096 ± 0.000 | 0.010 ± 0.000 | 0.097 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.105 ± 0.003 | 0.013 ± 0.000 | 0.102 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.117 ± 0.002 | 0.021 ± 0.000 | 0.110 ± 0.003 | 0.014 ± 0.005 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.031 ± 0.001 | 0.010 ± 0.000 | 0.062 ± 0.002 | 0.008 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.036 ± 0.001 | 0.013 ± 0.000 | 0.063 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.040 ± 0.006 | 0.021 ± 0.000 | 0.071 ± 0.004 | 0.019 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261128_182228/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261128_182228/run.yaml`
- Timestamp: `2026-11-28T18:22:28.672145+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261128_182228`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261128_182228/cpu_ops_t4_20261128_182228.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 11.576 ± 0.362 | 8.711 ± 0.219 | 5.029 ± 0.131 | 7.013 ± 0.610 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 32.012 ± 0.443 | 27.426 ± 0.149 | 30.237 ± 1.054 | 30.934 ± 5.558 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 6.140 ± 0.055 | 9.289 ± 0.906 | 4.238 ± 0.134 | 7.026 ± 0.375 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 17.960 ± 0.079 | 27.249 ± 0.325 | 20.639 ± 0.665 | 31.972 ± 3.792 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 4.429 ± 0.057 | 1.831 ± 0.051 | 6.321 ± 0.163 | 3.926 ± 1.753 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 19.552 ± 1.193 | 9.729 ± 0.122 | 36.937 ± 0.537 | 16.065 ± 4.096 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 3.096 ± 0.065 | 1.881 ± 0.021 | 2.622 ± 0.062 | 3.275 ± 0.412 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 18.008 ± 0.751 | 10.411 ± 0.143 | 18.073 ± 0.353 | 18.041 ± 1.407 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 6.113 ± 0.330 | 2.885 ± 0.016 | 3.634 ± 0.083 | 4.559 ± 1.399 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 27.855 ± 0.726 | 16.119 ± 0.131 | 25.533 ± 0.569 | 30.969 ± 7.004 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 3.908 ± 0.415 | 2.836 ± 0.020 | 3.818 ± 0.097 | 6.029 ± 5.315 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 21.878 ± 0.644 | 15.941 ± 0.095 | 24.764 ± 5.723 | 31.425 ± 1.242 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 0.753 ± 0.033 | 0.565 ± 0.008 | 0.721 ± 0.191 | 0.508 ± 0.029 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 2.762 ± 0.090 | 2.138 ± 0.068 | 2.437 ± 1.962 | 2.069 ± 0.101 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.410 ± 0.001 | 0.559 ± 0.009 | 0.674 ± 0.041 | 0.565 ± 0.047 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 1.436 ± 0.014 | 2.152 ± 0.020 | 3.478 ± 0.064 | 2.057 ± 0.022 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 17.504 ± 0.121 | 12.694 ± 0.083 | 13.864 ± 0.232 | 10.580 ± 0.695 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 60.576 ± 1.157 | 47.362 ± 0.196 | 67.850 ± 0.771 | 65.425 ± 4.404 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 9.000 ± 0.060 | 12.915 ± 0.037 | 10.596 ± 0.046 | 10.656 ± 0.595 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 31.489 ± 0.316 | 47.663 ± 0.458 | 56.935 ± 0.889 | 69.617 ± 6.132 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.130 ± 0.002 | 0.022 ± 0.000 | 0.066 ± 0.001 | 0.006 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.209 ± 0.052 | 0.024 ± 0.000 | 0.067 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.144 ± 0.000 | 0.030 ± 0.000 | 0.069 ± 0.001 | 0.010 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.041 ± 0.000 | 0.021 ± 0.000 | 0.055 ± 0.001 | 0.006 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.044 ± 0.000 | 0.023 ± 0.000 | 0.056 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.047 ± 0.001 | 0.029 ± 0.000 | 0.058 ± 0.001 | 0.010 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.487 ± 0.005 | 0.027 ± 0.000 | 0.206 ± 0.094 | 0.007 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.481 ± 0.005 | 0.028 ± 0.000 | 0.164 ± 0.003 | 0.008 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.498 ± 0.021 | 0.029 ± 0.000 | 0.166 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.107 ± 0.004 | 0.024 ± 0.000 | 0.124 ± 0.010 | 0.007 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.103 ± 0.003 | 0.025 ± 0.000 | 0.126 ± 0.001 | 0.009 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.104 ± 0.001 | 0.026 ± 0.000 | 0.124 ± 0.002 | 0.012 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.557 ± 0.012 | 0.036 ± 0.000 | 0.114 ± 0.064 | 0.007 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.560 ± 0.004 | 0.036 ± 0.000 | 0.112 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.572 ± 0.009 | 0.038 ± 0.000 | 0.114 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.095 ± 0.002 | 0.035 ± 0.000 | 0.113 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.094 ± 0.020 | 0.035 ± 0.000 | 0.115 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.098 ± 0.004 | 0.038 ± 0.000 | 0.115 ± 0.003 | 0.011 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.090 ± 0.003 | 0.021 ± 0.000 | 0.167 ± 0.005 | 0.007 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.086 ± 0.002 | 0.021 ± 0.000 | 0.168 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.090 ± 0.002 | 0.022 ± 0.000 | 0.168 ± 0.006 | 0.008 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.043 ± 0.001 | 0.021 ± 0.000 | 0.073 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.043 ± 0.001 | 0.021 ± 0.000 | 0.072 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.045 ± 0.000 | 0.022 ± 0.000 | 0.073 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.106 ± 0.002 | 0.015 ± 0.000 | 0.100 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.111 ± 0.000 | 0.018 ± 0.000 | 0.107 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.123 ± 0.003 | 0.026 ± 0.001 | 0.111 ± 0.002 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.038 ± 0.001 | 0.014 ± 0.000 | 0.058 ± 0.000 | 0.007 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.041 ± 0.001 | 0.017 ± 0.000 | 0.066 ± 0.008 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.048 ± 0.002 | 0.025 ± 0.000 | 0.069 ± 0.001 | 0.015 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
