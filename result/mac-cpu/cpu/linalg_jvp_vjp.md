# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `mac-cpu`
- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`
- Benchmark commit: `e2e5dceeba8716fff613ceea5392ebd4fa73bd31`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/mac-cpu/cpu/einsum/20261129_172334/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261129_172334/run.yaml`
- Timestamp: `2026-11-29T17:23:34.813040+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/mac-cpu/cpu/einsum/20261129_172334`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

### CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 192 KiB, L1d 128 KiB, L2 12 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.2-arm64-arm-64bit-Mach-O`
- Container: `none`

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

- PyTorch: BLAS provider `accelerate`, version `2.12.0`, BLAS_INFO `accelerate`, LAPACK_INFO `accelerate`
  - linked BLAS/LAPACK libs: `/System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate`; `@rpath/libomp.dylib`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `internal_lapack`
  - linked LAPACK libs: `bazel-out/darwin_arm64-opt/bin/jaxlib/cpu/_lapack.so`


- CSV: `data/results/mac-cpu/cpu/einsum/20261129_172334/cpu_ops_t1_20261129_172334.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 24.749 ± 3.619 | 11.177 ± 0.219 | 6.025 ± 1.115 | 6.533 ± 0.070 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 84.990 ± 2.202 | 61.930 ± 0.297 | 31.329 ± 0.509 | 43.209 ± 2.690 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 10.646 ± 4.722 | 11.084 ± 0.101 | 6.349 ± 1.118 | 6.463 ± 0.064 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 50.862 ± 1.043 | 61.843 ± 0.315 | 28.411 ± 10.861 | 41.547 ± 1.206 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 10.651 ± 0.722 | 5.257 ± 0.523 | 2.782 ± 0.686 | 2.756 ± 0.037 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 71.196 ± 1.609 | 35.376 ± 2.048 | 15.656 ± 0.306 | 18.749 ± 2.131 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 9.150 ± 0.154 | 4.996 ± 0.038 | 1.340 ± 0.170 | 2.569 ± 0.019 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 66.972 ± 1.929 | 42.030 ± 5.383 | 8.703 ± 0.064 | 17.630 ± 3.183 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 16.265 ± 1.418 | 8.021 ± 0.036 | 2.759 ± 0.096 | 4.683 ± 0.124 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 97.674 ± 5.384 | 54.668 ± 0.536 | 16.655 ± 1.097 | 42.930 ± 9.236 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 13.490 ± 1.574 | 7.970 ± 0.092 | 2.605 ± 0.041 | 4.425 ± 0.057 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 78.795 ± 2.024 | 55.233 ± 2.385 | 16.161 ± 0.775 | 40.674 ± 6.374 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 1.114 ± 0.028 | 1.006 ± 0.064 | 0.485 ± 0.064 | 0.307 ± 0.006 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 6.576 ± 0.081 | 6.327 ± 0.206 | 2.046 ± 0.095 | 1.666 ± 0.032 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.616 ± 0.043 | 1.030 ± 0.021 | 0.592 ± 0.053 | 0.320 ± 0.015 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 3.406 ± 0.024 | 6.220 ± 0.067 | 3.045 ± 0.048 | 1.766 ± 0.352 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 37.855 ± 3.032 | 20.189 ± 0.347 | 10.020 ± 0.748 | 10.785 ± 0.214 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 158.773 ± 2.080 | 121.256 ± 0.449 | 60.642 ± 12.168 | 66.197 ± 1.748 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 17.158 ± 3.892 | 19.745 ± 0.057 | 9.209 ± 0.058 | 10.885 ± 2.360 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 86.213 ± 0.916 | 123.605 ± 1.027 | 54.587 ± 4.910 | 84.442 ± 10.949 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.106 ± 0.002 | 0.021 ± 0.004 | 0.066 ± 0.002 | 0.010 ± 0.003 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.104 ± 0.004 | 0.019 ± 0.002 | 0.074 ± 0.015 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.110 ± 0.001 | 0.025 ± 0.002 | 0.097 ± 0.038 | 0.012 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.033 ± 0.001 | 0.017 ± 0.004 | 0.058 ± 0.003 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.033 ± 0.000 | 0.019 ± 0.008 | 0.067 ± 0.005 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.037 ± 0.002 | 0.024 ± 0.000 | 0.110 ± 0.066 | 0.012 ± 0.002 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.377 ± 0.013 | 0.024 ± 0.003 | 0.107 ± 0.112 | 0.008 ± 0.002 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.377 ± 0.048 | 0.018 ± 0.000 | 0.105 ± 0.013 | 0.007 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.356 ± 0.023 | 0.020 ± 0.000 | 0.126 ± 0.063 | 0.010 ± 0.006 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.083 ± 0.053 | 0.018 ± 0.001 | 0.081 ± 0.005 | 0.007 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.074 ± 0.002 | 0.018 ± 0.012 | 0.085 ± 0.013 | 0.009 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.074 ± 0.004 | 0.018 ± 0.000 | 0.101 ± 0.023 | 0.007 ± 0.004 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.422 ± 0.034 | 0.031 ± 0.001 | 0.076 ± 0.005 | 0.008 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.421 ± 0.053 | 0.031 ± 0.025 | 0.077 ± 0.008 | 0.008 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.417 ± 0.025 | 0.028 ± 0.001 | 0.098 ± 0.027 | 0.010 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.067 ± 0.021 | 0.030 ± 0.014 | 0.075 ± 0.001 | 0.010 ± 0.004 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.068 ± 0.019 | 0.025 ± 0.006 | 0.092 ± 0.105 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.069 ± 0.002 | 0.027 ± 0.000 | 0.139 ± 0.120 | 0.011 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.072 ± 0.001 | 0.015 ± 0.004 | 0.175 ± 0.165 | 0.008 ± 0.005 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.070 ± 0.001 | 0.014 ± 0.000 | 0.158 ± 0.007 | 0.007 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.072 ± 0.000 | 0.015 ± 0.000 | 0.174 ± 0.015 | 0.011 ± 0.004 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.035 ± 0.001 | 0.016 ± 0.009 | 0.076 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.035 ± 0.001 | 0.014 ± 0.002 | 0.074 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.051 ± 0.029 | 0.015 ± 0.000 | 0.084 ± 0.008 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.092 ± 0.007 | 0.014 ± 0.010 | 0.090 ± 0.007 | 0.013 ± 0.008 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.088 ± 0.001 | 0.014 ± 0.000 | 0.093 ± 0.115 | 0.011 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.100 ± 0.002 | 0.024 ± 0.001 | 0.125 ± 0.013 | 0.018 ± 0.002 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.031 ± 0.001 | 0.011 ± 0.000 | 0.061 ± 0.006 | 0.012 ± 0.009 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.032 ± 0.001 | 0.014 ± 0.009 | 0.065 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.039 ± 0.001 | 0.023 ± 0.015 | 0.088 ± 0.051 | 0.018 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/mac-cpu/cpu/einsum/20261129_180039/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261129_180039/run.yaml`
- Timestamp: `2026-11-29T18:00:39.099847+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/mac-cpu/cpu/einsum/20261129_180039`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

### CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 192 KiB, L1d 128 KiB, L2 12 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.2-arm64-arm-64bit-Mach-O`
- Container: `none`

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

- PyTorch: BLAS provider `accelerate`, version `2.12.0`, BLAS_INFO `accelerate`, LAPACK_INFO `accelerate`
  - linked BLAS/LAPACK libs: `/System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate`; `@rpath/libomp.dylib`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `internal_lapack`
  - linked LAPACK libs: `bazel-out/darwin_arm64-opt/bin/jaxlib/cpu/_lapack.so`


- CSV: `data/results/mac-cpu/cpu/einsum/20261129_180039/cpu_ops_t4_20261129_180039.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 16.171 ± 0.495 | 11.756 ± 0.267 | 5.895 ± 0.218 | 6.475 ± 0.185 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 99.329 ± 31.906 | 62.634 ± 4.599 | 38.322 ± 5.235 | 46.825 ± 3.260 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 9.588 ± 1.345 | 11.698 ± 0.203 | 5.323 ± 0.080 | 6.871 ± 1.222 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 59.607 ± 11.082 | 62.957 ± 0.607 | 37.082 ± 4.572 | 43.833 ± 3.015 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 9.696 ± 0.544 | 5.810 ± 0.187 | 7.844 ± 2.019 | 2.909 ± 0.621 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 64.537 ± 15.508 | 31.283 ± 0.449 | 17.431 ± 0.536 | 20.415 ± 4.134 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 9.872 ± 1.067 | 5.887 ± 0.331 | 3.552 ± 2.292 | 2.349 ± 0.288 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 68.983 ± 9.094 | 32.813 ± 2.927 | 10.829 ± 0.721 | 24.136 ± 6.267 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 13.814 ± 0.455 | 8.198 ± 0.141 | 3.372 ± 0.401 | 4.873 ± 0.680 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 74.780 ± 7.249 | 74.961 ± 12.564 | 26.607 ± 4.980 | 23.180 ± 1.043 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 10.607 ± 1.630 | 8.216 ± 0.216 | 3.188 ± 1.210 | 4.078 ± 0.111 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 62.043 ± 1.961 | 57.045 ± 5.204 | 23.663 ± 2.622 | 23.438 ± 5.777 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.916 ± 0.067 | 1.952 ± 0.497 | 1.330 ± 0.026 | 0.457 ± 0.163 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 8.705 ± 0.144 | 9.373 ± 0.274 | 2.579 ± 0.254 | 2.091 ± 2.463 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.999 ± 0.021 | 1.897 ± 0.055 | 1.639 ± 0.313 | 0.834 ± 0.427 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 4.682 ± 0.376 | 9.393 ± 0.251 | 3.781 ± 0.182 | 1.798 ± 0.114 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 28.454 ± 1.840 | 20.433 ± 0.145 | 11.013 ± 0.127 | 12.866 ± 4.737 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 174.407 ± 13.339 | 129.470 ± 11.748 | 61.994 ± 2.572 | 65.035 ± 2.743 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 15.339 ± 0.373 | 20.523 ± 0.461 | 9.383 ± 0.322 | 11.003 ± 0.359 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 87.016 ± 12.911 | 136.388 ± 31.279 | 55.959 ± 5.514 | 64.088 ± 3.507 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.163 ± 0.079 | 0.017 ± 0.001 | 0.075 ± 0.005 | 0.009 ± 0.005 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.133 ± 0.015 | 0.020 ± 0.000 | 0.094 ± 0.019 | 0.012 ± 0.005 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.134 ± 0.014 | 0.026 ± 0.002 | 0.086 ± 0.010 | 0.026 ± 0.003 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.047 ± 0.016 | 0.017 ± 0.001 | 0.063 ± 0.005 | 0.012 ± 0.005 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.038 ± 0.004 | 0.020 ± 0.001 | 0.135 ± 0.089 | 0.010 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.044 ± 0.002 | 0.026 ± 0.000 | 0.075 ± 0.003 | 0.023 ± 0.006 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.550 ± 0.088 | 0.021 ± 0.001 | 0.400 ± 0.026 | 0.011 ± 0.005 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.389 ± 0.040 | 0.021 ± 0.001 | 0.556 ± 0.158 | 0.015 ± 0.009 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.418 ± 0.034 | 0.022 ± 0.000 | 0.398 ± 0.072 | 0.019 ± 0.011 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.099 ± 0.057 | 0.019 ± 0.001 | 0.257 ± 0.071 | 0.024 ± 0.014 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.086 ± 0.010 | 0.019 ± 0.000 | 0.432 ± 0.130 | 0.009 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.089 ± 0.006 | 0.020 ± 0.000 | 0.302 ± 0.029 | 0.018 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.475 ± 0.439 | 0.029 ± 0.001 | 0.198 ± 0.025 | 0.010 ± 0.002 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.427 ± 0.016 | 0.030 ± 0.001 | 0.209 ± 0.228 | 0.014 ± 0.006 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.472 ± 0.033 | 0.030 ± 0.000 | 0.247 ± 0.116 | 0.016 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.099 ± 0.060 | 0.027 ± 0.000 | 0.200 ± 0.012 | 0.019 ± 0.019 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.082 ± 0.017 | 0.028 ± 0.000 | 0.191 ± 0.141 | 0.009 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.084 ± 0.008 | 0.030 ± 0.000 | 0.234 ± 0.123 | 0.015 ± 0.002 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.094 ± 0.024 | 0.016 ± 0.000 | 0.191 ± 0.041 | 0.011 ± 0.008 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.073 ± 0.001 | 0.016 ± 0.000 | 0.206 ± 0.064 | 0.009 ± 0.005 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.073 ± 0.004 | 0.016 ± 0.000 | 0.201 ± 0.045 | 0.008 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.050 ± 0.002 | 0.016 ± 0.001 | 0.115 ± 0.071 | 0.012 ± 0.004 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.039 ± 0.001 | 0.016 ± 0.001 | 0.131 ± 0.086 | 0.008 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.039 ± 0.002 | 0.017 ± 0.002 | 0.087 ± 0.006 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.116 ± 0.071 | 0.013 ± 0.001 | 0.099 ± 0.057 | 0.012 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.115 ± 0.016 | 0.016 ± 0.000 | 0.112 ± 0.072 | 0.015 ± 0.014 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.121 ± 0.018 | 0.024 ± 0.001 | 0.130 ± 0.027 | 0.045 ± 0.006 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.047 ± 0.006 | 0.012 ± 0.000 | 0.064 ± 0.008 | 0.013 ± 0.005 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.039 ± 0.001 | 0.015 ± 0.001 | 0.095 ± 0.023 | 0.014 ± 0.002 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.046 ± 0.001 | 0.023 ± 0.001 | 0.093 ± 0.026 | 0.046 ± 0.002 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
