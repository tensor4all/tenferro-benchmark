# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `mac-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `479e36e267c55c110398c706f443317b174bef93`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/mac-cpu/cpu/einsum/20261206_172308/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261206_172308/run.yaml`
- Timestamp: `2026-12-06T17:23:08.565433+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/mac-cpu/cpu/einsum/20261206_172308`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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


- CSV: `data/results/mac-cpu/cpu/einsum/20261206_172308/cpu_ops_t1_20261206_172308.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 15.962 ± 0.910 | 11.914 ± 0.235 | 6.064 ± 4.033 | 7.033 ± 0.590 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 95.849 ± 2.648 | 80.583 ± 11.723 | 35.680 ± 1.902 | 60.819 ± 10.690 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 12.455 ± 1.566 | 14.282 ± 2.128 | 6.688 ± 0.883 | 7.894 ± 1.247 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 75.866 ± 11.778 | 101.442 ± 15.084 | 32.006 ± 4.216 | 58.171 ± 6.702 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 13.631 ± 3.402 | 5.622 ± 0.225 | 2.530 ± 0.963 | 3.508 ± 0.738 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 90.106 ± 10.967 | 45.145 ± 9.984 | 23.742 ± 5.179 | 21.770 ± 1.172 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 12.732 ± 5.578 | 5.154 ± 0.190 | 1.548 ± 0.313 | 3.172 ± 1.978 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 75.737 ± 6.359 | 40.191 ± 26.845 | 13.974 ± 5.101 | 23.648 ± 1.952 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 13.998 ± 0.453 | 8.422 ± 0.152 | 3.013 ± 1.169 | 5.990 ± 0.770 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 108.563 ± 21.771 | 68.002 ± 20.379 | 21.942 ± 0.911 | 46.118 ± 7.212 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 16.570 ± 4.326 | 8.396 ± 0.025 | 2.387 ± 0.331 | 5.639 ± 1.383 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 84.627 ± 4.520 | 59.363 ± 10.480 | 20.478 ± 1.662 | 39.755 ± 2.635 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 1.449 ± 0.112 | 1.398 ± 0.079 | 0.554 ± 0.232 | 0.361 ± 0.068 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 8.883 ± 5.312 | 7.556 ± 2.298 | 2.772 ± 0.197 | 1.996 ± 0.223 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.618 ± 0.187 | 1.279 ± 0.254 | 0.646 ± 0.275 | 0.359 ± 0.035 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 3.866 ± 0.028 | 7.953 ± 0.197 | 3.901 ± 0.868 | 2.100 ± 0.511 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 29.113 ± 4.512 | 21.482 ± 1.481 | 10.530 ± 2.800 | 12.077 ± 2.113 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 167.997 ± 12.384 | 151.927 ± 13.125 | 75.084 ± 11.131 | 90.441 ± 15.037 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 14.464 ± 0.740 | 20.903 ± 0.161 | 9.711 ± 1.749 | 11.543 ± 0.462 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 86.405 ± 2.747 | 159.538 ± 15.751 | 65.227 ± 7.371 | 108.740 ± 9.892 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.099 ± 0.019 | 0.016 ± 0.005 | 0.198 ± 0.070 | 0.008 ± 0.002 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.166 ± 0.078 | 0.018 ± 0.002 | 0.102 ± 0.073 | 0.008 ± 0.002 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.099 ± 0.050 | 0.029 ± 0.002 | 0.090 ± 0.025 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.061 ± 0.031 | 0.016 ± 0.001 | 0.175 ± 0.072 | 0.008 ± 0.002 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.054 ± 0.038 | 0.021 ± 0.007 | 0.067 ± 0.015 | 0.009 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.054 ± 0.014 | 0.029 ± 0.006 | 0.071 ± 0.013 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.227 ± 0.214 | 0.019 ± 0.001 | 0.204 ± 0.023 | 0.008 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.190 ± 0.032 | 0.022 ± 0.008 | 0.132 ± 0.056 | 0.008 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.268 ± 0.050 | 0.021 ± 0.001 | 0.139 ± 0.033 | 0.005 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.118 ± 0.097 | 0.017 ± 0.001 | 0.143 ± 0.044 | 0.010 ± 0.003 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.131 ± 0.065 | 0.016 ± 0.002 | 0.100 ± 0.070 | 0.009 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.115 ± 0.037 | 0.021 ± 0.002 | 0.110 ± 0.092 | 0.005 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.220 ± 0.031 | 0.024 ± 0.003 | 0.109 ± 0.065 | 0.008 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.226 ± 0.044 | 0.024 ± 0.002 | 0.085 ± 0.113 | 0.008 ± 0.002 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.274 ± 0.099 | 0.038 ± 0.005 | 0.099 ± 0.017 | 0.005 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.069 ± 0.005 | 0.025 ± 0.002 | 0.101 ± 0.064 | 0.009 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.130 ± 0.024 | 0.026 ± 0.008 | 0.100 ± 0.040 | 0.008 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.067 ± 0.006 | 0.027 ± 0.002 | 0.096 ± 0.020 | 0.005 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.085 ± 0.034 | 0.014 ± 0.001 | 0.194 ± 0.134 | 0.010 ± 0.003 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.077 ± 0.022 | 0.020 ± 0.006 | 0.195 ± 0.137 | 0.007 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.101 ± 0.020 | 0.017 ± 0.005 | 0.193 ± 0.120 | 0.011 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.093 ± 0.073 | 0.014 ± 0.001 | 0.119 ± 0.091 | 0.010 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.035 ± 0.007 | 0.020 ± 0.004 | 0.092 ± 0.049 | 0.018 ± 0.018 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.044 ± 0.009 | 0.016 ± 0.002 | 0.094 ± 0.074 | 0.008 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.065 ± 0.014 | 0.012 ± 0.000 | 0.116 ± 0.038 | 0.011 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.086 ± 0.059 | 0.016 ± 0.004 | 0.261 ± 0.144 | 0.013 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.114 ± 0.027 | 0.021 ± 0.001 | 0.145 ± 0.100 | 0.019 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.036 ± 0.011 | 0.010 ± 0.002 | 0.103 ± 0.242 | 0.012 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.127 ± 0.051 | 0.013 ± 0.001 | 0.151 ± 0.098 | 0.014 ± 0.003 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.060 ± 0.001 | 0.020 ± 0.000 | 0.096 ± 0.036 | 0.019 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/mac-cpu/cpu/einsum/20261206_180509/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261206_180509/run.yaml`
- Timestamp: `2026-12-06T18:05:09.910491+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/mac-cpu/cpu/einsum/20261206_180509`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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


- CSV: `data/results/mac-cpu/cpu/einsum/20261206_180509/cpu_ops_t4_20261206_180509.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 15.903 ± 0.214 | 12.254 ± 0.242 | 5.174 ± 0.176 | 7.943 ± 5.686 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 89.947 ± 11.403 | 68.686 ± 6.222 | 33.324 ± 0.924 | 50.518 ± 12.184 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 8.815 ± 1.194 | 14.775 ± 1.852 | 5.285 ± 1.173 | 8.021 ± 1.743 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 52.334 ± 2.422 | 68.790 ± 2.196 | 30.518 ± 2.276 | 49.556 ± 15.342 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 7.403 ± 0.567 | 6.076 ± 2.178 | 2.435 ± 0.033 | 4.001 ± 1.534 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 47.742 ± 19.724 | 24.568 ± 2.412 | 16.743 ± 1.705 | 14.956 ± 1.687 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 9.396 ± 3.792 | 6.382 ± 0.663 | 1.638 ± 0.096 | 3.938 ± 2.345 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 52.166 ± 15.092 | 26.283 ± 3.885 | 10.872 ± 1.995 | 15.378 ± 3.706 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 11.262 ± 0.970 | 7.420 ± 0.434 | 2.930 ± 0.078 | 5.826 ± 1.357 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 88.377 ± 13.913 | 45.607 ± 10.169 | 18.580 ± 2.161 | 35.098 ± 21.930 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 8.330 ± 0.071 | 7.353 ± 0.168 | 2.770 ± 0.052 | 5.160 ± 0.583 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 68.005 ± 10.968 | 43.406 ± 4.632 | 16.004 ± 2.196 | 41.267 ± 7.514 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.434 ± 0.805 | 1.613 ± 0.173 | 0.536 ± 0.047 | 0.479 ± 0.354 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 7.760 ± 3.458 | 9.807 ± 1.523 | 1.660 ± 0.252 | 1.981 ± 0.909 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.764 ± 0.264 | 3.044 ± 0.423 | 0.694 ± 0.450 | 0.690 ± 0.330 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 3.589 ± 0.100 | 8.793 ± 0.403 | 3.125 ± 0.153 | 1.687 ± 0.363 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 26.398 ± 0.279 | 20.745 ± 0.747 | 10.731 ± 0.723 | 13.169 ± 1.219 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 162.122 ± 23.352 | 131.633 ± 23.946 | 67.831 ± 13.222 | 75.710 ± 6.291 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 14.479 ± 0.234 | 21.694 ± 2.097 | 9.538 ± 1.504 | 12.628 ± 1.113 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 93.874 ± 12.840 | 131.614 ± 6.273 | 54.337 ± 6.754 | 77.845 ± 9.778 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.094 ± 0.026 | 0.019 ± 0.005 | 0.070 ± 0.047 | 0.010 ± 0.008 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.078 ± 0.011 | 0.022 ± 0.002 | 0.077 ± 0.016 | 0.026 ± 0.006 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.150 ± 0.039 | 0.027 ± 0.004 | 0.098 ± 0.015 | 0.022 ± 0.004 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.041 ± 0.002 | 0.024 ± 0.005 | 0.059 ± 0.005 | 0.010 ± 0.004 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.036 ± 0.002 | 0.021 ± 0.006 | 0.080 ± 0.072 | 0.015 ± 0.013 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.054 ± 0.026 | 0.030 ± 0.009 | 0.073 ± 0.010 | 0.023 ± 0.002 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.207 ± 0.039 | 0.020 ± 0.003 | 0.288 ± 0.149 | 0.008 ± 0.004 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.159 ± 0.022 | 0.022 ± 0.012 | 0.293 ± 0.019 | 0.018 ± 0.015 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.238 ± 0.128 | 0.053 ± 0.010 | 0.306 ± 0.013 | 0.020 ± 0.006 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.090 ± 0.007 | 0.019 ± 0.003 | 0.223 ± 0.035 | 0.010 ± 0.006 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.081 ± 0.005 | 0.019 ± 0.002 | 0.262 ± 0.105 | 0.009 ± 0.002 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.150 ± 0.044 | 0.023 ± 0.015 | 0.234 ± 0.016 | 0.015 ± 0.004 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.231 ± 0.026 | 0.028 ± 0.013 | 0.160 ± 0.010 | 0.009 ± 0.004 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.190 ± 0.007 | 0.028 ± 0.001 | 0.160 ± 0.032 | 0.015 ± 0.009 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.362 ± 0.096 | 0.036 ± 0.009 | 0.176 ± 0.010 | 0.015 ± 0.003 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.092 ± 0.082 | 0.038 ± 0.015 | 0.160 ± 0.017 | 0.009 ± 0.004 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.077 ± 0.010 | 0.037 ± 0.011 | 0.165 ± 0.012 | 0.017 ± 0.012 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.107 ± 0.029 | 0.031 ± 0.001 | 0.173 ± 0.010 | 0.017 ± 0.002 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.066 ± 0.022 | 0.028 ± 0.001 | 0.165 ± 0.008 | 0.008 ± 0.007 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.057 ± 0.001 | 0.016 ± 0.001 | 0.160 ± 0.032 | 0.008 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.083 ± 0.023 | 0.028 ± 0.001 | 0.166 ± 0.023 | 0.010 ± 0.004 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.036 ± 0.019 | 0.016 ± 0.007 | 0.080 ± 0.017 | 0.011 ± 0.007 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.036 ± 0.023 | 0.016 ± 0.001 | 0.094 ± 0.018 | 0.009 ± 0.002 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.043 ± 0.002 | 0.027 ± 0.011 | 0.079 ± 0.009 | 0.010 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.100 ± 0.053 | 0.018 ± 0.009 | 0.117 ± 0.019 | 0.011 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.063 ± 0.002 | 0.016 ± 0.001 | 0.095 ± 0.005 | 0.023 ± 0.013 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.103 ± 0.053 | 0.030 ± 0.002 | 0.145 ± 0.049 | 0.040 ± 0.014 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.039 ± 0.029 | 0.017 ± 0.002 | 0.064 ± 0.006 | 0.012 ± 0.002 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.043 ± 0.017 | 0.022 ± 0.014 | 0.068 ± 0.008 | 0.023 ± 0.008 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.046 ± 0.021 | 0.025 ± 0.001 | 0.082 ± 0.012 | 0.043 ± 0.013 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
